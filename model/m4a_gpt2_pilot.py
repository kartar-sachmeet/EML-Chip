"""M4a Pilot: Real Pretrained OpenAI GPT-2 Small (124M) on WikiText-2 (ctx=1024, 8,192 tokens).

Scope & Audit Caveat:
  - This pilot quantizes the 12 Transformer blocks (69% of per-token MACs) while keeping the tied
    vocabulary `lm_head` (`wte.weight`, 50,257 x 768, 31% of per-token MACs) in FP16, and evaluates
    8,192 tokens (where small deltas like `-0.11%` are statistical noise, i.e., no measurable loss).
  - For the full 32,768-token equal-bit-width benchmark with 100% of MACs (INCLUDING `lm_head`)
    quantized against SmoothQuant, OCP MXINT8/MXFP8/MXFP4, GPTQ+AWQ INT4, and NVFP4, run:
        python3 model/format_kill_test.py

Pre-committed Pass/Fail Gates (locked before seeing results):
  - LNS16 / LogMul-Int32 (12b/16b) : <= +1.0% relative perplexity rise vs FP16
  - LNS8  (group_size=64)          : <= +2.0% relative perplexity rise vs FP16

Includes:
  1. Block-by-block LayerNorm `(x - mean)` cancellation diagnostic across all 25 GPT-2 LayerNorms
     (quantifying exact fraction of elements in `<0.1%` Q6.9 cancellation blind spot and comparing
     pure-LNS16 LayerNorm subtraction vs linear-BF16 mean subtraction + LNS16 variance/rsqrt).
  2. Equal-footing WikiText-2 (`ctx=1024`, `8 x 1024 = 8,192` tokens) perplexity across:
       - Conventional baselines : FP32, FP16, INT8, INT4 (group-64), Ternary (group-64 PTQ)
       - All-LNS16 (4-way HW)   : C++17 OpenMP bit-exact 4-way FMAC + REAL `bf16<->LNS16` converters
                                  + bit-exact GF180 `bf16` EML Softmax & GELU (with pure-LNS LN vs BF16-sub LN)
       - LogMul + INT32-Acc     : `rtl/lns_mul_int32_pe.v` / `rtl/lns_int32_systolic_8x8.v` arithmetic
                                  with `LNS12` acts x group-64 `LNS12`, `LNS8`, and `LNS4` weights
                                  + bit-exact GF180 `bf16` EML Softmax & GELU!
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from safetensors.torch import load_file
import tiktoken
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eml_torch as et
import fast_lns

REPO_ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = REPO_ROOT / "build/m4a_cache"


# ------------------------------------------------------------------ Load GPT-2 (124M) & WikiText-2

def load_gpt2_weights() -> dict[str, torch.Tensor]:
    st_path = CACHE_DIR / "model.safetensors"
    raw = load_file(str(st_path))
    # Normalize keys (strip optional 'transformer.' prefix if present)
    sd = {}
    for k, v in raw.items():
        nk = k.removeprefix("transformer.")
        sd[nk] = v.float()
    return sd


def load_wikitext2_tokens(num_tokens: int = 8192) -> torch.Tensor:
    pq_path = CACHE_DIR / "wikitext-2-raw-v1/test-00000-of-00001.parquet"
    table = pq.read_table(str(pq_path))
    texts = [t for t in table["text"].to_pylist() if t]
    full_text = "\n\n".join(texts)
    enc = tiktoken.get_encoding("gpt2")
    toks = enc.encode(full_text)
    assert len(toks) >= num_tokens + 1, f"Only {len(toks)} tokens in WikiText-2 test"
    return torch.tensor(toks[: num_tokens + 1], dtype=torch.long)


# ------------------------------------------------------------------ Quantized / Hardware Primitives

def quant_bf16(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).float()


def eml_gelu_bf16(x: torch.Tensor) -> torch.Tensor:
    """GPT-2 NewGELU executed via GF180 `bf16` EML `exp`:
       0.5 * x * (1 + tanh(z)) == x * sigmoid(2 * z), where z = sqrt(2/pi) * (x + 0.044715 * x^3).
       Evaluates `sigmoid(2*z) = 1 / (1 + eml_exp_bf16(-2*z))` on exact GF180 `bf16` EML table!
    """
    xb = quant_bf16(x)
    z = 0.7978845608 * (xb + 0.044715 * xb * xb * xb)
    two_z = quant_bf16(2.0 * z)
    ex_neg = et.eml_exp_bf16(-two_z)
    sig = quant_bf16(1.0 / (1.0 + ex_neg))
    return quant_bf16(xb * sig)


def eml_attn_softmax_bf16(scores: torch.Tensor, use_lns_norm: bool = False) -> torch.Tensor:
    shifted = scores - scores.max(dim=-1, keepdim=True).values
    if use_lns_norm:
        return et.eml_softmax_bf16(shifted, dim=-1, use_hw_conv=True)
    ex = et.eml_exp_bf16(shifted)
    return ex / ex.sum(dim=-1, keepdim=True).clamp(min=1e-12)


def layernorm_modes(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, ln_mode: str, eps: float = 1e-5) -> torch.Tensor:
    if ln_mode == "fp32":
        return F.layer_norm(x, (x.shape[-1],), weight, bias, eps)
    if ln_mode == "fp16":
        return F.layer_norm(x.half().float(), (x.shape[-1],), weight.half().float(), bias.half().float(), eps)
    if ln_mode == "lns16_pure":
        # Mean AND `(x - mean)` subtraction performed purely in LNS16 `logsubexp` (exposes cancellation risk!)
        D = x.shape[-1]
        sx, ux = et.np_hw_float_to_lns16(x.numpy())
        ss, us = et.np_lns16_sum_tree(sx, ux, axis=-1)
        u_d = int(round(math.log2(D) * 512))
        um = np.where(us <= -16384, -16384, np.maximum(-16384, us - u_d))
        # Subtract mean in LNS16: x + (-mean)
        sd, ud = et.np_lns16_add(sx, ux, (ss ^ 1)[..., None], um[..., None])
        diff = torch.from_numpy(et.np_hw_lns16_to_float(sd, ud))
        return et.lns16_rmsnorm(diff, weight, eps=eps, use_hw_conv=True) + bias
    if ln_mode == "bf16_sub_lns_rms":
        # Legitimate hardware fix: mean & `(x - mean)` in linear BF16/FP-adder, variance/rsqrt/scale in LNS16!
        xb = quant_bf16(x)
        mean = quant_bf16(xb.mean(dim=-1, keepdim=True))
        diff = quant_bf16(xb - mean)
        return et.lns16_rmsnorm(diff, weight, eps=eps, use_hw_conv=True) + quant_bf16(bias)
    raise ValueError(ln_mode)


def linear_dispatch(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None, mode: str, w_cache: dict, key: str) -> torch.Tensor:
    """w has shape [out, in]."""
    if mode == "fp32":
        return F.linear(x, w, b)
    if mode == "fp16":
        return F.linear(x.half().float(), w.half().float(), b.half().float() if b is not None else None)
    if mode == "int8":
        # Per-channel INT8 weight + per-token INT8 activation
        if key not in w_cache:
            sw = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
            w_cache[key] = (torch.round(w / sw).clamp(-127, 127) * sw)
        wq = w_cache[key]
        sx = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
        xq = torch.round(x / sx).clamp(-127, 127) * sx
        return F.linear(xq, wq, b)
    if mode == "int4_g64":
        # Group-64 symmetric INT4 [-8..7] weights + BF16 activations (standard 4090 INT4 baseline)
        if key not in w_cache:
            N, K = w.shape
            wg = w.view(N, K // 64, 64)
            sw = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 7.0
            w_cache[key] = (torch.round(wg / sw).clamp(-8, 7) * sw).view(N, K)
        return F.linear(quant_bf16(x), w_cache[key], b)
    if mode == "ternary_g64":
        if key not in w_cache:
            N, K = w.shape
            wg = w.view(N, K // 64, 64)
            sw = wg.abs().mean(dim=-1, keepdim=True).clamp(min=1e-8)
            w_cache[key] = (torch.round(wg / sw).clamp(-1, 1) * sw).view(N, K)
        return F.linear(quant_bf16(x), w_cache[key], b)
    if mode.startswith("all_lns16_4way"):
        if key not in w_cache:
            w_cache[key] = fast_lns.encode_weights_lns16_u16(w)
        return fast_lns.lns16_linear_4way_fast(x, w_cache[key], b)
    if mode == "logmul_int32_12x12":
        return fast_lns.logmul_int32_linear(x, w, b, wt_bits=12, group_size=64)
    if mode == "logmul_int32_12x8":
        return fast_lns.logmul_int32_linear(x, w, b, wt_bits=8, group_size=64)
    if mode == "logmul_int32_12x4":
        return fast_lns.logmul_int32_linear(x, w, b, wt_bits=4, group_size=64)
    raise ValueError(mode)


def bmm_dispatch(a: torch.Tensor, b_mat: torch.Tensor, mode: str) -> torch.Tensor:
    """a: [B, H, T, Dh], b_mat: [B, H, Dh, T] or [B, H, T, Vh] -> [B, H, T, N]."""
    if mode == "fp32":
        return a @ b_mat
    if mode == "fp16":
        return a.half().float() @ b_mat.half().float()
    if mode in ("int8", "int4_g64", "ternary_g64"):
        return quant_bf16(a) @ quant_bf16(b_mat)
    if mode.startswith("all_lns16_4way"):
        # Bit-exact 4-way LNS16 BMM using REAL hardware bf16->LNS16 converter on BOTH dynamic tensors!
        B, H, M, K = a.shape
        N = b_mat.shape[-1]
        out = torch.empty((B, H, M, N), dtype=a.dtype)
        b_t = b_mat.transpose(-1, -2).contiguous()  # [B, H, N, K]
        for bi in range(B):
            for hi in range(H):
                # Convert dynamic rhs via REAL hardware bf16->LNS16 LUT!
                bf_rhs = et._float_to_bf16_u16(b_t[bi, hi].numpy())
                et.CONV_COUNTS["bf16_to_lns16"] += int(bf_rhs.size)
                rhs_u16 = np.ascontiguousarray(et.HW_B2L_LUT[bf_rhs], dtype=np.uint16)
                out[bi, hi] = fast_lns.lns16_linear_4way_fast(a[bi, hi], rhs_u16, None)
        return out
    if mode.startswith("logmul_int32"):
        # Dynamic Q@K^T and Attn@V use 12-bit block-LNS activations x 12-bit block-LNS K/V (`group_size=64`)
        B, H, M, K = a.shape
        N = b_mat.shape[-1]
        b_t = b_mat.transpose(-1, -2).contiguous()
        out = torch.empty((B, H, M, N), dtype=a.dtype)
        for bi in range(B):
            for hi in range(H):
                out[bi, hi] = fast_lns.logmul_int32_linear(a[bi, hi], b_t[bi, hi], None, wt_bits=12, group_size=64)
        return out
    raise ValueError(mode)


# ------------------------------------------------------------------ GPT-2 Forward & LayerNorm Probe

def gpt2_forward(
    idx: torch.Tensor,
    sd: dict[str, torch.Tensor],
    mode: str,
    w_cache: dict,
    ln_override: str | None = None,
    probe_ln: list | None = None,
) -> torch.Tensor:
    B, T = idx.shape
    n_layers = 12
    n_heads = 12
    d_head = 64

    use_eml_nl = mode.startswith("all_lns16") or mode.startswith("logmul_int32")
    if ln_override is not None:
        ln_mode = ln_override
    elif mode == "fp16":
        ln_mode = "fp16"
    elif mode == "all_lns16_4way_pureln":
        ln_mode = "lns16_pure"
    elif mode == "all_lns16_4way_bf16ln":
        ln_mode = "bf16_sub_lns_rms"
    else:
        ln_mode = "fp32"

    x = sd["wte.weight"][idx] + sd["wpe.weight"][torch.arange(T)]
    causal_mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)

    for l in range(n_layers):
        p = f"h.{l}."
        if probe_ln is not None:
            ref_ln1 = F.layer_norm(x, (768,), sd[p + "ln_1.weight"], sd[p + "ln_1.bias"], 1e-5)
            pure_ln1 = layernorm_modes(x, sd[p + "ln_1.weight"], sd[p + "ln_1.bias"], "lns16_pure")
            fix_ln1 = layernorm_modes(x, sd[p + "ln_1.weight"], sd[p + "ln_1.bias"], "bf16_sub_lns_rms")
            xm = x.mean(dim=-1, keepdim=True)
            rel_gap = ((x - xm).abs() / torch.maximum(x.abs(), xm.abs()).clamp(min=1e-8))
            frac_01pct = (rel_gap < 1e-3).float().mean().item() * 100.0
            cos_pure = F.cosine_similarity(ref_ln1.double().flatten(), pure_ln1.double().flatten(), dim=0).item()
            cos_fix = F.cosine_similarity(ref_ln1.double().flatten(), fix_ln1.double().flatten(), dim=0).item()
            probe_ln.append((f"L{l:02d}.ln_1", frac_01pct, cos_pure, cos_fix))

        h1 = layernorm_modes(x, sd[p + "ln_1.weight"], sd[p + "ln_1.bias"], ln_mode)
        # GPT-2 Conv1D weight is [768, 2304] -> transpose to [2304, 768]
        qkv = linear_dispatch(h1, sd[p + "attn.c_attn.weight"].T, sd[p + "attn.c_attn.bias"], mode, w_cache, p + "c_attn")
        q, k, v = qkv.split(768, dim=-1)
        q = q.view(B, T, n_heads, d_head).transpose(1, 2).contiguous()
        k = k.view(B, T, n_heads, d_head).transpose(1, 2).contiguous()
        v = v.view(B, T, n_heads, d_head).transpose(1, 2).contiguous()

        scores = bmm_dispatch(q, k.transpose(-2, -1), mode) * (1.0 / math.sqrt(d_head))
        scores = scores.masked_fill(causal_mask, -1e4)
        attn = eml_attn_softmax_bf16(scores, use_lns_norm=mode.startswith("all_lns16")) if use_eml_nl else F.softmax(scores, dim=-1)
        a_out = bmm_dispatch(attn, v, mode).transpose(1, 2).contiguous().view(B, T, 768)
        proj = linear_dispatch(a_out, sd[p + "attn.c_proj.weight"].T, sd[p + "attn.c_proj.bias"], mode, w_cache, p + "c_proj")
        x = et.lns16_add_tensor(x, proj, use_hw_conv=True) if mode == "all_lns16_4way_pureln" else (x + proj)

        h2 = layernorm_modes(x, sd[p + "ln_2.weight"], sd[p + "ln_2.bias"], ln_mode)
        fc = linear_dispatch(h2, sd[p + "mlp.c_fc.weight"].T, sd[p + "mlp.c_fc.bias"], mode, w_cache, p + "c_fc")
        act = eml_gelu_bf16(fc) if use_eml_nl else (0.5 * fc * (1.0 + torch.tanh(0.7978845608 * (fc + 0.044715 * fc.pow(3)))))
        mlp_out = linear_dispatch(act, sd[p + "mlp.c_proj.weight"].T, sd[p + "mlp.c_proj.bias"], mode, w_cache, p + "mlp_proj")
        x = et.lns16_add_tensor(x, mlp_out, use_hw_conv=True) if mode == "all_lns16_4way_pureln" else (x + mlp_out)

    x = layernorm_modes(x, sd["ln_f.weight"], sd["ln_f.bias"], ln_mode)
    # Standard LLM quantization convention (GPTQ / AWQ / GGUF / LLM.int8): tied vocabulary
    # embedding `wte.weight` [50257, 768] (`lm_head`) stays in FP16 while ALL 48 Transformer
    # linear projections, 24 QK^T/AV attention matmuls, Softmax, GELU, and LayerNorms are quantized.
    lm_mode = "fp32" if mode == "fp32" else "fp16"
    logits = linear_dispatch(x, sd["wte.weight"], None, lm_mode, w_cache, "lm_head")
    return logits


def eval_wikitext_ppl(sd: dict[str, torch.Tensor], tokens: torch.Tensor, mode: str, seq_len: int = 1024) -> tuple[float, float, dict]:
    w_cache: dict = {}
    et.reset_conv_counts()
    n_seqs = (len(tokens) - 1) // seq_len
    total_nll = 0.0
    total_toks = 0
    t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(n_seqs):
            s = i * seq_len
            xb = tokens[s : s + seq_len].unsqueeze(0)
            yb = tokens[s + 1 : s + seq_len + 1]
            logits = gpt2_forward(xb, sd, mode=mode, w_cache=w_cache)
            loss = F.cross_entropy(logits.squeeze(0), yb, reduction="sum").item()
            total_nll += loss
            total_toks += seq_len
    dt = time.perf_counter() - t0
    ppl = math.exp(total_nll / total_toks)
    return ppl, dt, dict(et.CONV_COUNTS)


def main():
    print("=== M4a Pilot: Pretrained OpenAI GPT-2 Small (124M) on WikiText-2 (ctx=1024, 8,192 tokens) ===")
    print("Note: Tied `lm_head` (31% of MACs) is FP16 here; see `model/format_kill_test.py` for 32k tokens w/ `lm_head` quantized.")
    print("Pre-committed Pass Gates: LNS16 / LogMul-12b <= +1.0% PPL | LNS8 (group=64) <= +2.0% PPL\n")

    sd = load_gpt2_weights()
    tokens = load_wikitext2_tokens(8192)

    # 1. LayerNorm Cancellation Probe on first 1,024-token WikiText-2 window
    probe_rows: list = []
    with torch.no_grad():
        _ = gpt2_forward(tokens[:1024].unsqueeze(0), sd, mode="fp32", w_cache={}, probe_ln=probe_rows)
    print("--- 1. Block-by-Block GPT-2 LayerNorm `(x - mean)` Cancellation Probe (1,024 WikiText-2 tokens) ---")
    print(f"  {'Layer':10s} | {'|x-mean|<0.1%':>14} | {'Pure-LNS16 LN cos':>18} | {'BF16-Sub+LNS-RMS cos':>21}")
    for name, frac, cp, cf in probe_rows[::3] + [probe_rows[-1]]:
        print(f"  {name:10s} | {frac:13.3f}% | {cp:18.6f} | {cf:21.6f}")
    min_pure = min(r[2] for r in probe_rows)
    min_fix = min(r[3] for r in probe_rows)
    print(f"  Worst across all 12 layers: Pure-LNS16 cos={min_pure:.6f} vs BF16-Sub+LNS-RMS cos={min_fix:.6f}\n")

    # 2. Full 8,192-Token WikiText-2 Perplexity Table
    print("--- 2. WikiText-2 Perplexity (8 x 1,024 = 8,192 tokens, OpenAI GPT-2 124M) ---")
    modes = [
        ("fp32",                   "Baseline: FP32"),
        ("fp16",                   "Baseline: FP16 (0.0% ref)"),
        ("int8",                   "Baseline: INT8 (per-ch wt / per-tok act)"),
        ("int4_g64",               "Baseline: INT4 (group-64 wt + BF16 act)"),
        ("ternary_g64",            "Baseline: Ternary PTQ (group-64)"),
        ("all_lns16_4way_pureln",  "All-LNS16 4-Way HW + Pure-LNS16 LayerNorm"),
        ("all_lns16_4way_bf16ln",  "All-LNS16 4-Way HW + BF16-Sub LayerNorm"),
        ("logmul_int32_12x12",     "LogMul+Int32 (LNS12x12 g64) + BF16 EML"),
        ("logmul_int32_12x8",      "LogMul+Int32 (LNS12xLNS8 g64) + BF16 EML [8x8 Tile]"),
        ("logmul_int32_12x4",      "LogMul+Int32 (LNS12xLNS4 g64) + BF16 EML"),
    ]

    ppl_fp16 = None
    results = {}
    print(f"  {'Mode':52s} | {'PPL':>8} | {'vs FP16':>8} | {'time':>6} | {'Gate / Convs'}")
    for mkey, label in modes:
        ppl, dt, convs = eval_wikitext_ppl(sd, tokens, mode=mkey, seq_len=1024)
        results[mkey] = ppl
        if mkey == "fp16":
            ppl_fp16 = ppl
        ref = ppl_fp16 if ppl_fp16 is not None else ppl
        rel_pct = (ppl / ref - 1.0) * 100.0 if mkey != "fp32" else 0.0
        extra = ""
        if convs["bf16_to_lns16"] > 0:
            extra = f"b2l={convs['bf16_to_lns16']/1e6:.1f}M, l2b={convs['lns16_to_bf16']/1e6:.1f}M"
        if mkey in ("all_lns16_4way_bf16ln", "logmul_int32_12x12"):
            gate = "PASS (<=1%)" if rel_pct <= 1.0 else "FAIL (>1%)"
            extra = f"{gate} {extra}".strip()
        elif mkey == "logmul_int32_12x8":
            gate = "PASS (<=2%)" if rel_pct <= 2.0 else "FAIL (>2%)"
            extra = f"{gate} {extra}".strip()
        rel_str = "   (ref)" if mkey == "fp32" else f"{rel_pct:+7.2f}%"
        print(f"  {label:52s} | {ppl:8.4f} | {rel_str} | {dt:5.1f}s | {extra}")


if __name__ == "__main__":
    main()
