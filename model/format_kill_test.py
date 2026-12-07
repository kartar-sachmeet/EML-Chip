"""Equal-Bit-Width Number-Format Kill-Test (`model/format_kill_test.py`).

Executes the decisive equal-bit-width benchmark requested by the external audit:
  - Evaluates OpenAI Pretrained GPT-2 Small (124M) on FULL 32,768 WikiText-2 test tokens (`32 x 1,024`)
    WITH `lm_head` (`wte.weight`, `50,257 x 768`, 31% of per-token MACs) AND `QK^T` / `Attn @ V`
    QUANTIZED (`100%` of model matrix/attention multiply-adds quantized — zero FP16 linear exemptions).
  - Calibrates SmoothQuant, AWQ channel salience, and GPTQ Hessian (`X^T X`) on `2 x 1,024 = 2,048`
    full-context tokens from the end of the corpus (strictly disjoint from the 32,768 test tokens).
  - Reports TWO metrics across all 32,768 tokens:
      1. WikiText-2 Perplexity (`PPL`) and `%` delta vs FP16
      2. Next-Token Top-1 Prediction Accuracy (`Acc %`)
  - Compares STRICTLY EQUAL BIT WIDTHS & BLOCK SCALES:
      A. 8-bit x 8-bit (`W8A8`, 100% of layers incl. `lm_head` & `QK^T`/`AV`):
           1. `FP8 E4M3` (per-channel W / per-token A — native RTX 4090 tensor-core FP8)
           2. `SmoothQuant INT8` (`alpha=0.5` calibrated across `2x1024` tokens, per-ch W / per-tok A)
           3. `OCP MXINT8` (`block=32`, shared `E8M0` scale on both W and A)
           4. `OCP MXFP8 (E4M3)` (`block=32`, shared `E8M0` scale on both W and A)
           5. `MXLNS8 Q3.4` (`block=32`, `E8M0`, `1s+3i+4f`, exact 16-entry LUT from `mxlns8_pe`)
           6. `MXLNS8 Q4.3 (linear-only)` (`block=32`, `E8M0`, `1s+4i+3f` = 16-octave log twin of `E4M3`,
              exact 8-entry LUT from `mxlns8_q4_3_pe`, FP32 softmax/GELU to isolate number format)
           7. `MXLNS8 Q4.3 (+ GF180 EML)` (same `Q4.3` + hardware `bf16` EML softmax & GELU)
      B. 4-bit Weight x 8-bit Activation (`W4A8`, 100% of weights incl. `lm_head` at 4-bit!):
           8. `GPTQ+AWQ INT4 (block=32, FP16 scale) x MXFP8 A` (Hessian error compensation + salience)
           9. `AWQ OCP MXFP4 (E2M1, block=32, E8M0) x MXFP8 A`
          10. `AWQ MXLNS4 (LNS4, block=32, E8M0) x MXLNS8 Q4.3 A (+ EML)`
          11. `AWQ NVFP4 (E2M1, block=16, FP8 E4M3 scale) x MXFP8 A`
          12. `AWQ NVLNS4 (LNS4, block=16, FP8 E4M3 scale) x MXLNS8 Q4.3 A (+ EML)`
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

REPO_ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = REPO_ROOT / "build/m4a_cache"


def load_gpt2() -> dict[str, torch.Tensor]:
    raw = load_file(str(CACHE_DIR / "model.safetensors"))
    return {k.removeprefix("transformer."): v.float().contiguous() for k, v in raw.items()}


def load_wikitext2_all_tokens() -> torch.Tensor:
    table = pq.read_table(str(CACHE_DIR / "wikitext-2-raw-v1/test-00000-of-00001.parquet"))
    full_text = "\n\n".join(t for t in table["text"].to_pylist() if t)
    toks = tiktoken.get_encoding("gpt2").encode(full_text)
    return torch.tensor(toks, dtype=torch.long)


# ------------------------------------------------------------------ Exact Hardware-Matched Quantizers

# Exact 16-entry exp2 hardware LUT from `mxlns8_pe` (`Q3.4`) in `rtl/same_shape_tiles.v`
_MXLNS8_LUT16 = torch.tensor(
    [256, 245, 235, 225, 215, 206, 197, 189, 181, 173, 166, 159, 152, 146, 140, 134],
    dtype=torch.float32,
) / 256.0

# Exact 8-entry exp2 hardware LUT from `mxlns8_q4_3_pe` (`Q4.3`) in `rtl/same_shape_tiles.v`
_MXLNS8_LUT8 = torch.tensor(
    [256, 235, 215, 197, 181, 166, 152, 140],
    dtype=torch.float32,
) / 256.0

# Exact OCP E2M1 positive codebook {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
_E2M1_POS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)


def _pad_to_block(x: torch.Tensor, block_size: int) -> tuple[torch.Tensor, int]:
    K = x.shape[-1]
    rem = K % block_size
    if rem == 0:
        return x, K
    return F.pad(x, (0, block_size - rem)), K


def quant_fp8_e4m3_tensor(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Exact OCP FP8 E4M3 (`1s + 4e + 3m`, bias 7, max normal 448.0, subnormals 2^-9..7*2^-9)."""
    xn = (x / scale).clamp(-448.0, 448.0)
    if hasattr(torch, "float8_e4m3fn"):
        return xn.to(torch.float8_e4m3fn).float() * scale
    s = torch.sign(xn)
    ax = xn.abs()
    sub = torch.round(ax * 512.0) / 512.0
    e = torch.floor(torch.log2(ax.clamp(min=2.0 ** -6))).clamp(-6.0, 8.0)
    step = torch.exp2(e - 3.0)
    norm = torch.round(ax / step) * step
    out = torch.where(ax < 2.0 ** -6, sub, norm).clamp(max=448.0)
    return s * out * scale


def quant_mx_e8m0_scale(xg: torch.Tensor, max_repr: float) -> torch.Tensor:
    """OCP MX v1.0 shared E8M0 power-of-2 block scale: largest 2^e such that amax / 2^e <= max_repr."""
    amax = xg.abs().amax(dim=-1, keepdim=True)
    exp = torch.where(
        amax > 1e-30,
        torch.ceil(torch.log2((amax / max_repr).clamp(min=1e-30))),
        torch.full_like(amax, -60.0),
    ).clamp(-127.0, 127.0)
    return torch.exp2(exp)


def quant_mxint8(x: torch.Tensor, block_size: int = 32) -> torch.Tensor:
    xp, K = _pad_to_block(x, block_size)
    xg = xp.reshape(-1, xp.shape[-1] // block_size, block_size)
    sc = quant_mx_e8m0_scale(xg, 127.0 / 64.0)
    step = sc / 64.0
    q = torch.round(xg / step).clamp(-127.0, 127.0) * step
    return q.reshape(*xp.shape[:-1], xp.shape[-1])[..., :K]


def quant_mxfp8_e4m3(x: torch.Tensor, block_size: int = 32) -> torch.Tensor:
    xp, K = _pad_to_block(x, block_size)
    xg = xp.reshape(-1, xp.shape[-1] // block_size, block_size)
    sc = quant_mx_e8m0_scale(xg, 448.0)
    q = quant_fp8_e4m3_tensor(xg, sc)
    return q.reshape(*xp.shape[:-1], xp.shape[-1])[..., :K]


def quant_mxlns8_q3_4(x: torch.Tensor, block_size: int = 32) -> torch.Tensor:
    """Exact `mxlns8_pe` (`Q3.4`, 8-octave range, 16-entry LUT) from `rtl/same_shape_tiles.v`."""
    xp, K = _pad_to_block(x, block_size)
    xg = xp.reshape(-1, xp.shape[-1] // block_size, block_size)
    sc = quant_mx_e8m0_scale(xg, 1.0)
    norm = xg / sc
    ax = norm.abs()
    is_z = ax < (2.0 ** (-126.5 / 16.0))
    safe_ax = torch.where(is_z, torch.ones_like(ax), ax)
    uneg = torch.round(-torch.log2(safe_ax) * 16.0).to(torch.int64).clamp(0, 126)
    mag = _MXLNS8_LUT16[uneg & 15] * torch.exp2(-(uneg >> 4).float())
    out = torch.where(is_z, torch.zeros_like(mag), torch.sign(xg) * mag) * sc
    return out.reshape(*xp.shape[:-1], xp.shape[-1])[..., :K]


def quant_mxlns8_q4_3(x: torch.Tensor, block_size: int = 32) -> torch.Tensor:
    """Exact `mxlns8_q4_3_pe` (`Q4.3`, 16-octave range = E4M3, 8-entry LUT) from `rtl/same_shape_tiles.v`."""
    xp, K = _pad_to_block(x, block_size)
    xg = xp.reshape(-1, xp.shape[-1] // block_size, block_size)
    sc = quant_mx_e8m0_scale(xg, 1.0)
    norm = xg / sc
    ax = norm.abs()
    is_z = ax < (2.0 ** (-126.5 / 8.0))
    safe_ax = torch.where(is_z, torch.ones_like(ax), ax)
    uneg = torch.round(-torch.log2(safe_ax) * 8.0).to(torch.int64).clamp(0, 126)
    mag = _MXLNS8_LUT8[uneg & 7] * torch.exp2(-(uneg >> 3).float())
    out = torch.where(is_z, torch.zeros_like(mag), torch.sign(xg) * mag) * sc
    return out.reshape(*xp.shape[:-1], xp.shape[-1])[..., :K]


def _nearest_codebook(xg_norm: torch.Tensor, pos_codes: torch.Tensor) -> torch.Tensor:
    s = torch.sign(xg_norm)
    ax = xg_norm.abs().unsqueeze(-1)
    idx = (ax - pos_codes).abs().argmin(dim=-1)
    return s * pos_codes[idx]


def make_lns4_codebook(step: float) -> torch.Tensor:
    levels = [0.0] + [2.0 ** (-k * step) for k in range(6, -1, -1)]
    return torch.tensor(levels, dtype=torch.float32)


def quant_mxfp4_e2m1(w: torch.Tensor, block_size: int = 32) -> torch.Tensor:
    wp, K = _pad_to_block(w, block_size)
    wg = wp.reshape(-1, wp.shape[-1] // block_size, block_size)
    sc = quant_mx_e8m0_scale(wg, 6.0)
    q = _nearest_codebook(wg / sc, _E2M1_POS) * sc
    return q.reshape(*wp.shape[:-1], wp.shape[-1])[..., :K]


def quant_nvfp4_e2m1(w: torch.Tensor, block_size: int = 16) -> torch.Tensor:
    wp, K = _pad_to_block(w, block_size)
    wg = wp.reshape(-1, wp.shape[-1] // block_size, block_size)
    amax = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    raw_sc = amax / 6.0
    glob_sc = raw_sc.amax().clamp(min=1e-12) / 448.0
    sc = quant_fp8_e4m3_tensor(raw_sc, glob_sc).clamp(min=1e-12)
    q = _nearest_codebook(wg / sc, _E2M1_POS) * sc
    return q.reshape(*wp.shape[:-1], wp.shape[-1])[..., :K]


def quant_mxlns4(w: torch.Tensor, step: float, block_size: int = 32) -> torch.Tensor:
    cb = make_lns4_codebook(step)
    wp, K = _pad_to_block(w, block_size)
    wg = wp.reshape(-1, wp.shape[-1] // block_size, block_size)
    sc = quant_mx_e8m0_scale(wg, 1.0)
    q = _nearest_codebook(wg / sc, cb) * sc
    return q.reshape(*wp.shape[:-1], wp.shape[-1])[..., :K]


def quant_nvlns4(w: torch.Tensor, step: float, block_size: int = 16) -> torch.Tensor:
    cb = make_lns4_codebook(step)
    wp, K = _pad_to_block(w, block_size)
    wg = wp.reshape(-1, wp.shape[-1] // block_size, block_size)
    amax = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    glob_sc = amax.amax().clamp(min=1e-12) / 448.0
    sc = quant_fp8_e4m3_tensor(amax, glob_sc).clamp(min=1e-12)
    q = _nearest_codebook(wg / sc, cb) * sc
    return q.reshape(*wp.shape[:-1], wp.shape[-1])[..., :K]


def gptq_quantize_int4_block32(w_scaled: torch.Tensor, x_scaled: torch.Tensor, block_size: int = 32) -> torch.Tensor:
    """Exact Frantar et al. (2023) GPTQ column-wise Hessian error compensation (`actorder=True`, `block=32`).
    Uses float64 NumPy Cholesky/inv to avoid a PyTorch 2.8.0.dev float32 `cholesky_inverse` bug on macOS Accelerate."""
    with np.errstate(all="ignore"):
        W = w_scaled.numpy().astype(np.float64, copy=True)
        X = x_scaled.numpy().astype(np.float64)
        out_dim, K = W.shape
        H = (X.T @ X) / float(X.shape[0])
        perm = np.argsort(-np.diag(H))
        inv_perm = np.argsort(perm)
        Wp = W[:, perm].copy()
        Hp = H[np.ix_(perm, perm)]
        damp = max(0.05 * float(np.mean(np.diag(Hp))), 1e-6)
        Hp[np.diag_indices(K)] += damp
        Hinv = np.linalg.inv(Hp)
        V = np.linalg.cholesky(Hinv).T  # upper-triangular V such that V^T @ V = Hp^-1

        sc_orig = np.maximum(
            np.max(np.abs(W.reshape(out_dim, K // block_size, block_size)), axis=-1, keepdims=True), 1e-8
        ) / 7.0
        sc_full = np.repeat(sc_orig, block_size, axis=-1).reshape(out_dim, K)[:, perm]

        Qp = np.empty_like(Wp)
        for b0 in range(0, K, 128):
            b1 = min(b0 + 128, K)
            Err = np.zeros((out_dim, b1 - b0), dtype=np.float64)
            for j in range(b0, b1):
                wj = Wp[:, j]
                sj = sc_full[:, j]
                qj = np.clip(np.round(wj / sj), -8.0, 7.0) * sj
                Qp[:, j] = qj
                ej = (wj - qj) / V[j, j]
                Err[:, j - b0] = ej
                if j + 1 < b1:
                    Wp[:, j + 1 : b1] -= np.outer(ej, V[j, j + 1 : b1])
            if b1 < K:
                Wp[:, b1:] -= Err @ V[b0:b1, b1:]
    return torch.from_numpy(Qp[:, inv_perm].astype(np.float32))


def calibrate_4bit_awq(
    w: torch.Tensor,
    act_scale: torch.Tensor,
    kind: str,
    x_calib: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Equal-budget activation-aware salience search (Lin et al. AWQ, alpha in {0.0, 0.25, 0.5})
    applied identically to GPTQ-INT4, MXFP4, MXLNS4, NVFP4, and NVLNS4 on 512 calibration tokens."""
    xc_sub = x_calib[:512]
    # Subsample rows of huge `lm_head` (50,257) during the 3-point alpha grid selection for speed, then quantize full W
    row_stride = max(1, w.shape[0] // 2048)
    w_sub = w[::row_stride]
    ref_out = xc_sub @ w_sub.T

    alphas = (0.0, 0.25, 0.5)
    steps = (0.50, 0.62) if kind in ("mxlns4", "nvlns4") else (1.0,)
    best_err = float("inf")
    best_alpha = 0.0
    best_step = steps[0]

    for alpha in alphas:
        s = (act_scale.clamp(min=1e-5) ** alpha)
        s = (s / s.mean()).clamp(min=1e-4, max=1e4)
        ws_sub = w_sub * s.unsqueeze(0)
        for st in steps:
            if kind == "gptq_int4":
                wp, K = _pad_to_block(ws_sub, 32)
                wg = wp.reshape(-1, wp.shape[-1] // 32, 32)
                sc = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 7.0
                wq_sub = (torch.round(wg / sc).clamp(-8.0, 7.0) * sc).reshape(*wp.shape[:-1], wp.shape[-1])[..., :K]
            elif kind == "mxfp4":
                wq_sub = quant_mxfp4_e2m1(ws_sub, 32)
            elif kind == "mxlns4":
                wq_sub = quant_mxlns4(ws_sub, st, 32)
            elif kind == "nvfp4":
                wq_sub = quant_nvfp4_e2m1(ws_sub, 16)
            elif kind == "nvlns4":
                wq_sub = quant_nvlns4(ws_sub, st, 16)
            else:
                raise ValueError(kind)
            err = ((xc_sub / s) @ wq_sub.T - ref_out).pow(2).mean().item()
            if err < best_err:
                best_err = err
                best_alpha = alpha
                best_step = st

    best_s = (act_scale.clamp(min=1e-5) ** best_alpha)
    best_s = (best_s / best_s.mean()).clamp(min=1e-4, max=1e4)
    w_full_scaled = w * best_s.unsqueeze(0)
    if kind == "gptq_int4":
        wq_full = gptq_quantize_int4_block32(w_full_scaled, x_calib / best_s, block_size=32)
    elif kind == "mxfp4":
        wq_full = quant_mxfp4_e2m1(w_full_scaled, 32)
    elif kind == "mxlns4":
        wq_full = quant_mxlns4(w_full_scaled, best_step, 32)
    elif kind == "nvfp4":
        wq_full = quant_nvfp4_e2m1(w_full_scaled, 16)
    elif kind == "nvlns4":
        wq_full = quant_nvlns4(w_full_scaled, best_step, 16)
    else:
        raise ValueError(kind)
    return wq_full, best_s


# ------------------------------------------------------------------ Full-Context Calibration & 32k Evaluation

def collect_calib_inputs_2k(sd: dict[str, torch.Tensor], calib_toks_2k: torch.Tensor) -> dict[str, torch.Tensor]:
    """Run 2 x 1024-token full-context sequences in FP32 to capture exact `T=1024` channel distributions."""
    accum: dict[str, list[torch.Tensor]] = {}
    T = 1024
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    with torch.no_grad():
        for seq_idx in range(2):
            toks = calib_toks_2k[seq_idx * T : (seq_idx + 1) * T]
            x = sd["wte.weight"][toks.unsqueeze(0)] + sd["wpe.weight"][torch.arange(T)]
            for l in range(12):
                p = f"h.{l}."
                h1 = F.layer_norm(x, (768,), sd[p + "ln_1.weight"], sd[p + "ln_1.bias"], 1e-5)
                accum.setdefault(p + "c_attn", []).append(h1.squeeze(0))
                qkv = F.linear(h1, sd[p + "attn.c_attn.weight"].T, sd[p + "attn.c_attn.bias"])
                q, k, v = [t.view(1, T, 12, 64).transpose(1, 2) for t in qkv.split(768, dim=-1)]
                attn = F.softmax(((q @ k.transpose(-2, -1)) * (1.0 / 8.0)).masked_fill(mask, -1e4), dim=-1)
                a_out = (attn @ v).transpose(1, 2).contiguous().view(1, T, 768)
                accum.setdefault(p + "c_proj", []).append(a_out.squeeze(0))
                x = x + F.linear(a_out, sd[p + "attn.c_proj.weight"].T, sd[p + "attn.c_proj.bias"])

                h2 = F.layer_norm(x, (768,), sd[p + "ln_2.weight"], sd[p + "ln_2.bias"], 1e-5)
                accum.setdefault(p + "c_fc", []).append(h2.squeeze(0))
                fc = F.linear(h2, sd[p + "mlp.c_fc.weight"].T, sd[p + "mlp.c_fc.bias"])
                act = 0.5 * fc * (1.0 + torch.tanh(0.7978845608 * (fc + 0.044715 * fc.pow(3))))
                accum.setdefault(p + "mlp_proj", []).append(act.squeeze(0))
                x = x + F.linear(act, sd[p + "mlp.c_proj.weight"].T, sd[p + "mlp.c_proj.bias"])
            xf = F.layer_norm(x, (768,), sd["ln_f.weight"], sd["ln_f.bias"], 1e-5)
            accum.setdefault("lm_head", []).append(xf.squeeze(0))
    return {k: torch.cat(vs, dim=0).contiguous() for k, vs in accum.items()}


def eml_gelu_bf16(x: torch.Tensor) -> torch.Tensor:
    xb = x.to(torch.bfloat16).float()
    z = 0.7978845608 * (xb + 0.044715 * xb * xb * xb)
    ex_neg = et.eml_exp_bf16(-(2.0 * z).to(torch.bfloat16).float())
    return (xb / (1.0 + ex_neg)).to(torch.bfloat16).float()


def eval_format_32k(
    sd: dict[str, torch.Tensor],
    eval_toks: torch.Tensor,
    calib_in: dict[str, torch.Tensor],
    mode: str,
    seq_len: int = 1024,
) -> tuple[float, float, float]:
    w_cache: dict[str, tuple] = {}
    use_eml_nl = mode in ("mxlns8_q34_w8a8", "mxlns8_q43_eml_w8a8", "mxlns4_awq_w4a8", "nvlns4_awq_w4a8")

    def prep_and_linear(x: torch.Tensor, w_raw: torch.Tensor, b: torch.Tensor | None, key: str) -> torch.Tensor:
        if mode == "fp16":
            return F.linear(x.half().float(), w_raw.half().float(), b.half().float() if b is not None else None)

        if key not in w_cache:
            w = w_raw.contiguous()
            xc = calib_in[key]
            act_max = xc.abs().amax(dim=0).clamp(min=1e-5)
            if mode == "fp8_e4m3_w8a8":
                sw = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 448.0
                w_cache[key] = (quant_fp8_e4m3_tensor(w, sw), None)
            elif mode == "smoothquant_w8a8":
                wt_max = w.abs().amax(dim=0).clamp(min=1e-5)
                s = (act_max.pow(0.5) / wt_max.pow(0.5)).clamp(min=1e-4, max=1e4)
                ws = w * s.unsqueeze(0)
                sw = ws.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
                wq = torch.round(ws / sw).clamp(-127.0, 127.0) * sw
                w_cache[key] = (wq, s)
            elif mode == "mxint8_w8a8":
                w_cache[key] = (quant_mxint8(w, 32), None)
            elif mode == "mxfp8_w8a8":
                w_cache[key] = (quant_mxfp8_e4m3(w, 32), None)
            elif mode == "mxlns8_q34_w8a8":
                w_cache[key] = (quant_mxlns8_q3_4(w, 32), None)
            elif mode in ("mxlns8_q43_lin_w8a8", "mxlns8_q43_eml_w8a8"):
                w_cache[key] = (quant_mxlns8_q4_3(w, 32), None)
            elif mode == "gptq_awq_int4_w4a8":
                w_cache[key] = calibrate_4bit_awq(w, act_max, "gptq_int4", xc)
            elif mode == "mxfp4_awq_w4a8":
                w_cache[key] = calibrate_4bit_awq(w, act_max, "mxfp4", xc)
            elif mode == "mxlns4_awq_w4a8":
                w_cache[key] = calibrate_4bit_awq(w, act_max, "mxlns4", xc)
            elif mode == "nvfp4_awq_w4a8":
                w_cache[key] = calibrate_4bit_awq(w, act_max, "nvfp4", xc)
            elif mode == "nvlns4_awq_w4a8":
                w_cache[key] = calibrate_4bit_awq(w, act_max, "nvlns4", xc)
            else:
                raise ValueError(mode)

        wq, s = w_cache[key]
        xs = (x / s) if s is not None else x
        if mode == "fp8_e4m3_w8a8":
            sx = xs.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 448.0
            xq = quant_fp8_e4m3_tensor(xs, sx)
        elif mode == "smoothquant_w8a8":
            sx = xs.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
            xq = torch.round(xs / sx).clamp(-127.0, 127.0) * sx
        elif mode == "mxint8_w8a8":
            xq = quant_mxint8(xs, 32)
        elif mode in ("mxfp8_w8a8", "gptq_awq_int4_w4a8", "mxfp4_awq_w4a8", "nvfp4_awq_w4a8"):
            xq = quant_mxfp8_e4m3(xs, 32)
        elif mode == "mxlns8_q34_w8a8":
            xq = quant_mxlns8_q3_4(xs, 32)
        elif mode in ("mxlns8_q43_lin_w8a8", "mxlns8_q43_eml_w8a8", "mxlns4_awq_w4a8", "nvlns4_awq_w4a8"):
            xq = quant_mxlns8_q4_3(xs, 32)
        else:
            raise ValueError(mode)
        return F.linear(xq, wq, b)

    def quant_bmm_along_last(t: torch.Tensor) -> torch.Tensor:
        """Quantize tensor along its contraction axis `-1` in the mode's native 8-bit activation format."""
        if mode == "fp16":
            return t.half().float()
        if mode == "fp8_e4m3_w8a8":
            st = t.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 448.0
            return quant_fp8_e4m3_tensor(t, st)
        if mode == "smoothquant_w8a8":
            st = t.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
            return torch.round(t / st).clamp(-127.0, 127.0) * st
        if mode == "mxint8_w8a8":
            return quant_mxint8(t, 32)
        if mode == "mxlns8_q34_w8a8":
            return quant_mxlns8_q3_4(t, 32)
        if mode in ("mxlns8_q43_lin_w8a8", "mxlns8_q43_eml_w8a8", "mxlns4_awq_w4a8", "nvlns4_awq_w4a8"):
            return quant_mxlns8_q4_3(t, 32)
        return quant_mxfp8_e4m3(t, 32)

    n_seqs = (len(eval_toks) - 1) // seq_len
    total_nll = 0.0
    total_correct = 0
    total_toks = 0
    mask = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool), diagonal=1)
    t0 = time.perf_counter()

    with torch.no_grad():
        for i in range(n_seqs):
            s0 = i * seq_len
            xb = eval_toks[s0 : s0 + seq_len].unsqueeze(0)
            yb = eval_toks[s0 + 1 : s0 + seq_len + 1]
            x = sd["wte.weight"][xb] + sd["wpe.weight"][torch.arange(seq_len)]
            for l in range(12):
                p = f"h.{l}."
                h1 = F.layer_norm(x, (768,), sd[p + "ln_1.weight"], sd[p + "ln_1.bias"], 1e-5)
                qkv = prep_and_linear(h1, sd[p + "attn.c_attn.weight"].T, sd[p + "attn.c_attn.bias"], p + "c_attn")
                q, k, v = qkv.split(768, dim=-1)
                # Q @ K^T contracts along head_dim=64 (axis -1 of both Q and K)
                q = quant_bmm_along_last(q.view(1, seq_len, 12, 64).transpose(1, 2))
                k = quant_bmm_along_last(k.view(1, seq_len, 12, 64).transpose(1, 2))
                v = v.view(1, seq_len, 12, 64).transpose(1, 2)
                sc = (q @ k.transpose(-2, -1)) * (1.0 / 8.0)
                sc = sc.masked_fill(mask, -1e4)
                if use_eml_nl:
                    ex = et.eml_exp_bf16(sc - sc.max(dim=-1, keepdim=True).values)
                    attn = ex / ex.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                else:
                    attn = F.softmax(sc, dim=-1)
                # Attn @ V contracts along seq_len=1024 (axis -1 of Attn, axis -2 of V -> transpose V to quantize along -1!)
                attn_q = quant_bmm_along_last(attn)
                v_q = quant_bmm_along_last(v.transpose(-1, -2)).transpose(-1, -2)
                a_out = (attn_q @ v_q).transpose(1, 2).contiguous().view(1, seq_len, 768)
                x = x + prep_and_linear(a_out, sd[p + "attn.c_proj.weight"].T, sd[p + "attn.c_proj.bias"], p + "c_proj")

                h2 = F.layer_norm(x, (768,), sd[p + "ln_2.weight"], sd[p + "ln_2.bias"], 1e-5)
                fc = prep_and_linear(h2, sd[p + "mlp.c_fc.weight"].T, sd[p + "mlp.c_fc.bias"], p + "c_fc")
                act = eml_gelu_bf16(fc) if use_eml_nl else (0.5 * fc * (1.0 + torch.tanh(0.7978845608 * (fc + 0.044715 * fc.pow(3)))))
                x = x + prep_and_linear(act, sd[p + "mlp.c_proj.weight"].T, sd[p + "mlp.c_proj.bias"], p + "mlp_proj")

            x = F.layer_norm(x, (768,), sd["ln_f.weight"], sd["ln_f.bias"], 1e-5)
            # 100% QUANTIZED INCLUDING `lm_head` (`wte.weight` [50257, 768])!
            logits = prep_and_linear(x, sd["wte.weight"], None, "lm_head").squeeze(0)
            total_nll += F.cross_entropy(logits, yb, reduction="sum").item()
            total_correct += int((logits.argmax(dim=-1) == yb).sum().item())
            total_toks += seq_len

    return math.exp(total_nll / total_toks), (100.0 * total_correct / total_toks), time.perf_counter() - t0


def main():
    print("=== Equal-Bit-Width Format Kill-Test: OpenAI GPT-2 (124M), 32,768 WikiText-2 Tokens ===")
    print("100% of linear layers INCLUDING `lm_head` (50,257x768, 31% MACs) and `QK^T`/`AV` are quantized!")
    print("Calibration: 2 x 1,024 = 2,048 full-context tokens strictly disjoint from the 32,768 test tokens.\n")

    sd = load_gpt2()
    all_toks = load_wikitext2_all_tokens()
    eval_toks = all_toks[: 32768 + 1]
    calib_toks = all_toks[-2048:]
    calib_in = collect_calib_inputs_2k(sd, calib_toks)

    configs = [
        ("fp16",                "Reference : FP16 (all layers incl. lm_head)"),
        # --- W8A8 Equal-Bit-Width Tier ---
        ("fp8_e4m3_w8a8",       "W8A8      : FP8 E4M3 (per-ch W / per-tok A, 4090 native)"),
        ("smoothquant_w8a8",    "W8A8      : SmoothQuant INT8 (alpha=0.5, 2k-tok calib)"),
        ("mxint8_w8a8",         "W8A8      : OCP MXINT8 (block=32, E8M0 shared scale)"),
        ("mxfp8_w8a8",          "W8A8      : OCP MXFP8 E4M3 (block=32, E8M0 shared scale)"),
        ("mxlns8_q34_w8a8",     "W8A8      : MXLNS8 Q3.4 (block=32, 16-entry LUT + EML)"),
        ("mxlns8_q43_lin_w8a8", "W8A8      : MXLNS8 Q4.3 (block=32, 8-entry LUT, FP32 NL)"),
        ("mxlns8_q43_eml_w8a8", "W8A8      : MXLNS8 Q4.3 (block=32, 8-entry LUT + BF16 EML)"),
        # --- W4A8 Equal-Bit-Width Tier ---
        ("gptq_awq_int4_w4a8",  "W4A8      : GPTQ+AWQ INT4 (block=32, FP16 sc) x MXFP8 A"),
        ("mxfp4_awq_w4a8",      "W4A8      : AWQ OCP MXFP4 E2M1 (block=32, E8M0) x MXFP8 A"),
        ("mxlns4_awq_w4a8",     "W4A8      : AWQ MXLNS4 (block=32, E8M0) x MXLNS8-Q4.3 A"),
        ("nvfp4_awq_w4a8",      "W4A8 (b16): AWQ NVFP4 E2M1 (block=16, FP8 sc) x MXFP8 A"),
        ("nvlns4_awq_w4a8",     "W4A8 (b16): AWQ NVLNS4 (block=16, FP8 sc) x MXLNS8-Q4.3 A"),
    ]

    print(f"  {'Format (100% MACs quantized incl. lm_head & BMM)':58s} | {'32k PPL':>8} | {'vs FP16':>8} | {'Top1 Acc':>8} | {'Time':>6}")
    print("  " + "-" * 102)
    ref_ppl = None
    for mkey, label in configs:
        ppl, acc, dt = eval_format_32k(sd, eval_toks, calib_in, mode=mkey, seq_len=1024)
        if mkey == "fp16":
            ref_ppl = ppl
        rel = (ppl / ref_ppl - 1.0) * 100.0
        print(f"  {label:58s} | {ppl:8.4f} | {rel:+7.2f}% | {acc:7.2f}% | {dt:5.1f}s")


if __name__ == "__main__":
    main()
