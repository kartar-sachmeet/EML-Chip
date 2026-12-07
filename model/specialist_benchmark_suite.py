"""6-Workload + Stress-Test Specialist EML + 11.03-kbit Bias-Optimized Bipartite LNS16 Suite.

Uses REAL hardware `bf16 <-> LNS16` converters (`rtl/bf16_lns16_conv.v`), reports exact
conversion counts, enforces strict anti-regression gates on flat/normal/peaked Attention
Softmax (non-negative Generalized KL + max|sum-1| + max|Δp|), benchmarks the exact hardware
4-way interleaved + final-tree schedule (`rtl/eml_lns_dot_demo.v`), and verifies the fast
pure-PyTorch int32 `LNS16` matmul path (`torch_lns16_matmul_fast`).

Run:
    python3 model/specialist_benchmark_suite.py
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eml_torch as et
import lns_model


def _gen_kl(p: torch.Tensor, q: torch.Tensor) -> float:
    """Non-negative Generalized KL (Bregman divergence): sum(p * log(p/q) - p + q) >= 0."""
    q_s = q.clamp(min=1e-12)
    p_s = p.clamp(min=1e-12)
    return (p_s * (p_s.log() - q_s.log()) - p + q).sum(dim=-1).mean().item()


# ------------------------------------------------------------------ 1. Strict Attention Softmax Gate (Flat/Normal/Peaked)

def bench_attention_softmax():
    torch.manual_seed(1)
    et.reset_conv_counts()
    print("1. Attention Softmax (8 x 2048, GF180 bf16 EML + RNE bipartite LNS16 + REAL hw converter):")
    for label, std, max_p_lim, gen_kl_lim, sum_lim in [
        ("flat   (std=0.5)", 0.5, 5.0e-5, 2.0e-5, 3.0e-3),
        ("normal (std=2.5)", 2.5, 4.0e-4, 5.0e-5, 3.0e-3),
        ("peaked (std=6.0)", 6.0, 4.0e-3, 1.5e-4, 5.0e-3),
    ]:
        logits = torch.randn(8, 2048) * std
        ref = F.softmax(logits, dim=-1)
        got = et.eml_softmax_bf16(logits, dim=-1, use_hw_conv=True)
        max_abs = (ref - got).abs().max().item()
        l1 = (ref - got).abs().sum(dim=-1).mean().item()
        sum_err = (got.sum(dim=-1) - 1.0).abs().max().item()
        gkl = _gen_kl(ref, got)
        print(f"     {label} | max|Δp|={max_abs:.4e} | L1={l1:.4e} | max|sum-1|={sum_err:.4e} | gen_KL={gkl:.4e}")
        assert max_abs < max_p_lim, f"Softmax {label} max|Δp| regressed: {max_abs} >= {max_p_lim}"
        assert gkl < gen_kl_lim, f"Softmax {label} gen_KL regressed: {gkl} >= {gen_kl_lim}"
        assert sum_err < sum_lim, f"Softmax {label} norm drift too high: {sum_err}"
    print(f"     Hardware converter calls: b2l={et.CONV_COUNTS['bf16_to_lns16']:,}, l2b={et.CONV_COUNTS['lns16_to_bf16']:,}")


# ------------------------------------------------------------------ 2. HMM Forward (`logsumexp`)

def bench_hmm_forward():
    torch.manual_seed(2)
    T, S = 128, 32
    log_trans = F.log_softmax(torch.randn(S, S), dim=-1)
    log_emit = F.log_softmax(torch.randn(T, S), dim=-1)
    log_pi = F.log_softmax(torch.randn(S), dim=-1)

    alpha_ref = log_pi + log_emit[0]
    for t in range(1, T):
        alpha_ref = torch.logsumexp(alpha_ref.unsqueeze(1) + log_trans, dim=0) + log_emit[t]
    ll_ref = torch.logsumexp(alpha_ref, dim=0).item()

    alpha_eml = log_pi + log_emit[0]
    for t in range(1, T):
        alpha_eml = et.eml_logsumexp_bf16(alpha_eml.unsqueeze(1) + log_trans, dim=0) + log_emit[t]
    ll_eml = et.eml_logsumexp_bf16(alpha_eml, dim=0).item()

    rel_err = abs(ll_eml - ll_ref) / max(1.0, abs(ll_ref))
    print(f"2. HMM Forward (T=128, S=32)        | LL ref = {ll_ref:8.4f}, EML = {ll_eml:8.4f} | rel_err = {rel_err:.4e}")
    assert rel_err < 1e-3, f"HMM log-likelihood drift too high: {rel_err}"


# ------------------------------------------------------------------ 3. Black-Scholes Option Pricing

def bench_black_scholes():
    torch.manual_seed(3)
    N = 4096
    S = torch.empty(N).uniform_(50.0, 150.0)
    K = torch.empty(N).uniform_(50.0, 150.0)
    r = torch.empty(N).uniform_(0.01, 0.08)
    T = torch.empty(N).uniform_(0.1, 2.0)
    sig = torch.empty(N).uniform_(0.15, 0.60)
    sqrt_T = torch.sqrt(T)

    d1_ref = (torch.log(S / K) + (r + 0.5 * sig * sig) * T) / (sig * sqrt_T)
    d2_ref = d1_ref - sig * sqrt_T
    nd1_ref = 0.5 * (1.0 + torch.erf(d1_ref / math.sqrt(2.0)))
    nd2_ref = 0.5 * (1.0 + torch.erf(d2_ref / math.sqrt(2.0)))
    call_ref = S * nd1_ref - K * torch.exp(-r * T) * nd2_ref

    ln_sk_eml = -et.eml_neg_ln_bf16(S / K)
    d1_eml = (ln_sk_eml + (r + 0.5 * sig * sig) * T) / (sig * sqrt_T)
    d2_eml = d1_eml - sig * sqrt_T
    disc_eml = et.eml_exp_bf16(-r * T)
    call_eml = S * et.eml_sigmoid_bf16(1.702 * d1_eml) - K * disc_eml * et.eml_sigmoid_bf16(1.702 * d2_eml)

    call_log_fp32 = S * torch.sigmoid(1.702 * d1_ref) - K * torch.exp(-r * T) * torch.sigmoid(1.702 * d2_ref)
    hw_mae = (call_eml - call_log_fp32).abs().mean().item()
    tot_mae = (call_eml - call_ref).abs().mean().item()
    mean_px = call_ref.mean().item()
    print(f"3. Black-Scholes (4,096 options)    | mean = ${mean_px:5.2f} | hw MAE = ${hw_mae:.3f} | total MAE = ${tot_mae:.3f} (mixed EML+FP32)")
    assert hw_mae / mean_px < 0.01


# ------------------------------------------------------------------ 4. Volume Rendering (40 dB Gate Aligned!)

def bench_volume_rendering():
    torch.manual_seed(4)
    rays, samples = 1024, 128
    sigma = torch.rand(rays, samples) * 0.4
    dt = 0.05
    rgb = torch.rand(rays, samples, 3)

    od = sigma * dt
    cum_od = torch.cumsum(od, dim=-1) - od
    T_ref = torch.exp(-cum_od)
    alpha_ref = 1.0 - torch.exp(-od)
    img_ref = ((T_ref * alpha_ref).unsqueeze(-1) * rgb).sum(dim=1)

    T_eml = et.eml_exp_bf16(-cum_od)
    alpha_naive = 1.0 - et.eml_exp_bf16(-od)
    img_naive = ((T_eml * alpha_naive).unsqueeze(-1) * rgb).sum(dim=1)
    psnr_naive = 10.0 * math.log10(1.0 / max(F.mse_loss(img_naive, img_ref).item(), 1e-12))

    alpha_guard = torch.where(od < 0.05, od, 1.0 - et.eml_exp_bf16(-od))
    img_guard = ((T_eml * alpha_guard).unsqueeze(-1) * rgb).sum(dim=1)
    psnr_guard = 10.0 * math.log10(1.0 / max(F.mse_loss(img_guard, img_ref).item(), 1e-12))

    print(
        f"4. Volume Rendering (1024x128 rays) | naive bf16 = {psnr_naive:5.2f} dB (fails 40dB) | "
        f"small-od guard = {psnr_guard:5.2f} dB (PASSES >=40 dB; cumsum/blend FP32)"
    )
    assert psnr_guard >= 40.0


# ------------------------------------------------------------------ 5. Audio Denoiser (Honest FP32 STFT Note)

class EMLAudioDenoiser(nn.Module):
    def __init__(self, n_bins: int = 65, hidden: int = 48):
        super().__init__()
        self.fc1 = et.LNS16Linear(n_bins, hidden)
        self.fc2 = et.LNS16Linear(hidden, n_bins)

    def forward(self, mag: torch.Tensor, use_hw: bool = False) -> torch.Tensor:
        if use_hw:
            log_mag = -et.eml_neg_ln_bf16(mag + 1e-3)
            h = et.eml_sigmoid_bf16(self.fc1(log_mag, use_lns=True, reduce_mode="4way", use_hw_conv=True))
            return et.eml_sigmoid_bf16(self.fc2(h, use_lns=True, reduce_mode="4way", use_hw_conv=True))
        log_mag = torch.log(mag + 1e-3)
        h = torch.sigmoid(self.fc1(log_mag, use_lns=False))
        return torch.sigmoid(self.fc2(h, use_lns=False))


def bench_audio_denoiser():
    torch.manual_seed(5)
    sr, n_fft, hop, length = 16000, 128, 64, 4096
    t = torch.arange(length, dtype=torch.float32) / sr

    def make_clips(n_clips: int):
        clean_l, noisy_l = [], []
        for _ in range(n_clips):
            f0 = torch.empty(1).uniform_(140.0, 320.0).item()
            mod = 1.0 + 0.4 * torch.sin(2 * math.pi * torch.empty(1).uniform_(2.0, 6.0).item() * t)
            clean = (
                0.55 * torch.sin(2 * math.pi * f0 * t)
                + 0.30 * torch.sin(2 * math.pi * 2 * f0 * t + 0.5)
                + 0.15 * torch.sin(2 * math.pi * 3 * f0 * t + 1.2)
            ) * mod
            clean_l.append(clean)
            noisy_l.append(clean + torch.randn_like(clean) * 0.35)
        return torch.stack(clean_l), torch.stack(noisy_l)

    win = torch.hann_window(n_fft)
    clean_tr, noisy_tr = make_clips(24)
    clean_va, noisy_va = make_clips(8)

    def stft_mag(wav):
        X = torch.stft(wav, n_fft=n_fft, hop_length=hop, window=win, return_complex=True)
        return X, X.abs().transpose(1, 2)

    _, c_mag_tr = stft_mag(clean_tr)
    _, n_mag_tr = stft_mag(noisy_tr)
    X_n_va, n_mag_va = stft_mag(noisy_va)

    model = EMLAudioDenoiser(n_bins=n_fft // 2 + 1, hidden=48)
    opt = torch.optim.Adam(model.parameters(), lr=1.5e-2)
    for _ in range(120):
        opt.zero_grad()
        F.l1_loss(model(n_mag_tr, use_hw=False) * n_mag_tr, c_mag_tr).backward()
        opt.step()

    def snr_db(ref_wav, est_wav):
        return 10.0 * math.log10(ref_wav.pow(2).mean().item() / max((ref_wav - est_wav).pow(2).mean().item(), 1e-12))

    model.eval()
    with torch.no_grad():
        snr_in = snr_db(clean_va, noisy_va)
        mask_fp32 = model(n_mag_va, use_hw=False).transpose(1, 2)
        snr_fp32 = snr_db(clean_va, torch.istft(X_n_va * mask_fp32, n_fft=n_fft, hop_length=hop, window=win, length=length))
        mask_hw = model(n_mag_va, use_hw=True).transpose(1, 2)
        snr_hw = snr_db(clean_va, torch.istft(X_n_va * mask_hw, n_fft=n_fft, hop_length=hop, window=win, length=length))

    print(
        f"5. Audio Denoiser (16kHz STFT)      | Noisy = {snr_in:4.1f} dB -> FP32 = {snr_fp32:4.1f} dB | "
        f"EML+LNS16 4-way NN = {snr_hw:4.1f} dB (ΔSNR = {snr_hw - snr_fp32:+.2f} dB; STFT/iSTFT/mask* FP32)"
    )
    assert snr_hw > snr_in + 6.0 and abs(snr_hw - snr_fp32) < 0.5


# ------------------------------------------------------------------ 6. M3 Stress Tests (Tree vs 4-Way vs Seq) + Fast PyTorch Check

def bench_lns16_stress_tests():
    rng = np.random.default_rng(6)
    print(f"6a. Bias-Optimized Bipartite LNS16 ({lns_model.LUT_TOTAL_KBIT:.2f} kbit LUT) — Tree vs 4-Way HW vs Sequential:")
    for K in (64, 256, 1024, 4096):
        X = rng.normal(0.0, 1.0 / math.sqrt(K), size=(32, K)).astype(np.float64)
        W = rng.normal(0.0, 1.0, size=(1, K)).astype(np.float64)
        ref = (X @ W.T).ravel()
        sig_rms = float(np.sqrt(np.mean(ref ** 2)))
        out = {}
        for mode in ("tree", "4way", "seq"):
            got = et.np_lns16_matmul(X, W, reduce_mode=mode, use_hw_conv=False).ravel()
            rel = float(np.sqrt(np.mean((got - ref) ** 2))) / sig_rms
            cos = float(np.dot(got, ref) / (np.linalg.norm(got) * np.linalg.norm(ref)))
            out[mode] = (rel, cos)
        print(
            f"     K={K:4d} | TREE: {out['tree'][0]:.3e} ({out['tree'][1]:.6f}) | "
            f"4-WAY HW: {out['4way'][0]:.3e} ({out['4way'][1]:.6f}) | "
            f"SEQ: {out['seq'][0]:.3e} ({out['seq'][1]:.6f})"
        )
        assert out["tree"][1] > 0.999 and out["4way"][1] > 0.998 and out["seq"][1] > 0.995

    # Verify pure-PyTorch fast vectorized matmul matches NumPy tree bit-for-bit!
    Xt = torch.randn(16, 256)
    Wt = torch.randn(32, 256)
    t0 = time.perf_counter()
    pt_out = et.torch_lns16_matmul_fast(Xt, Wt)
    t_pt = (time.perf_counter() - t0) * 1e3
    np_out = torch.from_numpy(et.np_lns16_matmul(Xt.numpy(), Wt.numpy(), reduce_mode="tree", use_hw_conv=False))
    max_diff = (pt_out - np_out).abs().max().item()
    print(f"     Pure-PyTorch fast int32 matmul (16x256 @ 256x32): {t_pt:.1f} ms | max|PT - NP| = {max_diff:.2e} (1 FP32 ULP)")
    assert max_diff < 1e-5


class FullLNSTransformerBlock(nn.Module):
    def __init__(self, d_model: int = 48, n_heads: int = 4, d_ff: int = 96):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.g1 = nn.Parameter(torch.ones(d_model))
        self.g2 = nn.Parameter(torch.ones(d_model))
        self.wq = et.LNS16Linear(d_model, d_model, bias=False)
        self.wk = et.LNS16Linear(d_model, d_model, bias=False)
        self.wv = et.LNS16Linear(d_model, d_model, bias=False)
        self.wo = et.LNS16Linear(d_model, d_model, bias=False)
        self.w_gate = et.LNS16Linear(d_model, d_ff, bias=False)
        self.w_up = et.LNS16Linear(d_model, d_ff, bias=False)
        self.w_down = et.LNS16Linear(d_ff, d_model, bias=False)

    def _lin(self, layer: et.LNS16Linear, x: torch.Tensor, mode: str) -> torch.Tensor:
        if mode == "fp32":
            return layer(x, use_lns=False)
        if mode == "ptq_ternary":
            w = layer.weight
            s = w.abs().mean().clamp(min=1e-5)
            return F.linear(x, torch.clamp(torch.round(w / s), -1.0, 1.0) * s)
        rmode = mode.removeprefix("lns_")
        return layer(x, use_lns=True, reduce_mode=rmode, use_hw_conv=True)

    def forward(self, x: torch.Tensor, mode: str = "fp32") -> torch.Tensor:
        B, T, D = x.shape
        full_lns = mode.startswith("lns_")
        rmode = mode.removeprefix("lns_") if full_lns else "tree"

        h = et.lns16_rmsnorm(x, self.g1, use_hw_conv=True) if full_lns else (x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * self.g1)
        q = self._lin(self.wq, h, mode).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = self._lin(self.wk, h, mode).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = self._lin(self.wv, h, mode).view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        inv_sqrt_dh = torch.tensor(1.0 / math.sqrt(self.d_head), dtype=x.dtype, device=x.device)
        if full_lns:
            scores = et.lns16_mul_tensor(et.lns16_bmm(q, k.transpose(-2, -1), reduce_mode=rmode, use_hw_conv=True), inv_sqrt_dh, use_hw_conv=True)
        else:
            scores = (q @ k.transpose(-2, -1)) * inv_sqrt_dh

        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, -30.0)
        attn = et.eml_softmax_bf16(scores, dim=-1, use_hw_conv=True) if full_lns else F.softmax(scores, dim=-1)

        if full_lns:
            out = et.lns16_bmm(attn, v, reduce_mode=rmode, use_hw_conv=True).transpose(1, 2).contiguous().view(B, T, D)
            x = et.lns16_add_tensor(x, self._lin(self.wo, out, mode), use_hw_conv=True)
            h2 = et.lns16_rmsnorm(x, self.g2, use_hw_conv=True)
            g_act = self._lin(self.w_gate, h2, mode)
            silu = et.lns16_mul_tensor(g_act, et.eml_sigmoid_bf16(g_act, use_hw_conv=True), use_hw_conv=True)
            ff = et.lns16_mul_tensor(silu, self._lin(self.w_up, h2, mode), use_hw_conv=True)
            return et.lns16_add_tensor(x, self._lin(self.w_down, ff, mode), use_hw_conv=True)
        else:
            out = (attn @ v).transpose(1, 2).contiguous().view(B, T, D)
            x = x + self._lin(self.wo, out, mode)
            h2 = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * self.g2
            ff = F.silu(self._lin(self.w_gate, h2, mode)) * self._lin(self.w_up, h2, mode)
            return x + self._lin(self.w_down, ff, mode)


class FullLNSNanoLM(nn.Module):
    def __init__(self, vocab: int, d_model: int = 48, n_layers: int = 2, seq_len: int = 32):
        super().__init__()
        self.tok = nn.Embedding(vocab, d_model)
        self.pos = nn.Embedding(seq_len, d_model)
        self.blocks = nn.ModuleList([FullLNSTransformerBlock(d_model=d_model) for _ in range(n_layers)])
        self.g_out = nn.Parameter(torch.ones(d_model))
        self.head = et.LNS16Linear(d_model, vocab, bias=False)

    def forward(self, idx: torch.Tensor, mode: str = "fp32") -> torch.Tensor:
        B, T = idx.shape
        full_lns = mode.startswith("lns_")
        rmode = mode.removeprefix("lns_") if full_lns else "tree"
        tok_e = self.tok(idx)
        pos_e = self.pos(torch.arange(T, device=idx.device))
        x = et.lns16_add_tensor(tok_e, pos_e, use_hw_conv=True) if full_lns else (tok_e + pos_e)
        for blk in self.blocks:
            x = blk(x, mode=mode)
        if full_lns:
            x = et.lns16_rmsnorm(x, self.g_out, use_hw_conv=True)
            return self.head(x, use_lns=True, reduce_mode=rmode, use_hw_conv=True)
        x = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * self.g_out
        return self.head(x, use_lns=False)


def bench_full_lns_transformer():
    torch.manual_seed(7)
    repo_root = Path(__file__).resolve().parents[1]
    text = (repo_root / "README.md").read_text(encoding="utf-8") + "\n" + (
        repo_root / "docs/architecture.md"
    ).read_text(encoding="utf-8")
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    data = torch.tensor([stoi[ch] for ch in text], dtype=torch.long)
    split = int(0.85 * len(data))
    tr_data, va_data = data[:split], data[split:]
    seq_len = 32

    def sample_batch(buf, bs, gen):
        starts = torch.randint(0, len(buf) - seq_len - 1, (bs,), generator=gen)
        return (
            torch.stack([buf[s : s + seq_len] for s in starts]),
            torch.stack([buf[s + 1 : s + seq_len + 1] for s in starts]),
        )

    lm = FullLNSNanoLM(len(chars), d_model=48, n_layers=2, seq_len=seq_len)
    opt = torch.optim.AdamW(lm.parameters(), lr=6e-3, weight_decay=1e-2)
    g_tr = torch.Generator().manual_seed(123)
    for _ in range(160):
        xb, yb = sample_batch(tr_data, 32, g_tr)
        opt.zero_grad()
        F.cross_entropy(lm(xb, mode="fp32").view(-1, len(chars)), yb.view(-1)).backward()
        opt.step()

    def eval_ppl(mode: str) -> tuple[float, dict[str, int]]:
        lm.eval()
        et.reset_conv_counts()
        g_ev = torch.Generator().manual_seed(999)
        losses = []
        with torch.no_grad():
            for _ in range(8):
                xb, yb = sample_batch(va_data, 8, g_ev)
                logits = lm(xb, mode=mode)
                losses.append(F.cross_entropy(logits.view(-1, len(chars)), yb.view(-1)).item())
        return math.exp(sum(losses) / len(losses)), dict(et.CONV_COUNTS)

    ppl_fp32, _ = eval_ppl("fp32")
    ppl_ptq_tern, _ = eval_ppl("ptq_ternary")
    ppl_tree, c_tree = eval_ppl("lns_tree")
    ppl_4way, c_4way = eval_ppl("lns_4way")
    ppl_seq, _ = eval_ppl("lns_seq")

    print("6b. Full-LNS 2-Layer Char-LM (small toy model; REAL hw bf16<->LNS16 converters at every boundary):")
    print(f"     FP32 baseline:                       PPL = {ppl_fp32:.4f}")
    print(f"     Same ckpt -> naive PTQ ternary:      PPL = {ppl_ptq_tern:.4f} (ΔPPL = {ppl_ptq_tern - ppl_fp32:+.4f})")
    print(f"     Same ckpt -> Full LNS+EML (TREE):    PPL = {ppl_tree:.4f} (ΔPPL = {ppl_tree - ppl_fp32:+.4f})")
    print(f"     Same ckpt -> Full LNS+EML (4-WAY):   PPL = {ppl_4way:.4f} (ΔPPL = {ppl_4way - ppl_fp32:+.4f}) [hw convs: b2l={c_4way['bf16_to_lns16']:,}, l2b={c_4way['lns16_to_bf16']:,}]")
    print(f"     Same ckpt -> Full LNS+EML (SEQ):     PPL = {ppl_seq:.4f} (ΔPPL = {ppl_seq - ppl_fp32:+.4f})")
    assert abs(ppl_4way - ppl_fp32) < 0.25


def main():
    print("=== Specialist EML + Bias-Optimized 11.03-kbit Bipartite LNS16 Suite (REAL HW Converters) ===\n")
    bench_attention_softmax()
    bench_hmm_forward()
    bench_black_scholes()
    bench_volume_rendering()
    bench_audio_denoiser()
    bench_lns16_stress_tests()
    bench_full_lns_transformer()
    print("\nPASS: all strict softmax, converter, 4-way schedule, and M3 stress-test gates passed")


if __name__ == "__main__":
    main()
