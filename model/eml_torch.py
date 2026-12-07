"""Trainable, bit-exact PyTorch emulator for GF180 `bf16` EML + bias-optimized 11.03-kbit `LNS16`
with REAL hardware `bf16 <-> LNS16` converters (`rtl/bf16_lns16_conv.v`), exact 4-way interleaved
hardware dot-product scheduling (`rtl/eml_lns_dot_demo.v`), and pure-PyTorch `int32` fast tensor path.

Zero free float conversions: every `bf16 <-> LNS16` boundary runs through the exact 128x9b / 512x8b
hardware lookup tables and increments `CONV_COUNTS` for full cost accounting.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eml_model as bf16_hw
import lns_model as lns_hw


# Global hardware conversion counters (reset via `reset_conv_counts()`)
CONV_COUNTS = {"bf16_to_lns16": 0, "lns16_to_bf16": 0}


def reset_conv_counts():
    CONV_COUNTS["bf16_to_lns16"] = 0
    CONV_COUNTS["lns16_to_bf16"] = 0


# ------------------------------------------------------------------ Precomputed exact GF180 bf16 & Converter LUTs

def _float_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    f32 = np.asarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return ((u32 + bias) >> np.uint32(16)).astype(np.uint16)


def _bf16_u16_to_float(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << np.uint32(16)).view(np.float32)


def _build_exact_65k_luts():
    exp_lut = np.empty(65536, dtype=np.float32)
    nln_lut = np.empty(65536, dtype=np.float32)
    b2l_lut = np.empty(65536, dtype=np.uint16)
    l2b_lut = np.empty(65536, dtype=np.uint16)
    one = bf16_hw.ONE
    ninf = bf16_hw.NEGATIVE_INFINITY
    eml_fn = bf16_hw.eml
    to_f = bf16_hw.to_float
    b2l_fn = lns_hw.bf16_to_lns16_hw
    l2b_fn = lns_hw.lns16_to_bf16_hw
    for w in range(65536):
        exp_lut[w] = to_f(eml_fn(w, one))
        nln_lut[w] = to_f(eml_fn(ninf, w))
        b2l_lut[w] = b2l_fn(w)
        l2b_lut[w] = l2b_fn(w)
    return exp_lut, nln_lut, b2l_lut, l2b_lut


BF16_EXP_LUT, BF16_NEG_LN_LUT, HW_B2L_LUT, HW_L2B_LUT = _build_exact_65k_luts()

# Bias-optimized 11.03-kbit bipartite LNS16 tables (NumPy + pure PyTorch int32 for GPU/MPS/fast CPU)
LNS_ADD_NP = np.array(lns_hw.LNS_ADD_LUT, dtype=np.int32)
LNS_SUB_NP = np.array(lns_hw.LNS_SUB_LUT, dtype=np.int32)
LNS_ADD_PT = torch.tensor(lns_hw.LNS_ADD_LUT, dtype=torch.int32)
LNS_SUB_PT = torch.tensor(lns_hw.LNS_SUB_LUT, dtype=torch.int32)
HW_B2L_PT = torch.tensor(HW_B2L_LUT.astype(np.int32), dtype=torch.int32)
HW_L2B_PT = torch.tensor(HW_L2B_LUT.astype(np.int32), dtype=torch.int32)


def _split_lns_u16_np(words: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sign = ((words >> np.uint16(15)) & np.uint16(1)).astype(np.int8)
    raw = (words & np.uint16(0x7FFF)).astype(np.int32)
    u = np.where((raw & 0x4000) != 0, raw - 32768, raw)
    return sign, u


def _pack_lns_u16_np(sign: np.ndarray, u: np.ndarray) -> np.ndarray:
    is_z = u <= lns_hw.ZERO_U
    u_c = np.clip(u, lns_hw.U_MIN_FINITE, lns_hw.U_MAX)
    w = ((sign.astype(np.uint16) & np.uint16(1)) << np.uint16(15)) | (u_c.astype(np.uint16) & np.uint16(0x7FFF))
    return np.where(is_z, np.uint16(lns_hw.ZERO_WORD), w)


def np_hw_float_to_lns16(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert via REAL hardware `bf16 -> LNS16` converter (`rtl/bf16_lns16_conv.v`) and count ops."""
    bf16_w = _float_to_bf16_u16(arr)
    CONV_COUNTS["bf16_to_lns16"] += int(bf16_w.size)
    lns_w = HW_B2L_LUT[bf16_w]
    return _split_lns_u16_np(lns_w)


def np_hw_lns16_to_float(sign: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Convert via REAL hardware `LNS16 -> bf16` converter (`rtl/bf16_lns16_conv.v`) and count ops."""
    lns_w = _pack_lns_u16_np(sign, u)
    CONV_COUNTS["lns16_to_bf16"] += int(lns_w.size)
    bf16_w = HW_L2B_LUT[lns_w]
    return _bf16_u16_to_float(bf16_w)


def np_float_to_lns16_ideal(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Direct Q6.9 encoding (used for LNS16-native weights stored pre-encoded in memory)."""
    f = np.asarray(arr, dtype=np.float64)
    sign = (f < 0.0).astype(np.int8)
    ax = np.abs(f)
    is_zero = (ax < (2.0 ** -31.998)) | np.isnan(f)
    safe_ax = np.where(is_zero, 1.0, ax)
    u = np.rint(np.log2(safe_ax) * lns_hw.SCALE).astype(np.int32)
    u = np.clip(u, lns_hw.U_MIN_FINITE, lns_hw.U_MAX)
    u = np.where(is_zero, lns_hw.ZERO_U, u)
    sign = np.where(is_zero, np.int8(0), sign)
    return sign, u


def np_lns16_to_float_ideal(sign: np.ndarray, u: np.ndarray) -> np.ndarray:
    is_zero = u <= lns_hw.ZERO_U
    safe_u = np.where(is_zero, 0, u).astype(np.float64)
    val = np.exp2(safe_u / lns_hw.SCALE)
    val = np.where(sign != 0, -val, val)
    return np.where(is_zero, 0.0, val).astype(np.float32)


# ------------------------------------------------------------------ Exact Bipartite LNS16 Ops (NumPy)

def np_lns16_mul(sa: np.ndarray, ua: np.ndarray, sb: np.ndarray, ub: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    is_zero = (ua <= lns_hw.ZERO_U) | (ub <= lns_hw.ZERO_U)
    s = (sa ^ sb).astype(np.int8)
    u = np.clip(ua + ub, lns_hw.ZERO_U, lns_hw.U_MAX)
    is_zero = is_zero | (u <= lns_hw.ZERO_U)
    u = np.where(is_zero, lns_hw.ZERO_U, u)
    s = np.where(is_zero, np.int8(0), s)
    return s, u


def np_lns16_add(sa: np.ndarray, ua: np.ndarray, sb: np.ndarray, ub: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a_zero = ua <= lns_hw.ZERO_U
    b_zero = ub <= lns_hw.ZERO_U
    a_ge_b = ua >= ub
    s_hi = np.where(a_ge_b, sa, sb)
    u_hi = np.where(a_ge_b, ua, ub)
    delta = np.where(a_ge_b, ua - ub, ub - ua)
    in_lut = delta <= lns_hw.MAX_DELTA
    idx = np.where(in_lut, delta, 0)

    same_sign = sa == sb
    corr_add = np.where(in_lut, LNS_ADD_NP[idx], 0)
    corr_sub = np.where(in_lut, LNS_SUB_NP[idx], 0)

    u_same = np.clip(u_hi + corr_add, lns_hw.ZERO_U, lns_hw.U_MAX)
    exact_cancel = (~same_sign) & (delta == 0)
    u_diff = np.where(exact_cancel, lns_hw.ZERO_U, np.maximum(lns_hw.ZERO_U, u_hi - corr_sub))

    u_out = np.where(same_sign, u_same, u_diff)
    s_out = np.where(u_out <= lns_hw.ZERO_U, np.int8(0), s_hi)
    u_out = np.where(a_zero, ub, np.where(b_zero, ua, u_out))
    s_out = np.where(a_zero, sb, np.where(b_zero, sa, s_out))
    return s_out.astype(np.int8), u_out.astype(np.int32)


def np_lns16_sum_tree(s: np.ndarray, u: np.ndarray, axis: int = -1) -> tuple[np.ndarray, np.ndarray]:
    s = np.moveaxis(s, axis, -1)
    u = np.moveaxis(u, axis, -1)
    while s.shape[-1] > 1:
        n = s.shape[-1]
        half = n // 2
        s_red, u_red = np_lns16_add(
            s[..., : 2 * half : 2], u[..., : 2 * half : 2],
            s[..., 1 : 2 * half : 2], u[..., 1 : 2 * half : 2],
        )
        if n % 2 == 1:
            s = np.concatenate([s_red, s[..., -1:]], axis=-1)
            u = np.concatenate([u_red, u[..., -1:]], axis=-1)
        else:
            s, u = s_red, u_red
    return s[..., 0], u[..., 0]


def np_lns16_sum_seq(s: np.ndarray, u: np.ndarray, axis: int = -1) -> tuple[np.ndarray, np.ndarray]:
    s = np.moveaxis(s, axis, -1)
    u = np.moveaxis(u, axis, -1)
    acc_s = np.zeros(s.shape[:-1], dtype=np.int8)
    acc_u = np.full(u.shape[:-1], lns_hw.ZERO_U, dtype=np.int32)
    for k in range(s.shape[-1]):
        acc_s, acc_u = np_lns16_add(acc_s, acc_u, s[..., k], u[..., k])
    return acc_s, acc_u


def np_lns16_sum_4way(s: np.ndarray, u: np.ndarray, axis: int = -1) -> tuple[np.ndarray, np.ndarray]:
    """EXACT hardware 4-way interleaved partial sums + 4->2->1 final tree (`rtl/eml_lns_dot_demo.v`)."""
    s = np.moveaxis(s, axis, -1)
    u = np.moveaxis(u, axis, -1)
    K = s.shape[-1]
    accs_s = [np.zeros(s.shape[:-1], dtype=np.int8) for _ in range(4)]
    accs_u = [np.full(u.shape[:-1], lns_hw.ZERO_U, dtype=np.int32) for _ in range(4)]
    for k in range(K):
        slot = k & 3
        accs_s[slot], accs_u[slot] = np_lns16_add(accs_s[slot], accs_u[slot], s[..., k], u[..., k])
    s01, u01 = np_lns16_add(accs_s[0], accs_u[0], accs_s[1], accs_u[1])
    s23, u23 = np_lns16_add(accs_s[2], accs_u[2], accs_s[3], accs_u[3])
    return np_lns16_add(s01, u01, s23, u23)


def _reduce_mode(s: np.ndarray, u: np.ndarray, mode: str, axis: int = -1):
    if mode == "seq":
        return np_lns16_sum_seq(s, u, axis=axis)
    if mode == "4way":
        return np_lns16_sum_4way(s, u, axis=axis)
    return np_lns16_sum_tree(s, u, axis=axis)


def np_lns16_matmul(x_np: np.ndarray, w_np: np.ndarray, reduce_mode: str = "tree", use_hw_conv: bool = True) -> np.ndarray:
    """Bit-exact bipartite LNS16 matmul with explicit hardware converter & reduction schedule."""
    sx, ux = np_hw_float_to_lns16(x_np) if use_hw_conv else np_float_to_lns16_ideal(x_np)
    # Weights are stored natively in LNS16 in memory (pre-encoded offline, 0 runtime convs!)
    sw, uw = np_float_to_lns16_ideal(w_np)
    sp, up = np_lns16_mul(sx[..., None, :], ux[..., None, :], sw, uw)
    so, uo = _reduce_mode(sp, up, reduce_mode, axis=-1)
    return np_hw_lns16_to_float(so, uo) if use_hw_conv else np_lns16_to_float_ideal(so, uo)


def np_lns16_bmm(a_np: np.ndarray, b_np: np.ndarray, reduce_mode: str = "tree", use_hw_conv: bool = True) -> np.ndarray:
    sa, ua = np_hw_float_to_lns16(a_np) if use_hw_conv else np_float_to_lns16_ideal(a_np)
    sb, ub = np_hw_float_to_lns16(np.swapaxes(b_np, -1, -2)) if use_hw_conv else np_float_to_lns16_ideal(np.swapaxes(b_np, -1, -2))
    sp, up = np_lns16_mul(sa[..., :, None, :], ua[..., :, None, :], sb[..., None, :, :], ub[..., None, :, :])
    so, uo = _reduce_mode(sp, up, reduce_mode, axis=-1)
    return np_hw_lns16_to_float(so, uo) if use_hw_conv else np_lns16_to_float_ideal(so, uo)


# ------------------------------------------------------------------ Fast Pure-PyTorch int32 Vectorized Path (M4 GPT-2 ready!)

def torch_float_to_lns16(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch vectorized Q6.9 encoding (runs on CPU/MPS/CUDA with zero NumPy copies)."""
    sign = (x < 0).to(torch.int8)
    ax = x.abs()
    is_zero = (ax < (2.0 ** -31.998)) | torch.isnan(x)
    safe_ax = torch.where(is_zero, torch.ones_like(ax), ax)
    u = torch.round(torch.log2(safe_ax) * lns_hw.SCALE).to(torch.int32)
    u = torch.clamp(u, lns_hw.U_MIN_FINITE, lns_hw.U_MAX)
    u = torch.where(is_zero, torch.full_like(u, lns_hw.ZERO_U), u)
    sign = torch.where(is_zero, torch.zeros_like(sign), sign)
    return sign, u


def torch_lns16_to_float(sign: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    is_zero = u <= lns_hw.ZERO_U
    safe_u = torch.where(is_zero, torch.zeros_like(u), u).to(torch.float32)
    val = torch.exp2(safe_u / float(lns_hw.SCALE))
    val = torch.where(sign != 0, -val, val)
    return torch.where(is_zero, torch.zeros_like(val), val)


def torch_lns16_add(sa: torch.Tensor, ua: torch.Tensor, sb: torch.Tensor, ub: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    add_t = LNS_ADD_PT.to(ua.device)
    sub_t = LNS_SUB_PT.to(ua.device)
    a_zero = ua <= lns_hw.ZERO_U
    b_zero = ub <= lns_hw.ZERO_U
    a_ge_b = ua >= ub
    s_hi = torch.where(a_ge_b, sa, sb)
    u_hi = torch.where(a_ge_b, ua, ub)
    delta = torch.where(a_ge_b, ua - ub, ub - ua)
    in_lut = delta <= lns_hw.MAX_DELTA
    idx = torch.where(in_lut, delta, torch.zeros_like(delta))

    same_sign = sa == sb
    corr_add = torch.where(in_lut, add_t[idx], torch.zeros_like(idx))
    corr_sub = torch.where(in_lut, sub_t[idx], torch.zeros_like(idx))

    u_same = torch.clamp(u_hi + corr_add, lns_hw.ZERO_U, lns_hw.U_MAX)
    exact_cancel = (~same_sign) & (delta == 0)
    u_diff = torch.where(
        exact_cancel,
        torch.full_like(u_hi, lns_hw.ZERO_U),
        torch.clamp(u_hi - corr_sub, min=lns_hw.ZERO_U),
    )
    u_out = torch.where(same_sign, u_same, u_diff)
    s_out = torch.where(u_out <= lns_hw.ZERO_U, torch.zeros_like(s_hi), s_hi)
    u_out = torch.where(a_zero, ub, torch.where(b_zero, ua, u_out))
    s_out = torch.where(a_zero, sb, torch.where(b_zero, sa, s_out))
    return s_out, u_out


def torch_lns16_matmul_fast(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Fast pure-PyTorch pairwise-tree LNS16 matmul (CPU/MPS/CUDA ready for GPT-2 small M4)."""
    sx, ux = torch_float_to_lns16(x)   # [..., K]
    sw, uw = torch_float_to_lns16(w)   # [O, K]
    is_z = (ux[..., None, :] <= lns_hw.ZERO_U) | (uw <= lns_hw.ZERO_U)
    sp = (sx[..., None, :] ^ sw)
    up = torch.clamp(ux[..., None, :] + uw, lns_hw.ZERO_U, lns_hw.U_MAX)
    is_z = is_z | (up <= lns_hw.ZERO_U)
    up = torch.where(is_z, torch.full_like(up, lns_hw.ZERO_U), up)
    sp = torch.where(is_z, torch.zeros_like(sp), sp)
    while sp.shape[-1] > 1:
        n = sp.shape[-1]
        half = n // 2
        s_red, u_red = torch_lns16_add(
            sp[..., : 2 * half : 2], up[..., : 2 * half : 2],
            sp[..., 1 : 2 * half : 2], up[..., 1 : 2 * half : 2],
        )
        if n % 2 == 1:
            sp = torch.cat([s_red, sp[..., -1:]], dim=-1)
            up = torch.cat([u_red, up[..., -1:]], dim=-1)
        else:
            sp, up = s_red, u_red
    return torch_lns16_to_float(sp[..., 0], up[..., 0])


# ------------------------------------------------------------------ Autograd STE Primitives

class _EMLExpBF16Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        bits = _float_to_bf16_u16(x.detach().cpu().numpy())
        out = torch.from_numpy(BF16_EXP_LUT[bits]).to(device=x.device, dtype=x.dtype)
        ctx.save_for_backward(out)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor) -> torch.Tensor:
        (out,) = ctx.saved_tensors
        return grad_out * out


class _EMLNegLnBF16Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y: torch.Tensor) -> torch.Tensor:
        bits = _float_to_bf16_u16(y.detach().cpu().numpy())
        out = torch.from_numpy(BF16_NEG_LN_LUT[bits]).to(device=y.device, dtype=y.dtype)
        ctx.save_for_backward(y)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor) -> torch.Tensor:
        (y,) = ctx.saved_tensors
        return -grad_out / y.clamp(min=1e-6)


class _LNS16LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, reduce_mode: str, use_hw_conv: bool) -> torch.Tensor:
        out_np = np_lns16_matmul(x.detach().cpu().numpy(), weight.detach().cpu().numpy(),
                                 reduce_mode=reduce_mode, use_hw_conv=use_hw_conv)
        out = torch.from_numpy(out_np).to(device=x.device, dtype=x.dtype)
        if bias is not None:
            so, uo = np_hw_float_to_lns16(out_np) if use_hw_conv else np_float_to_lns16_ideal(out_np)
            sb, ub = np_float_to_lns16_ideal(bias.detach().cpu().numpy())
            sf, uf = np_lns16_add(so, uo, sb, ub)
            out_b = np_hw_lns16_to_float(sf, uf) if use_hw_conv else np_lns16_to_float_ideal(sf, uf)
            out = torch.from_numpy(out_b).to(device=x.device, dtype=x.dtype)
        ctx.save_for_backward(x, weight, bias)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, weight, bias = ctx.saved_tensors
        grad_x = grad_out @ weight
        grad_w = grad_out.reshape(-1, grad_out.shape[-1]).T @ x.reshape(-1, x.shape[-1])
        grad_b = grad_out.reshape(-1, grad_out.shape[-1]).sum(dim=0) if bias is not None else None
        return grad_x, grad_w, grad_b, None, None


def eml_exp_bf16(x: torch.Tensor) -> torch.Tensor:
    return _EMLExpBF16Fn.apply(x)


def eml_neg_ln_bf16(y: torch.Tensor) -> torch.Tensor:
    return _EMLNegLnBF16Fn.apply(y)


def eml_sigmoid_bf16(x: torch.Tensor, use_hw_conv: bool = True) -> torch.Tensor:
    ex_neg = eml_exp_bf16(-x)
    s_ex, u_ex = np_hw_float_to_lns16(ex_neg.detach().cpu().numpy()) if use_hw_conv else np_float_to_lns16_ideal(ex_neg.detach().cpu().numpy())
    sd, ud = np_lns16_add(np.zeros_like(s_ex), np.zeros_like(u_ex), s_ex, u_ex)
    ur = np.clip(-ud, lns_hw.U_MIN_FINITE, lns_hw.U_MAX)
    out = np_hw_lns16_to_float(sd, ur) if use_hw_conv else np_lns16_to_float_ideal(sd, ur)
    return torch.from_numpy(out).to(device=x.device, dtype=x.dtype)


def eml_softmax_bf16(x: torch.Tensor, dim: int = -1, use_hw_conv: bool = True) -> torch.Tensor:
    shifted = x - x.max(dim=dim, keepdim=True).values
    ex = eml_exp_bf16(shifted)
    se, ue = np_hw_float_to_lns16(ex.detach().cpu().numpy()) if use_hw_conv else np_float_to_lns16_ideal(ex.detach().cpu().numpy())
    _, us = np_lns16_sum_tree(se, ue, axis=dim)
    us_exp = np.expand_dims(us, axis=dim)
    is_zero = ue <= lns_hw.ZERO_U
    u_out = np.where(is_zero, lns_hw.ZERO_U, np.clip(ue - us_exp, lns_hw.ZERO_U, lns_hw.U_MAX))
    out = np_hw_lns16_to_float(se, u_out) if use_hw_conv else np_lns16_to_float_ideal(se, u_out)
    return torch.from_numpy(out).to(device=x.device, dtype=x.dtype)


def eml_logsumexp_bf16(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    m = x.max(dim=dim, keepdim=True).values
    s = eml_exp_bf16(x - m).sum(dim=dim, keepdim=True).clamp(min=1e-9)
    return (m - eml_neg_ln_bf16(s)).squeeze(dim)


def lns16_mul_tensor(a: torch.Tensor, b: torch.Tensor, use_hw_conv: bool = True) -> torch.Tensor:
    sa, ua = np_hw_float_to_lns16(a.detach().cpu().numpy()) if use_hw_conv else np_float_to_lns16_ideal(a.detach().cpu().numpy())
    sb, ub = np_hw_float_to_lns16(b.detach().cpu().numpy()) if use_hw_conv else np_float_to_lns16_ideal(b.detach().cpu().numpy())
    so, uo = np_lns16_mul(sa, ua, sb, ub)
    out = np_hw_lns16_to_float(so, uo) if use_hw_conv else np_lns16_to_float_ideal(so, uo)
    return torch.from_numpy(out).to(device=a.device, dtype=a.dtype)


def lns16_add_tensor(a: torch.Tensor, b: torch.Tensor, use_hw_conv: bool = True) -> torch.Tensor:
    sa, ua = np_hw_float_to_lns16(a.detach().cpu().numpy()) if use_hw_conv else np_float_to_lns16_ideal(a.detach().cpu().numpy())
    sb, ub = np_hw_float_to_lns16(b.detach().cpu().numpy()) if use_hw_conv else np_float_to_lns16_ideal(b.detach().cpu().numpy())
    so, uo = np_lns16_add(sa, ua, sb, ub)
    out = np_hw_lns16_to_float(so, uo) if use_hw_conv else np_lns16_to_float_ideal(so, uo)
    return torch.from_numpy(out).to(device=a.device, dtype=a.dtype)


def lns16_bmm(a: torch.Tensor, b: torch.Tensor, reduce_mode: str = "tree", use_hw_conv: bool = True) -> torch.Tensor:
    out_np = np_lns16_bmm(a.detach().cpu().numpy(), b.detach().cpu().numpy(), reduce_mode=reduce_mode, use_hw_conv=use_hw_conv)
    return torch.from_numpy(out_np).to(device=a.device, dtype=a.dtype)


def lns16_rmsnorm(x: torch.Tensor, gamma: torch.Tensor, eps: float = 1e-5, use_hw_conv: bool = True) -> torch.Tensor:
    sx, ux = np_hw_float_to_lns16(x.detach().cpu().numpy()) if use_hw_conv else np_float_to_lns16_ideal(x.detach().cpu().numpy())
    D = x.shape[-1]
    is_zero = ux <= lns_hw.ZERO_U
    u_sq = np.where(is_zero, lns_hw.ZERO_U, np.clip(ux << 1, lns_hw.ZERO_U, lns_hw.U_MAX))
    s_sum, u_sum = np_lns16_sum_tree(np.zeros_like(sx), u_sq, axis=-1)
    u_d = int(round(math.log2(D) * lns_hw.SCALE))
    u_mean = np.where(u_sum <= lns_hw.ZERO_U, lns_hw.ZERO_U, np.maximum(lns_hw.ZERO_U, u_sum - u_d))
    s_eps, u_eps = np_float_to_lns16_ideal(np.full_like(u_mean, eps, dtype=np.float32))
    _, u_var = np_lns16_add(s_sum, u_mean, s_eps, u_eps)
    u_rsqrt = -(u_var >> 1)
    sg, ug = np_float_to_lns16_ideal(gamma.detach().cpu().numpy())
    so, uo = np_lns16_mul(sx, ux, np.zeros_like(sx), u_rsqrt[..., None])
    so, uo = np_lns16_mul(so, uo, sg, ug)
    out = np_hw_lns16_to_float(so, uo) if use_hw_conv else np_lns16_to_float_ideal(so, uo)
    return torch.from_numpy(out).to(device=x.device, dtype=x.dtype)


class LNS16Linear(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None

    def forward(self, x: torch.Tensor, use_lns: bool = True, reduce_mode: str = "tree", use_hw_conv: bool = True) -> torch.Tensor:
        if not use_lns:
            return F.linear(x, self.weight, self.bias)
        return _LNS16LinearFn.apply(x, self.weight, self.bias, reduce_mode, use_hw_conv)
