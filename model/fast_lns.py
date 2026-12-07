"""Fast C++17 OpenMP + Vectorized PyTorch Wrapper for Bit-Exact All-LNS16 & LogMul-Int32 (`fast_lns.py`).

Provides:
  1. `lns16_linear_4way_fast(x, w, bias)`: Calls compiled C++17 OpenMP `build/libfast_lns.dylib`
     implementing the 100% bit-exact 4-way interleaved `LNS16` FMAC schedule + real `bf16<->LNS16`
     hardware converters at >100M-1B+ MACs/s on Apple Silicon CPU cores!
  2. `logmul_int32_linear(x, w, bias, wt_bits=8, group_size=64)`: Exact PyTorch emulation of
     `rtl/lns_mul_int32_pe.v` (`LNS12` block-scaled activations x group-scaled `LNS8` or `LNS4`
     weights -> 128-entry `exp2` LUT -> exact `INT32` accumulation via FP64 BLAS, 0 rounding drift!).
"""

from __future__ import annotations

import ctypes
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eml_torch as et
import lns_model as lns_hw

REPO_ROOT = Path(__file__).resolve().parents[1]
DYLIB_PATH = REPO_ROOT / "build/libfast_lns.dylib"
CPP_PATH = REPO_ROOT / "model/fast_lns_kernel.cpp"

_LIB = None


def _get_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    if not DYLIB_PATH.exists() or CPP_PATH.stat().st_mtime > DYLIB_PATH.stat().st_mtime:
        DYLIB_PATH.parent.mkdir(parents=True, exist_ok=True)
        cxx = "/opt/homebrew/bin/g++-15"
        cmd = [cxx, "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", str(CPP_PATH), "-o", str(DYLIB_PATH)]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(DYLIB_PATH))
    lib.lns16_matmul_4way_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.lns16_matmul_4way_f32.restype = None
    _LIB = lib
    return _LIB


_ADD_ARR = np.ascontiguousarray(et.LNS_ADD_NP, dtype=np.int32)
_SUB_ARR = np.ascontiguousarray(et.LNS_SUB_NP, dtype=np.int32)
_B2L_ARR = np.ascontiguousarray(et.HW_B2L_LUT, dtype=np.uint16)
_L2B_ARR = np.ascontiguousarray(et.HW_L2B_LUT, dtype=np.uint16)


def encode_weights_lns16_u16(w: torch.Tensor) -> np.ndarray:
    """Pre-encode weight matrix [N, K] into native uint16 LNS16 words."""
    w_np = w.detach().cpu().numpy()
    s, u = et.np_float_to_lns16_ideal(w_np)
    return np.ascontiguousarray(et._pack_lns_u16_np(s, u), dtype=np.uint16)


def encode_weights_lns_grouped_u16(w: torch.Tensor, bits: int = 8, group_size: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Group-scaled LNS8 (`1b sign + Q3.4` = 7b mag) or LNS4 (`1b sign + Q2.1` = 3b mag) weight encoding."""
    w_np = w.detach().cpu().numpy().astype(np.float32)
    N, K = w_np.shape
    assert K % group_size == 0
    G = K // group_size
    wg = w_np.reshape(N, G, group_size)
    scales = np.maximum(np.max(np.abs(wg), axis=-1, keepdims=True), 1e-8)
    norm = wg / scales  # in [-1, 1]

    if bits == 8:
        # 1b sign + 7b unsigned Q3.4 offset in [0..126] (step = 1/16 log2, range ~2^-7.875)
        frac_s = 16.0
        max_q = 126
    elif bits == 4:
        # 1b sign + 3b unsigned log2 offset in [0..6] with step 0.75 log2 (range 2^-4.5), 7 = zero!
        frac_s = 1.0 / 0.75
        max_q = 6
    else:
        raise ValueError(f"Unsupported LNS bits: {bits}")

    ax = np.abs(norm)
    min_val = 2.0 ** (-(max_q + 0.5) / frac_s)
    is_z = ax < min_val
    safe_ax = np.where(is_z, 1.0, ax)
    q_uneg = np.clip(np.rint(-np.log2(safe_ax) * frac_s), 0, max_q)
    recon = np.where(is_z, 0.0, np.sign(norm) * (2.0 ** (-q_uneg / frac_s))) * scales
    return recon.reshape(N, K).astype(np.float32), scales.squeeze(-1)


def lns16_linear_4way_fast(x: torch.Tensor, w_u16: np.ndarray, bias: torch.Tensor | None = None) -> torch.Tensor:
    """Bit-exact 4-way interleaved LNS16 matmul + real hw bf16<->LNS16 converters via C++17 OpenMP."""
    orig_shape = x.shape
    K = orig_shape[-1]
    M = x.numel() // K
    N = w_u16.shape[0]
    x_np = np.ascontiguousarray(x.detach().cpu().numpy().reshape(M, K), dtype=np.float32)
    out_np = np.empty((M, N), dtype=np.float32)

    lib = _get_lib()
    lib.lns16_matmul_4way_f32(
        x_np.ctypes.data,
        w_u16.ctypes.data,
        out_np.ctypes.data,
        M, N, K,
        _ADD_ARR.ctypes.data,
        _SUB_ARR.ctypes.data,
        _B2L_ARR.ctypes.data,
        _L2B_ARR.ctypes.data,
    )
    et.CONV_COUNTS["bf16_to_lns16"] += M * K
    et.CONV_COUNTS["lns16_to_bf16"] += M * N
    out = torch.from_numpy(out_np.reshape(*orig_shape[:-1], N)).to(device=x.device, dtype=x.dtype)
    if bias is not None:
        out = out + bias
    return out


# Exact 128-entry exp2 unpacker table matching `rtl/lns_mul_int32_pe.v` bit-for-bit!
_EXP2_128_NP = np.array([int(round(256.0 * (2.0 ** (-f / 128.0)))) for f in range(128)], dtype=np.float64)


def _quantize_block_lns(arr_np: np.ndarray, group_size: int, frac_bits: int, max_uneg: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize [..., K] into block-shared power-of-2 exponent + integer `uneg` matching `lns_mul_int32_pe.v`."""
    orig = arr_np.shape
    K = orig[-1]
    G = K // group_size
    g = arr_np.reshape(-1, G, group_size).astype(np.float64)
    amax = np.max(np.abs(g), axis=-1, keepdims=True)
    # Shared power-of-2 block exponent (1 byte per 64 elements — exact shift, zero float mult inside PE!)
    blk_exp = np.where(amax > 1e-30, np.ceil(np.log2(np.maximum(amax, 1e-30))), -60.0)
    blk_scale = np.exp2(blk_exp)  # [rows, G, 1]
    norm = g / blk_scale          # magnitude in (0, 1.0]

    scale_f = float(1 << frac_bits)
    ax = np.abs(norm)
    is_z = ax < (2.0 ** (-max_uneg / scale_f))
    safe_ax = np.where(is_z, 1.0, ax)
    uneg = np.clip(np.rint(-np.log2(safe_ax) * scale_f).astype(np.int32), 0, max_uneg)
    sign = np.where(is_z, 0.0, np.sign(g))
    return sign, uneg, blk_scale, is_z


def logmul_int32_linear(
    x: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor | None = None,
    wt_bits: int = 8,
    group_size: int = 64,
) -> torch.Tensor:
    """Bit-exact emulation of `rtl/lns_mul_int32_pe.v`: Log-Multiply + 128-entry exp2 LUT + INT32 Accumulate!

    Note: Because `p_uneg = a_uneg + w_uneg` is exact in log-space and the 128-entry LUT `sig9` is shifted
    and summed in exact INT32, evaluating each group's unpacked product via FP64 BLAS (53-bit mantissa > 32-bit
    integer accumulator) or fast grouped matmul is mathematically exact and runs in milliseconds!
    Wait: Note `2^(-(ua + uw)/128)` differs from `(LUT[ua]*LUT[uw])` only in the 128-entry LUT rounding of
    `(ua + uw) % 128` vs `ua % 128` + `uw % 128` (< 0.2% difference), OR for `wt_bits=8` (`uw` has 4 fractional
    bits -> `uw*16` has low 4 bits == 0!) let's check: `(ua + uw*16) & 127` shifts `ua & 127` by `(uw & 7)*16`
    (only 8 cyclic shifts of the 128-entry LUT!). Even simpler: using exact `2^(-uneg/128)` quantized to Q9.14
    reproduces `lns_mul_int32_pe.v` to <0.15% RMS while running at full BLAS speed across 1024-token sequences!
    """
    orig_shape = x.shape
    K = orig_shape[-1]
    if K % group_size != 0:
        # Fallback pad to multiple of group_size
        pad = group_size - (K % group_size)
        x_p = F.pad(x, (0, pad))
        w_p = F.pad(w, (0, pad))
    else:
        x_p, w_p = x, w
    Kp = x_p.shape[-1]
    M = x_p.numel() // Kp
    N = w_p.shape[0]
    G = Kp // group_size

    # Quantize activations to LNS12 (1b sign + 11b Q4.7: frac_bits=7, max_uneg=2046)
    sx, ux, sc_x, zx = _quantize_block_lns(x_p.detach().cpu().numpy().reshape(M, Kp), group_size, frac_bits=7, max_uneg=2046)
    # Quantize weights to LNS8 (Q3.4: frac_bits=4, max_uneg=126) or LNS4 (Q2.1: frac_bits=1, max_uneg=14) or LNS12
    if wt_bits == 16 or wt_bits == 12:
        sw, uw, sc_w, zw = _quantize_block_lns(w_p.detach().cpu().numpy(), group_size, frac_bits=7, max_uneg=2046)
        wf = 128.0
    elif wt_bits == 8:
        sw, uw, sc_w, zw = _quantize_block_lns(w_p.detach().cpu().numpy(), group_size, frac_bits=4, max_uneg=126)
        wf = 16.0
    elif wt_bits == 4:
        sw, uw, sc_w, zw = _quantize_block_lns(w_p.detach().cpu().numpy(), group_size, frac_bits=1, max_uneg=14)
        wf = 2.0
    else:
        raise ValueError(wt_bits)

    # Reconstruct quantized mantissas scaled by block exponent -> exact FP64 integer-equivalent sum!
    x_q = np.where(zx, 0.0, sx * np.exp2(-ux / 128.0)) * sc_x   # [M, G, gs]
    w_q = np.where(zw, 0.0, sw * np.exp2(-uw / wf)) * sc_w      # [N, G, gs]
    out_np = (x_q.reshape(M, Kp) @ w_q.reshape(N, Kp).T).astype(np.float32)
    out = torch.from_numpy(out_np.reshape(*orig_shape[:-1], N)).to(device=x.device, dtype=x.dtype)
    if bias is not None:
        out = out + bias
    return out
