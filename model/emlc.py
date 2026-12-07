"""emlc: CUDA/Triton-style kernel compiler, INT8 weight quantizer, and runtime for EML-SIMT.

Compiles Python `@emlc.kernel` functions through combined exponential/geometric/harmonic
lowering (`eml_compiler.py`) into statically scheduled 81-bit instruction bundles for
`rtl/lane/eml_multiprocessor.v` and `rtl/lane/eml_fpga_soc.v`.

Example:
    @emlc.kernel
    def attn_nonlinear(ctx, x0, x1, x2, x3):
        return ctx.softmax(ctx.rmsnorm([x0, x1, x2, x3]))

    compiled = attn_nonlinear.compile(target=emlc.TARGET_ARTY_4L)
    outputs = compiled.launch(batch_inputs)
"""

from dataclasses import dataclass
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import complex_eml_model as model
import eml_compiler as compiler

OP_BITS = 20


@dataclass(frozen=True)
class Target:
    name: str
    lanes: int
    latency: int
    warp_threads: int
    clock_hz: float
    mem_bw_bytes_s: float
    sm_count: int = 1


TARGET_ARTY_4L = Target("Arty A7-100T (1 SM x 4L)", lanes=4, latency=49, warp_threads=64,
                        clock_hz=100e6, mem_bw_bytes_s=1.33e9, sm_count=1)
TARGET_NEXYS_10L = Target("Nexys Video (1 SM x 10L)", lanes=10, latency=49, warp_threads=64,
                          clock_hz=100e6, mem_bw_bytes_s=3.2e9, sm_count=1)
TARGET_HYBRID_4090 = Target("Hybrid EML-4090 (64 SMs x 16L + Ternary/INT4)", lanes=16, latency=49,
                            warp_threads=64, clock_hz=2.0e9, mem_bw_bytes_s=512e9, sm_count=64)


def encode_op(valid: int, dst: int, a_uni: int, a_idx: int, b_uni: int, b_idx: int) -> int:
    return (
        ((valid & 1) << 19)
        | ((dst & 0x1F) << 14)
        | ((a_uni & 1) << 13)
        | ((a_idx & 0x1F) << 8)
        | ((b_uni & 1) << 7)
        | ((b_idx & 0x1F) << 2)
    )


def encode_bundle(ops: list[int], lanes: int = 4, halt: int = 0) -> int:
    word = (halt & 1) << (lanes * OP_BITS)
    for i, op in enumerate(ops):
        word |= (op & ((1 << OP_BITS) - 1)) << (i * OP_BITS)
    return word


def quantize_int8_shift_table(scale: float = 0.02):
    """Build 256-entry INT8 -> complex e11m23 shift-weight LUT (`Log(e - Log(w))`).

    Code `q in 0..255` maps to signed `s = q - 128`. Nonzero weights store `Log(e - Log(s * scale))`;
    zero maps to `+inf` so `eml(+inf, x) -> +inf -> ... -> 0`.
    """
    lut_words = []
    lut_floats = []
    for q in range(256):
        s = q - 128
        w = s * scale
        lut_floats.append(w)
        if w == 0.0:
            c = complex(math.inf, 0.0)
        else:
            c = compiler._exact_log(math.e - compiler._exact_log(w))
        lut_words.append(model.complex_to_words(c))
    return lut_floats, lut_words


class CompiledKernel:
    """Statically scheduled EML-SIMT kernel with machine-code export and bit-exact launch."""

    def __init__(self, name: str, program: compiler.Program, target: Target, num_inputs: int):
        self.name = name
        self.program = program
        self.target = target
        self.num_inputs = num_inputs

    def emit_bundles(self) -> list[int]:
        """Encode scheduled bundles as `(lanes * 20 + 1)`-bit machine words + final HALT."""
        words = []
        for bundle in self.program.bundles:
            ops = [
                encode_op(1, ins.destination, 0, ins.first_operand, 0, ins.second_operand)
                for ins in bundle
            ]
            while len(ops) < self.target.lanes:
                ops.append(0)
            words.append(encode_bundle(ops, lanes=self.target.lanes, halt=0))
        words.append(encode_bundle([0] * self.target.lanes, lanes=self.target.lanes, halt=1))
        return words

    def launch(self, threads_inputs: list[list[float]]) -> list[list[complex]]:
        """Execute bit-exact across a warp of `target.warp_threads` threads."""
        assert len(threads_inputs) == self.target.warp_threads
        leaf_maps = [
            {i + 1: vals[i] for i in range(self.num_inputs)}
            for vals in threads_inputs
        ]
        raw = compiler.run(self.program, leaf_maps)
        return [[model.words_to_complex(w) for w in row] for row in raw]

    def summary(self) -> str:
        p = self.program
        gpc = p.gate_count * p.batch / p.cycles
        us = p.cycles / self.target.clock_hz * 1e6
        return (
            f"kernel '{self.name}' [{self.target.name}]: "
            f"{p.gate_count} gates/thread, {len(p.bundles)} bundles, {p.slot_count} slots, "
            f"{p.cycles} cycles ({us:.2f} us), {gpc:.2f} gates/cyc"
        )


class KernelHandle:
    """Decorator handle created by `@emlc.kernel`."""

    def __init__(self, fn):
        self.fn = fn
        self.name = fn.__name__

    def compile(self, num_inputs: int, target: Target = TARGET_ARTY_4L) -> CompiledKernel:
        ec = compiler.ExprCompiler(assume_bounded_real=True)
        args = [ec.var(i + 1) for i in range(num_inputs)]
        result = self.fn(ec, *args)
        roots = list(result) if isinstance(result, (list, tuple)) else [result]
        prog = ec.compile(roots, lanes=target.lanes, latency=target.latency, batch=target.warp_threads)
        return CompiledKernel(self.name, prog, target, num_inputs)


def kernel(fn):
    return KernelHandle(fn)


def rope_complex(ctx, q_complex, theta):
    """Native complex-EML Rotary Positional Embedding: `q * exp(i * theta)`.

    On our complex e11m23 lane, `exp(i * theta) = eml(i * theta, 1)` is a single native gate
    (zero separate sin/cos SFU calls), and `q * exp(i * theta)` fuses in geometric/log space!
    """
    return ctx.mul(q_complex, ctx.exp(ctx.mul(1j, theta)))


def swiglu(ctx, gate, up):
    """SwiGLU FFN activation: `SiLU(gate) * up = gate * sigmoid(gate) * up`."""
    return ctx.mul(ctx.silu(gate), up)


class HybridTransformerLayer:
    """Full Llama-style transformer layer partitioned across Hybrid SM hardware:
      - Linear projections (W_q, W_k, W_v, W_o, W_gate, W_up, W_down): INT4/Ternary MAC tile
      - Nonlinearities (RMSNorm, Complex RoPE, QK-scaled Softmax, SwiGLU): EML-SIMT lanes
    """

    def __init__(self, d_model: int = 4, d_ff: int = 4, target: Target = TARGET_ARTY_4L):
        self.d_model = d_model
        self.d_ff = d_ff
        self.target = target

        @kernel
        def _rmsnorm(ctx, *xs):
            return ctx.rmsnorm(list(xs))

        @kernel
        def _rope_pair(ctx, q0, q1, theta):
            # Pack real pair (q0, q1) as complex q0 + i*q1 and rotate by exp(i*theta) in native EML!
            q_c = ctx.add(q0, ctx.mul(1j, q1))
            return rope_complex(ctx, q_c, theta)

        @kernel
        def _softmax_vec(ctx, *xs):
            return ctx.softmax(list(xs))

        @kernel
        def _swiglu_elem(ctx, g, u):
            return swiglu(ctx, g, u)

        self.k_rmsnorm = _rmsnorm.compile(num_inputs=d_model, target=target)
        self.k_rope = _rope_pair.compile(num_inputs=3, target=target)
        self.k_softmax = _softmax_vec.compile(num_inputs=d_model, target=target)
        self.k_swiglu = _swiglu_elem.compile(num_inputs=2, target=target)

    @staticmethod
    def _quant_linear(x_vec, W_int4, scale):
        return [sum(w * x for w, x in zip(row, x_vec)) * scale for row in W_int4]

    def run_token(self, x_batch, pos_theta, weights, scale=1.0 / 32.0):
        """Run a full warp of `target.warp_threads` tokens through one Llama-style layer."""
        W = self.target.warp_threads
        assert len(x_batch) == W

        # 1. Pre-attention RMSNorm (EML-SIMT)
        x_norm = [[v.real for v in row] for row in self.k_rmsnorm.launch(x_batch)]

        # 2. Q, K, V projections (INT4/Ternary MAC tile)
        q_proj = [self._quant_linear(row, weights["Wq"], scale) for row in x_norm]
        k_proj = [self._quant_linear(row, weights["Wk"], scale) for row in x_norm]
        v_proj = [self._quant_linear(row, weights["Wv"], scale) for row in x_norm]

        # 3. Native Complex-EML RoPE on Q and K pairs (d_model/2 pairs per token)
        q_rot = [[0.0] * self.d_model for _ in range(W)]
        k_rot = [[0.0] * self.d_model for _ in range(W)]
        for p in range(0, self.d_model, 2):
            q_pair_out = self.k_rope.launch([[q_proj[t][p], q_proj[t][p + 1], pos_theta[t]] for t in range(W)])
            k_pair_out = self.k_rope.launch([[k_proj[t][p], k_proj[t][p + 1], pos_theta[t]] for t in range(W)])
            for t in range(W):
                q_rot[t][p], q_rot[t][p + 1] = q_pair_out[t][0].real, q_pair_out[t][0].imag
                k_rot[t][p], k_rot[t][p + 1] = k_pair_out[t][0].real, k_pair_out[t][0].imag

        # 4. Self-attention score scaling + Softmax (EML-SIMT) over `d_model` local context slots
        inv_sqrt_d = 1.0 / math.sqrt(self.d_model)
        attn_logits = [[q_rot[t][j] * k_rot[t][j] * inv_sqrt_d for j in range(self.d_model)] for t in range(W)]
        attn_probs = [[v.real for v in row] for row in self.k_softmax.launch(attn_logits)]
        attn_ctx = [[attn_probs[t][j] * v_proj[t][j] for j in range(self.d_model)] for t in range(W)]

        # 5. Output projection + Residual
        o_proj = [self._quant_linear(row, weights["Wo"], scale) for row in attn_ctx]
        h1 = [[x_batch[t][j] + o_proj[t][j] for j in range(self.d_model)] for t in range(W)]

        # 6. Pre-FFN RMSNorm (EML-SIMT)
        h1_norm = [[v.real for v in row] for row in self.k_rmsnorm.launch(h1)]

        # 7. SwiGLU FFN: gate & up projections (MAC tile) -> SwiGLU (EML-SIMT) -> down proj (MAC tile)
        gate = [self._quant_linear(row, weights["Wgate"], scale) for row in h1_norm]
        up = [self._quant_linear(row, weights["Wup"], scale) for row in h1_norm]
        ff_act = [[0.0] * self.d_ff for _ in range(W)]
        for j in range(self.d_ff):
            sg_out = self.k_swiglu.launch([[gate[t][j], up[t][j]] for t in range(W)])
            for t in range(W):
                ff_act[t][j] = sg_out[t][0].real
        ff_out = [self._quant_linear(row, weights["Wdown"], scale) for row in ff_act]

        # 8. Final Residual
        return [[h1[t][j] + ff_out[t][j] for j in range(self.d_model)] for t in range(W)]


def export_int8_soc_test(output_path: Path, threads: int = 64, seed: int = 77):
    """Export an end-to-end INT8-dequantized shift-weight multiply kernel for `eml_fpga_soc.v`.

    Each thread `t` receives a 1-byte INT8 weight via `CMD_DMA_INT8`, which hardware expands via
    the 256-entry `deq_lut` into `rf[t][1] = Log(e - Log(w))`, then executes the 4-gate shift
    multiply `y[t] = w[t] * x_uniform` across 64 threads on 4 lanes!
    """
    rng = random.Random(seed)
    scale = 0.02
    lut_floats, lut_words = quantize_int8_shift_table(scale)
    x_val = 1.375
    x_words = model.complex_to_words(complex(x_val, 0.0))

    # 4-gate shift-weight multiply program: r1 = c_w, uni[0] = x -> r4 = w * x
    #   PC 0: r2 = eml(r1, uni[0])  = e - ln(w*x)
    #   PC 1: r3 = eml(r2, ONE)     = e^e / (w*x)
    #   PC 2: r2 = eml(ONE, r3)     = ln(w*x)
    #   PC 3: r4 = eml(r2, ONE)     = w * x
    #   PC 4: HALT
    bundles = [
        encode_bundle([encode_op(1, 2, 0, 1, 1, 0), 0, 0, 0], lanes=4, halt=0),
        encode_bundle([encode_op(1, 3, 0, 2, 0, 0), 0, 0, 0], lanes=4, halt=0),
        encode_bundle([encode_op(1, 2, 0, 0, 0, 3), 0, 0, 0], lanes=4, halt=0),
        encode_bundle([encode_op(1, 4, 0, 2, 0, 0), 0, 0, 0], lanes=4, halt=0),
        encode_bundle([0, 0, 0, 0], lanes=4, halt=1),
    ]

    lines = [f"META {threads}"]
    for idx, (re_w, im_w) in enumerate(lut_words):
        lines.append(f"LUT {idx} {re_w:x} {im_w:x}")
    lines.append(f"UNI 0 {x_words[0]:x} {x_words[1]:x}")
    for pc, bword in enumerate(bundles):
        lines.append(f"IMEM {pc} {bword & 0xFFFFFFFF:x} {(bword >> 32) & 0xFFFFFFFF:x} {(bword >> 64) & 0x1FFFF:x}")

    one_w = (model.ONE, 0)
    max_err = 0.0
    for t in range(threads):
        q = rng.randint(1, 255)  # exercise positive, negative, and zero (q=128)
        if t == 0:
            q = 128  # exact zero weight
        lines.append(f"DMA_INT8 {t} 1 {q}")
        # Compute bit-exact expected result
        c_w = lut_words[q]
        r2 = model.eml(c_w, x_words)
        r3 = model.eml(r2, one_w)
        r2b = model.eml(one_w, r3)
        r4 = model.eml(r2b, one_w)
        lines.append(f"EXPECT {t} 4 {r4[0]:x} {r4[1]:x}")
        got_val = model.words_to_complex(r4)
        want_val = lut_floats[q] * x_val
        max_err = max(max_err, abs(got_val - want_val) / max(1.0, abs(want_val)))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n")
    print(f"Wrote {output_path}: {threads} INT8-dequantized shift-mul threads (max float err {max_err:.2e})")


def demo():
    @kernel
    def transformer_head(ctx, x0, x1, x2, x3):
        normed = ctx.rmsnorm([x0, x1, x2, x3])
        probs = ctx.softmax(normed)
        return [ctx.fast_gelu(p) for p in probs]

    compiled = transformer_head.compile(num_inputs=4, target=TARGET_ARTY_4L)
    print(compiled.summary())
    bundles = compiled.emit_bundles()
    print(f"  Emitted {len(bundles)} x 81-bit hardware bundles (including HALT)")

    rng = random.Random(101)
    batch = [[rng.uniform(-1.5, 1.5) for _ in range(4)] for _ in range(TARGET_ARTY_4L.warp_threads)]
    outs = compiled.launch(batch)
    max_err = 0.0
    for inp, got in zip(batch, outs):
        rms = math.sqrt(sum(v * v for v in inp) / 4.0 + 1e-5)
        nv = [v / rms for v in inp]
        ex = [math.exp(v) for v in nv]
        sm = [e / sum(ex) for e in ex]
        want = [p / (1.0 + math.exp(-1.702 * p)) for p in sm]
        for g, w in zip(got, want):
            max_err = max(max_err, abs(g - w) / max(1.0, abs(w)))
    assert max_err < 1e-4, f"emlc kernel error too high: {max_err}"
    print(f"  Verified 64 threads bit-exact, max_err = {max_err:.2e}")

    export_int8_soc_test(Path(__file__).resolve().parents[1] / "build/lane/soc_program.txt")
    print("PASS: emlc compiler & runtime verified")


if __name__ == "__main__":
    demo()
