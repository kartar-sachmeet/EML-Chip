"""End-to-end verification of native complex-EML RoPE, SwiGLU, and `HybridTransformerLayer`."""

import cmath
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import certify_support as cs
import emlc


def ref_transformer_layer(x_batch, pos_theta, weights, scale=1.0 / 32.0):
    d = len(x_batch[0])
    d_ff = len(weights["Wgate"])
    out = []
    for t, x in enumerate(x_batch):
        rms1 = math.sqrt(sum(v * v for v in x) / d + 1e-5)
        xn = [v / rms1 for v in x]
        q = [sum(w * v for w, v in zip(row, xn)) * scale for row in weights["Wq"]]
        k = [sum(w * v for w, v in zip(row, xn)) * scale for row in weights["Wk"]]
        v = [sum(w * v for w, v in zip(row, xn)) * scale for row in weights["Wv"]]

        rot = cmath.exp(1j * pos_theta[t])
        qr, kr = [0.0] * d, [0.0] * d
        for p in range(0, d, 2):
            qc = complex(q[p], q[p + 1]) * rot
            kc = complex(k[p], k[p + 1]) * rot
            qr[p], qr[p + 1] = qc.real, qc.imag
            kr[p], kr[p + 1] = kc.real, kc.imag

        inv_sqrt_d = 1.0 / math.sqrt(d)
        logits = [qr[j] * kr[j] * inv_sqrt_d for j in range(d)]
        ex = [math.exp(l) for l in logits]
        sm = [e / sum(ex) for e in ex]
        ctx = [sm[j] * v[j] for j in range(d)]
        o = [sum(w * c for w, c in zip(row, ctx)) * scale for row in weights["Wo"]]
        h1 = [x[j] + o[j] for j in range(d)]

        rms2 = math.sqrt(sum(val * val for val in h1) / d + 1e-5)
        h1n = [val / rms2 for val in h1]
        gate = [sum(w * val for w, val in zip(row, h1n)) * scale for row in weights["Wgate"]]
        up = [sum(w * val for w, val in zip(row, h1n)) * scale for row in weights["Wup"]]
        ff_act = [(g / (1.0 + math.exp(-g))) * u for g, u in zip(gate, up)]
        ff_out = [sum(w * val for w, val in zip(row, ff_act)) * scale for row in weights["Wdown"]]
        out.append([h1[j] + ff_out[j] for j in range(d)])
    return out


def compare_transformer_activations_vs_piecewise(layer):
    """Compare compiled `e11m23` transformer activations against `eml-certify` piecewise bf16/fp32 polynomials."""
    if not cs.HAS_ARB:
        print("\nSkipping piecewise activation comparison (python-flint not installed).")
        return

    import eml_compiler as compiler

    ec = compiler.ExprCompiler(assume_bounded_real=True)
    x = ec.var(1)

    specs = [
        ("exp",     "exp(x)",     ec.exp(x),     (-4.0, 4.0),   4, 3),
        ("sigmoid", "sigmoid(x)", ec.sigmoid(x), (-6.0, 6.0),   4, 3),
        ("silu",    "silu(x)",    ec.silu(x),    (0.0625, 6.0), 4, 3),
        ("rsqrt",   "rsqrt(x)",   ec.rsqrt(x),   (0.125, 8.0),  4, 3),
    ]

    print("\nTransformer activation tradeoff: Compiled `e11m23` EML vs Piecewise bf16 & fp32 Polynomials (Arb-256b):")
    print(f"{'kernel':10s} | {'EML g':>5} {'e11m23 ulp':>10} {'e11m23 abs':>10} | "
          f"{'PW-bf16 ulp':>11} {'PW-bf16 abs':>11} {'PW-bf16 B':>9} | {'PW-fp32 abs':>11}")
    for name, target_expr, expr, dom, segs, deg in specs:
        prog = ec.compile([expr], lanes=1, latency=1, batch=1)
        eml_cert = cs.certify_compiled_e11m23_on_bf16(f"tx_{name}", target_expr, prog, dom, ulp_budget=0.55)
        assert eml_cert["epistemic_grade"] == "EXHAUSTIVE_BF16_ARB_256B", eml_cert
        pw_bf16 = cs.synthesize_piecewise_bf16_poly(
            f"tx_pw_bf16_{name}", target_expr, dom, num_segments=segs, degree=deg, fma=True
        )
        pw_fp32 = cs.synthesize_piecewise_fp32_poly(
            f"tx_pw_fp32_{name}", target_expr, dom, num_segments=segs, degree=deg + 1
        )
        assert pw_fp32["epistemic_grade"] == "CERTIFIED_ARB_256B", pw_fp32
        print(
            f"{name:10s} | {prog.gate_count:5d} {eml_cert['max_ulp_err']:10.2f} {eml_cert['max_abs_err']:10.2e} | "
            f"{pw_bf16['certificate']['max_ulp_err']:11.2f} {pw_bf16['certificate']['max_abs_err']:11.2e} "
            f"{pw_bf16['coeff_bytes']:8d}B | {pw_fp32['max_abs_err_bound']:11.2e}"
        )


def main():
    rng = random.Random(2026)
    layer = emlc.HybridTransformerLayer(d_model=4, d_ff=4, target=emlc.TARGET_ARTY_4L)
    W = layer.target.warp_threads
    x_batch = [[rng.uniform(-1.5, 1.5) for _ in range(4)] for _ in range(W)]
    pos_theta = [rng.uniform(-math.pi / 2, math.pi / 2) for _ in range(W)]
    weights = {
        name: [[rng.randint(-7, 7) for _ in range(4)] for _ in range(4)]
        for name in ("Wq", "Wk", "Wv", "Wo", "Wgate", "Wup", "Wdown")
    }

    got = layer.run_token(x_batch, pos_theta, weights)
    want = ref_transformer_layer(x_batch, pos_theta, weights)

    max_err = 0.0
    for g_row, w_row in zip(got, want):
        for g, w in zip(g_row, w_row):
            max_err = max(max_err, abs(g - w) / max(1.0, abs(w)))

    print("Compiled HybridTransformerLayer kernels:")
    print(" ", layer.k_rmsnorm.summary())
    print(" ", layer.k_rope.summary())
    print(" ", layer.k_softmax.summary())
    print(" ", layer.k_swiglu.summary())
    print(f"Full 64-token Llama-style layer max_rel_err = {max_err:.2e}")
    assert max_err < 1e-4, f"transformer layer error too high: {max_err}"
    compare_transformer_activations_vs_piecewise(layer)
    print("PASS: HybridTransformerLayer (RMSNorm + Complex RoPE + Softmax + SwiGLU) verified")


if __name__ == "__main__":
    main()
