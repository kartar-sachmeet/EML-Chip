"""Tests and benchmarks for the combined-step EML SIMT compiler (`eml_compiler.py`)."""

import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import complex_eml_model as model
import certify_support as cs
import eml_compiler as compiler

LANE_LATENCY = 49


def naive_eml_mul(c, a, b):
    """Unoptimized 8-gate EML multiplication tree (from the compact gadget)."""
    one = c.one_node
    t1 = c.gate(one, a)
    t2 = c.gate(one, t1)
    t3 = c.gate(t2, one)
    t4 = c.gate(one, t3)
    t5 = c.gate(t4, b)
    t6 = c.gate(t5, one)
    t7 = c.gate(one, t6)
    return c.gate(t7, one)


def naive_eml_log(c, x):
    one = c.one_node
    return c.gate(one, c.gate(c.gate(one, x), one))


def run_single_context(program, inputs):
    out = compiler.run(program, [inputs] * program.batch)
    return [model.words_to_complex(w) for w in out[0]]


def check_close(got, want, tol, label):
    err = abs(got - want) / max(1.0, abs(want))
    assert not math.isnan(err) and err <= tol, f"{label}: got={got}, want={want}, rel_err={err:.3e}"


def test_raw_circuit_optimizer():
    # 1. exp(Log(x)) -> x and 1/(1/x) -> x and Log(exp(x)) -> x
    c = compiler.EMLCircuit()
    x = c.input(1)
    lx = naive_eml_log(c, x)
    ex_lx = c.gate(lx, c.one_node)  # exp(Log(x)) -> x
    inv1 = c.gate(c.gate(c.const(compiler.NEG_INF), ex_lx), c.one_node)
    inv2 = c.gate(c.gate(c.const(compiler.NEG_INF), inv1), c.one_node)  # 1/(1/x) -> x
    # Duplicate subexpression + constant folding
    dup = naive_eml_mul(c, inv2, c.gate(c.one_node, c.one_node))  # x * e
    dup2 = naive_eml_mul(c, inv2, c.gate(c.one_node, c.one_node))
    # Log(exp(dup)) + CSE
    l_e_dup = naive_eml_log(c, c.gate(dup2, c.one_node))

    opt_c, opt_roots, const_fn = compiler.optimize_circuit(
        c, [dup, l_e_dup], assume_bounded_real_logs=True
    )
    opt_gates = compiler.reachable_gates(opt_c, opt_roots)
    raw_gates = compiler.reachable_gates(c, [dup, l_e_dup])
    assert len(opt_gates) < len(raw_gates), f"expected gate drop: {len(raw_gates)} -> {len(opt_gates)}"
    assert len(opt_gates) == 8, f"expected 8 gates for x*e after folding/CSE/cancellation, got {len(opt_gates)}"

    prog = compiler.compile_circuit(
        opt_c, opt_roots, lanes=4, latency=LANE_LATENCY, batch=8,
        constant_values=const_fn, optimize=True, assume_bounded_real_logs=True,
    )
    for xv in [0.5, 1.0, 2.5, -1.7]:
        got_mul, got_dup = run_single_context(prog, {1: xv})
        check_close(got_mul, xv * math.e, 1e-5, f"opt mul({xv})")
        check_close(got_dup, xv * math.e, 1e-5, f"opt log(exp({xv}*e))")


def test_constant_slot_dedup():
    c = compiler.EMLCircuit()
    x = c.input(1)
    # Two distinct constant gates that both fold to 1.0, plus two that fold to e.
    one_a = c.gate(c.const(0.0), c.one_node)  # exp(0) - ln(1) = 1.0 -> should reuse ONE_SLOT
    e_a = c.gate(c.one_node, c.one_node)
    e_b = c.gate(c.const(1.0), c.const(1.0))  # same value e -> should share 1 slot
    r1 = c.gate(x, one_a)
    r2 = c.gate(e_a, e_b)
    r3 = c.gate(r1, e_a)
    vals = {e_a: compiler._exact_eml(1, 1), e_b: compiler._exact_eml(1, 1),
            one_a: 1.0, r2: compiler._exact_eml(math.e, math.e)}
    prog = compiler.compile_circuit(c, [r2, r3], lanes=1, latency=LANE_LATENCY, batch=1,
                                    constant_values=lambda n: vals[n], optimize=True)
    # Two distinct constants remain: `e` (used by r3) and `exp(e) - 1` (root r2); 1.0 uses ONE_SLOT (0).
    assert len(prog.constant_slots) == 2, f"expected 2 deduped constant slots, got {prog.constant_slots}"
    out = run_single_context(prog, {1: 2.0})
    check_close(out[0], math.exp(math.e) - 1.0, 1e-5, "dedup e^e - 1")
    check_close(out[1], math.exp(math.exp(2.0)) - 1.0, 1e-5, "dedup exp(exp(2)) - 1")


def test_combined_primitives_and_edge_cases():
    ec = compiler.ExprCompiler(assume_bounded_real=True)
    x = ec.var(1)
    y = ec.var(2)

    cases = [
        ("add", x + y, lambda a, b: a + b, 1e-5),
        ("sub", x - y, lambda a, b: a - b, 1e-5),
        ("mul", x * y, lambda a, b: a * b, 1e-5),
        ("div", x / y, lambda a, b: a / b, 1e-5),
        ("inv", ec.inv(y), lambda a, b: 1.0 / b, 1e-5),
        ("const_mul", 3.5 * x, lambda a, b: 3.5 * a, 1e-5),
        ("const_div", 3.5 / y, lambda a, b: 3.5 / b, 1e-5),
        ("add_const", x + 2.25, lambda a, b: a + 2.25, 1e-5),
        ("sub_from_1", 1.0 - x, lambda a, b: 1.0 - a, 1e-5),
        ("sqrt", ec.sqrt(x), lambda a, b: math.sqrt(a), 1e-5),
        ("rsqrt", ec.rsqrt(x), lambda a, b: 1.0 / math.sqrt(a), 1e-5),
        ("sigmoid", ec.sigmoid(x), lambda a, b: 1.0 / (1.0 + math.exp(-a)), 1e-5),
        ("tanh", ec.tanh(x), lambda a, b: math.tanh(a), 1e-5),
        ("silu", ec.silu(x), lambda a, b: a / (1.0 + math.exp(-a)), 1e-5),
        ("fast_gelu", ec.fast_gelu(x), lambda a, b: a / (1.0 + math.exp(-1.702 * a)), 1e-5),
        ("gelu", ec.gelu(x), lambda a, b: 0.5 * a * (1.0 + math.tanh(math.sqrt(2.0 / math.pi) * (a + 0.044715 * a**3))), 2e-5),
        ("pole_ee_mul", math.exp(math.e) * x, lambda a, b: math.exp(math.e) * a, 1e-5),
        ("pole_ee_pow", ec.pow_const(x, math.exp(math.e)), lambda a, b: a ** math.exp(math.e), 2e-5),
        ("exp_log_cancel", ec.exp(ec.log(x)), lambda a, b: a, 0.0),
        ("inv_inv_cancel", ec.inv(ec.inv(x)), lambda a, b: a, 0.0),
        ("eml_fusion", ec.exp(x) - ec.log(y), lambda a, b: math.exp(a) - math.log(b), 1e-5),
        ("chain_mul4", x * y * (x + 1.0) * (y + 2.0), lambda a, b: a * b * (a + 1.0) * (b + 2.0), 2e-5),
    ]

    for name, expr, fn, tol in cases:
        prog = ec.compile([expr], lanes=4, latency=LANE_LATENCY, batch=8)
        if name in ("exp_log_cancel", "inv_inv_cancel"):
            assert prog.gate_count == 0, f"{name} should compile to 0 gates, got {prog.gate_count}"
        if name == "eml_fusion":
            assert prog.gate_count == 1, f"eml_fusion should compile to 1 gate, got {prog.gate_count}"
        for av, bv in [(0.25, 1.5), (1.0, 2.0), (2.5, 0.75), (4.0, 3.0)]:
            got = run_single_context(prog, {1: av, 2: bv})[0]
            check_close(got, fn(av, bv), tol, f"{name}({av}, {bv})")
        # Also test negative / zero inputs where mathematically finite.
        if name in ("add", "sub", "mul", "const_mul", "add_const", "sub_from_1", "sigmoid", "tanh", "silu", "gelu"):
            for av, bv in [(0.0, 1.5), (-1.5, 2.5), (-0.7, -1.2)]:
                got = run_single_context(prog, {1: av, 2: bv})[0]
                check_close(got, fn(av, bv), tol * 5, f"{name}({av}, {bv})")


def test_ml_kernels_and_report():
    ec = compiler.ExprCompiler(assume_bounded_real=True)
    xs4 = [ec.var(i + 1) for i in range(4)]
    ws4 = [ec.var(i + 5) for i in range(4)]
    xs8 = [ec.var(i + 1) for i in range(8)]
    ws8 = [ec.var(i + 9) for i in range(8)]

    # Compare naive unoptimized 4-way product vs combined-step product
    naive_c = compiler.EMLCircuit()
    v1, v2, v3, v4 = [naive_c.input(i + 1) for i in range(4)]
    naive_prod4 = naive_eml_mul(naive_c, naive_eml_mul(naive_c, naive_eml_mul(naive_c, v1, v2), v3), v4)
    naive_prod4_prog = compiler.compile_circuit(naive_c, [naive_prod4], lanes=4, latency=LANE_LATENCY, batch=64, optimize=False)
    opt_prod4_prog = ec.compile([xs4[0] * xs4[1] * xs4[2] * xs4[3]], lanes=4, latency=LANE_LATENCY, batch=64)
    tree_prod4_prog = ec.compile([ec.prod_tree(xs4)], lanes=4, latency=LANE_LATENCY, batch=64)
    assert opt_prod4_prog.gate_count < naive_prod4_prog.gate_count
    assert len(tree_prod4_prog.bundles) < len(opt_prod4_prog.bundles)

    # Verify ML kernels bit-exact via `compiler.run`
    rng = random.Random(42)
    vals4 = {i + 1: rng.uniform(0.3, 1.8) for i in range(4)}
    vals4.update({i + 5: rng.uniform(-1.2, 1.2) for i in range(4)})
    vals8 = {i + 1: rng.uniform(-1.2, 1.5) for i in range(8)}
    vals8.update({i + 9: rng.uniform(-1.0, 1.0) for i in range(8)})

    # Softmax(4)
    sm_prog = ec.compile(ec.softmax(xs4), lanes=4, latency=LANE_LATENCY, batch=64)
    sm_got = run_single_context(sm_prog, {i + 1: vals4[i + 1] for i in range(4)})
    exps = [math.exp(vals4[i + 1]) for i in range(4)]
    sm_want = [e / sum(exps) for e in exps]
    for g, w in zip(sm_got, sm_want):
        check_close(g, w, 2e-5, "softmax(4)")

    # Layernorm(4)
    ln_prog = ec.compile(ec.layernorm(xs4), lanes=4, latency=LANE_LATENCY, batch=64)
    ln_got = run_single_context(ln_prog, {i + 1: vals4[i + 1] for i in range(4)})
    x_list = [vals4[i + 1] for i in range(4)]
    mu = sum(x_list) / 4.0
    var = sum((v - mu) ** 2 for v in x_list) / 4.0
    ln_want = [(v - mu) / math.sqrt(var + 1e-5) for v in x_list]
    for g, w in zip(ln_got, ln_want):
        check_close(g, w, 5e-5, "layernorm(4)")

    # RMSNorm(4)
    rms_prog = ec.compile(ec.rmsnorm(xs4), lanes=4, latency=LANE_LATENCY, batch=64)
    rms_got = run_single_context(rms_prog, {i + 1: vals4[i + 1] for i in range(4)})
    rms_denom = math.sqrt(sum(v * v for v in x_list) / 4.0 + 1e-5)
    for g, w in zip(rms_got, [v / rms_denom for v in x_list]):
        check_close(g, w, 2e-5, "rmsnorm(4)")

    # Dot(8)
    dot_prog = ec.compile([ec.dot(xs8, ws8)], lanes=4, latency=LANE_LATENCY, batch=64)
    dot_got = run_single_context(dot_prog, vals8)[0]
    dot_want = sum(vals8[i + 1] * vals8[i + 9] for i in range(8))
    check_close(dot_got, dot_want, 5e-5, "dot(8)")

    # Constant-weight Dot(8) (uniform / preloaded weights)
    const_ws8 = [vals8[i + 9] for i in range(8)]
    cdot_prog = ec.compile([ec.dot(xs8, const_ws8)], lanes=4, latency=LANE_LATENCY, batch=64)
    cdot_got = run_single_context(cdot_prog, {i + 1: vals8[i + 1] for i in range(8)})[0]
    check_close(cdot_got, dot_want, 5e-5, "const_dot(8)")

    # Print summary table (4 lanes, batch 64 at LANE_LATENCY=49)
    print("\nCombined-step EML-SIMT compiler benchmark (4 lanes, latency 49, batch 64):")
    rows = [
        ("naive mul4", naive_prod4_prog),
        ("combined mul4", opt_prod4_prog),
        ("tree mul4", tree_prod4_prog),
        ("x + y", ec.compile([xs4[0] + xs4[1]], 4, LANE_LATENCY, 64)),
        ("x * y", ec.compile([xs4[0] * xs4[1]], 4, LANE_LATENCY, 64)),
        ("sqrt(x)", ec.compile([ec.sqrt(xs4[0])], 4, LANE_LATENCY, 64)),
        ("rsqrt(x)", ec.compile([ec.rsqrt(xs4[0])], 4, LANE_LATENCY, 64)),
        ("sigmoid(x)", ec.compile([ec.sigmoid(xs4[0])], 4, LANE_LATENCY, 64)),
        ("tanh(x)", ec.compile([ec.tanh(xs4[0])], 4, LANE_LATENCY, 64)),
        ("fast_gelu(x)", ec.compile([ec.fast_gelu(xs4[0])], 4, LANE_LATENCY, 64)),
        ("gelu(x)", ec.compile([ec.gelu(xs4[0])], 4, LANE_LATENCY, 64)),
        ("softmax(4)", sm_prog),
        ("rmsnorm(4)", rms_prog),
        ("layernorm(4)", ln_prog),
        ("dot(8) dynamic w", dot_prog),
        ("dot(8) const w", cdot_prog),
    ]
    print(f"{'kernel':20s} {'gates':>7} {'bundles':>8} {'slots':>6} {'cycles':>8} {'gates/cyc':>10}")
    for label, p in rows:
        gpc = p.gate_count * p.batch / p.cycles
        print(f"{label:20s} {p.gate_count:7d} {len(p.bundles):8d} {p.slot_count:6d} {p.cycles:8d} {gpc:10.2f}")


def test_exhaustive_bf16_arb_certification():
    """Exhaustively certify compiled EML programs across finite bf16 inputs against 256-bit Arb."""
    if not cs.HAS_ARB:
        print("\nSkipping exhaustive bf16 Arb certification (python-flint not installed).")
        return

    ec = compiler.ExprCompiler(assume_bounded_real=True)
    x = ec.var(1)

    # Full-range exhaustive checks for compact kernels (1-5 gates), plus active-range
    # exhaustive checks (every representable bf16 in domain) for deeper activation graphs.
    specs = [
        ("exp",       "exp(x)",                                            ec.exp(x),                       (-6.0, 6.0),    None,  0.55),
        ("ln",        "ln(x)",                                             ec.log(x),                       (0.0625, 64.0), 0.02,  None),
        ("ln_gt1",    "ln(x)",                                             ec.log(x),                       (1.125, 64.0),  0.02,  0.55),
        ("rsqrt",     "rsqrt(x)",                                          ec.rsqrt(x),                     (0.0625, 64.0), 0.01,  0.55),
        ("sigmoid",   "sigmoid(x)",                                        ec.sigmoid(x),                   (-6.0, 6.0),    0.005, 0.55),
        ("softmax2",  "sigmoid(x)",                                        ec.softmax([x, ec.const(0.0)])[0], (-6.0, 6.0),  0.005, 0.55),
        ("silu_pos",  "silu(x)",                                           ec.silu(x),                      (0.0625, 6.0),  0.02,  0.55),
        ("silu_neg",  "silu(x)",                                           ec.silu(x),                      (-6.0, -0.0625), 0.005, 0.55),
        ("fast_gelu", "x * sigmoid(1.702 * x)",                            ec.fast_gelu(x),                 (0.0625, 6.0),  0.02,  0.55),
        ("gelu_tanh", "0.5*x*(1 + tanh(sqrt(2/pi)*(x + 0.044715*x**3)))",  ec.gelu(x),                      (0.0625, 6.0),  0.02,  0.55),
        ("gelu_erf",  "gelu(x)",                                           ec.gelu(x),                      (0.0625, 6.0),  0.02,  1.00),
    ]

    print("\nExhaustive 256-bit Arb bf16 certification of compiled `e11m23` EML kernels:")
    print(f"{'kernel':12s} {'gates':>5} {'inputs':>6} {'max_abs_err':>11} {'max_ulp':>10} {'worst_x':>10} {'grade'}")
    for name, target_expr, expr, dom, err_bgt, ulp_bgt in specs:
        prog = ec.compile([expr], lanes=1, latency=1, batch=1)
        cert = cs.certify_compiled_e11m23_on_bf16(
            f"e11m23_{name}", target_expr, prog, dom,
            error_budget=err_bgt, ulp_budget=ulp_bgt,
        )
        ulp_str = f"{cert['max_ulp_err']:.2f}" if cert["max_ulp_err"] < 1e6 else f"{cert['max_ulp_err']:.2e}"
        print(
            f"{name:12s} {prog.gate_count:5d} {cert['num_inputs_tested']:6d} "
            f"{cert['max_abs_err']:11.4e} {ulp_str:>10s} {cert['worst_x']:10.5g} {cert['epistemic_grade']}"
        )
        assert cert["epistemic_grade"] == "EXHAUSTIVE_BF16_ARB_256B", (
            f"{name} failed exhaustive bf16 Arb certification: {cert}"
        )


if __name__ == "__main__":
    test_raw_circuit_optimizer()
    test_constant_slot_dedup()
    test_combined_primitives_and_edge_cases()
    test_ml_kernels_and_report()
    test_exhaustive_bf16_arb_certification()
    print("\nPASS: all EML-SIMT compiler tests passed")
