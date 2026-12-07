"""Compile the EML experiment's circuits for the parallel core, run them on the bit-exact model,
and report schedule length, throughput, register slots and output error.

    <experiment venv>/bin/python model/run_experiment_circuits.py --experiment-dir ../../Kartar2/ExperimentEML

Error is |chip - exact| / max(1, |exact|), the experiment's own measure, against the plain
floating-point formula each circuit implements.
"""

import argparse
import json
import math
import random
import sys
from pathlib import Path

import mpmath

import eml_compiler as compiler
import complex_eml_model as model

# Cycles from operands to result in rtl/lane (eml_lane_schedule.vh; make simulate-lane prints it).
LANE_LATENCY = 49
# (lanes, batch). A lane is busy every cycle only when it interleaves at least LANE_LATENCY
# independent gates, so the last configuration batches enough contexts to fill four lanes.
CONFIGURATIONS = [(1, 1), (1, 4), (2, 8), (4, 8), (4, 64)]
CONSTANT_DIGITS = 40


def gadget_cases(experiment):
    from eml import compact as C
    from eml.tree import var
    x, y = var("x"), var("y")
    import math
    gadgets = [
        ("x*y", C.mul_tree(x, y), lambda v: v[1] * v[2]),
        ("x+y", C.add_tree(x, y), lambda v: v[1] + v[2]),
        ("sqrt(x)", C.sqrt_tree(x), lambda v: math.sqrt(v[1])),
        ("ln(x)", C.ln_tree(x), lambda v: math.log(v[1])),
        ("sinh(x)", C.sinh_tree(x), lambda v: math.sinh(v[1])),
    ]
    for name, tree, function in gadgets:
        circuit = experiment.Circuit()
        root = circuit.from_tree(tree)

        def contexts(batch, seed, function=function):
            generator = random.Random(seed)
            values = [{1: generator.uniform(0.2, 2.0), 2: generator.uniform(0.2, 2.0)} for _ in range(batch)]
            return values, [[function(v)] for v in values]
        yield name, circuit, [root], contexts


def transformer_cases(experiment):
    T, TC = experiment.T, experiment.TC
    builders = [("GELU", TC.build_gelu), ("softmax(4)", TC.build_softmax), ("layernorm(4)", TC.build_layernorm),
                ("attention", TC.build_attention), ("transformer block", TC.build_block)]
    for arithmetic, operations in [("compact", ("real", "compact")), ("total", ("total", "total"))]:
        for name, build in builders:
            inputs = TC.Inputs()
            roots, _ = build(inputs, random.Random(f"{name}-structure"), T.Ops(*operations))
            compiled = T.Compiled(TC.flat(roots))

            def contexts(batch, seed, build=build, operations=operations):
                values, wanted = [], []
                for context in range(batch):
                    inputs = TC.Inputs()
                    _, want = build(inputs, random.Random(f"{seed}-{context}"), T.Ops(*operations))
                    values.append({T.INPUT_BASE + int(k[1:]): float(v) for k, v in inputs.env.items()})
                    wanted.append([complex(w) for w in TC.flat(want)])
                return values, wanted
            yield f"{name} ({arithmetic})", compiled.c, compiled.roots, contexts


class Experiment:
    def __init__(self, directory):
        sys.path.insert(0, str(directory))
        sys.path.insert(0, str(directory / "experiments"))
        sys.setrecursionlimit(200_000)
        from eml.circuit import Circuit
        from eml import transformer as T
        import transformer_circuits as TC
        self.Circuit, self.T, self.TC = Circuit, T, TC


def constant_evaluator(circuit, roots):
    """Exact values of constant gates (principal branch, like the chip), rounded on loading."""
    gates = compiler.reachable_gates(circuit, roots)
    constants = compiler.constant_nodes(circuit, gates)
    values = {}
    with mpmath.workdps(CONSTANT_DIGITS):
        for node in gates:
            if node not in constants:
                continue
            operands = []
            for operand in (circuit.left[node], circuit.right[node]):
                operands.append(mpmath.mpc(1) if circuit.left[operand] < 0 else values[operand])
            a, b = operands
            if mpmath.re(b) < 0 and mpmath.im(b) == 0:
                log_b = mpmath.mpc(mpmath.log(-mpmath.re(b)), mpmath.pi)
            else:
                log_b = mpmath.log(b)
            values[node] = mpmath.exp(a) - log_b
    return lambda node: complex(values[node])


def evaluate(name, circuit, roots, contexts):
    constants = constant_evaluator(circuit, roots)
    rows = []
    for lanes, batch in CONFIGURATIONS:
        program = compiler.compile_circuit(circuit, roots, lanes, LANE_LATENCY, batch, constants)
        leaf_values, wanted = contexts(batch, f"{name}-run")
        outputs = compiler.run(program, leaf_values)
        error = 0.0
        for context_outputs, context_wanted in zip(outputs, wanted):
            for words, want in zip(context_outputs, context_wanted):
                chip = model.words_to_complex(words)
                relative = abs(chip - want) / max(1.0, abs(want))
                error = max(error, relative if not math.isnan(relative) else math.inf)  # NaN must not hide
        rows.append({
            "circuit": name, "lanes": lanes, "batch": batch, "gates_run": program.gate_count,
            "slots": program.slot_count, "bundles": len(program.bundles), "cycles": program.cycles,
            "gates_per_cycle": round(program.gate_count * batch / program.cycles, 2),
            "max_error": error,
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    experiment = Experiment(arguments.experiment_dir.resolve())
    all_rows = []
    print(f"{'circuit':26s}{'all gates':>10}{'run':>7} lanes batch{'slots':>7}{'cycles':>8}{'gates/cycle':>12}{'max error':>11}")
    for name, circuit, roots, contexts in [*gadget_cases(experiment), *transformer_cases(experiment)]:
        total_gates = len(compiler.reachable_gates(circuit, roots))
        for row in evaluate(name, circuit, roots, contexts):
            all_rows.append({**row, "all_gates": total_gates})
            print(f"{name:26s}{total_gates:10d}{row['gates_run']:7d}{row['lanes']:6d}{row['batch']:6d}"
                  f"{row['slots']:7d}{row['cycles']:8d}{row['gates_per_cycle']:12.2f}{row['max_error']:11.1e}", flush=True)
    if arguments.output:
        arguments.output.write_text(json.dumps(all_rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
