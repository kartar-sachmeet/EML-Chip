"""Profile the EML experiment's circuits for chip design: parallelism, schedule length, live
values, and whether each circuit can run on real-only (non-complex) arithmetic.

    python model/analyse_experiment_circuits.py --experiment-dir ../../Kartar2/ExperimentEML

Run with the experiment's own virtualenv (it needs mpmath and the `eml` package).
"""

import argparse
import cmath
import json
import math
import random
import sys
from pathlib import Path

PIPELINE_LATENCY = 4  # cycles from issue to result in rtl/eml_unit.v
LANE_COUNTS = (1, 2, 4, 8)
ONE_LEAF_SYMBOL = 0


def gate_graph(circuit, roots):
    """Gates reachable from the roots, in topological order. Leaves are nodes too (left < 0)."""
    reachable = sorted(circuit.reachable(*roots))
    gates = [node for node in reachable if circuit.left[node] >= 0]
    return gates


def depths_and_heights(circuit, gates):
    depth, height = {}, {}
    for node in gates:
        operands = [circuit.left[node], circuit.right[node]]
        depth[node] = 1 + max((depth.get(operand, 0) for operand in operands), default=0)
    consumers = {node: [] for node in gates}
    for node in gates:
        for operand in (circuit.left[node], circuit.right[node]):
            if operand in consumers:
                consumers[operand].append(node)
    for node in reversed(gates):
        height[node] = 1 + max((height[consumer] for consumer in consumers[node]), default=0)
    return depth, height, consumers


def list_schedule(circuit, gates, height, consumers, roots, lanes, latency):
    """Cycles to run every gate on `lanes` pipelined units, longest-remaining-path first,
    and the most values that must be held at once (computed and still awaited, or a root)."""
    import heapq
    gate_set = set(gates)
    unfinished_operands = {node: len({circuit.left[node], circuit.right[node]} & gate_set) for node in gates}
    remaining_uses = {node: len(consumers[node]) for node in gates}
    ready = [(-height[node], node) for node in gates if unfinished_operands[node] == 0]
    heapq.heapify(ready)
    finishing = {}
    root_set = set(roots)
    cycle, issued, live_count, in_flight, peak_live = 0, 0, 0, 0, 0
    while issued < len(gates) or in_flight:
        for finished in finishing.pop(cycle, []):
            in_flight -= 1
            live_count += 1
            for consumer in set(consumers[finished]):
                unfinished_operands[consumer] -= 1
                if unfinished_operands[consumer] == 0:
                    heapq.heappush(ready, (-height[consumer], consumer))
        for _ in range(min(lanes, len(ready))):
            _, node = heapq.heappop(ready)
            finishing.setdefault(cycle + latency, []).append(node)
            issued += 1
            in_flight += 1
            for operand in {circuit.left[node], circuit.right[node]} & gate_set:
                remaining_uses[operand] -= 1 if circuit.left[node] != circuit.right[node] else 2
                if remaining_uses[operand] <= 0 and operand not in root_set:
                    live_count -= 1
        peak_live = max(peak_live, live_count + in_flight)
        cycle += 1
    return cycle - 1, peak_live


def evaluate(circuit, gates, leaf_values, real_only):
    """Every gate's value; real-only gives NaN for ln of a negative, like the chip."""
    values = {}

    def value_of(operand):
        if circuit.left[operand] >= 0:
            return values[operand]
        symbol = -circuit.left[operand] - 1  # a leaf node stores its symbol in `left`
        return 1.0 if symbol == ONE_LEAF_SYMBOL else leaf_values[symbol]

    for node in gates:
        a, b = value_of(circuit.left[node]), value_of(circuit.right[node])
        if real_only:
            exp_a = math.exp(a) if a < 700 else math.inf  # also exp(-inf) = 0, which total arithmetic relies on
            if b != b or a != a or b < 0:
                values[node] = math.nan
            else:
                values[node] = exp_a - (math.log(b) if b > 0 else -math.inf)
        else:
            try:
                exp_a = cmath.exp(a)
            except (OverflowError, ValueError):  # infinite real part, e.g. exp(-inf) after ln(0)
                exp_a = complex(0 if a.real == -math.inf else math.inf if a.real == math.inf else math.nan, 0)
            values[node] = exp_a - (cmath.log(b) if b != 0 else complex(-math.inf, 0))
    return values


def profile(name, circuit, roots, leaf_values):
    gates = gate_graph(circuit, roots)
    depth, height, consumers = depths_and_heights(circuit, gates)
    levels = {}
    for node in gates:
        levels[depth[node]] = levels.get(depth[node], 0) + 1
    complex_values = evaluate(circuit, gates, leaf_values, real_only=False)
    real_values = evaluate(circuit, gates, leaf_values, real_only=True)
    complex_gates = sum(1 for node in gates if abs(complex_values[node].imag) > 1e-9 * max(1, abs(complex_values[node])))
    root_ok = all(
        not math.isnan(real_values[root]) and abs(real_values[root] - complex_values[root].real) <= 1e-6 * max(1, abs(complex_values[root]))
        for root in roots if root in real_values)
    result = {
        "circuit": name, "gates": len(gates), "depth": max(levels), "widest_level": max(levels.values()),
        "average_parallelism": round(len(gates) / max(levels), 1),
        "gates_with_complex_value": complex_gates, "real_only_arithmetic_gives_right_outputs": root_ok,
    }
    for lanes in LANE_COUNTS:
        cycles, peak_live = list_schedule(circuit, gates, height, consumers, roots, lanes, PIPELINE_LATENCY)
        result[f"cycles_{lanes}_lanes"] = cycles
        result[f"live_values_{lanes}_lanes"] = peak_live
    return result


def experiment_circuits(experiment_dir):
    sys.path.insert(0, str(experiment_dir))
    sys.path.insert(0, str(experiment_dir / "experiments"))
    sys.setrecursionlimit(200_000)
    from eml import transformer as T
    from eml.circuit import Circuit
    from eml.tree import var
    from eml import compact as C
    import transformer_circuits as TC

    circuits = []
    x, y = var("x"), var("y")
    gadgets = {"x*y (compact)": C.mul_tree(x, y), "x+y (compact)": C.add_tree(x, y),
               "sqrt(x)": C.sqrt_tree(x), "sinh(x)": C.sinh_tree(x), "ln(x)": C.ln_tree(x)}
    for name, tree in gadgets.items():
        circuit = Circuit()
        circuits.append((name, circuit, [circuit.from_tree(tree)], {1: 0.7, 2: 1.3}))
    builders = [("GELU", TC.build_gelu), ("softmax(4)", TC.build_softmax), ("layernorm(4)", TC.build_layernorm),
                ("attention", TC.build_attention), ("transformer block", TC.build_block)]
    for arithmetic, operations in [("compact", ("real", "compact")), ("total", ("total", "total"))]:
        for name, build in builders:
            inputs = TC.Inputs()
            roots, _ = build(inputs, random.Random(name), T.Ops(*operations))
            compiled = T.Compiled(TC.flat(roots))
            leaf_values = {T.INPUT_BASE + int(key[1:]): float(value) for key, value in inputs.env.items()}
            circuits.append((f"{name} ({arithmetic})", compiled.c, compiled.roots, leaf_values))
    return circuits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    results = [profile(*entry) for entry in experiment_circuits(arguments.experiment_dir.resolve())]
    for result in results:
        print(json.dumps(result))
    if arguments.output:
        arguments.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
