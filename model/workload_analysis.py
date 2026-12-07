"""Split EML transformer work into what each token must compute and what can be done once per
weight, and measure the memory each choice costs. This decides the memory/compute trade-off of
the SIMT design (docs/architecture.md).

A gate is
  constant     every leaf is 1: folded by the compiler, costs nothing at run time
  weight-only  its leaves are 1 and weights: computed once per weight, stored, reused by every token
  per-token    depends on an activation: every token (thread) computes it
The weight-only gates that feed per-token gates form the "frontier": the values that must be
stored per weight when weights are pre-transformed instead of stored raw.

    <experiment venv>/bin/python model/workload_analysis.py --experiment-dir ../../Kartar2/ExperimentEML
"""

import argparse
import random
import sys
from pathlib import Path

ONE_LEAF_SYMBOL = 0
CONSTANT, WEIGHT_ONLY, PER_TOKEN = "constant", "weight-only", "per-token"


def classify(circuit, roots, is_activation_leaf):
    reachable = sorted(circuit.reachable(*roots))
    kind = {}
    for node in reachable:
        if circuit.left[node] < 0:
            symbol = -circuit.left[node] - 1
            kind[node] = CONSTANT if symbol == ONE_LEAF_SYMBOL else (
                PER_TOKEN if is_activation_leaf(symbol) else WEIGHT_ONLY)
            continue
        operand_kinds = {kind[circuit.left[node]], kind[circuit.right[node]]}
        kind[node] = PER_TOKEN if PER_TOKEN in operand_kinds else (
            WEIGHT_ONLY if WEIGHT_ONLY in operand_kinds else CONSTANT)
    gates = [node for node in reachable if circuit.left[node] >= 0]
    counts = {name: sum(1 for node in gates if kind[node] == name) for name in (CONSTANT, WEIGHT_ONLY, PER_TOKEN)}
    frontier = {operand for node in gates if kind[node] == PER_TOKEN
                for operand in (circuit.left[node], circuit.right[node]) if kind[operand] == WEIGHT_ONLY}
    raw_weights = {node for node in reachable if circuit.left[node] < 0 and kind[node] == WEIGHT_ONLY}
    activations = {node for node in reachable if circuit.left[node] < 0 and kind[node] == PER_TOKEN}
    return counts, len(frontier), len(raw_weights), len(activations)


def gadget_rows(experiment_dir):
    """Binary gadgets with x as the activation and y as the weight (leaf ids 1 and 2)."""
    from eml.circuit import Circuit
    from eml import compact as C
    from eml.tree import var
    x, y = var("x"), var("y")
    for name, tree in [("x*w (mul)", C.mul_tree(x, y)), ("x+w (add)", C.add_tree(x, y)),
                       ("x/w (div)", C.div_tree(x, y)), ("w/x (div)", C.div_tree(y, x)),
                       ("x-w (sub)", C.subtract_tree(x, y))]:
        circuit = Circuit()
        yield name, circuit, [circuit.from_tree(tree)], lambda symbol: symbol == 1


def transformer_rows():
    """The experiment's builders put the token activations first among the inputs."""
    from eml import transformer as T
    import transformer_circuits as TC
    activation_counts = {"layernorm(4)": 4, "attention": 6, "transformer block": 4, "GELU": 1, "softmax(4)": 4}
    builders = [("GELU", TC.build_gelu), ("softmax(4)", TC.build_softmax), ("layernorm(4)", TC.build_layernorm),
                ("attention", TC.build_attention), ("transformer block", TC.build_block)]
    for arithmetic, operations in [("compact", ("real", "compact")), ("total", ("total", "total"))]:
        for name, build in builders:
            inputs = TC.Inputs()
            roots, _ = build(inputs, random.Random(name), T.Ops(*operations))
            compiled = T.Compiled(TC.flat(roots))
            activations = activation_counts[name]
            yield (f"{name} ({arithmetic})", compiled.c, compiled.roots,
                   lambda symbol, a=activations: symbol >= T.INPUT_BASE and symbol - T.INPUT_BASE < a)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", type=Path, required=True)
    directory = parser.parse_args().experiment_dir.resolve()
    sys.path.insert(0, str(directory))
    sys.path.insert(0, str(directory / "experiments"))
    sys.setrecursionlimit(200_000)
    print(f"{'circuit':26s}{'constant':>9}{'weight-only':>12}{'per-token':>10}{'raw weights':>12}"
          f"{'frontier':>9}{'activations':>12}")
    for name, circuit, roots, is_activation in [*gadget_rows(directory), *transformer_rows()]:
        counts, frontier, raw_weights, activations = classify(circuit, roots, is_activation)
        print(f"{name:26s}{counts[CONSTANT]:9d}{counts[WEIGHT_ONLY]:12d}{counts[PER_TOKEN]:10d}"
              f"{raw_weights:12d}{frontier:9d}{activations:12d}")


if __name__ == "__main__":
    main()
