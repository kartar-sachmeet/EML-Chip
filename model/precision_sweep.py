"""How many significand bits must each gate keep for the experiment's circuits to stay usable?

Every gate's result (real and imaginary parts) is rounded to `bits` significant bits, as a
floating-point eml unit would, and the outputs are compared with double precision.

    <experiment venv>/bin/python model/precision_sweep.py --experiment-dir ../../Kartar2/ExperimentEML
"""

import argparse
import cmath
import math
from pathlib import Path

from analyse_experiment_circuits import experiment_circuits, gate_graph

SIGNIFICAND_BITS = (8, 11, 16, 24, 32)  # bfloat16, fp16, 16-bit, fp32, 32-bit


def round_bits(value, bits):
    if value == 0 or math.isinf(value) or math.isnan(value):
        return value
    fraction, exponent = math.frexp(value)
    return math.ldexp(round(fraction * (1 << bits)), exponent - bits)


def complex_eml(a, b):
    try:
        exp_a = cmath.exp(a)
    except (OverflowError, ValueError):
        exp_a = complex(0 if a.real == -math.inf else math.inf if a.real == math.inf else math.nan, 0)
    return exp_a - (cmath.log(b) if b != 0 else complex(-math.inf, 0))


def outputs(circuit, roots, leaf_values, bits):
    values = {}
    for node in gate_graph(circuit, roots):
        a, b = (values[o] if circuit.left[o] >= 0 else complex(1.0 if circuit.left[o] == -1 else leaf_values[-circuit.left[o] - 1])
                for o in (circuit.left[node], circuit.right[node]))
        result = complex_eml(a, b)
        values[node] = complex(round_bits(result.real, bits), round_bits(result.imag, bits)) if bits else result
    return [values[root] for root in roots]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", type=Path, required=True)
    arguments = parser.parse_args()
    print(f"{'circuit':28s}" + "".join(f"{bits:>11d}b" for bits in SIGNIFICAND_BITS) + "   (worst relative output error)")
    for name, circuit, roots, leaf_values in experiment_circuits(arguments.experiment_dir.resolve()):
        exact = outputs(circuit, roots, leaf_values, None)
        row = []
        for bits in SIGNIFICAND_BITS:
            rounded = outputs(circuit, roots, leaf_values, bits)
            errors = [abs(r - e) / max(1.0, abs(e)) for r, e in zip(rounded, exact)]
            row.append(max(errors))
        print(f"{name:28s}" + "".join(f"{error:12.1e}" for error in row))


if __name__ == "__main__":
    main()
