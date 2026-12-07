"""Schedule independent copies of the three-gate graph on the real-lane timing model."""
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
from analyse_experiment_circuits import PIPELINE_LATENCY, depths_and_heights, list_schedule


def schedule(count, lanes):
    left, right, roots = [], [], []
    for _ in range(count):
        base = len(left)
        left.extend([-1, -2, -3, -4, base, base + 2, base + 4])
        right.extend([-1] * 4 + [base + 1, base + 3, base + 5])
        roots.append(base + 6)
    circuit = SimpleNamespace(left=left, right=right)
    gates = [i for i, operand in enumerate(left) if operand >= 0]
    _, height, consumers = depths_and_heights(circuit, gates)
    cycles, _ = list_schedule(circuit, gates, height, consumers, roots, lanes, PIPELINE_LATENCY)
    return cycles


if __name__ == "__main__":
    for lanes in (1, 2, 16, 64, 1024):
        for count in (1, 4096):
            cycles = schedule(count, lanes)
            print(f"{lanes:4} lanes, {count:4} graphs, {cycles:5} cycles, "
                  f"{20 * count / cycles:8.2f} M graphs/s")
