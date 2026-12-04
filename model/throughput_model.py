"""Roofline model of the EML SIMT design running a decoder-only language model.

Per token, every weight is read once and used in one multiply-accumulate (MAC). On the EML
core a MAC is not one operation but a sequence of eml gates, measured on the experiment's
circuits (model/workload_analysis.py):

  compact arithmetic   17 gates per MAC per token, 1 stored value per weight
  total arithmetic     94 gates per MAC, or 69 when the 25 weight-only gates are precomputed
                       and stored (2 values per weight instead of 1)

So the machine is compute-bound until gates/byte of weight traffic falls below the ratio of
lane throughput to memory bandwidth. This prints, for a few model sizes, the gates per token,
the weight bytes per token, and how many lanes a given memory system can feed.

    python model/throughput_model.py
"""

from dataclasses import dataclass

LANE_CLOCK_HZ = 100e6   # FPGA lane clock (100 MHz)
ASIC_CLOCK_HZ = 1000e6  # ASIC lane clock (1 GHz)
BYTES_PER_VALUE = 4     # fp32 baseline


@dataclass(frozen=True)
class Arithmetic:
    name: str
    gates_per_mac: int
    bytes_per_weight: float


ARITHMETIC = [
    Arithmetic("shift-wt INT4->deq (11 g/MAC)", 11, 0.5),  # 4-bit stored, LUT-dequantized on-chip to shift-wt
    Arithmetic("shift-wt INT8->deq (11 g/MAC)", 11, 1.0),  # 8-bit stored, LUT-dequantized on-chip to shift-wt
    Arithmetic("shift-wt fp16 (11 g/MAC)",      11, 4.0),  # 2x fp16 complex shift word
    Arithmetic("compact fp32 (17 g/MAC)",       17, 4.0),
]


@dataclass(frozen=True)
class LanguageModel:
    name: str
    layers: int
    width: int
    feed_forward: int
    context: int
    gqa_ratio: float = 1.0    # kv_heads / q_heads (e.g. 8/32 = 0.25 for Llama-3 8B)
    swiglu: bool = False      # 3 FFN matrices (gate, up, down) instead of 2

    @property
    def weight_macs_per_token(self):
        # Q and O are width x width; K and V are width x (width * gqa_ratio).
        attention_projections = (2.0 + 2.0 * self.gqa_ratio) * self.width * self.width
        ffn_matrices = 3 if self.swiglu else 2
        feed_forward = ffn_matrices * self.width * self.feed_forward
        return int(self.layers * (attention_projections + feed_forward))

    @property
    def attention_macs_per_token(self):
        """Scores q.k and the weighted sum of values over the context; reads the KV cache."""
        return self.layers * 2 * self.context * self.width


MODELS = [
    LanguageModel("TinyStories-1M class", 8, 64, 256, 256),
    LanguageModel("GPT-2 small", 12, 768, 3072, 1024),
    LanguageModel("Llama-3.2 1B", 16, 2048, 8192, 2048, gqa_ratio=0.25, swiglu=True),
    LanguageModel("Llama-3.2 3B", 28, 3072, 8192, 2048, gqa_ratio=8/24, swiglu=True),
    LanguageModel("Llama-3 8B",   32, 4096, 14336, 2048, gqa_ratio=0.25, swiglu=True),
]

MEMORY_SYSTEMS = [
    ("Arty A7 DDR3L (16b)", 1.33e9),
    ("DDR5-6400 2-ch (value)", 102.4e9),
    ("LPDDR5X-8533 256b (best edge)", 273.0e9),
    ("GDDR6 256b (best $/GB/s)", 512.0e9),
]
BATCHES = (1, 8)  # sequences decoded together share every weight read


def main():
    for model in MODELS:
        macs = model.weight_macs_per_token + model.attention_macs_per_token
        print(f"\n{model.name}: {model.weight_macs_per_token / 1e6:.2f} M weight MACs + "
              f"{model.attention_macs_per_token / 1e6:.2f} M attention MACs per token")
        for arithmetic in ARITHMETIC:
            gates = macs * arithmetic.gates_per_mac
            lane_seconds = gates / LANE_CLOCK_HZ
            weight_bytes = model.weight_macs_per_token * arithmetic.bytes_per_weight
            print(f"  {arithmetic.name:31s} {gates / 1e6:9.1f} M gates/token = {lane_seconds:8.3f} lane-s/token, "
                  f"{weight_bytes / 1e6:7.1f} MB weights/token")
            for memory, bandwidth in MEMORY_SYSTEMS:
                cells = []
                for batch in BATCHES:
                    # Lanes the memory can keep busy: compute time = transfer time.
                    fpga_lanes = lane_seconds * batch * bandwidth / weight_bytes
                    asic_lanes = fpga_lanes * (LANE_CLOCK_HZ / ASIC_CLOCK_HZ)
                    tokens_per_second = bandwidth / weight_bytes * batch
                    cells.append(f"b{batch}: {asic_lanes:6.0f} ASIC/{fpga_lanes:7.0f} FPGA -> {tokens_per_second:6.1f} tok/s")
                print(f"      {memory:28s} " + " | ".join(cells))


if __name__ == "__main__":
    main()
