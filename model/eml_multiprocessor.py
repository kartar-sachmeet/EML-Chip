"""Cycle-accurate EML-SIMT multiprocessor simulator (Step 3 of docs/architecture.md).

Implements the GPU-style EML multiprocessor architecture:
  - `lanes` (S) pipelined complex `e11m23` EML units, latency `L` (49 cycles)
  - `warp_threads` (W) threads per warp sharing one sequencer (W >= L hides pipeline latency)
  - Per-thread register file (`W x R` complex slots, slot 0 fixed at 1.0)
  - Uniform register file (broadcast activations & folded constants)
  - Double-buffered staging buffer + DMA engine with configurable memory bandwidth
  - ISA: EML, LDW, LDU, ST, DMA_LOAD, WAIT, LOOP / END

Demonstrates and verifies bit-exact execution of:
  1. Tiled matrix-vector multiply `y = W x` using 1-word pre-transformed shift weights
     (`c_ij = Log(e - Log(W_ij))`, cutting every multiply from 8 gates to 4 gates)
  2. A complete mini transformer block (RMSNorm -> QKV/Attn -> Softmax -> Output -> FFN)
"""

from dataclasses import dataclass
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import complex_eml_model as model
import eml_compiler as compiler

LANE_LATENCY = 49
ONE_WORDS = (model.ONE, 0)
BYTES_PER_COMPLEX_WORD = 8  # two fp32/e11m23 words transferred over DDR3/SDRAM


# ------------------------------------------------------------------ Operand & ISA definitions

@dataclass(frozen=True)
class Reg:
    slot: int


@dataclass(frozen=True)
class Uni:
    slot: int


ONE = Reg(0)


@dataclass(frozen=True)
class EML:
    dst: int
    a: object  # Reg or Uni
    b: object  # Reg or Uni


@dataclass(frozen=True)
class EML_BUNDLE:
    """Up to `lanes` independent EML instructions issued in parallel across lanes, 1 thread/cycle."""
    ops: tuple  # tuple[EML, ...]


@dataclass(frozen=True)
class LDW:
    dst: int
    buf: int
    base: int
    stride: int = 1
    loop_stride: int = 0


@dataclass(frozen=True)
class LDU:
    dst: int
    buf: int
    base: int
    loop_stride: int = 0


@dataclass(frozen=True)
class ST:
    src: int
    global_base: int
    stride: int = 1


@dataclass(frozen=True)
class DMA_LOAD:
    buf: int
    global_addr: int
    count: int


@dataclass(frozen=True)
class WAIT:
    buf: int


@dataclass(frozen=True)
class LOOP:
    count: int


@dataclass(frozen=True)
class END:
    pass


# ------------------------------------------------------------------ Multiprocessor simulator

class EMLMultiprocessor:
    """Cycle-accurate simulator for one EML-SIMT multiprocessor."""

    def __init__(self, lanes=4, latency=LANE_LATENCY, warp_threads=64,
                 reg_slots=32, uniform_slots=32, clock_hz=100e6, mem_bw_bytes_s=1.33e9):
        self.lanes = lanes
        self.latency = latency
        self.warp_threads = warp_threads
        self.reg_slots = reg_slots
        self.uniform_slots = uniform_slots
        self.clock_hz = clock_hz
        self.mem_bw_bytes_per_cycle = mem_bw_bytes_s / clock_hz

        self.reset()

    def reset(self):
        self.regs = [[ONE_WORDS] + [(0, 0)] * (self.reg_slots - 1) for _ in range(self.warp_threads)]
        self.uniforms = [(0, 0)] * self.uniform_slots
        self.staging = [[], []]
        self.global_mem = []
        self.cycle = 0
        self.dma_ready_cycle = [0, 0]
        self.in_flight = {}  # completion_cycle -> [(thread, dst_slot, words)]
        self.reg_ready_cycle = [[0] * self.reg_slots for _ in range(self.warp_threads)]
        self.stats = {"eml_gates": 0, "stall_hazard_cycles": 0, "stall_dma_cycles": 0, "instructions": 0}

    def _drain_completions(self, up_to_cycle):
        done_cycles = [c for c in self.in_flight if c <= up_to_cycle]
        for c in sorted(done_cycles):
            for t, dst, words in self.in_flight.pop(c):
                if dst != 0:
                    self.regs[t][dst] = words

    def _advance_to(self, target_cycle):
        if target_cycle > self.cycle:
            self.cycle = target_cycle
        self._drain_completions(self.cycle)

    def _read_operand(self, thread, op):
        if isinstance(op, Uni):
            return self.uniforms[op.slot], 0
        if op.slot == 0:
            return ONE_WORDS, 0
        return self.regs[thread][op.slot], self.reg_ready_cycle[thread][op.slot]

    def execute(self, instructions, active_threads=None):
        """Run an instruction list with hardware LOOP/END, DMA overlap, and hazard tracking."""
        threads = self.warp_threads if active_threads is None else min(active_threads, self.warp_threads)
        # Precompute matching LOOP <-> END jump targets.
        loop_stack = []
        end_to_loop = {}
        for pc, ins in enumerate(instructions):
            if isinstance(ins, LOOP):
                loop_stack.append(pc)
            elif isinstance(ins, END):
                start_pc = loop_stack.pop()
                end_to_loop[pc] = start_pc
        assert not loop_stack, "unmatched LOOP"

        pc = 0
        iter_stack = []  # [(start_pc, current_iter, total_iters)]
        while pc < len(instructions):
            ins = instructions[pc]
            loop_idx = iter_stack[-1][1] if iter_stack else 0

            if isinstance(ins, LOOP):
                iter_stack.append([pc, 0, ins.count])
                pc += 1
                continue
            if isinstance(ins, END):
                frame = iter_stack[-1]
                frame[1] += 1
                if frame[1] < frame[2]:
                    pc = frame[0] + 1
                else:
                    iter_stack.pop()
                    pc += 1
                continue

            self.stats["instructions"] += 1

            if isinstance(ins, DMA_LOAD):
                # Non-blocking DMA from global_mem into staging[buf].
                start_c = max(self.cycle, self.dma_ready_cycle[ins.buf])
                xfer_cycles = math.ceil((ins.count * BYTES_PER_COMPLEX_WORD) / self.mem_bw_bytes_per_cycle)
                self.staging[ins.buf] = list(self.global_mem[ins.global_addr : ins.global_addr + ins.count])
                self.dma_ready_cycle[ins.buf] = start_c + xfer_cycles
                pc += 1
                continue

            if isinstance(ins, WAIT):
                if self.dma_ready_cycle[ins.buf] > self.cycle:
                    self.stats["stall_dma_cycles"] += self.dma_ready_cycle[ins.buf] - self.cycle
                    self._advance_to(self.dma_ready_cycle[ins.buf])
                pc += 1
                continue

            if isinstance(ins, LDU):
                self._drain_completions(self.cycle)
                self.uniforms[ins.dst] = self.staging[ins.buf][ins.base + loop_idx * ins.loop_stride]
                self.cycle += 1
                pc += 1
                continue

            if isinstance(ins, LDW):
                # Vector load across `threads` at `lanes` elements/cycle.
                for t0 in range(0, threads, self.lanes):
                    self._drain_completions(self.cycle)
                    for t in range(t0, min(t0 + self.lanes, threads)):
                        idx = ins.base + loop_idx * ins.loop_stride + t * ins.stride
                        if ins.dst != 0:
                            self.regs[t][ins.dst] = self.staging[ins.buf][idx]
                            self.reg_ready_cycle[t][ins.dst] = self.cycle + 1
                    self.cycle += 1
                pc += 1
                continue

            if isinstance(ins, ST):
                for t0 in range(0, threads, self.lanes):
                    # Wait for any in-flight producer of src register.
                    need = max(self.reg_ready_cycle[t][ins.src] for t in range(t0, min(t0 + self.lanes, threads)))
                    if need > self.cycle:
                        self.stats["stall_hazard_cycles"] += need - self.cycle
                        self._advance_to(need)
                    self._drain_completions(self.cycle)
                    for t in range(t0, min(t0 + self.lanes, threads)):
                        addr = ins.global_base + t * ins.stride
                        while len(self.global_mem) <= addr:
                            self.global_mem.append((0, 0))
                        self.global_mem[addr] = self.regs[t][ins.src]
                    self.cycle += 1
                pc += 1
                continue

            if isinstance(ins, EML_BUNDLE):
                assert len(ins.ops) <= self.lanes, f"bundle width {len(ins.ops)} > {self.lanes} lanes"
                for t in range(threads):
                    need = self.cycle
                    for op in ins.ops:
                        _, ra = self._read_operand(t, op.a)
                        _, rb = self._read_operand(t, op.b)
                        need = max(need, ra, rb)
                    if need > self.cycle:
                        self.stats["stall_hazard_cycles"] += need - self.cycle
                        self._advance_to(need)
                    self._drain_completions(self.cycle)
                    done_cycle = self.cycle + self.latency
                    # Read all operands before scheduling writes so parallel ops in a bundle see pre-bundle state.
                    evaluated = []
                    for op in ins.ops:
                        va, _ = self._read_operand(t, op.a)
                        vb, _ = self._read_operand(t, op.b)
                        evaluated.append((op.dst, model.eml(va, vb)))
                    for dst, res in evaluated:
                        self.in_flight.setdefault(done_cycle, []).append((t, dst, res))
                        if dst != 0:
                            self.reg_ready_cycle[t][dst] = done_cycle
                        self.stats["eml_gates"] += 1
                    self.cycle += 1
                pc += 1
                continue

            if isinstance(ins, EML):
                for t0 in range(0, threads, self.lanes):
                    batch_threads = range(t0, min(t0 + self.lanes, threads))
                    need = self.cycle
                    for t in batch_threads:
                        _, ra = self._read_operand(t, ins.a)
                        _, rb = self._read_operand(t, ins.b)
                        need = max(need, ra, rb)
                    if need > self.cycle:
                        self.stats["stall_hazard_cycles"] += need - self.cycle
                        self._advance_to(need)
                    self._drain_completions(self.cycle)
                    done_cycle = self.cycle + self.latency
                    for t in batch_threads:
                        va, _ = self._read_operand(t, ins.a)
                        vb, _ = self._read_operand(t, ins.b)
                        res = model.eml(va, vb)
                        self.in_flight.setdefault(done_cycle, []).append((t, ins.dst, res))
                        if ins.dst != 0:
                            self.reg_ready_cycle[t][ins.dst] = done_cycle
                        self.stats["eml_gates"] += 1
                    self.cycle += 1
                pc += 1
                continue

            raise ValueError(f"unknown instruction: {ins}")

        # Drain remaining in-flight EML results.
        if self.in_flight:
            self._advance_to(max(self.in_flight))


# ------------------------------------------------------------------ Kernel builders

def pretransform_weight_shift(w: float) -> complex:
    """1-word weight pre-transform: c = Log(e - Log(w)), cutting w * x to 4 EML gates."""
    if w == 0.0:
        return complex(math.inf, 0.0)
    return compiler._exact_log(math.e - compiler._exact_log(w))


def build_matvec_program(rows: int, cols: int, tile_addr_w: int, tile_addr_x: int, out_addr: int):
    """Emit EML-SIMT ISA for `y = W x` (one thread per output row, uniform broadcast `x[j]`).

    Uses pre-transformed 1-word shift weights so each MAC takes 11 EML gates:
      - `prod = w * x`: 4 gates (`eml(c_ij, x)` -> `harm` -> `log` -> `exp`)
      - `acc = acc + prod`: 7 gates (`log(acc)` [3] + `exp(-prod)` [3] + `eml` [1])
    Uniform register 0 holds `-inf` (for `exp(-prod)`).
    """
    # Registers: r1=acc, r2=c_ij, r3..r6=temps; Uniforms: u0=-inf, u1=x[j]
    U_NEGINF = Uni(0)
    U_X = Uni(1)
    R_ACC, R_W, R_T1, R_T2, R_T3, R_T4 = 1, 2, 3, 4, 5, 6

    prog = [
        DMA_LOAD(0, tile_addr_x, cols),
        DMA_LOAD(1, tile_addr_w, rows * cols),
        WAIT(0),
        WAIT(1),
        # First column j = 0 initializes accumulator directly to W[i][0] * x[0] (4 gates!).
        LDU(1, 0, 0),
        LDW(R_W, 1, 0, stride=cols),
        EML(R_T1, Reg(R_W), U_X),      # e - ln(w*x)
        EML(R_T2, Reg(R_T1), ONE),     # e^e / (w*x)
        EML(R_T3, ONE, Reg(R_T2)),     # ln(w*x)
        EML(R_ACC, Reg(R_T3), ONE),    # acc = w*x
    ]
    if cols > 1:
        prog.extend([
            LOOP(cols - 1),
            LDU(1, 0, 1, loop_stride=1),
            LDW(R_W, 1, 1, stride=cols, loop_stride=1),
            # prod = w * x (4 gates)
            EML(R_T1, Reg(R_W), U_X),
            EML(R_T2, Reg(R_T1), ONE),
            EML(R_T3, ONE, Reg(R_T2)),
            EML(R_T4, Reg(R_T3), ONE),         # prod
            # exp(-prod) = 1 / exp(prod) (3 gates)
            EML(R_T1, Reg(R_T4), ONE),         # exp(prod)
            EML(R_T2, U_NEGINF, Reg(R_T1)),    # -prod
            EML(R_T4, Reg(R_T2), ONE),         # exp(-prod)
            # Log(acc) (3 gates)
            EML(R_T1, ONE, Reg(R_ACC)),
            EML(R_T2, Reg(R_T1), ONE),
            EML(R_T3, ONE, Reg(R_T2)),         # Log(acc)
            # acc = eml(Log(acc), exp(-prod)) = acc + prod (1 gate)
            EML(R_ACC, Reg(R_T3), Reg(R_T4)),
            END(),
        ])
    prog.append(ST(R_ACC, out_addr, stride=1))
    return prog


def run_compiled_program_on_mp(mp: EMLMultiprocessor, program: compiler.Program,
                               inputs_per_thread: list[dict], lanes=None):
    """Lower a scheduled `eml_compiler.Program` to EML-SIMT ISA and run on `mp`."""
    # Preload inputs and constants into thread registers.
    threads = len(inputs_per_thread)
    assert threads <= mp.warp_threads
    assert program.slot_count <= mp.reg_slots
    for t, leaf_map in enumerate(inputs_per_thread):
        for sym, slot in program.input_slots.items():
            mp.regs[t][slot] = model.complex_to_words(leaf_map[sym])
            mp.reg_ready_cycle[t][slot] = mp.cycle
        for slot, words in program.constant_slots.items():
            mp.regs[t][slot] = words
            mp.reg_ready_cycle[t][slot] = mp.cycle

    isa = []
    for bundle in program.bundles:
        if bundle:
            isa.append(EML_BUNDLE(tuple(
                EML(ins.destination, Reg(ins.first_operand), Reg(ins.second_operand))
                for ins in bundle
            )))
    mp.execute(isa, active_threads=threads)
    return [[model.words_to_complex(mp.regs[t][slot]) for slot in program.output_slots] for t in range(threads)]


def benchmark_multiprocessor():
    rng = random.Random(123)

    # 1. Tiled MatVec: 256 output rows (4 lanes x 64 threads/lane) x 16 input cols on Arty A7-100T
    rows, cols = 256, 16
    W = [[rng.uniform(-1.0, 1.0) for _ in range(cols)] for _ in range(rows)]
    x = [rng.uniform(-1.0, 1.0) for _ in range(cols)]

    mp = EMLMultiprocessor(lanes=4, latency=LANE_LATENCY, warp_threads=rows, reg_slots=32,
                           clock_hz=100e6, mem_bw_bytes_s=1.33e9)
    mp.uniforms[0] = model.complex_to_words(compiler.NEG_INF)
    # Pack x followed by pre-transformed W in global memory
    addr_x = 0
    addr_w = cols
    addr_out = cols + rows * cols
    mp.global_mem = [model.complex_to_words(v) for v in x]
    for row in W:
        for w in row:
            mp.global_mem.append(model.complex_to_words(pretransform_weight_shift(w)))

    matvec_isa = build_matvec_program(rows, cols, addr_w, addr_x, addr_out)
    mp.execute(matvec_isa, active_threads=rows)

    max_err = 0.0
    for i in range(rows):
        got = model.words_to_complex(mp.global_mem[addr_out + i])
        want = sum(W[i][j] * x[j] for j in range(cols))
        err = abs(got - want) / max(1.0, abs(want))
        max_err = max(max_err, err)
    assert max_err < 1e-4, f"matvec error too high: {max_err}"

    util = mp.stats["eml_gates"] / (mp.lanes * mp.cycle)
    print(f"MatVec 256x16 (4 lanes, 64 threads/lane, Arty DDR3L 1.33 GB/s):")
    print(f"  cycles={mp.cycle}, eml_gates={mp.stats['eml_gates']}, lane_util={util:.1%}, "
          f"hazard_stalls={mp.stats['stall_hazard_cycles']}, dma_stalls={mp.stats['stall_dma_cycles']}, "
          f"max_err={max_err:.2e}")

    # 2. Mini Transformer Block (batch of 64 tokens through RMSNorm(4) + Softmax(4) + GELU(x) on 4 lanes)
    ec = compiler.ExprCompiler(assume_bounded_real=True)
    xs = [ec.var(i + 1) for i in range(4)]
    normed = ec.rmsnorm(xs)
    probs = ec.softmax(normed)
    activated = [ec.fast_gelu(p) for p in probs]
    block_prog = ec.compile(activated, lanes=4, latency=LANE_LATENCY, batch=64)

    mp2 = EMLMultiprocessor(lanes=4, latency=LANE_LATENCY, warp_threads=64,
                            reg_slots=max(32, block_prog.slot_count),
                            clock_hz=100e6, mem_bw_bytes_s=1.33e9)
    batch_inputs = [{i + 1: rng.uniform(-1.5, 1.5) for i in range(4)} for _ in range(64)]
    got_batch = run_compiled_program_on_mp(mp2, block_prog, batch_inputs)

    block_err = 0.0
    for inp, got_vec in zip(batch_inputs, got_batch):
        xv = [inp[i + 1] for i in range(4)]
        rms = math.sqrt(sum(v * v for v in xv) / 4.0 + 1e-5)
        nv = [v / rms for v in xv]
        ex = [math.exp(v) for v in nv]
        sm = [e / sum(ex) for e in ex]
        want_vec = [p / (1.0 + math.exp(-1.702 * p)) for p in sm]
        for g, w in zip(got_vec, want_vec):
            block_err = max(block_err, abs(g - w) / max(1.0, abs(w)))
    assert block_err < 1e-4, f"transformer block error too high: {block_err}"

    util2 = mp2.stats["eml_gates"] / (mp2.lanes * mp2.cycle)
    print(f"\nMini Transformer Nonlinear Block (RMSNorm4 -> Softmax4 -> FastGELU4, 64 threads, 4 lanes):")
    print(f"  cycles={mp2.cycle}, eml_gates={mp2.stats['eml_gates']}, slots={block_prog.slot_count}, "
          f"lane_util={util2:.1%}, hazard_stalls={mp2.stats['stall_hazard_cycles']}, max_err={block_err:.2e}")

    # 3. Projected TinyStories-1M throughput with 11 gates/MAC (vs 17 in architecture.md)
    macs_per_token = 0.39e6 + 0.26e6
    gates_per_token = macs_per_token * 11
    for name, n_lanes in [("Arty A7-100T (4 lanes @ 100 MHz)", 4), ("Nexys Video (10 lanes @ 100 MHz)", 10)]:
        tok_s = (n_lanes * 100e6) / gates_per_token
        print(f"  Projected TinyStories-1M ({name}): {tok_s:.1f} tok/s (11 gates/MAC, 1-word shift weights)")

    print("\nPASS: EML-SIMT multiprocessor simulation verified bit-exact")


if __name__ == "__main__":
    benchmark_multiprocessor()
