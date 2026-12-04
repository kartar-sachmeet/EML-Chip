# EML graph throughput and locality

The workload is a fork and join on four independent real bfloat16 inputs. An EML gate evaluates the chip's approximation to exp(x) − ln(y) and rounds once. All three implementations preserve the two intermediate bfloat16 results.

```mermaid
flowchart LR
  A["a, b"] --> P["p = EML(a,b)"]
  C["c, d"] --> Q["q = EML(c,d)"]
  P --> R["result = EML(p,q)"]
  Q --> R
```

## Measured CPU and modeled hardware

| Execution | Million complete graphs/s | Basis |
|---|---:|---|
| Core i9-9980HK, one thread | 14.63 | Measured, median of five |
| Same CPU, eight threads | 82.91 | Measured, median of five |
| Current 20 MHz byte interface, operands resident | ≤0.833 | Two command bytes per gate, four clocks per byte |
| Same interface, four fresh inputs per graph | ≤0.278 | Twelve extra write bytes, fixed output slot already selected, excludes host readback time |
| Direct issue, 1 lane | 6.67 | 4,096 graphs, 12,291 scheduled cycles |
| Direct issue, 16 lanes | 106.25 | 4,096 graphs, 771 scheduled cycles |
| Direct issue, 64 lanes | 420.10 | 4,096 graphs, 195 scheduled cycles |
| Direct issue, 1,024 lanes | 5,461.33 | 4,096 graphs, 15 scheduled cycles |

CPU benchmark uses GCC 16.2, native optimization, two precomputed unary lookup tables covering all 16-bit inputs, and integer alignment and rounding. The timed loop fuses all three gates and processes 4,194,304 independent input rows (40 MiB total input and output). Each input is sampled uniformly from the 128 bfloat16 values in [1, 2). That keeps timed arithmetic finite and the active table region small. Table generation, allocation and input generation are outside timing. Before timing, 10,000 mixed-domain graphs were checked against the Python model at both branches and at the join. The one- and eight-thread checksums both equaled 71,426,737,537. These rates characterize this workload and implementation. They do not establish an optimum CPU rate.

The modeled array feeds each lane one gate per clock and uses the repository's four-cycle issue-to-dependent-issue assumption. It has ideal operand access, writeback, scheduling and interconnect. It excludes loading the array and delivering results. Sustained system throughput is bounded by the smaller of scheduled throughput and sustained external bandwidth divided by 10 bytes per independent graph. For 64 lanes to deliver 420 M graphs/s, the system must move at least 4.20 GB/s externally, as well as supply the internal operand ports. That would yield 5.07× the measured eight-thread CPU rate. A practical design needs 19.7% of that scheduled rate to break even. At 1,024 lanes the corresponding requirements are 54.6 GB/s and 65.9× under the model. No array has been placed or timed at those sizes. As an area sanity check, copying the whole 0.2314 mm² prototype macro 64 or 1,024 times would occupy 14.8 or 237 mm² before shared infrastructure. A purpose-built lane array needs its own floorplan.

## What scheduling buys

One graph takes nine cycles on one pipelined lane or eight on two or more in the scheduling model. Increasing to 1,024 lanes therefore changes single-result latency from 450 ns to 400 ns at 20 MHz. The throughput gain comes from independent iterations. A loop feeding each result to the next retains that recurrence. Reassociating a floating-point reduction can change output bits.

[The existing compiler](../model/eml_compiler.py) schedules ready gates on the longest remaining dependency chain first, interleaves contexts, and reuses slots after the last reader. Its simulator targets the complex design. [The schedule experiment](../bench/schedule.py) uses the repository's separate real-lane list scheduler directly on the unrolled graph. Its schedule is an arithmetic bound with unlimited live storage. To implement this on a larger chip, assign batches to local lane groups, keep p and q there until their join, recycle slots, and constrain the scheduler by bank ports, bypass latency and live slots. For example, one lane with four independent contexts can issue four p gates, four q gates and four joins in twelve consecutive clocks. This needs local operands already available and space for live values. It requires a sequencer or buffered issue interface on the prototype.

## Distance, traffic and GPU comparison

In the [slow-corner timing report](../tinytapeout/runs/last_signoff20/12-openroad-stapostpnr/max_ss_125C_3v00/max.rpt), the first setup path goes from _9387_ to _9455_. Their placement origins are 145.04 µm apart by Manhattan distance. Summing the Manhattan distances between successive cell origins along its 36 connections gives 1,104.88 µm. These are placement distances, not routed pin lengths. The clock-to-D data delay is 50.928177 − 6.082786 = 44.845391 ns. Summing the incremental sink-pin delays immediately following the data nets gives 0.031130 ns, or 0.069% of that path. Driver delays already include capacitive load and inserted buffers. Removing only that explicit net-delay term would change this path by about 1.0007×. Predicting the effect of shorter routes on cell delays needs placement, extraction and timing of the alternative. Neither the CPU nor the GPU has comparable per-operation routing data here.

If separate kernels send both intermediate words to external memory and load them back, they move 18 bytes per graph. A fused graph moves 10. The resulting bandwidth-limited speedup is at most 1.8× at equal bandwidth under those assumptions. A fused CPU or GPU kernel can keep both intermediates in registers too. If the two intermediate store/load pairs move over distance D instead of local distance d, the difference is 64 × (D − d) bit-distance units per graph. This metric describes data movement. It cannot determine latency without knowing the memory hierarchy, buffering, overlap and gate delays.

[NVIDIA specifies 3.35 TB/s for H100 SXM](https://www.nvidia.com/en-us/data-center/h100/). A fused stream reading four fresh words and writing one word through HBM has a **bandwidth-only ceiling** of 335 billion graphs/s, before any instruction or lookup cost. A 64-lane array at the schedule above would tie a GPU actually delivering 420 M graphs/s. A 1,024-lane array would tie one delivering 5.46 billion graphs/s. These equal 0.13% and 1.63% of the HBM ceiling, respectively. Only a timed fused GPU kernel can establish a GPU speedup. This host exposed neither a CUDA device nor nvcc. The included CUDA benchmark is uncompiled and unmeasured here. Its repeated 40 MiB working set may benefit from GPU cache. Its device-resident result should be reported separately from host transfers and from a larger-than-cache stream.

## Reproduce

From the eml-chip directory on a little-endian Linux host with GCC and OpenMP:

```sh
python3 bench/prepare.py /tmp/eml-graph.bin
g++ -O3 -march=native -fopenmp bench/graph.cc -o /tmp/eml-graph
OMP_NUM_THREADS=1 OMP_PLACES=cores OMP_PROC_BIND=spread /tmp/eml-graph /tmp/eml-graph.bin
OMP_NUM_THREADS=8 OMP_PLACES=cores OMP_PROC_BIND=spread /tmp/eml-graph /tmp/eml-graph.bin
python3 bench/schedule.py
```

For H100 with a CUDA toolkit, use the same generated data file:

```sh
nvcc -std=c++17 -O3 -arch=sm_90 bench/graph.cu -o /tmp/eml-graph-gpu
/tmp/eml-graph-gpu /tmp/eml-graph.bin
```
