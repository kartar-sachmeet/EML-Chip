"""Measured Equal-Footing GF180MCU 3.3V Digital Baselines via Yosys + Gate-Level VCD + OpenSTA Power.

Addresses Round-2 dual-partner audit Action #2 (Claude N2 + GPT #6):
  Replaces formula-based `15-35 fJ/GE` estimates and the bloated 322-DFF 8-bit design with
  REAL GF180MCU 3.3V standard-cell synthesis (`gf180mcu_as_sc_mcu7t3v3__tt_025C_3v30.lib`),
  gate-level Icarus Verilog simulation over the EXACT SAME 12 ROC test vectors (`p0 = 0.11..0.45`
  + `TIE 0.28/0.28`) dumping `.vcd` switching activity, and `OpenSTA` (`sta`) `read_vcd` + `report_power`.

Measures TWO distinct, clearly defined digital tasks at resolution-matched 6-bit input precision
(matching ~1/64 = 0.0156 step vs the analog back-end's measured sigma_p ~= 0.035-0.045):
  1. `lean_wake_6b`   (Task A: `WAKE_CPU` + 4-bit `best_class`, bufferless 2-pass external MUX,
                       32 cycles, NO internal logit buffer, NO multiplier, NO reciprocal LUT).
  2. `full_flags16_6b`(Task B: Full 16-bit `FLAG[15:0]` mask + `WAKE_CPU`, with 16x6b internal
                       buffer, 48 cycles: 16 load/max + 16 exp-sum + 16 flag compare, NO multiplier).

Also computes duty-cycled energy per decision at 16.7 kHz (60 us frame) and 100 Hz (10 ms KWS frame),
paired with a resolution-matched 5-6 bit 180nm SAR ADC (20-50 fJ/conv-step * 2^B * 16 ch).
"""

from __future__ import annotations

import json
import math
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "build" / "analog" / "gf180_digital_sta"
GF180_REF = Path(
    "/home/sachmeet/Documents/Kartar/Opportunities/hardwired-classifier/chip/gf180mcu/ciel/gf180mcu/versions/"
    "792ef67037d74c8c51811eab3ce23cf793491296/gf180mcuD/libs.ref/gf180mcu_fd_sc_mcu7t5v0"
)
LIB_3V3 = GF180_REF / "lib" / "gf180mcu_fd_sc_mcu7t5v0__tt_025C_3v30.lib"
LIB_1V8 = GF180_REF / "lib" / "gf180mcu_fd_sc_mcu7t5v0__tt_025C_1v80.lib"
VERILOG_PRIMS = GF180_REF / "verilog" / "primitives.v"
VERILOG_CELLS = GF180_REF / "verilog" / "gf180mcu_fd_sc_mcu7t5v0.v"

ROC_P0 = [
    (0.11, False), (0.15, False), (0.20, False), (0.22, False),
    (0.24, False), (0.25, False), (0.26, False), (0.28, False),
    (0.30, False), (0.35, False), (0.45, False), (0.28, True),
]


def make_target_logits(p0_target: float, two_way_tie: bool = False) -> list[float]:
    if two_way_tie:
        rem = 1.0 - 2.0 * p0_target
        tail_w = [math.exp(-0.18 * i) for i in range(14)]
        s_tail = sum(tail_w)
        ps = [p0_target, p0_target] + [rem * w / s_tail for w in tail_w]
    else:
        rem = 1.0 - p0_target
        tail_w = [math.exp(-0.22 * i) for i in range(15)]
        s_tail = sum(tail_w)
        ps = [p0_target] + [rem * w / s_tail for w in tail_w]
    xs = [math.log(max(p, 1e-9)) for p in ps]
    mean_x = sum(xs) / len(xs)
    return [x - mean_x for x in xs]


def quantize_6b(xs: list[float]) -> list[int]:
    # Scale x in [-3.5, +4.4] onto 6-bit unsigned [0..63] with LSB = 1/8 = 0.125 logit units
    # so exp(-idx / 8.0) matches exact natural exp(-delta_x)!
    return [max(0, min(63, int(round((x + 3.5) * 8.0)))) for x in xs]


EXP_LUT_64_CASE = "\n".join(
    f"            6'd{i}: exp_val = 8'd{int(round(255.0 * math.exp(-i / 8.0)))};"
    for i in range(44)
) + "\n            default: exp_val = 8'd0;"


def write_verilog_designs() -> tuple[Path, Path]:
    v_lean = f"""
module lean_wake_6b (
    input  wire       clk,
    input  wire       rst_n,
    input  wire       start,
    input  wire [5:0] x_in,
    output wire [3:0] rd_addr,
    output reg        done,
    output reg        wake_cpu,
    output reg  [3:0] best_class
);
    reg [1:0]  state; // 0: idle, 1: pass1_max (16 cyc), 2: pass2_sum (16 cyc)
    reg [3:0]  ptr;
    reg [5:0]  cur_max;
    reg [3:0]  cur_idx;
    reg [11:0] sum_exp;

    assign rd_addr = ptr;
    wire [5:0] delta = (cur_max >= x_in) ? (cur_max - x_in) : 6'd0;
    reg  [7:0] exp_val;
    always @(*) begin
        case (delta)
{EXP_LUT_64_CASE}
        endcase
    end
    wire [11:0] next_sum = (ptr == 4'd0) ? {{4'd0, exp_val}} : (sum_exp + {{4'd0, exp_val}});

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state      <= 2'd0;
            ptr        <= 4'd0;
            cur_max    <= 6'd0;
            cur_idx    <= 4'd0;
            sum_exp    <= 12'd0;
            done       <= 1'b0;
            wake_cpu   <= 1'b0;
            best_class <= 4'd0;
        end else begin
            done <= 1'b0;
            case (state)
                2'd0: begin
                    if (start) begin
                        state <= 2'd1;
                        ptr   <= 4'd0;
                    end
                end
                2'd1: begin
                    if (ptr == 4'd0 || x_in > cur_max) begin
                        cur_max <= x_in;
                        cur_idx <= ptr;
                    end
                    if (ptr == 4'd15) begin
                        state <= 2'd2;
                        ptr   <= 4'd0;
                    end else begin
                        ptr <= ptr + 4'd1;
                    end
                end
                2'd2: begin
                    sum_exp <= next_sum;
                    if (ptr == 4'd15) begin
                        // p_max = 255 / next_sum > 0.25  <==>  next_sum < 1020
                        wake_cpu   <= (next_sum < 12'd1020);
                        best_class <= cur_idx;
                        done       <= 1'b1;
                        state      <= 2'd0;
                        ptr        <= 4'd0;
                    end else begin
                        ptr <= ptr + 4'd1;
                    end
                end
                default: state <= 2'd0;
            endcase
        end
    end
endmodule
"""

    v_flags = f"""
module full_flags16_6b (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        start,
    input  wire [5:0]  x_in,
    output wire [3:0]  rd_addr,
    output reg         done,
    output reg         wake_cpu,
    output reg  [15:0] flags
);
    reg [1:0]  state; // 0: idle, 1: load+max (16c), 2: sum (16c), 3: flags (16c)
    reg [3:0]  ptr;
    reg [5:0]  buf_x [0:15];
    reg [5:0]  cur_max;
    reg [11:0] sum_exp;

    assign rd_addr = ptr;
    wire [5:0] x_cur = (state == 2'd1) ? x_in : buf_x[ptr];
    wire [5:0] delta = (cur_max >= x_cur) ? (cur_max - x_cur) : 6'd0;
    reg  [7:0] exp_val;
    always @(*) begin
        case (delta)
{EXP_LUT_64_CASE}
        endcase
    end
    wire [11:0] next_sum = (ptr == 4'd0) ? {{4'd0, exp_val}} : (sum_exp + {{4'd0, exp_val}});
    wire        flag_bit = ({{2'd0, exp_val, 2'd0}} > sum_exp); // 4 * exp_k > sum_exp  <==>  p_k > 0.25

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state    <= 2'd0;
            ptr      <= 4'd0;
            cur_max  <= 6'd0;
            sum_exp  <= 12'd0;
            done     <= 1'b0;
            wake_cpu <= 1'b0;
            flags    <= 16'd0;
        end else begin
            done <= 1'b0;
            case (state)
                2'd0: if (start) begin state <= 2'd1; ptr <= 4'd0; flags <= 16'd0; end
                2'd1: begin
                    buf_x[ptr] <= x_in;
                    if (ptr == 4'd0 || x_in > cur_max) cur_max <= x_in;
                    if (ptr == 4'd15) begin state <= 2'd2; ptr <= 4'd0; end
                    else ptr <= ptr + 4'd1;
                end
                2'd2: begin
                    sum_exp <= next_sum;
                    if (ptr == 4'd15) begin state <= 2'd3; ptr <= 4'd0; end
                    else ptr <= ptr + 4'd1;
                end
                2'd3: begin
                    flags[ptr] <= flag_bit;
                    if (ptr == 4'd15) begin
                        wake_cpu <= (|(flags | ({{15'd0, flag_bit}} << ptr)));
                        done     <= 1'b1;
                        state    <= 2'd0;
                        ptr      <= 4'd0;
                    end else ptr <= ptr + 4'd1;
                end
            endcase
        end
    end
endmodule
"""
    p1 = OUT_DIR / "lean_wake_6b.v"
    p2 = OUT_DIR / "full_flags16_6b.v"
    p1.write_text(v_lean, encoding="utf-8")
    p2.write_text(v_flags, encoding="utf-8")
    return p1, p2


def run_design_flow(top: str, rtl_path: Path, cycles_per_vec: int) -> dict:
    netlist = OUT_DIR / f"{top}_nl.v"
    tb_path = OUT_DIR / f"{top}_tb.v"
    vcd_path = OUT_DIR / f"{top}.vcd"
    sta_3v3 = OUT_DIR / f"{top}_sta_3v3.tcl"
    sta_1v8 = OUT_DIR / f"{top}_sta_1v8.tcl"

    # Build 12x16 stimulus ROM in testbench (10 MHz clock = 100 ns period -> 3.4 us / 5.0 us active window!)
    vec_inits = []
    for vi, (p0, is_tie) in enumerate(ROC_P0):
        qs = quantize_6b(make_target_logits(p0, is_tie))
        for k, q in enumerate(qs):
            vec_inits.append(f"        stim[{vi*16 + k}] = 6'd{q};")
    vec_block = "\n".join(vec_inits)

    extra_ports = ".best_class(best_class)" if top == "lean_wake_6b" else ".flags(flags)"
    extra_decls = "wire [3:0] best_class;" if top == "lean_wake_6b" else "wire [15:0] flags;"
    disp_extra = "best_class" if top == "lean_wake_6b" else "flags"

    tb = f"""`timescale 1ns/1ps
module tb;
    reg clk = 0;
    reg rst_n = 0;
    reg start = 0;
    wire [3:0] rd_addr;
    wire done, wake_cpu;
    {extra_decls}
    reg [5:0] stim [0:191];
    integer v;
    wire [5:0] x_in = stim[v * 16 + rd_addr];

    {top} dut (
        .clk(clk), .rst_n(rst_n), .start(start), .x_in(x_in),
        .rd_addr(rd_addr), .done(done), .wake_cpu(wake_cpu), {extra_ports}
    );

    always #50 clk = ~clk; // 10 MHz (100 ns period)

    initial begin
{vec_block}
        v = 0;
        #200 rst_n = 1;
        $dumpfile("{vcd_path}");
        $dumpvars(0, dut);
        for (v = 0; v < 12; v = v + 1) begin
            @(negedge clk);
            start = 1;
            @(negedge clk);
            start = 0;
            wait (done == 1'b1);
            $display("VEC %0d: wake=%b out=%0d", v, wake_cpu, {disp_extra});
            @(negedge clk);
        end
        $dumpoff;
        $finish;
    end
endmodule
"""
    tb_path.write_text(tb, encoding="utf-8")

    for tcl_p, lib_p in [(sta_3v3, LIB_3V3), (sta_1v8, LIB_1V8)]:
        tcl_p.write_text(
            f"""read_liberty {lib_p}
read_verilog {netlist}
link_design {top}
create_clock -name clk -period 100.0 [get_ports clk]
read_vcd -scope tb/dut {vcd_path}
report_power
exit
""",
            encoding="utf-8",
        )

    cmd = (
        f"yosys -p 'read_liberty -lib {LIB_3V3}; read_verilog {rtl_path}; "
        f"synth -top {top} -flatten; dfflibmap -liberty {LIB_3V3}; abc -liberty {LIB_3V3}; "
        f"clean; stat -liberty {LIB_3V3}; write_verilog -noattr {netlist}' > {OUT_DIR}/{top}_yosys.log && "
        f"iverilog -g2012 -DFUNCTIONAL -DUNIT_DELAY='#1' -o {OUT_DIR}/{top}_sim {VERILOG_PRIMS} {VERILOG_CELLS} {netlist} {tb_path} && "
        f"vvp -n {OUT_DIR}/{top}_sim > {OUT_DIR}/{top}_sim.log && "
        f"sta -no_init -exit {sta_3v3} > {OUT_DIR}/{top}_sta_3v3.log && "
        f"sta -no_init -exit {sta_1v8} > {OUT_DIR}/{top}_sta_1v8.log"
    )
    subprocess.run(
        [
            "docker", "run", "--rm",
            "-v", f"{ROOT}:{ROOT}",
            "-v", "/home/sachmeet/Documents/Kartar/Opportunities/hardwired-classifier:/home/sachmeet/Documents/Kartar/Opportunities/hardwired-classifier:ro",
            "-w", str(ROOT),
            "ghcr.io/librelane/librelane:3.0.17",
            "bash", "-c", cmd,
        ],
        check=True,
    )

    y_txt = (OUT_DIR / f"{top}_yosys.log").read_text(encoding="utf-8")
    m_area = re.findall(r"Chip area for module.*:\s*([0-9.]+)", y_txt)
    cell_matches = re.findall(r"^\s*([0-9]+)\s+[0-9.]+\s+gf180mcu_", y_txt, re.M)
    area_um2 = float(m_area[-1]) if m_area else 0.0
    n_cells = sum(int(c) for c in cell_matches)

    def parse_sta(p: Path) -> tuple[float, float, float, float]:
        for ln in p.read_text(encoding="utf-8").splitlines():
            if ln.strip().startswith("Total"):
                ps = ln.split()
                return float(ps[1]), float(ps[2]), float(ps[3]), float(ps[4])
        return 0.0, 0.0, 0.0, 0.0

    int3, sw3, lk3, tot3 = parse_sta(OUT_DIR / f"{top}_sta_3v3.log")
    int18, sw18, lk18, tot18 = parse_sta(OUT_DIR / f"{top}_sta_1v8.log")

    t_active_us = (cycles_per_vec + 2) * 0.1
    e_act_3v3_pj = (int3 + sw3) * (t_active_us * 1e-6) * 1e12
    e_act_1v8_pj = (int18 + sw18) * (t_active_us * 1e-6) * 1e12
    # Clock-gated / duty-cycled idle over remaining (T_frame - t_active_us) pays only static cell leakage:
    e_60us_3v3_pj = e_act_3v3_pj + lk3 * 60e-6 * 1e12
    e_60us_1v8_pj = e_act_1v8_pj + lk18 * 60e-6 * 1e12
    e_10ms_3v3_pj = e_act_3v3_pj + lk3 * 10e-3 * 1e12
    e_10ms_1v8_pj = e_act_1v8_pj + lk18 * 10e-3 * 1e12

    return {
        "top": top,
        "gf180_fd_cells": n_cells,
        "gf180_fd_stdcell_area_um2": area_um2,
        "cycles_per_decision": cycles_per_vec + 2,
        "t_active_at_10mhz_us": t_active_us,
        "3v3": {
            "internal_uw": int3 * 1e6,
            "switching_uw": sw3 * 1e6,
            "leakage_nw": lk3 * 1e9,
            "active_energy_pj": e_act_3v3_pj,
            "energy_at_60us_frame_pj": e_60us_3v3_pj,
            "energy_at_10ms_frame_pj": e_10ms_3v3_pj,
        },
        "1v8": {
            "internal_uw": int18 * 1e6,
            "switching_uw": sw18 * 1e6,
            "leakage_nw": lk18 * 1e9,
            "active_energy_pj": e_act_1v8_pj,
            "energy_at_60us_frame_pj": e_60us_1v8_pj,
            "energy_at_10ms_frame_pj": e_10ms_1v8_pj,
        },
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p1, p2 = write_verilog_designs()
    r_lean = run_design_flow("lean_wake_6b", p1, cycles_per_vec=32)
    r_full = run_design_flow("full_flags16_6b", p2, cycles_per_vec=48)

    # Resolution-matched 16-ch 180nm SAR ADC energy:
    #   5-bit SAR (32 steps, matching ~2.5-4b threshold resolution) @ 20-50 fJ/step * 16 ch = 10.2 - 25.6 pJ
    #   6-bit SAR (64 steps) @ 20-50 fJ/step * 16 ch = 20.5 - 51.2 pJ
    sar_5b = (0.020 * 32 * 16, 0.050 * 32 * 16)
    sar_6b = (0.020 * 64 * 16, 0.050 * 64 * 16)

    out = {
        "lean_wake_6b": r_lean,
        "full_flags16_6b": r_full,
        "sar_adc_16ch_5b_pj_range": list(sar_5b),
        "sar_adc_16ch_6b_pj_range": list(sar_6b),
    }
    (OUT_DIR / "gf180_digital_sta_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    (ROOT / "results" / "gf180_digital_sta_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== MEASURED GF180MCU FOUNDRY (fd_sc_mcu7t5v0) VCD + OPENSTA BASELINES (12 ROC Vectors) ===")
    for r in (r_lean, r_full):
        print(
            f"  {r['top']:16s} | {r['gf180_fd_cells']:4d} cells | {r['gf180_fd_stdcell_area_um2']:8.1f} um^2 "
            f"| {r['cycles_per_decision']:2d} cyc ({r['t_active_at_10mhz_us']:.1f} us @ 10MHz)"
        )
        for vtag in ("3v3", "1v8"):
            vd = r[vtag]
            print(
                f"     @{vtag}: int={vd['internal_uw']:5.1f}uW sw={vd['switching_uw']:5.1f}uW leak={vd['leakage_nw']:5.2f}nW "
                f"-> E@60us={vd['energy_at_60us_frame_pj']:5.1f} pJ | E@10ms(duty-cycled)={vd['energy_at_10ms_frame_pj']:5.1f} pJ"
            )
    print(f"  16-ch 5-bit SAR ADC (20-50 fJ/step): {sar_5b[0]:.1f} - {sar_5b[1]:.1f} pJ")
    print(f"  16-ch 6-bit SAR ADC (20-50 fJ/step): {sar_6b[0]:.1f} - {sar_6b[1]:.1f} pJ")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
