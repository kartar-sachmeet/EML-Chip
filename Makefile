# Flow: model -> generated tables -> RTL simulated against the model -> Tiny Tapeout sources.
BUILD := build
PYTHON := $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
UNIT_RTL := rtl/eml_unit.v $(BUILD)/eml_tables.v
GENERATED := $(BUILD)/eml_tables.v $(BUILD)/eml_constants.vh
# iverilog and cocotb come from the wafer.space chip template's Nix shell, reused here.
SIMULATION_SHELL := nix develop $(abspath ../hardwired-classifier/chip) --command

.PHONY: all tables accuracy certify benchmark-verticals simulate-unit simulate-bf16-simd simulate-lns simulate-conv simulate-dot-demo simulate-systolic simulate-same-shape synthesize-lns tinytapeout-sources test-tinytapeout clean \
        lane-sources simulate-lane simulate-real-lane synthesize-real-lane simulate-mp simulate-soc simulate-hybrid-sm \
        simulate-cluster simulate-transformer-cluster synthesize-lane synthesize-mixed-mp simulate-hybrid synthesize-hybrid \
        simulate-bilinear synthesize-bilinear
all: simulate-unit simulate-lane

tables $(GENERATED): model/eml_model.py model/generate_rtl_tables.py
	$(PYTHON) model/generate_rtl_tables.py --build-dir $(BUILD)

accuracy:
	$(PYTHON) model/accuracy_report.py

certify:
	$(PYTHON) model/accuracy_report.py --require-arb --json $(BUILD)/bf16_arb_certificates.json
	$(PYTHON) model/test_eml_compiler.py
	$(PYTHON) model/hybrid_ternary_eml_asic.py
	$(PYTHON) model/test_transformer_layer.py

benchmark-verticals:
	$(PYTHON) model/full_4090_benchmarks.py
	$(PYTHON) model/throughput_model.py

$(BUILD)/eml_unit_vectors.txt: model/eml_model.py model/write_test_vectors.py
	$(PYTHON) model/write_test_vectors.py --output $@

$(BUILD)/eml_unit_tb: sim/eml_unit_tb.v $(UNIT_RTL) $(GENERATED)
	$(SIMULATION_SHELL) iverilog -g2012 -I$(BUILD) -o $@ sim/eml_unit_tb.v $(UNIT_RTL)

simulate-unit: $(BUILD)/eml_unit_tb $(BUILD)/eml_unit_vectors.txt
	$(SIMULATION_SHELL) vvp -n $< +vectors=$(BUILD)/eml_unit_vectors.txt | tee $(BUILD)/simulate_unit.log
	grep -q '^PASS' $(BUILD)/simulate_unit.log

$(BUILD)/eml_bf16_simd_tb: sim/eml_bf16_simd_tb.v rtl/eml_bf16_simd.v $(UNIT_RTL) $(GENERATED)
	$(SIMULATION_SHELL) iverilog -g2012 -I$(BUILD) -o $@ sim/eml_bf16_simd_tb.v rtl/eml_bf16_simd.v $(UNIT_RTL)

simulate-bf16-simd: $(BUILD)/eml_bf16_simd_tb $(BUILD)/eml_unit_vectors.txt
	$(SIMULATION_SHELL) vvp -n $< +vectors=$(BUILD)/eml_unit_vectors.txt | tee $(BUILD)/simulate_bf16_simd.log
	grep -q '^PASS' $(BUILD)/simulate_bf16_simd.log

$(BUILD)/lns/lns_unit_vectors.txt: model/lns_model.py model/eml_model.py model/generate_lns_tables.py
	$(PYTHON) model/generate_lns_tables.py --build-dir $(BUILD)

$(BUILD)/lns/eml_lns_unit_tb: sim/eml_lns_unit_tb.v rtl/eml_lns_unit.v $(UNIT_RTL) $(GENERATED)
	mkdir -p $(BUILD)/lns
	$(SIMULATION_SHELL) iverilog -g2012 -I$(BUILD) -o $@ sim/eml_lns_unit_tb.v rtl/eml_lns_unit.v $(UNIT_RTL)

simulate-lns: $(BUILD)/lns/eml_lns_unit_tb $(BUILD)/lns/lns_unit_vectors.txt
	$(SIMULATION_SHELL) vvp -n $< +vectors=$(BUILD)/lns/lns_unit_vectors.txt | tee $(BUILD)/lns/simulate_lns.log
	grep -q '^PASS' $(BUILD)/lns/simulate_lns.log

$(BUILD)/lns/bf16_lns16_conv_tb: sim/bf16_lns16_conv_tb.v rtl/bf16_lns16_conv.v $(BUILD)/lns/lns_unit_vectors.txt
	$(SIMULATION_SHELL) iverilog -g2012 -o $@ sim/bf16_lns16_conv_tb.v rtl/bf16_lns16_conv.v

simulate-conv: $(BUILD)/lns/bf16_lns16_conv_tb
	$(SIMULATION_SHELL) vvp -n $< | tee $(BUILD)/lns/simulate_conv.log
	grep -q '^PASS' $(BUILD)/lns/simulate_conv.log

$(BUILD)/lns/eml_lns_dot_demo_tb: sim/eml_lns_dot_demo_tb.v rtl/eml_lns_dot_demo.v rtl/eml_lns_unit.v $(UNIT_RTL) $(GENERATED) $(BUILD)/lns/lns_unit_vectors.txt
	$(SIMULATION_SHELL) iverilog -g2012 -I$(BUILD) -o $@ sim/eml_lns_dot_demo_tb.v rtl/eml_lns_dot_demo.v rtl/eml_lns_unit.v $(UNIT_RTL)

simulate-dot-demo: $(BUILD)/lns/eml_lns_dot_demo_tb
	$(SIMULATION_SHELL) vvp -n $< | tee $(BUILD)/lns/simulate_dot_demo.log
	grep -q '^PASS' $(BUILD)/lns/simulate_dot_demo.log

$(BUILD)/lns/lns_int32_systolic_tb: sim/lns_int32_systolic_tb.v rtl/lns_int32_systolic_8x8.v rtl/lns_mul_int32_pe.v
	mkdir -p $(BUILD)/lns
	$(SIMULATION_SHELL) iverilog -g2012 -o $@ sim/lns_int32_systolic_tb.v rtl/lns_int32_systolic_8x8.v rtl/lns_mul_int32_pe.v

simulate-systolic: $(BUILD)/lns/lns_int32_systolic_tb
	$(SIMULATION_SHELL) vvp -n $< | tee $(BUILD)/lns/simulate_systolic.log
	grep -q '^PASS' $(BUILD)/lns/simulate_systolic.log

$(BUILD)/lns/same_shape_tiles_tb: sim/same_shape_tiles_tb.v rtl/same_shape_tiles.v
	mkdir -p $(BUILD)/lns
	$(SIMULATION_SHELL) iverilog -g2012 -o $@ sim/same_shape_tiles_tb.v rtl/same_shape_tiles.v

simulate-same-shape: $(BUILD)/lns/same_shape_tiles_tb
	$(SIMULATION_SHELL) vvp -n $< | tee $(BUILD)/lns/simulate_same_shape.log
	grep -q '^PASS' $(BUILD)/lns/simulate_same_shape.log

synthesize-lns: $(UNIT_RTL) $(GENERATED) rtl/bf16_lns16_conv.v rtl/eml_lns_unit.v rtl/eml_lns_cluster4.v rtl/baselines/mac_baselines.v rtl/lns_mul_int32_pe.v rtl/lns_int32_systolic_8x8.v rtl/same_shape_tiles.v $(BUILD)/lns/lns_unit_vectors.txt
	mkdir -p $(BUILD)/synth_lns
	for mod in int4_mac_pe int8_mac_pe bf16_mac_pe fp16_mac_pe; do \
	    $(SIMULATION_SHELL) yosys -q -p "read_verilog rtl/baselines/mac_baselines.v; synth_xilinx -family xc7 -top $${mod}; tee -o $(BUILD)/synth_lns/xc7_$${mod}.txt stat"; \
	    $(SIMULATION_SHELL) yosys -q -p "read_verilog rtl/baselines/mac_baselines.v; synth -top $${mod} -flatten; abc -g NAND; tee -o $(BUILD)/synth_lns/asic_nand_$${mod}.txt stat"; \
	done
	$(SIMULATION_SHELL) yosys -q -p "read_verilog rtl/lns_mul_int32_pe.v; synth_xilinx -family xc7 -top lns_mul_int32_pe; tee -o $(BUILD)/synth_lns/xc7_lns_mul_int32_pe.txt stat"
	$(SIMULATION_SHELL) yosys -q -p "read_verilog rtl/lns_mul_int32_pe.v; synth -top lns_mul_int32_pe -flatten; abc -g NAND; tee -o $(BUILD)/synth_lns/asic_nand_lns_mul_int32_pe.txt stat"
	$(SIMULATION_SHELL) yosys -q -p "read_verilog rtl/lns_int32_systolic_8x8.v rtl/lns_mul_int32_pe.v; synth_xilinx -family xc7 -top lns_int32_systolic_8x8; tee -o $(BUILD)/synth_lns/xc7_lns_int32_systolic_8x8.txt stat"
	$(SIMULATION_SHELL) yosys -q -p "read_verilog rtl/lns_int32_systolic_8x8.v rtl/lns_mul_int32_pe.v; synth -top lns_int32_systolic_8x8 -flatten; abc -g NAND; tee -o $(BUILD)/synth_lns/asic_nand_lns_int32_systolic_8x8.txt stat"
	$(SIMULATION_SHELL) yosys -q -p "read_verilog -I$(BUILD) $(UNIT_RTL); synth_xilinx -family xc7 -top eml_unit; tee -o $(BUILD)/synth_lns/xc7_eml_unit.txt stat"
	$(SIMULATION_SHELL) yosys -q -p "read_verilog rtl/bf16_lns16_conv.v; synth_xilinx -family xc7 -top bf16_lns16_conv; tee -o $(BUILD)/synth_lns/xc7_bf16_lns16_conv.txt stat"
	$(SIMULATION_SHELL) yosys -q -p "read_verilog -I$(BUILD) rtl/eml_lns_unit.v $(UNIT_RTL); synth_xilinx -family xc7 -top eml_lns_unit; tee -o $(BUILD)/synth_lns/xc7_eml_lns_unit.txt stat"
	$(SIMULATION_SHELL) yosys -q -p "read_verilog -I$(BUILD) rtl/eml_lns_cluster4.v rtl/eml_lns_unit.v rtl/bf16_lns16_conv.v $(UNIT_RTL); synth_xilinx -family xc7 -top eml_lns_cluster4; tee -o $(BUILD)/synth_lns/xc7_eml_lns_cluster4.txt stat"
	$(SIMULATION_SHELL) yosys -q -p "read_verilog -I$(BUILD) $(UNIT_RTL); synth -top eml_unit -flatten; abc -g NAND; tee -o $(BUILD)/synth_lns/asic_nand_eml_unit.txt stat"
	$(SIMULATION_SHELL) yosys -q -p "read_verilog rtl/bf16_lns16_conv.v; synth -top bf16_lns16_conv -flatten; abc -g NAND; tee -o $(BUILD)/synth_lns/asic_nand_bf16_lns16_conv.txt stat"
	$(SIMULATION_SHELL) yosys -q -p "read_verilog -I$(BUILD) rtl/eml_lns_unit.v $(UNIT_RTL); synth -top eml_lns_unit -flatten; abc -g NAND; tee -o $(BUILD)/synth_lns/asic_nand_eml_lns_unit.txt stat"
	$(SIMULATION_SHELL) yosys -q -p "read_verilog -I$(BUILD) rtl/eml_lns_cluster4.v rtl/eml_lns_unit.v rtl/bf16_lns16_conv.v $(UNIT_RTL); synth -top eml_lns_cluster4 -flatten; abc -g NAND; tee -o $(BUILD)/synth_lns/asic_nand_eml_lns_cluster4.txt stat"
	for mod in mxint8_pe mxfp8_pe mxlns8_pe mxlns8_q4_3_pe mxint8_tile_8x8_complete mxfp8_tile_8x8_complete mxlns8_tile_8x8_complete mxlns8_q4_3_tile_8x8_complete; do \
	    $(SIMULATION_SHELL) yosys -q -p "read_verilog rtl/same_shape_tiles.v; synth_xilinx -family xc7 -top $${mod}; tee -o $(BUILD)/synth_lns/xc7_$${mod}.txt stat"; \
	    $(SIMULATION_SHELL) yosys -q -p "read_verilog rtl/same_shape_tiles.v; synth -top $${mod} -flatten; abc -g NAND; tee -o $(BUILD)/synth_lns/asic_nand_$${mod}.txt stat"; \
	done
	$(PYTHON) model/energy_area_model.py

# Tiny Tapeout builds from its own repository, so sources, generated tables and the model
# (which the cocotb test uses as its reference) are copied in rather than referenced.
TINYTAPEOUT_SOURCES := rtl/eml_unit.v rtl/eml_compute_memory.v $(GENERATED)

tinytapeout-sources: $(TINYTAPEOUT_SOURCES)
	cp $(TINYTAPEOUT_SOURCES) tinytapeout/src/
	cp model/eml_model.py tinytapeout/test/

test-tinytapeout: tinytapeout-sources
	cd tinytapeout/test && $(SIMULATION_SHELL) make -B

# ---------------------------------------------------------------- complex e11m23 lane (FPGA)
# Tables, parameters and test vectors come from model/complex_eml_model.py; the simulation
# compares every result word and intermediate with it, and Yosys reports Artix-7 resources.
# Clock speed needs place and route (Vivado); Yosys path lengths treat DSP and RAM cells as
# combinational, so they say nothing about it.
LANE_BUILD := $(BUILD)/lane
LANE_RTL := rtl/lane/eml_lane_blocks.v rtl/lane/eml_exponential.v rtl/lane/eml_logarithm.v rtl/lane/eml_lane.v
LANE_HEADERS := rtl/lane/eml_lane_wide.vh rtl/lane/eml_lane_schedule.vh
LANE_GENERATED := $(LANE_BUILD)/eml_lane_parameters.vh $(LANE_BUILD)/eml_lane_formats.vh
LANE_VECTORS_PER_FAMILY := 20000
VERILATOR_WARNINGS := -Wall -Wno-DECLFILENAME -Wno-UNUSEDSIGNAL -Wno-UNUSEDPARAM -Wno-PINCONNECTEMPTY \
                      -Wno-WIDTHEXPAND -Wno-WIDTHTRUNC

lane-sources $(LANE_GENERATED): model/complex_eml_model.py model/generate_lane_rtl.py
	$(PYTHON) model/generate_lane_rtl.py --build-dir $(LANE_BUILD)

$(LANE_BUILD)/vectors.txt: model/complex_eml_model.py model/write_lane_vectors.py model/complex_accuracy_report.py
	$(PYTHON) model/write_lane_vectors.py --output $@ --count-per-family $(LANE_VECTORS_PER_FAMILY)

$(LANE_BUILD)/verilator/eml_lane_tb: sim/lane/eml_lane_tb.cpp sim/lane/eml_lane_test_top.v $(LANE_RTL) $(LANE_HEADERS) $(LANE_GENERATED)
	$(SIMULATION_SHELL) verilator --cc --exe --build -O3 -j 8 $(VERILATOR_WARNINGS) \
	    --top-module eml_lane_test_top -Irtl/lane -I$(LANE_BUILD) --Mdir $(LANE_BUILD)/verilator \
	    -o eml_lane_tb sim/lane/eml_lane_test_top.v $(LANE_RTL) sim/lane/eml_lane_tb.cpp

# Run from the project root: the ROM images are read by path relative to it.
simulate-lane: $(LANE_BUILD)/verilator/eml_lane_tb $(LANE_BUILD)/vectors.txt
	$< $(LANE_BUILD)/vectors.txt | tee $(LANE_BUILD)/simulate_lane.log
	grep -q '^PASS' $(LANE_BUILD)/simulate_lane.log

MP_RTL := $(LANE_RTL) rtl/lane/eml_real_lane.v rtl/lane/eml_multiprocessor.v

$(LANE_BUILD)/mp_program.txt: model/eml_compiler.py model/complex_eml_model.py model/write_mp_program.py
	$(PYTHON) model/write_mp_program.py --output $@

$(LANE_BUILD)/verilator_mp/eml_mp_tb: sim/lane/eml_mp_tb.cpp $(MP_RTL) $(LANE_HEADERS) $(LANE_GENERATED)
	$(SIMULATION_SHELL) verilator --cc --exe --build -O3 -j 8 $(VERILATOR_WARNINGS) \
	    --top-module eml_multiprocessor -Irtl/lane -I$(LANE_BUILD) --Mdir $(LANE_BUILD)/verilator_mp \
	    -o eml_mp_tb $(MP_RTL) sim/lane/eml_mp_tb.cpp

simulate-mp: $(LANE_BUILD)/verilator_mp/eml_mp_tb $(LANE_BUILD)/mp_program.txt
	$< $(LANE_BUILD)/mp_program.txt | tee $(LANE_BUILD)/simulate_mp.log
	grep -q '^PASS' $(LANE_BUILD)/simulate_mp.log

SOC_RTL := $(MP_RTL) rtl/lane/eml_fpga_soc.v

$(LANE_BUILD)/soc_program.txt: model/emlc.py model/eml_compiler.py model/complex_eml_model.py
	$(PYTHON) model/emlc.py

$(LANE_BUILD)/verilator_soc/eml_fpga_soc_tb: sim/lane/eml_fpga_soc_tb.cpp $(SOC_RTL) $(LANE_HEADERS) $(LANE_GENERATED)
	$(SIMULATION_SHELL) verilator --cc --exe --build -O3 -j 8 $(VERILATOR_WARNINGS) \
	    --top-module eml_fpga_soc -Irtl/lane -I$(LANE_BUILD) --Mdir $(LANE_BUILD)/verilator_soc \
	    -o eml_fpga_soc_tb $(SOC_RTL) sim/lane/eml_fpga_soc_tb.cpp

simulate-soc: $(LANE_BUILD)/verilator_soc/eml_fpga_soc_tb $(LANE_BUILD)/soc_program.txt
	$< $(LANE_BUILD)/soc_program.txt | tee $(LANE_BUILD)/simulate_soc.log
	grep -q '^PASS' $(LANE_BUILD)/simulate_soc.log

HYBRID_SM_RTL := $(MP_RTL) rtl/lane/int24_to_e11m23.v rtl/lane/hybrid_mac_tile.v rtl/lane/hybrid_sm.v

$(LANE_BUILD)/hybrid_sm_program.txt: model/write_hybrid_sm_program.py model/emlc.py model/eml_compiler.py
	$(PYTHON) model/write_hybrid_sm_program.py --output $@

$(LANE_BUILD)/verilator_hybrid_sm/hybrid_sm_tb: sim/lane/hybrid_sm_tb.cpp $(HYBRID_SM_RTL) $(LANE_HEADERS) $(LANE_GENERATED)
	$(SIMULATION_SHELL) verilator --cc --exe --build -O3 -j 8 $(VERILATOR_WARNINGS) \
	    --top-module hybrid_sm -Irtl/lane -I$(LANE_BUILD) --Mdir $(LANE_BUILD)/verilator_hybrid_sm \
	    -o hybrid_sm_tb $(HYBRID_SM_RTL) sim/lane/hybrid_sm_tb.cpp

simulate-hybrid-sm: $(LANE_BUILD)/verilator_hybrid_sm/hybrid_sm_tb $(LANE_BUILD)/hybrid_sm_program.txt
	$< $(LANE_BUILD)/hybrid_sm_program.txt | tee $(LANE_BUILD)/simulate_hybrid_sm.log
	grep -q '^PASS' $(LANE_BUILD)/simulate_hybrid_sm.log

CLUSTER_RTL := $(HYBRID_SM_RTL) rtl/lane/hybrid_cluster.v

$(LANE_BUILD)/verilator_cluster/hybrid_cluster_tb: sim/lane/hybrid_cluster_tb.cpp $(CLUSTER_RTL) $(LANE_HEADERS) $(LANE_GENERATED)
	$(SIMULATION_SHELL) verilator --cc --exe --build -O3 -j 8 $(VERILATOR_WARNINGS) \
	    --top-module hybrid_cluster -Irtl/lane -I$(LANE_BUILD) --Mdir $(LANE_BUILD)/verilator_cluster \
	    -o hybrid_cluster_tb $(CLUSTER_RTL) sim/lane/hybrid_cluster_tb.cpp

simulate-cluster: $(LANE_BUILD)/verilator_cluster/hybrid_cluster_tb $(LANE_BUILD)/hybrid_sm_program.txt
	$< $(LANE_BUILD)/hybrid_sm_program.txt | tee $(LANE_BUILD)/simulate_cluster.log
	grep -q '^PASS' $(LANE_BUILD)/simulate_cluster.log

TX_CLUSTER_RTL := $(MP_RTL) rtl/lane/int24_to_e11m23.v rtl/lane/hybrid_mac_array.v \
                  rtl/lane/hybrid_sm_v2.v rtl/lane/hybrid_transformer_cluster.v

$(LANE_BUILD)/transformer_cluster_program.txt: model/write_transformer_cluster_program.py model/emlc.py model/eml_compiler.py
	$(PYTHON) model/write_transformer_cluster_program.py --output $@

$(LANE_BUILD)/verilator_tx_cluster/hybrid_transformer_cluster_tb: sim/lane/hybrid_transformer_cluster_tb.cpp $(TX_CLUSTER_RTL) $(LANE_HEADERS) $(LANE_GENERATED)
	$(SIMULATION_SHELL) verilator --cc --exe --build -O3 -j 8 $(VERILATOR_WARNINGS) \
	    --top-module hybrid_transformer_cluster -Irtl/lane -I$(LANE_BUILD) --Mdir $(LANE_BUILD)/verilator_tx_cluster \
	    -o hybrid_transformer_cluster_tb $(TX_CLUSTER_RTL) sim/lane/hybrid_transformer_cluster_tb.cpp

simulate-transformer-cluster: $(LANE_BUILD)/verilator_tx_cluster/hybrid_transformer_cluster_tb $(LANE_BUILD)/transformer_cluster_program.txt
	$< $(LANE_BUILD)/transformer_cluster_program.txt | tee $(LANE_BUILD)/simulate_transformer_cluster.log
	grep -q '^PASS' $(LANE_BUILD)/simulate_transformer_cluster.log

synthesize-mixed-mp: $(MP_RTL) $(LANE_HEADERS) $(LANE_GENERATED)
	$(SIMULATION_SHELL) yosys -q -l $(LANE_BUILD)/synth_mp_all_complex.log -p \
	    "read_verilog -defer -I$(LANE_BUILD) -Irtl/lane $(MP_RTL); \
	     chparam -set REAL_LANES 0 eml_multiprocessor; \
	     synth_xilinx -family xc7 -top eml_multiprocessor; \
	     tee -o $(LANE_BUILD)/synth_mp_all_complex_stat.txt stat"
	$(SIMULATION_SHELL) yosys -q -l $(LANE_BUILD)/synth_mp_mixed.log -p \
	    "read_verilog -defer -I$(LANE_BUILD) -Irtl/lane $(MP_RTL); \
	     chparam -set REAL_LANES 2 eml_multiprocessor; \
	     synth_xilinx -family xc7 -top eml_multiprocessor; \
	     tee -o $(LANE_BUILD)/synth_mp_mixed_stat.txt stat"

# ---------------------------------------------------------------- hybrid ternary + EML GF180 ASIC
HYBRID_BUILD := $(BUILD)/hybrid
CLASSIFIER_DIR := ../hardwired-classifier
HYBRID_RTL := rtl/hybrid/hybrid_ternary_eml_top.v $(CLASSIFIER_DIR)/build/hardwired_layers.v $(UNIT_RTL)
GF180_LIB := $(CLASSIFIER_DIR)/pdk/gf180mcu_fd_sc_mcu7t5v0__tt_025C_5v00.lib

$(HYBRID_BUILD)/vectors.txt: model/write_hybrid_vectors.py model/eml_model.py $(CLASSIFIER_DIR)/build/model.json
	$(PYTHON) model/write_hybrid_vectors.py --model $(CLASSIFIER_DIR)/build/model.json \
	    --mnist-vectors $(CLASSIFIER_DIR)/build/test_vectors.txt --output $@ --count 500

$(HYBRID_BUILD)/verilator/hybrid_tb: sim/hybrid/hybrid_tb.cpp $(HYBRID_RTL) $(GENERATED)
	$(SIMULATION_SHELL) verilator --cc --exe --build -O3 -j 8 $(VERILATOR_WARNINGS) \
	    --top-module hybrid_ternary_eml_top -I$(BUILD) -I$(CLASSIFIER_DIR)/build \
	    --Mdir $(HYBRID_BUILD)/verilator -o hybrid_tb $(HYBRID_RTL) sim/hybrid/hybrid_tb.cpp

simulate-hybrid: $(HYBRID_BUILD)/verilator/hybrid_tb $(HYBRID_BUILD)/vectors.txt
	$< $(HYBRID_BUILD)/vectors.txt | tee $(HYBRID_BUILD)/simulate_hybrid.log
	grep -q '^PASS' $(HYBRID_BUILD)/simulate_hybrid.log

synthesize-hybrid: $(HYBRID_RTL) $(GENERATED) $(GF180_LIB)
	$(CLASSIFIER_DIR)/.venv/bin/yowasp-yosys -q -p \
	    "read_verilog -I$(BUILD) -I$(CLASSIFIER_DIR)/build $(HYBRID_RTL); \
	     synth -top hybrid_ternary_eml_top -flatten; \
	     dfflibmap -liberty $(GF180_LIB); \
	     abc -liberty $(GF180_LIB); \
	     opt_clean -purge; \
	     tee -o $(HYBRID_BUILD)/area_report.txt stat -liberty $(GF180_LIB); \
	     write_verilog -noattr $(HYBRID_BUILD)/hybrid_ternary_eml_gates.v"
	$(PYTHON) $(CLASSIFIER_DIR)/synth/report_slot_fit.py $(HYBRID_BUILD)/area_report.txt

synthesize-lane: $(LANE_RTL) $(LANE_HEADERS) $(LANE_GENERATED)
	$(SIMULATION_SHELL) yosys -q -l $(LANE_BUILD)/synth_lane.log -p \
	    "read_verilog -defer -I$(LANE_BUILD) -Irtl/lane $(LANE_RTL); synth_xilinx -family xc7 -top eml_lane; \
	     tee -o $(LANE_BUILD)/synth_lane_stat.txt stat"

REAL_LANE_RTL := rtl/lane/eml_lane_blocks.v rtl/lane/eml_exponential.v rtl/lane/eml_real_lane.v

$(LANE_BUILD)/real_vectors.txt: model/write_real_lane_vectors.py model/complex_eml_model.py
	$(PYTHON) model/write_real_lane_vectors.py --output $@ --count 20000

$(LANE_BUILD)/verilator_real/eml_real_lane_tb: sim/lane/eml_real_lane_tb.cpp $(REAL_LANE_RTL) $(LANE_HEADERS) $(LANE_GENERATED)
	$(SIMULATION_SHELL) verilator --cc --exe --build -O3 -j 8 $(VERILATOR_WARNINGS) \
	    --top-module eml_real_lane -Irtl/lane -I$(LANE_BUILD) --Mdir $(LANE_BUILD)/verilator_real \
	    -o eml_real_lane_tb $(REAL_LANE_RTL) sim/lane/eml_real_lane_tb.cpp

simulate-real-lane: $(LANE_BUILD)/verilator_real/eml_real_lane_tb $(LANE_BUILD)/real_vectors.txt
	$< $(LANE_BUILD)/real_vectors.txt | tee $(LANE_BUILD)/simulate_real_lane.log
	grep -q '^PASS' $(LANE_BUILD)/simulate_real_lane.log

synthesize-real-lane: $(REAL_LANE_RTL) $(LANE_HEADERS) $(LANE_GENERATED)
	$(SIMULATION_SHELL) yosys -q -l $(LANE_BUILD)/synth_real_lane.log -p \
	    "read_verilog -defer -I$(LANE_BUILD) -Irtl/lane $(REAL_LANE_RTL); synth_xilinx -family xc7 -top eml_real_lane; \
	     tee -o $(LANE_BUILD)/synth_real_lane_stat.txt stat"

# ---------------------------------------------------------------- verified bilinear tiles (eml-fast-bilinear v1.1)
BILINEAR_BUILD := $(BUILD)/bilinear
BILINEAR_RTL := rtl/bilinear/winograd_f23_4mult.v rtl/bilinear/quat_8mult.v \
                rtl/bilinear/cmat2_21mult.v rtl/bilinear/cl30_21mult.v rtl/bilinear/bilinear_refs.v

$(BILINEAR_BUILD)/bilinear_tb: sim/bilinear/bilinear_tb.v $(BILINEAR_RTL)
	mkdir -p $(BILINEAR_BUILD)
	$(SIMULATION_SHELL) iverilog -g2001 -o $@ sim/bilinear/bilinear_tb.v $(BILINEAR_RTL)

simulate-bilinear: $(BILINEAR_BUILD)/bilinear_tb
	$(SIMULATION_SHELL) vvp -n $< | tee $(BILINEAR_BUILD)/simulate_bilinear.log
	grep -q '^PASS' $(BILINEAR_BUILD)/simulate_bilinear.log

synthesize-bilinear: $(BILINEAR_RTL)
	mkdir -p $(BILINEAR_BUILD)
	for mod in winograd_f23_4mult winograd_f23_ref quat_8mult quat_ref cmat2_21mult cmat2_ref cl30_21mult cl30_ref; do \
	    $(SIMULATION_SHELL) yosys -q -l $(BILINEAR_BUILD)/synth_$${mod}.log -p \
	        "read_verilog $(BILINEAR_RTL); synth_xilinx -family xc7 -top $${mod}; \
	         tee -o $(BILINEAR_BUILD)/stat_$${mod}.txt stat"; \
	done
	$(PYTHON) model/report_bilinear_synth.py $(BILINEAR_BUILD)

clean:
	rm -rf $(BUILD)
