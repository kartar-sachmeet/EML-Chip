# Flow: model -> generated tables -> RTL simulated against the model -> Tiny Tapeout sources.
BUILD := build
PYTHON := python3
UNIT_RTL := rtl/eml_unit.v $(BUILD)/eml_tables.v
GENERATED := $(BUILD)/eml_tables.v $(BUILD)/eml_constants.vh
# iverilog and cocotb come from the wafer.space chip template's Nix shell, reused here.
SIMULATION_SHELL := nix develop $(abspath ../hardwired-classifier/chip) --command

.PHONY: all tables accuracy simulate-unit tinytapeout-sources test-tinytapeout clean \
        lane-sources simulate-lane simulate-mp simulate-soc synthesize-lane simulate-hybrid synthesize-hybrid
all: simulate-unit simulate-lane

tables $(GENERATED): model/eml_model.py model/generate_rtl_tables.py
	$(PYTHON) model/generate_rtl_tables.py --build-dir $(BUILD)

accuracy:
	cd model && $(PYTHON) accuracy_report.py

$(BUILD)/eml_unit_vectors.txt: model/eml_model.py model/write_test_vectors.py
	$(PYTHON) model/write_test_vectors.py --output $@

$(BUILD)/eml_unit_tb: sim/eml_unit_tb.v $(UNIT_RTL) $(GENERATED)
	$(SIMULATION_SHELL) iverilog -g2012 -I$(BUILD) -o $@ sim/eml_unit_tb.v $(UNIT_RTL)

simulate-unit: $(BUILD)/eml_unit_tb $(BUILD)/eml_unit_vectors.txt
	$(SIMULATION_SHELL) vvp -n $< +vectors=$(BUILD)/eml_unit_vectors.txt | tee $(BUILD)/simulate_unit.log
	grep -q '^PASS' $(BUILD)/simulate_unit.log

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

MP_RTL := $(LANE_RTL) rtl/lane/eml_multiprocessor.v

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

clean:
	rm -rf $(BUILD)
