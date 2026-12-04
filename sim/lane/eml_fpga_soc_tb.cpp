// Verilator testbench for `eml_fpga_soc.v` (4-lane EML-SIMT + INT8->shift-weight LUT dequantizer).
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "Veml_fpga_soc.h"
#include "verilated.h"

namespace {

struct Expect {
    int thread;
    int slot;
    uint64_t re;
    uint64_t im;
};

void tick(Veml_fpga_soc &top) {
    top.clock = 0;
    top.eval();
    top.clock = 1;
    top.eval();
}

void pack_complex(uint64_t re, uint64_t im, uint32_t out[3]) {
    uint64_t low64 = (im & ((uint64_t{1} << 35) - 1)) | ((re & ((uint64_t{1} << 29) - 1)) << 35);
    uint32_t hi6 = static_cast<uint32_t>((re >> 29) & 0x3F);
    out[0] = static_cast<uint32_t>(low64 & 0xFFFFFFFFu);
    out[1] = static_cast<uint32_t>((low64 >> 32) & 0xFFFFFFFFu);
    out[2] = hi6;
}

}  // namespace

int main(int argc, char **argv) {
    Verilated::commandArgs(argc, argv);
    const char *path = argc > 1 ? argv[argc - 1] : "build/lane/soc_program.txt";
    std::ifstream file(path);
    if (!file) {
        std::printf("FAIL: could not open %s\n", path);
        return 1;
    }

    Veml_fpga_soc top;
    top.reset = 1;
    top.cmd_valid = 0;
    top.cmd_op = 0;
    top.cmd_addr = 0;
    top.cmd_thread = 0;
    top.cmd_slot = 0;
    top.rd_thread = 0;
    top.rd_slot = 0;
    for (int i = 0; i < 4; ++i) tick(top);
    top.reset = 0;
    tick(top);

    int threads = 64;
    std::vector<Expect> expects;
    std::string line;
    while (std::getline(file, line)) {
        std::istringstream iss(line);
        std::string tag;
        iss >> tag;
        if (tag == "META") {
            iss >> threads;
        } else if (tag == "LUT") {
            int idx = 0;
            uint64_t re = 0, im = 0;
            iss >> idx >> std::hex >> re >> im;
            uint32_t w[3];
            pack_complex(re, im, w);
            top.cmd_valid = 1;
            top.cmd_op = 3;  // CMD_DEQ_LUT
            top.cmd_addr = idx;
            top.cmd_wdata[0] = w[0];
            top.cmd_wdata[1] = w[1];
            top.cmd_wdata[2] = w[2];
            tick(top);
            top.cmd_valid = 0;
        } else if (tag == "UNI") {
            int idx = 0;
            uint64_t re = 0, im = 0;
            iss >> idx >> std::hex >> re >> im;
            uint32_t w[3];
            pack_complex(re, im, w);
            top.cmd_valid = 1;
            top.cmd_op = 1;  // CMD_UNI
            top.cmd_addr = idx;
            top.cmd_wdata[0] = w[0];
            top.cmd_wdata[1] = w[1];
            top.cmd_wdata[2] = w[2];
            tick(top);
            top.cmd_valid = 0;
        } else if (tag == "DMA_INT8") {
            int t = 0, slot = 0, code = 0;
            iss >> t >> slot >> code;
            top.cmd_valid = 1;
            top.cmd_op = 4;  // CMD_DMA_INT8
            top.cmd_thread = t;
            top.cmd_slot = slot;
            top.cmd_wdata[0] = static_cast<uint32_t>(code & 0xFF);
            top.cmd_wdata[1] = 0;
            top.cmd_wdata[2] = 0;
            tick(top);
            top.cmd_valid = 0;
        } else if (tag == "IMEM") {
            int pc = 0;
            uint32_t w0 = 0, w1 = 0, w2 = 0;
            iss >> pc >> std::hex >> w0 >> w1 >> w2;
            top.cmd_valid = 1;
            top.cmd_op = 0;  // CMD_IMEM
            top.cmd_addr = pc;
            top.cmd_wdata[0] = w0;
            top.cmd_wdata[1] = w1;
            top.cmd_wdata[2] = w2;
            tick(top);
            top.cmd_valid = 0;
        } else if (tag == "EXPECT") {
            Expect e{};
            iss >> e.thread >> e.slot >> std::hex >> e.re >> e.im;
            expects.push_back(e);
        }
    }

    // Start warp execution
    top.cmd_valid = 1;
    top.cmd_op = 5;  // CMD_START
    top.cmd_addr = threads - 1;
    tick(top);
    top.cmd_valid = 0;

    long guard = 0;
    while (!top.done && guard < 100000) {
        tick(top);
        ++guard;
    }
    if (!top.done) {
        std::printf("FAIL: eml_fpga_soc timed out\n");
        return 1;
    }

    int mismatches = 0;
    for (const auto &e : expects) {
        top.rd_thread = e.thread;
        top.rd_slot = e.slot;
        top.eval();
        uint64_t low64 = uint64_t(top.rd_data[0]) | (uint64_t(top.rd_data[1]) << 32);
        uint64_t hi6 = uint64_t(top.rd_data[2]) & 0x3F;
        uint64_t got_im = low64 & ((uint64_t{1} << 35) - 1);
        uint64_t got_re = (low64 >> 35) | (hi6 << 29);
        if (got_re != e.re || got_im != e.im) {
            if (mismatches < 10) {
                std::printf("MISMATCH t=%d s=%d: rtl (%lx,%lx) vs model (%lx,%lx)\n",
                            e.thread, e.slot,
                            static_cast<unsigned long>(got_re), static_cast<unsigned long>(got_im),
                            static_cast<unsigned long>(e.re), static_cast<unsigned long>(e.im));
            }
            ++mismatches;
        }
    }

    std::printf("%s: eml_fpga_soc dequantized %u INT8 weights, checked %zu outputs in %u cycles (%d mismatches)\n",
                mismatches ? "FAIL" : "PASS",
                static_cast<unsigned>(top.dma_weights_loaded),
                expects.size(), static_cast<unsigned>(top.cycle_count), mismatches);
    return mismatches ? 1 : 0;
}
