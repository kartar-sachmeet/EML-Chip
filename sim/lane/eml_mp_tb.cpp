// Verilator testbench for the 4-lane EML-SIMT multiprocessor (`eml_multiprocessor.v`).
// Loads a compiled program + thread inputs from `build/lane/mp_program.txt`, runs the RTL to
// completion, and checks every output word bit-for-bit against `complex_eml_model.py`.
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "Veml_multiprocessor.h"
#include "verilated.h"

namespace {

struct Expect {
    int thread;
    int slot;
    uint64_t re;
    uint64_t im;
};

void tick(Veml_multiprocessor &top) {
    top.clock = 0;
    top.eval();
    top.clock = 1;
    top.eval();
}

}  // namespace

int main(int argc, char **argv) {
    Verilated::commandArgs(argc, argv);
    const char *path = argc > 1 ? argv[argc - 1] : "build/lane/mp_program.txt";
    std::ifstream file(path);
    if (!file) {
        std::printf("FAIL: could not open %s\n", path);
        return 1;
    }

    Veml_multiprocessor top;
    top.reset = 1;
    top.start = 0;
    top.start_pc = 0;
    top.imem_we = 0;
    top.uni_we = 0;
    top.rf_host_we = 0;
    top.active_threads_minus1 = 63;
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
            int bundles = 0, outs = 0;
            iss >> threads >> bundles >> outs;
        } else if (tag == "IMEM") {
            int pc = 0;
            uint32_t w0 = 0, w1 = 0, w2 = 0;
            iss >> pc >> std::hex >> w0 >> w1 >> w2;
            top.imem_we = 1;
            top.imem_addr = pc;
            top.imem_wdata[0] = w0;
            top.imem_wdata[1] = w1;
            top.imem_wdata[2] = w2;
            tick(top);
            top.imem_we = 0;
        } else if (tag == "RF") {
            int t = 0, slot = 0;
            uint64_t re = 0, im = 0;
            iss >> t >> slot >> std::hex >> re >> im;
            // Pack 70-bit complex = {re[34:0], im[34:0]} into 3 x 32-bit Verilator wide words.
            uint64_t low64 = (im & ((uint64_t{1} << 35) - 1)) | ((re & ((uint64_t{1} << 29) - 1)) << 35);
            uint32_t hi6 = static_cast<uint32_t>((re >> 29) & 0x3F);
            top.rf_host_we = 1;
            top.rf_host_thread = t;
            top.rf_host_slot = slot;
            top.rf_host_wdata[0] = static_cast<uint32_t>(low64 & 0xFFFFFFFFu);
            top.rf_host_wdata[1] = static_cast<uint32_t>((low64 >> 32) & 0xFFFFFFFFu);
            top.rf_host_wdata[2] = hi6;
            tick(top);
            top.rf_host_we = 0;
        } else if (tag == "EXPECT") {
            Expect e{};
            iss >> e.thread >> e.slot >> std::hex >> e.re >> e.im;
            expects.push_back(e);
        }
    }

    // Launch warp execution
    top.active_threads_minus1 = threads - 1;
    top.start = 1;
    tick(top);
    top.start = 0;

    long guard = 0;
    while (!top.done && guard < 1000000) {
        tick(top);
        ++guard;
    }
    if (!top.done) {
        std::printf("FAIL: multiprocessor timed out after %ld cycles\n", guard);
        return 1;
    }

    int mismatches = 0;
    for (const auto &e : expects) {
        top.rf_host_thread = e.thread;
        top.rf_host_slot = e.slot;
        top.eval();
        uint64_t low64 = uint64_t(top.rf_host_rdata[0]) | (uint64_t(top.rf_host_rdata[1]) << 32);
        uint64_t hi6 = uint64_t(top.rf_host_rdata[2]) & 0x3F;
        uint64_t got_im = low64 & ((uint64_t{1} << 35) - 1);
        uint64_t got_re = (low64 >> 35) | (hi6 << 29);
        if (got_re != e.re || got_im != e.im) {
            if (mismatches < 10) {
                std::printf("MISMATCH thread %d slot %d: rtl (%lx, %lx) model (%lx, %lx)\n",
                            e.thread, e.slot,
                            static_cast<unsigned long>(got_re), static_cast<unsigned long>(got_im),
                            static_cast<unsigned long>(e.re), static_cast<unsigned long>(e.im));
            }
            ++mismatches;
        }
    }

    std::printf("%s: 4-lane EML-SIMT multiprocessor checked %zu complex outputs in %u cycles (%d mismatches)\n",
                mismatches ? "FAIL" : "PASS", expects.size(),
                static_cast<unsigned>(top.cycle_count), mismatches);
    return mismatches ? 1 : 0;
}
