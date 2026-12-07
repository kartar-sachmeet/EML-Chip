// Verilator end-to-end testbench for `hybrid_sm.v` (Ternary/INT4 MAC Tile -> int24->e11m23 -> 4-Lane EML).
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "Vhybrid_sm.h"
#include "verilated.h"

namespace {

struct Expect {
    int thread;
    int slot;
    uint64_t re;
    uint64_t im;
};

void tick(Vhybrid_sm &top) {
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
    const char *path = argc > 1 ? argv[argc - 1] : "build/lane/hybrid_sm_program.txt";
    std::ifstream file(path);
    if (!file) {
        std::printf("FAIL: could not open %s\n", path);
        return 1;
    }

    Vhybrid_sm top;
    top.reset = 1;
    top.mac_clear = 0;
    top.mac_valid = 0;
    top.mac_mode_int4 = 0;
    top.mac_act_in = 0;
    top.mac_weights_in = 0;
    top.xfer_start = 0;
    top.xfer_thread_base = 0;
    top.xfer_slot = 0;
    top.xfer_exp_shift = 0;
    top.eml_start = 0;
    top.eml_active_threads_minus1 = 63;
    top.imem_we = 0;
    top.uni_we = 0;
    top.rf_host_we = 0;
    for (int i = 0; i < 4; ++i) tick(top);
    top.reset = 0;
    tick(top);

    int num_tiles = 4, tile_rows = 16, cols = 32, in_slot = 1, out_slot = 1, exp_shift = -8;
    int cur_tile = -1;
    int cur_mode = 0;
    int mac_in_tile = 0;
    std::vector<Expect> expects;

    auto flush_tile_to_rf = [&]() {
        if (cur_tile < 0) return;
        top.xfer_start = 1;
        top.xfer_thread_base = cur_tile * tile_rows;
        top.xfer_slot = in_slot;
        top.xfer_exp_shift = static_cast<uint8_t>(exp_shift & 0xFF);
        tick(top);
        top.xfer_start = 0;
        while (top.xfer_busy) tick(top);
    };

    std::string line;
    while (std::getline(file, line)) {
        std::istringstream iss(line);
        std::string tag;
        iss >> tag;
        if (tag == "META") {
            iss >> num_tiles >> tile_rows >> cols >> in_slot >> out_slot >> exp_shift;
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
        } else if (tag == "CONST") {
            int t = 0, slot = 0;
            uint64_t re = 0, im = 0;
            iss >> t >> slot >> std::hex >> re >> im;
            uint32_t w[3];
            pack_complex(re, im, w);
            top.rf_host_we = 1;
            top.rf_host_thread = t;
            top.rf_host_slot = slot;
            top.rf_host_wdata[0] = w[0];
            top.rf_host_wdata[1] = w[1];
            top.rf_host_wdata[2] = w[2];
            tick(top);
            top.rf_host_we = 0;
        } else if (tag == "TILE") {
            flush_tile_to_rf();
            iss >> cur_tile >> cur_mode;
            mac_in_tile = 0;
            top.mac_clear = 1;
            tick(top);
            top.mac_clear = 0;
        } else if (tag == "MAC") {
            int act = 0;
            uint64_t packed = 0;
            iss >> act >> std::hex >> packed;
            top.mac_valid = 1;
            top.mac_mode_int4 = cur_mode;
            top.mac_act_in = static_cast<uint8_t>(act & 0xFF);
            top.mac_weights_in = packed;
            tick(top);
            top.mac_valid = 0;
            ++mac_in_tile;
        } else if (tag == "EXPECT") {
            Expect e{};
            iss >> e.thread >> e.slot >> std::hex >> e.re >> e.im;
            expects.push_back(e);
        }
    }
    flush_tile_to_rf();

    // Launch EML FastGELU across all 64 linear-layer outputs!
    top.eml_active_threads_minus1 = num_tiles * tile_rows - 1;
    top.eml_start = 1;
    tick(top);
    top.eml_start = 0;

    long guard = 0;
    while (!top.eml_done && guard < 100000) {
        tick(top);
        ++guard;
    }
    if (!top.eml_done) {
        std::printf("FAIL: hybrid_sm timed out waiting for eml_done\n");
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
                std::printf("MISMATCH t=%d s=%d: rtl (%lx,%lx) vs model (%lx,%lx)\n",
                            e.thread, e.slot,
                            static_cast<unsigned long>(got_re), static_cast<unsigned long>(got_im),
                            static_cast<unsigned long>(e.re), static_cast<unsigned long>(e.im));
            }
            ++mismatches;
        }
    }

    std::printf("%s: hybrid_sm executed %u Ternary/INT4 MACs + 64-thread EML FastGELU (%u EML cycles, %zu outputs, %d mismatches)\n",
                mismatches ? "FAIL" : "PASS",
                static_cast<unsigned>(top.mac_ops_count),
                static_cast<unsigned>(top.eml_cycle_count),
                expects.size(), mismatches);
    return mismatches ? 1 : 0;
}
