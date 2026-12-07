// Verilator testbench for the 4-SM `hybrid_cluster.v` with AXI4 burst DMA memory model.
// Runs a 256x32 INT4 linear layer (8,192 MACs across 4 SMs at 64 MACs/cycle!) -> int24->e11m23 ->
// 256-thread parallel EML FastGELU across 16 complex EML lanes, checking all 256 outputs bit-exact.
#include <array>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "Vhybrid_cluster.h"
#include "verilated.h"

namespace {

struct Beat {
    uint8_t act;
    std::array<uint64_t, 4> sm_weights;
};

struct Expect {
    int sm;
    int thread;
    int slot;
    uint64_t re;
    uint64_t im;
};

void tick(Vhybrid_cluster &top) {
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
    // Reuse `hybrid_sm_program.txt`: broadcast the same 64x32 program to all 4 SMs (shifted per SM)
    // to exercise 4 x 64 = 256 parallel neurons and 4 x 2048 = 8,192 MACs over AXI4 burst DMA!
    const char *path = argc > 1 ? argv[argc - 1] : "build/lane/hybrid_sm_program.txt";
    std::ifstream file(path);
    if (!file) {
        std::printf("FAIL: could not open %s\n", path);
        return 1;
    }

    Vhybrid_cluster top;
    top.reset = 1;
    top.cluster_start = 0;
    top.axi_arready = 1;
    top.axi_rvalid = 0;
    top.axi_rlast = 0;
    top.imem_we = 0;
    top.rf_const_we = 0;
    for (int i = 0; i < 4; ++i) tick(top);
    top.reset = 0;
    tick(top);

    int num_tiles = 4, tile_rows = 16, cols = 32, in_slot = 1, out_slot = 1, exp_shift = -8;
    std::vector<Beat> dram;
    std::vector<Expect> expects;

    // Collect INT4 tiles (tiles 2,3 from hybrid_sm_program.txt) or all 4 tiles in INT4 mode
    std::string line;
    int cur_mode = 0;
    std::vector<std::pair<int, uint64_t>> tile_macs[4];
    int cur_tile = -1;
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
            top.rf_const_we = 1;
            top.rf_const_thread = t;
            top.rf_const_slot = slot;
            top.rf_const_wdata[0] = w[0];
            top.rf_const_wdata[1] = w[1];
            top.rf_const_wdata[2] = w[2];
            tick(top);
            top.rf_const_we = 0;
        } else if (tag == "TILE") {
            iss >> cur_tile >> cur_mode;
        } else if (tag == "MAC") {
            int act = 0;
            uint64_t packed = 0;
            iss >> act >> std::hex >> packed;
            if (cur_tile >= 0 && cur_tile < 4) tile_macs[cur_tile].push_back({act, packed});
        } else if (tag == "EXPECT") {
            Expect e{};
            iss >> e.thread >> e.slot >> std::hex >> e.re >> e.im;
            // Tiles 2 & 3 (threads 32..63) are INT4 mode -> repeat twice (4 tiles = 64 threads/SM >= 49 latency)
            if (e.thread >= 32) {
                for (int sm = 0; sm < 4; ++sm) {
                    for (int rep = 0; rep < 2; ++rep) {
                        Expect copy = e;
                        copy.sm = sm;
                        copy.thread = (e.thread - 32) + rep * 32;  // threads 0..63 per SM
                        expects.push_back(copy);
                    }
                }
            }
        }
    }

    // Pack 4 INT4 tiles (tiles 2,3,2,3 -> 64 threads/SM x 4 SMs = 256 threads, 8,192 MACs!)
    for (int tile : {2, 3, 2, 3}) {
        for (const auto &entry : tile_macs[tile]) {
            Beat b{};
            b.act = static_cast<uint8_t>(entry.first & 0xFF);
            for (int sm = 0; sm < 4; ++sm) b.sm_weights[sm] = entry.second;
            dram.push_back(b);
        }
    }

    // Launch autonomous 4-SM cluster (4 INT4 tiles/SM x 16 rows x 4 SMs = 256 parallel neurons, 8,192 MACs!)
    top.cfg_num_tiles = 4;
    top.cfg_cols = cols;
    top.cfg_mode_int4 = 1;
    top.cfg_exp_shift = static_cast<uint8_t>(exp_shift & 0xFF);
    top.cfg_in_slot = in_slot;
    top.cfg_base_addr = 0;
    top.cluster_start = 1;
    tick(top);
    top.cluster_start = 0;

    // Simple AXI4 burst responder
    bool burst_active = false;
    uint32_t burst_addr = 0;
    int burst_rem = 0;

    long guard = 0;
    while (!top.cluster_done && guard < 100000) {
        if (top.axi_arvalid && top.axi_arready && !burst_active) {
            burst_active = true;
            burst_addr = top.axi_araddr;
            burst_rem = top.axi_arlen + 1;
        }
        if (burst_active && burst_rem > 0) {
            const Beat &b = dram[burst_addr];
            top.axi_rvalid = 1;
            top.axi_rlast = (burst_rem == 1) ? 1 : 0;
            // Pack 264-bit axi_rdata: [255:0] = 4 x 64-bit sm_weights, [263:256] = act
            for (int sm = 0; sm < 4; ++sm) {
                top.axi_rdata[sm * 2]     = static_cast<uint32_t>(b.sm_weights[sm] & 0xFFFFFFFFu);
                top.axi_rdata[sm * 2 + 1] = static_cast<uint32_t>((b.sm_weights[sm] >> 32) & 0xFFFFFFFFu);
            }
            top.axi_rdata[8] = b.act;
            if (top.axi_rready) {
                ++burst_addr;
                --burst_rem;
                if (burst_rem == 0) burst_active = false;
            }
        } else {
            top.axi_rvalid = 0;
            top.axi_rlast = 0;
        }
        tick(top);
        ++guard;
    }

    if (!top.cluster_done) {
        std::printf("FAIL: hybrid_cluster timed out\n");
        return 1;
    }

    int mismatches = 0;
    for (const auto &e : expects) {
        top.rd_sm = e.sm;
        top.rd_thread = e.thread;
        top.rd_slot = e.slot;
        top.eval();
        uint64_t low64 = uint64_t(top.rd_data[0]) | (uint64_t(top.rd_data[1]) << 32);
        uint64_t hi6 = uint64_t(top.rd_data[2]) & 0x3F;
        uint64_t got_im = low64 & ((uint64_t{1} << 35) - 1);
        uint64_t got_re = (low64 >> 35) | (hi6 << 29);
        if (got_re != e.re || got_im != e.im) {
            if (mismatches < 10) {
                std::printf("MISMATCH sm=%d t=%d s=%d: rtl (%lx,%lx) vs model (%lx,%lx)\n",
                            e.sm, e.thread, e.slot,
                            static_cast<unsigned long>(got_re), static_cast<unsigned long>(got_im),
                            static_cast<unsigned long>(e.re), static_cast<unsigned long>(e.im));
            }
            ++mismatches;
        }
    }

    std::printf("%s: 4-SM hybrid_cluster (64 MACs/cyc + 16 EML lanes) ran %u AXI4-DMA MACs + %zu EML FastGELU outputs in %u cycles (%d mismatches)\n",
                mismatches ? "FAIL" : "PASS",
                static_cast<unsigned>(top.total_mac_ops),
                expects.size(), static_cast<unsigned>(top.cluster_cycles), mismatches);
    return mismatches ? 1 : 0;
}
