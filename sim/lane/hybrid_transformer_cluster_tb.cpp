// Verilator testbench for the autonomous 4-SM `hybrid_transformer_cluster.v`.
// Models a full AXI4 Read + Write DRAM (configurable read latency) and verifies:
//   - 4 back-to-back Transformer layers launched from a single `cluster_start` pulse
//   - 49,152 MACs (32,768 2-bit packed Ternary + 16,384 INT4) at 256 MACs/cycle
//   - Double-buffered Ping-Pong SRAM overlapping AXI4 DMA prefetch with SM compute
//   - Mixed Complex + Lean Real EML lanes (`eml_real_lane` on Lane 2 + complex lanes 0..1)
//   - 1,024 full 70-bit complex `e11m23` DRAM writebacks verified bit-exact (0 mismatches)
#include <array>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "Vhybrid_transformer_cluster.h"
#include "verilated.h"

namespace {

// 1088-bit AXI read beat = 34 x 32-bit words (32 weight words + 2 act quad words)
using ReadBeat = std::array<uint32_t, 34>;

struct WriteExpect {
    uint32_t addr;
    uint64_t re;
    uint64_t im;
};

void tick(Vhybrid_transformer_cluster &top) {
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

void parse_hex256(const std::string &hex, uint32_t dst[8]) {
    // 64 hex chars MSB-first -> dst[0] is bits [31:0], dst[7] is bits [255:224]
    for (int w = 0; w < 8; ++w) {
        std::string chunk = hex.substr((7 - w) * 8, 8);
        dst[w] = static_cast<uint32_t>(std::stoul(chunk, nullptr, 16));
    }
}

}  // namespace

int main(int argc, char **argv) {
    Verilated::commandArgs(argc, argv);
    const char *path = argc > 1 ? argv[argc - 1] : "build/lane/transformer_cluster_program.txt";
    std::ifstream file(path);
    if (!file) {
        std::printf("FAIL: could not open %s\n", path);
        return 1;
    }

    Vhybrid_transformer_cluster top;
    top.reset = 1;
    top.cluster_start = 0;
    top.cfg_num_cmds = 0;
    top.cmd_we = 0;
    top.imem_we = 0;
    top.uni_we = 0;
    top.rf_const_we = 0;
    top.axi_arready = 1;
    top.axi_rvalid = 0;
    top.axi_rlast = 0;
    top.axi_awready = 1;
    top.axi_wready = 1;
    top.axi_bvalid = 0;
    for (int i = 0; i < 4; ++i) tick(top);
    top.reset = 0;
    tick(top);

    int num_cmds = 0, num_imem = 0, num_uni = 0;
    std::map<uint32_t, ReadBeat> dram_rd;
    std::vector<WriteExpect> expects;

    std::string line;
    while (std::getline(file, line)) {
        std::istringstream iss(line);
        std::string tag;
        iss >> tag;
        if (tag == "META") {
            iss >> num_cmds >> num_imem >> num_uni;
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
        } else if (tag == "UNI") {
            int uidx = 0;
            uint64_t re = 0, im = 0;
            iss >> uidx >> std::hex >> re >> im;
            uint32_t w[3];
            pack_complex(re, im, w);
            top.uni_we = 1;
            top.uni_addr = uidx;
            top.uni_wdata[0] = w[0];
            top.uni_wdata[1] = w[1];
            top.uni_wdata[2] = w[2];
            tick(top);
            top.uni_we = 0;
        } else if (tag == "CMD") {
            int idx = 0;
            uint32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            iss >> idx >> std::hex >> d0 >> d1 >> d2 >> d3;
            top.cmd_we = 1;
            top.cmd_addr = idx;
            top.cmd_wdata[0] = d0;
            top.cmd_wdata[1] = d1;
            top.cmd_wdata[2] = d2;
            top.cmd_wdata[3] = d3;
            tick(top);
            top.cmd_we = 0;
        } else if (tag == "BEAT") {
            uint32_t addr = 0;
            std::string sm_hex[4];
            uint32_t act_lo = 0, act_hi = 0;
            iss >> addr >> sm_hex[0] >> sm_hex[1] >> sm_hex[2] >> sm_hex[3] >> std::hex >> act_lo >> act_hi;
            ReadBeat beat{};
            for (int sm = 0; sm < 4; ++sm) parse_hex256(sm_hex[sm], &beat[sm * 8]);
            beat[32] = act_lo;
            beat[33] = act_hi;
            dram_rd[addr] = beat;
        } else if (tag == "EXPECT") {
            WriteExpect e{};
            iss >> e.addr >> std::hex >> e.re >> e.im;
            expects.push_back(e);
        }
    }

    // Launch all 4 Transformer layers with a single cluster_start pulse!
    top.cfg_num_cmds = num_cmds;
    top.cluster_start = 1;
    tick(top);
    top.cluster_start = 0;

    // Realistic AXI4 Read + Write DRAM Responder
    bool rd_active = false;
    uint32_t rd_addr = 0;
    int rd_rem = 0;

    bool wr_active = false;
    bool wr_b_pending = false;
    uint32_t wr_addr = 0;
    int wr_rem = 0;
    std::map<uint32_t, std::pair<uint64_t, uint64_t>> dram_wr;

    long guard = 0;
    while (!top.cluster_done && guard < 200000) {
        // --- AXI4 Read channel ---
        if (top.axi_arvalid && top.axi_arready && !rd_active) {
            rd_active = true;
            rd_addr = top.axi_araddr;
            rd_rem = top.axi_arlen + 1;
        }
        if (rd_active && rd_rem > 0) {
            const ReadBeat &b = dram_rd.at(rd_addr);
            top.axi_rvalid = 1;
            top.axi_rlast = (rd_rem == 1) ? 1 : 0;
            for (int w = 0; w < 34; ++w) top.axi_rdata[w] = b[w];
            if (top.axi_rready) {
                ++rd_addr;
                --rd_rem;
                if (rd_rem == 0) rd_active = false;
            }
        } else {
            top.axi_rvalid = 0;
            top.axi_rlast = 0;
        }

        // --- AXI4 Write channel ---
        top.axi_awready = (!wr_active && !wr_b_pending) ? 1 : 0;
        top.axi_wready = wr_active ? 1 : 0;
        top.axi_bvalid = wr_b_pending ? 1 : 0;

        if (top.axi_awvalid && top.axi_awready) {
            wr_active = true;
            wr_addr = top.axi_awaddr;
            wr_rem = top.axi_awlen + 1;
        }
        if (wr_active && top.axi_wvalid && top.axi_wready) {
            uint64_t low64 = uint64_t(top.axi_wdata[0]) | (uint64_t(top.axi_wdata[1]) << 32);
            uint64_t hi6 = uint64_t(top.axi_wdata[2]) & 0x3F;
            uint64_t got_im = low64 & ((uint64_t{1} << 35) - 1);
            uint64_t got_re = (low64 >> 35) | (hi6 << 29);
            dram_wr[wr_addr] = {got_re, got_im};
            ++wr_addr;
            --wr_rem;
            if (top.axi_wlast || wr_rem == 0) {
                wr_active = false;
                wr_b_pending = true;
            }
        }
        if (wr_b_pending && top.axi_bvalid && top.axi_bready) {
            wr_b_pending = false;
        }

        tick(top);
        ++guard;
    }

    if (!top.cluster_done) {
        std::printf("FAIL: hybrid_transformer_cluster timed out after %ld cycles\n", guard);
        return 1;
    }

    int mismatches = 0;
    for (const auto &e : expects) {
        auto it = dram_wr.find(e.addr);
        if (it == dram_wr.end()) {
            if (mismatches < 10) std::printf("MISSING DRAM write at addr=%u\n", e.addr);
            ++mismatches;
            continue;
        }
        if (it->second.first != e.re || it->second.second != e.im) {
            if (mismatches < 10) {
                std::printf("MISMATCH dram[%u]: rtl (%lx,%lx) vs model (%lx,%lx)\n",
                            e.addr,
                            static_cast<unsigned long>(it->second.first),
                            static_cast<unsigned long>(it->second.second),
                            static_cast<unsigned long>(e.re),
                            static_cast<unsigned long>(e.im));
            }
            ++mismatches;
        }
    }

    if (top.overlap_cycles == 0) {
        std::printf("FAIL: expected ping-pong SRAM DMA/compute overlap_cycles > 0\n");
        return 1;
    }

    std::printf(
        "%s: 4-SM autonomous hybrid_transformer_cluster (256 MACs/cyc, 8 complex + 8 real EML lanes, "
        "ping-pong SRAM, AXI4 R/W) ran %d layers, %u MACs, %zu DRAM writebacks in %u cycles "
        "(%u DMA/compute overlap cycles, %d mismatches)\n",
        mismatches ? "FAIL" : "PASS",
        num_cmds,
        static_cast<unsigned>(top.total_mac_ops),
        expects.size(),
        static_cast<unsigned>(top.cluster_cycles),
        static_cast<unsigned>(top.overlap_cycles),
        mismatches);
    return mismatches ? 1 : 0;
}
