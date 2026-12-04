// Verilator testbench for `hybrid_ternary_eml_top` (Hardwired Ternary MNIST + bfloat16 EML Softmax).
#include <array>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "Vhybrid_ternary_eml_top.h"
#include "verilated.h"

namespace {

struct Vector {
    std::string bits;
    int digit;
    int win_score;
    std::array<uint16_t, 10> exp_words;
};

void tick(Vhybrid_ternary_eml_top &top) {
    top.clk = 0;
    top.eval();
    top.clk = 1;
    top.eval();
}

}  // namespace

int main(int argc, char **argv) {
    Verilated::commandArgs(argc, argv);
    const char *path = argc > 1 ? argv[argc - 1] : "build/hybrid/vectors.txt";
    std::ifstream file(path);
    if (!file) {
        std::printf("FAIL: could not open %s\n", path);
        return 1;
    }

    std::vector<Vector> vectors;
    std::string line;
    while (std::getline(file, line)) {
        std::istringstream iss(line);
        Vector v{};
        iss >> v.bits >> v.digit >> v.win_score;
        for (int c = 0; c < 10; ++c) {
            unsigned w = 0;
            iss >> std::hex >> w;
            v.exp_words[c] = static_cast<uint16_t>(w);
        }
        if (iss) vectors.push_back(v);
    }

    Vhybrid_ternary_eml_top top;
    top.rst_n = 0;
    top.pixel_valid = 0;
    top.pixel_in = 0;
    top.eml_direct_start = 0;
    top.eml_direct_x = 0;
    top.eml_direct_y = 0;
    for (int i = 0; i < 4; ++i) tick(top);
    top.rst_n = 1;
    tick(top);

    // 1. Verify direct EML co-processor mode: eml(1.0, 1.0) = e (0x402E)
    top.eml_direct_start = 1;
    top.eml_direct_x = 0x3F80;
    top.eml_direct_y = 0x3F80;
    tick(top);
    top.eml_direct_start = 0;
    bool saw_direct = false;
    for (int i = 0; i < 8; ++i) {
        if (top.eml_out_valid && top.eml_out_is_direct) {
            if (top.eml_out_word != 0x402E) {
                std::printf("FAIL: direct eml(1,1) got 0x%04x, expected 0x402e\n", top.eml_out_word);
                return 1;
            }
            saw_direct = true;
            break;
        }
        tick(top);
    }
    if (!saw_direct) {
        std::printf("FAIL: did not receive direct EML output\n");
        return 1;
    }

    // 2. Stream all MNIST images and check digit, winning_score, and all 10 bf16 EML exp words
    int digit_mismatches = 0;
    int eml_mismatches = 0;
    int total_eml_checked = 0;

    for (size_t idx = 0; idx < vectors.size(); ++idx) {
        const auto &v = vectors[idx];
        bool got_digit = false;
        int got_exps = 0;

        for (size_t p = 0; p < v.bits.size(); ++p) {
            top.pixel_valid = 1;
            top.pixel_in = (v.bits[p] == '1') ? 1 : 0;
            tick(top);
        }
        top.pixel_valid = 0;
        top.pixel_in = 0;

        // Wait for classifier + 10 pipelined EML outputs (~20 cycles)
        for (int cyc = 0; cyc < 30; ++cyc) {
            if (top.digit_valid) {
                got_digit = true;
                if (top.digit != v.digit || top.winning_score != v.win_score) {
                    if (digit_mismatches < 5) {
                        std::printf("DIGIT MISMATCH img %zu: rtl (%d, score %d) vs golden (%d, score %d)\n",
                                    idx, top.digit, top.winning_score, v.digit, v.win_score);
                    }
                    ++digit_mismatches;
                }
            }
            if (top.eml_out_valid && !top.eml_out_is_direct) {
                int c = top.eml_out_class;
                ++got_exps;
                ++total_eml_checked;
                if (top.eml_out_word != v.exp_words[c]) {
                    if (eml_mismatches < 10) {
                        std::printf("EML MISMATCH img %zu class %d: rtl 0x%04x vs model 0x%04x\n",
                                    idx, c, top.eml_out_word, v.exp_words[c]);
                    }
                    ++eml_mismatches;
                }
            }
            if (got_digit && got_exps == 10) break;
            tick(top);
        }
        if (!got_digit || got_exps != 10) {
            std::printf("FAIL img %zu: got_digit=%d got_exps=%d\n", idx, got_digit, got_exps);
            return 1;
        }
    }

    int total_err = digit_mismatches + eml_mismatches;
    std::printf("%s: hybrid_ternary_eml_top checked %zu MNIST images (%d digits, %d bf16 EML softmax ops, direct EML ok): %d mismatches\n",
                total_err ? "FAIL" : "PASS", vectors.size(),
                static_cast<int>(vectors.size()), total_eml_checked, total_err);
    return total_err ? 1 : 0;
}
