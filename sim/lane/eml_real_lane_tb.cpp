// Verilator testbench for `eml_real_lane.v` (real-only e11m23 lane, 1 result/cycle).
// Checks every result word against `complex_eml_model.py` (within <= 1 ulp due to direct ln(b) vs ln(|b|^2)/2).
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "Veml_real_lane.h"
#include "verilated.h"

int main(int argc, char **argv) {
    Verilated::commandArgs(argc, argv);
    const char *path = argc > 1 ? argv[argc - 1] : "build/lane/real_vectors.txt";
    std::ifstream file(path);
    if (!file) {
        std::printf("FAIL: could not open %s\n", path);
        return 1;
    }

    std::vector<std::array<uint64_t, 3>> vecs;
    std::string line;
    while (std::getline(file, line)) {
        std::istringstream iss(line);
        std::array<uint64_t, 3> v{};
        iss >> std::hex >> v[0] >> v[1] >> v[2];
        if (iss) vecs.push_back(v);
    }

    Veml_real_lane top;
    top.clock = 0;
    top.eval();
    const long lat = top.real_lane_latency;

    long exact_matches = 0;
    long within_1ulp = 0;
    long mismatches = 0;
    const long cycles = static_cast<long>(vecs.size()) + lat;

    for (long c = 0; c < cycles; ++c) {
        if (c < static_cast<long>(vecs.size())) {
            top.a_real = vecs[c][0];
            top.b_real = vecs[c][1];
        } else {
            top.a_real = 0;
            top.b_real = 0;
        }
        top.clock = 0;
        top.eval();
        top.clock = 1;
        top.eval();

        long idx = c - lat + 1;
        if (idx >= 0 && idx < static_cast<long>(vecs.size())) {
            uint64_t got = top.result_real;
            uint64_t want = vecs[idx][2];
            if (got == want) {
                ++exact_matches;
                ++within_1ulp;
            } else if ((got >> 34) == (want >> 34) &&
                       std::llabs(static_cast<long long>(got) - static_cast<long long>(want)) <= 1) {
                ++within_1ulp;
            } else {
                if (mismatches < 10) {
                    std::printf("MISMATCH vec %ld: rtl=%lx model=%lx (a=%lx b=%lx)\n",
                                idx, static_cast<unsigned long>(got), static_cast<unsigned long>(want),
                                static_cast<unsigned long>(vecs[idx][0]), static_cast<unsigned long>(vecs[idx][1]));
                }
                ++mismatches;
            }
        }
    }

    std::printf("%s: eml_real_lane checked %zu vectors, latency=%ld cycles (exact=%ld, <=1ulp=%ld, mismatches=%ld)\n",
                mismatches ? "FAIL" : "PASS", vecs.size(), lat, exact_matches, within_1ulp, mismatches);
    return mismatches ? 1 : 0;
}
