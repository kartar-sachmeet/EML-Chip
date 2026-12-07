// Streams test vectors through the lane, one operand set per cycle, and compares every result
// word, and every intermediate, with the model. Prints PASS or the first mismatches.
#include <array>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "Veml_lane_test_top.h"
#include "verilated.h"

namespace {

constexpr int SIGNIFICAND_BITS = 30;
constexpr int EXPONENT_BITS = 13;
constexpr int NAN_BIT = 2 + EXPONENT_BITS + SIGNIFICAND_BITS;
constexpr int INFINITE_BIT = NAN_BIT - 1;
constexpr int SIGN_BIT = NAN_BIT - 2;
constexpr uint64_t SIGNIFICAND_MASK = (uint64_t{1} << SIGNIFICAND_BITS) - 1;
constexpr int REPORTED_MISMATCHES = 10;

enum Field { A_REAL, A_IMAGINARY, B_REAL, B_IMAGINARY, EXP_REAL, EXP_IMAGINARY, LOG_MAGNITUDE,
             LOG_ANGLE, RESULT_REAL, RESULT_IMAGINARY, FIELD_COUNT };
const char *const FIELD_NAMES[FIELD_COUNT] = {"a.re", "a.im", "b.re", "b.im", "exp.re", "exp.im",
                                              "ln|b|", "arg b", "result.re", "result.im"};
using Vector = std::array<uint64_t, FIELD_COUNT>;

bool bit(uint64_t value, int position) { return (value >> position) & 1; }

// Wide floats are equal when both are NaN, equal infinities, both zero, or identical.
bool same_wide(uint64_t rtl, uint64_t model) {
    if (bit(rtl, NAN_BIT) || bit(model, NAN_BIT)) return bit(rtl, NAN_BIT) && bit(model, NAN_BIT);
    if (bit(rtl, INFINITE_BIT) || bit(model, INFINITE_BIT))
        return bit(rtl, INFINITE_BIT) && bit(model, INFINITE_BIT) && bit(rtl, SIGN_BIT) == bit(model, SIGN_BIT);
    if ((rtl & SIGNIFICAND_MASK) == 0 || (model & SIGNIFICAND_MASK) == 0)
        return (rtl & SIGNIFICAND_MASK) == 0 && (model & SIGNIFICAND_MASK) == 0;
    return rtl == model;
}

std::vector<Vector> read_vectors(const char *path) {
    std::vector<Vector> vectors;
    std::ifstream file(path);
    std::string line;
    while (std::getline(file, line)) {
        std::istringstream fields(line);
        Vector vector{};
        for (auto &field : vector) fields >> std::hex >> field;
        if (fields) vectors.push_back(vector);
    }
    return vectors;
}

struct Checker {
    const std::vector<Vector> &vectors;
    std::array<long, FIELD_COUNT> mismatches{};
    int reported = 0;

    void check(long index, Field field, uint64_t rtl, bool exact) {
        if (index < 0 || index >= static_cast<long>(vectors.size())) return;
        uint64_t expected = vectors[index][field];
        if (exact ? rtl == expected : same_wide(rtl, expected)) return;
        ++mismatches[field];
        if (reported++ >= REPORTED_MISMATCHES) return;
        std::printf("vector %ld %s: rtl %lx model %lx  (a %lx %lx  b %lx %lx)\n", index, FIELD_NAMES[field],
                    static_cast<unsigned long>(rtl), static_cast<unsigned long>(expected),
                    static_cast<unsigned long>(vectors[index][A_REAL]),
                    static_cast<unsigned long>(vectors[index][A_IMAGINARY]),
                    static_cast<unsigned long>(vectors[index][B_REAL]),
                    static_cast<unsigned long>(vectors[index][B_IMAGINARY]));
    }
};

}  // namespace

int main(int argc, char **argv) {
    Verilated::commandArgs(argc, argv);
    const char *path = argc > 1 ? argv[argc - 1] : "build/lane/vectors.txt";
    std::vector<Vector> vectors = read_vectors(path);
    if (vectors.empty()) {
        std::printf("FAIL: no vectors in %s\n", path);
        return 1;
    }
    Veml_lane_test_top top;
    top.clock = 0;
    top.eval();
    const long lane_latency = top.lane_latency;
    const long exponential_latency = top.exponential_latency;
    const long logarithm_latency = top.logarithm_latency;
    Checker checker{vectors};
    const long cycles = static_cast<long>(vectors.size()) + lane_latency;
    for (long cycle = 0; cycle < cycles; ++cycle) {
        const Vector *input = cycle < static_cast<long>(vectors.size()) ? &vectors[cycle] : nullptr;
        top.a_real = input ? (*input)[A_REAL] : 0;
        top.a_imaginary = input ? (*input)[A_IMAGINARY] : 0;
        top.b_real = input ? (*input)[B_REAL] : 0;
        top.b_imaginary = input ? (*input)[B_IMAGINARY] : 0;
        top.clock = 0;
        top.eval();
        top.clock = 1;
        top.eval();
        // After the rising edge of cycle t, a block of latency L shows operands from t - L + 1.
        checker.check(cycle - exponential_latency + 1, EXP_REAL, top.exp_real, false);
        checker.check(cycle - exponential_latency + 1, EXP_IMAGINARY, top.exp_imaginary, false);
        checker.check(cycle - logarithm_latency + 1, LOG_MAGNITUDE, top.log_magnitude, false);
        checker.check(cycle - logarithm_latency + 1, LOG_ANGLE, top.log_angle, false);
        checker.check(cycle - lane_latency + 1, RESULT_REAL, top.result_real, true);
        checker.check(cycle - lane_latency + 1, RESULT_IMAGINARY, top.result_imaginary, true);
    }
    long total = 0;
    for (int field = EXP_REAL; field < FIELD_COUNT; ++field) {
        total += checker.mismatches[field];
        if (checker.mismatches[field])
            std::printf("%-10s %ld mismatches\n", FIELD_NAMES[field], checker.mismatches[field]);
    }
    std::printf("%s: %zu vectors, lane latency %ld cycles (exp %ld, log %ld)\n", total ? "FAIL" : "PASS",
                vectors.size(), lane_latency, exponential_latency, logarithm_latency);
    return total ? 1 : 0;
}
