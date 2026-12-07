// Fused, real-bfloat16 EML baseline. Tables encode each unary operand independently.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <vector>
#include <omp.h>

#include "eml_word.h"

std::array<Operand, 65536> exp_table, log_table;

Word eml(Word x, Word y) {
    return eml(x, y, exp_table.data(), log_table.data());
}

int main(int argc, char **argv) {
    if (argc != 2) return 1;
    std::ifstream file(argv[1], std::ios::binary);
    for (auto table : {&exp_table, &log_table})
        file.read(reinterpret_cast<char*>(table->data()), sizeof(*table));
    for (int i = 0; i < 10000; ++i) {
        std::array<Word, 7> v{};
        file.read(reinterpret_cast<char*>(v.data()), sizeof(v));
        auto p = eml(v[0], v[1]), q = eml(v[2], v[3]);
        if (!file || p != v[4] || q != v[5] || eml(p,q) != v[6]) {
            std::cerr << "Reference mismatch at " << i << '\n';
            return 2;
        }
    }
    constexpr int count = 1 << 22;
    std::mt19937 rng(42);
    std::vector<std::array<Word, 4>> input(count);
    std::vector<Word> output(count);
    for (auto &row : input)
        for (auto &word : row) word = 0x3f80 + (rng() & 127);
    std::vector<double> samples;
    for (int repeat = 0; repeat < 6; ++repeat) {
        auto start = std::chrono::steady_clock::now();
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < count; ++i) {
            const auto &v = input[i];
            output[i] = eml(eml(v[0],v[1]), eml(v[2],v[3]));
        }
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        if (repeat) samples.push_back(count / elapsed / 1e6);
    }
    std::sort(samples.begin(), samples.end());
    uint64_t checksum = 0;
    for (Word word : output) checksum += word;
    std::cout << omp_get_max_threads() << " threads, M graphs/s (min,median,max) "
              << samples.front() << " " << samples[2] << " " << samples.back()
              << ", checksum " << checksum << '\n';
}
