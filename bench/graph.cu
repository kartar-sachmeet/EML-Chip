// CUDA device-resident timing for the same graph, input sequence and unary tables as graph.cc.
#include "eml_word.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <random>
#include <vector>

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::cerr << cudaGetErrorString(status) << '\n';
        std::exit(1);
    }
}

__global__ void evaluate(const ushort4 *in, Word *out, unsigned count,
                         const Operand *exp_table, const Operand *log_table) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    ushort4 v = in[i];
    Word p = eml(v.x, v.y, exp_table, log_table);
    Word q = eml(v.z, v.w, exp_table, log_table);
    out[i] = eml(p, q, exp_table, log_table);
}

int main(int argc, char **argv) {
    if (argc != 2) return 1;
    constexpr unsigned count = 1 << 22;
    std::ifstream file(argv[1], std::ios::binary);
    std::vector<Operand> tables(2 * 65536);
    file.read(reinterpret_cast<char*>(tables.data()), tables.size() * sizeof(Operand));
    std::vector<ushort4> inputs(count);
    std::vector<Word> outputs(count), expected(10000);
    for (unsigned i = 0; i < expected.size(); ++i) {
        std::array<Word, 7> v{};
        file.read(reinterpret_cast<char*>(v.data()), sizeof(v));
        if (!file) return 2;
        inputs[i] = make_ushort4(v[0], v[1], v[2], v[3]);
        expected[i] = v[6];
    }
    Operand *device_tables;
    ushort4 *device_inputs;
    Word *device_outputs;
    check(cudaMalloc(&device_tables, tables.size() * sizeof(Operand)));
    check(cudaMalloc(&device_inputs, count * sizeof(ushort4)));
    check(cudaMalloc(&device_outputs, count * sizeof(Word)));
    check(cudaMemcpy(device_tables, tables.data(), tables.size() * sizeof(Operand), cudaMemcpyHostToDevice));
    auto upload = [&](unsigned n) {
        check(cudaMemcpy(device_inputs, inputs.data(), n * sizeof(ushort4), cudaMemcpyHostToDevice));
    };
    auto run = [&](unsigned n) {
        evaluate<<<(n+255)/256,256>>>(device_inputs, device_outputs, n, device_tables, device_tables+65536);
        check(cudaGetLastError());
    };
    upload(expected.size());
    run(expected.size());
    check(cudaMemcpy(outputs.data(), device_outputs, expected.size() * sizeof(Word), cudaMemcpyDeviceToHost));
    if (!std::equal(expected.begin(), expected.end(), outputs.begin())) return 2;
    std::mt19937 rng(42);
    auto word = [&]() -> Word { return 0x3f80 + (rng() & 127); };
    for (auto &v : inputs) v = {word(), word(), word(), word()};
    upload(count);
    run(count);
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    std::array<float, 5> rates;
    for (auto &rate : rates) {
        check(cudaEventRecord(start));
        run(count);
        check(cudaEventRecord(stop));
        check(cudaEventSynchronize(stop));
        float ms;
        check(cudaEventElapsedTime(&ms, start, stop));
        rate = count / (ms * 1000);
    }
    std::sort(rates.begin(), rates.end());
    check(cudaMemcpy(outputs.data(), device_outputs, count * sizeof(Word), cudaMemcpyDeviceToHost));
    uint64_t checksum = 0;
    for (Word word : outputs) checksum += word;
    std::cout << rates[2] << " M graphs/s, checksum " << checksum << '\n';
    return checksum == 71426737537ULL ? 0 : 2;
}
