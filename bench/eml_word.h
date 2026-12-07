#pragma once
#include <cstdint>
#ifdef __CUDACC__
#define EML_INLINE __host__ __device__ inline
#else
#define EML_INLINE inline
#endif

struct Operand {
    int16_t exponent;
    uint16_t significand;
    uint8_t sign, kind;  // finite, NaN, infinity
};
static_assert(sizeof(Operand) == 6);
using Word = uint16_t;

EML_INLINE unsigned sticky_shift(unsigned value, unsigned distance) {
    unsigned shifted = value >> distance;
    return shifted | (value != (shifted << distance));
}

EML_INLINE Word eml(Word x, Word y, const Operand *exp_table, const Operand *log_table) {
    Operand a = exp_table[x], b = log_table[y];
    if (a.kind == 1 || b.kind == 1) return 0x7fc0;
    if (a.kind == 2) return b.kind == 2 && !b.sign ? 0x7fc0 : 0x7f80;
    if (b.kind == 2) return b.sign ? 0x7f80 : 0xff80;
    b.sign ^= 1;
    if (a.exponent < b.exponent ||
        (a.exponent == b.exponent && a.significand < b.significand)) {
        Operand saved = a;
        a = b;
        b = saved;
    }
    int distance = a.exponent - b.exponent;
    unsigned aligned = sticky_shift(b.significand << 3, distance > 18 ? 18 : distance);
    unsigned total = a.significand << 3;
    total = a.sign == b.sign ? total + aligned : total - aligned;
    if (!total) return 0;
    int exponent = a.exponent;
    if (total >= (1u << 17)) {
        total = sticky_shift(total, 1);
        ++exponent;
    } else {
#ifdef __CUDA_ARCH__
        int shift = __clz(total) - 15;
#else
        int shift = __builtin_clz(total) - 15;
#endif
        total <<= shift;
        exponent -= shift;
    }
    unsigned kept = total >> 9;
    if ((total & 511) > 256 || ((total & 511) == 256 && (kept & 1))) ++kept;
    if (kept == 256) { kept >>= 1; ++exponent; }
    unsigned sign = a.sign << 15;
    if (exponent > 127) return sign | 0x7f80;
    if (exponent < -126) return sign;
    return sign | ((exponent + 127) << 7) | (kept & 127);
}
#undef EML_INLINE
