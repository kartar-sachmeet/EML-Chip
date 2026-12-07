// High-Throughput Cache-Tiled C++17 OpenMP Bit-Exact LNS16 Emulator (`fast_lns_kernel.cpp`).
#include <algorithm>
#include <cmath>
#include <cstdint>

extern "C" {

static constexpr int32_t ZERO_U = -16384;
static constexpr int32_t U_MAX = 16383;
static constexpr int32_t MAX_DELTA = 5632;

inline void unpack_lns16(uint16_t w, int32_t &s, int32_t &u) {
    s = (w >> 15) & 1;
    int32_t raw = w & 0x7FFF;
    u = (raw & 0x4000) ? (raw - 32768) : raw;
}

inline uint16_t pack_lns16(int32_t s, int32_t u) {
    if (u <= ZERO_U) return 0x4000u;
    if (u > U_MAX) u = U_MAX;
    return static_cast<uint16_t>(((s & 1) << 15) | (u & 0x7FFF));
}

inline void lns16_add_inline(
    int32_t sa, int32_t ua, int32_t sb, int32_t ub,
    const int32_t *add_lut, const int32_t *sub_lut,
    int32_t &so, int32_t &uo
) {
    if (ua <= ZERO_U) { so = sb; uo = ub; return; }
    if (ub <= ZERO_U) { so = sa; uo = ua; return; }
    int32_t s_hi, u_hi, delta;
    if (ua >= ub) { s_hi = sa; u_hi = ua; delta = ua - ub; }
    else          { s_hi = sb; u_hi = ub; delta = ub - ua; }
    if (sa == sb) {
        int32_t corr = (delta <= MAX_DELTA) ? add_lut[delta] : 0;
        uo = u_hi + corr;
        if (uo > U_MAX) uo = U_MAX;
        so = s_hi;
    } else {
        if (delta == 0) { so = 0; uo = ZERO_U; return; }
        int32_t corr = (delta <= MAX_DELTA) ? sub_lut[delta] : 0;
        uo = u_hi - corr;
        if (uo <= ZERO_U) { so = 0; uo = ZERO_U; }
        else { so = s_hi; }
    }
}

inline uint16_t float_to_bf16_rne(float f) {
    union { float f; uint32_t u; } v{f};
    uint32_t bias = 0x7FFFu + ((v.u >> 16) & 1u);
    return static_cast<uint16_t>((v.u + bias) >> 16);
}

inline float bf16_to_float(uint16_t b) {
    union { uint32_t u; float f; } v{static_cast<uint32_t>(b) << 16};
    return v.f;
}

void lns16_matmul_4way_f32(
    const float *X,
    const uint16_t *W_lns,
    float *Out,
    int M, int N, int K,
    const int32_t *add_lut,
    const int32_t *sub_lut,
    const uint16_t *b2l_lut,
    const uint16_t *l2b_lut
) {
    int8_t *sx_buf = new int8_t[static_cast<size_t>(M) * K];
    int16_t *ux_buf = new int16_t[static_cast<size_t>(M) * K];

    #pragma omp parallel for schedule(static)
    for (int m = 0; m < M; ++m) {
        const float *xr = X + static_cast<size_t>(m) * K;
        int8_t *sxr = sx_buf + static_cast<size_t>(m) * K;
        int16_t *uxr = ux_buf + static_cast<size_t>(m) * K;
        for (int k = 0; k < K; ++k) {
            uint16_t lw = b2l_lut[float_to_bf16_rne(xr[k])];
            int32_t s, u;
            unpack_lns16(lw, s, u);
            sxr[k] = static_cast<int8_t>(s);
            uxr[k] = static_cast<int16_t>(u);
        }
    }

    int8_t *sw_buf = new int8_t[static_cast<size_t>(N) * K];
    int16_t *uw_buf = new int16_t[static_cast<size_t>(N) * K];
    #pragma omp parallel for schedule(static)
    for (int n = 0; n < N; ++n) {
        const uint16_t *wr = W_lns + static_cast<size_t>(n) * K;
        int8_t *swr = sw_buf + static_cast<size_t>(n) * K;
        int16_t *uwr = uw_buf + static_cast<size_t>(n) * K;
        for (int k = 0; k < K; ++k) {
            int32_t s, u;
            unpack_lns16(wr[k], s, u);
            swr[k] = static_cast<int8_t>(s);
            uwr[k] = static_cast<int16_t>(u);
        }
    }

    // L2-cache-friendly 32x32 tiling across (N, M) so large 50257x768 LM heads stay hot in L1/L2!
    constexpr int BM = 32;
    constexpr int BN = 32;
    const int n_tiles_m = (M + BM - 1) / BM;
    const int n_tiles_n = (N + BN - 1) / BN;

    #pragma omp parallel for collapse(2) schedule(dynamic, 1)
    for (int tn = 0; tn < n_tiles_n; ++tn) {
        for (int tm = 0; tm < n_tiles_m; ++tm) {
            const int n_end = std::min(N, (tn + 1) * BN);
            const int m_end = std::min(M, (tm + 1) * BM);
            for (int m = tm * BM; m < m_end; ++m) {
                const int8_t *sxr = sx_buf + static_cast<size_t>(m) * K;
                const int16_t *uxr = ux_buf + static_cast<size_t>(m) * K;
                for (int n = tn * BN; n < n_end; ++n) {
                    const int8_t *swr = sw_buf + static_cast<size_t>(n) * K;
                    const int16_t *uwr = uw_buf + static_cast<size_t>(n) * K;

                    int32_t as[4] = {0, 0, 0, 0};
                    int32_t au[4] = {ZERO_U, ZERO_U, ZERO_U, ZERO_U};

                    for (int k = 0; k < K; ++k) {
                        int32_t ua = uxr[k];
                        int32_t ub = uwr[k];
                        if (ua <= ZERO_U || ub <= ZERO_U) continue;
                        int32_t up = ua + ub;
                        if (up <= ZERO_U) continue;
                        if (up > U_MAX) up = U_MAX;
                        int32_t sp = sxr[k] ^ swr[k];
                        int slot = k & 3;
                        lns16_add_inline(as[slot], au[slot], sp, up, add_lut, sub_lut, as[slot], au[slot]);
                    }
                    int32_t s01, u01, s23, u23, sf, uf;
                    lns16_add_inline(as[0], au[0], as[1], au[1], add_lut, sub_lut, s01, u01);
                    lns16_add_inline(as[2], au[2], as[3], au[3], add_lut, sub_lut, s23, u23);
                    lns16_add_inline(s01, u01, s23, u23, add_lut, sub_lut, sf, uf);

                    uint16_t lns_out = pack_lns16(sf, uf);
                    Out[static_cast<size_t>(m) * N + n] = bf16_to_float(l2b_lut[lns_out]);
                }
            }
        }
    }

    delete[] sx_buf;
    delete[] ux_buf;
    delete[] sw_buf;
    delete[] uw_buf;
}

} // extern "C"
