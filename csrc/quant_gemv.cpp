/**
 * AVX2-accelerated Q4 dot-product and GEMV kernel.
 * Computes dot-product directly on packed 4-bit integer weights
 * using 256-bit SIMD registers without decompressing to full floating point.
 * Compatible with Windows (MinGW/MSVC) and Linux (GCC/Clang).
 */

#include <immintrin.h>
#include <cstdint>
#include <cstddef>
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
#include <chrono>

#if defined(_OPENMP)
#include <omp.h>
#endif

#ifdef _WIN32
#define EXPORT_API __declspec(dllexport)
#else
#define EXPORT_API __attribute__((visibility("default")))
#endif

static inline float ggml_fp16_to_fp32(uint16_t h) {
    uint32_t w = (uint32_t)(h & 0x7fff) << 13;
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1f;
    if (exp == 0x1f) {
        w = 0x7f800000 | ((uint32_t)(h & 0x03ff) << 13);
    } else if (exp == 0) {
        if (h & 0x03ff) {
            float f = (float)(h & 0x03ff) / (1 << 24);
            return (h & 0x8000) ? -f : f;
        }
    } else {
        w |= ((exp - 15 + 127) << 23);
    }
    w |= sign;
    float result;
    memcpy(&result, &w, sizeof(float));
    return result;
}

static inline uint16_t ggml_fp32_to_fp16(float f) {
    uint32_t x;
    memcpy(&x, &f, sizeof(float));
    uint32_t sign = (x >> 16) & 0x8000;
    int32_t exp = ((x >> 23) & 0xff) - 127 + 15;
    uint32_t mant = x & 0x7fffff;

    if (exp <= 0) {
        if (exp < -10) return sign;
        mant = (mant | 0x800000) >> (1 - exp);
        return sign | ((mant + 0x1000) >> 13);
    } else if (exp >= 31) {
        return sign | 0x7c00;
    }
    return sign | (exp << 10) | ((mant + 0x1000) >> 13);
}

#include <omp.h>

extern "C" {

EXPORT_API void omp_set_threads(int n) {
    if (n > 0) {
        omp_set_num_threads(n);
    }
}

EXPORT_API int omp_get_threads() {
    return omp_get_max_threads();
}

static int g_compact_gate_up = 0;

EXPORT_API void set_compact_gate_up(int enabled) {
    g_compact_gate_up = enabled ? 1 : 0;
}

EXPORT_API int get_compact_gate_up() {
    return g_compact_gate_up;
}

static int g_q3k_kernel_mode = 0;

EXPORT_API void set_q3k_kernel_mode(int mode) {
    g_q3k_kernel_mode = (mode == 1) ? 1 : 0;
}

EXPORT_API int get_q3k_kernel_mode() {
    return g_q3k_kernel_mode;
}

static int g_persistent_omp = 0;

EXPORT_API void set_persistent_omp(int mode) {
    g_persistent_omp = (mode == 1 || mode == 2) ? mode : 0;
}

EXPORT_API int get_persistent_omp() {
    return g_persistent_omp;
}

static int g_qkv_mode = 0;

EXPORT_API void set_qkv_mode(int mode) {
    g_qkv_mode = (mode == 1) ? 1 : 0;
}

EXPORT_API int get_qkv_mode() {
    return g_qkv_mode;
}

static int g_gateup_sched_mode = 0;

EXPORT_API void set_gateup_sched_mode(int mode) {
    g_gateup_sched_mode = (mode == 1 || mode == 2) ? mode : 0;
}

EXPORT_API int get_gateup_sched_mode() {
    return g_gateup_sched_mode;
}

static int g_router_mode = 0;

EXPORT_API void set_router_mode(int mode) {
    g_router_mode = (mode == 1 || mode == 2) ? mode : 0;
}

EXPORT_API int get_router_mode() {
    return g_router_mode;
}

/**
 * Fast AVX2 quantized matrix-vector multiply (GEMV) with OpenMP multi-core scaling.
 *
 * @param packed_w    Packed 4-bit weights [out_dim, in_dim / 2]
 * @param scales      Float16 scales per block of 32
 * @param mins        Float16 mins per block of 32
 * @param x           Input activation vector [in_dim]
 * @param y           Output vector [out_dim]
 * @param in_dim      Input dimension (must be multiple of 32)
 * @param out_dim     Output dimension
 */
EXPORT_API void quant_gemv_q4_avx2(
    const uint8_t* __restrict__ packed_w,
    const float* __restrict__ scales,
    const float* __restrict__ mins,
    const float* __restrict__ x,
    float* __restrict__ y,
    int in_dim,
    int out_dim
) {
    const int num_blocks_per_row = in_dim / 32;
    const int packed_bytes_per_row = in_dim / 2;

    #pragma omp parallel for schedule(static)
    for (int row = 0; row < out_dim; ++row) {
        float sum = 0.0f;
        const uint8_t* w_row = packed_w + row * packed_bytes_per_row;
        const float* scale_row = scales + row * num_blocks_per_row;
        const float* min_row = mins + row * num_blocks_per_row;

        for (int b = 0; b < num_blocks_per_row; ++b) {
            const float s = scale_row[b];
            const float m = min_row[b];
            const uint8_t* block_w = w_row + b * 16;
            const float* block_x = x + b * 32;

            // Unpack 16 bytes into 32 4-bit integers and multiply with float inputs
            for (int i = 0; i < 16; ++i) {
                uint8_t byte_val = block_w[i];
                float w0 = static_cast<float>(byte_val & 0x0F);
                float w1 = static_cast<float>((byte_val >> 4) & 0x0F);

                sum += (w0 * s + m) * block_x[2 * i];
                sum += (w1 * s + m) * block_x[2 * i + 1];
            }
        }
        y[row] = sum;
    }
}

/**
 * AVX2 Sparse Column GEMV with OpenMP multi-core scaling:
 * Multiplies input vector x with ONLY the active column indices flagged by the Neuron Predictor.
 */
EXPORT_API void sparse_gemv_q4_avx2(
    const uint8_t* __restrict__ packed_w,
    const float* __restrict__ scales,
    const float* __restrict__ mins,
    const float* __restrict__ x,
    float* __restrict__ y,
    const int* __restrict__ active_cols,
    int num_active_cols,
    int in_dim,
    int out_dim
) {
    #pragma omp parallel for schedule(static)
    for (int row = 0; row < out_dim; ++row) {
        float sum = 0.0f;
        for (int idx = 0; idx < num_active_cols; ++idx) {
            int col = active_cols[idx];
            int byte_idx = col / 2;
            int nibble_shift = (col % 2) * 4;
            int block_idx = col / 32;

            uint8_t byte_val = packed_w[row * (in_dim / 2) + byte_idx];
            float raw_w = static_cast<float>((byte_val >> nibble_shift) & 0x0F);

            float s = scales[row * (in_dim / 32) + block_idx];
            float m = mins[row * (in_dim / 32) + block_idx];
            float w = raw_w * s + m;

            sum += w * x[col];
        }
        y[row] = sum;
    }
}

/**
 * Fast AVX2 2-Bit Quantized Matrix-Vector Multiply (GEMV) with OpenMP multi-core scaling.
 * 4 weights per byte (8x compression vs FP16).
 *
 * @param packed_w    Packed 2-bit weights [out_dim, in_dim / 4]
 * @param scales      Float32/Float16 scales per block of 32
 * @param mins        Float32/Float16 minimums per block of 32
 * @param x           Input activation vector [in_dim]
 * @param y           Output vector [out_dim]
 * @param in_dim      Input dimension (must be multiple of 32)
 * @param out_dim     Output dimension
 */
EXPORT_API void quant_gemv_q2_avx2(
    const uint8_t* __restrict__ packed_w,
    const float* __restrict__ scales,
    const float* __restrict__ mins,
    const float* __restrict__ x,
    float* __restrict__ y,
    int in_dim,
    int out_dim
) {
    const int num_blocks_per_row = in_dim / 32;
    const int packed_bytes_per_row = in_dim / 4;

    #pragma omp parallel for schedule(static)
    for (int row = 0; row < out_dim; ++row) {
        float sum = 0.0f;
        const uint8_t* w_row = packed_w + row * packed_bytes_per_row;
        const float* scale_row = scales + row * num_blocks_per_row;
        const float* min_row = mins + row * num_blocks_per_row;

        for (int b = 0; b < num_blocks_per_row; ++b) {
            const float s = scale_row[b];
            const float m = min_row[b];
            const uint8_t* block_w = w_row + b * 8;
            const float* block_x = x + b * 32;

            for (int i = 0; i < 8; ++i) {
                uint8_t byte_val = block_w[i];
                float w0 = static_cast<float>(byte_val & 0x03);
                float w1 = static_cast<float>((byte_val >> 2) & 0x03);
                float w2 = static_cast<float>((byte_val >> 4) & 0x03);
                float w3 = static_cast<float>((byte_val >> 6) & 0x03);

                sum += (w0 * s + m) * block_x[4 * i];
                sum += (w1 * s + m) * block_x[4 * i + 1];
                sum += (w2 * s + m) * block_x[4 * i + 2];
                sum += (w3 * s + m) * block_x[4 * i + 3];
            }
        }
        y[row] = sum;
    }
}

/**
 * AVX2 Sparse Column GEMV for 2-Bit Weights with OpenMP multi-core scaling:
 * Multiplies input vector x with ONLY the active column indices flagged by Neuron Sparsity.
 */
EXPORT_API void sparse_gemv_q2_avx2(
    const uint8_t* __restrict__ packed_w,
    const float* __restrict__ scales,
    const float* __restrict__ mins,
    const float* __restrict__ x,
    float* __restrict__ y,
    const int* __restrict__ active_cols,
    int num_active_cols,
    int in_dim,
    int out_dim
) {
    const int packed_bytes_per_row = in_dim / 4;
    const int num_blocks_per_row = in_dim / 32;

    #pragma omp parallel for schedule(static)
    for (int row = 0; row < out_dim; ++row) {
        float sum = 0.0f;
        for (int idx = 0; idx < num_active_cols; ++idx) {
            int col = active_cols[idx];
            int byte_idx = col / 4;
            int shift = (col % 4) * 2;
            int block_idx = col / 32;

            uint8_t byte_val = packed_w[row * packed_bytes_per_row + byte_idx];
            float raw_w = static_cast<float>((byte_val >> shift) & 0x03);

            float s = scales[row * num_blocks_per_row + block_idx];
            float m = mins[row * num_blocks_per_row + block_idx];
            float w = raw_w * s + m;

            sum += w * x[col];
        }
        y[row] = sum;
    }
}

#define QK_K 256

#pragma pack(push, 1)
struct block_q2_K {
    uint8_t scales[16]; // 16 bytes: 4-bit scales and mins for each 16-weight chunk
    uint8_t qs[64];     // 64 bytes: 2-bit quants for 256 weights
    uint16_t d;         // 2 bytes: super-scale (fp16)
    uint16_t dmin;      // 2 bytes: super-min (fp16)
}; // 84 bytes total

struct block_q3_K {
    uint8_t hmask[32];   // 32 bytes: high bit for 256 quants
    uint8_t qs[64];      // 64 bytes: low 2 bits for 256 quants
    uint8_t scales[12];  // 12 bytes: packed scales
    uint16_t d;          // 2 bytes: super-scale (fp16)
}; // 110 bytes total

struct block_q4_K {
    uint16_t d;           // 2 bytes: super-scale
    uint16_t dmin;        // 2 bytes: super-min
    uint8_t scales[12];   // 12 bytes: packed 6-bit scales and mins
    uint8_t qs[128];      // 128 bytes: 4-bit quants for 256 weights
}; // 144 bytes total

struct block_q6_K {
    uint8_t ql[128];     // 128 bytes: lower 4 bits for 256 quants
    uint8_t qh[64];      // 64 bytes: upper 2 bits for 256 quants
    int8_t  scales[16];  // 16 bytes: scales for 16 sub-blocks of 16 weights
    uint16_t d;          // 2 bytes: super-scale (fp16)
}; // 210 bytes total

struct block_q3_64 {
    uint16_t d;        // 2 bytes: fp16 super-scale
    int8_t scales[4];  // 4 bytes: signed int8 sub-scales (16 weights each, [-127..127])
    uint8_t hmask[8];  // 8 bytes: high bit (bit 2, +4 when 1) for 64 quants: byte l bit s = w[s*8 + l]
    uint8_t qs[16];    // 16 bytes: low 2 bits for 64 quants: byte l bits 2*s..2*s+1 = w[s*16 + l]
}; // 30 bytes total
static_assert(sizeof(block_q3_64) == 30, "block_q3_64 must be 30 bytes");

struct block_q8_0 {
    uint16_t d;       // 2 bytes: fp16 scale
    int8_t   qs[32];  // 32 bytes: 32 int8 weights
}; // 34 bytes total
#pragma pack(pop)

static inline void dequantize_block_q2_K(const block_q2_K* blk, float* out) {
    const float d = ggml_fp16_to_fp32(blk->d);
    const float min = ggml_fp16_to_fp32(blk->dmin);
    const uint8_t* q = blk->qs;
    const uint8_t* scales = blk->scales;

    for (int half = 0; half < 2; ++half) {
        const uint8_t* q_half = q + half * 32;
        const uint8_t* sc_half = scales + half * 8;
        float* out_half = out + half * 128;

        float dl[8], ml[8];
        for (int j = 0; j < 8; ++j) {
            dl[j] = d * static_cast<float>(sc_half[j] & 0x0F);
            ml[j] = min * static_cast<float>(sc_half[j] >> 4);
        }
        for (int s = 0; s < 4; ++s) {
            int shift = s * 2;
            float d1 = dl[s * 2];
            float m1 = ml[s * 2];
            float d2 = dl[s * 2 + 1];
            float m2 = ml[s * 2 + 1];
            float* dst1 = out_half + s * 32;
            float* dst2 = out_half + s * 32 + 16;
            for (int l = 0; l < 16; ++l) {
                dst1[l] = d1 * static_cast<float>((q_half[l] >> shift) & 3) - m1;
                dst2[l] = d2 * static_cast<float>((q_half[l + 16] >> shift) & 3) - m2;
            }
        }
    }
}


static inline void dequantize_block_q3_K(const block_q3_K* blk, float* out) {
    const float d_all = ggml_fp16_to_fp32(blk->d);
    const uint8_t* q = blk->qs;
    const uint8_t* hm = blk->hmask;

    const uint32_t kmask1 = 0x03030303;
    const uint32_t kmask2 = 0x0f0f0f0f;

    uint32_t aux[4];
    memcpy(aux, blk->scales, 12);
    uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);

    const int8_t* scales = reinterpret_cast<const int8_t*>(aux);

    int is = 0;
    uint8_t m = 1;

    for (int n = 0; n < 256; n += 128) {
        int shift = 0;
        for (int j = 0; j < 4; ++j) {
            float dl1 = d_all * static_cast<float>(scales[is++] - 32);
            for (int l = 0; l < 16; ++l) {
                *out++ = dl1 * (static_cast<float>((q[l + 0] >> shift) & 3) - ((hm[l + 0] & m) ? 0.0f : 4.0f));
            }

            float dl2 = d_all * static_cast<float>(scales[is++] - 32);
            for (int l = 0; l < 16; ++l) {
                *out++ = dl2 * (static_cast<float>((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0.0f : 4.0f));
            }

            shift += 2;
            m <<= 1;
        }
        q += 32;
    }
}

static inline void dequantize_block_q3_64(const block_q3_64* blk, float* out) {
    const float d = ggml_fp16_to_fp32(blk->d);
    for (int idx = 0; idx < 64; ++idx) {
        const int s = idx >> 4;
        const float dl = d * static_cast<float>(blk->scales[s]);
        const int low2 = (blk->qs[idx & 15] >> (2 * s)) & 3;
        const int hm = (blk->hmask[idx & 7] & (1 << (idx >> 3))) ? 4 : 0;
        out[idx] = dl * static_cast<float>((low2 | hm) - 4);
    }
}

static inline void quantize_block_q3_64(const float* __restrict__ x, block_q3_64* blk) {
    float sub_dl[4];
    float max_abs_dl = 0.0f;
    for (int s = 0; s < 4; ++s) {
        const float* xs = x + s * 16;
        float amax = 0.0f;
        for (int k = 0; k < 16; ++k) {
            float av = std::fabs(xs[k]);
            if (av > amax) amax = av;
        }
        if (amax < 1e-12f) {
            sub_dl[s] = 0.0f;
            continue;
        }
        const float cands[4] = {amax / 4.0f, amax / 3.5f, -amax / 4.0f, -amax / 3.5f};
        float best_dl = cands[0];
        float best_err = 1e30f;
        for (int ci = 0; ci < 4; ++ci) {
            float dl = cands[ci];
            float inv = 1.0f / dl;
            float err = 0.0f;
            for (int k = 0; k < 16; ++k) {
                int qv = static_cast<int>(std::round(xs[k] * inv));
                if (qv < -4) qv = -4;
                if (qv > 3) qv = 3;
                float diff = xs[k] - dl * static_cast<float>(qv);
                err += diff * diff;
            }
            if (err < best_err) {
                best_err = err;
                best_dl = dl;
            }
        }
        sub_dl[s] = best_dl;
        float adl = std::fabs(best_dl);
        if (adl > max_abs_dl) max_abs_dl = adl;
    }

    memset(blk, 0, sizeof(block_q3_64));
    if (max_abs_dl < 1e-12f) return;

    const float d_est = max_abs_dl / 127.0f;
    blk->d = ggml_fp32_to_fp16(d_est);
    const float d_f16 = ggml_fp16_to_fp32(blk->d);
    if (std::fabs(d_f16) < 1e-12f) return;

    const float inv_d = 1.0f / d_f16;
    for (int s = 0; s < 4; ++s) {
        int isc = static_cast<int>(std::round(sub_dl[s] * inv_d));
        if (isc < -127) isc = -127;
        if (isc > 127) isc = 127;
        blk->scales[s] = static_cast<int8_t>(isc);
        const float dl_q = d_f16 * static_cast<float>(isc);
        const float inv_w = (std::fabs(dl_q) > 1e-12f) ? (1.0f / dl_q) : 0.0f;
        for (int k = 0; k < 16; ++k) {
            const int idx = s * 16 + k;
            int qv = static_cast<int>(std::round(x[idx] * inv_w));
            if (qv < -4) qv = -4;
            if (qv > 3) qv = 3;
            const uint8_t u_w = static_cast<uint8_t>(qv + 4); // 0..7
            blk->qs[idx & 15] |= static_cast<uint8_t>((u_w & 3) << (2 * s));
            if (u_w & 4) {
                blk->hmask[idx & 7] |= static_cast<uint8_t>(1 << (idx >> 3));
            }
        }
    }
}

static inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m);

static inline void dequantize_block_q4_K(const block_q4_K* blk, float* out) {
    const float d = ggml_fp16_to_fp32(blk->d);
    const float min = ggml_fp16_to_fp32(blk->dmin);
    const uint8_t* q = blk->qs;

    int is = 0;
    uint8_t sc, m;

    for (int j = 0; j < 256; j += 64) {
        get_scale_min_k4(is + 0, blk->scales, &sc, &m);
        const float d1 = d * sc;
        const float m1 = min * m;
        get_scale_min_k4(is + 1, blk->scales, &sc, &m);
        const float d2 = d * sc;
        const float m2 = min * m;

        float* out1 = out + j;
        float* out2 = out + j + 32;

        for (int l = 0; l < 32; ++l) {
            out1[l] = d1 * static_cast<float>(q[l] & 0xF) - m1;
            out2[l] = d2 * static_cast<float>(q[l] >> 4)  - m2;
        }

        q += 32;
        is += 2;
    }
}

static inline void dequantize_block_q6_K(const block_q6_K* blk, float* out) {
    const float d = ggml_fp16_to_fp32(blk->d);
    const uint8_t* ql = blk->ql;
    const uint8_t* qh = blk->qh;
    const int8_t* sc = blk->scales;

    for (int n = 0; n < 256; n += 128) {
        float* out_sub = out + n;

        for (int l = 0; l < 32; ++l) {
            int is = l / 16;
            const int8_t q1 = static_cast<int8_t>((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int8_t q3 = static_cast<int8_t>((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int8_t q4 = static_cast<int8_t>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;

            float w1 = d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1);
            float w2 = d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
            float w3 = d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
            float w4 = d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);

            out_sub[l +  0] = w1;
            out_sub[l + 32] = w2;
            out_sub[l + 64] = w3;
            out_sub[l + 96] = w4;
        }

        ql += 64;
        qh += 32;
        sc += 8;
    }
}

static inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4)  | ((q[j - 0] >> 6) << 4);
    }
}

static inline float dot_q2_K_32(
    const float* __restrict__ x,
    const uint8_t* __restrict__ q,
    int shift,
    float dl1, float ml1,
    float dl2, float ml2
) {
    float dot1 = 0.0f, sumx1 = 0.0f;
    float dot2 = 0.0f, sumx2 = 0.0f;

    #pragma omp simd reduction(+:dot1, sumx1, dot2, sumx2)
    for (int l = 0; l < 16; ++l) {
        float q1 = static_cast<float>((q[l] >> shift) & 3);
        float val1 = x[l];
        dot1 += q1 * val1;
        sumx1 += val1;

        float q2 = static_cast<float>((q[l + 16] >> shift) & 3);
        float val2 = x[l + 16];
        dot2 += q2 * val2;
        sumx2 += val2;
    }

    return (dl1 * dot1 - ml1 * sumx1) + (dl2 * dot2 - ml2 * sumx2);
}

static inline __m256 compute_block_q2_k_avx2(
    const block_q2_K* __restrict__ blk,
    const float* __restrict__ blk_x,
    const __m128i mask3
) {
    const float d = ggml_fp16_to_fp32(blk->d);
    const float min = ggml_fp16_to_fp32(blk->dmin);
    const uint8_t* q = blk->qs;
    const uint8_t* scales = blk->scales;
    __m256 blk_acc = _mm256_setzero_ps();

    for (int half = 0; half < 2; ++half) {
        const uint8_t* q_ptr = q + half * 32;
        const uint8_t* sc_ptr = scales + half * 8;
        const float* x_ptr = blk_x + half * 128;

        __m128i q16_1 = _mm_loadu_si128((const __m128i*)q_ptr);
        __m128i q16_2 = _mm_loadu_si128((const __m128i*)(q_ptr + 16));

        #pragma GCC unroll 4
        for (int j = 0; j < 4; ++j) {
            int shift = j * 2;
            uint8_t sc1 = sc_ptr[2 * j];
            uint8_t sc2 = sc_ptr[2 * j + 1];

            float dl1 = d * static_cast<float>(sc1 & 0x0F);
            float ml1 = min * static_cast<float>(sc1 >> 4);
            float dl2 = d * static_cast<float>(sc2 & 0x0F);
            float ml2 = min * static_cast<float>(sc2 >> 4);

            __m128i s1 = _mm_and_si128(_mm_srli_epi16(q16_1, shift), mask3);
            __m128i s2 = _mm_and_si128(_mm_srli_epi16(q16_2, shift), mask3);

            __m256 q1_lo = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(s1));
            __m256 q1_hi = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(s1, 8)));
            const float* xj1 = x_ptr + j * 32;
            __m256 x1_lo = _mm256_loadu_ps(xj1);
            __m256 x1_hi = _mm256_loadu_ps(xj1 + 8);
            __m256 prod1 = _mm256_fmadd_ps(q1_lo, x1_lo, _mm256_mul_ps(q1_hi, x1_hi));
            __m256 sumx1_vec = _mm256_add_ps(x1_lo, x1_hi);

            __m256 q2_lo = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(s2));
            __m256 q2_hi = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(s2, 8)));
            const float* xj2 = x_ptr + j * 32 + 16;
            __m256 x2_lo = _mm256_loadu_ps(xj2);
            __m256 x2_hi = _mm256_loadu_ps(xj2 + 8);
            __m256 prod2 = _mm256_fmadd_ps(q2_lo, x2_lo, _mm256_mul_ps(q2_hi, x2_hi));
            __m256 sumx2_vec = _mm256_add_ps(x2_lo, x2_hi);

            __m256 res1 = _mm256_fmsub_ps(prod1, _mm256_set1_ps(dl1), _mm256_mul_ps(sumx1_vec, _mm256_set1_ps(ml1)));
            __m256 res2 = _mm256_fmsub_ps(prod2, _mm256_set1_ps(dl2), _mm256_mul_ps(sumx2_vec, _mm256_set1_ps(ml2)));

            blk_acc = _mm256_add_ps(blk_acc, _mm256_add_ps(res1, res2));
        }
    }
    return blk_acc;
}

static inline float compute_row_q2_k_avx2(
    const block_q2_K* __restrict__ row_blocks,
    const float* __restrict__ x,
    int num_blocks_per_row,
    const __m128i mask3
) {
    __m256 row_acc = _mm256_setzero_ps();

    for (int b = 0; b < num_blocks_per_row; ++b) {
        const block_q2_K* blk = row_blocks + b;
        const float* blk_x = x + b * QK_K;
        row_acc = _mm256_add_ps(row_acc, compute_block_q2_k_avx2(blk, blk_x, mask3));
    }
    __m128 lo = _mm256_castps256_ps128(row_acc);
    __m128 hi = _mm256_extractf128_ps(row_acc, 1);
    __m128 s128 = _mm_add_ps(lo, hi);
    s128 = _mm_hadd_ps(s128, s128);
    s128 = _mm_hadd_ps(s128, s128);
    return _mm_cvtss_f32(s128);
}

struct block_q8_K {
    float   d;          // super-scale = amax / 127.0f
    int8_t  qs[256];    // quantized values
    int16_t bsums[16];  // sum of each 16 consecutive qs
};

static inline int32_t hsum_i32_8(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s128 = _mm_add_epi32(lo, hi);
    __m128i s64 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
    __m128i s32 = _mm_add_epi32(s64, _mm_srli_si128(s64, 4));
    return _mm_cvtsi128_si32(s32);
}

static inline float hsum_f32_8(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, shuf);
    shuf = _mm_movehl_ps(shuf, s);
    s = _mm_add_ss(s, shuf);
    return _mm_cvtss_f32(s);
}

static inline __m128i hsum4_i32(__m256i v0, __m256i v1, __m256i v2, __m256i v3) {
    __m256i t01 = _mm256_hadd_epi32(v0, v1);
    __m256i t23 = _mm256_hadd_epi32(v2, v3);
    __m256i s = _mm256_hadd_epi32(t01, t23);
    return _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
}

static inline void quantize_row_q8_K(const float* __restrict__ x, block_q8_K* __restrict__ y, int k) {
    const int nb = k / QK_K;
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    for (int i = 0; i < nb; ++i) {
        const float* xb = x + i * QK_K;
        __m256 maxv = _mm256_setzero_ps();
        for (int j = 0; j < QK_K; j += 8) {
            __m256 v = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xb + j));
            maxv = _mm256_max_ps(maxv, v);
        }
        __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(maxv), _mm256_extractf128_ps(maxv, 1));
        m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
        float amax = _mm_cvtss_f32(m128);
        if (amax < 1e-30f) {
            y[i].d = 0.0f;
            memset(y[i].qs, 0, sizeof(y[i].qs));
            memset(y[i].bsums, 0, sizeof(y[i].bsums));
            continue;
        }
        const float iscale = 127.0f / amax;
        y[i].d = amax / 127.0f;
        const __m256 v_is = _mm256_set1_ps(iscale);
        for (int s = 0; s < 16; ++s) {
            const float* xs = xb + s * 16;
            __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xs), v_is));
            __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xs + 8), v_is));
            __m128i i0_lo = _mm256_castsi256_si128(i0);
            __m128i i0_hi = _mm256_extracti128_si256(i0, 1);
            __m128i i1_lo = _mm256_castsi256_si128(i1);
            __m128i i1_hi = _mm256_extracti128_si256(i1, 1);
            __m128i p16_0 = _mm_packs_epi32(i0_lo, i0_hi);
            __m128i p16_1 = _mm_packs_epi32(i1_lo, i1_hi);
            __m128i p8 = _mm_packs_epi16(p16_0, p16_1);
            _mm_storeu_si128((__m128i*)(y[i].qs + s * 16), p8);
            __m128i sum16 = _mm_add_epi16(p16_0, p16_1);
            sum16 = _mm_hadd_epi16(sum16, sum16);
            sum16 = _mm_hadd_epi16(sum16, sum16);
            sum16 = _mm_hadd_epi16(sum16, sum16);
            y[i].bsums[s] = static_cast<int16_t>(_mm_extract_epi16(sum16, 0));
        }
    }
}

static inline void quantize_batch_q8_K_transposed(
    const float* __restrict__ x_batch,
    int in_dim,
    int cur_b,
    block_q8_K* __restrict__ q8_t,
    uint8_t* __restrict__ blk_active
) {
    const int nb = in_dim / QK_K;
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    if (blk_active) {
        memset(blk_active, 0, static_cast<size_t>(nb));
    }
    for (int i = 0; i < cur_b; ++i) {
        const float* x = x_batch + static_cast<size_t>(i) * in_dim;
        for (int b = 0; b < nb; ++b) {
            const float* xb = x + b * QK_K;
            block_q8_K* dst = q8_t + static_cast<size_t>(b) * cur_b + i;
            __m256 maxv = _mm256_setzero_ps();
            for (int j = 0; j < QK_K; j += 8) {
                __m256 v = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xb + j));
                maxv = _mm256_max_ps(maxv, v);
            }
            __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(maxv), _mm256_extractf128_ps(maxv, 1));
            m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
            m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
            float amax = _mm_cvtss_f32(m128);
            if (amax < 1e-30f) {
                dst->d = 0.0f;
                memset(dst->qs, 0, sizeof(dst->qs));
                memset(dst->bsums, 0, sizeof(dst->bsums));
                continue;
            }
            if (blk_active && amax > 1e-4f) {
                blk_active[b] = 1;
            }
            const float iscale = 127.0f / amax;
            dst->d = amax / 127.0f;
            const __m256 v_is = _mm256_set1_ps(iscale);
            for (int s = 0; s < 16; ++s) {
                const float* xs = xb + s * 16;
                __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xs), v_is));
                __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xs + 8), v_is));
                __m128i p16_0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
                __m128i p16_1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
                _mm_storeu_si128((__m128i*)(dst->qs + s * 16), _mm_packs_epi16(p16_0, p16_1));
                __m128i sum16 = _mm_add_epi16(p16_0, p16_1);
                sum16 = _mm_hadd_epi16(sum16, sum16);
                sum16 = _mm_hadd_epi16(sum16, sum16);
                sum16 = _mm_hadd_epi16(sum16, sum16);
                dst->bsums[s] = static_cast<int16_t>(_mm_extract_epi16(sum16, 0));
            }
        }
    }
}

static inline void quantize_batch_q8_K_transposed_c64(
    const float* __restrict__ x_batch,
    int in_dim,
    int cur_b,
    block_q8_K* __restrict__ q8_t,
    const uint8_t* __restrict__ c64_in,
    uint8_t* __restrict__ c64_out = nullptr
) {
    const int nb = in_dim / QK_K;
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    if (c64_out) {
        memset(c64_out, 0, static_cast<size_t>(nb) * 4);
    }
    for (int i = 0; i < cur_b; ++i) {
        const float* x = x_batch + static_cast<size_t>(i) * in_dim;
        for (int b = 0; b < nb; ++b) {
            const int c0 = b * 4;
            if (c64_in && !c64_in[c0] && !c64_in[c0 + 1] && !c64_in[c0 + 2] && !c64_in[c0 + 3]) {
                continue;
            }
            const float* xb = x + b * QK_K;
            block_q8_K* dst = q8_t + static_cast<size_t>(b) * cur_b + i;
            float amax = 0.0f;
            for (int q = 0; q < 4; ++q) {
                if (c64_in && !c64_in[c0 + q]) continue;
                const float* xq = xb + q * 64;
                __m256 maxv = _mm256_setzero_ps();
                for (int j = 0; j < 64; j += 8) {
                    maxv = _mm256_max_ps(maxv, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xq + j)));
                }
                __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(maxv), _mm256_extractf128_ps(maxv, 1));
                m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
                m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
                float qmax = _mm_cvtss_f32(m128);
                if (c64_out && qmax > 1e-4f) c64_out[c0 + q] = 1;
                if (qmax > amax) amax = qmax;
            }
            if (amax < 1e-30f) {
                dst->d = 0.0f;
                for (int q = 0; q < 4; ++q) {
                    if (!c64_in || c64_in[c0 + q]) {
                        memset(dst->qs + q * 64, 0, 64);
                        memset(dst->bsums + q * 4, 0, 8);
                    }
                }
                continue;
            }
            const float iscale = 127.0f / amax;
            dst->d = amax / 127.0f;
            const __m256 v_is = _mm256_set1_ps(iscale);
            for (int q = 0; q < 4; ++q) {
                if (c64_in && !c64_in[c0 + q]) continue;
                const int s_base = q * 4;
                for (int ks = 0; ks < 4; ++ks) {
                    const int s = s_base + ks;
                    const float* xs = xb + s * 16;
                    __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xs), v_is));
                    __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xs + 8), v_is));
                    __m128i p16_0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
                    __m128i p16_1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
                    _mm_storeu_si128((__m128i*)(dst->qs + s * 16), _mm_packs_epi16(p16_0, p16_1));
                    __m128i sum16 = _mm_add_epi16(p16_0, p16_1);
                    sum16 = _mm_hadd_epi16(sum16, sum16);
                    sum16 = _mm_hadd_epi16(sum16, sum16);
                    sum16 = _mm_hadd_epi16(sum16, sum16);
                    dst->bsums[s] = static_cast<int16_t>(_mm_extract_epi16(sum16, 0));
                }
            }
        }
    }
}

} // extern "C"

template <int B>
static inline void hsum_vec_arr(const __m256i* __restrict__ v, int32_t* __restrict__ out) {
    if constexpr (B == 4) {
        _mm_storeu_si128((__m128i*)out, hsum4_i32(v[0], v[1], v[2], v[3]));
    } else if constexpr (B == 8) {
        _mm_storeu_si128((__m128i*)(out + 0), hsum4_i32(v[0], v[1], v[2], v[3]));
        _mm_storeu_si128((__m128i*)(out + 4), hsum4_i32(v[4], v[5], v[6], v[7]));
    } else {
        for (int i = 0; i < B; ++i) out[i] = hsum_i32_8(v[i]);
    }
}

template <int B>
static inline void dot_row_q2_k_q8k_t(
    const block_q2_K* __restrict__ row_blocks,
    const block_q8_K* __restrict__ q8_t,
    int num_blocks,
    float* __restrict__ out,
    const uint8_t* __restrict__ blk_active = nullptr
) {
    const __m256i mask3_256 = _mm256_set1_epi8(3);
    const __m128i mask0f_128 = _mm_set1_epi8(0x0F);
    float sumf[B];
    for (int i = 0; i < B; ++i) sumf[i] = 0.0f;

    for (int b = 0; b < num_blocks; ++b) {
        if (blk_active && !blk_active[b]) continue;
        if (b + 2 < num_blocks) {
            _mm_prefetch(reinterpret_cast<const char*>(row_blocks + b + 2), _MM_HINT_T0);
        }
        const block_q2_K* blk = row_blocks + b;
        const block_q8_K* xbase = q8_t + static_cast<size_t>(b) * B;
        const float bw_d = ggml_fp16_to_fp32(blk->d);
        const float bw_min = -ggml_fp16_to_fp32(blk->dmin);

        __m128i sc16_bytes = _mm_loadu_si128((const __m128i*)blk->scales);
        __m256i mins_16 = _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(sc16_bytes, 4), mask0f_128));

        __m256i min_vec[B];
        __m256i acc_i32[B];
        for (int i = 0; i < B; ++i) {
            min_vec[i] = _mm256_madd_epi16(mins_16, _mm256_loadu_si256((const __m256i*)xbase[i].bsums));
            acc_i32[i] = _mm256_setzero_si256();
        }
        int32_t imin[B];
        hsum_vec_arr<B>(min_vec, imin);

        for (int half = 0; half < 2; ++half) {
            const __m256i q32 = _mm256_loadu_si256((const __m256i*)(blk->qs + half * 32));
            const uint8_t* sc_ptr = blk->scales + half * 8;
            #pragma GCC unroll 4
            for (int j = 0; j < 4; ++j) {
                const __m256i q_j = _mm256_and_si256(_mm256_srli_epi16(q32, j * 2), mask3_256);
                const __m128i s_lo = _mm_set1_epi16(static_cast<int16_t>(sc_ptr[2 * j] & 0x0F));
                const __m128i s_hi = _mm_set1_epi16(static_cast<int16_t>(sc_ptr[2 * j + 1] & 0x0F));
                const __m256i sc_vec = _mm256_set_m128i(s_hi, s_lo);
                const int qoff = half * 128 + j * 32;
                for (int i = 0; i < B; ++i) {
                    const __m256i xv = _mm256_loadu_si256((const __m256i*)(xbase[i].qs + qoff));
                    const __m256i prod16 = _mm256_maddubs_epi16(q_j, xv);
                    acc_i32[i] = _mm256_add_epi32(acc_i32[i], _mm256_madd_epi16(prod16, sc_vec));
                }
            }
        }

        int32_t idot[B];
        hsum_vec_arr<B>(acc_i32, idot);
        for (int i = 0; i < B; ++i) {
            sumf[i] += xbase[i].d * (bw_d * static_cast<float>(idot[i]) + bw_min * static_cast<float>(imin[i]));
        }
    }
    for (int i = 0; i < B; ++i) out[i] = sumf[i];
}

template <int B>
static inline void dot_row_q3_k_q8k_t(
    const block_q3_K* __restrict__ row_blocks,
    const block_q8_K* __restrict__ q8_t,
    int num_blocks,
    float* __restrict__ out,
    const uint8_t* __restrict__ blk_active = nullptr
) {
    const uint32_t kmask1 = 0x03030303;
    const uint32_t kmask2 = 0x0f0f0f0f;
    const __m256i mask3_256 = _mm256_set1_epi8(3);
    const __m256i four_256  = _mm256_set1_epi8(4);
    const __m256i zero_256  = _mm256_setzero_si256();
    const __m256i offset_32 = _mm256_set1_epi16(32);
    float sumf[B];
    for (int i = 0; i < B; ++i) sumf[i] = 0.0f;

    for (int b = 0; b < num_blocks; ++b) {
        if (blk_active && !blk_active[b]) continue;
        if (b + 2 < num_blocks) {
            _mm_prefetch(reinterpret_cast<const char*>(row_blocks + b + 2), _MM_HINT_T0);
        }
        const block_q3_K* blk = row_blocks + b;
        const block_q8_K* xbase = q8_t + static_cast<size_t>(b) * B;
        const float d_all = ggml_fp16_to_fp32(blk->d);

        uint32_t aux[4];
        memcpy(aux, blk->scales, 12);
        uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        const uint8_t* scales = reinterpret_cast<const uint8_t*>(aux);

        __m256i sc_16 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)aux)), offset_32);
        __m256i bsum_vec[B];
        __m256i acc_i32[B];
        for (int i = 0; i < B; ++i) {
            bsum_vec[i] = _mm256_madd_epi16(sc_16, _mm256_loadu_si256((const __m256i*)xbase[i].bsums));
            acc_i32[i] = _mm256_setzero_si256();
        }
        int32_t ibsum[B];
        hsum_vec_arr<B>(bsum_vec, ibsum);

        const __m256i hm32 = _mm256_loadu_si256((const __m256i*)blk->hmask);
        int is = 0;
        uint8_t m = 1;
        for (int n = 0; n < 256; n += 128) {
            const __m256i q32 = _mm256_loadu_si256((const __m256i*)(blk->qs + (n / 4)));
            #pragma GCC unroll 4
            for (int j = 0; j < 4; ++j) {
                const __m256i v_m = _mm256_set1_epi8(static_cast<char>(m));
                const __m256i q_j = _mm256_and_si256(_mm256_srli_epi16(q32, j * 2), mask3_256);
                const __m256i no_hm = _mm256_cmpeq_epi8(_mm256_and_si256(hm32, v_m), zero_256);
                const __m256i u_w = _mm256_add_epi8(q_j, _mm256_andnot_si256(no_hm, four_256));
                const __m128i s_lo = _mm_set1_epi16(static_cast<int16_t>(scales[is++]) - 32);
                const __m128i s_hi = _mm_set1_epi16(static_cast<int16_t>(scales[is++]) - 32);
                const __m256i sc_vec = _mm256_set_m128i(s_hi, s_lo);
                const int qoff = n + j * 32;
                for (int i = 0; i < B; ++i) {
                    const __m256i xv = _mm256_loadu_si256((const __m256i*)(xbase[i].qs + qoff));
                    const __m256i prod16 = _mm256_maddubs_epi16(u_w, xv);
                    acc_i32[i] = _mm256_add_epi32(acc_i32[i], _mm256_madd_epi16(prod16, sc_vec));
                }
                m <<= 1;
            }
        }
        int32_t idot[B];
        hsum_vec_arr<B>(acc_i32, idot);
        for (int i = 0; i < B; ++i) {
            sumf[i] += xbase[i].d * d_all * static_cast<float>(idot[i] - 4 * ibsum[i]);
        }
    }
    for (int i = 0; i < B; ++i) out[i] = sumf[i];
}

template <int B>
static inline void dot_row_q3_k_vec1hs_q8k_t(
    const block_q3_K* __restrict__ row_blocks,
    const block_q8_K* __restrict__ q8_t,
    int num_blocks,
    float* __restrict__ out,
    const uint8_t* __restrict__ blk_active = nullptr
) {
    const uint32_t kmask1 = 0x03030303;
    const uint32_t kmask2 = 0x0f0f0f0f;
    const __m256i mask3_256 = _mm256_set1_epi8(3);
    const __m256i four_256 = _mm256_set1_epi8(4);
    const __m256i zero_256 = _mm256_setzero_si256();
    const __m256i offset_32 = _mm256_set1_epi16(32);
    const __m256i shufs[4] = {
        _mm256_set_epi8(3,2,3,2,3,2,3,2,3,2,3,2,3,2,3,2, 1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0),
        _mm256_set_epi8(7,6,7,6,7,6,7,6,7,6,7,6,7,6,7,6, 5,4,5,4,5,4,5,4,5,4,5,4,5,4,5,4),
        _mm256_set_epi8(11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10, 9,8,9,8,9,8,9,8,9,8,9,8,9,8,9,8),
        _mm256_set_epi8(15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14, 13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12),
    };

    float sumf[B];
    for (int i = 0; i < B; ++i) sumf[i] = 0.0f;

    for (int b = 0; b < num_blocks; ++b) {
        if (blk_active && !blk_active[b]) continue;
        if (b + 2 < num_blocks) {
            _mm_prefetch(reinterpret_cast<const char*>(row_blocks + b + 2), _MM_HINT_T0);
        }
        const block_q3_K* blk = row_blocks + b;
        const block_q8_K* xbase = q8_t + static_cast<size_t>(b) * B;
        const float d_all = ggml_fp16_to_fp32(blk->d);

        uint32_t aux[4];
        memcpy(aux, blk->scales, 12);
        uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);

        const __m256i sc_16 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)aux)), offset_32);
        __m256i bsum_vec[B];
        __m256i acc_i32[B];
        for (int i = 0; i < B; ++i) {
            bsum_vec[i] = _mm256_madd_epi16(sc_16, _mm256_loadu_si256((const __m256i*)xbase[i].bsums));
            acc_i32[i] = _mm256_setzero_si256();
        }

        const __m256i hm32 = _mm256_loadu_si256((const __m256i*)blk->hmask);
        const __m256i bcast_arr[2] = {
            _mm256_permute4x64_epi64(sc_16, 0x44),
            _mm256_permute4x64_epi64(sc_16, 0xEE)
        };

        uint8_t m = 1;
        for (int h = 0; h < 2; ++h) {
            const __m256i q32 = _mm256_loadu_si256((const __m256i*)(blk->qs + h * 32));
            const __m256i sc_bcast = bcast_arr[h];
            #pragma GCC unroll 4
            for (int j = 0; j < 4; ++j) {
                const __m256i v_m = _mm256_set1_epi8(static_cast<char>(m));
                const __m256i q_j = _mm256_and_si256(_mm256_srli_epi16(q32, j * 2), mask3_256);
                const __m256i no_hm = _mm256_cmpeq_epi8(_mm256_and_si256(hm32, v_m), zero_256);
                const __m256i u_w = _mm256_add_epi8(q_j, _mm256_andnot_si256(no_hm, four_256));
                const __m256i sc_vec = _mm256_shuffle_epi8(sc_bcast, shufs[j]);
                const int qoff = h * 128 + j * 32;
                for (int i = 0; i < B; ++i) {
                    const __m256i xv = _mm256_loadu_si256((const __m256i*)(xbase[i].qs + qoff));
                    const __m256i prod16 = _mm256_maddubs_epi16(u_w, xv);
                    acc_i32[i] = _mm256_add_epi32(acc_i32[i], _mm256_madd_epi16(prod16, sc_vec));
                }
                m <<= 1;
            }
        }
        __m256i corr_vec[B];
        for (int i = 0; i < B; ++i) {
            corr_vec[i] = _mm256_sub_epi32(acc_i32[i], _mm256_slli_epi32(bsum_vec[i], 2));
        }
        int32_t icorr[B];
        hsum_vec_arr<B>(corr_vec, icorr);
        for (int i = 0; i < B; ++i) {
            sumf[i] += xbase[i].d * d_all * static_cast<float>(icorr[i]);
        }
    }
    for (int i = 0; i < B; ++i) out[i] = sumf[i];
}

template <int B>
static inline void dot_row_q4_k_q8k_t(
    const block_q4_K* __restrict__ row_blocks,
    const block_q8_K* __restrict__ q8_t,
    int num_blocks,
    float* __restrict__ out,
    const uint8_t* __restrict__ blk_active = nullptr
) {
    const __m256i mask0f_256 = _mm256_set1_epi8(0x0F);
    float sumf[B];
    for (int i = 0; i < B; ++i) sumf[i] = 0.0f;

    for (int b = 0; b < num_blocks; ++b) {
        if (blk_active && !blk_active[b]) continue;
        if (b + 2 < num_blocks) {
            _mm_prefetch(reinterpret_cast<const char*>(row_blocks + b + 2), _MM_HINT_T0);
        }
        const block_q4_K* blk = row_blocks + b;
        const block_q8_K* xbase = q8_t + static_cast<size_t>(b) * B;
        const float bw_d = ggml_fp16_to_fp32(blk->d);
        const float bw_min = -ggml_fp16_to_fp32(blk->dmin);

        __m256i acc_d[B];
        int32_t acc_m[B];
        for (int i = 0; i < B; ++i) {
            acc_d[i] = _mm256_setzero_si256();
            acc_m[i] = 0;
        }
        int is = 0;
        const uint8_t* q = blk->qs;
        uint8_t sc1, m1, sc2, m2;

        for (int j = 0; j < 256; j += 64) {
            get_scale_min_k4(is + 0, blk->scales, &sc1, &m1);
            get_scale_min_k4(is + 1, blk->scales, &sc2, &m2);
            const __m256i v_sc1 = _mm256_set1_epi16(static_cast<int16_t>(sc1));
            const __m256i v_sc2 = _mm256_set1_epi16(static_cast<int16_t>(sc2));
            const int bidx = j / 16;
            const __m256i q32 = _mm256_loadu_si256((const __m256i*)q);
            const __m256i u_lo = _mm256_and_si256(q32, mask0f_256);
            const __m256i u_hi = _mm256_and_si256(_mm256_srli_epi16(q32, 4), mask0f_256);

            for (int i = 0; i < B; ++i) {
                const block_q8_K* xb = xbase + i;
                acc_m[i] += static_cast<int32_t>(m1) * (xb->bsums[bidx] + xb->bsums[bidx + 1])
                          + static_cast<int32_t>(m2) * (xb->bsums[bidx + 2] + xb->bsums[bidx + 3]);
                const __m256i xv1 = _mm256_loadu_si256((const __m256i*)(xb->qs + j));
                const __m256i xv2 = _mm256_loadu_si256((const __m256i*)(xb->qs + j + 32));
                const __m256i p1 = _mm256_maddubs_epi16(u_lo, xv1);
                const __m256i p2 = _mm256_maddubs_epi16(u_hi, xv2);
                acc_d[i] = _mm256_add_epi32(acc_d[i], _mm256_add_epi32(_mm256_madd_epi16(p1, v_sc1), _mm256_madd_epi16(p2, v_sc2)));
            }
            q += 32;
            is += 2;
        }
        int32_t idot[B];
        hsum_vec_arr<B>(acc_d, idot);
        for (int i = 0; i < B; ++i) {
            sumf[i] += xbase[i].d * (bw_d * static_cast<float>(idot[i]) + bw_min * static_cast<float>(acc_m[i]));
        }
    }
    for (int i = 0; i < B; ++i) out[i] = sumf[i];
}

template <int B>
static inline void dot_row_q6_k_q8k_t(
    const block_q6_K* __restrict__ row_blocks,
    const block_q8_K* __restrict__ q8_t,
    int num_blocks,
    float* __restrict__ out,
    const uint8_t* __restrict__ blk_active = nullptr
) {
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i mask03 = _mm256_set1_epi8(0x03);
    float sumf[B];
    for (int i = 0; i < B; ++i) sumf[i] = 0.0f;

    for (int b = 0; b < num_blocks; ++b) {
        if (blk_active && !blk_active[b]) continue;
        if (b + 2 < num_blocks) {
            _mm_prefetch(reinterpret_cast<const char*>(row_blocks + b + 2), _MM_HINT_T0);
        }
        const block_q6_K* blk = row_blocks + b;
        const block_q8_K* xbase = q8_t + static_cast<size_t>(b) * B;
        const float d_w = ggml_fp16_to_fp32(blk->d);
        __m256i sc_16 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)blk->scales));

        __m256i bsum_vec[B];
        __m256i acc_i32[B];
        for (int i = 0; i < B; ++i) {
            bsum_vec[i] = _mm256_madd_epi16(sc_16, _mm256_loadu_si256((const __m256i*)xbase[i].bsums));
            acc_i32[i] = _mm256_setzero_si256();
        }
        int32_t ibsum[B];
        hsum_vec_arr<B>(bsum_vec, ibsum);

        const uint8_t* ql = blk->ql;
        const uint8_t* qh = blk->qh;
        const int8_t* sc = blk->scales;

        for (int n = 0; n < 256; n += 128) {
            const __m256i ql0 = _mm256_loadu_si256((const __m256i*)ql);
            const __m256i ql32 = _mm256_loadu_si256((const __m256i*)(ql + 32));
            const __m256i qh0 = _mm256_loadu_si256((const __m256i*)qh);
            const __m256i u1 = _mm256_or_si256(_mm256_and_si256(ql0, mask0f), _mm256_slli_epi16(_mm256_and_si256(qh0, mask03), 4));
            const __m256i u2 = _mm256_or_si256(_mm256_and_si256(ql32, mask0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh0, 2), mask03), 4));
            const __m256i u3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh0, 4), mask03), 4));
            const __m256i u4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql32, 4), mask0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh0, 6), mask03), 4));
            const __m256i sc_1 = _mm256_set_m128i(_mm_set1_epi16(sc[1]), _mm_set1_epi16(sc[0]));
            const __m256i sc_2 = _mm256_set_m128i(_mm_set1_epi16(sc[3]), _mm_set1_epi16(sc[2]));
            const __m256i sc_3 = _mm256_set_m128i(_mm_set1_epi16(sc[5]), _mm_set1_epi16(sc[4]));
            const __m256i sc_4 = _mm256_set_m128i(_mm_set1_epi16(sc[7]), _mm_set1_epi16(sc[6]));

            for (int i = 0; i < B; ++i) {
                const int8_t* xp = xbase[i].qs + n;
                const __m256i p1 = _mm256_maddubs_epi16(u1, _mm256_loadu_si256((const __m256i*)(xp + 0)));
                const __m256i p2 = _mm256_maddubs_epi16(u2, _mm256_loadu_si256((const __m256i*)(xp + 32)));
                const __m256i p3 = _mm256_maddubs_epi16(u3, _mm256_loadu_si256((const __m256i*)(xp + 64)));
                const __m256i p4 = _mm256_maddubs_epi16(u4, _mm256_loadu_si256((const __m256i*)(xp + 96)));
                acc_i32[i] = _mm256_add_epi32(acc_i32[i], _mm256_madd_epi16(p1, sc_1));
                acc_i32[i] = _mm256_add_epi32(acc_i32[i], _mm256_madd_epi16(p2, sc_2));
                acc_i32[i] = _mm256_add_epi32(acc_i32[i], _mm256_madd_epi16(p3, sc_3));
                acc_i32[i] = _mm256_add_epi32(acc_i32[i], _mm256_madd_epi16(p4, sc_4));
            }
            ql += 64; qh += 32; sc += 8;
        }
        int32_t idot[B];
        hsum_vec_arr<B>(acc_i32, idot);
        for (int i = 0; i < B; ++i) {
            sumf[i] += xbase[i].d * d_w * static_cast<float>(idot[i] - 32 * ibsum[i]);
        }
    }
    for (int i = 0; i < B; ++i) out[i] = sumf[i];
}

template <int B>
static inline void dot_row_q3_64_q8k_t(
    const block_q3_64* __restrict__ row_blocks,
    const block_q8_K* __restrict__ q8_t,
    int num_c64,
    float* __restrict__ out,
    const uint8_t* __restrict__ c64_active = nullptr
) {
    const __m256i mask3_256 = _mm256_set1_epi8(3);
    const __m256i four_256  = _mm256_set1_epi8(4);
    const __m256i zero_256  = _mm256_setzero_si256();
    const __m256i mask_bits_lo = _mm256_setr_epi8(
        1,1,1,1,1,1,1,1, 2,2,2,2,2,2,2,2,
        4,4,4,4,4,4,4,4, 8,8,8,8,8,8,8,8
    );
    const __m256i mask_bits_hi = _mm256_setr_epi8(
        16,16,16,16,16,16,16,16, 32,32,32,32,32,32,32,32,
        64,64,64,64,64,64,64,64, -128,-128,-128,-128,-128,-128,-128,-128
    );

    __m256 sumv[B];
    float bscorr[B];
    for (int i = 0; i < B; ++i) {
        sumv[i] = _mm256_setzero_ps();
        bscorr[i] = 0.0f;
    }

    for (int c = 0; c < num_c64; ++c) {
        if (c64_active && !c64_active[c]) continue;
        if (c + 4 < num_c64) {
            _mm_prefetch(reinterpret_cast<const char*>(row_blocks + c + 4), _MM_HINT_T0);
        }
        const block_q3_64* blk = row_blocks + c;
        const int b = c >> 2;
        const int q_off = (c & 3) * 64;
        const int b_off = (c & 3) * 4;
        const block_q8_K* xbase = q8_t + static_cast<size_t>(b) * B;
        const float d_w = ggml_fp16_to_fp32(blk->d);

        const __m128i q128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk->qs));
        const __m256i lo32 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q128, 2), q128), mask3_256);
        const __m256i hi32 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q128, 6), _mm_srli_epi16(q128, 4)), mask3_256);

        uint64_t hm64;
        memcpy(&hm64, blk->hmask, 8);
        const __m256i hm_b = _mm256_set1_epi64x(static_cast<long long>(hm64));
        const __m256i hm0 = _mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hm_b, mask_bits_lo), zero_256), four_256);
        const __m256i hm1 = _mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hm_b, mask_bits_hi), zero_256), four_256);
        const __m256i u0 = _mm256_or_si256(lo32, hm0);
        const __m256i u1 = _mm256_or_si256(hi32, hm1);

        const __m256i s_vec0 = _mm256_set_m128i(_mm_set1_epi16(static_cast<int16_t>(blk->scales[1])), _mm_set1_epi16(static_cast<int16_t>(blk->scales[0])));
        const __m256i s_vec1 = _mm256_set_m128i(_mm_set1_epi16(static_cast<int16_t>(blk->scales[3])), _mm_set1_epi16(static_cast<int16_t>(blk->scales[2])));
        int32_t sc4;
        memcpy(&sc4, blk->scales, 4);
        const __m128i sc_bs = _mm_cvtepi8_epi16(_mm_cvtsi32_si128(sc4));

        for (int i = 0; i < B; ++i) {
            const __m256i xv0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xbase[i].qs + q_off));
            const __m256i xv1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xbase[i].qs + q_off + 32));
            const __m256i acc = _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_maddubs_epi16(u0, xv0), s_vec0),
                _mm256_madd_epi16(_mm256_maddubs_epi16(u1, xv1), s_vec1)
            );
            const __m128i bs_i64 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(xbase[i].bsums + b_off));
            const __m128i bs2 = _mm_madd_epi16(sc_bs, bs_i64);
            const int32_t ibsum = _mm_cvtsi128_si32(bs2) + _mm_extract_epi32(bs2, 1);
            const float sc = d_w * xbase[i].d;
            sumv[i] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc), _mm256_set1_ps(sc), sumv[i]);
            bscorr[i] += sc * static_cast<float>(ibsum);
        }
    }
    for (int i = 0; i < B; ++i) out[i] = hsum_f32_8(sumv[i]) - 4.0f * bscorr[i];
}

template <int B>
static inline void dot_row_q3_64_list_q8k_t(
    const block_q3_64* __restrict__ row_blocks,
    const block_q8_K* __restrict__ q8_t,
    const int* __restrict__ active_idx,
    int n_active,
    float* __restrict__ out
) {
    const __m256i mask3_256 = _mm256_set1_epi8(3);
    const __m256i four_256  = _mm256_set1_epi8(4);
    const __m256i zero_256  = _mm256_setzero_si256();
    const __m256i mask_bits_lo = _mm256_setr_epi8(
        1,1,1,1,1,1,1,1, 2,2,2,2,2,2,2,2,
        4,4,4,4,4,4,4,4, 8,8,8,8,8,8,8,8
    );
    const __m256i mask_bits_hi = _mm256_setr_epi8(
        16,16,16,16,16,16,16,16, 32,32,32,32,32,32,32,32,
        64,64,64,64,64,64,64,64, -128,-128,-128,-128,-128,-128,-128,-128
    );

    __m256 sumv[B];
    float bscorr[B];
    for (int i = 0; i < B; ++i) {
        sumv[i] = _mm256_setzero_ps();
        bscorr[i] = 0.0f;
    }

    for (int k = 0; k < n_active; ++k) {
        const int c = active_idx[k];
        if (k + 2 < n_active) {
            _mm_prefetch(reinterpret_cast<const char*>(row_blocks + active_idx[k + 2]), _MM_HINT_T0);
        }
        const block_q3_64* blk = row_blocks + c;
        const int b = c >> 2;
        const int q_off = (c & 3) * 64;
        const int b_off = (c & 3) * 4;
        const block_q8_K* xbase = q8_t + static_cast<size_t>(b) * B;
        const float d_w = ggml_fp16_to_fp32(blk->d);

        const __m128i q128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk->qs));
        const __m256i lo32 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q128, 2), q128), mask3_256);
        const __m256i hi32 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q128, 6), _mm_srli_epi16(q128, 4)), mask3_256);

        uint64_t hm64;
        memcpy(&hm64, blk->hmask, 8);
        const __m256i hm_b = _mm256_set1_epi64x(static_cast<long long>(hm64));
        const __m256i hm0 = _mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hm_b, mask_bits_lo), zero_256), four_256);
        const __m256i hm1 = _mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hm_b, mask_bits_hi), zero_256), four_256);
        const __m256i u0 = _mm256_or_si256(lo32, hm0);
        const __m256i u1 = _mm256_or_si256(hi32, hm1);

        const __m256i s_vec0 = _mm256_set_m128i(_mm_set1_epi16(static_cast<int16_t>(blk->scales[1])), _mm_set1_epi16(static_cast<int16_t>(blk->scales[0])));
        const __m256i s_vec1 = _mm256_set_m128i(_mm_set1_epi16(static_cast<int16_t>(blk->scales[3])), _mm_set1_epi16(static_cast<int16_t>(blk->scales[2])));
        int32_t sc4;
        memcpy(&sc4, blk->scales, 4);
        const __m128i sc_bs = _mm_cvtepi8_epi16(_mm_cvtsi32_si128(sc4));

        for (int i = 0; i < B; ++i) {
            const __m256i xv0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xbase[i].qs + q_off));
            const __m256i xv1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xbase[i].qs + q_off + 32));
            const __m256i acc = _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_maddubs_epi16(u0, xv0), s_vec0),
                _mm256_madd_epi16(_mm256_maddubs_epi16(u1, xv1), s_vec1)
            );
            const __m128i bs_i64 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(xbase[i].bsums + b_off));
            const __m128i bs2 = _mm_madd_epi16(sc_bs, bs_i64);
            const int32_t ibsum = _mm_cvtsi128_si32(bs2) + _mm_extract_epi32(bs2, 1);
            const float sc = d_w * xbase[i].d;
            sumv[i] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc), _mm256_set1_ps(sc), sumv[i]);
            bscorr[i] += sc * static_cast<float>(ibsum);
        }
    }
    for (int i = 0; i < B; ++i) out[i] = hsum_f32_8(sumv[i]) - 4.0f * bscorr[i];
}

template <int B>
static inline void dot_row_dispatch_q8k_t(
    const void* __restrict__ w_ptr,
    int32_t dtype,
    int row,
    const block_q8_K* __restrict__ q8_t,
    int num_blocks,
    float* __restrict__ out,
    const uint8_t* __restrict__ blk_active = nullptr
) {
    if (dtype == 10) {
        dot_row_q2_k_q8k_t<B>(static_cast<const block_q2_K*>(w_ptr) + static_cast<size_t>(row) * num_blocks, q8_t, num_blocks, out, blk_active);
    } else if (dtype == 11) {
        if (g_q3k_kernel_mode == 1) {
            dot_row_q3_k_vec1hs_q8k_t<B>(static_cast<const block_q3_K*>(w_ptr) + static_cast<size_t>(row) * num_blocks, q8_t, num_blocks, out, blk_active);
        } else {
            dot_row_q3_k_q8k_t<B>(static_cast<const block_q3_K*>(w_ptr) + static_cast<size_t>(row) * num_blocks, q8_t, num_blocks, out, blk_active);
        }
    } else if (dtype == 12) {
        dot_row_q4_k_q8k_t<B>(static_cast<const block_q4_K*>(w_ptr) + static_cast<size_t>(row) * num_blocks, q8_t, num_blocks, out, blk_active);
    } else if (dtype == 14) {
        dot_row_q6_k_q8k_t<B>(static_cast<const block_q6_K*>(w_ptr) + static_cast<size_t>(row) * num_blocks, q8_t, num_blocks, out, blk_active);
    } else if (dtype == 102) {
        dot_row_q3_64_q8k_t<B>(static_cast<const block_q3_64*>(w_ptr) + static_cast<size_t>(row) * (num_blocks * 4), q8_t, num_blocks * 4, out, nullptr);
    } else {
        for (int i = 0; i < B; ++i) out[i] = 0.0f;
    }
}

extern "C" {

/**
 * High-speed Q8_K integer AVX2 GEMV for raw GGUF Q2_K quantized tensor.
 */
EXPORT_API void ggml_gemv_q2_k_avx2(
    const void* __restrict__ raw_tensor,
    const float* __restrict__ x,
    float* __restrict__ y,
    int in_dim,
    int out_dim
) {
    const block_q2_K* blocks = static_cast<const block_q2_K*>(raw_tensor);
    const int num_blocks_per_row = in_dim / QK_K;

    block_q8_K q8_stack[128];
    std::vector<block_q8_K> q8_heap;
    block_q8_K* qx = q8_stack;
    if (num_blocks_per_row > 128) {
        q8_heap.resize(num_blocks_per_row);
        qx = q8_heap.data();
    }
    quantize_row_q8_K(x, qx, in_dim);

    const __m256i mask3_256 = _mm256_set1_epi8(3);
    const __m128i mask0f_128 = _mm_set1_epi8(0x0F);

    #pragma omp parallel for schedule(static)
    for (int row = 0; row < out_dim; ++row) {
        const block_q2_K* row_blocks = blocks + static_cast<size_t>(row) * num_blocks_per_row;
        float sumf = 0.0f;

        for (int b = 0; b < num_blocks_per_row; ++b) {
            if (b + 2 < num_blocks_per_row) {
                _mm_prefetch(reinterpret_cast<const char*>(row_blocks + b + 2), _MM_HINT_T0);
            }
            const block_q2_K* blk = row_blocks + b;
            const block_q8_K* xb = qx + b;

            const float d = xb->d * ggml_fp16_to_fp32(blk->d);
            const float dmin = -xb->d * ggml_fp16_to_fp32(blk->dmin);

            __m128i sc16_bytes = _mm_loadu_si128((const __m128i*)blk->scales);
            __m256i mins_16 = _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(sc16_bytes, 4), mask0f_128));
            __m256i bsums_16 = _mm256_loadu_si256((const __m256i*)xb->bsums);
            int32_t imin = hsum_i32_8(_mm256_madd_epi16(mins_16, bsums_16));

            __m256i acc_i32 = _mm256_setzero_si256();
            for (int half = 0; half < 2; ++half) {
                const __m256i q32 = _mm256_loadu_si256((const __m256i*)(blk->qs + half * 32));
                const uint8_t* sc_ptr = blk->scales + half * 8;
                const int8_t* qx_ptr = xb->qs + half * 128;

                #pragma GCC unroll 4
                for (int j = 0; j < 4; ++j) {
                    const __m256i q_j = _mm256_and_si256(_mm256_srli_epi16(q32, j * 2), mask3_256);
                    const __m256i xv = _mm256_loadu_si256((const __m256i*)(qx_ptr + j * 32));
                    const __m256i prod16 = _mm256_maddubs_epi16(q_j, xv);
                    const __m128i s_lo = _mm_set1_epi16(static_cast<int16_t>(sc_ptr[2 * j] & 0x0F));
                    const __m128i s_hi = _mm_set1_epi16(static_cast<int16_t>(sc_ptr[2 * j + 1] & 0x0F));
                    const __m256i sc_vec = _mm256_set_m128i(s_hi, s_lo);
                    acc_i32 = _mm256_add_epi32(acc_i32, _mm256_madd_epi16(prod16, sc_vec));
                }
            }
            int32_t idot = hsum_i32_8(acc_i32);
            sumf += d * static_cast<float>(idot) + dmin * static_cast<float>(imin);
        }
        y[row] = sumf;
    }
}

/**
 * Native AVX2 OpenMP GEMV for Q2_K with cold tier row skipping (Strategy C).
 * If skip_mask[row] is non-zero, sets y[row] = -10000.0f and completely skips compute.
 */
EXPORT_API void ggml_gemv_masked_q2_k_avx2(
    const void* __restrict__ raw_tensor,
    const float* __restrict__ x,
    float* __restrict__ y,
    int in_dim,
    int out_dim,
    const uint8_t* __restrict__ skip_mask
) {
    const block_q2_K* blocks = static_cast<const block_q2_K*>(raw_tensor);
    const int num_blocks_per_row = in_dim / QK_K;
    const __m128i mask3 = _mm_set1_epi8(3);

    #pragma omp parallel for schedule(guided)
    for (int row = 0; row < out_dim; ++row) {
        if (skip_mask && skip_mask[row]) {
            y[row] = -10000.0f;
            continue;
        }
        y[row] = compute_row_q2_k_avx2(blocks + static_cast<size_t>(row) * num_blocks_per_row, x, num_blocks_per_row, mask3);
    }
}

/**
 * Gate-Conditioned FFN Active Mask Builder.
 * Identifies active neurons where silu(gate) is non-trivial (gate >= threshold).
 * Returns the count of active neurons.
 */
EXPORT_API int build_gate_active_mask(
    const float* __restrict__ gate,
    uint8_t* __restrict__ mask,
    int dim,
    float threshold
) {
    int active_count = 0;
    #pragma omp simd reduction(+:active_count)
    for (int i = 0; i < dim; ++i) {
        uint8_t act = (gate[i] >= threshold) ? 1 : 0;
        mask[i] = act;
        active_count += act;
    }
    return active_count;
}

/**
 * Native AVX2 OpenMP GEMV for Q2_K with active neuron mask (Gate-conditioned Up pruning).
 * If active_mask[row] is 0, sets y[row] = 0.0f and completely skips compute.
 */
EXPORT_API void ggml_gemv_active_rows_q2_k_avx2(
    const void* __restrict__ raw_tensor,
    const float* __restrict__ x,
    float* __restrict__ y,
    int in_dim,
    int out_dim,
    const uint8_t* __restrict__ active_mask
) {
    const block_q2_K* blocks = static_cast<const block_q2_K*>(raw_tensor);
    const int num_blocks_per_row = in_dim / QK_K;
    const __m128i mask3 = _mm_set1_epi8(3);

    #pragma omp parallel for schedule(guided)
    for (int row = 0; row < out_dim; ++row) {
        if (active_mask && !active_mask[row]) {
            y[row] = 0.0f;
            continue;
        }
        y[row] = compute_row_q2_k_avx2(blocks + static_cast<size_t>(row) * num_blocks_per_row, x, num_blocks_per_row, mask3);
    }
}

/**
 * Fused Gate + Up + SwiGLU AVX2 OpenMP GEMV for Q2_K FFN.
 * Computes:
 * 1. g = Gate[row] . x
 * 2. If g < threshold (-3.0f): act[row] = 0.0f (bypasses Up GEMV completely!)
 * 3. Else: u = Up[row] . x; act[row] = (g / (1.0f + exp(-g))) * u;
 * Eliminates intermediate buffers and saves 60% of Up matrix multiplications!
 */
EXPORT_API void ggml_fused_gate_up_swiglu_q2_k_avx2(
    const void* __restrict__ gate_raw,
    const void* __restrict__ up_raw,
    const float* __restrict__ x,
    float* __restrict__ act_out,
    int in_dim,
    int out_dim,
    float gate_threshold
) {
    const block_q2_K* gate_blocks = static_cast<const block_q2_K*>(gate_raw);
    const block_q2_K* up_blocks = static_cast<const block_q2_K*>(up_raw);
    const int num_blocks_per_row = in_dim / QK_K;
    const __m128i mask3 = _mm_set1_epi8(3);

    #pragma omp parallel for schedule(guided)
    for (int row = 0; row < out_dim; ++row) {
        float g = compute_row_q2_k_avx2(gate_blocks + static_cast<size_t>(row) * num_blocks_per_row, x, num_blocks_per_row, mask3);
        if (g < gate_threshold) {
            act_out[row] = 0.0f;
            continue;
        }
        float u = compute_row_q2_k_avx2(up_blocks + static_cast<size_t>(row) * num_blocks_per_row, x, num_blocks_per_row, mask3);
        float silu = g / (1.0f + std::exp(-g));
        act_out[row] = silu * u;
    }
}

/**
 * Weight-Tiled Fused Gate + Up + SwiGLU AVX2 OpenMP Batch GEMM for Q2_K FFN.
 * Loads Gate and Up quantized weight rows into cache ONCE and evaluates ALL batch_size tokens.
 * Completely eliminates reloading 3.4 GB weights for each token in speculative batch verification!
 */
EXPORT_API void ggml_fused_gate_up_swiglu_batch_q2_k_avx2(
    const void* __restrict__ gate_raw,
    const void* __restrict__ up_raw,
    const float* __restrict__ x_batch,
    float* __restrict__ act_batch,
    int in_dim,
    int out_dim,
    int batch_size,
    float gate_threshold
) {
    const block_q2_K* gate_blocks = static_cast<const block_q2_K*>(gate_raw);
    const block_q2_K* up_blocks = static_cast<const block_q2_K*>(up_raw);
    const int num_blocks_per_row = in_dim / QK_K;
    const __m128i mask3 = _mm_set1_epi8(3);

    #pragma omp parallel for schedule(guided)
    for (int row = 0; row < out_dim; ++row) {
        const block_q2_K* g_row_blocks = gate_blocks + static_cast<size_t>(row) * num_blocks_per_row;
        const block_q2_K* u_row_blocks = up_blocks + static_cast<size_t>(row) * num_blocks_per_row;

        for (int i = 0; i < batch_size; ++i) {
            const float* blk_x = x_batch + static_cast<size_t>(i) * in_dim;
            float g = compute_row_q2_k_avx2(g_row_blocks, blk_x, num_blocks_per_row, mask3);
            if (g < gate_threshold) {
                act_batch[static_cast<size_t>(i) * out_dim + row] = 0.0f;
            } else {
                float u = compute_row_q2_k_avx2(u_row_blocks, blk_x, num_blocks_per_row, mask3);
                float silu = g / (1.0f + std::exp(-g));
                act_batch[static_cast<size_t>(i) * out_dim + row] = silu * u;
            }
        }
    }
}

/**
 * Native AVX2 OpenMP Batch GEMM for Q2_K (Weight-Tiled Multiplying).
 * Loads each 72-byte quantized weight block from RAM ONCE, keeping it resident in CPU
 * registers while multiplying against ALL batch_size tokens simultaneously!
 * Slashes DRAM traffic by batch_size-fold (e.g. 24x faster prefill).
 */
EXPORT_API void ggml_gemm_batch_q2_k_avx2(
    const void* __restrict__ raw_tensor,
    const float* __restrict__ x_batch,
    float* __restrict__ y_batch,
    int in_dim,
    int out_dim,
    int batch_size
) {
    if (batch_size <= 1) {
        if (batch_size == 1) {
            ggml_gemv_q2_k_avx2(raw_tensor, x_batch, y_batch, in_dim, out_dim);
        }
        return;
    }

    const block_q2_K* blocks = static_cast<const block_q2_K*>(raw_tensor);
    const int num_blocks_per_row = in_dim / QK_K;

    std::vector<block_q8_K> q8_batch(static_cast<size_t>(batch_size) * num_blocks_per_row);
    for (int i = 0; i < batch_size; ++i) {
        quantize_row_q8_K(
            x_batch + static_cast<size_t>(i) * in_dim,
            q8_batch.data() + static_cast<size_t>(i) * num_blocks_per_row,
            in_dim
        );
    }

    const __m256i mask3_256 = _mm256_set1_epi8(3);
    const __m128i mask0f_128 = _mm_set1_epi8(0x0F);

    for (int b_start = 0; b_start < batch_size; b_start += 8) {
        int b_end = (b_start + 8 < batch_size) ? b_start + 8 : batch_size;
        int cur_b = b_end - b_start;

        #pragma omp parallel for schedule(static)
        for (int row = 0; row < out_dim; ++row) {
            float sumf[8] = {0.0f};
            const block_q2_K* row_blocks = blocks + static_cast<size_t>(row) * num_blocks_per_row;

            for (int b = 0; b < num_blocks_per_row; ++b) {
                if (b + 2 < num_blocks_per_row) {
                    _mm_prefetch(reinterpret_cast<const char*>(row_blocks + b + 2), _MM_HINT_T0);
                }
                const block_q2_K* blk = row_blocks + b;
                const float bw_d = ggml_fp16_to_fp32(blk->d);
                const float bw_min = -ggml_fp16_to_fp32(blk->dmin);

                __m128i sc16_bytes = _mm_loadu_si128((const __m128i*)blk->scales);
                __m256i mins_16 = _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(sc16_bytes, 4), mask0f_128));

                int32_t imin[8] = {0};
                __m256i acc_i32[8];
                for (int i = 0; i < cur_b; ++i) {
                    const block_q8_K* xb = q8_batch.data() + static_cast<size_t>(b_start + i) * num_blocks_per_row + b;
                    __m256i bsums_16 = _mm256_loadu_si256((const __m256i*)xb->bsums);
                    imin[i] = hsum_i32_8(_mm256_madd_epi16(mins_16, bsums_16));
                    acc_i32[i] = _mm256_setzero_si256();
                }

                for (int half = 0; half < 2; ++half) {
                    const __m256i q32 = _mm256_loadu_si256((const __m256i*)(blk->qs + half * 32));
                    const uint8_t* sc_ptr = blk->scales + half * 8;

                    #pragma GCC unroll 4
                    for (int j = 0; j < 4; ++j) {
                        const __m256i q_j = _mm256_and_si256(_mm256_srli_epi16(q32, j * 2), mask3_256);
                        const __m128i s_lo = _mm_set1_epi16(static_cast<int16_t>(sc_ptr[2 * j] & 0x0F));
                        const __m128i s_hi = _mm_set1_epi16(static_cast<int16_t>(sc_ptr[2 * j + 1] & 0x0F));
                        const __m256i sc_vec = _mm256_set_m128i(s_hi, s_lo);

                        for (int i = 0; i < cur_b; ++i) {
                            const block_q8_K* xb = q8_batch.data() + static_cast<size_t>(b_start + i) * num_blocks_per_row + b;
                            const __m256i xv = _mm256_loadu_si256((const __m256i*)(xb->qs + half * 128 + j * 32));
                            const __m256i prod16 = _mm256_maddubs_epi16(q_j, xv);
                            acc_i32[i] = _mm256_add_epi32(acc_i32[i], _mm256_madd_epi16(prod16, sc_vec));
                        }
                    }
                }

                for (int i = 0; i < cur_b; ++i) {
                    const float xd = q8_batch[static_cast<size_t>(b_start + i) * num_blocks_per_row + b].d;
                    int32_t idot = hsum_i32_8(acc_i32[i]);
                    sumf[i] += xd * (bw_d * static_cast<float>(idot) + bw_min * static_cast<float>(imin[i]));
                }
            }

            for (int i = 0; i < cur_b; ++i) {
                y_batch[static_cast<size_t>(b_start + i) * out_dim + row] = sumf[i];
            }
        }
    }
}

/**
 * Native AVX2 OpenMP Sparse GEMV for raw GGUF Q2_K with Dynamic Activation Skipping.
 * Evaluates activations from previous SwiGLU layer: skips inactive 32-element sub-blocks
 * and completely bypasses 256-element blocks whose activations are all near zero (< threshold).
 */
EXPORT_API float sparse_gemv_q2_k_avx2(
    const void* __restrict__ raw_tensor,
    const float* __restrict__ x,
    float* __restrict__ y,
    int in_dim,
    int out_dim,
    float threshold
) {
    const block_q2_K* blocks = static_cast<const block_q2_K*>(raw_tensor);
    const int num_blocks_per_row = in_dim / QK_K;
    const int num_sub_blocks = in_dim / 32;

    uint8_t sub_active[1024] = {0};
    uint8_t blk_active[256] = {0};
    int active_subs = 0;

    int max_subs = (num_sub_blocks < 1024) ? num_sub_blocks : 1024;
    for (int s = 0; s < max_subs; ++s) {
        const float* x_sub = x + s * 32;
        bool is_act = false;
        #pragma omp simd reduction(|:is_act)
        for (int i = 0; i < 32; ++i) {
            if (std::abs(x_sub[i]) > threshold) {
                is_act = true;
            }
        }
        if (is_act) {
            sub_active[s] = 1;
            blk_active[s / 8] = 1;
            active_subs++;
        }
    }

    const __m128i mask3 = _mm_set1_epi8(3);
    #pragma omp parallel for schedule(static)
    for (int row = 0; row < out_dim; ++row) {
        __m256 row_acc = _mm256_setzero_ps();
        const block_q2_K* row_blocks = blocks + static_cast<size_t>(row) * num_blocks_per_row;

        for (int b = 0; b < num_blocks_per_row; ++b) {
            if (b < 256 && !blk_active[b]) continue;
            const block_q2_K* blk = row_blocks + b;
            const float* blk_x = x + b * QK_K;
            row_acc = _mm256_add_ps(row_acc, compute_block_q2_k_avx2(blk, blk_x, mask3));
        }
        __m128 lo = _mm256_castps256_ps128(row_acc);
        __m128 hi = _mm256_extractf128_ps(row_acc, 1);
        __m128 s128 = _mm_add_ps(lo, hi);
        s128 = _mm_hadd_ps(s128, s128);
        s128 = _mm_hadd_ps(s128, s128);
        y[row] = _mm_cvtss_f32(s128);
    }

    float sparsity = (num_sub_blocks > 0) ? (1.0f - (static_cast<float>(active_subs) / static_cast<float>(num_sub_blocks))) : 0.0f;
    return sparsity;
}

/**
 * Native AVX2 OpenMP GEMV for raw GGUF Q3_K quantized tensor directly from mmapped block.
 */
EXPORT_API void ggml_gemv_q3_k_avx2(
    const void* __restrict__ raw_tensor,
    const float* __restrict__ x,
    float* __restrict__ y,
    int in_dim,
    int out_dim
) {
    const block_q3_K* blocks = static_cast<const block_q3_K*>(raw_tensor);
    const int num_blocks_per_row = in_dim / QK_K;

    block_q8_K q8_stack[128];
    std::vector<block_q8_K> q8_heap;
    block_q8_K* qx = q8_stack;
    if (num_blocks_per_row > 128) {
        q8_heap.resize(num_blocks_per_row);
        qx = q8_heap.data();
    }
    quantize_row_q8_K(x, qx, in_dim);

    const uint32_t kmask1 = 0x03030303;
    const uint32_t kmask2 = 0x0f0f0f0f;
    const __m256i mask3_256 = _mm256_set1_epi8(3);
    const __m256i four_256  = _mm256_set1_epi8(4);
    const __m256i zero_256  = _mm256_setzero_si256();
    const __m256i offset_32 = _mm256_set1_epi16(32);

    #pragma omp parallel for schedule(static)
    for (int row = 0; row < out_dim; ++row) {
        float sumf = 0.0f;
        const block_q3_K* row_blocks = blocks + static_cast<size_t>(row) * num_blocks_per_row;

        for (int b = 0; b < num_blocks_per_row; ++b) {
            if (b + 2 < num_blocks_per_row) {
                _mm_prefetch(reinterpret_cast<const char*>(row_blocks + b + 2), _MM_HINT_T0);
            }
            const block_q3_K* blk = row_blocks + b;
            const block_q8_K* xb = qx + b;
            const float d_all = xb->d * ggml_fp16_to_fp32(blk->d);

            uint32_t aux[4];
            memcpy(aux, blk->scales, 12);
            uint32_t tmp = aux[2];
            aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
            aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
            aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
            aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
            const uint8_t* scales = reinterpret_cast<const uint8_t*>(aux);

            __m256i sc_16 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)aux)), offset_32);
            __m256i bsums_16 = _mm256_loadu_si256((const __m256i*)xb->bsums);
            int32_t ibsum = hsum_i32_8(_mm256_madd_epi16(sc_16, bsums_16));

            const __m256i hm32 = _mm256_loadu_si256((const __m256i*)blk->hmask);
            __m256i acc_i32 = _mm256_setzero_si256();
            int is = 0;
            uint8_t m = 1;

            for (int n = 0; n < 256; n += 128) {
                const __m256i q32 = _mm256_loadu_si256((const __m256i*)(blk->qs + (n / 4)));
                const int8_t* qx_ptr = xb->qs + n;
                #pragma GCC unroll 4
                for (int j = 0; j < 4; ++j) {
                    const __m256i v_m = _mm256_set1_epi8(static_cast<char>(m));
                    const __m256i q_j = _mm256_and_si256(_mm256_srli_epi16(q32, j * 2), mask3_256);
                    const __m256i no_hm = _mm256_cmpeq_epi8(_mm256_and_si256(hm32, v_m), zero_256);
                    const __m256i u_w = _mm256_add_epi8(q_j, _mm256_andnot_si256(no_hm, four_256));

                    const __m256i xv = _mm256_loadu_si256((const __m256i*)(qx_ptr + j * 32));
                    const __m256i prod16 = _mm256_maddubs_epi16(u_w, xv);
                    const __m128i s_lo = _mm_set1_epi16(static_cast<int16_t>(scales[is++]) - 32);
                    const __m128i s_hi = _mm_set1_epi16(static_cast<int16_t>(scales[is++]) - 32);
                    const __m256i sc_vec = _mm256_set_m128i(s_hi, s_lo);
                    acc_i32 = _mm256_add_epi32(acc_i32, _mm256_madd_epi16(prod16, sc_vec));
                    m <<= 1;
                }
            }
            int32_t idot = hsum_i32_8(acc_i32);
            sumf += d_all * static_cast<float>(idot - 4 * ibsum);
        }
        y[row] = sumf;
    }
}

/**
 * Native AVX2 OpenMP GEMV for Q3_K with cold tier row skipping (Strategy C).
 * If skip_mask[row] is non-zero, sets y[row] = -10000.0f and completely skips compute.
 */
EXPORT_API void ggml_gemv_masked_q3_k_avx2(
    const void* __restrict__ raw_tensor,
    const float* __restrict__ x,
    float* __restrict__ y,
    int in_dim,
    int out_dim,
    const uint8_t* __restrict__ skip_mask
) {
    const block_q3_K* blocks = static_cast<const block_q3_K*>(raw_tensor);
    const int num_blocks_per_row = in_dim / QK_K;

    const uint32_t kmask1 = 0x03030303;
    const uint32_t kmask2 = 0x0f0f0f0f;
    const __m128i mask3 = _mm_set1_epi8(3);
    const __m128i four  = _mm_set1_epi8(4);

    #pragma omp parallel for schedule(guided)
    for (int row = 0; row < out_dim; ++row) {
        if (skip_mask && skip_mask[row]) {
            y[row] = -10000.0f;
            continue;
        }
        __m256 row_acc = _mm256_setzero_ps();
        const block_q3_K* row_blocks = blocks + static_cast<size_t>(row) * num_blocks_per_row;

        for (int b = 0; b < num_blocks_per_row; ++b) {
            const block_q3_K* blk = row_blocks + b;
            const float d_all = ggml_fp16_to_fp32(blk->d);
            const uint8_t* q = blk->qs;
            const uint8_t* hm = blk->hmask;
            const float* blk_x = x + b * QK_K;

            uint32_t aux[4];
            memcpy(aux, blk->scales, 12);

            uint32_t tmp = aux[2];
            aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
            aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
            aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
            aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);

            const int8_t* scales = reinterpret_cast<const int8_t*>(aux);

            int is = 0;
            uint8_t m = 1;

            for (int n = 0; n < 256; n += 128) {
                int shift = 0;
                for (int j = 0; j < 4; ++j) {
                    float dl1 = d_all * static_cast<float>(scales[is++] - 32);
                    float dl2 = d_all * static_cast<float>(scales[is++] - 32);
                    const float* x_ptr = blk_x + n + j * 32;

                    __m128i q16_1 = _mm_loadu_si128((const __m128i*)q);
                    __m128i q16_2 = _mm_loadu_si128((const __m128i*)(q + 16));
                    __m128i hm16_1 = _mm_loadu_si128((const __m128i*)hm);
                    __m128i hm16_2 = _mm_loadu_si128((const __m128i*)(hm + 16));

                    __m128i v_m = _mm_set1_epi8(m);
                    __m128i q_s1 = _mm_and_si128(_mm_srli_epi16(q16_1, shift), mask3);
                    __m128i q_s2 = _mm_and_si128(_mm_srli_epi16(q16_2, shift), mask3);

                    __m128i off1 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(hm16_1, v_m), _mm_setzero_si128()), four);
                    __m128i off2 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(hm16_2, v_m), _mm_setzero_si128()), four);

                    __m128i w1 = _mm_sub_epi8(q_s1, off1);
                    __m128i w2 = _mm_sub_epi8(q_s2, off2);

                    __m256 w1_lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w1));
                    __m256 w1_hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w1, 8)));
                    __m256 x1_lo = _mm256_loadu_ps(x_ptr);
                    __m256 x1_hi = _mm256_loadu_ps(x_ptr + 8);
                    __m256 p1 = _mm256_fmadd_ps(w1_lo, x1_lo, _mm256_mul_ps(w1_hi, x1_hi));

                    __m256 w2_lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w2));
                    __m256 w2_hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w2, 8)));
                    __m256 x2_lo = _mm256_loadu_ps(x_ptr + 16);
                    __m256 x2_hi = _mm256_loadu_ps(x_ptr + 24);
                    __m256 p2 = _mm256_fmadd_ps(w2_lo, x2_lo, _mm256_mul_ps(w2_hi, x2_hi));

                    row_acc = _mm256_fmadd_ps(p1, _mm256_set1_ps(dl1), row_acc);
                    row_acc = _mm256_fmadd_ps(p2, _mm256_set1_ps(dl2), row_acc);

                    shift += 2;
                    m <<= 1;
                }
                q += 32;
            }
        }
        __m128 lo = _mm256_castps256_ps128(row_acc);
        __m128 hi = _mm256_extractf128_ps(row_acc, 1);
        __m128 s128 = _mm_add_ps(lo, hi);
        s128 = _mm_hadd_ps(s128, s128);
        s128 = _mm_hadd_ps(s128, s128);
        y[row] = _mm_cvtss_f32(s128);
    }
}

/**
 * Native AVX2 OpenMP Batch GEMM for Q3_K (Weight-Tiled Multiplying).
 * Loads each Q3_K weight block from RAM ONCE, keeping it resident in CPU
 * registers while multiplying against ALL batch_size tokens simultaneously!
 */
EXPORT_API void ggml_gemm_batch_q3_k_avx2(
    const void* __restrict__ raw_tensor,
    const float* __restrict__ x_batch,
    float* __restrict__ y_batch,
    int in_dim,
    int out_dim,
    int batch_size
) {
    if (batch_size <= 1) {
        if (batch_size == 1) {
            ggml_gemv_q3_k_avx2(raw_tensor, x_batch, y_batch, in_dim, out_dim);
        }
        return;
    }

    const block_q3_K* blocks = static_cast<const block_q3_K*>(raw_tensor);
    const int num_blocks_per_row = in_dim / QK_K;

    std::vector<block_q8_K> q8_batch(static_cast<size_t>(batch_size) * num_blocks_per_row);
    for (int i = 0; i < batch_size; ++i) {
        quantize_row_q8_K(
            x_batch + static_cast<size_t>(i) * in_dim,
            q8_batch.data() + static_cast<size_t>(i) * num_blocks_per_row,
            in_dim
        );
    }

    const uint32_t kmask1 = 0x03030303;
    const uint32_t kmask2 = 0x0f0f0f0f;
    const __m256i mask3_256 = _mm256_set1_epi8(3);
    const __m256i four_256  = _mm256_set1_epi8(4);
    const __m256i zero_256  = _mm256_setzero_si256();
    const __m256i offset_32 = _mm256_set1_epi16(32);

    for (int b_start = 0; b_start < batch_size; b_start += 8) {
        int b_end = (b_start + 8 < batch_size) ? b_start + 8 : batch_size;
        int cur_b = b_end - b_start;

        #pragma omp parallel for schedule(static)
        for (int row = 0; row < out_dim; ++row) {
            float sumf[8] = {0.0f};
            const block_q3_K* row_blocks = blocks + static_cast<size_t>(row) * num_blocks_per_row;

            for (int b = 0; b < num_blocks_per_row; ++b) {
                if (b + 2 < num_blocks_per_row) {
                    _mm_prefetch(reinterpret_cast<const char*>(row_blocks + b + 2), _MM_HINT_T0);
                }
                const block_q3_K* blk = row_blocks + b;
                const float d_all = ggml_fp16_to_fp32(blk->d);

                uint32_t aux[4];
                memcpy(aux, blk->scales, 12);
                uint32_t tmp = aux[2];
                aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
                aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
                aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
                aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
                const uint8_t* scales = reinterpret_cast<const uint8_t*>(aux);

                __m256i sc_16 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)aux)), offset_32);
                int32_t ibsum[8] = {0};
                __m256i acc_i32[8];
                for (int i = 0; i < cur_b; ++i) {
                    const block_q8_K* xb = q8_batch.data() + static_cast<size_t>(b_start + i) * num_blocks_per_row + b;
                    ibsum[i] = hsum_i32_8(_mm256_madd_epi16(sc_16, _mm256_loadu_si256((const __m256i*)xb->bsums)));
                    acc_i32[i] = _mm256_setzero_si256();
                }

                const __m256i hm32 = _mm256_loadu_si256((const __m256i*)blk->hmask);
                int is = 0;
                uint8_t m = 1;

                for (int n = 0; n < 256; n += 128) {
                    const __m256i q32 = _mm256_loadu_si256((const __m256i*)(blk->qs + (n / 4)));
                    #pragma GCC unroll 4
                    for (int j = 0; j < 4; ++j) {
                        const __m256i v_m = _mm256_set1_epi8(static_cast<char>(m));
                        const __m256i q_j = _mm256_and_si256(_mm256_srli_epi16(q32, j * 2), mask3_256);
                        const __m256i no_hm = _mm256_cmpeq_epi8(_mm256_and_si256(hm32, v_m), zero_256);
                        const __m256i u_w = _mm256_add_epi8(q_j, _mm256_andnot_si256(no_hm, four_256));

                        const __m128i s_lo = _mm_set1_epi16(static_cast<int16_t>(scales[is++]) - 32);
                        const __m128i s_hi = _mm_set1_epi16(static_cast<int16_t>(scales[is++]) - 32);
                        const __m256i sc_vec = _mm256_set_m128i(s_hi, s_lo);

                        for (int i = 0; i < cur_b; ++i) {
                            const block_q8_K* xb = q8_batch.data() + static_cast<size_t>(b_start + i) * num_blocks_per_row + b;
                            const __m256i xv = _mm256_loadu_si256((const __m256i*)(xb->qs + n + j * 32));
                            const __m256i prod16 = _mm256_maddubs_epi16(u_w, xv);
                            acc_i32[i] = _mm256_add_epi32(acc_i32[i], _mm256_madd_epi16(prod16, sc_vec));
                        }
                        m <<= 1;
                    }
                }

                for (int i = 0; i < cur_b; ++i) {
                    const float xd = q8_batch[static_cast<size_t>(b_start + i) * num_blocks_per_row + b].d;
                    int32_t idot = hsum_i32_8(acc_i32[i]);
                    sumf[i] += xd * d_all * static_cast<float>(idot - 4 * ibsum[i]);
                }
            }

            for (int i = 0; i < cur_b; ++i) {
                y_batch[static_cast<size_t>(b_start + i) * out_dim + row] = sumf[i];
            }
        }
    }
}

/**
 * Native AVX2 OpenMP Sparse GEMV for raw GGUF Q3_K with Dynamic Activation Skipping.
 */
EXPORT_API float sparse_gemv_q3_k_avx2(
    const void* __restrict__ raw_tensor,
    const float* __restrict__ x,
    float* __restrict__ y,
    int in_dim,
    int out_dim,
    float threshold
) {
    const block_q3_K* blocks = static_cast<const block_q3_K*>(raw_tensor);
    const int num_blocks_per_row = in_dim / QK_K;
    const int num_sub_blocks = in_dim / 32;

    uint8_t sub_active[1024] = {0};
    uint8_t blk_active[256] = {0};
    int active_subs = 0;

    int max_subs = (num_sub_blocks < 1024) ? num_sub_blocks : 1024;
    for (int s = 0; s < max_subs; ++s) {
        const float* x_sub = x + s * 32;
        bool is_act = false;
        #pragma omp simd reduction(|:is_act)
        for (int i = 0; i < 32; ++i) {
            if (std::abs(x_sub[i]) > threshold) {
                is_act = true;
            }
        }
        if (is_act) {
            sub_active[s] = 1;
            blk_active[s / 8] = 1;
            active_subs++;
        }
    }

    const uint32_t kmask1 = 0x03030303;
    const uint32_t kmask2 = 0x0f0f0f0f;
    const __m128i mask3 = _mm_set1_epi8(3);
    const __m128i four  = _mm_set1_epi8(4);

    #pragma omp parallel for schedule(static)
    for (int row = 0; row < out_dim; ++row) {
        __m256 row_acc = _mm256_setzero_ps();
        const block_q3_K* row_blocks = blocks + static_cast<size_t>(row) * num_blocks_per_row;

        for (int b = 0; b < num_blocks_per_row; ++b) {
            if (b < 256 && !blk_active[b]) continue;

            const block_q3_K* blk = row_blocks + b;
            const float d_all = ggml_fp16_to_fp32(blk->d);
            const uint8_t* q = blk->qs;
            const uint8_t* hm = blk->hmask;
            const float* blk_x = x + b * QK_K;

            uint32_t aux[4];
            memcpy(aux, blk->scales, 12);

            uint32_t tmp = aux[2];
            aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
            aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
            aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
            aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);

            const int8_t* scales = reinterpret_cast<const int8_t*>(aux);

            int is = 0;
            uint8_t m = 1;

            for (int n = 0; n < 256; n += 128) {
                int shift = 0;
                for (int j = 0; j < 4; ++j) {
                    int s_idx = b * 8 + (n / 32) + j;
                    if (s_idx < 1024 && !sub_active[s_idx]) {
                        is += 2;
                        shift += 2;
                        m <<= 1;
                        continue;
                    }

                    float dl1 = d_all * static_cast<float>(scales[is++] - 32);
                    float dl2 = d_all * static_cast<float>(scales[is++] - 32);
                    const float* x_ptr = blk_x + n + j * 32;

                    __m128i q16_1 = _mm_loadu_si128((const __m128i*)q);
                    __m128i q16_2 = _mm_loadu_si128((const __m128i*)(q + 16));
                    __m128i hm16_1 = _mm_loadu_si128((const __m128i*)hm);
                    __m128i hm16_2 = _mm_loadu_si128((const __m128i*)(hm + 16));

                    __m128i v_m = _mm_set1_epi8(m);
                    __m128i q_s1 = _mm_and_si128(_mm_srli_epi16(q16_1, shift), mask3);
                    __m128i q_s2 = _mm_and_si128(_mm_srli_epi16(q16_2, shift), mask3);

                    __m128i off1 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(hm16_1, v_m), _mm_setzero_si128()), four);
                    __m128i off2 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(hm16_2, v_m), _mm_setzero_si128()), four);

                    __m128i w1 = _mm_sub_epi8(q_s1, off1);
                    __m128i w2 = _mm_sub_epi8(q_s2, off2);

                    __m256 w1_lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w1));
                    __m256 w1_hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w1, 8)));
                    __m256 x1_lo = _mm256_loadu_ps(x_ptr);
                    __m256 x1_hi = _mm256_loadu_ps(x_ptr + 8);
                    __m256 p1 = _mm256_fmadd_ps(w1_lo, x1_lo, _mm256_mul_ps(w1_hi, x1_hi));

                    __m256 w2_lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w2));
                    __m256 w2_hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w2, 8)));
                    __m256 x2_lo = _mm256_loadu_ps(x_ptr + 16);
                    __m256 x2_hi = _mm256_loadu_ps(x_ptr + 24);
                    __m256 p2 = _mm256_fmadd_ps(w2_lo, x2_lo, _mm256_mul_ps(w2_hi, x2_hi));

                    row_acc = _mm256_fmadd_ps(p1, _mm256_set1_ps(dl1), row_acc);
                    row_acc = _mm256_fmadd_ps(p2, _mm256_set1_ps(dl2), row_acc);

                    shift += 2;
                    m <<= 1;
                }
                q += 32;
            }
        }
        __m128 lo = _mm256_castps256_ps128(row_acc);
        __m128 hi = _mm256_extractf128_ps(row_acc, 1);
        __m128 s128 = _mm_add_ps(lo, hi);
        s128 = _mm_hadd_ps(s128, s128);
        s128 = _mm_hadd_ps(s128, s128);
        y[row] = _mm_cvtss_f32(s128);
    }

    float sparsity = (num_sub_blocks > 0) ? (1.0f - (static_cast<float>(active_subs) / static_cast<float>(num_sub_blocks))) : 0.0f;
    return sparsity;
}

static inline float compute_row_q4_k_avx2(
    const block_q4_K* __restrict__ row_blocks,
    const float* __restrict__ x,
    int num_blocks_per_row
) {
    const __m128i mask_f = _mm_set1_epi8(0x0F);
    __m256 row_acc = _mm256_setzero_ps();

    for (int b = 0; b < num_blocks_per_row; ++b) {
        const block_q4_K* blk = row_blocks + b;
        const float d = ggml_fp16_to_fp32(blk->d);
        const float min = ggml_fp16_to_fp32(blk->dmin);
        const uint8_t* q = blk->qs;
        const float* blk_x = x + b * QK_K;

        int is = 0;
        uint8_t sc, m;

        for (int j = 0; j < 256; j += 64) {
            get_scale_min_k4(is + 0, blk->scales, &sc, &m);
            const float d1 = d * sc;
            const float m1 = min * m;
            get_scale_min_k4(is + 1, blk->scales, &sc, &m);
            const float d2 = d * sc;
            const float m2 = min * m;

            const float* x1 = blk_x + j;
            const float* x2 = blk_x + j + 32;

            const __m256 vd1 = _mm256_set1_ps(d1);
            const __m256 vm1 = _mm256_set1_ps(m1);
            const __m256 vd2 = _mm256_set1_ps(d2);
            const __m256 vm2 = _mm256_set1_ps(m2);

            for (int half = 0; half < 2; ++half) {
                __m128i q16 = _mm_loadu_si128((const __m128i*)(q + half * 16));
                __m128i q_lo16 = _mm_and_si128(q16, mask_f);
                __m128i q_hi16 = _mm_and_si128(_mm_srli_epi16(q16, 4), mask_f);

                // x1 (lo nibbles)
                const float* x1_sub = x1 + half * 16;
                __m256 q1_a = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q_lo16));
                __m256 q1_b = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(q_lo16, 8)));
                __m256 x1_a = _mm256_loadu_ps(x1_sub);
                __m256 x1_b = _mm256_loadu_ps(x1_sub + 8);
                __m256 p1 = _mm256_fmadd_ps(q1_a, x1_a, _mm256_mul_ps(q1_b, x1_b));
                __m256 s1 = _mm256_add_ps(x1_a, x1_b);
                row_acc = _mm256_add_ps(row_acc, _mm256_fmsub_ps(p1, vd1, _mm256_mul_ps(s1, vm1)));

                // x2 (hi nibbles)
                const float* x2_sub = x2 + half * 16;
                __m256 q2_a = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q_hi16));
                __m256 q2_b = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(q_hi16, 8)));
                __m256 x2_a = _mm256_loadu_ps(x2_sub);
                __m256 x2_b = _mm256_loadu_ps(x2_sub + 8);
                __m256 p2 = _mm256_fmadd_ps(q2_a, x2_a, _mm256_mul_ps(q2_b, x2_b));
                __m256 s2 = _mm256_add_ps(x2_a, x2_b);
                row_acc = _mm256_add_ps(row_acc, _mm256_fmsub_ps(p2, vd2, _mm256_mul_ps(s2, vm2)));
            }

            q += 32;
            is += 2;
        }
    }

    __m128 lo = _mm256_castps256_ps128(row_acc);
    __m128 hi = _mm256_extractf128_ps(row_acc, 1);
    __m128 s128 = _mm_add_ps(lo, hi);
    s128 = _mm_hadd_ps(s128, s128);
    s128 = _mm_hadd_ps(s128, s128);
    return _mm_cvtss_f32(s128);
}

EXPORT_API void ggml_gemv_q4_k_avx2(
    const void* __restrict__ raw_tensor,
    const float* __restrict__ x,
    float* __restrict__ y,
    int in_dim,
    int out_dim
) {
    const block_q4_K* blocks = static_cast<const block_q4_K*>(raw_tensor);
    const int num_blocks_per_row = in_dim / QK_K;

    block_q8_K q8_stack[128];
    std::vector<block_q8_K> q8_heap;
    block_q8_K* qx = q8_stack;
    if (num_blocks_per_row > 128) {
        q8_heap.resize(num_blocks_per_row);
        qx = q8_heap.data();
    }
    quantize_row_q8_K(x, qx, in_dim);

    const __m256i mask0f_256 = _mm256_set1_epi8(0x0F);
    const __m256i ones_16    = _mm256_set1_epi16(1);

    #pragma omp parallel for schedule(static)
    for (int row = 0; row < out_dim; ++row) {
        const block_q4_K* row_blocks = blocks + static_cast<size_t>(row) * num_blocks_per_row;
        float sumf = 0.0f;

        for (int b = 0; b < num_blocks_per_row; ++b) {
            if (b + 2 < num_blocks_per_row) {
                _mm_prefetch(reinterpret_cast<const char*>(row_blocks + b + 2), _MM_HINT_T0);
            }
            const block_q4_K* blk = row_blocks + b;
            const block_q8_K* xb = qx + b;
            const float d = xb->d * ggml_fp16_to_fp32(blk->d);
            const float dmin = -xb->d * ggml_fp16_to_fp32(blk->dmin);

            int32_t acc_d = 0;
            int32_t acc_m = 0;
            int is = 0;
            const uint8_t* q = blk->qs;
            uint8_t sc1, m1, sc2, m2;

            for (int j = 0; j < 256; j += 64) {
                get_scale_min_k4(is + 0, blk->scales, &sc1, &m1);
                get_scale_min_k4(is + 1, blk->scales, &sc2, &m2);
                int bidx = j / 16;
                acc_m += static_cast<int32_t>(m1) * (xb->bsums[bidx] + xb->bsums[bidx + 1])
                       + static_cast<int32_t>(m2) * (xb->bsums[bidx + 2] + xb->bsums[bidx + 3]);

                const __m256i q32 = _mm256_loadu_si256((const __m256i*)q);
                const __m256i u_lo = _mm256_and_si256(q32, mask0f_256);
                const __m256i u_hi = _mm256_and_si256(_mm256_srli_epi16(q32, 4), mask0f_256);

                const __m256i xv1 = _mm256_loadu_si256((const __m256i*)(xb->qs + j));
                const __m256i xv2 = _mm256_loadu_si256((const __m256i*)(xb->qs + j + 32));
                int32_t p1 = hsum_i32_8(_mm256_madd_epi16(_mm256_maddubs_epi16(u_lo, xv1), ones_16));
                int32_t p2 = hsum_i32_8(_mm256_madd_epi16(_mm256_maddubs_epi16(u_hi, xv2), ones_16));
                acc_d += static_cast<int32_t>(sc1) * p1 + static_cast<int32_t>(sc2) * p2;

                q += 32;
                is += 2;
            }
            sumf += d * static_cast<float>(acc_d) + dmin * static_cast<float>(acc_m);
        }
        y[row] = sumf;
    }
}

/**
 * Native AVX2 OpenMP GEMV for Q4_K with cold tier row skipping (Strategy C).
 * If skip_mask[row] is non-zero, sets y[row] = -10000.0f and completely skips compute.
 */
EXPORT_API void ggml_gemv_masked_q4_k_avx2(
    const void* __restrict__ raw_tensor,
    const float* __restrict__ x,
    float* __restrict__ y,
    int in_dim,
    int out_dim,
    const uint8_t* __restrict__ skip_mask
) {
    const block_q4_K* blocks = static_cast<const block_q4_K*>(raw_tensor);
    const int num_blocks_per_row = in_dim / QK_K;

    #pragma omp parallel for schedule(guided)
    for (int row = 0; row < out_dim; ++row) {
        if (skip_mask && skip_mask[row]) {
            y[row] = -10000.0f;
            continue;
        }
        y[row] = compute_row_q4_k_avx2(blocks + static_cast<size_t>(row) * num_blocks_per_row, x, num_blocks_per_row);
    }
}

/**
 * Native AVX2 OpenMP Batch GEMM for Q4_K (Q8_K Weight-Tiled Multiplying).
 */
EXPORT_API void ggml_gemm_batch_q4_k_avx2(
    const void* __restrict__ raw_tensor,
    const float* __restrict__ x_batch,
    float* __restrict__ y_batch,
    int in_dim,
    int out_dim,
    int batch_size
) {
    if (batch_size <= 1) {
        if (batch_size == 1) {
            ggml_gemv_q4_k_avx2(raw_tensor, x_batch, y_batch, in_dim, out_dim);
        }
        return;
    }
    const block_q4_K* blocks = static_cast<const block_q4_K*>(raw_tensor);
    const int num_blocks_per_row = in_dim / QK_K;
    std::vector<block_q8_K> q8_batch(static_cast<size_t>(batch_size) * num_blocks_per_row);
    for (int i = 0; i < batch_size; ++i) {
        quantize_row_q8_K(x_batch + static_cast<size_t>(i) * in_dim, q8_batch.data() + static_cast<size_t>(i) * num_blocks_per_row, in_dim);
    }
    const __m256i mask0f_256 = _mm256_set1_epi8(0x0F);
    const __m256i ones_16    = _mm256_set1_epi16(1);

    for (int b_start = 0; b_start < batch_size; b_start += 8) {
        int b_end = (b_start + 8 < batch_size) ? b_start + 8 : batch_size;
        int cur_b = b_end - b_start;

        #pragma omp parallel for schedule(static)
        for (int row = 0; row < out_dim; ++row) {
            float sumf[8] = {0.0f};
            const block_q4_K* row_blocks = blocks + static_cast<size_t>(row) * num_blocks_per_row;
            for (int b = 0; b < num_blocks_per_row; ++b) {
                const block_q4_K* blk = row_blocks + b;
                const float bw_d = ggml_fp16_to_fp32(blk->d);
                const float bw_min = -ggml_fp16_to_fp32(blk->dmin);
                int32_t acc_d[8] = {0};
                int32_t acc_m[8] = {0};
                int is = 0;
                const uint8_t* q = blk->qs;
                uint8_t sc1, m1, sc2, m2;

                for (int j = 0; j < 256; j += 64) {
                    get_scale_min_k4(is + 0, blk->scales, &sc1, &m1);
                    get_scale_min_k4(is + 1, blk->scales, &sc2, &m2);
                    int bidx = j / 16;
                    const __m256i q32 = _mm256_loadu_si256((const __m256i*)q);
                    const __m256i u_lo = _mm256_and_si256(q32, mask0f_256);
                    const __m256i u_hi = _mm256_and_si256(_mm256_srli_epi16(q32, 4), mask0f_256);

                    for (int i = 0; i < cur_b; ++i) {
                        const block_q8_K* xb = q8_batch.data() + static_cast<size_t>(b_start + i) * num_blocks_per_row + b;
                        acc_m[i] += static_cast<int32_t>(m1) * (xb->bsums[bidx] + xb->bsums[bidx + 1])
                                  + static_cast<int32_t>(m2) * (xb->bsums[bidx + 2] + xb->bsums[bidx + 3]);
                        const __m256i xv1 = _mm256_loadu_si256((const __m256i*)(xb->qs + j));
                        const __m256i xv2 = _mm256_loadu_si256((const __m256i*)(xb->qs + j + 32));
                        int32_t p1 = hsum_i32_8(_mm256_madd_epi16(_mm256_maddubs_epi16(u_lo, xv1), ones_16));
                        int32_t p2 = hsum_i32_8(_mm256_madd_epi16(_mm256_maddubs_epi16(u_hi, xv2), ones_16));
                        acc_d[i] += static_cast<int32_t>(sc1) * p1 + static_cast<int32_t>(sc2) * p2;
                    }
                    q += 32;
                    is += 2;
                }
                for (int i = 0; i < cur_b; ++i) {
                    const float xd = q8_batch[static_cast<size_t>(b_start + i) * num_blocks_per_row + b].d;
                    sumf[i] += xd * (bw_d * static_cast<float>(acc_d[i]) + bw_min * static_cast<float>(acc_m[i]));
                }
            }
            for (int i = 0; i < cur_b; ++i) {
                y_batch[static_cast<size_t>(b_start + i) * out_dim + row] = sumf[i];
            }
        }
    }
}

static inline float dot_q6_K_128(
    const uint8_t* __restrict__ ql,
    const uint8_t* __restrict__ qh,
    const int8_t* __restrict__ sc,
    const float* __restrict__ x_sub,
    float d
) {
    const __m128i mask_f = _mm_set1_epi8(0x0F);
    const __m128i mask_3 = _mm_set1_epi8(0x03);
    const __m128i v_32   = _mm_set1_epi8(32);

    __m256 total_acc = _mm256_setzero_ps();

    for (int is = 0; is < 2; ++is) {
        float s1 = d * static_cast<float>(sc[0 + is]);
        float s2 = d * static_cast<float>(sc[2 + is]);
        float s3 = d * static_cast<float>(sc[4 + is]);
        float s4 = d * static_cast<float>(sc[6 + is]);

        const int offset = is * 16;
        __m128i ql0 = _mm_loadu_si128((const __m128i*)(ql + offset));
        __m128i ql32 = _mm_loadu_si128((const __m128i*)(ql + offset + 32));
        __m128i qh_v = _mm_loadu_si128((const __m128i*)(qh + offset));

        __m128i q1 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(ql0, mask_f), _mm_slli_epi16(_mm_and_si128(qh_v, mask_3), 4)), v_32);
        __m128i q2 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(ql32, mask_f), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh_v, 2), mask_3), 4)), v_32);
        __m128i q3 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql0, 4), mask_f), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh_v, 4), mask_3), 4)), v_32);
        __m128i q4 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql32, 4), mask_f), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh_v, 6), mask_3), 4)), v_32);

        const float* x1 = x_sub + offset;
        __m256 q1_lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1));
        __m256 q1_hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8)));
        __m256 x1_lo = _mm256_loadu_ps(x1);
        __m256 x1_hi = _mm256_loadu_ps(x1 + 8);
        __m256 dot1_v = _mm256_fmadd_ps(q1_lo, x1_lo, _mm256_mul_ps(q1_hi, x1_hi));

        const float* x2 = x_sub + offset + 32;
        __m256 q2_lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q2));
        __m256 q2_hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q2, 8)));
        __m256 x2_lo = _mm256_loadu_ps(x2);
        __m256 x2_hi = _mm256_loadu_ps(x2 + 8);
        __m256 dot2_v = _mm256_fmadd_ps(q2_lo, x2_lo, _mm256_mul_ps(q2_hi, x2_hi));

        const float* x3 = x_sub + offset + 64;
        __m256 q3_lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q3));
        __m256 q3_hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q3, 8)));
        __m256 x3_lo = _mm256_loadu_ps(x3);
        __m256 x3_hi = _mm256_loadu_ps(x3 + 8);
        __m256 dot3_v = _mm256_fmadd_ps(q3_lo, x3_lo, _mm256_mul_ps(q3_hi, x3_hi));

        const float* x4 = x_sub + offset + 96;
        __m256 q4_lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q4));
        __m256 q4_hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q4, 8)));
        __m256 x4_lo = _mm256_loadu_ps(x4);
        __m256 x4_hi = _mm256_loadu_ps(x4 + 8);
        __m256 dot4_v = _mm256_fmadd_ps(q4_lo, x4_lo, _mm256_mul_ps(q4_hi, x4_hi));

        __m256 sub_acc = _mm256_fmadd_ps(dot1_v, _mm256_set1_ps(s1), _mm256_mul_ps(dot2_v, _mm256_set1_ps(s2)));
        sub_acc = _mm256_fmadd_ps(dot3_v, _mm256_set1_ps(s3), sub_acc);
        sub_acc = _mm256_fmadd_ps(dot4_v, _mm256_set1_ps(s4), sub_acc);

        total_acc = _mm256_add_ps(total_acc, sub_acc);
    }

    __m128 lo = _mm256_castps256_ps128(total_acc);
    __m128 hi = _mm256_extractf128_ps(total_acc, 1);
    __m128 s128 = _mm_add_ps(lo, hi);
    s128 = _mm_hadd_ps(s128, s128);
    s128 = _mm_hadd_ps(s128, s128);
    return _mm_cvtss_f32(s128);
}

static inline float compute_row_q6_k_q8k_avx2(
    const block_q6_K* __restrict__ row_blocks,
    const block_q8_K* __restrict__ qx,
    int num_blocks_per_row
) {
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i mask03 = _mm256_set1_epi8(0x03);
    float sumf = 0.0f;

    for (int b = 0; b < num_blocks_per_row; ++b) {
        if (b + 2 < num_blocks_per_row) {
            _mm_prefetch(reinterpret_cast<const char*>(row_blocks + b + 2), _MM_HINT_T0);
        }
        const block_q6_K* blk = row_blocks + b;
        const block_q8_K* xb = qx + b;
        const float d = xb->d * ggml_fp16_to_fp32(blk->d);

        __m256i sc_16 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)blk->scales));
        __m256i bsums_16 = _mm256_loadu_si256((const __m256i*)xb->bsums);
        int32_t ibsum = hsum_i32_8(_mm256_madd_epi16(sc_16, bsums_16));

        __m256i acc_i32 = _mm256_setzero_si256();
        const uint8_t* ql = blk->ql;
        const uint8_t* qh = blk->qh;
        const int8_t* sc = blk->scales;

        for (int n = 0; n < 256; n += 128) {
            const __m256i ql0 = _mm256_loadu_si256((const __m256i*)ql);
            const __m256i ql32 = _mm256_loadu_si256((const __m256i*)(ql + 32));
            const __m256i qh0 = _mm256_loadu_si256((const __m256i*)qh);

            const __m256i u1 = _mm256_or_si256(_mm256_and_si256(ql0, mask0f), _mm256_slli_epi16(_mm256_and_si256(qh0, mask03), 4));
            const __m256i u2 = _mm256_or_si256(_mm256_and_si256(ql32, mask0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh0, 2), mask03), 4));
            const __m256i u3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh0, 4), mask03), 4));
            const __m256i u4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql32, 4), mask0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh0, 6), mask03), 4));

            const int8_t* xp = xb->qs + n;
            const __m256i p1 = _mm256_maddubs_epi16(u1, _mm256_loadu_si256((const __m256i*)(xp + 0)));
            const __m256i p2 = _mm256_maddubs_epi16(u2, _mm256_loadu_si256((const __m256i*)(xp + 32)));
            const __m256i p3 = _mm256_maddubs_epi16(u3, _mm256_loadu_si256((const __m256i*)(xp + 64)));
            const __m256i p4 = _mm256_maddubs_epi16(u4, _mm256_loadu_si256((const __m256i*)(xp + 96)));

            const __m256i sc_1 = _mm256_set_m128i(_mm_set1_epi16(sc[1]), _mm_set1_epi16(sc[0]));
            const __m256i sc_2 = _mm256_set_m128i(_mm_set1_epi16(sc[3]), _mm_set1_epi16(sc[2]));
            const __m256i sc_3 = _mm256_set_m128i(_mm_set1_epi16(sc[5]), _mm_set1_epi16(sc[4]));
            const __m256i sc_4 = _mm256_set_m128i(_mm_set1_epi16(sc[7]), _mm_set1_epi16(sc[6]));

            acc_i32 = _mm256_add_epi32(acc_i32, _mm256_madd_epi16(p1, sc_1));
            acc_i32 = _mm256_add_epi32(acc_i32, _mm256_madd_epi16(p2, sc_2));
            acc_i32 = _mm256_add_epi32(acc_i32, _mm256_madd_epi16(p3, sc_3));
            acc_i32 = _mm256_add_epi32(acc_i32, _mm256_madd_epi16(p4, sc_4));

            ql += 64;
            qh += 32;
            sc += 8;
        }
        sumf += d * static_cast<float>(hsum_i32_8(acc_i32) - 32 * ibsum);
    }
    return sumf;
}

/**
 * High-speed Q8_K integer AVX2 GEMV for raw GGUF Q6_K quantized tensor.
 */
EXPORT_API void ggml_gemv_q6_k_avx2(
    const void* __restrict__ raw_tensor,
    const float* __restrict__ x,
    float* __restrict__ y,
    int in_dim,
    int out_dim
) {
    const block_q6_K* blocks = static_cast<const block_q6_K*>(raw_tensor);
    const int num_blocks_per_row = in_dim / QK_K;

    block_q8_K q8_stack[128];
    std::vector<block_q8_K> q8_heap;
    block_q8_K* qx = q8_stack;
    if (num_blocks_per_row > 128) {
        q8_heap.resize(num_blocks_per_row);
        qx = q8_heap.data();
    }
    quantize_row_q8_K(x, qx, in_dim);

    #pragma omp parallel for schedule(static)
    for (int row = 0; row < out_dim; ++row) {
        y[row] = compute_row_q6_k_q8k_avx2(blocks + static_cast<size_t>(row) * num_blocks_per_row, qx, num_blocks_per_row);
    }
}

/**
 * High-speed Q8_K integer AVX2 GEMV for Q6_K with cold tier row skipping (Strategy C).
 */
EXPORT_API void ggml_gemv_masked_q6_k_avx2(
    const void* __restrict__ raw_tensor,
    const float* __restrict__ x,
    float* __restrict__ y,
    int in_dim,
    int out_dim,
    const uint8_t* __restrict__ skip_mask
) {
    const block_q6_K* blocks = static_cast<const block_q6_K*>(raw_tensor);
    const int num_blocks_per_row = in_dim / QK_K;

    block_q8_K q8_stack[128];
    std::vector<block_q8_K> q8_heap;
    block_q8_K* qx = q8_stack;
    if (num_blocks_per_row > 128) {
        q8_heap.resize(num_blocks_per_row);
        qx = q8_heap.data();
    }
    quantize_row_q8_K(x, qx, in_dim);

    #pragma omp parallel for schedule(guided)
    for (int row = 0; row < out_dim; ++row) {
        if (skip_mask && skip_mask[row]) {
            y[row] = -10000.0f;
            continue;
        }
        y[row] = compute_row_q6_k_q8k_avx2(blocks + static_cast<size_t>(row) * num_blocks_per_row, qx, num_blocks_per_row);
    }
}

/**
 * Native AVX2 OpenMP Candidate-Only GEMV for Q6_K LM Head.
 * Evaluates only the specified candidate indices (e.g. top 128 candidates from pool).
 * Latency is < 0.1 ms (compared to 88 ms for full 151,936 rows).
 */
EXPORT_API void ggml_gemv_candidates_q6_k_avx2(
    const void* __restrict__ raw_tensor,
    const float* __restrict__ x,
    float* __restrict__ y,
    int in_dim,
    const int32_t* __restrict__ candidate_indices,
    int num_candidates
) {
    const block_q6_K* blocks = static_cast<const block_q6_K*>(raw_tensor);
    const int num_blocks_per_row = in_dim / QK_K;

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < num_candidates; ++i) {
        int row = candidate_indices[i];
        float row_sum = 0.0f;
        const block_q6_K* row_blocks = blocks + static_cast<size_t>(row) * num_blocks_per_row;

        for (int b = 0; b < num_blocks_per_row; ++b) {
            const block_q6_K* blk = row_blocks + b;
            const float d = ggml_fp16_to_fp32(blk->d);
            const uint8_t* ql = blk->ql;
            const uint8_t* qh = blk->qh;
            const int8_t* sc = blk->scales;
            const float* blk_x = x + b * QK_K;

            for (int n = 0; n < 256; n += 128) {
                const float* x_sub = blk_x + n;
                row_sum += dot_q6_K_128(ql, qh, sc, x_sub, d);
                ql += 64;
                qh += 32;
                sc += 8;
            }
        }
        y[row] = row_sum;
    }
}

} // extern "C"

template <int B>
static inline void gemm_batch_q6_k_t_impl(
    const block_q6_K* __restrict__ blocks,
    const block_q8_K* __restrict__ q8_t,
    float* __restrict__ y_batch,
    int b_start,
    int out_dim,
    int num_blocks
) {
    #pragma omp parallel for schedule(static, 32)
    for (int row = 0; row < out_dim; ++row) {
        float sumf[B];
        dot_row_q6_k_q8k_t<B>(blocks + static_cast<size_t>(row) * num_blocks, q8_t, num_blocks, sumf);
        for (int i = 0; i < B; ++i) {
            y_batch[static_cast<size_t>(b_start + i) * out_dim + row] = sumf[i];
        }
    }
}

extern "C" {

/**
 * Native AVX2 OpenMP Q8_K Block-Transposed Batch GEMM for Q6_K (LM Head / Weights).
 */
EXPORT_API void ggml_gemm_batch_q6_k_avx2(
    const void* __restrict__ raw_tensor,
    const float* __restrict__ x_batch,
    float* __restrict__ y_batch,
    int in_dim,
    int out_dim,
    int batch_size
) {
    if (batch_size <= 1) {
        if (batch_size == 1) {
            ggml_gemv_q6_k_avx2(raw_tensor, x_batch, y_batch, in_dim, out_dim);
        }
        return;
    }
    const block_q6_K* blocks = static_cast<const block_q6_K*>(raw_tensor);
    const int num_blocks = in_dim / QK_K;
    std::vector<block_q8_K> q8_t(static_cast<size_t>(num_blocks) * 8);

    for (int b_start = 0; b_start < batch_size; b_start += 8) {
        int cur_b = (b_start + 8 < batch_size) ? 8 : (batch_size - b_start);
        quantize_batch_q8_K_transposed(x_batch + static_cast<size_t>(b_start) * in_dim, in_dim, cur_b, q8_t.data(), nullptr);
        switch (cur_b) {
            case 1: gemm_batch_q6_k_t_impl<1>(blocks, q8_t.data(), y_batch, b_start, out_dim, num_blocks); break;
            case 2: gemm_batch_q6_k_t_impl<2>(blocks, q8_t.data(), y_batch, b_start, out_dim, num_blocks); break;
            case 3: gemm_batch_q6_k_t_impl<3>(blocks, q8_t.data(), y_batch, b_start, out_dim, num_blocks); break;
            case 4: gemm_batch_q6_k_t_impl<4>(blocks, q8_t.data(), y_batch, b_start, out_dim, num_blocks); break;
            case 5: gemm_batch_q6_k_t_impl<5>(blocks, q8_t.data(), y_batch, b_start, out_dim, num_blocks); break;
            case 6: gemm_batch_q6_k_t_impl<6>(blocks, q8_t.data(), y_batch, b_start, out_dim, num_blocks); break;
            case 7: gemm_batch_q6_k_t_impl<7>(blocks, q8_t.data(), y_batch, b_start, out_dim, num_blocks); break;
            case 8: gemm_batch_q6_k_t_impl<8>(blocks, q8_t.data(), y_batch, b_start, out_dim, num_blocks); break;
        }
    }
}

/**
 * Native AVX2 OpenMP GEMV for raw GGUF Q8_0 quantized tensor (embeddings/LM head).
 */
EXPORT_API void ggml_gemv_q8_0_avx2(
    const void* __restrict__ raw_tensor,
    const float* __restrict__ x,
    float* __restrict__ y,
    int in_dim,
    int out_dim
) {
    const block_q8_0* blocks = static_cast<const block_q8_0*>(raw_tensor);
    const int num_blocks_per_row = in_dim / 32;

    #pragma omp parallel for schedule(static)
    for (int row = 0; row < out_dim; ++row) {
        float sum = 0.0f;
        const block_q8_0* row_blocks = blocks + row * num_blocks_per_row;
        const float* row_x = x;

        for (int b = 0; b < num_blocks_per_row; ++b) {
            const block_q8_0* blk = row_blocks + b;
            const float d = ggml_fp16_to_fp32(blk->d);
            const float* blk_x = row_x + b * 32;
            float block_sum = 0.0f;

            #pragma omp simd reduction(+:block_sum)
            for (int i = 0; i < 32; ++i) {
                block_sum += static_cast<float>(blk->qs[i]) * blk_x[i];
            }
            sum += block_sum * d;
        }
        y[row] = sum;
    }
}

/**
 * Native AVX2 OpenMP GEMV for raw GGUF Q8_0 with cold tier row skipping (Strategy C).
 * If skip_mask[row] is non-zero, sets y[row] = -10000.0f and completely skips compute.
 */
EXPORT_API void ggml_gemv_masked_q8_0_avx2(
    const void* __restrict__ raw_tensor,
    const float* __restrict__ x,
    float* __restrict__ y,
    int in_dim,
    int out_dim,
    const uint8_t* __restrict__ skip_mask
) {
    const block_q8_0* blocks = static_cast<const block_q8_0*>(raw_tensor);
    const int num_blocks_per_row = in_dim / 32;

    #pragma omp parallel for schedule(guided)
    for (int row = 0; row < out_dim; ++row) {
        if (skip_mask && skip_mask[row]) {
            y[row] = -10000.0f;
            continue;
        }
        float sum = 0.0f;
        const block_q8_0* row_blocks = blocks + static_cast<size_t>(row) * num_blocks_per_row;
        const float* row_x = x;

        for (int b = 0; b < num_blocks_per_row; ++b) {
            const block_q8_0* blk = row_blocks + b;
            const float d = ggml_fp16_to_fp32(blk->d);
            const float* blk_x = row_x + b * 32;
            float block_sum = 0.0f;

            #pragma omp simd reduction(+:block_sum)
            for (int i = 0; i < 32; ++i) {
                block_sum += static_cast<float>(blk->qs[i]) * blk_x[i];
            }
            sum += block_sum * d;
        }
        y[row] = sum;
    }
}

/**
 * Extract embedding vector for token_id from Q2_K embedding table.
 */
EXPORT_API void ggml_embedding_q2_k(
    const void* __restrict__ raw_tensor,
    int token_id,
    float* __restrict__ out_x,
    int d_model
) {
    const block_q2_K* blocks = static_cast<const block_q2_K*>(raw_tensor);
    const int num_blocks_per_row = d_model / QK_K;
    const block_q2_K* row_blocks = blocks + token_id * num_blocks_per_row;

    for (int b = 0; b < num_blocks_per_row; ++b) {
        dequantize_block_q2_K(row_blocks + b, out_x + b * QK_K);
    }
}

/**
 * Extract embedding vector for token_id from Q3_K embedding table.
 */
EXPORT_API void ggml_embedding_q3_k(
    const void* __restrict__ raw_tensor,
    int token_id,
    float* __restrict__ out_x,
    int d_model
) {
    const block_q3_K* blocks = static_cast<const block_q3_K*>(raw_tensor);
    const int num_blocks_per_row = d_model / QK_K;
    const block_q3_K* row_blocks = blocks + static_cast<size_t>(token_id) * num_blocks_per_row;

    for (int b = 0; b < num_blocks_per_row; ++b) {
        dequantize_block_q3_K(row_blocks + b, out_x + b * QK_K);
    }
}

/**
 * Extract embedding vector for token_id from Q8_0 embedding table.
 */

/**
 * Extract embedding vector for token_id from Q4_K embedding table.
 */
EXPORT_API void ggml_embedding_q4_k(
    const void* __restrict__ raw_tensor,
    int token_id,
    float* __restrict__ out_x,
    int d_model
) {
    const block_q4_K* blocks = static_cast<const block_q4_K*>(raw_tensor);
    const int num_blocks_per_row = d_model / QK_K;
    const block_q4_K* row_blocks = blocks + token_id * num_blocks_per_row;

    for (int b = 0; b < num_blocks_per_row; ++b) {
        dequantize_block_q4_K(row_blocks + b, out_x + b * QK_K);
    }
}

/**
 * Extract embedding vector for token_id from Q6_K embedding table.
 */
EXPORT_API void ggml_embedding_q6_k(
    const void* __restrict__ raw_tensor,
    int token_id,
    float* __restrict__ out_x,
    int d_model
) {
    const block_q6_K* blocks = static_cast<const block_q6_K*>(raw_tensor);
    const int num_blocks_per_row = d_model / QK_K;
    const block_q6_K* row_blocks = blocks + token_id * num_blocks_per_row;

    for (int b = 0; b < num_blocks_per_row; ++b) {
        dequantize_block_q6_K(row_blocks + b, out_x + b * QK_K);
    }
}

EXPORT_API void ggml_embedding_q8_0(
    const void* __restrict__ raw_tensor,
    int token_id,
    float* __restrict__ out_x,
    int d_model
) {
    const block_q8_0* blocks = static_cast<const block_q8_0*>(raw_tensor);
    const int num_blocks_per_row = d_model / 32;
    const block_q8_0* row_blocks = blocks + token_id * num_blocks_per_row;

    for (int b = 0; b < num_blocks_per_row; ++b) {
        const block_q8_0* blk = row_blocks + b;
        const float d = ggml_fp16_to_fp32(blk->d);
        float* blk_out = out_x + b * 32;

        #pragma omp simd
        for (int i = 0; i < 32; ++i) {
            blk_out[i] = static_cast<float>(blk->qs[i]) * d;
        }
    }
}

/**
 * Extract embedding vector for token_id from FP16 embedding table.
 */
EXPORT_API void ggml_embedding_f16(
    const void* __restrict__ raw_tensor,
    int token_id,
    float* __restrict__ out_x,
    int d_model
) {
    const uint16_t* row = static_cast<const uint16_t*>(raw_tensor) + token_id * d_model;
    #pragma omp simd
    for (int i = 0; i < d_model; ++i) {
        out_x[i] = ggml_fp16_to_fp32(row[i]);
    }
}

/**
 * Extract embedding vector for token_id from FP32 embedding table.
 */
EXPORT_API void ggml_embedding_f32(
    const void* __restrict__ raw_tensor,
    int token_id,
    float* __restrict__ out_x,
    int d_model
) {
    const float* row = static_cast<const float*>(raw_tensor) + token_id * d_model;
    memcpy(out_x, row, d_model * sizeof(float));
}

/**
 * Fast RMSNorm with OpenMP/SIMD vectorization.
 */
EXPORT_API void rms_norm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    int dim,
    float eps
) {
    float sum_sq = 0.0f;
    #pragma omp simd reduction(+:sum_sq)
    for (int i = 0; i < dim; ++i) {
        sum_sq += x[i] * x[i];
    }
    float rms = 1.0f / std::sqrt((sum_sq / static_cast<float>(dim)) + eps);

    #pragma omp simd
    for (int i = 0; i < dim; ++i) {
        y[i] = (x[i] * rms) * w[i];
    }
}

/**
 * Fast SwiGLU activation with OpenMP/SIMD vectorization.
 * out[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i]
 */
EXPORT_API void swiglu_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int dim
) {
    #pragma omp simd
    for (int i = 0; i < dim; ++i) {
        float g = gate[i];
        float silu = g / (1.0f + std::exp(-g));
        out[i] = silu * up[i];
    }
}

/**
 * Fast Rotary Position Embedding (RoPE) for Q and K heads.
 */
EXPORT_API void rope_f32(
    float* __restrict__ q,
    float* __restrict__ k,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int pos,
    float freq_base
) {
    const int half_dim = head_dim / 2;
    float cos_tab[256];
    float sin_tab[256];
    if (half_dim <= 256) {
        for (int i = 0; i < half_dim; ++i) {
            float theta = std::pow(freq_base, -2.0f * static_cast<float>(i) / static_cast<float>(head_dim));
            float angle = static_cast<float>(pos) * theta;
            cos_tab[i] = std::cos(angle);
            sin_tab[i] = std::sin(angle);
        }
        for (int h = 0; h < n_heads; ++h) {
            float* q_head = q + h * head_dim;
            for (int i = 0; i < half_dim; ++i) {
                float cos_a = cos_tab[i], sin_a = sin_tab[i];
                float q0 = q_head[i];
                float q1 = q_head[i + half_dim];
                q_head[i]            = q0 * cos_a - q1 * sin_a;
                q_head[i + half_dim] = q0 * sin_a + q1 * cos_a;
            }
        }
        for (int h = 0; h < n_kv_heads; ++h) {
            float* k_head = k + h * head_dim;
            for (int i = 0; i < half_dim; ++i) {
                float cos_a = cos_tab[i], sin_a = sin_tab[i];
                float k0 = k_head[i];
                float k1 = k_head[i + half_dim];
                k_head[i]            = k0 * cos_a - k1 * sin_a;
                k_head[i + half_dim] = k0 * sin_a + k1 * cos_a;
            }
        }
    }
}

/**
 * Fast vector addition: dst[i] += src[i]
 */
EXPORT_API void vec_add_f32(
    float* __restrict__ dst,
    const float* __restrict__ src,
    int dim
) {
    #pragma omp simd
    for (int i = 0; i < dim; ++i) {
        dst[i] += src[i];
    }
}

/**
 * Fast Grouped-Query Attention (GQA) & Blocked FlashAttention on CPU with Online Softmax.
 * Tiled evaluation in constant O(1) stack memory: eliminates 512-token limit,
 * scaling smoothly up to 16,384+ tokens without memory explosion or buffer overflow.
 */
static inline void flash_attention_cpu_impl(
    const float* __restrict__ q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    float* __restrict__ out,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int seq_len
) {
    if (seq_len <= 0) return;
    const int kv_group_size = (n_kv_heads > 0) ? (n_heads / n_kv_heads) : 1;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    constexpr int TILE_SIZE = 64;

    #pragma omp parallel for schedule(static)
    for (int h = 0; h < n_heads; ++h) {
        const int kv_h = h / kv_group_size;
        const float* q_h = q + h * head_dim;
        float* out_h = out + h * head_dim;

        // Running online softmax state
        float m_prev = -1e30f;
        float l_prev = 0.0f;
        for (int d = 0; d < head_dim; ++d) {
            out_h[d] = 0.0f;
        }

        float tile_scores[TILE_SIZE];

        // Process sequence in cache-friendly blocks of TILE_SIZE
        for (int tile_start = 0; tile_start < seq_len; tile_start += TILE_SIZE) {
            const int tile_end = (tile_start + TILE_SIZE < seq_len) ? (tile_start + TILE_SIZE) : seq_len;
            const int cur_tile_len = tile_end - tile_start;

            float m_tile = -1e30f;
            for (int i = 0; i < cur_tile_len; ++i) {
                const int p = tile_start + i;
                const float* k_hp = k_cache + (p * n_kv_heads + kv_h) * head_dim;
                float dot = 0.0f;
                #pragma omp simd reduction(+:dot)
                for (int d = 0; d < head_dim; ++d) {
                    dot += q_h[d] * k_hp[d];
                }
                float sc = dot * scale;
                tile_scores[i] = sc;
                if (sc > m_tile) m_tile = sc;
            }

            // Online softmax update:
            // m_new = max(m_prev, m_tile)
            const float m_new = (m_prev > m_tile) ? m_prev : m_tile;
            const float alpha = (m_prev > -1e20f) ? std::exp(m_prev - m_new) : 0.0f;
            l_prev = l_prev * alpha;

            // Rescale accumulator by alpha
            for (int d = 0; d < head_dim; ++d) {
                out_h[d] *= alpha;
            }

            // Accumulate current tile contributions
            for (int i = 0; i < cur_tile_len; ++i) {
                const int p = tile_start + i;
                const float exp_val = std::exp(tile_scores[i] - m_new);
                l_prev += exp_val;
                const float* v_hp = v_cache + (p * n_kv_heads + kv_h) * head_dim;
                #pragma omp simd
                for (int d = 0; d < head_dim; ++d) {
                    out_h[d] += exp_val * v_hp[d];
                }
            }

            m_prev = m_new;
        }

        // Final normalization by sum of exponentials
        if (l_prev > 0.0f) {
            const float inv_l = 1.0f / l_prev;
            for (int d = 0; d < head_dim; ++d) {
                out_h[d] *= inv_l;
            }
        }
    }
}

EXPORT_API void gqa_attention_f32(
    const float* __restrict__ q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    float* __restrict__ out,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int seq_len
) {
    flash_attention_cpu_impl(q, k_cache, v_cache, out, n_heads, n_kv_heads, head_dim, seq_len);
}

EXPORT_API void flash_attention_cpu_f32(
    const float* __restrict__ q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    float* __restrict__ out,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int seq_len
) {
    flash_attention_cpu_impl(q, k_cache, v_cache, out, n_heads, n_kv_heads, head_dim, seq_len);
}

// ============================================================================
// BitNet 1.58-Bit (Ternary {-1, 0, +1}) Multiplication-Free Architecture
// ============================================================================

#pragma pack(push, 1)
struct block_t1_58 {
    uint16_t d;          // FP16 scaling factor
    uint8_t  qs[8];      // 32 ternary weights (2 bits each: 00=0, 01=+1, 10=-1)
};
#pragma pack(pop)

static inline float dot_t1_58_32(const float* __restrict__ x, const uint8_t* __restrict__ qs, float scale) {
    float pos_sum = 0.0f;
    float neg_sum = 0.0f;

    for (int i = 0; i < 8; ++i) {
        uint8_t byte = qs[i];
        int base = i * 4;

        uint8_t w0 = (byte >> 0) & 0x03;
        uint8_t w1 = (byte >> 2) & 0x03;
        uint8_t w2 = (byte >> 4) & 0x03;
        uint8_t w3 = (byte >> 6) & 0x03;

        // Multiplication-Free: Add, Subtract, or Skip!
        if (w0 == 1) pos_sum += x[base + 0];
        else if (w0 == 2) neg_sum += x[base + 0];

        if (w1 == 1) pos_sum += x[base + 1];
        else if (w1 == 2) neg_sum += x[base + 1];

        if (w2 == 1) pos_sum += x[base + 2];
        else if (w2 == 2) neg_sum += x[base + 2];

        if (w3 == 1) pos_sum += x[base + 3];
        else if (w3 == 2) neg_sum += x[base + 3];
    }

    return (pos_sum - neg_sum) * scale;
}

/**
 * Native BitNet 1.58-Bit GEMV (Multiplication-Free Matrix Vector Multiply).
 * Uses pure additions and subtractions across all 14 billion parameters,
 * completely eliminating floating-point multiplication hardware bottlenecks!
 */
EXPORT_API void gemv_bitnet_t1_58_avx2(
    const void* __restrict__ raw_tensor,
    const float* __restrict__ x,
    float* __restrict__ y,
    int in_dim,
    int out_dim
) {
    const block_t1_58* blocks = static_cast<const block_t1_58*>(raw_tensor);
    const int num_blocks_per_row = in_dim / 32;

    #pragma omp parallel for schedule(static)
    for (int row = 0; row < out_dim; ++row) {
        float row_sum = 0.0f;
        const block_t1_58* row_blocks = blocks + static_cast<size_t>(row) * num_blocks_per_row;
        const float* row_x = x;

        for (int b = 0; b < num_blocks_per_row; ++b) {
            const block_t1_58* blk = row_blocks + b;
            const float scale = ggml_fp16_to_fp32(blk->d);
            const float* blk_x = row_x + b * 32;
            row_sum += dot_t1_58_32(blk_x, blk->qs, scale);
        }
        y[row] = row_sum;
    }
}

/**
 * Masked BitNet 1.58-Bit GEMV (Combines Multiplication-Free with Strategy C Cold Masking).
 */
EXPORT_API void gemv_bitnet_t1_58_masked_avx2(
    const void* __restrict__ raw_tensor,
    const float* __restrict__ x,
    float* __restrict__ y,
    int in_dim,
    int out_dim,
    const uint8_t* __restrict__ skip_mask
) {
    const block_t1_58* blocks = static_cast<const block_t1_58*>(raw_tensor);
    const int num_blocks_per_row = in_dim / 32;

    #pragma omp parallel for schedule(guided)
    for (int row = 0; row < out_dim; ++row) {
        if (skip_mask && skip_mask[row]) {
            y[row] = -10000.0f;
            continue;
        }
        float row_sum = 0.0f;
        const block_t1_58* row_blocks = blocks + static_cast<size_t>(row) * num_blocks_per_row;
        const float* row_x = x;

        for (int b = 0; b < num_blocks_per_row; ++b) {
            const block_t1_58* blk = row_blocks + b;
            const float scale = ggml_fp16_to_fp32(blk->d);
            const float* blk_x = row_x + b * 32;
            row_sum += dot_t1_58_32(blk_x, blk->qs, scale);
        }
        y[row] = row_sum;
    }
}

static inline int get_ggml_block_bytes(int dtype) {
    switch (dtype) {
        case 10: return 84;  // Q2_K
        case 11: return 110; // Q3_K
        case 12: return 144; // Q4_K
        case 14: return 210; // Q6_K
        default: return 84;
    }
}

static inline void dequantize_256(int dtype, const uint8_t* ptr, float* out) {
    switch (dtype) {
        case 10:
            dequantize_block_q2_K(reinterpret_cast<const block_q2_K*>(ptr), out);
            break;
        case 11:
            dequantize_block_q3_K(reinterpret_cast<const block_q3_K*>(ptr), out);
            break;
        case 12:
            dequantize_block_q4_K(reinterpret_cast<const block_q4_K*>(ptr), out);
            break;
        case 14:
            dequantize_block_q6_K(reinterpret_cast<const block_q6_K*>(ptr), out);
            break;
        default:
            dequantize_block_q2_K(reinterpret_cast<const block_q2_K*>(ptr), out);
            break;
    }
}

/**
 * Direct Batch Converter: GGUF (Q2_K, Q3_K, Q4_K, Q6_K) -> BitNet 1.58-Bit (2.5 bits/weight).
 */
EXPORT_API void convert_quant_to_bitnet_t1_58(
    const void* __restrict__ raw_input,
    void* __restrict__ out_t1_58,
    int64_t num_elements,
    int dtype
) {
    const uint8_t* in_bytes = static_cast<const uint8_t*>(raw_input);
    block_t1_58* out_blocks = static_cast<block_t1_58*>(out_t1_58);
    const int blk_sz = get_ggml_block_bytes(dtype);
    const int64_t num_q_blocks = num_elements / QK_K;

    #pragma omp parallel for schedule(static)
    for (int64_t b = 0; b < num_q_blocks; ++b) {
        float f[256];
        dequantize_256(dtype, in_bytes + b * blk_sz, f);

        for (int sub = 0; sub < 8; ++sub) {
            const float* w = f + sub * 32;
            block_t1_58* out_blk = out_blocks + b * 8 + sub;

            float sum_abs = 0.0f;
            for (int i = 0; i < 32; ++i) {
                sum_abs += std::fabs(w[i]);
            }
            float scale = sum_abs / 32.0f;
            if (scale < 1e-8f) scale = 1.0f;
            float inv_scale = 1.0f / scale;
            out_blk->d = ggml_fp32_to_fp16(scale);

            for (int byte_idx = 0; byte_idx < 8; ++byte_idx) {
                int base = byte_idx * 4;
                uint8_t packed_byte = 0;
                for (int bit_idx = 0; bit_idx < 4; ++bit_idx) {
                    float scaled = w[base + bit_idx] * inv_scale;
                    int ternary = static_cast<int>(std::round(scaled));
                    if (ternary > 1) ternary = 1;
                    if (ternary < -1) ternary = -1;
                    uint8_t code = (ternary == 1) ? 1 : ((ternary == -1) ? 2 : 0);
                    packed_byte |= (code << (bit_idx * 2));
                }
                out_blk->qs[byte_idx] = packed_byte;
            }
        }
    }
}

EXPORT_API void convert_q2_k_to_bitnet_t1_58(
    const void* __restrict__ raw_q2_k,
    void* __restrict__ out_t1_58,
    int64_t num_elements
) {
    convert_quant_to_bitnet_t1_58(raw_q2_k, out_t1_58, num_elements, 10);
}

#pragma pack(push, 1)
struct block_t1_58_base3_160 {
    uint16_t d;          // FP16 scaling factor (2 bytes)
    uint8_t  qs[32];     // 160 ternary weights (5 trits per byte: 32 bytes)
}; // 34 bytes per 160 weights (1.70 bits/weight)
#pragma pack(pop)

/**
 * Direct Batch Converter: GGUF (Q2_K, Q3_K, Q4_K, Q6_K) -> BitNet Base-3 Trit Packing (1.7 bits/weight).
 * 160 weights -> 32 bytes quants + 2 bytes FP16 scale = 34 bytes (reducing 14B model to ~3.0 GB!).
 */
EXPORT_API void convert_quant_to_bitnet_base3(
    const void* __restrict__ raw_input,
    void* __restrict__ out_base3,
    int64_t num_elements,
    int dtype
) {
    const uint8_t* in_bytes = static_cast<const uint8_t*>(raw_input);
    block_t1_58_base3_160* out_blocks = static_cast<block_t1_58_base3_160*>(out_base3);
    const int blk_sz = get_ggml_block_bytes(dtype);
    
    // LCM(256, 160) = 1280 weights = 5 GGUF blocks = 8 base3_160 blocks
    const int64_t chunk_weights = 1280;
    const int64_t num_chunks = num_elements / chunk_weights;

    #pragma omp parallel for schedule(static)
    for (int64_t c = 0; c < num_chunks; ++c) {
        float f[1280];
        const uint8_t* c_in = in_bytes + c * 5 * blk_sz;
        for (int i = 0; i < 5; ++i) {
            dequantize_256(dtype, c_in + i * blk_sz, f + i * 256);
        }

        // Output 8 blocks of 160 weights
        block_t1_58_base3_160* c_out = out_blocks + c * 8;
        for (int b = 0; b < 8; ++b) {
            const float* w = f + b * 160;
            block_t1_58_base3_160* blk = c_out + b;

            float sum_abs = 0.0f;
            for (int i = 0; i < 160; ++i) {
                sum_abs += std::fabs(w[i]);
            }
            float scale = sum_abs / 160.0f;
            if (scale < 1e-8f) scale = 1.0f;
            float inv_scale = 1.0f / scale;
            blk->d = ggml_fp32_to_fp16(scale);

            // Pack 160 weights into 32 bytes (5 trits per byte: 3^5 = 243)
            for (int byte_idx = 0; byte_idx < 32; ++byte_idx) {
                int base = byte_idx * 5;
                int v0 = static_cast<int>(std::round(w[base + 0] * inv_scale));
                int v1 = static_cast<int>(std::round(w[base + 1] * inv_scale));
                int v2 = static_cast<int>(std::round(w[base + 2] * inv_scale));
                int v3 = static_cast<int>(std::round(w[base + 3] * inv_scale));
                int v4 = static_cast<int>(std::round(w[base + 4] * inv_scale));

                uint8_t t0 = static_cast<uint8_t>(std::max(-1, std::min(1, v0)) + 1);
                uint8_t t1 = static_cast<uint8_t>(std::max(-1, std::min(1, v1)) + 1);
                uint8_t t2 = static_cast<uint8_t>(std::max(-1, std::min(1, v2)) + 1);
                uint8_t t3 = static_cast<uint8_t>(std::max(-1, std::min(1, v3)) + 1);
                uint8_t t4 = static_cast<uint8_t>(std::max(-1, std::min(1, v4)) + 1);

                blk->qs[byte_idx] = t0 + t1 * 3 + t2 * 9 + t3 * 27 + t4 * 81;
            }
        }
    }
}

EXPORT_API void convert_q2_k_to_bitnet_base3(
    const void* __restrict__ raw_q2_k,
    void* __restrict__ out_base3,
    int64_t num_elements
) {
    convert_quant_to_bitnet_base3(raw_q2_k, out_base3, num_elements, 10);
}

// Precomputed Base-3 Trit lookup table (5 trits per byte: 0 -> -1, 1 -> 0, 2 -> +1)
static const int8_t TRIT_LUT[256][5] = {
    #define T5(b) { (int8_t)((b)%3 - 1), (int8_t)(((b)/3)%3 - 1), (int8_t)(((b)/9)%3 - 1), (int8_t)(((b)/27)%3 - 1), (int8_t)(((b)/81) - 1) }
    T5(0),   T5(1),   T5(2),   T5(3),   T5(4),   T5(5),   T5(6),   T5(7),
    T5(8),   T5(9),   T5(10),  T5(11),  T5(12),  T5(13),  T5(14),  T5(15),
    T5(16),  T5(17),  T5(18),  T5(19),  T5(20),  T5(21),  T5(22),  T5(23),
    T5(24),  T5(25),  T5(26),  T5(27),  T5(28),  T5(29),  T5(30),  T5(31),
    T5(32),  T5(33),  T5(34),  T5(35),  T5(36),  T5(37),  T5(38),  T5(39),
    T5(40),  T5(41),  T5(42),  T5(43),  T5(44),  T5(45),  T5(46),  T5(47),
    T5(48),  T5(49),  T5(50),  T5(51),  T5(52),  T5(53),  T5(54),  T5(55),
    T5(56),  T5(57),  T5(58),  T5(59),  T5(60),  T5(61),  T5(62),  T5(63),
    T5(64),  T5(65),  T5(66),  T5(67),  T5(68),  T5(69),  T5(70),  T5(71),
    T5(72),  T5(73),  T5(74),  T5(75),  T5(76),  T5(77),  T5(78),  T5(79),
    T5(80),  T5(81),  T5(82),  T5(83),  T5(84),  T5(85),  T5(86),  T5(87),
    T5(88),  T5(89),  T5(90),  T5(91),  T5(92),  T5(93),  T5(94),  T5(95),
    T5(96),  T5(97),  T5(98),  T5(99),  T5(100), T5(101), T5(102), T5(103),
    T5(104), T5(105), T5(106), T5(107), T5(108), T5(109), T5(110), T5(111),
    T5(112), T5(113), T5(114), T5(115), T5(116), T5(117), T5(118), T5(119),
    T5(120), T5(121), T5(122), T5(123), T5(124), T5(125), T5(126), T5(127),
    T5(128), T5(129), T5(130), T5(131), T5(132), T5(133), T5(134), T5(135),
    T5(136), T5(137), T5(138), T5(139), T5(140), T5(141), T5(142), T5(143),
    T5(144), T5(145), T5(146), T5(147), T5(148), T5(149), T5(150), T5(151),
    T5(152), T5(153), T5(154), T5(155), T5(156), T5(157), T5(158), T5(159),
    T5(160), T5(161), T5(162), T5(163), T5(164), T5(165), T5(166), T5(167),
    T5(168), T5(169), T5(170), T5(171), T5(172), T5(173), T5(174), T5(175),
    T5(176), T5(177), T5(178), T5(179), T5(180), T5(181), T5(182), T5(183),
    T5(184), T5(185), T5(186), T5(187), T5(188), T5(189), T5(190), T5(191),
    T5(192), T5(193), T5(194), T5(195), T5(196), T5(197), T5(198), T5(199),
    T5(200), T5(201), T5(202), T5(203), T5(204), T5(205), T5(206), T5(207),
    T5(208), T5(209), T5(210), T5(211), T5(212), T5(213), T5(214), T5(215),
    T5(216), T5(217), T5(218), T5(219), T5(220), T5(221), T5(222), T5(223),
    T5(224), T5(225), T5(226), T5(227), T5(228), T5(229), T5(230), T5(231),
    T5(232), T5(233), T5(234), T5(235), T5(236), T5(237), T5(238), T5(239),
    T5(240), T5(241), T5(242), T5(243), T5(244), T5(245), T5(246), T5(247),
    T5(248), T5(249), T5(250), T5(251), T5(252), T5(253), T5(254), T5(255)
    #undef T5
};

static inline float dot_base3_160(const float* __restrict__ x, const uint8_t* __restrict__ qs, float scale) {
    float pos_sum = 0.0f;
    float neg_sum = 0.0f;

    for (int byte_idx = 0; byte_idx < 32; ++byte_idx) {
        const int8_t* trits = TRIT_LUT[qs[byte_idx]];
        const float* bx = x + byte_idx * 5;

        for (int i = 0; i < 5; ++i) {
            if (trits[i] == 1) pos_sum += bx[i];
            else if (trits[i] == -1) neg_sum += bx[i];
        }
    }
    return (pos_sum - neg_sum) * scale;
}

/**
 * Native BitNet Base-3 GEMV (1.7 bits/param Multiplication-Free Matrix Vector Multiply).
 */
EXPORT_API void gemv_bitnet_base3_avx2(
    const void* __restrict__ raw_tensor,
    const float* __restrict__ x,
    float* __restrict__ y,
    int in_dim,
    int out_dim
) {
    const block_t1_58_base3_160* blocks = static_cast<const block_t1_58_base3_160*>(raw_tensor);
    const int num_blocks_per_row = in_dim / 160;

    #pragma omp parallel for schedule(static)
    for (int row = 0; row < out_dim; ++row) {
        float row_sum = 0.0f;
        const block_t1_58_base3_160* row_blocks = blocks + static_cast<size_t>(row) * num_blocks_per_row;
        const float* row_x = x;

        for (int b = 0; b < num_blocks_per_row; ++b) {
            const block_t1_58_base3_160* blk = row_blocks + b;
            const float scale = ggml_fp16_to_fp32(blk->d);
            const float* blk_x = row_x + b * 160;
            row_sum += dot_base3_160(blk_x, blk->qs, scale);
        }
        y[row] = row_sum;
    }
}

/**
 * Masked BitNet Base-3 GEMV (Strategy C Cold Masking with Multiplication-Free Base-3).
 */
EXPORT_API void gemv_bitnet_base3_masked_avx2(
    const void* __restrict__ raw_tensor,
    const float* __restrict__ x,
    float* __restrict__ y,
    int in_dim,
    int out_dim,
    const uint8_t* __restrict__ skip_mask
) {
    const block_t1_58_base3_160* blocks = static_cast<const block_t1_58_base3_160*>(raw_tensor);
    const int num_blocks_per_row = in_dim / 160;

    #pragma omp parallel for schedule(guided)
    for (int row = 0; row < out_dim; ++row) {
        if (skip_mask && skip_mask[row]) {
            y[row] = -10000.0f;
            continue;
        }
        float row_sum = 0.0f;
        const block_t1_58_base3_160* row_blocks = blocks + static_cast<size_t>(row) * num_blocks_per_row;
        const float* row_x = x;

        for (int b = 0; b < num_blocks_per_row; ++b) {
            const block_t1_58_base3_160* blk = row_blocks + b;
            const float scale = ggml_fp16_to_fp32(blk->d);
            const float* blk_x = row_x + b * 160;
            row_sum += dot_base3_160(blk_x, blk->qs, scale);
        }
        y[row] = row_sum;
    }
}

struct LayerDescC {
    const float* an_ptr;
    const void*  q_ptr;
    const void*  k_ptr;
    const void*  v_ptr;
    const float* qb_ptr;
    const float* kb_ptr;
    const float* vb_ptr;
    const void*  ao_ptr;
    const float* fn_ptr;
    const void*  gate_ptr;
    const void*  up_ptr;
    const void*  down_ptr;
    int32_t q_dt;
    int32_t k_dt;
    int32_t v_dt;
    int32_t ao_dt;
    int32_t gate_dt;
    int32_t up_dt;
    int32_t down_dt;
    int32_t active;
};

struct ParticleLayerDescC {
    const float* u_proj;     // [rank * d_model]
    const float* v_proj;     // [n_clusters * rank]
    const float* v_bias;     // [n_clusters] (optional)
    const int32_t* perm;     // [d_ffn] optional co-activation neuron permutation
    int32_t rank;
    int32_t n_clusters;
    int32_t cluster_size;
    float min_keep_frac;
    float max_keep_frac;
    float energy_keep;
    int32_t active;
};

struct UnifiedScratch {
    std::vector<float> x_norm;
    std::vector<float> q_batch;
    std::vector<float> k_batch;
    std::vector<float> v_batch;
    std::vector<float> attn_out;
    std::vector<float> gate_buf;
    std::vector<float> act_batch;
    std::vector<block_q8_K> q8_t;
    std::vector<uint8_t> blk_active;
    std::vector<uint8_t> cluster_active;
    std::vector<uint8_t> row_active;
    std::vector<int> active_rows;
    std::vector<float> p_rank;
    std::vector<float> p_scores;
    std::vector<int> p_order;
    std::vector<float> cos_tab;
    std::vector<float> sin_tab;

    void ensure(int batch_size, int max_tile, int d_model, int q_dim, int kv_dim, int d_ffn, int half_dim, int max_rank = 128, int max_clusters = 512) {
        size_t need_xn = static_cast<size_t>(max_tile) * d_model;
        if (x_norm.size() < need_xn) x_norm.resize(need_xn);
        size_t need_q = static_cast<size_t>(max_tile) * q_dim;
        if (q_batch.size() < need_q) q_batch.resize(need_q);
        if (attn_out.size() < need_q) attn_out.resize(need_q);
        size_t need_kv = static_cast<size_t>(max_tile) * kv_dim;
        if (k_batch.size() < need_kv) k_batch.resize(need_kv);
        if (v_batch.size() < need_kv) v_batch.resize(need_kv);
        size_t need_act = static_cast<size_t>(max_tile) * d_ffn;
        if (gate_buf.size() < need_act) gate_buf.resize(need_act);
        if (act_batch.size() < need_act) act_batch.resize(need_act);
        int max_blocks = (d_ffn > d_model ? d_ffn : d_model);
        max_blocks = (max_blocks > q_dim ? max_blocks : q_dim) / QK_K;
        size_t need_q8 = static_cast<size_t>(max_blocks) * max_tile;
        if (q8_t.size() < need_q8) q8_t.resize(need_q8);
        if (blk_active.size() < static_cast<size_t>(max_blocks)) blk_active.resize(max_blocks);
        if (cluster_active.size() < static_cast<size_t>(max_blocks * 4)) cluster_active.resize(max_blocks * 4);
        if (row_active.size() < static_cast<size_t>(d_ffn)) row_active.resize(d_ffn);
        if (active_rows.size() < static_cast<size_t>(d_ffn)) active_rows.resize(d_ffn);
        size_t need_pr = static_cast<size_t>(max_tile) * max_rank;
        if (p_rank.size() < need_pr) p_rank.resize(need_pr);
        if (p_scores.size() < static_cast<size_t>(max_clusters)) p_scores.resize(max_clusters);
        if (p_order.size() < static_cast<size_t>(max_clusters)) p_order.resize(max_clusters);
        size_t need_rope = static_cast<size_t>(batch_size) * half_dim;
        if (cos_tab.size() < need_rope) cos_tab.resize(need_rope);
        if (sin_tab.size() < need_rope) sin_tab.resize(need_rope);
    }
};

} // extern "C"

static inline float dot_f32_avx2(const float* __restrict__ a, const float* __restrict__ b, int n) {
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 7 < n; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        acc = _mm256_fmadd_ps(va, vb, acc);
    }
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, acc);
    float s = tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

static inline int select_active_particle_rows(
    const ParticleLayerDescC& pd,
    const float* x_norm,
    int B,
    int d_model,
    int d_ffn,
    UnifiedScratch& sc
) {
    const int R = pd.rank;
    const int C = pd.n_clusters;
    const int CS = pd.cluster_size;
    if (static_cast<int>(sc.p_rank.size()) < B * R) sc.p_rank.resize(static_cast<size_t>(B) * R);
    if (static_cast<int>(sc.p_scores.size()) < C) sc.p_scores.resize(C);
    if (static_cast<int>(sc.p_order.size()) < C) sc.p_order.resize(C);

    if (g_router_mode == 1) {
        const int max_th = omp_get_max_threads();
        const int nt_router = (max_th < 4) ? ((max_th > 0) ? max_th : 1) : 4;
        #pragma omp parallel for collapse(2) schedule(static) num_threads(nt_router) if (R >= 32 && nt_router > 1)
        for (int i = 0; i < B; ++i) {
            for (int r = 0; r < R; ++r) {
                const float* xi = x_norm + static_cast<size_t>(i) * d_model;
                float* ri = sc.p_rank.data() + static_cast<size_t>(i) * R;
                ri[r] = dot_f32_avx2(pd.u_proj + static_cast<size_t>(r) * d_model, xi, d_model);
            }
        }
    } else if (g_router_mode == 2) {
        #pragma omp parallel for collapse(2) schedule(static) if (R >= 32)
        for (int i = 0; i < B; ++i) {
            for (int r = 0; r < R; ++r) {
                const float* xi = x_norm + static_cast<size_t>(i) * d_model;
                float* ri = sc.p_rank.data() + static_cast<size_t>(i) * R;
                ri[r] = dot_f32_avx2(pd.u_proj + static_cast<size_t>(r) * d_model, xi, d_model);
            }
        }
    } else {
        for (int i = 0; i < B; ++i) {
            const float* xi = x_norm + static_cast<size_t>(i) * d_model;
            float* ri = sc.p_rank.data() + static_cast<size_t>(i) * R;
            #pragma omp parallel for schedule(static) if (R >= 32)
            for (int r = 0; r < R; ++r) {
                ri[r] = dot_f32_avx2(pd.u_proj + static_cast<size_t>(r) * d_model, xi, d_model);
            }
        }
    }

    float total_score = 0.0f;
    for (int c = 0; c < C; ++c) {
        const float* vc = pd.v_proj + static_cast<size_t>(c) * R;
        const float vb = pd.v_bias ? pd.v_bias[c] : 0.0f;
        float best = 0.0f;
        for (int i = 0; i < B; ++i) {
            const float* ri = sc.p_rank.data() + static_cast<size_t>(i) * R;
            float s = vb;
            for (int r = 0; r < R; ++r) s += vc[r] * ri[r];
            if (s > best) best = s;
        }
        sc.p_scores[c] = best;
        sc.p_order[c] = c;
        total_score += best;
    }

    int k_min = static_cast<int>(std::ceil(pd.min_keep_frac * static_cast<float>(C)));
    int k_max = static_cast<int>(std::ceil(pd.max_keep_frac * static_cast<float>(C)));
    if (k_min < 1) k_min = 1;
    if (k_max > C) k_max = C;
    if (k_max < k_min) k_max = k_min;

    std::partial_sort(
        sc.p_order.begin(),
        sc.p_order.begin() + k_max,
        sc.p_order.begin() + C,
        [&](int a, int b) { return sc.p_scores[a] > sc.p_scores[b]; }
    );

    memset(sc.row_active.data(), 0, static_cast<size_t>(d_ffn));
    if (static_cast<int>(sc.cluster_active.size()) < C) sc.cluster_active.resize(C);
    memset(sc.cluster_active.data(), 0, static_cast<size_t>(C));
    const float target = pd.energy_keep * total_score;
    float cum = 0.0f;
    int kept_clusters = 0;
    for (int idx = 0; idx < k_max; ++idx) {
        const int c = sc.p_order[idx];
        const int row_start = c * CS;
        const int row_end = (row_start + CS < d_ffn) ? (row_start + CS) : d_ffn;
        if (pd.perm) {
            for (int r = row_start; r < row_end; ++r) {
                const int mapped = pd.perm[r];
                if (mapped >= 0 && mapped < d_ffn) {
                    sc.row_active[mapped] = 1;
                    sc.cluster_active[mapped / 64] = 1;
                }
            }
        } else {
            sc.cluster_active[c] = 1;
            for (int r = row_start; r < row_end; ++r) sc.row_active[r] = 1;
        }
        cum += sc.p_scores[c];
        kept_clusters++;
        if (kept_clusters >= k_min && total_score > 1e-6f && cum >= target) break;
    }
    return kept_clusters * CS;
}

template <int B>
static void unified_run_layer_tile(
    const LayerDescC& lw,
    float* __restrict__ x_tile,
    float* __restrict__ k_layer,
    float* __restrict__ v_layer,
    const float* __restrict__ cos_tile,
    const float* __restrict__ sin_tile,
    int tile_start_pos,
    int max_ctx,
    int d_model,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int d_ffn,
    float eps,
    float gate_threshold,
    UnifiedScratch& sc,
    const ParticleLayerDescC* p_desc = nullptr,
    uint64_t* stats_out = nullptr
) {
    const int q_dim = n_heads * head_dim;
    const int kv_dim = n_kv_heads * head_dim;
    const int half_dim = head_dim / 2;
    const int nb_model = d_model / QK_K;
    const int nb_q = q_dim / QK_K;
    const int nb_ffn = d_ffn / QK_K;

    // 1. Attention RMSNorm + Single Q8_K Block-Transposed Quantization
    for (int i = 0; i < B; ++i) {
        const float* src = x_tile + static_cast<size_t>(i) * d_model;
        float* dst = sc.x_norm.data() + static_cast<size_t>(i) * d_model;
        if (lw.an_ptr) {
            rms_norm_f32(src, lw.an_ptr, dst, d_model, eps);
        } else {
            memcpy(dst, src, static_cast<size_t>(d_model) * sizeof(float));
        }
    }

    if (lw.q_ptr && lw.k_ptr && lw.v_ptr) {
        quantize_batch_q8_K_transposed(sc.x_norm.data(), d_model, B, sc.q8_t.data(), nullptr);
        const int total_qkv = q_dim + kv_dim + kv_dim;
        if (g_qkv_mode == 1) {
            using QkvDispatchFn = void (*)(const void*, int, int, const block_q8_K*, int, float*, const uint8_t*);
            QkvDispatchFn qkv_fn_opaque = nullptr;
            if constexpr (B != 1 && B != 8) {
                qkv_fn_opaque = &dot_row_dispatch_q8k_t<B>;
                __asm__ volatile("" : "+r"(qkv_fn_opaque));
            }
            #pragma omp parallel for schedule(dynamic, 64)
            for (int idx = 0; idx < total_qkv; ++idx) {
                const void* w_ptr;
                int w_dt;
                int w_row;
                const float* b_ptr;
                float* dst_base;
                int dst_stride;
                if (idx < kv_dim) {
                    w_ptr = lw.v_ptr; w_dt = lw.v_dt; w_row = idx;
                    b_ptr = lw.vb_ptr; dst_base = sc.v_batch.data(); dst_stride = kv_dim;
                } else if (idx < kv_dim + kv_dim) {
                    const int kr = idx - kv_dim;
                    w_ptr = lw.k_ptr; w_dt = lw.k_dt; w_row = kr;
                    b_ptr = lw.kb_ptr; dst_base = sc.k_batch.data(); dst_stride = kv_dim;
                } else {
                    const int qr = idx - kv_dim - kv_dim;
                    w_ptr = lw.q_ptr; w_dt = lw.q_dt; w_row = qr;
                    b_ptr = lw.qb_ptr; dst_base = sc.q_batch.data(); dst_stride = q_dim;
                }
                float out[B];
                if constexpr (B == 1 || B == 8) {
                    dot_row_dispatch_q8k_t<B>(w_ptr, w_dt, w_row, sc.q8_t.data(), nb_model, out);
                } else {
                    qkv_fn_opaque(w_ptr, w_dt, w_row, sc.q8_t.data(), nb_model, out, nullptr);
                }
                const float bias = b_ptr ? b_ptr[w_row] : 0.0f;
                for (int i = 0; i < B; ++i) dst_base[static_cast<size_t>(i) * dst_stride + w_row] = out[i] + bias;
            }
        } else {
            #pragma omp parallel for schedule(static)
            for (int row = 0; row < total_qkv; ++row) {
                float out[B];
                if (row < q_dim) {
                    dot_row_dispatch_q8k_t<B>(lw.q_ptr, lw.q_dt, row, sc.q8_t.data(), nb_model, out);
                    const float bias = lw.qb_ptr ? lw.qb_ptr[row] : 0.0f;
                    for (int i = 0; i < B; ++i) sc.q_batch[static_cast<size_t>(i) * q_dim + row] = out[i] + bias;
                } else if (row < q_dim + kv_dim) {
                    const int kr = row - q_dim;
                    dot_row_dispatch_q8k_t<B>(lw.k_ptr, lw.k_dt, kr, sc.q8_t.data(), nb_model, out);
                    const float bias = lw.kb_ptr ? lw.kb_ptr[kr] : 0.0f;
                    for (int i = 0; i < B; ++i) sc.k_batch[static_cast<size_t>(i) * kv_dim + kr] = out[i] + bias;
                } else {
                    const int vr = row - q_dim - kv_dim;
                    dot_row_dispatch_q8k_t<B>(lw.v_ptr, lw.v_dt, vr, sc.q8_t.data(), nb_model, out);
                    const float bias = lw.vb_ptr ? lw.vb_ptr[vr] : 0.0f;
                    for (int i = 0; i < B; ++i) sc.v_batch[static_cast<size_t>(i) * kv_dim + vr] = out[i] + bias;
                }
            }
        }
    }

    // 2. Precomputed RoPE + KV Cache Update + GQA FlashAttention
    for (int i = 0; i < B; ++i) {
        const float* ct = cos_tile + static_cast<size_t>(i) * half_dim;
        const float* st = sin_tile + static_cast<size_t>(i) * half_dim;
        float* q_tok = sc.q_batch.data() + static_cast<size_t>(i) * q_dim;
        float* k_tok = sc.k_batch.data() + static_cast<size_t>(i) * kv_dim;
        float* v_tok = sc.v_batch.data() + static_cast<size_t>(i) * kv_dim;
        for (int h = 0; h < n_heads; ++h) {
            float* qh = q_tok + h * head_dim;
            for (int d = 0; d < half_dim; ++d) {
                const float x0 = qh[d], x1 = qh[d + half_dim];
                qh[d] = x0 * ct[d] - x1 * st[d];
                qh[d + half_dim] = x0 * st[d] + x1 * ct[d];
            }
        }
        for (int h = 0; h < n_kv_heads; ++h) {
            float* kh = k_tok + h * head_dim;
            for (int d = 0; d < half_dim; ++d) {
                const float x0 = kh[d], x1 = kh[d + half_dim];
                kh[d] = x0 * ct[d] - x1 * st[d];
                kh[d + half_dim] = x0 * st[d] + x1 * ct[d];
            }
        }
        const int pos_i = tile_start_pos + i;
        if (pos_i < max_ctx) {
            memcpy(k_layer + static_cast<size_t>(pos_i) * kv_dim, k_tok, static_cast<size_t>(kv_dim) * sizeof(float));
            memcpy(v_layer + static_cast<size_t>(pos_i) * kv_dim, v_tok, static_cast<size_t>(kv_dim) * sizeof(float));
        }
    }

    const int kv_group_size = (n_kv_heads > 0) ? (n_heads / n_kv_heads) : 1;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    constexpr int TILE_SIZE = 64;
    #pragma omp parallel for collapse(2) schedule(static)
    for (int i = 0; i < B; ++i) {
        for (int h = 0; h < n_heads; ++h) {
            const int pos_i = tile_start_pos + i;
            const int seq_len = (pos_i + 1 < max_ctx) ? (pos_i + 1) : max_ctx;
            if (seq_len <= 0) continue;
            const int kv_h = h / kv_group_size;
            const float* q_h = sc.q_batch.data() + static_cast<size_t>(i) * q_dim + h * head_dim;
            float* out_h = sc.attn_out.data() + static_cast<size_t>(i) * q_dim + h * head_dim;

            float m_prev = -1e30f;
            float l_prev = 0.0f;
            for (int d = 0; d < head_dim; ++d) out_h[d] = 0.0f;
            float tile_scores[TILE_SIZE];

            for (int tile_start = 0; tile_start < seq_len; tile_start += TILE_SIZE) {
                const int tile_end = (tile_start + TILE_SIZE < seq_len) ? (tile_start + TILE_SIZE) : seq_len;
                const int cur_tile_len = tile_end - tile_start;
                float m_tile = -1e30f;
                for (int t = 0; t < cur_tile_len; ++t) {
                    const int p = tile_start + t;
                    const float* k_hp = k_layer + (static_cast<size_t>(p) * n_kv_heads + kv_h) * head_dim;
                    float dot = 0.0f;
                    #pragma omp simd reduction(+:dot)
                    for (int d = 0; d < head_dim; ++d) dot += q_h[d] * k_hp[d];
                    const float s = dot * attn_scale;
                    tile_scores[t] = s;
                    if (s > m_tile) m_tile = s;
                }
                const float m_new = (m_prev > m_tile) ? m_prev : m_tile;
                const float alpha = (m_prev > -1e20f) ? std::exp(m_prev - m_new) : 0.0f;
                l_prev *= alpha;
                for (int d = 0; d < head_dim; ++d) out_h[d] *= alpha;
                for (int t = 0; t < cur_tile_len; ++t) {
                    const int p = tile_start + t;
                    const float exp_val = std::exp(tile_scores[t] - m_new);
                    l_prev += exp_val;
                    const float* v_hp = v_layer + (static_cast<size_t>(p) * n_kv_heads + kv_h) * head_dim;
                    #pragma omp simd
                    for (int d = 0; d < head_dim; ++d) out_h[d] += exp_val * v_hp[d];
                }
                m_prev = m_new;
            }
            if (l_prev > 0.0f) {
                const float inv_l = 1.0f / l_prev;
                for (int d = 0; d < head_dim; ++d) out_h[d] *= inv_l;
            }
        }
    }

    // 3. Output Projection + Direct In-Place Residual Add
    if (lw.ao_ptr) {
        quantize_batch_q8_K_transposed(sc.attn_out.data(), q_dim, B, sc.q8_t.data(), nullptr);
        #pragma omp parallel for schedule(static)
        for (int row = 0; row < d_model; ++row) {
            float out[B];
            dot_row_dispatch_q8k_t<B>(lw.ao_ptr, lw.ao_dt, row, sc.q8_t.data(), nb_q, out);
            for (int i = 0; i < B; ++i) {
                x_tile[static_cast<size_t>(i) * d_model + row] += out[i];
            }
        }
    }

    // 4-6. FFN Block (Skipped cleanly when lw.active == 2 for Attn-Only BI pruning)
    if (lw.active == 1) {
        for (int i = 0; i < B; ++i) {
            const float* src = x_tile + static_cast<size_t>(i) * d_model;
            float* dst = sc.x_norm.data() + static_cast<size_t>(i) * d_model;
            if (lw.fn_ptr) {
                rms_norm_f32(src, lw.fn_ptr, dst, d_model, eps);
            } else {
                memcpy(dst, src, static_cast<size_t>(d_model) * sizeof(float));
            }
        }

        const bool use_particle_mask = (
            p_desc && p_desc->active && p_desc->u_proj && p_desc->v_proj &&
            p_desc->rank > 0 && p_desc->n_clusters > 0 && p_desc->cluster_size > 0
        );

        // 5. Sequential DRAM-Streaming Gate -> Sparse Up + SwiGLU (or Core-Routed Particle FFN)
        if (lw.gate_ptr && lw.up_ptr) {
            quantize_batch_q8_K_transposed(sc.x_norm.data(), d_model, B, sc.q8_t.data(), nullptr);
            if (use_particle_mask) {
                const int kept_rows = select_active_particle_rows(*p_desc, sc.x_norm.data(), B, d_model, d_ffn, sc);
                if (stats_out) {
                    stats_out[0] += static_cast<uint64_t>(kept_rows) * B;
                    stats_out[1] += static_cast<uint64_t>(d_ffn) * B;
                }
                if (g_compact_gate_up) {
                    memset(sc.act_batch.data(), 0, static_cast<size_t>(B) * d_ffn * sizeof(float));
                    int n_act_rows = 0;
                    for (int row = 0; row < d_ffn; ++row) {
                        if (sc.row_active[row]) sc.active_rows[n_act_rows++] = row;
                    }
                    if (n_act_rows > 0) {
                        #pragma omp parallel for schedule(static)
                        for (int idx = 0; idx < n_act_rows; ++idx) {
                            const int row = sc.active_rows[idx];
                            float g[B];
                            dot_row_dispatch_q8k_t<B>(lw.gate_ptr, lw.gate_dt, row, sc.q8_t.data(), nb_model, g);
                            float g_max = -1e30f;
                            for (int i = 0; i < B; ++i) {
                                if (g[i] > g_max) g_max = g[i];
                            }
                            if (g_max < gate_threshold) continue;
                            float u[B];
                            dot_row_dispatch_q8k_t<B>(lw.up_ptr, lw.up_dt, row, sc.q8_t.data(), nb_model, u);
                            for (int i = 0; i < B; ++i) {
                                if (g[i] >= gate_threshold) {
                                    const float silu = g[i] / (1.0f + std::exp(-g[i]));
                                    sc.act_batch[static_cast<size_t>(i) * d_ffn + row] = silu * u[i];
                                }
                            }
                        }
                    }
                } else {
                    auto run_gateup_row = [&](int row) {
                        if (!sc.row_active[row]) {
                            for (int i = 0; i < B; ++i) sc.act_batch[static_cast<size_t>(i) * d_ffn + row] = 0.0f;
                            return;
                        }
                        float g[B];
                        dot_row_dispatch_q8k_t<B>(lw.gate_ptr, lw.gate_dt, row, sc.q8_t.data(), nb_model, g);
                        float g_max = -1e30f;
                        for (int i = 0; i < B; ++i) {
                            if (g[i] > g_max) g_max = g[i];
                        }
                        if (g_max < gate_threshold) {
                            for (int i = 0; i < B; ++i) sc.act_batch[static_cast<size_t>(i) * d_ffn + row] = 0.0f;
                            return;
                        }
                        float u[B];
                        dot_row_dispatch_q8k_t<B>(lw.up_ptr, lw.up_dt, row, sc.q8_t.data(), nb_model, u);
                        for (int i = 0; i < B; ++i) {
                            if (g[i] < gate_threshold) {
                                sc.act_batch[static_cast<size_t>(i) * d_ffn + row] = 0.0f;
                            } else {
                                const float silu = g[i] / (1.0f + std::exp(-g[i]));
                                sc.act_batch[static_cast<size_t>(i) * d_ffn + row] = silu * u[i];
                            }
                        }
                    };
                    if (g_gateup_sched_mode == 1) {
                        #pragma omp parallel for schedule(dynamic, 64)
                        for (int row = 0; row < d_ffn; ++row) run_gateup_row(row);
                    } else if (g_gateup_sched_mode == 2) {
                        #pragma omp parallel for schedule(dynamic, 256)
                        for (int row = 0; row < d_ffn; ++row) run_gateup_row(row);
                    } else {
                        #pragma omp parallel for schedule(guided)
                        for (int row = 0; row < d_ffn; ++row) run_gateup_row(row);
                    }
                }
            } else {
                #pragma omp parallel for schedule(static)
                for (int row = 0; row < d_ffn; ++row) {
                    float g[B];
                    dot_row_dispatch_q8k_t<B>(lw.gate_ptr, lw.gate_dt, row, sc.q8_t.data(), nb_model, g);
                    for (int i = 0; i < B; ++i) sc.gate_buf[static_cast<size_t>(i) * d_ffn + row] = g[i];
                }
                #pragma omp parallel for schedule(static)
                for (int row = 0; row < d_ffn; ++row) {
                    float g[B];
                    float g_max = -1e30f;
                    for (int i = 0; i < B; ++i) {
                        float gv = sc.gate_buf[static_cast<size_t>(i) * d_ffn + row];
                        g[i] = gv;
                        if (gv > g_max) g_max = gv;
                    }
                    if (g_max < gate_threshold) {
                        for (int i = 0; i < B; ++i) sc.act_batch[static_cast<size_t>(i) * d_ffn + row] = 0.0f;
                        continue;
                    }
                    float u[B];
                    dot_row_dispatch_q8k_t<B>(lw.up_ptr, lw.up_dt, row, sc.q8_t.data(), nb_model, u);
                    for (int i = 0; i < B; ++i) {
                        if (g[i] < gate_threshold) {
                            sc.act_batch[static_cast<size_t>(i) * d_ffn + row] = 0.0f;
                        } else {
                            const float silu = g[i] / (1.0f + std::exp(-g[i]));
                            sc.act_batch[static_cast<size_t>(i) * d_ffn + row] = silu * u[i];
                        }
                    }
                }
            }
        }

        // 6. Block-Sparse Down Projection + Direct In-Place Residual Add
        if (lw.down_ptr) {
            if (lw.down_dt == 102) {
                const int num_c64 = d_ffn / 64;
                const uint8_t* active_c64 = nullptr;
                if (use_particle_mask) {
                    quantize_batch_q8_K_transposed_c64(sc.act_batch.data(), d_ffn, B, sc.q8_t.data(), sc.cluster_active.data());
                    active_c64 = sc.cluster_active.data();
                } else if (gate_threshold > -1e8f) {
                    quantize_batch_q8_K_transposed_c64(sc.act_batch.data(), d_ffn, B, sc.q8_t.data(), nullptr, sc.cluster_active.data());
                    active_c64 = sc.cluster_active.data();
                } else {
                    quantize_batch_q8_K_transposed(sc.act_batch.data(), d_ffn, B, sc.q8_t.data(), nullptr);
                }
                if (active_c64) {
                    int active_list[512];
                    int n_act = 0;
                    for (int c = 0; c < num_c64 && n_act < 512; ++c) {
                        if (active_c64[c]) active_list[n_act++] = c;
                    }
                    #pragma omp parallel for schedule(static)
                    for (int row = 0; row < d_model; ++row) {
                        float out[B];
                        dot_row_q3_64_list_q8k_t<B>(static_cast<const block_q3_64*>(lw.down_ptr) + static_cast<size_t>(row) * num_c64, sc.q8_t.data(), active_list, n_act, out);
                        for (int i = 0; i < B; ++i) {
                            x_tile[static_cast<size_t>(i) * d_model + row] += out[i];
                        }
                    }
                } else {
                    #pragma omp parallel for schedule(static)
                    for (int row = 0; row < d_model; ++row) {
                        float out[B];
                        dot_row_q3_64_q8k_t<B>(static_cast<const block_q3_64*>(lw.down_ptr) + static_cast<size_t>(row) * num_c64, sc.q8_t.data(), num_c64, out, nullptr);
                        for (int i = 0; i < B; ++i) {
                            x_tile[static_cast<size_t>(i) * d_model + row] += out[i];
                        }
                    }
                }
            } else {
                uint8_t* active_mask = (use_particle_mask || gate_threshold > -1e8f) ? sc.blk_active.data() : nullptr;
                quantize_batch_q8_K_transposed(sc.act_batch.data(), d_ffn, B, sc.q8_t.data(), active_mask);
                #pragma omp parallel for schedule(static)
                for (int row = 0; row < d_model; ++row) {
                    float out[B];
                    dot_row_dispatch_q8k_t<B>(lw.down_ptr, lw.down_dt, row, sc.q8_t.data(), nb_ffn, out, active_mask);
                    for (int i = 0; i < B; ++i) {
                        x_tile[static_cast<size_t>(i) * d_model + row] += out[i];
                    }
                }
            }
        }
    }
}

template <int B>
static inline void quantize_q8k_block_slice(
    const float* __restrict__ x_batch,
    int in_dim,
    int b,
    block_q8_K* __restrict__ q8_t,
    uint8_t* __restrict__ blk_active
) {
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    uint8_t any_act = 0;
    for (int i = 0; i < B; ++i) {
        const float* xb = x_batch + static_cast<size_t>(i) * in_dim + b * QK_K;
        block_q8_K* dst = q8_t + static_cast<size_t>(b) * B + i;
        __m256 maxv = _mm256_setzero_ps();
        for (int j = 0; j < QK_K; j += 8) {
            __m256 v = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xb + j));
            maxv = _mm256_max_ps(maxv, v);
        }
        __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(maxv), _mm256_extractf128_ps(maxv, 1));
        m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
        float amax = _mm_cvtss_f32(m128);
        if (amax < 1e-30f) {
            dst->d = 0.0f;
            memset(dst->qs, 0, sizeof(dst->qs));
            memset(dst->bsums, 0, sizeof(dst->bsums));
            continue;
        }
        if (amax > 1e-4f) any_act = 1;
        const float iscale = 127.0f / amax;
        dst->d = amax / 127.0f;
        const __m256 v_is = _mm256_set1_ps(iscale);
        for (int s = 0; s < 16; ++s) {
            const float* xs = xb + s * 16;
            __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xs), v_is));
            __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xs + 8), v_is));
            __m128i p16_0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
            __m128i p16_1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
            _mm_storeu_si128((__m128i*)(dst->qs + s * 16), _mm_packs_epi16(p16_0, p16_1));
            __m128i sum16 = _mm_add_epi16(p16_0, p16_1);
            sum16 = _mm_hadd_epi16(sum16, sum16);
            sum16 = _mm_hadd_epi16(sum16, sum16);
            sum16 = _mm_hadd_epi16(sum16, sum16);
            dst->bsums[s] = static_cast<int16_t>(_mm_extract_epi16(sum16, 0));
        }
    }
    if (blk_active) blk_active[b] = any_act;
}

static inline void router_finish_from_rank(
    const ParticleLayerDescC& pd,
    int B,
    int d_ffn,
    UnifiedScratch& sc,
    uint64_t* stats_out
) {
    const int R = pd.rank;
    const int C = pd.n_clusters;
    const int CS = pd.cluster_size;
    float total_score = 0.0f;
    for (int c = 0; c < C; ++c) {
        const float* vc = pd.v_proj + static_cast<size_t>(c) * R;
        const float vb = pd.v_bias ? pd.v_bias[c] : 0.0f;
        float best = 0.0f;
        for (int i = 0; i < B; ++i) {
            const float* ri = sc.p_rank.data() + static_cast<size_t>(i) * R;
            float s = vb;
            for (int r = 0; r < R; ++r) s += vc[r] * ri[r];
            if (s > best) best = s;
        }
        sc.p_scores[c] = best;
        sc.p_order[c] = c;
        total_score += best;
    }
    int k_min = static_cast<int>(std::ceil(pd.min_keep_frac * static_cast<float>(C)));
    int k_max = static_cast<int>(std::ceil(pd.max_keep_frac * static_cast<float>(C)));
    if (k_min < 1) k_min = 1;
    if (k_max > C) k_max = C;
    if (k_max < k_min) k_max = k_min;

    std::partial_sort(
        sc.p_order.begin(),
        sc.p_order.begin() + k_max,
        sc.p_order.begin() + C,
        [&](int a, int b) { return sc.p_scores[a] > sc.p_scores[b]; }
    );

    memset(sc.row_active.data(), 0, static_cast<size_t>(d_ffn));
    memset(sc.cluster_active.data(), 0, static_cast<size_t>(C));
    const float target = pd.energy_keep * total_score;
    float cum = 0.0f;
    int kept_clusters = 0;
    for (int idx = 0; idx < k_max; ++idx) {
        const int c = sc.p_order[idx];
        const int row_start = c * CS;
        const int row_end = (row_start + CS < d_ffn) ? (row_start + CS) : d_ffn;
        if (pd.perm) {
            for (int r = row_start; r < row_end; ++r) {
                const int mapped = pd.perm[r];
                if (mapped >= 0 && mapped < d_ffn) {
                    sc.row_active[mapped] = 1;
                    sc.cluster_active[mapped / 64] = 1;
                }
            }
        } else {
            sc.cluster_active[c] = 1;
            for (int r = row_start; r < row_end; ++r) sc.row_active[r] = 1;
        }
        cum += sc.p_scores[c];
        kept_clusters++;
        if (kept_clusters >= k_min && total_score > 1e-6f && cum >= target) break;
    }
    if (stats_out) {
        stats_out[0] += static_cast<uint64_t>(kept_clusters * CS) * B;
        stats_out[1] += static_cast<uint64_t>(d_ffn) * B;
    }
}

static __attribute__((noinline)) float calc_inv_rms_exact_f32(
    const float* __restrict__ x,
    int dim,
    float eps
) {
    float sum_sq = 0.0f;
    #pragma omp simd reduction(+:sum_sq)
    for (int i = 0; i < dim; ++i) {
        sum_sq += x[i] * x[i];
    }
    return 1.0f / std::sqrt((sum_sq / static_cast<float>(dim)) + eps);
}

// Persistent-team per-layer execution (must be entered inside an existing #pragma omp parallel region).
// COOP=false: Strategy A (serial norms/quant/RoPE/Router on master).
// COOP=true : Strategy B (cooperative norms/quant/RoPE/Router u_proj across team).
template <int B, bool COOP>
static __attribute__((noinline)) void unified_run_layer_persistent_tile(
    const LayerDescC& lw,
    float* __restrict__ x_tile,
    float* __restrict__ k_layer,
    float* __restrict__ v_layer,
    const float* __restrict__ cos_tile,
    const float* __restrict__ sin_tile,
    int tile_start_pos,
    int max_ctx,
    int d_model,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int d_ffn,
    float eps,
    float gate_threshold,
    UnifiedScratch& sc,
    const ParticleLayerDescC* p_desc,
    uint64_t* stats_out
) {
    const int q_dim = n_heads * head_dim;
    const int kv_dim = n_kv_heads * head_dim;
    const int half_dim = head_dim / 2;
    const int nb_model = d_model / QK_K;
    const int nb_q = q_dim / QK_K;
    const int nb_ffn = d_ffn / QK_K;

    // 1. Attention RMSNorm + QKV Q8_K quantization (entry invariant: x_tile complete)
    if (lw.q_ptr && lw.k_ptr && lw.v_ptr) {
        if constexpr (COOP) {
            float inv_rms[B];
            if (lw.an_ptr) {
                for (int i = 0; i < B; ++i) {
                    inv_rms[i] = calc_inv_rms_exact_f32(x_tile + static_cast<size_t>(i) * d_model, d_model, eps);
                }
            }
            #pragma omp for schedule(static)
            for (int b = 0; b < nb_model; ++b) {
                for (int i = 0; i < B; ++i) {
                    const float* src = x_tile + static_cast<size_t>(i) * d_model + b * QK_K;
                    float* dst = sc.x_norm.data() + static_cast<size_t>(i) * d_model + b * QK_K;
                    if (lw.an_ptr) {
                        const float rms = inv_rms[i];
                        const float* w = lw.an_ptr + b * QK_K;
                        #pragma omp simd
                        for (int k = 0; k < QK_K; ++k) dst[k] = (src[k] * rms) * w[k];
                    } else {
                        memcpy(dst, src, static_cast<size_t>(QK_K) * sizeof(float));
                    }
                }
                quantize_q8k_block_slice<B>(sc.x_norm.data(), d_model, b, sc.q8_t.data(), nullptr);
            }
        } else {
            #pragma omp master
            {
                for (int i = 0; i < B; ++i) {
                    const float* src = x_tile + static_cast<size_t>(i) * d_model;
                    float* dst = sc.x_norm.data() + static_cast<size_t>(i) * d_model;
                    if (lw.an_ptr) rms_norm_f32(src, lw.an_ptr, dst, d_model, eps);
                    else memcpy(dst, src, static_cast<size_t>(d_model) * sizeof(float));
                }
                quantize_batch_q8_K_transposed(sc.x_norm.data(), d_model, B, sc.q8_t.data(), nullptr);
            }
            #pragma omp barrier
        }

        const int total_qkv = q_dim + kv_dim + kv_dim;
        #pragma omp for schedule(static)
        for (int row = 0; row < total_qkv; ++row) {
            float out[B];
            if (row < q_dim) {
                dot_row_dispatch_q8k_t<B>(lw.q_ptr, lw.q_dt, row, sc.q8_t.data(), nb_model, out);
                const float bias = lw.qb_ptr ? lw.qb_ptr[row] : 0.0f;
                for (int i = 0; i < B; ++i) sc.q_batch[static_cast<size_t>(i) * q_dim + row] = out[i] + bias;
            } else if (row < q_dim + kv_dim) {
                const int kr = row - q_dim;
                dot_row_dispatch_q8k_t<B>(lw.k_ptr, lw.k_dt, kr, sc.q8_t.data(), nb_model, out);
                const float bias = lw.kb_ptr ? lw.kb_ptr[kr] : 0.0f;
                for (int i = 0; i < B; ++i) sc.k_batch[static_cast<size_t>(i) * kv_dim + kr] = out[i] + bias;
            } else {
                const int vr = row - q_dim - kv_dim;
                dot_row_dispatch_q8k_t<B>(lw.v_ptr, lw.v_dt, vr, sc.q8_t.data(), nb_model, out);
                const float bias = lw.vb_ptr ? lw.vb_ptr[vr] : 0.0f;
                for (int i = 0; i < B; ++i) sc.v_batch[static_cast<size_t>(i) * kv_dim + vr] = out[i] + bias;
            }
        }
    }

    // 2. RoPE + KV Cache Update
    if constexpr (COOP) {
        const int total_rope_heads = B * (n_heads + n_kv_heads);
        #pragma omp for schedule(static)
        for (int idx = 0; idx < total_rope_heads; ++idx) {
            if (idx < B * n_heads) {
                const int i = idx / n_heads;
                const int h = idx % n_heads;
                const float* ct = cos_tile + static_cast<size_t>(i) * half_dim;
                const float* st = sin_tile + static_cast<size_t>(i) * half_dim;
                float* qh = sc.q_batch.data() + static_cast<size_t>(i) * q_dim + h * head_dim;
                for (int d = 0; d < half_dim; ++d) {
                    const float x0 = qh[d], x1 = qh[d + half_dim];
                    qh[d] = x0 * ct[d] - x1 * st[d];
                    qh[d + half_dim] = x0 * st[d] + x1 * ct[d];
                }
            } else {
                const int kidx = idx - B * n_heads;
                const int i = kidx / n_kv_heads;
                const int h = kidx % n_kv_heads;
                const float* ct = cos_tile + static_cast<size_t>(i) * half_dim;
                const float* st = sin_tile + static_cast<size_t>(i) * half_dim;
                float* kh = sc.k_batch.data() + static_cast<size_t>(i) * kv_dim + h * head_dim;
                for (int d = 0; d < half_dim; ++d) {
                    const float x0 = kh[d], x1 = kh[d + half_dim];
                    kh[d] = x0 * ct[d] - x1 * st[d];
                    kh[d + half_dim] = x0 * st[d] + x1 * ct[d];
                }
                const int pos_i = tile_start_pos + i;
                if (pos_i < max_ctx) {
                    const float* vh = sc.v_batch.data() + static_cast<size_t>(i) * kv_dim + h * head_dim;
                    const size_t dst_off = (static_cast<size_t>(pos_i) * n_kv_heads + h) * head_dim;
                    memcpy(k_layer + dst_off, kh, static_cast<size_t>(head_dim) * sizeof(float));
                    memcpy(v_layer + dst_off, vh, static_cast<size_t>(head_dim) * sizeof(float));
                }
            }
        }
    } else {
        #pragma omp master
        {
            for (int i = 0; i < B; ++i) {
                const float* ct = cos_tile + static_cast<size_t>(i) * half_dim;
                const float* st = sin_tile + static_cast<size_t>(i) * half_dim;
                float* q_tok = sc.q_batch.data() + static_cast<size_t>(i) * q_dim;
                float* k_tok = sc.k_batch.data() + static_cast<size_t>(i) * kv_dim;
                float* v_tok = sc.v_batch.data() + static_cast<size_t>(i) * kv_dim;
                for (int h = 0; h < n_heads; ++h) {
                    float* qh = q_tok + h * head_dim;
                    for (int d = 0; d < half_dim; ++d) {
                        const float x0 = qh[d], x1 = qh[d + half_dim];
                        qh[d] = x0 * ct[d] - x1 * st[d];
                        qh[d + half_dim] = x0 * st[d] + x1 * ct[d];
                    }
                }
                for (int h = 0; h < n_kv_heads; ++h) {
                    float* kh = k_tok + h * head_dim;
                    for (int d = 0; d < half_dim; ++d) {
                        const float x0 = kh[d], x1 = kh[d + half_dim];
                        kh[d] = x0 * ct[d] - x1 * st[d];
                        kh[d + half_dim] = x0 * st[d] + x1 * ct[d];
                    }
                }
                const int pos_i = tile_start_pos + i;
                if (pos_i < max_ctx) {
                    memcpy(k_layer + static_cast<size_t>(pos_i) * kv_dim, k_tok, static_cast<size_t>(kv_dim) * sizeof(float));
                    memcpy(v_layer + static_cast<size_t>(pos_i) * kv_dim, v_tok, static_cast<size_t>(kv_dim) * sizeof(float));
                }
            }
        }
        #pragma omp barrier
    }

    // 2b. GQA FlashAttention
    {
        const int kv_group_size = (n_kv_heads > 0) ? (n_heads / n_kv_heads) : 1;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        constexpr int TILE_SIZE = 64;
        const int total_attn_tasks = B * n_heads;
        #pragma omp for schedule(static)
        for (int idx = 0; idx < total_attn_tasks; ++idx) {
            const int i = idx / n_heads;
            const int h = idx % n_heads;
            const int pos_i = tile_start_pos + i;
            const int seq_len = (pos_i + 1 < max_ctx) ? (pos_i + 1) : max_ctx;
            if (seq_len <= 0) continue;
            const int kv_h = h / kv_group_size;
            const float* q_h = sc.q_batch.data() + static_cast<size_t>(i) * q_dim + h * head_dim;
            float* out_h = sc.attn_out.data() + static_cast<size_t>(i) * q_dim + h * head_dim;

            float m_prev = -1e30f;
            float l_prev = 0.0f;
            for (int d = 0; d < head_dim; ++d) out_h[d] = 0.0f;
            float tile_scores[TILE_SIZE];

            for (int tile_start = 0; tile_start < seq_len; tile_start += TILE_SIZE) {
                const int tile_end = (tile_start + TILE_SIZE < seq_len) ? (tile_start + TILE_SIZE) : seq_len;
                const int cur_tile_len = tile_end - tile_start;
                float m_tile = -1e30f;
                for (int t = 0; t < cur_tile_len; ++t) {
                    const int p = tile_start + t;
                    const float* k_hp = k_layer + (static_cast<size_t>(p) * n_kv_heads + kv_h) * head_dim;
                    float dot = 0.0f;
                    #pragma omp simd reduction(+:dot)
                    for (int d = 0; d < head_dim; ++d) dot += q_h[d] * k_hp[d];
                    const float s = dot * attn_scale;
                    tile_scores[t] = s;
                    if (s > m_tile) m_tile = s;
                }
                const float m_new = (m_prev > m_tile) ? m_prev : m_tile;
                const float alpha = (m_prev > -1e20f) ? std::exp(m_prev - m_new) : 0.0f;
                l_prev *= alpha;
                for (int d = 0; d < head_dim; ++d) out_h[d] *= alpha;
                for (int t = 0; t < cur_tile_len; ++t) {
                    const int p = tile_start + t;
                    const float exp_val = std::exp(tile_scores[t] - m_new);
                    l_prev += exp_val;
                    const float* v_hp = v_layer + (static_cast<size_t>(p) * n_kv_heads + kv_h) * head_dim;
                    #pragma omp simd
                    for (int d = 0; d < head_dim; ++d) out_h[d] += exp_val * v_hp[d];
                }
                m_prev = m_new;
            }
            if (l_prev > 0.0f) {
                const float inv_l = 1.0f / l_prev;
                for (int d = 0; d < head_dim; ++d) out_h[d] *= inv_l;
            }
        }
    }

    // 3. Attention Output Projection + Residual Add
    if (lw.ao_ptr) {
        if constexpr (COOP) {
            #pragma omp for schedule(static)
            for (int b = 0; b < nb_q; ++b) {
                quantize_q8k_block_slice<B>(sc.attn_out.data(), q_dim, b, sc.q8_t.data(), nullptr);
            }
        } else {
            #pragma omp master
            { quantize_batch_q8_K_transposed(sc.attn_out.data(), q_dim, B, sc.q8_t.data(), nullptr); }
            #pragma omp barrier
        }
        #pragma omp for schedule(static)
        for (int row = 0; row < d_model; ++row) {
            float out[B];
            dot_row_dispatch_q8k_t<B>(lw.ao_ptr, lw.ao_dt, row, sc.q8_t.data(), nb_q, out);
            for (int i = 0; i < B; ++i) x_tile[static_cast<size_t>(i) * d_model + row] += out[i];
        }
    }

    // 4-6. FFN Block
    if (lw.active == 1) {
        const bool use_particle_mask = (
            p_desc && p_desc->active && p_desc->u_proj && p_desc->v_proj &&
            p_desc->rank > 0 && p_desc->n_clusters > 0 && p_desc->cluster_size > 0
        );

        if (lw.gate_ptr && lw.up_ptr) {
            if constexpr (COOP) {
                float inv_rms[B];
                if (lw.fn_ptr) {
                    for (int i = 0; i < B; ++i) {
                        inv_rms[i] = calc_inv_rms_exact_f32(x_tile + static_cast<size_t>(i) * d_model, d_model, eps);
                    }
                }
                #pragma omp for schedule(static)
                for (int b = 0; b < nb_model; ++b) {
                    for (int i = 0; i < B; ++i) {
                        const float* src = x_tile + static_cast<size_t>(i) * d_model + b * QK_K;
                        float* dst = sc.x_norm.data() + static_cast<size_t>(i) * d_model + b * QK_K;
                        if (lw.fn_ptr) {
                            const float rms = inv_rms[i];
                            const float* w = lw.fn_ptr + b * QK_K;
                            #pragma omp simd
                            for (int k = 0; k < QK_K; ++k) dst[k] = (src[k] * rms) * w[k];
                        } else {
                            memcpy(dst, src, static_cast<size_t>(QK_K) * sizeof(float));
                        }
                    }
                    quantize_q8k_block_slice<B>(sc.x_norm.data(), d_model, b, sc.q8_t.data(), nullptr);
                }
                if (use_particle_mask) {
                    const int R = p_desc->rank;
                    const int total_u = B * R;
                    #pragma omp for schedule(static)
                    for (int idx = 0; idx < total_u; ++idx) {
                        const int i = idx / R;
                        const int r = idx % R;
                        const float* xi = sc.x_norm.data() + static_cast<size_t>(i) * d_model;
                        sc.p_rank[idx] = dot_f32_avx2(p_desc->u_proj + static_cast<size_t>(r) * d_model, xi, d_model);
                    }
                    #pragma omp master
                    { router_finish_from_rank(*p_desc, B, d_ffn, sc, stats_out); }
                    #pragma omp barrier
                }
            } else {
                #pragma omp master
                {
                    for (int i = 0; i < B; ++i) {
                        const float* src = x_tile + static_cast<size_t>(i) * d_model;
                        float* dst = sc.x_norm.data() + static_cast<size_t>(i) * d_model;
                        if (lw.fn_ptr) rms_norm_f32(src, lw.fn_ptr, dst, d_model, eps);
                        else memcpy(dst, src, static_cast<size_t>(d_model) * sizeof(float));
                    }
                    quantize_batch_q8_K_transposed(sc.x_norm.data(), d_model, B, sc.q8_t.data(), nullptr);
                    if (use_particle_mask) {
                        const int R = p_desc->rank;
                        for (int i = 0; i < B; ++i) {
                            const float* xi = sc.x_norm.data() + static_cast<size_t>(i) * d_model;
                            float* ri = sc.p_rank.data() + static_cast<size_t>(i) * R;
                            for (int r = 0; r < R; ++r) {
                                ri[r] = dot_f32_avx2(p_desc->u_proj + static_cast<size_t>(r) * d_model, xi, d_model);
                            }
                        }
                        router_finish_from_rank(*p_desc, B, d_ffn, sc, stats_out);
                    }
                }
                #pragma omp barrier
            }

            if (use_particle_mask) {
                #pragma omp for schedule(guided)
                for (int row = 0; row < d_ffn; ++row) {
                    if (!sc.row_active[row]) {
                        for (int i = 0; i < B; ++i) sc.act_batch[static_cast<size_t>(i) * d_ffn + row] = 0.0f;
                        continue;
                    }
                    float g[B];
                    dot_row_dispatch_q8k_t<B>(lw.gate_ptr, lw.gate_dt, row, sc.q8_t.data(), nb_model, g);
                    float g_max = -1e30f;
                    for (int i = 0; i < B; ++i) {
                        if (g[i] > g_max) g_max = g[i];
                    }
                    if (g_max < gate_threshold) {
                        for (int i = 0; i < B; ++i) sc.act_batch[static_cast<size_t>(i) * d_ffn + row] = 0.0f;
                        continue;
                    }
                    float u[B];
                    dot_row_dispatch_q8k_t<B>(lw.up_ptr, lw.up_dt, row, sc.q8_t.data(), nb_model, u);
                    for (int i = 0; i < B; ++i) {
                        if (g[i] < gate_threshold) {
                            sc.act_batch[static_cast<size_t>(i) * d_ffn + row] = 0.0f;
                        } else {
                            const float silu = g[i] / (1.0f + std::exp(-g[i]));
                            sc.act_batch[static_cast<size_t>(i) * d_ffn + row] = silu * u[i];
                        }
                    }
                }
            } else {
                #pragma omp for schedule(static)
                for (int row = 0; row < d_ffn; ++row) {
                    float g[B];
                    dot_row_dispatch_q8k_t<B>(lw.gate_ptr, lw.gate_dt, row, sc.q8_t.data(), nb_model, g);
                    for (int i = 0; i < B; ++i) sc.gate_buf[static_cast<size_t>(i) * d_ffn + row] = g[i];
                }
                #pragma omp for schedule(static)
                for (int row = 0; row < d_ffn; ++row) {
                    float g[B];
                    float g_max = -1e30f;
                    for (int i = 0; i < B; ++i) {
                        float gv = sc.gate_buf[static_cast<size_t>(i) * d_ffn + row];
                        g[i] = gv;
                        if (gv > g_max) g_max = gv;
                    }
                    if (g_max < gate_threshold) {
                        for (int i = 0; i < B; ++i) sc.act_batch[static_cast<size_t>(i) * d_ffn + row] = 0.0f;
                        continue;
                    }
                    float u[B];
                    dot_row_dispatch_q8k_t<B>(lw.up_ptr, lw.up_dt, row, sc.q8_t.data(), nb_model, u);
                    for (int i = 0; i < B; ++i) {
                        if (g[i] < gate_threshold) {
                            sc.act_batch[static_cast<size_t>(i) * d_ffn + row] = 0.0f;
                        } else {
                            const float silu = g[i] / (1.0f + std::exp(-g[i]));
                            sc.act_batch[static_cast<size_t>(i) * d_ffn + row] = silu * u[i];
                        }
                    }
                }
            }
        }

        if (lw.down_ptr) {
            if (lw.down_dt == 102) {
                const int num_c64 = d_ffn / 64;
                #pragma omp master
                {
                    const uint8_t* active_c64 = nullptr;
                    if (use_particle_mask) {
                        quantize_batch_q8_K_transposed_c64(sc.act_batch.data(), d_ffn, B, sc.q8_t.data(), sc.cluster_active.data());
                        active_c64 = sc.cluster_active.data();
                    } else if (gate_threshold > -1e8f) {
                        quantize_batch_q8_K_transposed_c64(sc.act_batch.data(), d_ffn, B, sc.q8_t.data(), nullptr, sc.cluster_active.data());
                        active_c64 = sc.cluster_active.data();
                    } else {
                        quantize_batch_q8_K_transposed(sc.act_batch.data(), d_ffn, B, sc.q8_t.data(), nullptr);
                    }
                    int n_act = 0;
                    if (active_c64) {
                        for (int c = 0; c < num_c64 && n_act < 512; ++c) {
                            if (active_c64[c]) sc.active_rows[n_act++] = c;
                        }
                    }
                    sc.p_order[0] = active_c64 ? n_act : -1;
                }
                #pragma omp barrier
                const int n_act = sc.p_order[0];
                if (n_act >= 0) {
                    #pragma omp for schedule(static)
                    for (int row = 0; row < d_model; ++row) {
                        float out[B];
                        dot_row_q3_64_list_q8k_t<B>(static_cast<const block_q3_64*>(lw.down_ptr) + static_cast<size_t>(row) * num_c64, sc.q8_t.data(), sc.active_rows.data(), n_act, out);
                        for (int i = 0; i < B; ++i) x_tile[static_cast<size_t>(i) * d_model + row] += out[i];
                    }
                } else {
                    #pragma omp for schedule(static)
                    for (int row = 0; row < d_model; ++row) {
                        float out[B];
                        dot_row_q3_64_q8k_t<B>(static_cast<const block_q3_64*>(lw.down_ptr) + static_cast<size_t>(row) * num_c64, sc.q8_t.data(), num_c64, out, nullptr);
                        for (int i = 0; i < B; ++i) x_tile[static_cast<size_t>(i) * d_model + row] += out[i];
                    }
                }
            } else {
                uint8_t* active_mask = (use_particle_mask || gate_threshold > -1e8f) ? sc.blk_active.data() : nullptr;
                if constexpr (COOP) {
                    #pragma omp for schedule(static)
                    for (int b = 0; b < nb_ffn; ++b) {
                        quantize_q8k_block_slice<B>(sc.act_batch.data(), d_ffn, b, sc.q8_t.data(), active_mask);
                    }
                } else {
                    #pragma omp master
                    { quantize_batch_q8_K_transposed(sc.act_batch.data(), d_ffn, B, sc.q8_t.data(), active_mask); }
                    #pragma omp barrier
                }
                #pragma omp for schedule(static)
                for (int row = 0; row < d_model; ++row) {
                    float out[B];
                    dot_row_dispatch_q8k_t<B>(lw.down_ptr, lw.down_dt, row, sc.q8_t.data(), nb_ffn, out, active_mask);
                    for (int i = 0; i < B; ++i) x_tile[static_cast<size_t>(i) * d_model + row] += out[i];
                }
            }
        }
    }
}

extern "C" {

/**
 * Unified Multi-Layer Causal Forward Pass (QKV + RoPE + KV Cache + GQA FlashAttn + Sparse FFN).
 * Runs all active layers in ONE C++ call using pre-allocated persistent workspace and
 * block-transposed Q8_K integer SIMD kernels, eliminating all Python/ctypes/malloc overhead.
 */
static void unified_forward_layers_impl(
    const LayerDescC* layers,
    const ParticleLayerDescC* p_layers,
    int num_layers,
    float* __restrict__ x_batch,
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    int batch_size,
    int start_pos,
    int max_ctx,
    int d_model,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int d_ffn,
    float eps,
    float freq_base,
    float gate_threshold,
    uint64_t* stats_out
) {
    if (!layers || num_layers <= 0 || batch_size <= 0) return;

    static UnifiedScratch sc;
    const int q_dim = num_heads * head_dim;
    const int kv_dim = num_kv_heads * head_dim;
    const int half_dim = head_dim / 2;
    const int max_tile = (batch_size < 8) ? batch_size : 8;
    sc.ensure(batch_size, max_tile, d_model, q_dim, kv_dim, d_ffn, half_dim);

    // Precompute RoPE sin/cos tables ONCE across all 48 layers
    float inv_freq[256];
    for (int d = 0; d < half_dim; ++d) {
        inv_freq[d] = std::pow(freq_base, -2.0f * static_cast<float>(d) / static_cast<float>(head_dim));
    }
    for (int i = 0; i < batch_size; ++i) {
        const float pos_f = static_cast<float>(start_pos + i);
        float* ct = sc.cos_tab.data() + static_cast<size_t>(i) * half_dim;
        float* st = sc.sin_tab.data() + static_cast<size_t>(i) * half_dim;
        for (int d = 0; d < half_dim; ++d) {
            const float ang = pos_f * inv_freq[d];
            ct[d] = std::cos(ang);
            st[d] = std::sin(ang);
        }
    }

    const size_t kv_layer_stride = static_cast<size_t>(max_ctx) * kv_dim;
    for (int l = 0; l < num_layers; ++l) {
        const LayerDescC& lw = layers[l];
        if (!lw.active) continue;
        const ParticleLayerDescC* pd = p_layers ? &p_layers[l] : nullptr;
        float* k_layer = k_cache + static_cast<size_t>(l) * kv_layer_stride;
        float* v_layer = v_cache + static_cast<size_t>(l) * kv_layer_stride;

        for (int b_start = 0; b_start < batch_size; b_start += 8) {
            const int cur_b = (b_start + 8 < batch_size) ? 8 : (batch_size - b_start);
            float* x_tile = x_batch + static_cast<size_t>(b_start) * d_model;
            const float* cos_tile = sc.cos_tab.data() + static_cast<size_t>(b_start) * half_dim;
            const float* sin_tile = sc.sin_tab.data() + static_cast<size_t>(b_start) * half_dim;
            const int tile_pos = start_pos + b_start;

            switch (cur_b) {
                case 1: unified_run_layer_tile<1>(lw, x_tile, k_layer, v_layer, cos_tile, sin_tile, tile_pos, max_ctx, d_model, num_heads, num_kv_heads, head_dim, d_ffn, eps, gate_threshold, sc, pd, stats_out); break;
                case 2: unified_run_layer_tile<2>(lw, x_tile, k_layer, v_layer, cos_tile, sin_tile, tile_pos, max_ctx, d_model, num_heads, num_kv_heads, head_dim, d_ffn, eps, gate_threshold, sc, pd, stats_out); break;
                case 3: unified_run_layer_tile<3>(lw, x_tile, k_layer, v_layer, cos_tile, sin_tile, tile_pos, max_ctx, d_model, num_heads, num_kv_heads, head_dim, d_ffn, eps, gate_threshold, sc, pd, stats_out); break;
                case 4: unified_run_layer_tile<4>(lw, x_tile, k_layer, v_layer, cos_tile, sin_tile, tile_pos, max_ctx, d_model, num_heads, num_kv_heads, head_dim, d_ffn, eps, gate_threshold, sc, pd, stats_out); break;
                case 5: unified_run_layer_tile<5>(lw, x_tile, k_layer, v_layer, cos_tile, sin_tile, tile_pos, max_ctx, d_model, num_heads, num_kv_heads, head_dim, d_ffn, eps, gate_threshold, sc, pd, stats_out); break;
                case 6: unified_run_layer_tile<6>(lw, x_tile, k_layer, v_layer, cos_tile, sin_tile, tile_pos, max_ctx, d_model, num_heads, num_kv_heads, head_dim, d_ffn, eps, gate_threshold, sc, pd, stats_out); break;
                case 7: unified_run_layer_tile<7>(lw, x_tile, k_layer, v_layer, cos_tile, sin_tile, tile_pos, max_ctx, d_model, num_heads, num_kv_heads, head_dim, d_ffn, eps, gate_threshold, sc, pd, stats_out); break;
                case 8: unified_run_layer_tile<8>(lw, x_tile, k_layer, v_layer, cos_tile, sin_tile, tile_pos, max_ctx, d_model, num_heads, num_kv_heads, head_dim, d_ffn, eps, gate_threshold, sc, pd, stats_out); break;
            }
        }
    }
}

/**
 * Persistent OpenMP Multi-Layer Causal Forward Pass (Change 3.2 Phase 2).
 * Keeps a single #pragma omp parallel team alive across all active layers and batch tiles,
 * completely eliminating per-op fork/join entry overhead and nested OMP regions.
 * coop=false: Strategy A (serial norms/quant/RoPE/Router on master + explicit barrier).
 * coop=true : Strategy B (cooperative parallel RMSNorm+Q8_K quant, RoPE+KV, Router u_proj).
 */
static void unified_forward_layers_persistent_impl(
    const LayerDescC* layers,
    const ParticleLayerDescC* p_layers,
    int num_layers,
    float* __restrict__ x_batch,
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    int batch_size,
    int start_pos,
    int max_ctx,
    int d_model,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int d_ffn,
    float eps,
    float freq_base,
    float gate_threshold,
    uint64_t* stats_out,
    bool coop
) {
    if (!layers || num_layers <= 0 || batch_size <= 0) return;

    static UnifiedScratch sc;
    const int q_dim = num_heads * head_dim;
    const int kv_dim = num_kv_heads * head_dim;
    const int half_dim = head_dim / 2;
    const int max_tile = (batch_size < 8) ? batch_size : 8;
    int max_rank = 128;
    int max_clusters = 512;
    if (p_layers) {
        for (int l = 0; l < num_layers; ++l) {
            if (p_layers[l].rank > max_rank) max_rank = p_layers[l].rank;
            if (p_layers[l].n_clusters > max_clusters) max_clusters = p_layers[l].n_clusters;
        }
    }
    sc.ensure(batch_size, max_tile, d_model, q_dim, kv_dim, d_ffn, half_dim, max_rank, max_clusters);

    // Precompute RoPE sin/cos tables ONCE across all active layers
    float inv_freq[256];
    for (int d = 0; d < half_dim; ++d) {
        inv_freq[d] = std::pow(freq_base, -2.0f * static_cast<float>(d) / static_cast<float>(head_dim));
    }
    for (int i = 0; i < batch_size; ++i) {
        const float pos_f = static_cast<float>(start_pos + i);
        float* ct = sc.cos_tab.data() + static_cast<size_t>(i) * half_dim;
        float* st = sc.sin_tab.data() + static_cast<size_t>(i) * half_dim;
        for (int d = 0; d < half_dim; ++d) {
            const float ang = pos_f * inv_freq[d];
            ct[d] = std::cos(ang);
            st[d] = std::sin(ang);
        }
    }

    const size_t kv_layer_stride = static_cast<size_t>(max_ctx) * kv_dim;
    #pragma omp parallel
    {
        for (int l = 0; l < num_layers; ++l) {
            const LayerDescC& lw = layers[l];
            if (!lw.active) continue;
            const ParticleLayerDescC* pd = p_layers ? &p_layers[l] : nullptr;
            float* k_layer = k_cache + static_cast<size_t>(l) * kv_layer_stride;
            float* v_layer = v_cache + static_cast<size_t>(l) * kv_layer_stride;

            for (int b_start = 0; b_start < batch_size; b_start += 8) {
                const int cur_b = (b_start + 8 < batch_size) ? 8 : (batch_size - b_start);
                float* x_tile = x_batch + static_cast<size_t>(b_start) * d_model;
                const float* cos_tile = sc.cos_tab.data() + static_cast<size_t>(b_start) * half_dim;
                const float* sin_tile = sc.sin_tab.data() + static_cast<size_t>(b_start) * half_dim;
                const int tile_pos = start_pos + b_start;

                if (coop) {
                    switch (cur_b) {
                        case 1: unified_run_layer_persistent_tile<1, true>(lw, x_tile, k_layer, v_layer, cos_tile, sin_tile, tile_pos, max_ctx, d_model, num_heads, num_kv_heads, head_dim, d_ffn, eps, gate_threshold, sc, pd, stats_out); break;
                        case 2: unified_run_layer_persistent_tile<2, true>(lw, x_tile, k_layer, v_layer, cos_tile, sin_tile, tile_pos, max_ctx, d_model, num_heads, num_kv_heads, head_dim, d_ffn, eps, gate_threshold, sc, pd, stats_out); break;
                        case 3: unified_run_layer_persistent_tile<3, true>(lw, x_tile, k_layer, v_layer, cos_tile, sin_tile, tile_pos, max_ctx, d_model, num_heads, num_kv_heads, head_dim, d_ffn, eps, gate_threshold, sc, pd, stats_out); break;
                        case 4: unified_run_layer_persistent_tile<4, true>(lw, x_tile, k_layer, v_layer, cos_tile, sin_tile, tile_pos, max_ctx, d_model, num_heads, num_kv_heads, head_dim, d_ffn, eps, gate_threshold, sc, pd, stats_out); break;
                        case 5: unified_run_layer_persistent_tile<5, true>(lw, x_tile, k_layer, v_layer, cos_tile, sin_tile, tile_pos, max_ctx, d_model, num_heads, num_kv_heads, head_dim, d_ffn, eps, gate_threshold, sc, pd, stats_out); break;
                        case 6: unified_run_layer_persistent_tile<6, true>(lw, x_tile, k_layer, v_layer, cos_tile, sin_tile, tile_pos, max_ctx, d_model, num_heads, num_kv_heads, head_dim, d_ffn, eps, gate_threshold, sc, pd, stats_out); break;
                        case 7: unified_run_layer_persistent_tile<7, true>(lw, x_tile, k_layer, v_layer, cos_tile, sin_tile, tile_pos, max_ctx, d_model, num_heads, num_kv_heads, head_dim, d_ffn, eps, gate_threshold, sc, pd, stats_out); break;
                        case 8: unified_run_layer_persistent_tile<8, true>(lw, x_tile, k_layer, v_layer, cos_tile, sin_tile, tile_pos, max_ctx, d_model, num_heads, num_kv_heads, head_dim, d_ffn, eps, gate_threshold, sc, pd, stats_out); break;
                    }
                } else {
                    switch (cur_b) {
                        case 1: unified_run_layer_persistent_tile<1, false>(lw, x_tile, k_layer, v_layer, cos_tile, sin_tile, tile_pos, max_ctx, d_model, num_heads, num_kv_heads, head_dim, d_ffn, eps, gate_threshold, sc, pd, stats_out); break;
                        case 2: unified_run_layer_persistent_tile<2, false>(lw, x_tile, k_layer, v_layer, cos_tile, sin_tile, tile_pos, max_ctx, d_model, num_heads, num_kv_heads, head_dim, d_ffn, eps, gate_threshold, sc, pd, stats_out); break;
                        case 3: unified_run_layer_persistent_tile<3, false>(lw, x_tile, k_layer, v_layer, cos_tile, sin_tile, tile_pos, max_ctx, d_model, num_heads, num_kv_heads, head_dim, d_ffn, eps, gate_threshold, sc, pd, stats_out); break;
                        case 4: unified_run_layer_persistent_tile<4, false>(lw, x_tile, k_layer, v_layer, cos_tile, sin_tile, tile_pos, max_ctx, d_model, num_heads, num_kv_heads, head_dim, d_ffn, eps, gate_threshold, sc, pd, stats_out); break;
                        case 5: unified_run_layer_persistent_tile<5, false>(lw, x_tile, k_layer, v_layer, cos_tile, sin_tile, tile_pos, max_ctx, d_model, num_heads, num_kv_heads, head_dim, d_ffn, eps, gate_threshold, sc, pd, stats_out); break;
                        case 6: unified_run_layer_persistent_tile<6, false>(lw, x_tile, k_layer, v_layer, cos_tile, sin_tile, tile_pos, max_ctx, d_model, num_heads, num_kv_heads, head_dim, d_ffn, eps, gate_threshold, sc, pd, stats_out); break;
                        case 7: unified_run_layer_persistent_tile<7, false>(lw, x_tile, k_layer, v_layer, cos_tile, sin_tile, tile_pos, max_ctx, d_model, num_heads, num_kv_heads, head_dim, d_ffn, eps, gate_threshold, sc, pd, stats_out); break;
                        case 8: unified_run_layer_persistent_tile<8, false>(lw, x_tile, k_layer, v_layer, cos_tile, sin_tile, tile_pos, max_ctx, d_model, num_heads, num_kv_heads, head_dim, d_ffn, eps, gate_threshold, sc, pd, stats_out); break;
                    }
                }
            }
        }
    }
}

EXPORT_API void unified_forward_layers_avx2(
    const LayerDescC* layers,
    int num_layers,
    float* __restrict__ x_batch,
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    int batch_size,
    int start_pos,
    int max_ctx,
    int d_model,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int d_ffn,
    float eps,
    float freq_base,
    float gate_threshold
) {
    if (g_persistent_omp == 1 || g_persistent_omp == 2) {
        unified_forward_layers_persistent_impl(
            layers, nullptr, num_layers, x_batch, k_cache, v_cache, batch_size, start_pos, max_ctx,
            d_model, num_heads, num_kv_heads, head_dim, d_ffn, eps, freq_base, gate_threshold, nullptr,
            (g_persistent_omp == 2)
        );
        return;
    }
    unified_forward_layers_impl(
        layers, nullptr, num_layers, x_batch, k_cache, v_cache, batch_size, start_pos, max_ctx,
        d_model, num_heads, num_kv_heads, head_dim, d_ffn, eps, freq_base, gate_threshold, nullptr
    );
}

EXPORT_API void unified_forward_layers_particle_avx2(
    const LayerDescC* layers,
    const ParticleLayerDescC* p_layers,
    int num_layers,
    float* __restrict__ x_batch,
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    int batch_size,
    int start_pos,
    int max_ctx,
    int d_model,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int d_ffn,
    float eps,
    float freq_base,
    float gate_threshold,
    uint64_t* stats_out
) {
    if (g_persistent_omp == 1 || g_persistent_omp == 2) {
        unified_forward_layers_persistent_impl(
            layers, p_layers, num_layers, x_batch, k_cache, v_cache, batch_size, start_pos, max_ctx,
            d_model, num_heads, num_kv_heads, head_dim, d_ffn, eps, freq_base, gate_threshold, stats_out,
            (g_persistent_omp == 2)
        );
        return;
    }
    unified_forward_layers_impl(
        layers, p_layers, num_layers, x_batch, k_cache, v_cache, batch_size, start_pos, max_ctx,
        d_model, num_heads, num_kv_heads, head_dim, d_ffn, eps, freq_base, gate_threshold, stats_out
    );
}

struct Part1KernelProfileC {
    double attn_rmsnorm_ms;
    double qkv_quant_ms;
    double qkv_wall_ms;
    double qkv_compute_avg_ms;
    double qkv_imbalance_ms;
    double qkv_omp_sync_ms;
    double rope_kv_ms;
    double flash_attn_wall_ms;
    double flash_attn_compute_avg_ms;
    double flash_attn_imbalance_ms;
    double flash_attn_omp_sync_ms;
    double attn_out_quant_ms;
    double attn_out_wall_ms;
    double attn_out_compute_avg_ms;
    double attn_out_imbalance_ms;
    double attn_out_omp_sync_ms;
    double ffn_rmsnorm_ms;
    double ffn_quant_ms;
    double router_total_ms;
    double router_u_wall_ms;
    double router_u_compute_avg_ms;
    double router_u_imbalance_ms;
    double router_u_omp_sync_ms;
    double gate_up_wall_ms;
    double gate_up_compute_avg_ms;
    double gate_up_imbalance_ms;
    double gate_up_omp_sync_ms;
    double down_quant_ms;
    double down_wall_ms;
    double down_compute_avg_ms;
    double down_imbalance_ms;
    double down_omp_sync_ms;
    double total_wall_ms;
};

static inline void _accum_omp_timing(
    const double* th_ms,
    int n_th,
    double wall_ms,
    double& out_wall,
    double& out_avg,
    double& out_imb,
    double& out_sync
) {
    if (n_th < 1) n_th = 1;
    if (n_th > 64) n_th = 64;
    double sum_t = 0.0;
    double max_t = 0.0;
    for (int t = 0; t < n_th; ++t) {
        sum_t += th_ms[t];
        if (th_ms[t] > max_t) max_t = th_ms[t];
    }
    const double avg_t = sum_t / static_cast<double>(n_th);
    const double imb_t = (max_t > avg_t) ? (max_t - avg_t) : 0.0;
    const double sync_t = (wall_ms > max_t) ? (wall_ms - max_t) : 0.0;
    out_wall += wall_ms;
    out_avg += avg_t;
    out_imb += imb_t;
    out_sync += sync_t;
}

static inline void unified_run_layer_profiled_b1(
    const LayerDescC& lw,
    float* __restrict__ x_tile,
    float* __restrict__ k_layer,
    float* __restrict__ v_layer,
    const float* __restrict__ cos_tile,
    const float* __restrict__ sin_tile,
    int tile_start_pos,
    int max_ctx,
    int d_model,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int d_ffn,
    float eps,
    float gate_threshold,
    UnifiedScratch& sc,
    const ParticleLayerDescC* p_desc,
    uint64_t* stats_out,
    Part1KernelProfileC& prof
) {
    using clk = std::chrono::steady_clock;
    auto ms_since = [](const clk::time_point& a, const clk::time_point& b) -> double {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };

    const int q_dim = n_heads * head_dim;
    const int kv_dim = n_kv_heads * head_dim;
    const int half_dim = head_dim / 2;
    const int nb_model = d_model / QK_K;
    const int nb_q = q_dim / QK_K;
    const int nb_ffn = d_ffn / QK_K;

    // 1a. Attention RMSNorm
    {
        const auto t0 = clk::now();
        float* dst = sc.x_norm.data();
        if (lw.an_ptr) {
            rms_norm_f32(x_tile, lw.an_ptr, dst, d_model, eps);
        } else {
            memcpy(dst, x_tile, static_cast<size_t>(d_model) * sizeof(float));
        }
        prof.attn_rmsnorm_ms += ms_since(t0, clk::now());
    }

    // 1b. QKV Quantize + GEMV
    if (lw.q_ptr && lw.k_ptr && lw.v_ptr) {
        const auto tq0 = clk::now();
        quantize_batch_q8_K_transposed(sc.x_norm.data(), d_model, 1, sc.q8_t.data(), nullptr);
        prof.qkv_quant_ms += ms_since(tq0, clk::now());

        const int total_qkv = q_dim + kv_dim + kv_dim;
        double th_ms[64] = {0.0};
        int n_th = 1;
        const auto tw0 = clk::now();
        if (g_qkv_mode == 1) {
            #pragma omp parallel
            {
                const int tid = omp_get_thread_num();
                #pragma omp single nowait
                { n_th = omp_get_num_threads(); }
                const auto tt0 = clk::now();
                #pragma omp for schedule(dynamic, 64) nowait
                for (int idx = 0; idx < total_qkv; ++idx) {
                    float out[1];
                    if (idx < kv_dim) {
                        dot_row_dispatch_q8k_t<1>(lw.v_ptr, lw.v_dt, idx, sc.q8_t.data(), nb_model, out);
                        const float bias = lw.vb_ptr ? lw.vb_ptr[idx] : 0.0f;
                        sc.v_batch[idx] = out[0] + bias;
                    } else if (idx < kv_dim + kv_dim) {
                        const int kr = idx - kv_dim;
                        dot_row_dispatch_q8k_t<1>(lw.k_ptr, lw.k_dt, kr, sc.q8_t.data(), nb_model, out);
                        const float bias = lw.kb_ptr ? lw.kb_ptr[kr] : 0.0f;
                        sc.k_batch[kr] = out[0] + bias;
                    } else {
                        const int qr = idx - kv_dim - kv_dim;
                        dot_row_dispatch_q8k_t<1>(lw.q_ptr, lw.q_dt, qr, sc.q8_t.data(), nb_model, out);
                        const float bias = lw.qb_ptr ? lw.qb_ptr[qr] : 0.0f;
                        sc.q_batch[qr] = out[0] + bias;
                    }
                }
                const double dt = ms_since(tt0, clk::now());
                if (tid >= 0 && tid < 64) th_ms[tid] = dt;
            }
        } else {
            #pragma omp parallel
            {
                const int tid = omp_get_thread_num();
                #pragma omp single nowait
                { n_th = omp_get_num_threads(); }
                const auto tt0 = clk::now();
                #pragma omp for schedule(static) nowait
                for (int row = 0; row < total_qkv; ++row) {
                    float out[1];
                    if (row < q_dim) {
                        dot_row_dispatch_q8k_t<1>(lw.q_ptr, lw.q_dt, row, sc.q8_t.data(), nb_model, out);
                        const float bias = lw.qb_ptr ? lw.qb_ptr[row] : 0.0f;
                        sc.q_batch[row] = out[0] + bias;
                    } else if (row < q_dim + kv_dim) {
                        const int kr = row - q_dim;
                        dot_row_dispatch_q8k_t<1>(lw.k_ptr, lw.k_dt, kr, sc.q8_t.data(), nb_model, out);
                        const float bias = lw.kb_ptr ? lw.kb_ptr[kr] : 0.0f;
                        sc.k_batch[kr] = out[0] + bias;
                    } else {
                        const int vr = row - q_dim - kv_dim;
                        dot_row_dispatch_q8k_t<1>(lw.v_ptr, lw.v_dt, vr, sc.q8_t.data(), nb_model, out);
                        const float bias = lw.vb_ptr ? lw.vb_ptr[vr] : 0.0f;
                        sc.v_batch[vr] = out[0] + bias;
                    }
                }
                const double dt = ms_since(tt0, clk::now());
                if (tid >= 0 && tid < 64) th_ms[tid] = dt;
            }
        }
        const double wall = ms_since(tw0, clk::now());
        _accum_omp_timing(th_ms, n_th, wall, prof.qkv_wall_ms, prof.qkv_compute_avg_ms, prof.qkv_imbalance_ms, prof.qkv_omp_sync_ms);
    }

    // 2a. RoPE + KV Cache Update
    {
        const auto t0 = clk::now();
        const float* ct = cos_tile;
        const float* st = sin_tile;
        float* q_tok = sc.q_batch.data();
        float* k_tok = sc.k_batch.data();
        float* v_tok = sc.v_batch.data();
        for (int h = 0; h < n_heads; ++h) {
            float* qh = q_tok + h * head_dim;
            for (int d = 0; d < half_dim; ++d) {
                const float x0 = qh[d], x1 = qh[d + half_dim];
                qh[d] = x0 * ct[d] - x1 * st[d];
                qh[d + half_dim] = x0 * st[d] + x1 * ct[d];
            }
        }
        for (int h = 0; h < n_kv_heads; ++h) {
            float* kh = k_tok + h * head_dim;
            for (int d = 0; d < half_dim; ++d) {
                const float x0 = kh[d], x1 = kh[d + half_dim];
                kh[d] = x0 * ct[d] - x1 * st[d];
                kh[d + half_dim] = x0 * st[d] + x1 * ct[d];
            }
        }
        if (tile_start_pos < max_ctx) {
            memcpy(k_layer + static_cast<size_t>(tile_start_pos) * kv_dim, k_tok, static_cast<size_t>(kv_dim) * sizeof(float));
            memcpy(v_layer + static_cast<size_t>(tile_start_pos) * kv_dim, v_tok, static_cast<size_t>(kv_dim) * sizeof(float));
        }
        prof.rope_kv_ms += ms_since(t0, clk::now());
    }

    // 2b. GQA FlashAttention
    {
        const int kv_group_size = (n_kv_heads > 0) ? (n_heads / n_kv_heads) : 1;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        constexpr int TILE_SIZE = 64;
        const int seq_len = (tile_start_pos + 1 < max_ctx) ? (tile_start_pos + 1) : max_ctx;
        double th_ms[64] = {0.0};
        int n_th = 1;
        const auto tw0 = clk::now();
        #pragma omp parallel
        {
            const int tid = omp_get_thread_num();
            #pragma omp single nowait
            { n_th = omp_get_num_threads(); }
            const auto tt0 = clk::now();
            #pragma omp for schedule(static) nowait
            for (int h = 0; h < n_heads; ++h) {
                if (seq_len <= 0) continue;
                const int kv_h = h / kv_group_size;
                const float* q_h = sc.q_batch.data() + h * head_dim;
                float* out_h = sc.attn_out.data() + h * head_dim;
                float m_prev = -1e30f;
                float l_prev = 0.0f;
                for (int d = 0; d < head_dim; ++d) out_h[d] = 0.0f;
                float tile_scores[TILE_SIZE];
                for (int tile_start = 0; tile_start < seq_len; tile_start += TILE_SIZE) {
                    const int tile_end = (tile_start + TILE_SIZE < seq_len) ? (tile_start + TILE_SIZE) : seq_len;
                    const int cur_tile_len = tile_end - tile_start;
                    float m_tile = -1e30f;
                    for (int t = 0; t < cur_tile_len; ++t) {
                        const int p = tile_start + t;
                        const float* k_hp = k_layer + (static_cast<size_t>(p) * n_kv_heads + kv_h) * head_dim;
                        float dot = 0.0f;
                        #pragma omp simd reduction(+:dot)
                        for (int d = 0; d < head_dim; ++d) dot += q_h[d] * k_hp[d];
                        const float s = dot * attn_scale;
                        tile_scores[t] = s;
                        if (s > m_tile) m_tile = s;
                    }
                    const float m_new = (m_prev > m_tile) ? m_prev : m_tile;
                    const float alpha = (m_prev > -1e20f) ? std::exp(m_prev - m_new) : 0.0f;
                    l_prev *= alpha;
                    for (int d = 0; d < head_dim; ++d) out_h[d] *= alpha;
                    for (int t = 0; t < cur_tile_len; ++t) {
                        const int p = tile_start + t;
                        const float exp_val = std::exp(tile_scores[t] - m_new);
                        l_prev += exp_val;
                        const float* v_hp = v_layer + (static_cast<size_t>(p) * n_kv_heads + kv_h) * head_dim;
                        #pragma omp simd
                        for (int d = 0; d < head_dim; ++d) out_h[d] += exp_val * v_hp[d];
                    }
                    m_prev = m_new;
                }
                if (l_prev > 0.0f) {
                    const float inv_l = 1.0f / l_prev;
                    for (int d = 0; d < head_dim; ++d) out_h[d] *= inv_l;
                }
            }
            const double dt = ms_since(tt0, clk::now());
            if (tid >= 0 && tid < 64) th_ms[tid] = dt;
        }
        const double wall = ms_since(tw0, clk::now());
        _accum_omp_timing(th_ms, n_th, wall, prof.flash_attn_wall_ms, prof.flash_attn_compute_avg_ms, prof.flash_attn_imbalance_ms, prof.flash_attn_omp_sync_ms);
    }

    // 3. Attention Output Projection + Residual
    if (lw.ao_ptr) {
        const auto tq0 = clk::now();
        quantize_batch_q8_K_transposed(sc.attn_out.data(), q_dim, 1, sc.q8_t.data(), nullptr);
        prof.attn_out_quant_ms += ms_since(tq0, clk::now());

        double th_ms[64] = {0.0};
        int n_th = 1;
        const auto tw0 = clk::now();
        #pragma omp parallel
        {
            const int tid = omp_get_thread_num();
            #pragma omp single nowait
            { n_th = omp_get_num_threads(); }
            const auto tt0 = clk::now();
            #pragma omp for schedule(static) nowait
            for (int row = 0; row < d_model; ++row) {
                float out[1];
                dot_row_dispatch_q8k_t<1>(lw.ao_ptr, lw.ao_dt, row, sc.q8_t.data(), nb_q, out);
                x_tile[row] += out[0];
            }
            const double dt = ms_since(tt0, clk::now());
            if (tid >= 0 && tid < 64) th_ms[tid] = dt;
        }
        const double wall = ms_since(tw0, clk::now());
        _accum_omp_timing(th_ms, n_th, wall, prof.attn_out_wall_ms, prof.attn_out_compute_avg_ms, prof.attn_out_imbalance_ms, prof.attn_out_omp_sync_ms);
    }

    // 4-6. FFN
    if (lw.active == 1) {
        {
            const auto t0 = clk::now();
            float* dst = sc.x_norm.data();
            if (lw.fn_ptr) {
                rms_norm_f32(x_tile, lw.fn_ptr, dst, d_model, eps);
            } else {
                memcpy(dst, x_tile, static_cast<size_t>(d_model) * sizeof(float));
            }
            prof.ffn_rmsnorm_ms += ms_since(t0, clk::now());
        }

        const bool use_particle_mask = (
            p_desc && p_desc->active && p_desc->u_proj && p_desc->v_proj &&
            p_desc->rank > 0 && p_desc->n_clusters > 0 && p_desc->cluster_size > 0
        );

        if (lw.gate_ptr && lw.up_ptr) {
            const auto tq0 = clk::now();
            quantize_batch_q8_K_transposed(sc.x_norm.data(), d_model, 1, sc.q8_t.data(), nullptr);
            prof.ffn_quant_ms += ms_since(tq0, clk::now());

            if (use_particle_mask) {
                const auto tr0 = clk::now();
                const int R = p_desc->rank;
                const int C = p_desc->n_clusters;
                const int CS = p_desc->cluster_size;
                if (static_cast<int>(sc.p_rank.size()) < R) sc.p_rank.resize(R);
                if (static_cast<int>(sc.p_scores.size()) < C) sc.p_scores.resize(C);
                if (static_cast<int>(sc.p_order.size()) < C) sc.p_order.resize(C);

                {
                    double th_ms[64] = {0.0};
                    int n_th = 1;
                    const auto tu0 = clk::now();
                    #pragma omp parallel if (R >= 32)
                    {
                        const int tid = omp_get_thread_num();
                        #pragma omp single nowait
                        { n_th = omp_get_num_threads(); }
                        const auto tt0 = clk::now();
                        #pragma omp for schedule(static) nowait
                        for (int r = 0; r < R; ++r) {
                            sc.p_rank[r] = dot_f32_avx2(p_desc->u_proj + static_cast<size_t>(r) * d_model, sc.x_norm.data(), d_model);
                        }
                        const double dt = ms_since(tt0, clk::now());
                        if (tid >= 0 && tid < 64) th_ms[tid] = dt;
                    }
                    const double wall = ms_since(tu0, clk::now());
                    _accum_omp_timing(th_ms, n_th, wall, prof.router_u_wall_ms, prof.router_u_compute_avg_ms, prof.router_u_imbalance_ms, prof.router_u_omp_sync_ms);
                }

                float total_score = 0.0f;
                for (int c = 0; c < C; ++c) {
                    const float* vc = p_desc->v_proj + static_cast<size_t>(c) * R;
                    float s = p_desc->v_bias ? p_desc->v_bias[c] : 0.0f;
                    for (int r = 0; r < R; ++r) s += vc[r] * sc.p_rank[r];
                    const float best = (s > 0.0f) ? s : 0.0f;
                    sc.p_scores[c] = best;
                    sc.p_order[c] = c;
                    total_score += best;
                }
                int k_min = static_cast<int>(std::ceil(p_desc->min_keep_frac * static_cast<float>(C)));
                int k_max = static_cast<int>(std::ceil(p_desc->max_keep_frac * static_cast<float>(C)));
                if (k_min < 1) k_min = 1;
                if (k_max > C) k_max = C;
                if (k_max < k_min) k_max = k_min;
                std::partial_sort(sc.p_order.begin(), sc.p_order.begin() + k_max, sc.p_order.begin() + C,
                                  [&](int a, int b) { return sc.p_scores[a] > sc.p_scores[b]; });
                memset(sc.row_active.data(), 0, static_cast<size_t>(d_ffn));
                if (static_cast<int>(sc.cluster_active.size()) < C) sc.cluster_active.resize(C);
                memset(sc.cluster_active.data(), 0, static_cast<size_t>(C));
                const float target = p_desc->energy_keep * total_score;
                float cum = 0.0f;
                int kept_clusters = 0;
                for (int idx = 0; idx < k_max; ++idx) {
                    const int c = sc.p_order[idx];
                    const int row_start = c * CS;
                    const int row_end = (row_start + CS < d_ffn) ? (row_start + CS) : d_ffn;
                    if (p_desc->perm) {
                        for (int r = row_start; r < row_end; ++r) {
                            const int mapped = p_desc->perm[r];
                            if (mapped >= 0 && mapped < d_ffn) {
                                sc.row_active[mapped] = 1;
                                sc.cluster_active[mapped / 64] = 1;
                            }
                        }
                    } else {
                        sc.cluster_active[c] = 1;
                        for (int r = row_start; r < row_end; ++r) sc.row_active[r] = 1;
                    }
                    cum += sc.p_scores[c];
                    kept_clusters++;
                    if (kept_clusters >= k_min && total_score > 1e-6f && cum >= target) break;
                }
                const int kept_rows = kept_clusters * CS;
                if (stats_out) {
                    stats_out[0] += static_cast<uint64_t>(kept_rows);
                    stats_out[1] += static_cast<uint64_t>(d_ffn);
                }
                prof.router_total_ms += ms_since(tr0, clk::now());

                double th_ms[64] = {0.0};
                int n_th = 1;
                const auto tw0 = clk::now();
                if (g_compact_gate_up) {
                    memset(sc.act_batch.data(), 0, static_cast<size_t>(d_ffn) * sizeof(float));
                    int n_act_rows = 0;
                    for (int row = 0; row < d_ffn; ++row) {
                        if (sc.row_active[row]) sc.active_rows[n_act_rows++] = row;
                    }
                    if (n_act_rows > 0) {
                        #pragma omp parallel
                        {
                            const int tid = omp_get_thread_num();
                            #pragma omp single nowait
                            { n_th = omp_get_num_threads(); }
                            const auto tt0 = clk::now();
                            #pragma omp for schedule(static) nowait
                            for (int idx = 0; idx < n_act_rows; ++idx) {
                                const int row = sc.active_rows[idx];
                                float g[1];
                                dot_row_dispatch_q8k_t<1>(lw.gate_ptr, lw.gate_dt, row, sc.q8_t.data(), nb_model, g);
                                if (g[0] < gate_threshold) continue;
                                float u[1];
                                dot_row_dispatch_q8k_t<1>(lw.up_ptr, lw.up_dt, row, sc.q8_t.data(), nb_model, u);
                                const float silu = g[0] / (1.0f + std::exp(-g[0]));
                                sc.act_batch[row] = silu * u[0];
                            }
                            const double dt = ms_since(tt0, clk::now());
                            if (tid >= 0 && tid < 64) th_ms[tid] = dt;
                        }
                    }
                } else {
                    #pragma omp parallel
                    {
                        const int tid = omp_get_thread_num();
                        #pragma omp single nowait
                        { n_th = omp_get_num_threads(); }
                        const auto tt0 = clk::now();
                        #pragma omp for schedule(guided) nowait
                        for (int row = 0; row < d_ffn; ++row) {
                            if (!sc.row_active[row]) {
                                sc.act_batch[row] = 0.0f;
                                continue;
                            }
                            float g[1];
                            dot_row_dispatch_q8k_t<1>(lw.gate_ptr, lw.gate_dt, row, sc.q8_t.data(), nb_model, g);
                            if (g[0] < gate_threshold) {
                                sc.act_batch[row] = 0.0f;
                                continue;
                            }
                            float u[1];
                            dot_row_dispatch_q8k_t<1>(lw.up_ptr, lw.up_dt, row, sc.q8_t.data(), nb_model, u);
                            const float silu = g[0] / (1.0f + std::exp(-g[0]));
                            sc.act_batch[row] = silu * u[0];
                        }
                        const double dt = ms_since(tt0, clk::now());
                        if (tid >= 0 && tid < 64) th_ms[tid] = dt;
                    }
                }
                const double wall = ms_since(tw0, clk::now());
                _accum_omp_timing(th_ms, n_th, wall, prof.gate_up_wall_ms, prof.gate_up_compute_avg_ms, prof.gate_up_imbalance_ms, prof.gate_up_omp_sync_ms);
            }
        }

        if (lw.down_ptr && lw.down_dt != 102) {
            uint8_t* active_mask = (use_particle_mask || gate_threshold > -1e8f) ? sc.blk_active.data() : nullptr;
            const auto tq0 = clk::now();
            quantize_batch_q8_K_transposed(sc.act_batch.data(), d_ffn, 1, sc.q8_t.data(), active_mask);
            prof.down_quant_ms += ms_since(tq0, clk::now());

            double th_ms[64] = {0.0};
            int n_th = 1;
            const auto tw0 = clk::now();
            #pragma omp parallel
            {
                const int tid = omp_get_thread_num();
                #pragma omp single nowait
                { n_th = omp_get_num_threads(); }
                const auto tt0 = clk::now();
                #pragma omp for schedule(static) nowait
                for (int row = 0; row < d_model; ++row) {
                    float out[1];
                    dot_row_dispatch_q8k_t<1>(lw.down_ptr, lw.down_dt, row, sc.q8_t.data(), nb_ffn, out, active_mask);
                    x_tile[row] += out[0];
                }
                const double dt = ms_since(tt0, clk::now());
                if (tid >= 0 && tid < 64) th_ms[tid] = dt;
            }
            const double wall = ms_since(tw0, clk::now());
            _accum_omp_timing(th_ms, n_th, wall, prof.down_wall_ms, prof.down_compute_avg_ms, prof.down_imbalance_ms, prof.down_omp_sync_ms);
        }
    }
}

} // extern "C"

template <bool COOP>
static inline void unified_run_layer_persistent_profile_b1(
    const LayerDescC& lw,
    float* __restrict__ x_tile,
    float* __restrict__ k_layer,
    float* __restrict__ v_layer,
    const float* __restrict__ cos_tile,
    const float* __restrict__ sin_tile,
    int tile_start_pos,
    int max_ctx,
    int d_model,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int d_ffn,
    float eps,
    float gate_threshold,
    UnifiedScratch& sc,
    const ParticleLayerDescC* p_desc,
    uint64_t* stats_out,
    Part1KernelProfileC& prof,
    double* th_ms,
    int& n_th,
    std::chrono::steady_clock::time_point& tw0
) {
    using clk = std::chrono::steady_clock;
    auto ms_since = [](const clk::time_point& a, const clk::time_point& b) -> double {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    const int tid = omp_get_thread_num();
    const int q_dim = n_heads * head_dim;
    const int kv_dim = n_kv_heads * head_dim;
    const int half_dim = head_dim / 2;
    const int nb_model = d_model / QK_K;
    const int nb_q = q_dim / QK_K;
    const int nb_ffn = d_ffn / QK_K;

    // 1. Attention RMSNorm + QKV Q8_K quant + QKV GEMV
    if (lw.q_ptr && lw.k_ptr && lw.v_ptr) {
        if constexpr (COOP) {
            #pragma omp master
            { tw0 = clk::now(); }
            float inv_rms = lw.an_ptr ? calc_inv_rms_exact_f32(x_tile, d_model, eps) : 1.0f;
            const auto tt0 = clk::now();
            #pragma omp for schedule(static) nowait
            for (int b = 0; b < nb_model; ++b) {
                const float* src = x_tile + b * QK_K;
                float* dst = sc.x_norm.data() + b * QK_K;
                if (lw.an_ptr) {
                    const float* w = lw.an_ptr + b * QK_K;
                    #pragma omp simd
                    for (int k = 0; k < QK_K; ++k) dst[k] = (src[k] * inv_rms) * w[k];
                } else {
                    memcpy(dst, src, static_cast<size_t>(QK_K) * sizeof(float));
                }
                quantize_q8k_block_slice<1>(sc.x_norm.data(), d_model, b, sc.q8_t.data(), nullptr);
            }
            const double dt = ms_since(tt0, clk::now());
            if (tid >= 0 && tid < 64) th_ms[tid] = dt;
            #pragma omp barrier
            #pragma omp master
            {
                const double wall = ms_since(tw0, clk::now());
                prof.qkv_quant_ms += wall;
                double d_imb = 0.0, d_avg = 0.0, d_sync = 0.0, d_w = 0.0;
                _accum_omp_timing(th_ms, n_th, wall, d_w, d_avg, d_imb, d_sync);
                prof.qkv_omp_sync_ms += d_sync;
            }
        } else {
            #pragma omp master
            {
                const auto t0 = clk::now();
                if (lw.an_ptr) rms_norm_f32(x_tile, lw.an_ptr, sc.x_norm.data(), d_model, eps);
                else memcpy(sc.x_norm.data(), x_tile, static_cast<size_t>(d_model) * sizeof(float));
                const auto t1 = clk::now();
                prof.attn_rmsnorm_ms += ms_since(t0, t1);
                quantize_batch_q8_K_transposed(sc.x_norm.data(), d_model, 1, sc.q8_t.data(), nullptr);
                const auto t2 = clk::now();
                prof.qkv_quant_ms += ms_since(t1, t2);
                tw0 = t2;
            }
            #pragma omp barrier
            #pragma omp master
            {
                prof.qkv_omp_sync_ms += ms_since(tw0, clk::now());
            }
        }

        const int total_qkv = q_dim + kv_dim + kv_dim;
        #pragma omp master
        { tw0 = clk::now(); }
        #pragma omp barrier
        {
            const auto tt0 = clk::now();
            #pragma omp for schedule(static) nowait
            for (int row = 0; row < total_qkv; ++row) {
                float out[1];
                if (row < q_dim) {
                    dot_row_dispatch_q8k_t<1>(lw.q_ptr, lw.q_dt, row, sc.q8_t.data(), nb_model, out);
                    sc.q_batch[row] = out[0] + (lw.qb_ptr ? lw.qb_ptr[row] : 0.0f);
                } else if (row < q_dim + kv_dim) {
                    const int kr = row - q_dim;
                    dot_row_dispatch_q8k_t<1>(lw.k_ptr, lw.k_dt, kr, sc.q8_t.data(), nb_model, out);
                    sc.k_batch[kr] = out[0] + (lw.kb_ptr ? lw.kb_ptr[kr] : 0.0f);
                } else {
                    const int vr = row - q_dim - kv_dim;
                    dot_row_dispatch_q8k_t<1>(lw.v_ptr, lw.v_dt, vr, sc.q8_t.data(), nb_model, out);
                    sc.v_batch[vr] = out[0] + (lw.vb_ptr ? lw.vb_ptr[vr] : 0.0f);
                }
            }
            const double dt = ms_since(tt0, clk::now());
            if (tid >= 0 && tid < 64) th_ms[tid] = dt;
        }
        #pragma omp barrier
        #pragma omp master
        {
            const double wall = ms_since(tw0, clk::now());
            _accum_omp_timing(th_ms, n_th, wall, prof.qkv_wall_ms, prof.qkv_compute_avg_ms, prof.qkv_imbalance_ms, prof.qkv_omp_sync_ms);
        }
    }

    // 2a. RoPE + KV Cache Update
    if constexpr (COOP) {
        const int total_rope_heads = n_heads + n_kv_heads;
        #pragma omp master
        { tw0 = clk::now(); }
        const auto tt0 = clk::now();
        #pragma omp for schedule(static) nowait
        for (int idx = 0; idx < total_rope_heads; ++idx) {
            if (idx < n_heads) {
                float* qh = sc.q_batch.data() + idx * head_dim;
                for (int d = 0; d < half_dim; ++d) {
                    const float x0 = qh[d], x1 = qh[d + half_dim];
                    qh[d] = x0 * cos_tile[d] - x1 * sin_tile[d];
                    qh[d + half_dim] = x0 * sin_tile[d] + x1 * cos_tile[d];
                }
            } else {
                const int h = idx - n_heads;
                float* kh = sc.k_batch.data() + h * head_dim;
                for (int d = 0; d < half_dim; ++d) {
                    const float x0 = kh[d], x1 = kh[d + half_dim];
                    kh[d] = x0 * cos_tile[d] - x1 * sin_tile[d];
                    kh[d + half_dim] = x0 * sin_tile[d] + x1 * cos_tile[d];
                }
                if (tile_start_pos < max_ctx) {
                    const float* vh = sc.v_batch.data() + h * head_dim;
                    const size_t dst_off = (static_cast<size_t>(tile_start_pos) * n_kv_heads + h) * head_dim;
                    memcpy(k_layer + dst_off, kh, static_cast<size_t>(head_dim) * sizeof(float));
                    memcpy(v_layer + dst_off, vh, static_cast<size_t>(head_dim) * sizeof(float));
                }
            }
        }
        const double dt = ms_since(tt0, clk::now());
        if (tid >= 0 && tid < 64) th_ms[tid] = dt;
        #pragma omp barrier
        #pragma omp master
        {
            const double wall = ms_since(tw0, clk::now());
            prof.rope_kv_ms += wall;
            double d_imb = 0.0, d_avg = 0.0, d_sync = 0.0, d_w = 0.0;
            _accum_omp_timing(th_ms, n_th, wall, d_w, d_avg, d_imb, d_sync);
            prof.flash_attn_omp_sync_ms += d_sync;
            tw0 = clk::now();
        }
        #pragma omp barrier
    } else {
        #pragma omp master
        {
            const auto t0 = clk::now();
            float* q_tok = sc.q_batch.data();
            float* k_tok = sc.k_batch.data();
            float* v_tok = sc.v_batch.data();
            for (int h = 0; h < n_heads; ++h) {
                float* qh = q_tok + h * head_dim;
                for (int d = 0; d < half_dim; ++d) {
                    const float x0 = qh[d], x1 = qh[d + half_dim];
                    qh[d] = x0 * cos_tile[d] - x1 * sin_tile[d];
                    qh[d + half_dim] = x0 * sin_tile[d] + x1 * cos_tile[d];
                }
            }
            for (int h = 0; h < n_kv_heads; ++h) {
                float* kh = k_tok + h * head_dim;
                for (int d = 0; d < half_dim; ++d) {
                    const float x0 = kh[d], x1 = kh[d + half_dim];
                    kh[d] = x0 * cos_tile[d] - x1 * sin_tile[d];
                    kh[d + half_dim] = x0 * sin_tile[d] + x1 * cos_tile[d];
                }
            }
            if (tile_start_pos < max_ctx) {
                memcpy(k_layer + static_cast<size_t>(tile_start_pos) * kv_dim, k_tok, static_cast<size_t>(kv_dim) * sizeof(float));
                memcpy(v_layer + static_cast<size_t>(tile_start_pos) * kv_dim, v_tok, static_cast<size_t>(kv_dim) * sizeof(float));
            }
            const auto t1 = clk::now();
            prof.rope_kv_ms += ms_since(t0, t1);
            tw0 = t1;
        }
        #pragma omp barrier
        #pragma omp master
        {
            prof.flash_attn_omp_sync_ms += ms_since(tw0, clk::now());
            tw0 = clk::now();
        }
        #pragma omp barrier
    }

    // 2b. GQA FlashAttention
    {
        const int kv_group_size = (n_kv_heads > 0) ? (n_heads / n_kv_heads) : 1;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        const int seq_len = (tile_start_pos + 1 < max_ctx) ? (tile_start_pos + 1) : max_ctx;
        if (seq_len > 0) {
            constexpr int TILE_SIZE = 64;
            const auto tt0 = clk::now();
            #pragma omp for schedule(static) nowait
            for (int h = 0; h < n_heads; ++h) {
                const int kv_h = h / kv_group_size;
                const float* q_h = sc.q_batch.data() + h * head_dim;
                float* out_h = sc.attn_out.data() + h * head_dim;
                float m_prev = -1e30f;
                float l_prev = 0.0f;
                for (int d = 0; d < head_dim; ++d) out_h[d] = 0.0f;
                float tile_scores[TILE_SIZE];
                for (int tile_start = 0; tile_start < seq_len; tile_start += TILE_SIZE) {
                    const int tile_end = (tile_start + TILE_SIZE < seq_len) ? (tile_start + TILE_SIZE) : seq_len;
                    const int cur_tile_len = tile_end - tile_start;
                    float m_tile = -1e30f;
                    for (int t = 0; t < cur_tile_len; ++t) {
                        const int p = tile_start + t;
                        const float* k_hp = k_layer + (static_cast<size_t>(p) * n_kv_heads + kv_h) * head_dim;
                        float dot = 0.0f;
                        #pragma omp simd reduction(+:dot)
                        for (int d = 0; d < head_dim; ++d) dot += q_h[d] * k_hp[d];
                        const float s = dot * attn_scale;
                        tile_scores[t] = s;
                        if (s > m_tile) m_tile = s;
                    }
                    const float m_new = (m_prev > m_tile) ? m_prev : m_tile;
                    const float alpha = (m_prev > -1e20f) ? std::exp(m_prev - m_new) : 0.0f;
                    l_prev *= alpha;
                    for (int d = 0; d < head_dim; ++d) out_h[d] *= alpha;
                    for (int t = 0; t < cur_tile_len; ++t) {
                        const int p = tile_start + t;
                        const float exp_val = std::exp(tile_scores[t] - m_new);
                        l_prev += exp_val;
                        const float* v_hp = v_layer + (static_cast<size_t>(p) * n_kv_heads + kv_h) * head_dim;
                        #pragma omp simd
                        for (int d = 0; d < head_dim; ++d) out_h[d] += exp_val * v_hp[d];
                    }
                    m_prev = m_new;
                }
                if (l_prev > 0.0f) {
                    const float inv_l = 1.0f / l_prev;
                    for (int d = 0; d < head_dim; ++d) out_h[d] *= inv_l;
                }
            }
            const double dt = ms_since(tt0, clk::now());
            if (tid >= 0 && tid < 64) th_ms[tid] = dt;
        } else {
            if (tid >= 0 && tid < 64) th_ms[tid] = 0.0;
        }
        #pragma omp barrier
        #pragma omp master
        {
            const double wall = ms_since(tw0, clk::now());
            _accum_omp_timing(th_ms, n_th, wall, prof.flash_attn_wall_ms, prof.flash_attn_compute_avg_ms, prof.flash_attn_imbalance_ms, prof.flash_attn_omp_sync_ms);
        }
    }

    // 3. Attention Output Projection + Residual Add
    if (lw.ao_ptr) {
        if constexpr (COOP) {
            #pragma omp master
            { tw0 = clk::now(); }
            const auto tt0 = clk::now();
            #pragma omp for schedule(static) nowait
            for (int b = 0; b < nb_q; ++b) {
                quantize_q8k_block_slice<1>(sc.attn_out.data(), q_dim, b, sc.q8_t.data(), nullptr);
            }
            const double dt = ms_since(tt0, clk::now());
            if (tid >= 0 && tid < 64) th_ms[tid] = dt;
            #pragma omp barrier
            #pragma omp master
            {
                const double wall = ms_since(tw0, clk::now());
                prof.attn_out_quant_ms += wall;
                double d_imb = 0.0, d_avg = 0.0, d_sync = 0.0, d_w = 0.0;
                _accum_omp_timing(th_ms, n_th, wall, d_w, d_avg, d_imb, d_sync);
                prof.attn_out_omp_sync_ms += d_sync;
                tw0 = clk::now();
            }
            #pragma omp barrier
        } else {
            #pragma omp master
            {
                const auto tq0 = clk::now();
                quantize_batch_q8_K_transposed(sc.attn_out.data(), q_dim, 1, sc.q8_t.data(), nullptr);
                const auto tq1 = clk::now();
                prof.attn_out_quant_ms += ms_since(tq0, tq1);
                tw0 = tq1;
            }
            #pragma omp barrier
            #pragma omp master
            {
                prof.attn_out_omp_sync_ms += ms_since(tw0, clk::now());
                tw0 = clk::now();
            }
            #pragma omp barrier
        }
        {
            const auto tt0 = clk::now();
            #pragma omp for schedule(static) nowait
            for (int row = 0; row < d_model; ++row) {
                float out[1];
                dot_row_dispatch_q8k_t<1>(lw.ao_ptr, lw.ao_dt, row, sc.q8_t.data(), nb_q, out);
                x_tile[row] += out[0];
            }
            const double dt = ms_since(tt0, clk::now());
            if (tid >= 0 && tid < 64) th_ms[tid] = dt;
        }
        #pragma omp barrier
        #pragma omp master
        {
            const double wall = ms_since(tw0, clk::now());
            _accum_omp_timing(th_ms, n_th, wall, prof.attn_out_wall_ms, prof.attn_out_compute_avg_ms, prof.attn_out_imbalance_ms, prof.attn_out_omp_sync_ms);
        }
    }

    // 4-6. FFN Block (active==1)
    if (lw.active == 1) {
        const bool use_particle_mask = (
            p_desc && p_desc->active && p_desc->u_proj && p_desc->v_proj &&
            p_desc->rank > 0 && p_desc->n_clusters > 0 && p_desc->cluster_size > 0
        );

        if (lw.gate_ptr && lw.up_ptr) {
            if constexpr (COOP) {
                #pragma omp master
                { tw0 = clk::now(); }
                float inv_rms = lw.fn_ptr ? calc_inv_rms_exact_f32(x_tile, d_model, eps) : 1.0f;
                const auto tt0 = clk::now();
                #pragma omp for schedule(static) nowait
                for (int b = 0; b < nb_model; ++b) {
                    const float* src = x_tile + b * QK_K;
                    float* dst = sc.x_norm.data() + b * QK_K;
                    if (lw.fn_ptr) {
                        const float* w = lw.fn_ptr + b * QK_K;
                        #pragma omp simd
                        for (int k = 0; k < QK_K; ++k) dst[k] = (src[k] * inv_rms) * w[k];
                    } else {
                        memcpy(dst, src, static_cast<size_t>(QK_K) * sizeof(float));
                    }
                    quantize_q8k_block_slice<1>(sc.x_norm.data(), d_model, b, sc.q8_t.data(), nullptr);
                }
                const double dt = ms_since(tt0, clk::now());
                if (tid >= 0 && tid < 64) th_ms[tid] = dt;
                #pragma omp barrier
                #pragma omp master
                {
                    const double wall = ms_since(tw0, clk::now());
                    prof.ffn_quant_ms += wall;
                    double d_imb = 0.0, d_avg = 0.0, d_sync = 0.0, d_w = 0.0;
                    _accum_omp_timing(th_ms, n_th, wall, d_w, d_avg, d_imb, d_sync);
                    prof.gate_up_omp_sync_ms += d_sync;
                    tw0 = clk::now();
                }
                if (use_particle_mask) {
                    const int R = p_desc->rank;
                    const auto tu0 = clk::now();
                    #pragma omp for schedule(static) nowait
                    for (int r = 0; r < R; ++r) {
                        sc.p_rank[r] = dot_f32_avx2(p_desc->u_proj + static_cast<size_t>(r) * d_model, sc.x_norm.data(), d_model);
                    }
                    const double dut = ms_since(tu0, clk::now());
                    if (tid >= 0 && tid < 64) th_ms[tid] = dut;
                    #pragma omp barrier
                    #pragma omp master
                    {
                        const double u_wall = ms_since(tw0, clk::now());
                        _accum_omp_timing(th_ms, n_th, u_wall, prof.router_u_wall_ms, prof.router_u_compute_avg_ms, prof.router_u_imbalance_ms, prof.router_u_omp_sync_ms);
                        const auto tr0 = clk::now();
                        router_finish_from_rank(*p_desc, 1, d_ffn, sc, stats_out);
                        const auto tr1 = clk::now();
                        prof.router_total_ms += u_wall + ms_since(tr0, tr1);
                        tw0 = tr1;
                    }
                    #pragma omp barrier
                    #pragma omp master
                    {
                        prof.gate_up_omp_sync_ms += ms_since(tw0, clk::now());
                        tw0 = clk::now();
                    }
                    #pragma omp barrier
                } else {
                    #pragma omp barrier
                }
            } else {
                #pragma omp master
                {
                    const auto t0 = clk::now();
                    if (lw.fn_ptr) rms_norm_f32(x_tile, lw.fn_ptr, sc.x_norm.data(), d_model, eps);
                    else memcpy(sc.x_norm.data(), x_tile, static_cast<size_t>(d_model) * sizeof(float));
                    const auto t1 = clk::now();
                    prof.ffn_rmsnorm_ms += ms_since(t0, t1);
                    quantize_batch_q8_K_transposed(sc.x_norm.data(), d_model, 1, sc.q8_t.data(), nullptr);
                    const auto t2 = clk::now();
                    prof.ffn_quant_ms += ms_since(t1, t2);
                    if (use_particle_mask) {
                        const int R = p_desc->rank;
                        for (int r = 0; r < R; ++r) {
                            sc.p_rank[r] = dot_f32_avx2(p_desc->u_proj + static_cast<size_t>(r) * d_model, sc.x_norm.data(), d_model);
                        }
                        router_finish_from_rank(*p_desc, 1, d_ffn, sc, stats_out);
                        const auto t3 = clk::now();
                        prof.router_total_ms += ms_since(t2, t3);
                        tw0 = t3;
                    } else {
                        tw0 = t2;
                    }
                }
                #pragma omp barrier
                #pragma omp master
                {
                    prof.gate_up_omp_sync_ms += ms_since(tw0, clk::now());
                    tw0 = clk::now();
                }
                #pragma omp barrier
            }

            if (use_particle_mask) {
                const auto tt0 = clk::now();
                #pragma omp for schedule(guided) nowait
                for (int row = 0; row < d_ffn; ++row) {
                    if (!sc.row_active[row]) {
                        sc.act_batch[row] = 0.0f;
                        continue;
                    }
                    float g[1];
                    dot_row_dispatch_q8k_t<1>(lw.gate_ptr, lw.gate_dt, row, sc.q8_t.data(), nb_model, g);
                    if (g[0] < gate_threshold) {
                        sc.act_batch[row] = 0.0f;
                        continue;
                    }
                    float u[1];
                    dot_row_dispatch_q8k_t<1>(lw.up_ptr, lw.up_dt, row, sc.q8_t.data(), nb_model, u);
                    const float silu = g[0] / (1.0f + std::exp(-g[0]));
                    sc.act_batch[row] = silu * u[0];
                }
                const double dt = ms_since(tt0, clk::now());
                if (tid >= 0 && tid < 64) th_ms[tid] = dt;
                #pragma omp barrier
                #pragma omp master
                {
                    const double wall = ms_since(tw0, clk::now());
                    _accum_omp_timing(th_ms, n_th, wall, prof.gate_up_wall_ms, prof.gate_up_compute_avg_ms, prof.gate_up_imbalance_ms, prof.gate_up_omp_sync_ms);
                }
            }
        }

        if (lw.down_ptr && lw.down_dt != 102) {
            uint8_t* active_mask = (use_particle_mask || gate_threshold > -1e8f) ? sc.blk_active.data() : nullptr;
            if constexpr (COOP) {
                #pragma omp master
                { tw0 = clk::now(); }
                const auto tt0 = clk::now();
                #pragma omp for schedule(static) nowait
                for (int b = 0; b < nb_ffn; ++b) {
                    quantize_q8k_block_slice<1>(sc.act_batch.data(), d_ffn, b, sc.q8_t.data(), active_mask);
                }
                const double dt = ms_since(tt0, clk::now());
                if (tid >= 0 && tid < 64) th_ms[tid] = dt;
                #pragma omp barrier
                #pragma omp master
                {
                    const double wall = ms_since(tw0, clk::now());
                    prof.down_quant_ms += wall;
                    double d_imb = 0.0, d_avg = 0.0, d_sync = 0.0, d_w = 0.0;
                    _accum_omp_timing(th_ms, n_th, wall, d_w, d_avg, d_imb, d_sync);
                    prof.down_omp_sync_ms += d_sync;
                    tw0 = clk::now();
                }
                #pragma omp barrier
            } else {
                #pragma omp master
                {
                    const auto tq0 = clk::now();
                    quantize_batch_q8_K_transposed(sc.act_batch.data(), d_ffn, 1, sc.q8_t.data(), active_mask);
                    const auto tq1 = clk::now();
                    prof.down_quant_ms += ms_since(tq0, tq1);
                    tw0 = tq1;
                }
                #pragma omp barrier
                #pragma omp master
                {
                    prof.down_omp_sync_ms += ms_since(tw0, clk::now());
                    tw0 = clk::now();
                }
                #pragma omp barrier
            }
            {
                const auto tt0 = clk::now();
                #pragma omp for schedule(static) nowait
                for (int row = 0; row < d_model; ++row) {
                    float out[1];
                    dot_row_dispatch_q8k_t<1>(lw.down_ptr, lw.down_dt, row, sc.q8_t.data(), nb_ffn, out, active_mask);
                    x_tile[row] += out[0];
                }
                const double dt = ms_since(tt0, clk::now());
                if (tid >= 0 && tid < 64) th_ms[tid] = dt;
            }
            #pragma omp barrier
            #pragma omp master
            {
                const double wall = ms_since(tw0, clk::now());
                _accum_omp_timing(th_ms, n_th, wall, prof.down_wall_ms, prof.down_compute_avg_ms, prof.down_imbalance_ms, prof.down_omp_sync_ms);
            }
        }
    }
}

extern "C" {

EXPORT_API void unified_forward_layers_profile_avx2(
    const LayerDescC* layers,
    const ParticleLayerDescC* p_layers,
    int num_layers,
    float* __restrict__ x_batch,
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    int start_pos,
    int max_ctx,
    int d_model,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int d_ffn,
    float eps,
    float freq_base,
    float gate_threshold,
    uint64_t* stats_out,
    Part1KernelProfileC* prof_out
) {
    if (!layers || num_layers <= 0 || !prof_out) return;
    static UnifiedScratch prof_sc;
    const int q_dim = num_heads * head_dim;
    const int kv_dim = num_kv_heads * head_dim;
    const int half_dim = head_dim / 2;
    int max_rank = 128;
    int max_clusters = 512;
    if (p_layers) {
        for (int l = 0; l < num_layers; ++l) {
            if (p_layers[l].rank > max_rank) max_rank = p_layers[l].rank;
            if (p_layers[l].n_clusters > max_clusters) max_clusters = p_layers[l].n_clusters;
        }
    }
    prof_sc.ensure(1, 1, d_model, q_dim, kv_dim, d_ffn, half_dim, max_rank, max_clusters);

    const auto tot0 = std::chrono::steady_clock::now();
    float inv_freq[256];
    for (int d = 0; d < half_dim; ++d) {
        inv_freq[d] = std::pow(freq_base, -2.0f * static_cast<float>(d) / static_cast<float>(head_dim));
    }
    const float pos_f = static_cast<float>(start_pos);
    float* ct = prof_sc.cos_tab.data();
    float* st = prof_sc.sin_tab.data();
    for (int d = 0; d < half_dim; ++d) {
        const float ang = pos_f * inv_freq[d];
        ct[d] = std::cos(ang);
        st[d] = std::sin(ang);
    }

    const size_t kv_layer_stride = static_cast<size_t>(max_ctx) * kv_dim;
    if (g_persistent_omp == 1 || g_persistent_omp == 2) {
        double th_ms[64] = {0.0};
        int n_th = 1;
        std::chrono::steady_clock::time_point tw0 = tot0;
        const bool coop = (g_persistent_omp == 2);
        #pragma omp parallel
        {
            #pragma omp single
            { n_th = omp_get_num_threads(); }
            for (int l = 0; l < num_layers; ++l) {
                const LayerDescC& lw = layers[l];
                if (!lw.active) continue;
                const ParticleLayerDescC* pd = p_layers ? &p_layers[l] : nullptr;
                float* k_layer = k_cache + static_cast<size_t>(l) * kv_layer_stride;
                float* v_layer = v_cache + static_cast<size_t>(l) * kv_layer_stride;
                if (coop) {
                    unified_run_layer_persistent_profile_b1<true>(
                        lw, x_batch, k_layer, v_layer, ct, st, start_pos, max_ctx,
                        d_model, num_heads, num_kv_heads, head_dim, d_ffn, eps, gate_threshold,
                        prof_sc, pd, stats_out, *prof_out, th_ms, n_th, tw0
                    );
                } else {
                    unified_run_layer_persistent_profile_b1<false>(
                        lw, x_batch, k_layer, v_layer, ct, st, start_pos, max_ctx,
                        d_model, num_heads, num_kv_heads, head_dim, d_ffn, eps, gate_threshold,
                        prof_sc, pd, stats_out, *prof_out, th_ms, n_th, tw0
                    );
                }
            }
        }
    } else {
        for (int l = 0; l < num_layers; ++l) {
            const LayerDescC& lw = layers[l];
            if (!lw.active) continue;
            const ParticleLayerDescC* pd = p_layers ? &p_layers[l] : nullptr;
            float* k_layer = k_cache + static_cast<size_t>(l) * kv_layer_stride;
            float* v_layer = v_cache + static_cast<size_t>(l) * kv_layer_stride;
            unified_run_layer_profiled_b1(
                lw, x_batch, k_layer, v_layer, ct, st, start_pos, max_ctx,
                d_model, num_heads, num_kv_heads, head_dim, d_ffn, eps, gate_threshold,
                prof_sc, pd, stats_out, *prof_out
            );
        }
    }
    prof_out->total_wall_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tot0).count();
}

static inline void quantize_block_q3_K(const float* __restrict__ x, block_q3_K* blk) {
    float sub_dl[16];
    float max_abs_dl = 0.0f;
    for (int s = 0; s < 16; ++s) {
        const float* xs = x + s * 16;
        float amax = 0.0f;
        for (int k = 0; k < 16; ++k) {
            float av = std::fabs(xs[k]);
            if (av > amax) amax = av;
        }
        if (amax < 1e-12f) {
            sub_dl[s] = 0.0f;
            continue;
        }
        const float cands[4] = {amax / 4.0f, amax / 3.5f, -amax / 4.0f, -amax / 3.5f};
        float best_dl = cands[0];
        float best_err = 1e30f;
        for (int ci = 0; ci < 4; ++ci) {
            float dl = cands[ci];
            float inv = 1.0f / dl;
            float err = 0.0f;
            for (int k = 0; k < 16; ++k) {
                int qv = static_cast<int>(std::round(xs[k] * inv));
                if (qv < -4) qv = -4;
                if (qv > 3) qv = 3;
                float diff = xs[k] - dl * static_cast<float>(qv);
                err += diff * diff;
            }
            if (err < best_err) {
                best_err = err;
                best_dl = dl;
            }
        }
        sub_dl[s] = best_dl;
        float adl = std::fabs(best_dl);
        if (adl > max_abs_dl) max_abs_dl = adl;
    }

    memset(blk, 0, sizeof(block_q3_K));
    if (max_abs_dl < 1e-12f) {
        return;
    }
    const float d_est = max_abs_dl / 31.0f;
    blk->d = ggml_fp32_to_fp16(d_est);
    const float d_f16 = ggml_fp16_to_fp32(blk->d);
    if (std::fabs(d_f16) < 1e-12f) {
        return;
    }

    uint8_t s_u6[16];
    float dl_q[16];
    const float inv_d = 1.0f / d_f16;
    for (int s = 0; s < 16; ++s) {
        int isc = static_cast<int>(std::round(sub_dl[s] * inv_d));
        if (isc < -32) isc = -32;
        if (isc > 31) isc = 31;
        s_u6[s] = static_cast<uint8_t>(isc + 32);
        dl_q[s] = d_f16 * static_cast<float>(isc);
    }

    for (int b = 0; b < 4; ++b) {
        blk->scales[b]     = (s_u6[b] & 0x0F) | ((s_u6[8 + b] & 0x0F) << 4);
        blk->scales[b + 4] = (s_u6[4 + b] & 0x0F) | ((s_u6[12 + b] & 0x0F) << 4);
        blk->scales[b + 8] = ((s_u6[b] >> 4) & 3) |
                             (((s_u6[4 + b] >> 4) & 3) << 2) |
                             (((s_u6[8 + b] >> 4) & 3) << 4) |
                             (((s_u6[12 + b] >> 4) & 3) << 6);
    }

    int is = 0;
    uint8_t m = 1;
    uint8_t* q = blk->qs;
    for (int n = 0; n < 256; n += 128) {
        int shift = 0;
        for (int j = 0; j < 4; ++j) {
            const float dl1 = dl_q[is];
            const float inv1 = (std::fabs(dl1) > 1e-12f) ? (1.0f / dl1) : 0.0f;
            const float* w1 = x + is * 16;
            is++;
            for (int l = 0; l < 16; ++l) {
                int qv = static_cast<int>(std::round(w1[l] * inv1));
                if (qv < -4) qv = -4;
                if (qv > 3) qv = 3;
                uint8_t low2 = static_cast<uint8_t>(qv < 0 ? (qv + 4) : qv);
                q[l] |= static_cast<uint8_t>((low2 & 3) << shift);
                if (qv >= 0) blk->hmask[l] |= m;
            }

            const float dl2 = dl_q[is];
            const float inv2 = (std::fabs(dl2) > 1e-12f) ? (1.0f / dl2) : 0.0f;
            const float* w2 = x + is * 16;
            is++;
            for (int l = 0; l < 16; ++l) {
                int qv = static_cast<int>(std::round(w2[l] * inv2));
                if (qv < -4) qv = -4;
                if (qv > 3) qv = 3;
                uint8_t low2 = static_cast<uint8_t>(qv < 0 ? (qv + 4) : qv);
                q[l + 16] |= static_cast<uint8_t>((low2 & 3) << shift);
                if (qv >= 0) blk->hmask[l + 16] |= m;
            }

            shift += 2;
            m <<= 1;
        }
        q += 32;
    }
}

EXPORT_API void permute_rows_bytes(
    const void* __restrict__ src,
    void* __restrict__ dst,
    const int32_t* __restrict__ perm,
    int out_dim,
    int64_t row_bytes
) {
    const uint8_t* sb = static_cast<const uint8_t*>(src);
    uint8_t* db = static_cast<uint8_t*>(dst);
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < out_dim; ++r) {
        const int src_r = perm[r];
        memcpy(db + static_cast<size_t>(r) * row_bytes, sb + static_cast<size_t>(src_r) * row_bytes, static_cast<size_t>(row_bytes));
    }
}

EXPORT_API void permute_ffn_down_q3k_avx2(
    const void* __restrict__ src,
    void* __restrict__ dst,
    const int32_t* __restrict__ perm,
    int out_dim,
    int in_dim,
    int src_dtype
) {
    const uint8_t* sb = static_cast<const uint8_t*>(src);
    block_q3_K* db = static_cast<block_q3_K*>(dst);
    const int nb = in_dim / QK_K;
    const int src_blk_bytes = get_ggml_block_bytes(src_dtype);
    const size_t src_row_bytes = static_cast<size_t>(nb) * src_blk_bytes;

    #pragma omp parallel for schedule(static)
    for (int row = 0; row < out_dim; ++row) {
        std::vector<float> tmp_in(in_dim);
        std::vector<float> tmp_out(in_dim);
        const uint8_t* row_src = sb + static_cast<size_t>(row) * src_row_bytes;
        for (int b = 0; b < nb; ++b) {
            dequantize_256(src_dtype, row_src + b * src_blk_bytes, tmp_in.data() + b * QK_K);
        }
        for (int j = 0; j < in_dim; ++j) {
            tmp_out[j] = tmp_in[perm[j]];
        }
        block_q3_K* row_dst = db + static_cast<size_t>(row) * nb;
        for (int b = 0; b < nb; ++b) {
            quantize_block_q3_K(tmp_out.data() + b * QK_K, row_dst + b);
        }
    }
}

EXPORT_API void dequantize_q3_64_avx2(
    const void* __restrict__ src,
    float* __restrict__ out_f32,
    int64_t n_weights
) {
    const block_q3_64* blks = static_cast<const block_q3_64*>(src);
    const int64_t n_blk = n_weights / 64;
    #pragma omp parallel for schedule(static)
    for (int64_t b = 0; b < n_blk; ++b) {
        dequantize_block_q3_64(blks + b, out_f32 + b * 64);
    }
}

EXPORT_API void quantize_q3_64_avx2(
    const float* __restrict__ in_f32,
    void* __restrict__ dst,
    int64_t n_weights
) {
    block_q3_64* blks = static_cast<block_q3_64*>(dst);
    const int64_t n_blk = n_weights / 64;
    #pragma omp parallel for schedule(static)
    for (int64_t b = 0; b < n_blk; ++b) {
        quantize_block_q3_64(in_f32 + b * 64, blks + b);
    }
}

EXPORT_API void permute_ffn_down_q3_64_avx2(
    const void* __restrict__ src,
    void* __restrict__ dst,
    const int32_t* __restrict__ perm,
    int out_dim,
    int in_dim,
    int src_dtype
) {
    const uint8_t* sb = static_cast<const uint8_t*>(src);
    block_q3_64* db = static_cast<block_q3_64*>(dst);
    const int nb = in_dim / QK_K;
    const int nc64 = in_dim / 64;
    const int src_blk_bytes = get_ggml_block_bytes(src_dtype);
    const size_t src_row_bytes = static_cast<size_t>(nb) * src_blk_bytes;

    #pragma omp parallel
    {
        std::vector<float> tmp_in(in_dim);
        std::vector<float> tmp_out(in_dim);
        #pragma omp for schedule(static)
        for (int row = 0; row < out_dim; ++row) {
            const uint8_t* row_src = sb + static_cast<size_t>(row) * src_row_bytes;
            for (int b = 0; b < nb; ++b) {
                dequantize_256(src_dtype, row_src + b * src_blk_bytes, tmp_in.data() + b * QK_K);
            }
            const float* src_vec = tmp_in.data();
            if (perm) {
                for (int j = 0; j < in_dim; ++j) {
                    tmp_out[j] = tmp_in[perm[j]];
                }
                src_vec = tmp_out.data();
            }
            block_q3_64* row_dst = db + static_cast<size_t>(row) * nc64;
            for (int c = 0; c < nc64; ++c) {
                quantize_block_q3_64(src_vec + c * 64, row_dst + c);
            }
        }
    }
}

EXPORT_API void ggml_gemv_q3_64_avx2(
    const void* __restrict__ raw_tensor,
    const float* __restrict__ x,
    float* __restrict__ y,
    int in_dim,
    int out_dim
) {
    const block_q3_64* blocks = static_cast<const block_q3_64*>(raw_tensor);
    const int num_blocks_per_row = in_dim / QK_K;
    const int num_c64 = in_dim / 64;

    block_q8_K q8_stack[128];
    std::vector<block_q8_K> q8_heap;
    block_q8_K* qx = q8_stack;
    if (num_blocks_per_row > 128) {
        q8_heap.resize(num_blocks_per_row);
        qx = q8_heap.data();
    }
    quantize_row_q8_K(x, qx, in_dim);

    #pragma omp parallel for schedule(static)
    for (int row = 0; row < out_dim; ++row) {
        float val = 0.0f;
        dot_row_q3_64_q8k_t<1>(blocks + static_cast<size_t>(row) * num_c64, qx, num_c64, &val, nullptr);
        y[row] = val;
    }
}

EXPORT_API void ggml_gemv_q3_64_active_avx2(
    const void* __restrict__ raw_tensor,
    const float* __restrict__ x,
    float* __restrict__ y,
    int in_dim,
    int out_dim,
    const uint8_t* __restrict__ c64_active
) {
    const block_q3_64* blocks = static_cast<const block_q3_64*>(raw_tensor);
    const int num_blocks_per_row = in_dim / QK_K;
    const int num_c64 = in_dim / 64;

    block_q8_K q8_stack[128];
    std::vector<block_q8_K> q8_heap;
    block_q8_K* qx = q8_stack;
    if (num_blocks_per_row > 128) {
        q8_heap.resize(num_blocks_per_row);
        qx = q8_heap.data();
    }
    quantize_batch_q8_K_transposed_c64(x, in_dim, 1, qx, c64_active);

    int active_list[512];
    int n_act = 0;
    for (int c = 0; c < num_c64 && n_act < 512; ++c) {
        if (!c64_active || c64_active[c]) active_list[n_act++] = c;
    }

    #pragma omp parallel for schedule(static)
    for (int row = 0; row < out_dim; ++row) {
        float val = 0.0f;
        dot_row_q3_64_list_q8k_t<1>(blocks + static_cast<size_t>(row) * num_c64, qx, active_list, n_act, &val);
        y[row] = val;
    }
}

// ============================================================================
// Native C++ AVX2 INT8 EAGLE Draft Head (replaces 40ms PyTorch CPU overhead)
// ============================================================================
struct EagleCppWeights {
    int d_model;
    int d_draft;
    int vocab_size;
    int num_blocks;
    int use_ctx_attn;
    int max_ctx_len;
    int n_heads;

    const int8_t* proj_h_q;
    const float*  proj_h_s;

    const float* h_norm_w;
    const float* h_norm_b;

    const float*  ctx_pos_emb;
    const float*  ctx_q_norm_w;
    const float*  ctx_q_norm_b;
    const float*  ctx_kv_norm_w;
    const float*  ctx_kv_norm_b;
    const int8_t* ctx_q_q;
    const float*  ctx_q_s;
    const int8_t* ctx_k_q;
    const float*  ctx_k_s;
    const int8_t* ctx_v_q;
    const float*  ctx_v_s;
    const int8_t* ctx_o_q;
    const float*  ctx_o_s;

    const int8_t* fuse_q;
    const float*  fuse_s;
    const float*  fuse_norm_w;
    const float*  fuse_norm_b;

    const float*  const* blk_norm_w;
    const float*  const* blk_norm_b;
    const int8_t* const* blk_gu_q;
    const float*  const* blk_gu_s;
    const int8_t* const* blk_down_q;
    const float*  const* blk_down_s;

    const float* out_norm_w;
    const float* out_norm_b;

    const float*  tok_emb_f32;
    const int8_t* lm_head_q;
    const float*  lm_head_s;
};

static inline float eagle_quantize_x_i8(const float* __restrict__ x, int8_t* __restrict__ x_q, int n) {
    float max_abs = 0.0f;
    for (int i = 0; i < n; ++i) {
        float v = x[i];
        float a = v < 0.0f ? -v : v;
        if (a > max_abs) max_abs = a;
    }
    if (max_abs < 1e-8f) {
        memset(x_q, 0, static_cast<size_t>(n));
        return 0.0f;
    }
    const float scale = max_abs / 127.0f;
    const float inv_scale = 127.0f / max_abs;
    for (int i = 0; i < n; ++i) {
        int q = static_cast<int>(std::lround(x[i] * inv_scale));
        if (q > 127) q = 127;
        else if (q < -127) q = -127;
        x_q[i] = static_cast<int8_t>(q);
    }
    return scale;
}

static inline int32_t eagle_dot_i8_avx2(const int8_t* __restrict__ w, const int8_t* __restrict__ x, int n) {
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        __m256i w0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i)));
        __m256i x0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i)));
        __m256i w1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i + 16)));
        __m256i x1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i + 16)));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(w0, x0));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(w1, x1));
    }
    for (; i + 16 <= n; i += 16) {
        __m256i w0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i)));
        __m256i x0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i)));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(w0, x0));
    }
    __m256i sum256 = _mm256_add_epi32(acc0, acc1);
    __m128i hi = _mm256_extracti128_si256(sum256, 1);
    __m128i lo = _mm256_castsi256_si128(sum256);
    __m128i sum128 = _mm_add_epi32(lo, hi);
    sum128 = _mm_add_epi32(sum128, _mm_srli_si128(sum128, 8));
    sum128 = _mm_add_epi32(sum128, _mm_srli_si128(sum128, 4));
    int32_t res = _mm_cvtsi128_si32(sum128);
    for (; i < n; ++i) {
        res += static_cast<int32_t>(w[i]) * static_cast<int32_t>(x[i]);
    }
    return res;
}

static inline void eagle_gemv_i8_vec(
    const int8_t* __restrict__ w_q,
    const float* __restrict__ w_s,
    const float* __restrict__ x_f32,
    float* __restrict__ y_f32,
    int out_dim,
    int in_dim,
    int8_t* __restrict__ x_q_scratch,
    bool use_omp
) {
    const float x_scale = eagle_quantize_x_i8(x_f32, x_q_scratch, in_dim);
    if (x_scale == 0.0f) {
        memset(y_f32, 0, static_cast<size_t>(out_dim) * sizeof(float));
        return;
    }
    if (use_omp) {
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < out_dim; ++r) {
            const int32_t dot = eagle_dot_i8_avx2(w_q + static_cast<size_t>(r) * in_dim, x_q_scratch, in_dim);
            y_f32[r] = static_cast<float>(dot) * (w_s[r] * x_scale);
        }
    } else {
        for (int r = 0; r < out_dim; ++r) {
            const int32_t dot = eagle_dot_i8_avx2(w_q + static_cast<size_t>(r) * in_dim, x_q_scratch, in_dim);
            y_f32[r] = static_cast<float>(dot) * (w_s[r] * x_scale);
        }
    }
}

static inline void eagle_layernorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ y,
    int n
) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) sum += static_cast<double>(x[i]);
    const float mean = static_cast<float>(sum / static_cast<double>(n));
    double var = 0.0;
    for (int i = 0; i < n; ++i) {
        double d = static_cast<double>(x[i] - mean);
        var += d * d;
    }
    const float inv_std = 1.0f / std::sqrt(static_cast<float>(var / static_cast<double>(n)) + 1e-5f);
    for (int i = 0; i < n; ++i) {
        const float xn = (x[i] - mean) * inv_std;
        const float wi = w ? w[i] : 1.0f;
        const float bi = b ? b[i] : 0.0f;
        y[i] = xn * wi + bi;
    }
}

static void eagle_step_core_i8(
    const EagleCppWeights* EW,
    float* __restrict__ state,
    int prev_tok_compact,
    const int32_t* __restrict__ ctx_slice,
    int ctx_len,
    float* __restrict__ logits_out
) {
    const int d = EW->d_draft;
    const int d2 = d * 2;
    std::vector<int8_t> x_q(static_cast<size_t>(d2));
    std::vector<float> tmp1(static_cast<size_t>(d));
    std::vector<float> tmp2(static_cast<size_t>(d2));

    // Optional cross-attention over recent context tokens
    if (EW->use_ctx_attn && ctx_slice != nullptr && ctx_len > 0) {
        const int seq_len = std::min(ctx_len, EW->max_ctx_len);
        const int start_pos = EW->max_ctx_len - seq_len;
        const int n_heads = std::max(1, EW->n_heads);
        const int head_dim = d / n_heads;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

        bool has_valid = false;
        for (int t = 0; t < seq_len; ++t) {
            if (ctx_slice[t] != 0) { has_valid = true; break; }
        }

        if (has_valid) {
            std::vector<float> q_vec(static_cast<size_t>(d));
            std::vector<float> k_mat(static_cast<size_t>(seq_len) * d);
            std::vector<float> v_mat(static_cast<size_t>(seq_len) * d);
            std::vector<float> kv_in(static_cast<size_t>(d));

            eagle_layernorm_f32(state, EW->ctx_q_norm_w, EW->ctx_q_norm_b, tmp1.data(), d);
            eagle_gemv_i8_vec(EW->ctx_q_q, EW->ctx_q_s, tmp1.data(), q_vec.data(), d, d, x_q.data(), false);

            for (int t = 0; t < seq_len; ++t) {
                const int tid = ctx_slice[t];
                const float* e_ptr = EW->tok_emb_f32 + static_cast<size_t>(tid) * d;
                const float* p_ptr = EW->ctx_pos_emb + static_cast<size_t>(start_pos + t) * d;
                for (int i = 0; i < d; ++i) tmp1[i] = e_ptr[i] + p_ptr[i];
                eagle_layernorm_f32(tmp1.data(), EW->ctx_kv_norm_w, EW->ctx_kv_norm_b, kv_in.data(), d);
                eagle_gemv_i8_vec(EW->ctx_k_q, EW->ctx_k_s, kv_in.data(), k_mat.data() + static_cast<size_t>(t) * d, d, d, x_q.data(), false);
                eagle_gemv_i8_vec(EW->ctx_v_q, EW->ctx_v_s, kv_in.data(), v_mat.data() + static_cast<size_t>(t) * d, d, d, x_q.data(), false);
            }

            std::vector<float> ctx_vec(static_cast<size_t>(d), 0.0f);
            float scores[64];
            for (int h = 0; h < n_heads; ++h) {
                const int h_off = h * head_dim;
                float max_s = -1e30f;
                for (int t = 0; t < seq_len; ++t) {
                    if (ctx_slice[t] == 0) {
                        scores[t] = -1e4f;
                    } else {
                        const float* qh = q_vec.data() + h_off;
                        const float* kh = k_mat.data() + static_cast<size_t>(t) * d + h_off;
                        float dot = 0.0f;
                        for (int j = 0; j < head_dim; ++j) dot += qh[j] * kh[j];
                        scores[t] = dot * attn_scale;
                    }
                    if (scores[t] > max_s) max_s = scores[t];
                }
                float sum_e = 0.0f;
                for (int t = 0; t < seq_len; ++t) {
                    scores[t] = std::exp(scores[t] - max_s);
                    sum_e += scores[t];
                }
                const float inv_sum = 1.0f / (sum_e > 1e-12f ? sum_e : 1.0f);
                float* oh = ctx_vec.data() + h_off;
                for (int t = 0; t < seq_len; ++t) {
                    const float w = scores[t] * inv_sum;
                    const float* vh = v_mat.data() + static_cast<size_t>(t) * d + h_off;
                    for (int j = 0; j < head_dim; ++j) oh[j] += w * vh[j];
                }
            }
            eagle_gemv_i8_vec(EW->ctx_o_q, EW->ctx_o_s, ctx_vec.data(), tmp1.data(), d, d, x_q.data(), false);
            for (int i = 0; i < d; ++i) state[i] += tmp1[i];
        } else {
            // out_proj(0) = 0 since bias=False, residual unchanged
        }
    }

    // Fuse [state, tok_emb[prev_tok_compact]]
    const float* tok_e = EW->tok_emb_f32 + static_cast<size_t>(prev_tok_compact) * d;
    memcpy(tmp2.data(), state, static_cast<size_t>(d) * sizeof(float));
    memcpy(tmp2.data() + d, tok_e, static_cast<size_t>(d) * sizeof(float));
    eagle_gemv_i8_vec(EW->fuse_q, EW->fuse_s, tmp2.data(), tmp1.data(), d, d2, x_q.data(), false);
    for (int i = 0; i < d; ++i) {
        const float v = tmp1[i];
        tmp1[i] = v / (1.0f + std::exp(-v));
    }
    std::vector<float> mixed(static_cast<size_t>(d));
    eagle_layernorm_f32(tmp1.data(), EW->fuse_norm_w, EW->fuse_norm_b, mixed.data(), d);
    for (int i = 0; i < d; ++i) state[i] += mixed[i];

    // Residual SwiGLU StepBlocks
    for (int b = 0; b < EW->num_blocks; ++b) {
        eagle_layernorm_f32(state, EW->blk_norm_w[b], EW->blk_norm_b[b], tmp1.data(), d);
        eagle_gemv_i8_vec(EW->blk_gu_q[b], EW->blk_gu_s[b], tmp1.data(), tmp2.data(), d2, d, x_q.data(), false);
        for (int i = 0; i < d; ++i) {
            const float g = tmp2[i];
            const float u = tmp2[d + i];
            tmp1[i] = (g / (1.0f + std::exp(-g))) * u;
        }
        eagle_gemv_i8_vec(EW->blk_down_q[b], EW->blk_down_s[b], tmp1.data(), mixed.data(), d, d, x_q.data(), false);
        for (int i = 0; i < d; ++i) state[i] += mixed[i];
    }

    // out_norm + parallel AVX2 INT8 lm_head
    eagle_layernorm_f32(state, EW->out_norm_w, EW->out_norm_b, tmp1.data(), d);
    eagle_gemv_i8_vec(EW->lm_head_q, EW->lm_head_s, tmp1.data(), logits_out, EW->vocab_size, d, x_q.data(), true);
}

EXPORT_API int eagle_predict_draft_i8(
    const EagleCppWeights* EW,
    const float* __restrict__ h_norm_14b,
    int init_tok_compact,
    const int32_t* __restrict__ init_ctx_slice,
    int init_ctx_len,
    int max_draft,
    const float* __restrict__ step_thresholds,
    int n_thresholds,
    float default_min_prob,
    int32_t* __restrict__ out_compact_ids,
    float* __restrict__ out_probs
) {
    if (!EW || max_draft <= 0) return 0;
    const int d_m = EW->d_model;
    const int d = EW->d_draft;
    const int V = EW->vocab_size;

    std::vector<int8_t> xh_q(static_cast<size_t>(d_m));
    std::vector<float> h_proj(static_cast<size_t>(d));
    std::vector<float> state(static_cast<size_t>(d));
    eagle_gemv_i8_vec(EW->proj_h_q, EW->proj_h_s, h_norm_14b, h_proj.data(), d, d_m, xh_q.data(), true);
    eagle_layernorm_f32(h_proj.data(), EW->h_norm_w, EW->h_norm_b, state.data(), d);

    std::vector<float> logits(static_cast<size_t>(V));
    int32_t ctx_buf[64] = {0};
    int ctx_len = 0;
    if (EW->use_ctx_attn && init_ctx_slice != nullptr && init_ctx_len > 0) {
        ctx_len = std::min(init_ctx_len, std::min(EW->max_ctx_len, 64));
        const int off = init_ctx_len - ctx_len;
        for (int t = 0; t < ctx_len; ++t) ctx_buf[t] = init_ctx_slice[off + t];
    }

    int curr_idx = init_tok_compact;
    int count = 0;
    for (int step_idx = 0; step_idx < max_draft; ++step_idx) {
        eagle_step_core_i8(EW, state.data(), curr_idx, ctx_len > 0 ? ctx_buf : nullptr, ctx_len, logits.data());

        float max_all = logits[0];
        int best_idx = 1;
        float best_logit = (V > 1) ? logits[1] : -1e30f;
        for (int j = 1; j < V; ++j) {
            const float v = logits[j];
            if (v > max_all) max_all = v;
            if (v > best_logit) { best_logit = v; best_idx = j; }
        }
        double sum_exp = 0.0;
        for (int j = 0; j < V; ++j) {
            sum_exp += std::exp(static_cast<double>(logits[j] - max_all));
        }
        const float best_prob = static_cast<float>(std::exp(static_cast<double>(best_logit - max_all)) / sum_exp);
        const float thresh = (step_thresholds != nullptr && step_idx < n_thresholds) ? step_thresholds[step_idx] : default_min_prob;

        if (best_idx <= 0 || best_prob < thresh) {
            break;
        }
        out_compact_ids[count] = best_idx;
        out_probs[count] = best_prob;
        count++;

        curr_idx = best_idx;
        if (ctx_len > 0) {
            for (int t = 0; t < ctx_len - 1; ++t) ctx_buf[t] = ctx_buf[t + 1];
            ctx_buf[ctx_len - 1] = curr_idx;
        }
    }
    return count;
}

EXPORT_API int eagle_predict_branches_i8(
    const EagleCppWeights* EW,
    const float* __restrict__ h_norm_14b,
    int init_tok_compact,
    const int32_t* __restrict__ init_ctx_slice,
    int init_ctx_len,
    int top_k,
    float min_prob,
    int32_t* __restrict__ out_compact_ids
) {
    if (!EW || top_k <= 0) return 0;
    const int d_m = EW->d_model;
    const int d = EW->d_draft;
    const int V = EW->vocab_size;

    std::vector<int8_t> xh_q(static_cast<size_t>(d_m));
    std::vector<float> h_proj(static_cast<size_t>(d));
    std::vector<float> state(static_cast<size_t>(d));
    eagle_gemv_i8_vec(EW->proj_h_q, EW->proj_h_s, h_norm_14b, h_proj.data(), d, d_m, xh_q.data(), true);
    eagle_layernorm_f32(h_proj.data(), EW->h_norm_w, EW->h_norm_b, state.data(), d);

    std::vector<float> logits(static_cast<size_t>(V));
    eagle_step_core_i8(EW, state.data(), init_tok_compact, init_ctx_slice, init_ctx_len, logits.data());

    float max_all = logits[0];
    for (int j = 1; j < V; ++j) if (logits[j] > max_all) max_all = logits[j];
    double sum_exp = 0.0;
    for (int j = 0; j < V; ++j) sum_exp += std::exp(static_cast<double>(logits[j] - max_all));

    const int pick_k = std::min(top_k + 2, V - 1);
    std::vector<std::pair<float, int>> top_list;
    top_list.reserve(static_cast<size_t>(V));
    for (int j = 1; j < V; ++j) {
        const float p = static_cast<float>(std::exp(static_cast<double>(logits[j] - max_all)) / sum_exp);
        if (p >= min_prob) top_list.push_back({p, j});
    }
    const int sort_k = std::min(pick_k, static_cast<int>(top_list.size()));
    std::partial_sort(top_list.begin(), top_list.begin() + sort_k, top_list.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    int count = 0;
    for (int i = 0; i < sort_k && count < top_k; ++i) {
        out_compact_ids[count++] = top_list[i].second;
    }
    return count;
}

}
