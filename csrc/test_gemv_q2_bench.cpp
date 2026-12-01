#include <iostream>
#include <vector>
#include <chrono>
#include <immintrin.h>
#include <omp.h>
#include <cmath>
#include <cstring>

typedef uint16_t ggml_fp16_t;
static inline float ggml_fp16_to_fp32(ggml_fp16_t h) {
    uint32_t w = (uint32_t)h << 16;
    float f;
    memcpy(&f, &w, sizeof(f));
    return f;
}

#define QK_K 256
struct block_q2_K {
    uint8_t scales[QK_K / 16]; // 16 bytes
    uint8_t qs[QK_K / 4];       // 64 bytes
    ggml_fp16_t d;             // 2 bytes
    ggml_fp16_t dmin;          // 2 bytes
};

static inline float dot_q2_K_32_scalar(
    const float* __restrict__ x,
    const uint8_t* __restrict__ q,
    int shift,
    float dl1, float ml1,
    float dl2, float ml2
) {
    float dot1 = 0.0f, sumx1 = 0.0f;
    float dot2 = 0.0f, sumx2 = 0.0f;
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

static void gemv_q2_scalar(const block_q2_K* blocks, const float* x, float* y, int in_dim, int out_dim) {
    const int num_blocks_per_row = in_dim / QK_K;
    #pragma omp parallel for schedule(static)
    for (int row = 0; row < out_dim; ++row) {
        float row_sum = 0.0f;
        const block_q2_K* row_blocks = blocks + (size_t)row * num_blocks_per_row;
        for (int b = 0; b < num_blocks_per_row; ++b) {
            const block_q2_K* blk = row_blocks + b;
            const float d = 0.0125f;
            const float min = 0.005f;
            const uint8_t* q = blk->qs;
            const uint8_t* scales = blk->scales;
            const float* blk_x = x + b * QK_K;

            float dl[8], ml[8];
            for (int j = 0; j < 8; ++j) {
                uint8_t sc = scales[j];
                dl[j] = d * static_cast<float>(sc & 0x0F);
                ml[j] = min * static_cast<float>(sc >> 4);
            }
            row_sum += dot_q2_K_32_scalar(blk_x,       q, 0, dl[0], ml[0], dl[1], ml[1]);
            row_sum += dot_q2_K_32_scalar(blk_x + 32,  q, 2, dl[2], ml[2], dl[3], ml[3]);
            row_sum += dot_q2_K_32_scalar(blk_x + 64,  q, 4, dl[4], ml[4], dl[5], ml[5]);
            row_sum += dot_q2_K_32_scalar(blk_x + 96,  q, 6, dl[6], ml[6], dl[7], ml[7]);

            const uint8_t* q_high = q + 32;
            const uint8_t* scales_high = scales + 8;
            const float* blk_x_high = blk_x + 128;
            for (int j = 0; j < 8; ++j) {
                uint8_t sc = scales_high[j];
                dl[j] = d * static_cast<float>(sc & 0x0F);
                ml[j] = min * static_cast<float>(sc >> 4);
            }
            row_sum += dot_q2_K_32_scalar(blk_x_high,       q_high, 0, dl[0], ml[0], dl[1], ml[1]);
            row_sum += dot_q2_K_32_scalar(blk_x_high + 32,  q_high, 2, dl[2], ml[2], dl[3], ml[3]);
            row_sum += dot_q2_K_32_scalar(blk_x_high + 64,  q_high, 4, dl[4], ml[4], dl[5], ml[5]);
            row_sum += dot_q2_K_32_scalar(blk_x_high + 96,  q_high, 6, dl[6], ml[6], dl[7], ml[7]);
        }
        y[row] = row_sum;
    }
}

static void gemv_q2_avx2(const block_q2_K* blocks, const float* x, float* y, int in_dim, int out_dim) {
    const int num_blocks_per_row = in_dim / QK_K;
    const __m128i mask3 = _mm_set1_epi8(3);

    #pragma omp parallel for schedule(static)
    for (int row = 0; row < out_dim; ++row) {
        __m256 row_acc = _mm256_setzero_ps();
        const block_q2_K* row_blocks = blocks + (size_t)row * num_blocks_per_row;

        for (int b = 0; b < num_blocks_per_row; ++b) {
            const block_q2_K* blk = row_blocks + b;
            const float d = 0.0125f;
            const float min = 0.005f;
            const uint8_t* q = blk->qs;
            const uint8_t* scales = blk->scales;
            const float* blk_x = x + b * QK_K;

            // Process two 128-weight halves: half 0 and half 1
            for (int half = 0; half < 2; ++half) {
                const uint8_t* q_ptr = q + half * 32;
                const uint8_t* sc_ptr = scales + half * 8;
                const float* x_ptr = blk_x + half * 128;

                __m128i q16_1 = _mm_loadu_si128((const __m128i*)q_ptr);
                __m128i q16_2 = _mm_loadu_si128((const __m128i*)(q_ptr + 16));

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

                    row_acc = _mm256_add_ps(row_acc, _mm256_add_ps(res1, res2));
                }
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

int main() {
    omp_set_num_threads(8);
    int in_dim = 5120;
    int out_dim = 13824; // Full FFN Gate/Up shape!
    int num_blocks = (in_dim / QK_K) * out_dim;
    std::vector<block_q2_K> blocks(num_blocks);
    std::vector<float> x(in_dim, 0.5f);
    std::vector<float> y1(out_dim, 0.0f);
    std::vector<float> y2(out_dim, 0.0f);

    for (int i = 0; i < num_blocks; ++i) {
        for (int j = 0; j < 16; ++j) blocks[i].scales[j] = (uint8_t)(j * 17 + 5);
        for (int j = 0; j < 64; ++j) blocks[i].qs[j] = (uint8_t)(j * 23 + 1);
        blocks[i].d = 0x3c00;
        blocks[i].dmin = 0x3800;
    }

    gemv_q2_scalar(blocks.data(), x.data(), y1.data(), in_dim, out_dim);
    gemv_q2_avx2(blocks.data(), x.data(), y2.data(), in_dim, out_dim);

    float max_diff = 0.0f;
    for (int i = 0; i < out_dim; ++i) {
        float d = std::abs(y1[i] - y2[i]);
        if (d > max_diff) max_diff = d;
    }
    std::cout << "Max diff: " << max_diff << "\n";

    int ITERS = 5;
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < ITERS; ++i) gemv_q2_scalar(blocks.data(), x.data(), y1.data(), in_dim, out_dim);
    auto t1 = std::chrono::high_resolution_clock::now();

    auto t2 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < ITERS; ++i) gemv_q2_avx2(blocks.data(), x.data(), y2.data(), in_dim, out_dim);
    auto t3 = std::chrono::high_resolution_clock::now();

    double ms1 = std::chrono::duration<double, std::milli>(t1 - t0).count() / ITERS;
    double ms2 = std::chrono::duration<double, std::milli>(t3 - t2).count() / ITERS;
    std::cout << "Scalar: " << ms1 << " ms | AVX2: " << ms2 << " ms | Speedup: " << (ms1 / ms2) << "x\n";
    return 0;
}
