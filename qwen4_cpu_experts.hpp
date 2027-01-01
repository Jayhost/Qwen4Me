#pragma once
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

// Reuses f16_f32_36, rd16, rd32, kvalues_iq4nl_36, ksigns_iq2xs_36, iq3xxs_grid_36
// and GGML_TYPE_IQ3_XXS / GGML_TYPE_IQ4_XS from qwen4_common.hpp & qwen4_loader.hpp.

static inline float cpu_dot_iq3_xxs_row(const uint8_t* row_ptr, const float* x, int cols) {
    const int nb = cols / 256;
    float total = 0.0f;
#if defined(__AVX2__)
    const __m256 sign_bit = _mm256_set1_ps(-0.0f);
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = row_ptr + (size_t)b * 98;
        const float d = f16_f32_36(rd16(p));
        const uint8_t* qs = p + 2;
        const uint8_t* ss = p + 66;
        const float* xb = x + b * 256;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint32_t aux32 = rd32(ss + 4 * ib32);
            const float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
            __m256 acc = _mm256_setzero_ps();
            for (int l = 0; l < 4; ++l) {
                const uint8_t signs = ksigns_iq2xs_36[(aux32 >> (7 * l)) & 127u];
                const uint8_t* g1 = (const uint8_t*)(iq3xxs_grid_36 + qs[8 * ib32 + 2 * l + 0]);
                const uint8_t* g2 = (const uint8_t*)(iq3xxs_grid_36 + qs[8 * ib32 + 2 * l + 1]);
                alignas(32) float w8[8] = {
                    (float)g1[0], (float)g1[1], (float)g1[2], (float)g1[3],
                    (float)g2[0], (float)g2[1], (float)g2[2], (float)g2[3]
                };
                // Apply sign bits from `signs`
                const __m256i s_bits = _mm256_setr_epi32(
                    (signs & 1) ? -1 : 0, (signs & 2) ? -1 : 0,
                    (signs & 4) ? -1 : 0, (signs & 8) ? -1 : 0,
                    (signs & 16) ? -1 : 0, (signs & 32) ? -1 : 0,
                    (signs & 64) ? -1 : 0, (signs & 128) ? -1 : 0);
                __m256 wv = _mm256_load_ps(w8);
                wv = _mm256_xor_ps(wv, _mm256_and_ps(_mm256_castsi256_ps(s_bits), sign_bit));
                __m256 xv = _mm256_loadu_ps(xb + ib32 * 32 + l * 8);
                acc = _mm256_fmadd_ps(wv, xv, acc);
            }
            __m128 lo = _mm256_castps256_ps128(acc);
            __m128 hi = _mm256_extractf128_ps(acc, 1);
            __m128 s4 = _mm_add_ps(lo, hi);
            s4 = _mm_hadd_ps(s4, s4);
            s4 = _mm_hadd_ps(s4, s4);
            total += db * _mm_cvtss_f32(s4);
        }
    }
#else
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = row_ptr + (size_t)b * 98;
        const float d = f16_f32_36(rd16(p));
        const uint8_t* qs = p + 2;
        const uint8_t* ss = p + 66;
        const float* xb = x + b * 256;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint32_t aux32 = rd32(ss + 4 * ib32);
            const float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
            float sub = 0.0f;
            for (int l = 0; l < 4; ++l) {
                const uint8_t signs = ksigns_iq2xs_36[(aux32 >> (7 * l)) & 127u];
                const uint8_t* g1 = (const uint8_t*)(iq3xxs_grid_36 + qs[8 * ib32 + 2 * l + 0]);
                const uint8_t* g2 = (const uint8_t*)(iq3xxs_grid_36 + qs[8 * ib32 + 2 * l + 1]);
                for (int j = 0; j < 4; ++j) {
                    sub += (float)g1[j] * ((signs & (1 << j)) ? -1.f : 1.f) * xb[ib32 * 32 + l * 8 + j];
                    sub += (float)g2[j] * ((signs & (1 << (j + 4))) ? -1.f : 1.f) * xb[ib32 * 32 + l * 8 + j + 4];
                }
            }
            total += db * sub;
        }
    }
#endif
    return total;
}

static inline float cpu_dot_iq4_xs_row(const uint8_t* row_ptr, const float* x, int cols) {
    const int nb = cols / 256;
    float total = 0.0f;
#if defined(__AVX2__)
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = row_ptr + (size_t)b * 136;
        const float d = f16_f32_36(rd16(p));
        const uint16_t scales_h = rd16(p + 2);
        const uint8_t* scales_l = p + 4;
        const uint8_t* qs = p + 8;
        const float* xb = x + b * 256;
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) | (((scales_h >> (2 * ib)) & 3) << 4);
            const float dl = d * (float)(ls - 32);
            alignas(32) float wlo[16], whi[16];
            for (int j = 0; j < 16; ++j) {
                const uint8_t q = qs[ib * 16 + j];
                wlo[j] = (float)kvalues_iq4nl_36[q & 0x0F];
                whi[j] = (float)kvalues_iq4nl_36[q >> 4];
            }
            __m256 acc = _mm256_mul_ps(_mm256_load_ps(wlo), _mm256_loadu_ps(xb + ib * 32));
            acc = _mm256_fmadd_ps(_mm256_load_ps(wlo + 8), _mm256_loadu_ps(xb + ib * 32 + 8), acc);
            acc = _mm256_fmadd_ps(_mm256_load_ps(whi), _mm256_loadu_ps(xb + ib * 32 + 16), acc);
            acc = _mm256_fmadd_ps(_mm256_load_ps(whi + 8), _mm256_loadu_ps(xb + ib * 32 + 24), acc);
            __m128 lo = _mm256_castps256_ps128(acc);
            __m128 hi = _mm256_extractf128_ps(acc, 1);
            __m128 s4 = _mm_add_ps(lo, hi);
            s4 = _mm_hadd_ps(s4, s4);
            s4 = _mm_hadd_ps(s4, s4);
            total += dl * _mm_cvtss_f32(s4);
        }
    }
#else
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = row_ptr + (size_t)b * 136;
        const float d = f16_f32_36(rd16(p));
        const uint16_t scales_h = rd16(p + 2);
        const uint8_t* scales_l = p + 4;
        const uint8_t* qs = p + 8;
        const float* xb = x + b * 256;
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) | (((scales_h >> (2 * ib)) & 3) << 4);
            const float dl = d * (float)(ls - 32);
            float sub = 0.0f;
            for (int j = 0; j < 16; ++j) {
                const uint8_t q = qs[ib * 16 + j];
                sub += (float)kvalues_iq4nl_36[q & 0x0F] * xb[ib * 32 + j];
                sub += (float)kvalues_iq4nl_36[q >> 4]   * xb[ib * 32 + 16 + j];
            }
            total += dl * sub;
        }
    }
#endif
    return total;
}

static const uint32_t iq3s_grid_cpu36[512] = {
    0x01010101u, 0x01010103u, 0x01010105u, 0x0101010bu, 0x0101010fu, 0x01010301u, 0x01010303u, 0x01010305u,
    0x01010309u, 0x0101030du, 0x01010501u, 0x01010503u, 0x0101050bu, 0x01010707u, 0x01010901u, 0x01010905u,
    0x0101090bu, 0x0101090fu, 0x01010b03u, 0x01010b07u, 0x01010d01u, 0x01010d05u, 0x01010f03u, 0x01010f09u,
    0x01010f0fu, 0x01030101u, 0x01030103u, 0x01030105u, 0x01030109u, 0x01030301u, 0x01030303u, 0x0103030bu,
    0x01030501u, 0x01030507u, 0x0103050fu, 0x01030703u, 0x0103070bu, 0x01030909u, 0x01030d03u, 0x01030d0bu,
    0x01030f05u, 0x01050101u, 0x01050103u, 0x0105010bu, 0x0105010fu, 0x01050301u, 0x01050307u, 0x0105030du,
    0x01050503u, 0x0105050bu, 0x01050701u, 0x01050709u, 0x01050905u, 0x0105090bu, 0x0105090fu, 0x01050b03u,
    0x01050b07u, 0x01050f01u, 0x01050f07u, 0x01070107u, 0x01070303u, 0x0107030bu, 0x01070501u, 0x01070505u,
    0x01070703u, 0x01070707u, 0x0107070du, 0x01070909u, 0x01070b01u, 0x01070b05u, 0x01070d0fu, 0x01070f03u,
    0x01070f0bu, 0x01090101u, 0x01090307u, 0x0109030fu, 0x01090503u, 0x01090509u, 0x01090705u, 0x01090901u,
    0x01090907u, 0x01090b03u, 0x01090f01u, 0x010b0105u, 0x010b0109u, 0x010b0501u, 0x010b0505u, 0x010b050du,
    0x010b0707u, 0x010b0903u, 0x010b090bu, 0x010b090fu, 0x010b0d0du, 0x010b0f07u, 0x010d010du, 0x010d0303u,
    0x010d0307u, 0x010d0703u, 0x010d0b05u, 0x010d0f03u, 0x010f0101u, 0x010f0105u, 0x010f0109u, 0x010f0501u,
    0x010f0505u, 0x010f050du, 0x010f0707u, 0x010f0b01u, 0x010f0b09u, 0x03010101u, 0x03010103u, 0x03010105u,
    0x03010109u, 0x03010301u, 0x03010303u, 0x03010307u, 0x0301030bu, 0x0301030fu, 0x03010501u, 0x03010505u,
    0x03010703u, 0x03010709u, 0x0301070du, 0x03010b09u, 0x03010b0du, 0x03010d03u, 0x03010f05u, 0x03030101u,
    0x03030103u, 0x03030107u, 0x0303010du, 0x03030301u, 0x03030309u, 0x03030503u, 0x03030701u, 0x03030707u,
    0x03030903u, 0x03030b01u, 0x03030b05u, 0x03030f01u, 0x03030f0du, 0x03050101u, 0x03050305u, 0x0305030bu,
    0x0305030fu, 0x03050501u, 0x03050509u, 0x03050705u, 0x03050901u, 0x03050907u, 0x03050b0bu, 0x03050d01u,
    0x03050f05u, 0x03070103u, 0x03070109u, 0x0307010fu, 0x03070301u, 0x03070307u, 0x03070503u, 0x0307050fu,
    0x03070701u, 0x03070709u, 0x03070903u, 0x03070d05u, 0x03070f01u, 0x03090107u, 0x0309010bu, 0x03090305u,
    0x03090309u, 0x03090703u, 0x03090707u, 0x03090905u, 0x0309090du, 0x03090b01u, 0x03090b09u, 0x030b0103u,
    0x030b0301u, 0x030b0307u, 0x030b0503u, 0x030b0701u, 0x030b0705u, 0x030b0b03u, 0x030d0501u, 0x030d0509u,
    0x030d050fu, 0x030d0909u, 0x030d090du, 0x030f0103u, 0x030f0107u, 0x030f0301u, 0x030f0305u, 0x030f0503u,
    0x030f070bu, 0x030f0903u, 0x030f0d05u, 0x030f0f01u, 0x05010101u, 0x05010103u, 0x05010107u, 0x0501010bu,
    0x0501010fu, 0x05010301u, 0x05010305u, 0x05010309u, 0x0501030du, 0x05010503u, 0x05010507u, 0x0501050fu,
    0x05010701u, 0x05010705u, 0x05010903u, 0x05010907u, 0x0501090bu, 0x05010b01u, 0x05010b05u, 0x05010d0fu,
    0x05010f01u, 0x05010f07u, 0x05010f0bu, 0x05030101u, 0x05030105u, 0x05030301u, 0x05030307u, 0x0503030fu,
    0x05030505u, 0x0503050bu, 0x05030703u, 0x05030709u, 0x05030905u, 0x05030b03u, 0x05050103u, 0x05050109u,
    0x0505010fu, 0x05050503u, 0x05050507u, 0x05050701u, 0x0505070fu, 0x05050903u, 0x05050b07u, 0x05050b0fu,
    0x05050f03u, 0x05050f09u, 0x05070101u, 0x05070105u, 0x0507010bu, 0x05070303u, 0x05070505u, 0x05070509u,
    0x05070703u, 0x05070707u, 0x05070905u, 0x05070b01u, 0x05070d0du, 0x05090103u, 0x0509010fu, 0x05090501u,
    0x05090507u, 0x05090705u, 0x0509070bu, 0x05090903u, 0x05090f05u, 0x05090f0bu, 0x050b0109u, 0x050b0303u,
    0x050b0505u, 0x050b070fu, 0x050b0901u, 0x050b0b07u, 0x050b0f01u, 0x050d0101u, 0x050d0105u, 0x050d010fu,
    0x050d0503u, 0x050d0b0bu, 0x050d0d03u, 0x050f010bu, 0x050f0303u, 0x050f050du, 0x050f0701u, 0x050f0907u,
    0x050f0b01u, 0x07010105u, 0x07010303u, 0x07010307u, 0x0701030bu, 0x0701030fu, 0x07010505u, 0x07010703u,
    0x07010707u, 0x0701070bu, 0x07010905u, 0x07010909u, 0x0701090fu, 0x07010b03u, 0x07010d07u, 0x07010f03u,
    0x07030103u, 0x07030107u, 0x0703010bu, 0x07030309u, 0x07030503u, 0x07030507u, 0x07030901u, 0x07030d01u,
    0x07030f05u, 0x07030f0du, 0x07050101u, 0x07050305u, 0x07050501u, 0x07050705u, 0x07050709u, 0x07050b01u,
    0x07070103u, 0x07070301u, 0x07070309u, 0x07070503u, 0x07070507u, 0x0707050fu, 0x07070701u, 0x07070903u,
    0x07070907u, 0x0707090fu, 0x07070b0bu, 0x07070f07u, 0x07090107u, 0x07090303u, 0x0709030du, 0x07090505u,
    0x07090703u, 0x07090b05u, 0x07090d01u, 0x07090d09u, 0x070b0103u, 0x070b0301u, 0x070b0305u, 0x070b050bu,
    0x070b0705u, 0x070b0909u, 0x070b0b0du, 0x070b0f07u, 0x070d030du, 0x070d0903u, 0x070f0103u, 0x070f0107u,
    0x070f0501u, 0x070f0505u, 0x070f070bu, 0x09010101u, 0x09010109u, 0x09010305u, 0x09010501u, 0x09010509u,
    0x0901050fu, 0x09010705u, 0x09010903u, 0x09010b01u, 0x09010f01u, 0x09030105u, 0x0903010fu, 0x09030303u,
    0x09030307u, 0x09030505u, 0x09030701u, 0x0903070bu, 0x09030907u, 0x09030b03u, 0x09030b0bu, 0x09050103u,
    0x09050107u, 0x09050301u, 0x0905030bu, 0x09050503u, 0x09050707u, 0x09050901u, 0x09050b0fu, 0x09050d05u,
    0x09050f01u, 0x09070109u, 0x09070303u, 0x09070307u, 0x09070501u, 0x09070505u, 0x09070703u, 0x0907070bu,
    0x09090101u, 0x09090105u, 0x09090509u, 0x0909070fu, 0x09090901u, 0x09090f03u, 0x090b010bu, 0x090b010fu,
    0x090b0503u, 0x090b0d05u, 0x090d0307u, 0x090d0709u, 0x090d0d01u, 0x090f0301u, 0x090f030bu, 0x090f0701u,
    0x090f0907u, 0x090f0b03u, 0x0b010105u, 0x0b010301u, 0x0b010309u, 0x0b010505u, 0x0b010901u, 0x0b010909u,
    0x0b01090fu, 0x0b010b05u, 0x0b010d0du, 0x0b010f09u, 0x0b030103u, 0x0b030107u, 0x0b03010bu, 0x0b030305u,
    0x0b030503u, 0x0b030705u, 0x0b030f05u, 0x0b050101u, 0x0b050303u, 0x0b050507u, 0x0b050701u, 0x0b05070du,
    0x0b050b07u, 0x0b070105u, 0x0b07010fu, 0x0b070301u, 0x0b07050fu, 0x0b070909u, 0x0b070b03u, 0x0b070d0bu,
    0x0b070f07u, 0x0b090103u, 0x0b090109u, 0x0b090501u, 0x0b090705u, 0x0b09090du, 0x0b0b0305u, 0x0b0b050du,
    0x0b0b0b03u, 0x0b0b0b07u, 0x0b0d0905u, 0x0b0f0105u, 0x0b0f0109u, 0x0b0f0505u, 0x0d010303u, 0x0d010307u,
    0x0d01030bu, 0x0d010703u, 0x0d010707u, 0x0d010d01u, 0x0d030101u, 0x0d030501u, 0x0d03050fu, 0x0d030d09u,
    0x0d050305u, 0x0d050709u, 0x0d050905u, 0x0d050b0bu, 0x0d050d05u, 0x0d050f01u, 0x0d070101u, 0x0d070309u,
    0x0d070503u, 0x0d070901u, 0x0d09050bu, 0x0d090907u, 0x0d090d05u, 0x0d0b0101u, 0x0d0b0107u, 0x0d0b0709u,
    0x0d0b0d01u, 0x0d0d010bu, 0x0d0d0901u, 0x0d0f0303u, 0x0d0f0307u, 0x0f010101u, 0x0f010109u, 0x0f01010fu,
    0x0f010501u, 0x0f010505u, 0x0f01070du, 0x0f010901u, 0x0f010b09u, 0x0f010d05u, 0x0f030105u, 0x0f030303u,
    0x0f030509u, 0x0f030907u, 0x0f03090bu, 0x0f050103u, 0x0f050109u, 0x0f050301u, 0x0f05030du, 0x0f050503u,
    0x0f050701u, 0x0f050b03u, 0x0f070105u, 0x0f070705u, 0x0f07070bu, 0x0f070b07u, 0x0f090103u, 0x0f09010bu,
    0x0f090307u, 0x0f090501u, 0x0f090b01u, 0x0f0b0505u, 0x0f0b0905u, 0x0f0d0105u, 0x0f0d0703u, 0x0f0f0101u,
};

static inline float cpu_dot_iq3_s_row(const uint8_t* row_ptr, const float* x, int cols) {
    const int nb = cols / 256;
    float total = 0.0f;
#if defined(__AVX2__)
    const __m256 sign_bit = _mm256_set1_ps(-0.0f);
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = row_ptr + (size_t)b * 110;
        const float d = f16_f32_36(rd16(p));
        const uint8_t* qs = p + 2;
        const uint8_t* qh = p + 66;
        const uint8_t* signs = p + 74;
        const uint8_t* scales = p + 106;
        const float* xb = x + b * 256;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint8_t sc_byte = scales[ib32 / 2];
            const int sc4 = (ib32 & 1) ? (sc_byte >> 4) : (sc_byte & 0x0F);
            const float db = d * (float)(1 + 2 * sc4);
            const uint8_t qhb = qh[ib32];
            __m256 acc = _mm256_setzero_ps();
            for (int l = 0; l < 4; ++l) {
                const uint16_t i1 = (uint16_t)qs[8 * ib32 + 2 * l + 0] | (((uint16_t)qhb << (8 - 2 * l)) & 256u);
                const uint16_t i2 = (uint16_t)qs[8 * ib32 + 2 * l + 1] | (((uint16_t)qhb << (7 - 2 * l)) & 256u);
                const uint8_t* g1 = (const uint8_t*)(iq3s_grid_cpu36 + i1);
                const uint8_t* g2 = (const uint8_t*)(iq3s_grid_cpu36 + i2);
                const uint8_t sn = signs[4 * ib32 + l];
                alignas(32) float w8[8] = {
                    (float)g1[0], (float)g1[1], (float)g1[2], (float)g1[3],
                    (float)g2[0], (float)g2[1], (float)g2[2], (float)g2[3]
                };
                const __m256i s_bits = _mm256_setr_epi32(
                    (sn & 1) ? -1 : 0, (sn & 2) ? -1 : 0,
                    (sn & 4) ? -1 : 0, (sn & 8) ? -1 : 0,
                    (sn & 16) ? -1 : 0, (sn & 32) ? -1 : 0,
                    (sn & 64) ? -1 : 0, (sn & 128) ? -1 : 0);
                __m256 wv = _mm256_load_ps(w8);
                wv = _mm256_xor_ps(wv, _mm256_and_ps(_mm256_castsi256_ps(s_bits), sign_bit));
                __m256 xv = _mm256_loadu_ps(xb + ib32 * 32 + l * 8);
                acc = _mm256_fmadd_ps(wv, xv, acc);
            }
            __m128 lo = _mm256_castps256_ps128(acc);
            __m128 hi = _mm256_extractf128_ps(acc, 1);
            __m128 s4 = _mm_add_ps(lo, hi);
            s4 = _mm_hadd_ps(s4, s4);
            s4 = _mm_hadd_ps(s4, s4);
            total += db * _mm_cvtss_f32(s4);
        }
    }
#else
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = row_ptr + (size_t)b * 110;
        const float d = f16_f32_36(rd16(p));
        const uint8_t* qs = p + 2;
        const uint8_t* qh = p + 66;
        const uint8_t* signs = p + 74;
        const uint8_t* scales = p + 106;
        const float* xb = x + b * 256;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint8_t sc_byte = scales[ib32 / 2];
            const int sc4 = (ib32 & 1) ? (sc_byte >> 4) : (sc_byte & 0x0F);
            const float db = d * (float)(1 + 2 * sc4);
            const uint8_t qhb = qh[ib32];
            float sub = 0.0f;
            for (int l = 0; l < 4; ++l) {
                const uint16_t i1 = (uint16_t)qs[8 * ib32 + 2 * l + 0] | (((uint16_t)qhb << (8 - 2 * l)) & 256u);
                const uint16_t i2 = (uint16_t)qs[8 * ib32 + 2 * l + 1] | (((uint16_t)qhb << (7 - 2 * l)) & 256u);
                const uint8_t* g1 = (const uint8_t*)(iq3s_grid_cpu36 + i1);
                const uint8_t* g2 = (const uint8_t*)(iq3s_grid_cpu36 + i2);
                const uint8_t sn = signs[4 * ib32 + l];
                for (int j = 0; j < 4; ++j) {
                    sub += (float)g1[j] * ((sn & (1 << j)) ? -1.f : 1.f) * xb[ib32 * 32 + l * 8 + j];
                    sub += (float)g2[j] * ((sn & (1 << (j + 4))) ? -1.f : 1.f) * xb[ib32 * 32 + l * 8 + j + 4];
                }
            }
            total += db * sub;
        }
    }
#endif
    return total;
}

static inline bool cpu_miss_type_supported36(uint32_t ty) {
    return ty == GGML_TYPE_IQ3_XXS || ty == GGML_TYPE_IQ3_S || ty == GGML_TYPE_IQ4_XS;
}

static inline float cpu_dot_quant_row36(uint32_t ty, const uint8_t* row_ptr, const float* x, int cols) {
    if (ty == GGML_TYPE_IQ3_XXS) return cpu_dot_iq3_xxs_row(row_ptr, x, cols);
    if (ty == GGML_TYPE_IQ3_S)   return cpu_dot_iq3_s_row(row_ptr, x, cols);
    return cpu_dot_iq4_xs_row(row_ptr, x, cols);
}

static inline size_t cpu_row_stride36(uint32_t ty, int cols) {
    const size_t bsz = (ty == GGML_TYPE_IQ3_XXS) ? 98u : (ty == GGML_TYPE_IQ3_S ? 110u : 136u);
    return (size_t)(cols / 256) * bsz;
}

struct CpuMissPool36 {
    struct Job {
        const uint8_t* base = nullptr;
        uint64_t off_down = 0, off_gate = 0, off_up = 0;
        uint32_t ty_gu = 0, ty_down = 0;
        int dim = 0, expert_ff = 0;
        int n_miss = 0;
        int miss_eids[16] = {};
        float miss_weights[16] = {};
        const float* x = nullptr;
        float* act = nullptr;   // [n_miss * expert_ff]
        float* out = nullptr;   // [dim]
    };

    int n_threads = 10;
    std::vector<std::thread> workers;
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> gen{0};
    std::atomic<int> phase{0}; // 1 = GU, 2 = Down
    std::atomic<int> done_count{0};
    Job job;
    std::vector<float> act_buf;

    void init() {
        if (!workers.empty()) return;
        if (const char* e = getenv("QWEN36_CPU_THREADS")) {
            int t = atoi(e);
            if (t >= 1 && t <= 32) n_threads = t;
        }
        workers.reserve((size_t)(n_threads - 1));
        for (int tid = 1; tid < n_threads; ++tid) {
            workers.emplace_back([this, tid]() { worker_loop(tid); });
        }
    }

    ~CpuMissPool36() {
        stop.store(true, std::memory_order_release);
        gen.fetch_add(1, std::memory_order_acq_rel);
        for (auto& w : workers) if (w.joinable()) w.join();
    }

    void run_slice(int tid, int ph) {
        const auto& j = job;
        if (ph == 1) {
            const size_t stride = cpu_row_stride36(j.ty_gu, j.dim);
            const size_t exp_bytes = stride * (size_t)j.expert_ff;
            const int total = j.n_miss * j.expert_ff;
            const int r0 = (total * tid) / n_threads;
            const int r1 = (total * (tid + 1)) / n_threads;
            for (int idx = r0; idx < r1; ++idx) {
                const int m = idx / j.expert_ff;
                const int r = idx % j.expert_ff;
                const int eid = j.miss_eids[m];
                const uint8_t* gp = j.base + j.off_gate + (size_t)eid * exp_bytes + (size_t)r * stride;
                const uint8_t* up = j.base + j.off_up   + (size_t)eid * exp_bytes + (size_t)r * stride;
                const float g = cpu_dot_quant_row36(j.ty_gu, gp, j.x, j.dim);
                const float u = cpu_dot_quant_row36(j.ty_gu, up, j.x, j.dim);
                j.act[idx] = (g / (1.0f + expf(-g))) * u;
            }
        } else {
            const size_t stride = cpu_row_stride36(j.ty_down, j.expert_ff);
            const size_t exp_bytes = stride * (size_t)j.dim;
            const int r0 = (j.dim * tid) / n_threads;
            const int r1 = (j.dim * (tid + 1)) / n_threads;
            for (int r = r0; r < r1; ++r) {
                float sum = 0.0f;
                for (int m = 0; m < j.n_miss; ++m) {
                    const int eid = j.miss_eids[m];
                    const uint8_t* dp = j.base + j.off_down + (size_t)eid * exp_bytes + (size_t)r * stride;
                    sum += j.miss_weights[m] * cpu_dot_quant_row36(j.ty_down, dp, j.act + m * j.expert_ff, j.expert_ff);
                }
                j.out[r] = sum;
            }
        }
    }

    void worker_loop(int tid) {
        uint64_t seen = 0;
        while (true) {
            while (gen.load(std::memory_order_acquire) == seen) {
                if (stop.load(std::memory_order_relaxed)) return;
#if defined(__x86_64__)
                _mm_pause();
#endif
            }
            seen = gen.load(std::memory_order_acquire);
            if (stop.load(std::memory_order_relaxed)) return;
            run_slice(tid, phase.load(std::memory_order_relaxed));
            done_count.fetch_add(1, std::memory_order_release);
        }
    }

    void dispatch_phase(int ph) {
        phase.store(ph, std::memory_order_relaxed);
        done_count.store(0, std::memory_order_relaxed);
        gen.fetch_add(1, std::memory_order_release);
        run_slice(0, ph);
        const int need = n_threads - 1;
        while (done_count.load(std::memory_order_acquire) < need) {
#if defined(__x86_64__)
            _mm_pause();
#endif
        }
    }

    void execute(const Job& j_in) {
        init();
        job = j_in;
        const size_t need_act = (size_t)job.n_miss * (size_t)job.expert_ff;
        if (act_buf.size() < need_act) act_buf.resize(need_act);
        job.act = act_buf.data();
        if (job.n_miss <= 0) {
            memset(job.out, 0, (size_t)job.dim * sizeof(float));
            return;
        }
        dispatch_phase(1); // gate + up + SiLU
        dispatch_phase(2); // down + weighted sum
    }
};