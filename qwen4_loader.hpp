#pragma once

#include "qwen4_common.hpp"
#include "qwen4_tables.hpp"
#include "qwen4_shaders_core.hpp"
#include "qwen4_shaders_quant.hpp"
#include "qwen4_shaders_batch.hpp"
#include "qwen4_shaders_batch_quant.hpp"

#ifndef MADV_COLLAPSE
#define MADV_COLLAPSE 25
#endif

// ----------------------------------------------------------------------------
// Runtime Feature Switches & Push Constant Structs

static bool fast_mv_kernels_enabled36() {
    const char* e = getenv("QWEN36_FASTMV");
    return !(e && strcmp(e, "0") == 0);
}
static bool blocked_mv_kernels_enabled36() {
    const char* e = getenv("QWEN36_BLOCKMV");
    return !(e && strcmp(e, "0") == 0);
}

struct PCMat36 { int k, n, accum, out_offset; };
struct PCMatQ36 { int k, n, accum, out_offset, base_byte, block_bytes, block_elems; };
struct PCMat2_36 { int k, n0, n1, accum; };
struct PCPrep36 { int pos, seq, slot, heads, kv_heads, head_dim, rot_dim; float theta; };
struct PCGuFused36 { int base_gate, base_up, rows, cols, top; };
struct PCGuFusedC36 { int base_gate, base_up, rows, cols, top, cmap_base, slot_bytes, pool_off_gate, pool_off_up; };
struct PCDownC36 { int base_byte, rows, cols, top, cmap_base, slot_bytes, pool_off_down, unused; };
struct PCRms36 { int size, ept, woff, ioff, ooff; };
struct PC4 { int a, b, c, d; };
struct PCQ36 { int pos, heads, hd, rd; float theta; };
struct PCK36 { int pos, seq, slot, heads, hd, rd; float theta; };
struct PCA36 { int pos, seq, slot, kvh, mul, hd; float scale; int num_splits; };
struct PCAttnReduce36 { int head_dim, num_splits, unused0, unused1; };
struct PCHCNorm36 { int dim, unused0, unused1, unused2; };
struct PCHCLo36 { int n_out, in_dim, n_lo; float inv_hc; };
struct PCHCGateMixed36 { int dim, n_lo, has_inject, hc; };
struct PCHCCombineNorm36 { int dim, unused0, unused1, unused2; };
struct PCHCFinish36 { int dim, hc, mode, unused1; };
struct PCGumbel36 { int n; float temp; uint32_t seed; int noisy; };
struct PCGumbelFinal36 { int groups, unused0, unused1, unused2; };

static const uint32_t quant_types36[14] = {
    GGML_TYPE_Q4_0, GGML_TYPE_Q5_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K,
    GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS,
    GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_S,
    GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ1_M
};
static constexpr int quant_mv_type_count = 14;

static const uint32_t expert_types36[11] = {
    GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S,
    GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,
    GGML_TYPE_IQ4_XS, GGML_TYPE_IQ4_NL,
    GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ1_M
};
static constexpr int expert_type_count = 11;

static int expert_type_index36(uint32_t ty) {
    for (int i = 0; i < expert_type_count; i++) if (expert_types36[i] == ty) return i;
    return -1;
}
static int quant_type_index36(uint32_t type) {
    for (int i = 0; i < quant_mv_type_count; i++) if (quant_types36[i] == type) return i;
    return -1;
}
static VulkanCompute::Pipeline* quant_mv_pipeline36(uint32_t type) {
    int i = quant_type_index36(type);
    return i < 0 ? nullptr : &p36_mvq[i];
}
static VulkanCompute::Pipeline* quant_embed_pipeline36(uint32_t type) {
    int i = quant_type_index36(type);
    return i < 0 ? nullptr : &p36_embedq[i];
}
static VulkanCompute::Pipeline* quant_gemm_pipeline_b36(uint32_t type) {
    int i = quant_type_index36(type);
    return i < 0 ? nullptr : &p36_gemmq_b[i];
}
static VulkanCompute::Pipeline* quant_embed_pipeline_b36(uint32_t type) {
    int i = quant_type_index36(type);
    return i < 0 ? nullptr : &p36_embedq_b[i];
}
static bool is_quant_mv_supported36(uint32_t type) {
    return quant_type_index36(type) >= 0;
}
static bool expert_kernel_type_ok36(uint32_t ty) {
    return expert_type_index36(ty) >= 0;
}

static inline uint32_t mat_groups36(int n) {
    uint32_t sg = vk.forceSubgroup32 ? 32u : vk.subgroupProperties.subgroupSize;
    uint32_t rows_per_wg = 256u / sg;
    return (uint32_t)((n + (int)rows_per_wg - 1) / (int)rows_per_wg);
}
static inline uint32_t mat_groups_blk36(int n, int rows_per_sub) {
    uint32_t sg = vk.forceSubgroup32 ? 32u : vk.subgroupProperties.subgroupSize;
    uint32_t rows_per_wg = (256u / sg) * (uint32_t)rows_per_sub;
    return (uint32_t)((n + (int)rows_per_wg - 1) / (int)rows_per_wg);
}

// ----------------------------------------------------------------------------
// GGUF Parsing & CPU Dequantization (Fixed)

struct TensorInfo36 {
    std::string name;
    uint32_t n_dims = 0;
    uint64_t dims[4] = {};
    uint32_t type = 0;
    uint64_t offset = 0;
    uint32_t shard = 0;
};

static char* gguf_string36(FILE* f) {
    uint64_t n = 0;
    if (fread(&n, 8, 1, f) != 1 || n > (1ull << 32)) throw std::runtime_error("bad GGUF string");
    char* s = (char*)malloc((size_t)n + 1);
    if (!s || fread(s, 1, (size_t)n, f) != n) { free(s); throw std::runtime_error("truncated GGUF string"); }
    s[n] = 0;
    return s;
}
static void skip_value36(FILE* f, uint32_t type) {
    static const int scalar_size[13] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
    if (type == 8) { char* s = gguf_string36(f); free(s); return; }
    if (type == 9) {
        uint32_t t; uint64_t n;
        if (fread(&t, 4, 1, f) != 1 || fread(&n, 8, 1, f) != 1) throw std::runtime_error("truncated GGUF array");
        for (uint64_t i = 0; i < n; i++) skip_value36(f, t);
        return;
    }
    if (type >= 13 || scalar_size[type] == 0) throw std::runtime_error("unsupported GGUF metadata type");
    fseeko(f, scalar_size[type], SEEK_CUR);
}
static uint64_t scalar_u64_36(FILE* f, uint32_t type) {
    if (type == 4)  { uint32_t v; fread(&v, 4, 1, f); return v; }
    if (type == 5)  { int32_t  v; fread(&v, 4, 1, f); return (uint64_t)(int64_t)v; }
    if (type == 10) { uint64_t v; fread(&v, 8, 1, f); return v; }
    if (type == 11) { int64_t  v; fread(&v, 8, 1, f); return (uint64_t)v; }
    skip_value36(f, type);
    return 0;
}
static std::vector<std::string> string_array36(FILE* f, uint32_t type) {
    if (type != 9) throw std::runtime_error("tokenizer metadata is not an array");
    uint32_t subtype; uint64_t n;
    fread(&subtype, 4, 1, f); fread(&n, 8, 1, f);
    if (subtype != 8 || n > 1000000) throw std::runtime_error("invalid GGUF string array");
    std::vector<std::string> out;
    out.reserve((size_t)n);
    for (uint64_t i = 0; i < n; i++) { char* s = gguf_string36(f); out.emplace_back(s); free(s); }
    return out;
}
static size_t ggml_block_size36(uint32_t type) {
    switch (type) {
        case GGML_TYPE_F32:     return 4;
        case GGML_TYPE_F16:     return 2;
        case GGML_TYPE_BF16:    return 2;
        case GGML_TYPE_Q4_0:    return Q4_0_BLOCK_SIZE;
        case GGML_TYPE_Q5_0:    return Q5_0_BLOCK_SIZE;
        case GGML_TYPE_Q8_0:    return Q8_0_BLOCK_SIZE;
        case GGML_TYPE_Q4_K:    return Q4_K_BLOCK_SIZE;
        case GGML_TYPE_Q5_K:    return Q5_K_BLOCK_SIZE;
        case GGML_TYPE_Q6_K:    return Q6_K_BLOCK_SIZE;
        case GGML_TYPE_IQ2_XXS: return IQ2_XXS_BLOCK_SIZE;
        case GGML_TYPE_IQ2_XS:  return IQ2_XS_BLOCK_SIZE;
        case GGML_TYPE_IQ2_S:   return IQ2_S_BLOCK_SIZE;
        case GGML_TYPE_IQ3_XXS: return IQ3_XXS_BLOCK_SIZE;
        case GGML_TYPE_IQ3_S:   return IQ3_S_BLOCK_SIZE;
        case GGML_TYPE_IQ4_XS:  return IQ4_XS_BLOCK_SIZE;
        case GGML_TYPE_IQ4_NL:  return 18;
        case GGML_TYPE_IQ1_M:   return IQ1M_BLOCK_SIZE;
        default: throw std::runtime_error("unsupported GGML tensor type " + std::to_string(type));
    }
}
static size_t ggml_block_elems36(uint32_t type) {
    switch (type) {
        case GGML_TYPE_F32: case GGML_TYPE_F16: case GGML_TYPE_BF16: return 1;
        case GGML_TYPE_Q4_0: case GGML_TYPE_Q5_0: case GGML_TYPE_Q8_0: case GGML_TYPE_IQ4_NL: return 32;
        default: return QK_K;
    }
}
static uint64_t tensor_elements36(const TensorInfo36& t) {
    uint64_t n = 1;
    for (uint32_t i = 0; i < t.n_dims; i++) n *= t.dims[i];
    return n;
}
static size_t tensor_bytes36(const TensorInfo36& t) {
    return (size_t)(tensor_elements36(t) / ggml_block_elems36(t.type)) * ggml_block_size36(t.type);
}
static void require_known_type36(uint32_t type, const std::string& name) {
    try { (void)ggml_block_size36(type); }
    catch (...) { throw std::runtime_error(name + ": unsupported GGML tensor type " + std::to_string(type)); }
}
static const char* ggml_type_name36(uint32_t t) {
    switch (t) {
        case GGML_TYPE_F32: return "F32"; case GGML_TYPE_F16: return "F16"; case GGML_TYPE_BF16: return "BF16";
        case GGML_TYPE_Q4_0: return "Q4_0"; case GGML_TYPE_Q5_0: return "Q5_0"; case GGML_TYPE_Q8_0: return "Q8_0";
        case GGML_TYPE_Q4_K: return "Q4_K"; case GGML_TYPE_Q5_K: return "Q5_K"; case GGML_TYPE_Q6_K: return "Q6_K";
        case GGML_TYPE_IQ2_XXS: return "IQ2_XXS"; case GGML_TYPE_IQ2_XS: return "IQ2_XS"; case GGML_TYPE_IQ2_S: return "IQ2_S";
        case GGML_TYPE_IQ3_XXS: return "IQ3_XXS"; case GGML_TYPE_IQ3_S: return "IQ3_S";
        case GGML_TYPE_IQ4_NL: return "IQ4_NL"; case GGML_TYPE_IQ4_XS: return "IQ4_XS"; case GGML_TYPE_IQ1_M: return "IQ1_M";
        default: return "unknown";
    }
}

static float f16_f32_36(uint16_t h) {
    uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023, u;
    if (e == 0) {
        if (m == 0) u = s << 31;
        else { int ee = -14; while ((m & 1024) == 0) { m <<= 1; --ee; } m &= 1023; u = (s << 31) | ((uint32_t)(ee + 127) << 23) | (m << 13); }
    } else if (e == 31) u = (s << 31) | 0x7f800000u | (m << 13);
    else u = (s << 31) | ((e + 112) << 23) | (m << 13);
    float v; memcpy(&v, &u, 4); return v;
}
static uint16_t f32_f16_36(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t s = (x >> 16) & 0x8000u, m = x & 0x7fffffu;
    int e = int((x >> 23) & 255u) - 127 + 15;
    if (e <= 0) { if (e < -10) return (uint16_t)s; m = (m | 0x800000u) >> (1 - e); return (uint16_t)(s + ((m + 0x1000u) >> 13)); }
    if (e >= 31) return (uint16_t)(s | 0x7c00u);
    return (uint16_t)(s | (uint32_t(e) << 10) | ((m + 0x1000u) >> 13));
}
static float bf16_f32_36(uint16_t h) { uint32_t u = (uint32_t)h << 16; float v; memcpy(&v, &u, 4); return v; }
static uint16_t rd16(const uint8_t* p) { uint16_t v; memcpy(&v, p, 2); return v; }
static uint32_t rd32(const uint8_t* p) { uint32_t v; memcpy(&v, p, 4); return v; }
static void scale_min_k4_36(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 15) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

static void dequant_block36(uint32_t type, const uint8_t* p, float* y) {
    if (type == GGML_TYPE_IQ1_M) {
        const uint8_t* qs = p;
        const uint8_t* qh = p + 32;
        const uint16_t sc[4] = { rd16(p+48), rd16(p+50), rd16(p+52), rd16(p+54) };
        const uint32_t scale_u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0u) |
                                   ((sc[2] >> 4) & 0x0f00u) | (sc[3] & 0xf000u);
        const float d = f16_f32_36((uint16_t)scale_u16);
        for (int ib = 0; ib < 8; ++ib) {
            const float dl1 = d * (float)(2 * ((sc[ib/2] >> (6*(ib%2) + 0)) & 0x7) + 1);
            const float dl2 = d * (float)(2 * ((sc[ib/2] >> (6*(ib%2) + 3)) & 0x7) + 1);
            const uint16_t idx[4] = {
                (uint16_t)(qs[0] | ((qh[0] << 8) & 0x700)),
                (uint16_t)(qs[1] | ((qh[0] << 4) & 0x700)),
                (uint16_t)(qs[2] | ((qh[1] << 8) & 0x700)),
                (uint16_t)(qs[3] | ((qh[1] << 4) & 0x700)),
            };
            const float delta[4] = {
                (qh[0] & 0x08) ? -IQ1M_DELTA : IQ1M_DELTA,
                (qh[0] & 0x80) ? -IQ1M_DELTA : IQ1M_DELTA,
                (qh[1] & 0x08) ? -IQ1M_DELTA : IQ1M_DELTA,
                (qh[1] & 0x80) ? -IQ1M_DELTA : IQ1M_DELTA,
            };
            for (int l = 0; l < 4; ++l) {
                const float dl = (l < 2) ? dl1 : dl2;
                const int8_t* g = (const int8_t*)(iq1s_grid_36 + idx[l]);
                for (int j = 0; j < 8; ++j) y[ib*32 + l*8 + j] = dl * ((float)g[j] + delta[l]);
            }
            qs += 4; qh += 2;
        }
        return;
    }
    if (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) {
        float d = f16_f32_36(rd16(p)), dm = f16_f32_36(rd16(p + 2));
        const uint8_t* sc = p + 4;
        const uint8_t* qh = (type == GGML_TYPE_Q5_K) ? p + 16 : nullptr;
        const uint8_t* q  = p + (type == GGML_TYPE_Q5_K ? 48 : 16);
        int is = 0; uint8_t u1 = 1, u2 = 2;
        for (int g = 0; g < 4; g++) {
            uint8_t s1, m1, s2, m2;
            scale_min_k4_36(is++, sc, s1, m1); scale_min_k4_36(is++, sc, s2, m2);
            for (int l = 0; l < 32; l++) {
                int a = q[l] & 15, b = q[l] >> 4;
                if (qh) { if (qh[l] & u1) a += 16; if (qh[l] & u2) b += 16; }
                y[g*64 + l]      = d * s1 * a - dm * m1;
                y[g*64 + 32 + l] = d * s2 * b - dm * m2;
            }
            q += 32; u1 <<= 2; u2 <<= 2;
        }
        return;
    }
    if (type == GGML_TYPE_Q6_K) {
        const uint8_t* ql = p; const uint8_t* qh = p + 128; const int8_t* sc = (const int8_t*)(p + 192);
        float d = f16_f32_36(rd16(p + 208));
        for (int n = 0; n < 2; n++) for (int l = 0; l < 32; l++) {
            int b = n * 128, i = l / 16;
            y[b + l]      = d * sc[n*8 + i]     * (((ql[n*64 + l]      & 15) | (((qh[n*32 + l] >> 0) & 3) << 4)) - 32);
            y[b + 32 + l] = d * sc[n*8 + i + 2] * (((ql[n*64 + l + 32] & 15) | (((qh[n*32 + l] >> 2) & 3) << 4)) - 32);
            y[b + 64 + l] = d * sc[n*8 + i + 4] * (((ql[n*64 + l]      >> 4) | (((qh[n*32 + l] >> 4) & 3) << 4)) - 32);
            y[b + 96 + l] = d * sc[n*8 + i + 6] * (((ql[n*64 + l + 32] >> 4) | (((qh[n*32 + l] >> 6) & 3) << 4)) - 32);
        }
        return;
    }
    if (type == GGML_TYPE_IQ4_XS) {
        const float d = f16_f32_36(rd16(p));
        const uint16_t scales_h = rd16(p + 2);
        const uint8_t* scales_l = p + 4;
        const uint8_t* qs = p + 8;
        for (int ib = 0; ib < 8; ++ib) {
            int ls = ((scales_l[ib/2] >> (4*(ib%2))) & 0xF) | (((scales_h >> (2*ib)) & 3) << 4);
            float dl = d * (float)(ls - 32);
            for (int j = 0; j < 16; ++j) {
                uint8_t q = qs[ib*16 + j];
                y[ib*32 + j]      = dl * (float)kvalues_iq4nl_36[q & 0x0F];
                y[ib*32 + 16 + j] = dl * (float)kvalues_iq4nl_36[q >> 4];
            }
        }
        return;
    }
    if (type == GGML_TYPE_IQ4_NL) {
        const float d = f16_f32_36(rd16(p));
        const uint8_t* qs = p + 2;
        for (int j = 0; j < 16; ++j) {
            y[j]      = d * (float)kvalues_iq4nl_36[qs[j] & 0x0F];
            y[j + 16] = d * (float)kvalues_iq4nl_36[qs[j] >> 4];
        }
        return;
    }
    if (type == GGML_TYPE_Q8_0) {
        const float d = f16_f32_36(rd16(p));
        const int8_t* qs = (const int8_t*)(p + 2);
        for (int j = 0; j < 32; ++j) y[j] = d * (float)qs[j];
        return;
    }
    if (type == GGML_TYPE_Q4_0) {
        const float d = f16_f32_36(rd16(p));
        const uint8_t* qs = p + 2;
        for (int j = 0; j < 16; ++j) {
            y[j]      = d * (float)((int)(qs[j] & 0x0F) - 8);
            y[j + 16] = d * (float)((int)(qs[j] >> 4)   - 8);
        }
        return;
    }
    if (type == GGML_TYPE_Q5_0) {
        const float d = f16_f32_36(rd16(p));
        uint32_t qh = rd32(p + 2);
        const uint8_t* qs = p + 6;
        for (int j = 0; j < 16; ++j) {
            int q0 = (qs[j] & 0x0F) | (((qh >> j)        & 1u) << 4);
            int q1 = (qs[j] >> 4)   | (((qh >> (j + 16)) & 1u) << 4);
            y[j]      = d * (float)(q0 - 16);
            y[j + 16] = d * (float)(q1 - 16);
        }
        return;
    }
    if (type == GGML_TYPE_IQ2_XS) {
        const float d = f16_f32_36(rd16(p));
        const uint8_t* scales = p + 66;
        for (int g = 0; g < 8; ++g) {
            float db0 = d * (0.5f + (scales[g] & 0xF)) * 0.25f;
            float db1 = d * (0.5f + (scales[g] >> 4)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const float dl = (l < 2) ? db0 : db1;
                uint16_t q = rd16(p + 2 + 8*g + 2*l);
                const uint8_t* grid = (const uint8_t*)(iq2xs_grid_36 + (q & 511));
                uint8_t signs = ksigns_iq2xs_36[q >> 9];
                for (int j = 0; j < 8; ++j)
                    y[g*32 + l*8 + j] = dl * grid[j] * ((signs & (1 << j)) ? -1.f : 1.f);
            }
        }
        return;
    }
    if (type == GGML_TYPE_IQ2_XXS) {
        // FIXED: 8 bytes per ib32 (was 4*ib32) and full 4-bit scale (was & 1).
        const float d = f16_f32_36(rd16(p));
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            uint32_t aux0 = rd32(p + 2 + 8*ib32);
            uint32_t aux1 = rd32(p + 6 + 8*ib32);
            const float db = d * (0.5f + (float)(aux1 >> 28)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const uint8_t* grid = (const uint8_t*)(iq2xxs_grid_36 + ((aux0 >> (8*l)) & 255u));
                const uint8_t signs = ksigns_iq2xs_36[(aux1 >> (7*l)) & 127u];
                for (int j = 0; j < 8; ++j)
                    y[ib32*32 + l*8 + j] = db * (float)grid[j] * ((signs & (1 << j)) ? -1.f : 1.f);
            }
        }
        return;
    }
    if (type == GGML_TYPE_IQ2_S) {
        // FIXED: GGML layout is d(2) + qs(32) + signs(32) + qh(8) + scales(8), advancing qs/signs per ib32.
        const float d = f16_f32_36(rd16(p));
        const uint8_t* qs     = p + 2;
        const uint8_t* signs  = p + 34;
        const uint8_t* qh     = p + 66;
        const uint8_t* scales = p + 74;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const float db0 = d * (0.5f + (float)(scales[ib32] & 0xf)) * 0.25f;
            const float db1 = d * (0.5f + (float)(scales[ib32] >> 4))  * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const float dl = (l < 2) ? db0 : db1;
                uint32_t gi = qs[4*ib32 + l] | ((uint32_t(qh[ib32]) << (8 - 2*l)) & 0x300u);
                const uint8_t* grid = (const uint8_t*)(iq2s_grid_36 + gi);
                uint8_t sn = signs[4*ib32 + l];
                for (int j = 0; j < 8; ++j)
                    y[ib32*32 + l*8 + j] = dl * (float)grid[j] * ((sn & (1 << j)) ? -1.f : 1.f);
            }
        }
        return;
    }
    if (type == GGML_TYPE_IQ3_XXS) {
        // FIXED: advance qs by 8*ib32 and use full 4-bit scale (>> 28).
        const float d = f16_f32_36(rd16(p));
        const uint8_t* qs = p + 2;
        const uint8_t* ss = p + 66;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            uint32_t aux32 = rd32(ss + 4*ib32);
            const float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
            for (int l = 0; l < 4; ++l) {
                const uint8_t signs = ksigns_iq2xs_36[(aux32 >> (7*l)) & 127u];
                const uint8_t* grid1 = (const uint8_t*)(iq3xxs_grid_36 + qs[8*ib32 + 2*l + 0]);
                const uint8_t* grid2 = (const uint8_t*)(iq3xxs_grid_36 + qs[8*ib32 + 2*l + 1]);
                for (int j = 0; j < 4; ++j) {
                    y[ib32*32 + l*8 + j + 0] = db * (float)grid1[j] * ((signs & (1 << (j + 0))) ? -1.f : 1.f);
                    y[ib32*32 + l*8 + j + 4] = db * (float)grid2[j] * ((signs & (1 << (j + 4))) ? -1.f : 1.f);
                }
            }
        }
        return;
    }
    if (type == GGML_TYPE_F16) {
        y[0] = f16_f32_36(rd16(p));
        return;
    }
    if (type == 30) { // GGML_TYPE_BF16
        uint32_t u = (uint32_t)rd16(p) << 16;
        memcpy(&y[0], &u, 4);
        return;
    }
    throw std::runtime_error("static tensor uses unsupported CPU dequant type " + std::to_string(type));
}

// ----------------------------------------------------------------------------
// Model Data Structures & Pre-Resolved Descriptor Caches

struct Config36 {
    int dim = 0, layers = 0, heads = 0, kv_heads = 0, head_dim = 0, rot_dim = 0, vocab = 0, seq = 0;
    int vocab_size = 0, seq_len = 0;
    int experts = 0, experts_used = 0, expert_ff = 0, shared_ff = 0, full_interval = 0;
    int conv_kernel = 0, ssm_state = 0, ssm_groups = 0, ssm_vheads = 0, ssm_inner = 0;
    float rope_base = 10000000.0f;
    float attn_scale = 0.0f;
    bool is_qwen4 = false;
    int hc_streams = 1;
    int qsa_top_k = 0;
    int rope_sections[4] = {0, 0, 0, 0};
    int gpu_layers = -1;
    bool quant_static = false;
    std::string expert_mode;
    int mtp_draft_k = 0;
    int mtp_layers = 0;
    int mtp_layer_idx = -1;
    // Qwen4 PLE / Engram n-gram hash table metadata
    int ple_ngram_size = 0;
    int ple_heads_per_ngram = 0;
    int ple_n_heads = 0;
    int ple_head_dim = 0;
    int ple_dim = 0;
    int ple_conv_kernel = 0;
    uint32_t ple_eos_token_id = 0;
    uint32_t ple_image_token_id = 0;
    std::vector<int> ple_layers;
    std::vector<uint64_t> ple_layer_multipliers;
    std::vector<uint64_t> ple_head_offsets;
    std::vector<uint64_t> ple_head_vocab_sizes;
    bool ple_active = false;
};

struct DeviceTensor36 {
    VulkanBuffer b;
    int k = 0, n = 0;
    uint32_t type = 0;
    int base_byte = 0;
    bool raw = false;
    void* host_alloc = nullptr;
};

struct ExpertView36 {
    VulkanBuffer b;
    const uint8_t* host = nullptr;
    size_t bytes = 0, slice_bytes = 0;
    uint32_t type = 0;
    int base_byte = 0, rows = 0, cols = 0;
    bool converted = false;
    void* converted_alloc = nullptr;
};

// Pre-resolved Vulkan descriptor sets & pipeline pointers for one layer.
// Built once at load time -> zero std::unordered_map lookups during decode.
struct LayerDescCache36 {
    VulkanCompute::Pipeline* p_hc_attn_lo = nullptr;
    VulkanCompute::Pipeline* p_hc_attn_gm = nullptr;
    VulkanCompute::Pipeline* p_hc_ffn_lo  = nullptr;
    VulkanCompute::Pipeline* p_hc_ffn_gm  = nullptr;

    VkDescriptorSet ds_hc_attn_norm = VK_NULL_HANDLE;
    VkDescriptorSet ds_hc_attn_lo   = VK_NULL_HANDLE;
    VkDescriptorSet ds_hc_attn_gm   = VK_NULL_HANDLE;
    VkDescriptorSet ds_rms_attn     = VK_NULL_HANDLE;

    // Recurrent (GDN)
    VulkanCompute::Pipeline* p_qkv_gate = nullptr;
    VulkanCompute::Pipeline* p_qkv = nullptr;
    VulkanCompute::Pipeline* p_attn_gate = nullptr;
    VulkanCompute::Pipeline* p_ssm_out = nullptr;
    VkDescriptorSet ds_qkv_gate = VK_NULL_HANDLE;
    VkDescriptorSet ds_beta_alpha = VK_NULL_HANDLE;
    VkDescriptorSet ds_qkv = VK_NULL_HANDLE;
    VkDescriptorSet ds_attn_gate = VK_NULL_HANDLE;
    VkDescriptorSet ds_beta = VK_NULL_HANDLE;
    VkDescriptorSet ds_alpha = VK_NULL_HANDLE;
    VkDescriptorSet ds_conv = VK_NULL_HANDLE;
    VkDescriptorSet ds_qknorm = VK_NULL_HANDLE;
    VkDescriptorSet ds_params = VK_NULL_HANDLE;
    VkDescriptorSet ds_delta = VK_NULL_HANDLE;
    VkDescriptorSet ds_gnorm = VK_NULL_HANDLE;
    VkDescriptorSet ds_ssm_out = VK_NULL_HANDLE;

    // Full Attention
    VulkanCompute::Pipeline* p_q = nullptr;
    VulkanCompute::Pipeline* p_k = nullptr;
    VulkanCompute::Pipeline* p_v = nullptr;
    VulkanCompute::Pipeline* p_o = nullptr;
    VkDescriptorSet ds_q = VK_NULL_HANDLE;
    VkDescriptorSet ds_k = VK_NULL_HANDLE;
    VkDescriptorSet ds_v = VK_NULL_HANDLE;
    VkDescriptorSet ds_attn_prep = VK_NULL_HANDLE;
    VkDescriptorSet ds_attn_split = VK_NULL_HANDLE;
    VkDescriptorSet ds_attn_reduce = VK_NULL_HANDLE;
    VkDescriptorSet ds_o = VK_NULL_HANDLE;

    // Mid HC / accum_norm
    VkDescriptorSet ds_hc_ffn_cn = VK_NULL_HANDLE;
    VkDescriptorSet ds_hc_ffn_lo = VK_NULL_HANDLE;
    VkDescriptorSet ds_hc_ffn_gm = VK_NULL_HANDLE;
    VkDescriptorSet ds_accum_norm = VK_NULL_HANDLE;

    // Router & shared expert
    VulkanCompute::Pipeline* p_sh_gate = nullptr;
    VulkanCompute::Pipeline* p_sh_up   = nullptr;
    VulkanCompute::Pipeline* p_sh_down = nullptr;
    VkDescriptorSet ds_router_sel = VK_NULL_HANDLE;
    VkDescriptorSet ds_sh_gu2     = VK_NULL_HANDLE;
    VkDescriptorSet ds_sh_gate    = VK_NULL_HANDLE;
    VkDescriptorSet ds_sh_up      = VK_NULL_HANDLE;
    VkDescriptorSet ds_top8       = VK_NULL_HANDLE;
    VkDescriptorSet ds_sh_silu    = VK_NULL_HANDLE;
    VkDescriptorSet ds_sh_down    = VK_NULL_HANDLE;

    // Routed experts
    int gu_fused_index = -1;
    bool use_expert_cache = false;
    VulkanCompute::Pipeline* p_exp_gu_fused = nullptr;
    VulkanCompute::Pipeline* p_exp_gate = nullptr;
    VulkanCompute::Pipeline* p_exp_up   = nullptr;
    VulkanCompute::Pipeline* p_exp_down = nullptr;
    VkDescriptorSet ds_exp_gu_f16   = VK_NULL_HANDLE;
    VkDescriptorSet ds_exp_down_f16 = VK_NULL_HANDLE;
    VkDescriptorSet ds_exp_gu_fused = VK_NULL_HANDLE;
    VkDescriptorSet ds_exp_gate     = VK_NULL_HANDLE;
    VkDescriptorSet ds_exp_up       = VK_NULL_HANDLE;
    VkDescriptorSet ds_exp_silu     = VK_NULL_HANDLE;
    VkDescriptorSet ds_exp_down     = VK_NULL_HANDLE;

    // PLE / Engram
    VulkanCompute::Pipeline* p_ple_key = nullptr;
    VulkanCompute::Pipeline* p_ple_val = nullptr;
    VkDescriptorSet ds_ple_kv2       = VK_NULL_HANDLE;
    VkDescriptorSet ds_ple_key       = VK_NULL_HANDLE;
    VkDescriptorSet ds_ple_val       = VK_NULL_HANDLE;
    VkDescriptorSet ds_ple_gate_norm = VK_NULL_HANDLE;
    VkDescriptorSet ds_ple_conv_add  = VK_NULL_HANDLE;
    // Finish
    VkDescriptorSet ds_hc_finish = VK_NULL_HANDLE;
    VkDescriptorSet ds_hc_finish_norm = VK_NULL_HANDLE;
};

struct ShardDescCache36 {
    VulkanCompute::Pipeline* p_embed = nullptr;
    VulkanCompute::Pipeline* p_head_lo = nullptr;
    VulkanCompute::Pipeline* p_head_gm = nullptr;
    VulkanCompute::Pipeline* p_output = nullptr;
    VkDescriptorSet ds_embed = VK_NULL_HANDLE;
    VkDescriptorSet ds_head_norm = VK_NULL_HANDLE;
    VkDescriptorSet ds_head_lo = VK_NULL_HANDLE;
    VkDescriptorSet ds_head_gm = VK_NULL_HANDLE;
    VkDescriptorSet ds_out_rms = VK_NULL_HANDLE;
    VkDescriptorSet ds_output = VK_NULL_HANDLE;
    VkDescriptorSet ds_gumbel_partial = VK_NULL_HANDLE;
    VkDescriptorSet ds_gumbel_final = VK_NULL_HANDLE;
};

struct Layer36 {
    Layer36() {
        for (int32_t& i : cache_slot_ids) i = -1;
        for (int32_t& i : prefetch_ids)   i = -1;
    }
    bool recurrent = false;
    bool has_ple = false;
    int attn_slot = -1, recur_slot = -1, ple_slot = -1;
    int shard = 0;
    int expert_source = 0;  // 0=staged, 1=host-direct, 2=VRAM
    int cache_tier = -1;
    bool expert_converted = false;
    bool convert_pending = false;
    bool hc_w16 = false;
    bool hc_q8 = false;

    int32_t cache_slot_ids[QWEN3_MOE_EXPERTS] = {};
    int32_t prefetch_ids[QWEN3_MOE_EXPERTS] = {};
    int32_t prefetch_token = 0;
    uint32_t prefetch_hits[QWEN3_MOE_EXPERTS] = {};
    uint64_t cache_hits = 0, cache_misses = 0, cache_dirty_copies = 0, cache_host_hits = 0;
    int last_ids[8] = {-1,-1,-1,-1,-1,-1,-1,-1};
    bool cache_valid = false;
    uint64_t cache_hit_tokens = 0, cache_miss_tokens = 0;

    VulkanBuffer expert_file;
    uint64_t expert_file_base = 0;
    uint64_t expert_tensor_off[3] = {0, 0, 0};
    void* expert_host_allocation = nullptr;
    size_t expert_host_allocation_size = 0;

    VulkanBuffer attn_norm, post_norm, q_norm, k_norm;
    VulkanBuffer hc_attn_norm, hc_attn_down_inject, hc_attn_up;
    VulkanBuffer hc_ffn_norm,  hc_ffn_down_inject,  hc_ffn_up;
    VulkanBuffer conv, dt, a, ssm_norm;
    DeviceTensor36 ple_key, ple_value;
    VulkanBuffer ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv1d;
    ExpertView36 exp_gate, exp_up, exp_down;

    DeviceTensor36 q, k, v, o, qkv, attn_gate, ssm_out, alpha, beta, router;
    DeviceTensor36 sh_gate, sh_up, sh_down, sh_select;
    DeviceTensor36 qkv_gate_full, beta_alpha_full;

    LayerDescCache36 dc;
};

struct Weights36 {
    std::vector<Layer36> layer;
};

struct BatchState36 {
    VulkanBuffer x_hc, xb, tmp2048;
    VulkanBuffer hc_xn, hc_lo, hc_inject;
    VulkanBuffer qfull, q, k, v, attn;
    VulkanBuffer gdn_y, core, gdn_out;
    VulkanBuffer router_logits, route_ids, route_weights;
    VulkanBuffer moe_tiles, moe_items;
    VulkanBuffer expert_gate, expert_up, routed_slots;
    VulkanBuffer shared_gate, shared_up, shared_out, shared_scalar;
    VulkanBuffer ple_emb, ple_key, ple_val;
    VulkanBuffer tokens_host;
};

struct State36 {
    VulkanBuffer x_hc, x_mix, xb, tmp2048;
    VulkanBuffer qfull, q, k, v, attn, attn_partial;
    VulkanBuffer gdn_y, z_v, alpha_v, beta_v;
    VulkanBuffer core, gdn_out;
    VulkanBuffer router_logits, route_ids, route_weights;
    VulkanBuffer route_ids_real, route_weights_real, route_log, prefill_route_log;
    VulkanBuffer expert_gate, expert_up, routed;
    VulkanBuffer shared_gate, shared_up, shared_out, shared_scalar;
    VulkanBuffer hc_xn, hc_lo, hc_inject;
    VulkanBuffer ple_emb, ple_key, ple_val, ple_conv_state;
    VulkanBuffer logits, out_token, key_cache, value_cache, conv_state, delta_state;
    VulkanBuffer snap_conv_state, snap_delta_state, snap_ple_conv_state;
    VulkanBuffer head_xb_host;
    VulkanBuffer cand;
    VulkanBuffer expert_gate_stage, expert_up_stage, expert_down_stage;
    VulkanBuffer expert_gate_cache, expert_up_cache, expert_down_cache;
    VulkanBuffer expert_vram_pool, expert_cache_map;
    VulkanBuffer defer_result;
    BatchState36 b;
};

struct Shard36 {
    int ordinal = 0;
    int device_index = 0;
    int layer_begin = 0, layer_end = 0;
    State36 s;
    ShardDescCache36 dc;
    DeviceTensor36 token, output;
    int head_split_v0 = 0;
    VulkanBuffer output_norm;
    VulkanBuffer hc_head_norm, hc_head_down, hc_head_up;
    bool hc_head_w16 = false;
    size_t expert_tensor_bytes[3] = {0, 0, 0};
    uint64_t convert_used_bytes = 0;
    bool convert_budget_exhausted = false;
    bool prefetch_active = false;
    int last_staged_layer = -1;     // tracks which layer currently owns the shared staged cache
    int ple_layers = 0;
    size_t route_log_stride = 256;
    size_t prefill_log_stride = 1024;
    size_t cache_slot_bytes = 0;
    size_t cache_slots = 0;
    size_t cache_off[3] = {0, 0, 0};  // 0=down, 1=gate, 2=up
    struct CacheTier36 {
        size_t base_byte = 0;
        size_t slot_bytes = 0;
        size_t slots = 0;
        size_t used = 0;
        size_t off[3] = {0, 0, 0};
        VulkanBuffer pool;
        int layer_count = 0;
        std::vector<int32_t> slot_key;
        std::vector<uint64_t> slot_tick;
    };
    int cache_tier_count = 0;
    size_t cache_pool_bytes = 0;
    CacheTier36 cache_tiers[4];
    struct CachePromote36 { int layer; int eid; int slot; int old_key; };
    size_t cache_used = 0;
    uint64_t cache_tick = 0;
    uint64_t cache_live_tokens = 0;
    uint64_t cache_live_hits = 0;
    uint64_t cache_live_misses = 0;
    uint64_t cache_live_last_hits = 0;
    uint64_t cache_live_last_total = 0;
    uint64_t cache_promotions = 0;
    uint64_t cache_evictions = 0;
    std::vector<int32_t> cache_map_host;
    std::vector<int32_t> cache_slot_key;
    std::vector<uint64_t> cache_slot_tick;
    std::vector<uint32_t> cache_freq;
    std::vector<CachePromote36> pending_promotes;
    size_t sim_budget_mb = 0;
    size_t sim_slot_bytes = 0;
    size_t sim_slots = 0;
    uint64_t sim_tick = 0;
    uint64_t sim_tokens = 0;
    uint64_t sim_hits = 0;
    uint64_t sim_misses = 0;
    uint64_t sim_last_tok_hits = 0;
    uint64_t sim_last_tok_total = 0;
    size_t sim_seen_count = 0;
    std::vector<uint8_t> sim_seen;
    std::vector<int> sim_slot_key;
    std::vector<uint64_t> sim_slot_tick;
    std::unordered_map<int, int> sim_key_to_slot;
    VulkanBuffer ple_emb_host;
    VulkanBuffer boundary_in, boundary_out;
};

struct Mtp36 {
    bool enabled = false;
    int layer_idx = -1;
    int shard = 0;
    Layer36 layer;
    VulkanBuffer enorm, hnorm;
    DeviceTensor36 eh_proj;
    VulkanBuffer hc_head_norm, hc_head_down, hc_head_up;
    bool hc_head_w16 = false;
    VulkanBuffer key_cache, value_cache;
    VulkanBuffer eh_cat, x_hc_save, emb_tmp, verify_tokens_host, verify_logits;
    VulkanCompute::Pipeline* p_eh_proj = nullptr;
    VulkanCompute::Pipeline* p_head_lo = nullptr;
    VulkanCompute::Pipeline* p_head_gm = nullptr;
    int kv_len = 0;
    VkDescriptorSet ds_embed = VK_NULL_HANDLE;
    VkDescriptorSet ds_eh_cat = VK_NULL_HANDLE;
    VkDescriptorSet ds_eh_proj = VK_NULL_HANDLE;
    VkDescriptorSet ds_eh_proj_s[QWEN4_HC_STREAMS] = {};
    VkDescriptorSet ds_head_norm = VK_NULL_HANDLE;
    VkDescriptorSet ds_head_lo = VK_NULL_HANDLE;
    VkDescriptorSet ds_head_gm = VK_NULL_HANDLE;
};

struct Transformer36 {
    Config36 config;
    Weights36 weights;
    Mtp36 mtp;
    std::vector<std::unique_ptr<Shard36>> shards;
    uint8_t* mapping = nullptr;
    size_t mapping_size = 0;
    uint64_t data_offset = 0;
    std::vector<uint8_t*> mappings;
    std::vector<size_t> mapping_sizes;
    std::vector<uint64_t> file_sizes;
    std::vector<uint64_t> shard_data_offsets;
    std::vector<int> fds;
    std::unordered_map<std::string, TensorInfo36> tensors;
    // PLE read-only mmap view into per_layer_token_embd.weight + token history
    const uint8_t* ple_table_ptr = nullptr;
    uint32_t ple_table_type = 0;
    uint64_t ple_table_rows = 0;
    size_t ple_row_bytes = 0;
    float ple_embd_scale = 1.0f;
    std::vector<int> token_history;
};

static uint64_t g_convert_budget_bytes = 0;

// ----------------------------------------------------------------------------
// Tensor Helpers & Uploaders

static const TensorInfo36& tensor36(const Transformer36& t, const std::string& name) {
    auto it = t.tensors.find(name);
    if (it == t.tensors.end()) {
        fprintf(stderr, "missing tensor: %s\n", name.c_str());
        throw std::runtime_error("missing tensor: " + name);
    }
    return it->second;
}
static const uint8_t* tensor_ptr36(const Transformer36& t, const TensorInfo36& ti) {
    return t.mappings[ti.shard] + t.shard_data_offsets[ti.shard] + ti.offset;
}
static void drop_gguf_cache36(const Transformer36& t, uint32_t shard, uint64_t file_off, size_t len) {
#if !defined(_WIN32)
    if (shard >= t.fds.size() || t.fds[shard] < 0 || len == 0) return;
    const size_t page = (size_t)sysconf(_SC_PAGESIZE);
    const uint64_t aligned_off = file_off & ~((uint64_t)page - 1);
    const size_t aligned_len = (size_t)((file_off - aligned_off) + len);
    posix_fadvise(t.fds[shard], (off_t)aligned_off, (off_t)aligned_len, POSIX_FADV_DONTNEED);
    if (t.mappings[shard] && aligned_off + aligned_len <= t.mapping_sizes[shard])
        madvise(t.mappings[shard] + aligned_off, aligned_len, MADV_DONTNEED);
#else
    (void)t; (void)shard; (void)file_off; (void)len;
#endif
}
static size_t upload_chunk_bytes36() {
    static const size_t bytes = []() {
        long mb = 64;
        if (const char* env = getenv("QWEN36_UPLOAD_CHUNK_MB")) {
            char* end = nullptr; long parsed = strtol(env, &end, 10);
            if (!end || *end != '\0' || parsed < 4 || parsed > 256)
                throw std::runtime_error("QWEN36_UPLOAD_CHUNK_MB must be 4..256");
            mb = parsed;
        }
        return (size_t)mb * 1024 * 1024;
    }();
    return bytes;
}

static VulkanBuffer upload_f32_36(const Transformer36& t, const std::string& name) {
    const auto& ti = tensor36(t, name);
    require_known_type36(ti.type, name);
    uint64_t nel = tensor_elements36(ti);
    if (ti.type == GGML_TYPE_F32) {
        VulkanBuffer b = vk.create_device_buffer(nel * 4);
        vk.upload_buffer(b, tensor_ptr36(t, ti), nel * 4);
        return b;
    }
    if (ti.type == GGML_TYPE_BF16) {
        const uint8_t* src = tensor_ptr36(t, ti);
        std::vector<float> f32((size_t)nel);
        for (uint64_t i = 0; i < nel; i++) f32[(size_t)i] = bf16_f32_36(rd16(src + (size_t)i * 2));
        VulkanBuffer b = vk.create_device_buffer(nel * 4);
        vk.upload_buffer(b, f32.data(), nel * 4);
        return b;
    }
    const size_t bs = ggml_block_size36(ti.type), be = ggml_block_elems36(ti.type);
    if (nel % be != 0) throw std::runtime_error(name + " element count not block aligned");
    std::vector<float> f32((size_t)nel);
    const uint8_t* src = tensor_ptr36(t, ti);
    for (size_t b = 0; b < (size_t)(nel / be); ++b) dequant_block36(ti.type, src + b * bs, f32.data() + b * be);
    VulkanBuffer b = vk.create_device_buffer(nel * 4);
    vk.upload_buffer(b, f32.data(), nel * 4);
    return b;
}

static std::vector<float> host_f32_36(const Transformer36& t, const TensorInfo36& ti) {
    uint64_t nel = tensor_elements36(ti);
    std::vector<float> out((size_t)nel);
    const uint8_t* src = tensor_ptr36(t, ti);
    if (ti.type == GGML_TYPE_F32) { memcpy(out.data(), src, (size_t)nel * 4); return out; }
    if (ti.type == GGML_TYPE_F16) {
        for (uint64_t i = 0; i < nel; i++) out[(size_t)i] = f16_f32_36(rd16(src + (size_t)i * 2));
        return out;
    }
    if (ti.type == GGML_TYPE_BF16) {
        for (uint64_t i = 0; i < nel; i++) out[(size_t)i] = bf16_f32_36(rd16(src + (size_t)i * 2));
        return out;
    }
    const size_t be = ggml_block_elems36(ti.type), bs = ggml_block_size36(ti.type);
    if (nel % be) throw std::runtime_error(ti.name + " element count not block aligned");
    for (size_t b = 0; b < (size_t)(nel / be); b++) dequant_block36(ti.type, src + b * bs, out.data() + b * be);
    return out;
}

static VulkanBuffer upload_hc_weight_36(const Transformer36& t, const TensorInfo36& ti, bool& w16) {
    std::vector<float> host = host_f32_36(t, ti);
    bool fits = true;
    for (float v : host) if (!(v >= -60000.0f && v <= 60000.0f)) { fits = false; break; }
    const char* force32 = getenv("QWEN36_HC_F32");
    if (force32 && atoi(force32) != 0) fits = false;
    w16 = fits;
    if (!fits) {
        VulkanBuffer b = vk.create_device_buffer(host.size() * 4);
        vk.upload_buffer(b, host.data(), host.size() * 4);
        return b;
    }
    std::vector<uint16_t> half(host.size());
    for (size_t i = 0; i < host.size(); ++i) half[i] = f32_f16_36(host[i]);
    VulkanBuffer b = vk.create_device_buffer(half.size() * 2);
    vk.upload_buffer(b, half.data(), half.size() * 2);
    return b;
}

static bool g_host_import_file_ok = true;
static bool g_host_import_broken = false;

static bool import_tensor_range36(const Transformer36& t, const TensorInfo36& ti, uint64_t bytes,
                                  const std::string& name, VulkanBuffer& out, int& base_byte,
                                  bool allow_file = true) {
    if (bytes == 0) return false;
    const bool force_userptr = getenv("QWEN_VK_USE_USERPTR") && atoi(getenv("QWEN_VK_USE_USERPTR")) != 0;
    if (!force_userptr) {
        try {
            VulkanBuffer gtt = vk.create_gtt_buffer((VkDeviceSize)bytes);
            memcpy(gtt.mapped, tensor_ptr36(t, ti), (size_t)bytes);
            drop_gguf_cache36(t, ti.shard, t.shard_data_offsets[ti.shard] + ti.offset, (size_t)bytes);
            vkUnmapMemory(vk.device, gtt.memory);
            gtt.mapped = nullptr;
            out = gtt;
            base_byte = 0;
            return true;
        } catch (const std::exception&) {
        }
    }
    if (!vk.externalHostSupported || g_host_import_broken) return false;
    uint64_t align = vk.externalHostProperties.minImportedHostPointerAlignment;
    if (align == 0) return false;
    uintptr_t map_begin = reinterpret_cast<uintptr_t>(t.mappings[ti.shard]);
    uintptr_t begin = map_begin + t.shard_data_offsets[ti.shard] + ti.offset;
    uintptr_t end = begin + bytes;
    if (allow_file && g_host_import_file_ok) {
        uintptr_t aligned_begin = begin - begin % align;
        uintptr_t aligned_end = ((end + align - 1) / align) * align;
        if (aligned_begin >= map_begin && aligned_end <= map_begin + t.mapping_sizes[ti.shard]) {
            try {
                out = vk.create_external_host_buffer(reinterpret_cast<void*>(aligned_begin),
                                                     (VkDeviceSize)(aligned_end - aligned_begin), name.c_str(), true);
                base_byte = (int)(begin - aligned_begin);
                return true;
            } catch (const std::exception& e) {
                fprintf(stderr, "File-backed host import rejected for %s (%s); switching to pinned copies.\n",
                        name.c_str(), e.what());
                g_host_import_file_ok = false;
            }
        } else {
            g_host_import_file_ok = false;
        }
    }
    {
        size_t alloc_bytes = (size_t)((bytes + align - 1) / align * align);
        size_t alloc_align = (size_t)std::max<uint64_t>(align, 2ull * 1024 * 1024);
        void* allocation = nullptr;
        if (posix_memalign(&allocation, alloc_align, alloc_bytes) == 0 && allocation) {
            madvise(allocation, alloc_bytes, MADV_HUGEPAGE);
            madvise(reinterpret_cast<void*>(begin), (size_t)bytes, MADV_WILLNEED);
            memcpy(allocation, reinterpret_cast<const void*>(begin), (size_t)bytes);
            drop_gguf_cache36(t, ti.shard, t.shard_data_offsets[ti.shard] + ti.offset, (size_t)bytes);
            try {
                VulkanBuffer imported = vk.create_external_host_buffer(allocation, (VkDeviceSize)alloc_bytes, name.c_str());
                imported.host_import_allocation = allocation;
                out = imported;
                base_byte = 0;
                return true;
            } catch (const std::exception& e) {
                fprintf(stderr, "Pinned host import rejected for %s (%s).\n", name.c_str(), e.what());
                free(allocation);
            }
        }
        g_host_import_broken = true;
        fprintf(stderr, "Host import unavailable; offloaded tensors will be uploaded to VRAM instead.\n");
    }
    return false;
}

static bool g_matrix_vram_fallback_noted = false;

static DeviceTensor36 upload_matrix36(const Transformer36& t, const std::string& name,
                                      bool keep_f32 = false, bool raw = false, bool host = false) {
    const auto& ti = tensor36(t, name);
    require_known_type36(ti.type, name);
    if (ti.n_dims < 1) throw std::runtime_error(name + " is empty");
    DeviceTensor36 out;
    auto device_or_host_buffer36 = [&](VkDeviceSize bytes) -> VulkanBuffer {
        try { return vk.create_device_buffer(bytes); }
        catch (const std::exception& e) {
            if (!g_matrix_vram_fallback_noted) {
                fprintf(stderr, "\nVRAM exhausted (%s); remaining static matrices go to host-visible memory.\n", e.what());
                g_matrix_vram_fallback_noted = true;
            }
            return vk.create_host_buffer(bytes);
        }
    };
    out.k = (int)ti.dims[0];
    out.n = ti.n_dims > 1 ? (int)ti.dims[1] : 1;
    out.type = ti.type;
    uint64_t nel = tensor_elements36(ti);
    if (keep_f32) {
        out.type = GGML_TYPE_F32;
        out.raw = false;
        if (ti.type != GGML_TYPE_F32) { out.b = upload_f32_36(t, name); return out; }
        out.b = device_or_host_buffer36((VkDeviceSize)nel * 4);
        vk.upload_buffer(out.b, tensor_ptr36(t, ti), nel * 4);
        drop_gguf_cache36(t, ti.shard, t.shard_data_offsets[ti.shard] + ti.offset, tensor_bytes36(ti));
        return out;
    }
    if (raw && is_quant_mv_supported36(ti.type)) {
        uint64_t bytes = tensor_bytes36(ti);
        out.raw = true;
        if (host) {
            VulkanBuffer imported; int base = 0;
            if (import_tensor_range36(t, ti, bytes, name, imported, base)) {
                out.b = imported; out.base_byte = base; out.type = ti.type;
                return out;
            }
        }
        out.b = device_or_host_buffer36((VkDeviceSize)bytes);
        vk.upload_buffer(out.b, tensor_ptr36(t, ti), bytes);
        drop_gguf_cache36(t, ti.shard, t.shard_data_offsets[ti.shard] + ti.offset, (size_t)bytes);
        out.base_byte = 0;
        out.type = ti.type;
        return out;
    }
    if (host && ti.type == GGML_TYPE_F16) {
        uint64_t bytes = tensor_bytes36(ti);
        VulkanBuffer imported; int base = 0;
        if (import_tensor_range36(t, ti, bytes, name, imported, base, false)) {
            out.b = imported; out.base_byte = base; out.raw = false; out.type = GGML_TYPE_F16;
            return out;
        }
    }
    if (nel % 2 != 0) throw std::runtime_error(name + " FP16 upload size not 4-byte aligned");
    const bool quantized = ti.type != GGML_TYPE_F16 && ti.type != GGML_TYPE_F32 && ti.type != GGML_TYPE_BF16;
    const size_t block_elems = quantized ? ggml_block_elems36(ti.type) : 1;
    if (quantized && nel % block_elems != 0) throw std::runtime_error(name + " not block aligned");
    size_t chunk_elems = (upload_chunk_bytes36() / sizeof(uint16_t) / block_elems) * block_elems;
    if (chunk_elems == 0) chunk_elems = block_elems;
    chunk_elems = (size_t)std::min<uint64_t>(nel, chunk_elems);
    if (chunk_elems % 2) chunk_elems--;
    out.b = device_or_host_buffer36((VkDeviceSize)nel * sizeof(uint16_t));
    VulkanBuffer staging = vk.create_host_buffer(chunk_elems * sizeof(uint16_t));
    const uint8_t* src = tensor_ptr36(t, ti);
    try {
        for (uint64_t first = 0; first < nel; first += chunk_elems) {
            size_t count = (size_t)std::min<uint64_t>(chunk_elems, nel - first);
            uint16_t* dst = static_cast<uint16_t*>(staging.mapped);
            if (ti.type == GGML_TYPE_F16) {
                memcpy(dst, src + first * sizeof(uint16_t), count * sizeof(uint16_t));
            } else if (ti.type == GGML_TYPE_F32) {
                const float* f = reinterpret_cast<const float*>(src) + first;
                for (size_t i = 0; i < count; i++) dst[i] = f32_f16_36(f[i]);
            } else if (ti.type == GGML_TYPE_BF16) {
                const uint16_t* bsrc = reinterpret_cast<const uint16_t*>(src) + first;
                for (size_t i = 0; i < count; i++) dst[i] = f32_f16_36(bf16_f32_36(bsrc[i]));
            } else {
                const size_t bs = ggml_block_size36(ti.type);
                const size_t first_block = (size_t)(first / block_elems);
                const size_t blocks = count / block_elems;
                float temp[QK_K];
                for (size_t b = 0; b < blocks; b++) {
                    dequant_block36(ti.type, src + (first_block + b) * bs, temp);
                    for (size_t j = 0; j < block_elems; j++) dst[b * block_elems + j] = f32_f16_36(temp[j]);
                }
            }
            vk.upload_staging_buffer(out.b, staging, count * sizeof(uint16_t), first * sizeof(uint16_t));
        }
    } catch (...) { vk.destroy_buffer(staging); vk.destroy_buffer(out.b); throw; }
    vk.destroy_buffer(staging);
    drop_gguf_cache36(t, ti.shard, t.shard_data_offsets[ti.shard] + ti.offset, tensor_bytes36(ti));
    out.raw = false;
    out.type = ti.type;
    return out;
}

static DeviceTensor36 dt_row_view36(const DeviceTensor36& m, int row0, int rows, bool owner) {
    DeviceTensor36 v;
    v.k = m.k; v.n = rows; v.type = m.type; v.raw = m.raw;
    if (m.raw) {
        int stride = (int)(((uint64_t)m.k / ggml_block_elems36(m.type)) * ggml_block_size36(m.type));
        v.b = m.b;
        if (!owner) v.b.owns = false;
        v.base_byte = m.base_byte + row0 * stride;
    } else {
        int esize = (m.type == GGML_TYPE_F32) ? 4 : 2;
        if (owner) {
            v.b = m.b;
        } else {
            VkDeviceSize off = (VkDeviceSize)((uint64_t)row0 * (uint64_t)m.k * (uint64_t)esize);
            VkDeviceSize align = std::max<VkDeviceSize>(1, vk.minStorageBufferOffsetAlignment);
            if (off % align) throw std::runtime_error("merged tensor row offset is not storage-buffer aligned");
            v.b = vk.descriptor_view(m.b, off, (VkDeviceSize)((uint64_t)rows * (uint64_t)m.k * (uint64_t)esize));
        }
        v.base_byte = 0;
    }
    return v;
}

static uint16_t* expert_f16_dequant36(const Transformer36& t, const std::string& name) {
    const auto& ti = tensor36(t, name);
    require_known_type36(ti.type, name);
    const uint64_t nel = tensor_elements36(ti);
    uint16_t* out = (uint16_t*)malloc((size_t)nel * 2);
    if (!out) throw std::runtime_error(name + " FP16 conversion OOM");
    const uint8_t* src = tensor_ptr36(t, ti);
    if (ti.type == GGML_TYPE_F16) {
        memcpy(out, src, (size_t)nel * 2);
    } else if (ti.type == GGML_TYPE_BF16) {
        for (uint64_t i = 0; i < nel; i++) out[(size_t)i] = f32_f16_36(bf16_f32_36(rd16(src + (size_t)i * 2)));
    } else {
        const size_t bs = ggml_block_size36(ti.type), be = ggml_block_elems36(ti.type);
        if (nel % be) throw std::runtime_error(name + " not block-aligned for FP16 conversion");
        float tmp[QK_K];
        for (uint64_t b = 0; b < nel / be; b++) {
            dequant_block36(ti.type, src + b * bs, tmp);
            for (uint64_t j = 0; j < be; j++) out[(size_t)b * be + j] = f32_f16_36(tmp[j]);
        }
    }
    fprintf(stderr, "Converted %s to FP16 (%.0f MiB)\n", name.c_str(), double(nel * 2) / (1024.0 * 1024.0));
    return out;
}

static ExpertView36 expert_view36(const Transformer36& t, const std::string& name,
                                  const Layer36& layer, bool force_f16 = false) {
    const auto& ti = tensor36(t, name);
    require_known_type36(ti.type, name);
    ExpertView36 v;
    v.type = ti.type;
    v.cols = (int)ti.dims[0];
    v.rows = (int)ti.dims[1];
    v.host = tensor_ptr36(t, ti);
    v.bytes = tensor_bytes36(ti);
    v.slice_bytes = v.bytes / (size_t)t.config.experts;
    if (v.slice_bytes * (size_t)t.config.experts != v.bytes)
        throw std::runtime_error(name + " cannot be split by expert");
    if (force_f16) {
        uint16_t* f16 = expert_f16_dequant36(t, name);
        const uint64_t nel = tensor_elements36(ti);
        v.converted = true;
        v.converted_alloc = f16;
        v.host = reinterpret_cast<const uint8_t*>(f16);
        v.type = GGML_TYPE_F16;
        v.bytes = (size_t)nel * 2;
        v.slice_bytes = v.bytes / (size_t)t.config.experts;
        v.b = vk.create_device_buffer(v.bytes);
        vk.upload_buffer(v.b, f16, v.bytes);
        return v;
    }
    if (layer.expert_file.handle) {
        int t_idx = 0;
        if (name.find("ffn_gate_exps") != std::string::npos) t_idx = 1;
        else if (name.find("ffn_up_exps") != std::string::npos) t_idx = 2;
        const uint64_t relative = layer.expert_tensor_off[t_idx];
        v.b = vk.descriptor_view(layer.expert_file, relative, v.bytes);
        v.base_byte = (int)(relative - v.b.descriptorOffset);
    }
    return v;
}

static void destroy_dt36(DeviceTensor36& t) {
    vk.destroy_buffer(t.b);
    if (t.host_alloc) { free(t.host_alloc); t.host_alloc = nullptr; }
}

// ----------------------------------------------------------------------------
// Expert Placement & Projection-Weighted Multi-GPU Split

struct ExpertWindow36 {
    uint8_t* first = nullptr; uint8_t* last = nullptr;
    size_t bytes = 0; uint32_t shard = 0; uint64_t base = 0;
    uint8_t* tensor_first[3] = {nullptr, nullptr, nullptr};
    size_t tensor_bytes[3] = {0, 0, 0};
    uint32_t tensor_shard[3] = {0, 0, 0};
    size_t slot_off[3] = {0, 0, 0};
    size_t compact_bytes = 0;
    bool sparse = false;
    bool unsupported = false;
};

static ExpertWindow36 expert_window36(Transformer36& t, int l, uint64_t importAlign) {
    std::string b = "blk." + std::to_string(l) + ".";
    const TensorInfo36* infos[3] = {
        &tensor36(t, b + "ffn_down_exps.weight"),
        &tensor36(t, b + "ffn_gate_exps.weight"),
        &tensor36(t, b + "ffn_up_exps.weight")
    };
    const uint32_t shard = infos[0]->shard;
    bool cross_shard = false;
    for (const TensorInfo36* ti : infos) if (ti->shard != shard) cross_shard = true;
    uintptr_t first = UINTPTR_MAX, last = 0;
    ExpertWindow36 w;
    for (int i = 0; i < 3; ++i) {
        const TensorInfo36* ti = infos[i];
        const uint32_t tsh = ti->shard;
        const uintptr_t map_begin = reinterpret_cast<uintptr_t>(t.mappings[tsh]);
        const uintptr_t map_end = map_begin + t.mapping_sizes[tsh];
        const uintptr_t begin = map_begin + t.shard_data_offsets[tsh] + ti->offset;
        const uintptr_t end = begin + tensor_bytes36(*ti);
        if (begin < map_begin || end > map_end)
            throw std::runtime_error("layer " + std::to_string(l) + " expert tensor outside mmap");
        if (!cross_shard) { first = std::min(first, begin); last = std::max(last, end); }
        w.tensor_first[i] = reinterpret_cast<uint8_t*>(begin);
        w.tensor_bytes[i] = (size_t)(end - begin);
        w.tensor_shard[i] = tsh;
        if (!expert_kernel_type_ok36(ti->type)) w.unsupported = true;
    }
    w.slot_off[0] = 0;
    w.slot_off[1] = (w.tensor_bytes[0] + 4095) & ~(size_t)4095;
    w.slot_off[2] = (w.slot_off[1] + w.tensor_bytes[1] + 4095) & ~(size_t)4095;
    w.compact_bytes = (w.slot_off[2] + w.tensor_bytes[2] + importAlign - 1) / importAlign * importAlign;
    if (w.compact_bytes == 0) w.compact_bytes = (size_t)importAlign;

    if (cross_shard) {
        w.sparse = true;
        w.shard = shard;
        w.bytes = w.compact_bytes;
        return w;
    }
    const uintptr_t map_begin = reinterpret_cast<uintptr_t>(t.mappings[shard]);
    const uintptr_t map_end = map_begin + t.mapping_sizes[shard];
    if (importAlign > 1) {
        first -= first % importAlign;
        last = ((last + importAlign - 1) / importAlign) * importAlign;
    }
    if (first < map_begin || last > map_end)
        throw std::runtime_error("aligned expert window outside mmap");
    w.first = reinterpret_cast<uint8_t*>(first);
    w.last  = reinterpret_cast<uint8_t*>(last);
    w.bytes = (size_t)(last - first);
    w.shard = shard;
    w.base  = (uint64_t)(first - map_begin);
    w.sparse = w.bytes > w.tensor_bytes[0] + w.tensor_bytes[1] + w.tensor_bytes[2] + (8ull << 20);
    return w;
}

static void place_expert_layers36(Transformer36& t) {
    auto& c = t.config;
    std::string mode = c.expert_mode;
    if (mode.empty()) { if (const char* env = getenv("QWEN36_EXPERT_MODE")) mode = env; }
    if (mode.empty()) mode = "auto";
    if (mode != "auto" && mode != "vram" && mode != "direct" && mode != "staged")
        throw std::runtime_error("unknown expert mode \"" + mode + "\"");

    std::vector<ExpertWindow36> windows((size_t)c.layers);
    for (int l = 0; l < c.layers; l++) {
        try { windows[l] = expert_window36(t, l, 1); }
        catch (const std::exception& e) {
            fprintf(stderr, "Layer %d experts cannot form one window (%s); staged.\n", l + 1, e.what());
            windows[l].bytes = 0;
        }
        if (windows[l].unsupported) windows[l].bytes = 0;
    }

    int nVram = 0, nHost = 0, nGtt = 0, nStaged = 0, nConv = 0;
    double hostCopySec = 0, hostImportSec = 0;

    for (size_t si = 0; si < t.shards.size(); si++) {
        auto& shd = *t.shards[si];
        switch_device36(si);
        const uint64_t importAlign = std::max<uint64_t>(
            vk.externalHostProperties.minImportedHostPointerAlignment, 2ull * 1024 * 1024);
        int attn_layers = 0, rec_layers = 0;
        for (int l = shd.layer_begin; l < shd.layer_end; l++)
            if (!t.weights.layer[l].recurrent) ++attn_layers; else ++rec_layers;
        VkDeviceSize stateReserve =
            (VkDeviceSize)2 * attn_layers * (VkDeviceSize)c.seq * 72 * 4 +
            (VkDeviceSize)rec_layers * 3 * 8192 * 4 +
            (VkDeviceSize)rec_layers * 32 * 128 * 128 * 4 +
            (VkDeviceSize)c.vocab * 4 + 192ull * 1024 * 1024;
        if (t.mtp.enabled && (int)si == t.mtp.shard) {
            stateReserve += (VkDeviceSize)2 * (VkDeviceSize)c.seq * 72 * 4 +
                            (VkDeviceSize)rec_layers * 3 * 8192 * 4 +
                            (VkDeviceSize)rec_layers * 32 * 128 * 128 * 4 +
                            16ull * 1024 * 1024;
        }
        VkDeviceSize freeVram = vk.free_device_local_estimate();
        if (mode == "auto")
            fprintf(stderr, "[GPU %d] expert auto-placement: %.2f GiB free VRAM.\n",
                    shd.device_index, double(freeVram) / (1024.0 * 1024.0 * 1024.0));

        size_t stagingMax = 0;
        for (int l = shd.layer_begin; l < shd.layer_end; l++)
            if (windows[l].bytes)
                stagingMax = std::max(stagingMax, windows[l].sparse ? windows[l].compact_bytes : windows[l].bytes);

        bool fileImportOk = true;
        const bool forceUserptr = getenv("QWEN_VK_USE_USERPTR") && atoi(getenv("QWEN_VK_USE_USERPTR")) != 0;
        bool gttAllocOk = !forceUserptr;
        uint64_t gttBudget = UINT64_MAX;
        if (const char* env_mb = getenv("QWEN_VK_GTT_BUDGET_MB")) {
            gttBudget = (uint64_t)std::max(0, atoi(env_mb)) * 1024ull * 1024ull;
        } else {
#if !defined(_WIN32)
            uint64_t gttTotal = 0;
            for (int cid = 0; cid < 8; ++cid) {
                char path[96];
                snprintf(path, sizeof(path), "/sys/class/drm/card%d/device/mem_info_gtt_total", cid);
                if (FILE* f = fopen(path, "r")) {
                    unsigned long long val = 0;
                    if (fscanf(f, "%llu", &val) == 1 && val > 0)
                        gttTotal = (gttTotal == 0) ? (uint64_t)val : std::min(gttTotal, (uint64_t)val);
                    fclose(f);
                }
            }
            if (gttTotal > 0) {
                const uint64_t pct85 = (gttTotal * 85ull) / 100ull;
                const uint64_t reserve = 1536ull * 1024ull * 1024ull;
                gttBudget = (gttTotal > reserve) ? std::min(pct85, gttTotal - reserve) : pct85;
            }
#endif
        }
        VkDeviceSize cacheReserve = 0;
        if (mode == "auto") {
            if (const char* ce = getenv("QWEN36_EXPERT_CACHE_MB")) {
                long mb = atol(ce);
                if (mb > 0) {
                    // Multi-bank pool splits >1950 MiB tiers automatically
                    mb = std::min<long>(mb, 7000);
                    cacheReserve = (VkDeviceSize)mb * 1024ull * 1024ull;
                }
            } else if (t.shards.size() == 1 && !vk.isPolaris &&
                       vk.device_local_total() > 0 &&
                       vk.device_local_total() <= (10ull * 1024 * 1024 * 1024)) {
                uint64_t totalExpBytes = 0;
                for (int l = shd.layer_begin; l < shd.layer_end; ++l)
                    totalExpBytes += windows[l].sparse ? windows[l].compact_bytes : windows[l].bytes;
                if (freeVram > stateReserve && totalExpBytes > (freeVram - stateReserve)) {
                    const VkDeviceSize avail = freeVram - stateReserve;
                    const VkDeviceSize targetMb = (t.mtp.enabled && (int)si == t.mtp.shard) ? 1372ull : 1500ull;
                    const VkDeviceSize target = (avail >= 4200ull * 1024 * 1024)
                        ? (targetMb * 1024 * 1024) : (avail / 3);
                    cacheReserve = std::min<VkDeviceSize>(target, 2000ull * 1024 * 1024);
                }
            }
        }
        std::vector<int> layerOrder;
        layerOrder.reserve((size_t)(shd.layer_end - shd.layer_begin));
        for (int l = shd.layer_begin; l < shd.layer_end; ++l) layerOrder.push_back(l);
        if (cacheReserve > 0) {
            std::stable_sort(layerOrder.begin(), layerOrder.end(), [&](int a, int b) {
                const size_t ba = windows[a].sparse ? windows[a].compact_bytes : windows[a].bytes;
                const size_t bb = windows[b].sparse ? windows[b].compact_bytes : windows[b].bytes;
                return ba > bb;
            });
        }
        uint64_t hostBytesUsed = 0;
        VulkanBuffer vramStaging;
        if (mode != "staged") {
            for (int l : layerOrder) {
                auto& w = t.weights.layer[l];
                if (windows[l].bytes == 0) { w.expert_source = 0; continue; }
                const bool sparse = windows[l].sparse;
                const size_t layerBytes = sparse ? windows[l].compact_bytes : windows[l].bytes;
                const VkDeviceSize vramReserve = stateReserve + cacheReserve;
                const bool vramFits = freeVram > vramReserve && layerBytes <= (freeVram - vramReserve);

                if ((mode == "vram" || mode == "auto") && vramFits) {
                    if (!vramStaging.handle) vramStaging = vk.create_host_buffer((VkDeviceSize)stagingMax);
                    try {
                        uint8_t* staging = reinterpret_cast<uint8_t*>(vramStaging.mapped);
                        if (sparse) {
                            for (int i = 0; i < 3; ++i)
                                memcpy(staging + windows[l].slot_off[i], windows[l].tensor_first[i], windows[l].tensor_bytes[i]);
                        } else {
                            memcpy(staging, windows[l].first, windows[l].bytes);
                        }
                        w.expert_file = vk.create_device_buffer((VkDeviceSize)layerBytes);
                        vk.upload_staging_buffer(w.expert_file, vramStaging, (VkDeviceSize)layerBytes);
                        for (int i = 0; i < 3; ++i) {
                            w.expert_tensor_off[i] = sparse ? windows[l].slot_off[i]
                                                            : (uint64_t)(windows[l].tensor_first[i] - windows[l].first);
                            const uint32_t tsh = windows[l].tensor_shard[i];
                            const uint64_t foff = (uint64_t)(windows[l].tensor_first[i] - t.mappings[tsh]);
                            drop_gguf_cache36(t, tsh, foff, windows[l].tensor_bytes[i]);
                        }
                        w.expert_file_base = windows[l].base;
                        w.expert_source = 2;
                        freeVram -= layerBytes;
                        ++nVram;
                        continue;
                    } catch (const std::exception& e) {
                        fprintf(stderr, "Expert VRAM upload failed at layer %d (%s); falling back.\n", l + 1, e.what());
                        vk.destroy_buffer(w.expert_file);
                        freeVram = vk.free_device_local_estimate();
                    }
                }
                if (mode == "vram") continue;

                const bool noHostEnv = (getenv("QWEN_VK_NO_HOST_EXPERTS") && atoi(getenv("QWEN_VK_NO_HOST_EXPERTS")) != 0);
                const bool hostTierAllowed = !noHostEnv && (!vk.isPolaris || getenv("QWEN_VK_FORCE_HOST_EXPERTS") != nullptr);
                const bool gttFits = (mode == "direct") || (hostBytesUsed + (uint64_t)layerBytes <= gttBudget);
                if ((gttAllocOk || vk.externalHostSupported) && hostTierAllowed && gttFits && (mode == "direct" || mode == "auto")) {
                    ExpertWindow36 aw = expert_window36(t, l, importAlign);
                    bool imported = false;
                    bool usedGtt = false;
                    if (gttAllocOk) {
                        try {
                            auto i0 = std::chrono::steady_clock::now();
                            VulkanBuffer gtt = vk.create_gtt_buffer((VkDeviceSize)aw.compact_bytes);
                            hostImportSec += std::chrono::duration<double>(std::chrono::steady_clock::now() - i0).count();
                            uint8_t* dst = reinterpret_cast<uint8_t*>(gtt.mapped);
                            auto c0 = std::chrono::steady_clock::now();
                            for (int i = 0; i < 3; ++i) {
                                madvise(aw.tensor_first[i], aw.tensor_bytes[i], MADV_WILLNEED);
                                memcpy(dst + aw.slot_off[i], aw.tensor_first[i], aw.tensor_bytes[i]);
                                const uint32_t tsh = aw.tensor_shard[i];
                                const uint64_t foff = (uint64_t)(aw.tensor_first[i] - t.mappings[tsh]);
                                drop_gguf_cache36(t, tsh, foff, aw.tensor_bytes[i]);
                            }
                            hostCopySec += std::chrono::duration<double>(std::chrono::steady_clock::now() - c0).count();
                            if (!(getenv("QWEN36_CPU_MISS") && atoi(getenv("QWEN36_CPU_MISS")) != 0)) {
                                vkUnmapMemory(vk.device, gtt.memory);
                                gtt.mapped = nullptr;
                            }
                            w.expert_file = gtt;
                            for (int i = 0; i < 3; ++i) w.expert_tensor_off[i] = aw.slot_off[i];
                            hostBytesUsed += (uint64_t)aw.compact_bytes;
                            imported = true;
                            usedGtt = true;
                            ++nGtt;
                        } catch (const std::exception& e) {
                            fprintf(stderr, "Native GTT full at layer %d (%s); falling back to userptr.\n", l + 1, e.what());
                            gttAllocOk = false;
                        }
                    }
                    if (!imported && vk.externalHostSupported && fileImportOk && !aw.sparse) {
                        try {
                            w.expert_file = vk.create_external_host_buffer(aw.first, (VkDeviceSize)aw.bytes, "expert file", true);
                            for (int i = 0; i < 3; ++i)
                                w.expert_tensor_off[i] = (uint64_t)(aw.tensor_first[i] - aw.first);
                            hostBytesUsed += (uint64_t)aw.bytes;
                            imported = true;
                        } catch (const std::exception&) {
                            fileImportOk = false;
                        }
                    }
                    if (!imported && vk.externalHostSupported) {
                        void* allocation = nullptr;
                        if (posix_memalign(&allocation, (size_t)importAlign, aw.compact_bytes) == 0 && allocation) {
                            madvise(allocation, aw.compact_bytes, MADV_HUGEPAGE);
                            uint8_t* dst = reinterpret_cast<uint8_t*>(allocation);
                            auto c0 = std::chrono::steady_clock::now();
                            for (int i = 0; i < 3; ++i) {
                                madvise(aw.tensor_first[i], aw.tensor_bytes[i], MADV_WILLNEED);
                                memcpy(dst + aw.slot_off[i], aw.tensor_first[i], aw.tensor_bytes[i]);
                                const uint32_t tsh = aw.tensor_shard[i];
                                const uint64_t foff = (uint64_t)(aw.tensor_first[i] - t.mappings[tsh]);
                                drop_gguf_cache36(t, tsh, foff, aw.tensor_bytes[i]);
                            }
                            hostCopySec += std::chrono::duration<double>(std::chrono::steady_clock::now() - c0).count();
                            try {
                                auto i0 = std::chrono::steady_clock::now();
                                w.expert_file = vk.create_external_host_buffer(allocation, (VkDeviceSize)aw.compact_bytes, "expert pin");
                                hostImportSec += std::chrono::duration<double>(std::chrono::steady_clock::now() - i0).count();
                                w.expert_host_allocation = allocation;
                                w.expert_host_allocation_size = aw.compact_bytes;
                                for (int i = 0; i < 3; ++i) w.expert_tensor_off[i] = aw.slot_off[i];
                                hostBytesUsed += (uint64_t)aw.compact_bytes;
                                imported = true;
                            } catch (const std::exception&) {
                                free(allocation);
                            }
                        }
                    }
                    if (imported) {
                        w.expert_file_base = (usedGtt || aw.sparse) ? 0 : aw.base;
                        w.expert_source = 1;
                        ++nHost;
                        continue;
                    }
                }
                w.expert_source = 0;
            }
        }
        if (vramStaging.handle) vk.destroy_buffer(vramStaging);
        if (cacheReserve > 0) {
            auto a256 = [](size_t x) { return (x + 255u) & ~size_t(255u); };
            std::vector<int> hostLayers;
            std::vector<size_t> layerExpBytes;
            size_t minExp = SIZE_MAX, maxExp = 0;
            for (int l = shd.layer_begin; l < shd.layer_end; ++l) {
                const auto& w = t.weights.layer[(size_t)l];
                if (w.expert_converted || w.expert_source != 1 || windows[l].bytes == 0) continue;
                size_t sb = 0;
                for (int i = 0; i < 3; ++i)
                    sb += a256(windows[l].tensor_bytes[i] / (size_t)c.experts);
                hostLayers.push_back(l);
                layerExpBytes.push_back(sb);
                minExp = std::min(minExp, sb);
                maxExp = std::max(maxExp, sb);
            }
            if (!hostLayers.empty() && maxExp > 0) {
                const bool twoTier = (maxExp > minExp + (maxExp / 16));
                const size_t midExp = minExp + (minExp / 12);
                const int nTiers = twoTier ? 2 : 1;
                size_t tMaxSlice[2][3] = {{0, 0, 0}, {0, 0, 0}};
                int tCount[2] = {0, 0};
                for (size_t idx = 0; idx < hostLayers.size(); ++idx) {
                    const int l = hostLayers[idx];
                    const int ti = (twoTier && layerExpBytes[idx] > midExp) ? 1 : 0;
                    t.weights.layer[(size_t)l].cache_tier = ti;
                    ++tCount[ti];
                    for (int i = 0; i < 3; ++i)
                        tMaxSlice[ti][i] = std::max(tMaxSlice[ti][i], windows[l].tensor_bytes[i] / (size_t)c.experts);
                }
                size_t tOff[2][3] = {{0, 0, 0}, {0, 0, 0}};
                size_t tSlotBytes[2] = {0, 0};
                for (int ti = 0; ti < nTiers; ++ti) {
                    tOff[ti][0] = 0;
                    tOff[ti][1] = a256(tMaxSlice[ti][0]);
                    tOff[ti][2] = tOff[ti][1] + a256(tMaxSlice[ti][1]);
                    tSlotBytes[ti] = tOff[ti][2] + a256(tMaxSlice[ti][2]);
                }
                const VkDeviceSize curFree = vk.free_device_local_estimate();
                long headroomMb = 192;
                if (const char* he = getenv("QWEN36_POOL_HEADROOM_MB")) headroomMb = std::max(16l, atol(he));
                const VkDeviceSize dropBytes = (192 > headroomMb)
                    ? (VkDeviceSize)(192 - headroomMb) * 1024ull * 1024ull : 0;
                const VkDeviceSize poolReserve = (stateReserve > dropBytes) ? (stateReserve - dropBytes) : stateReserve;
                VkDeviceSize budget = (curFree > poolReserve) ? (curFree - poolReserve) : 0;
                const uint64_t kMaxBankBytes = 1950ull * 1024ull * 1024ull;
                size_t tSlots[4] = {0, 0, 0, 0};
                size_t bSlotBytes[4] = {tSlotBytes[0], tSlotBytes[1], 0, 0};
                size_t bOff[4][3] = {{tOff[0][0], tOff[0][1], tOff[0][2]},
                                     {tOff[1][0], tOff[1][1], tOff[1][2]},
                                     {0, 0, 0}, {0, 0, 0}};
                int bCount[4] = {tCount[0], tCount[1], 0, 0};
                if (nTiers == 1) {
                    tSlots[0] = (size_t)(budget / (VkDeviceSize)tSlotBytes[0]);
                } else {
                    const uint64_t denom = (uint64_t)tCount[0] * (uint64_t)tSlotBytes[0]
                                         + (uint64_t)tCount[1] * (uint64_t)tSlotBytes[1];
                    const uint64_t b0 = (denom > 0)
                        ? (uint64_t)(((__uint128_t)budget * (uint64_t)tCount[0] * (uint64_t)tSlotBytes[0]) / denom)
                        : (uint64_t)(budget / 2);
                    tSlots[0] = (size_t)(b0 / (uint64_t)tSlotBytes[0]);
                    const uint64_t used0 = (uint64_t)a256(tSlots[0] * tSlotBytes[0]);
                    tSlots[1] = (budget > used0) ? (size_t)((budget - used0) / (uint64_t)tSlotBytes[1]) : 0;
                    const uint64_t rem = (budget > used0 + (uint64_t)tSlots[1] * (uint64_t)tSlotBytes[1])
                        ? (budget - used0 - (uint64_t)tSlots[1] * (uint64_t)tSlotBytes[1]) : 0;
                    tSlots[0] += (size_t)(rem / (uint64_t)tSlotBytes[0]);
                }
                // Split any tier > 1950 MiB into 2 banks so signed int shader offsets stay < 2 GiB
                int nBanks = nTiers;
                for (int ti = 0; ti < nTiers && nBanks < 4; ++ti) {
                    if ((uint64_t)tSlots[ti] * (uint64_t)bSlotBytes[ti] > kMaxBankBytes && bCount[ti] >= 2) {
                        const int nb = nBanks++;
                        const size_t sA = tSlots[ti] / 2;
                        const size_t sB = tSlots[ti] - sA;
                        tSlots[ti] = sA; tSlots[nb] = sB;
                        bSlotBytes[nb] = bSlotBytes[ti];
                        for (int i = 0; i < 3; ++i) bOff[nb][i] = bOff[ti][i];
                        int seen = 0, half = bCount[ti] / 2;
                        bCount[ti] = 0; bCount[nb] = 0;
                        for (int l = shd.layer_begin; l < shd.layer_end; ++l) {
                            auto& wl = t.weights.layer[(size_t)l];
                            if (wl.expert_source != 1 || wl.cache_tier != ti) continue;
                            if (seen++ >= half) { wl.cache_tier = nb; ++bCount[nb]; }
                            else { ++bCount[ti]; }
                        }
                    }
                }
                for (int bi = 0; bi < nBanks; ++bi) {
                    const size_t maxS = (size_t)(kMaxBankBytes / (uint64_t)bSlotBytes[bi]);
                    if (tSlots[bi] > maxS) tSlots[bi] = maxS;
                }
                for (int attempt = 0; attempt < 3; ++attempt) {
                    size_t sumSlots = 0;
                    for (int bi = 0; bi < nBanks; ++bi) sumSlots += tSlots[bi];
                    if (sumSlots == 0) break;
                    VkDeviceSize totalBytes = 0;
                    bool ok = true;
                    for (int bi = 0; bi < nBanks; ++bi) {
                        const VkDeviceSize bankBytes = (VkDeviceSize)((uint64_t)tSlots[bi] * (uint64_t)bSlotBytes[bi]);
                        if (bankBytes == 0) continue;
                        try {
                            shd.cache_tiers[bi].pool = vk.create_device_buffer(bankBytes);
                            totalBytes += bankBytes;
                        } catch (const std::exception& e) {
                            fprintf(stderr, "[GPU %d] expert VRAM pool bank %d (%zu slots) failed (%s); shrinking.\n",
                                    shd.device_index, bi, tSlots[bi], e.what());
                            for (int k = 0; k < bi; ++k) { vk.destroy_buffer(shd.cache_tiers[k].pool); }
                            for (int k = 0; k < nBanks; ++k) tSlots[k] = (tSlots[k] * 8) / 10;
                            ok = false;
                            break;
                        }
                    }
                    if (!ok) continue;
                    shd.cache_tier_count = nBanks;
                    shd.cache_pool_bytes = (size_t)totalBytes;
                    shd.cache_slots = sumSlots;
                    for (int bi = 0; bi < nBanks; ++bi) {
                        auto& ct = shd.cache_tiers[bi];
                        ct.base_byte = 0;
                        ct.slot_bytes = bSlotBytes[bi];
                        ct.slots = tSlots[bi];
                        ct.used = 0;
                        ct.layer_count = bCount[bi];
                        for (int i = 0; i < 3; ++i) ct.off[i] = bOff[bi][i];
                    }
                    for (int i = 0; i < 3; ++i) shd.cache_off[i] = bOff[0][i];
                    shd.cache_slot_bytes = bSlotBytes[0];
                    fprintf(stderr, "[GPU %d] expert VRAM pool: %.1f MiB (%zu slots across %d bank(s):",
                            shd.device_index, double(totalBytes) / (1024.0 * 1024.0), shd.cache_slots, nBanks);
                    for (int bi = 0; bi < nBanks; ++bi)
                        fprintf(stderr, "%s B%d %zu@%.2f MiB/%dL", bi ? " +" : "", bi,
                                tSlots[bi], double(bSlotBytes[bi]) / (1024.0 * 1024.0), bCount[bi]);
                    fprintf(stderr, ").\n");
                    break;
                }
            }
        }
    }

    for (int l = 0; l < c.layers; l++) {
        if (t.weights.layer[l].expert_source != 0) continue;
        if (t.weights.layer[l].expert_converted) ++nConv;
        else ++nStaged;
    }
    if (nVram) fprintf(stderr, "Experts: %d layer(s) in VRAM.\n", nVram);
    if (nConv) fprintf(stderr, "Experts: %d layer(s) FP16-converted (resident).\n", nConv);
    if (nHost) fprintf(stderr, "Experts: %d layer(s) host-resident (%d native-GTT, %d userptr; copy %.1fs, alloc/import %.1fs).\n",
                       nHost, nGtt, nHost - nGtt, hostCopySec, hostImportSec);
    if (nStaged) {
        fprintf(stderr, "WARNING: %d layer(s) staged over PCIe per token.\n", nStaged);
        if (getenv("QWEN36_NO_STAGED"))
            throw std::runtime_error("QWEN36_NO_STAGED is set: refusing staged expert DMA");
    }

    for (size_t si = 0; si < t.shards.size(); si++) {
        switch_device36(si);
        for (int l = t.shards[si]->layer_begin; l < t.shards[si]->layer_end; l++) {
            auto& w = t.weights.layer[l];
            if (w.expert_converted || !w.expert_file.handle) continue;
            std::string b = "blk." + std::to_string(l) + ".";
            w.exp_gate = expert_view36(t, b + "ffn_gate_exps.weight", w);
            w.exp_up   = expert_view36(t, b + "ffn_up_exps.weight", w);
            w.exp_down = expert_view36(t, b + "ffn_down_exps.weight", w);
        }
    }
    if (t.mtp.enabled) {
        switch_device36((size_t)t.mtp.shard);
        auto& mw = t.mtp.layer;
        const int ml = t.mtp.layer_idx;
        const uint64_t importAlign = std::max<uint64_t>(
            vk.externalHostProperties.minImportedHostPointerAlignment, 2ull * 1024 * 1024);
        ExpertWindow36 aw = expert_window36(t, ml, importAlign);
        const char* me = getenv("QWEN36_MTP_EXPERT_MODE");
        const bool wantVram = me && strcmp(me, "vram") == 0;
        const bool forceUserptr = getenv("QWEN_VK_USE_USERPTR") && atoi(getenv("QWEN_VK_USE_USERPTR")) != 0;
        const char* where = "none";
        if (wantVram) {
            try {
                VulkanBuffer stg = vk.create_host_buffer((VkDeviceSize)aw.compact_bytes);
                uint8_t* dst = reinterpret_cast<uint8_t*>(stg.mapped);
                for (int i = 0; i < 3; ++i) {
                    memcpy(dst + aw.slot_off[i], aw.tensor_first[i], aw.tensor_bytes[i]);
                    const uint32_t tsh = aw.tensor_shard[i];
                    drop_gguf_cache36(t, tsh, (uint64_t)(aw.tensor_first[i] - t.mappings[tsh]), aw.tensor_bytes[i]);
                }
                mw.expert_file = vk.create_device_buffer((VkDeviceSize)aw.compact_bytes);
                vk.upload_staging_buffer(mw.expert_file, stg, (VkDeviceSize)aw.compact_bytes);
                vk.destroy_buffer(stg);
                for (int i = 0; i < 3; ++i) mw.expert_tensor_off[i] = aw.slot_off[i];
                mw.expert_source = 2;
                where = "VRAM";
            } catch (const std::exception& e) {
                fprintf(stderr, "[MTP] VRAM expert placement failed (%s); falling back to GTT.\n", e.what());
                vk.destroy_buffer(mw.expert_file);
            }
        }
        if (!mw.expert_file.handle && !forceUserptr) {
            try {
                VulkanBuffer gtt = vk.create_gtt_buffer((VkDeviceSize)aw.compact_bytes);
                uint8_t* dst = reinterpret_cast<uint8_t*>(gtt.mapped);
                for (int i = 0; i < 3; ++i) {
                    madvise(aw.tensor_first[i], aw.tensor_bytes[i], MADV_WILLNEED);
                    memcpy(dst + aw.slot_off[i], aw.tensor_first[i], aw.tensor_bytes[i]);
                    const uint32_t tsh = aw.tensor_shard[i];
                    drop_gguf_cache36(t, tsh, (uint64_t)(aw.tensor_first[i] - t.mappings[tsh]), aw.tensor_bytes[i]);
                }
                vkUnmapMemory(vk.device, gtt.memory);
                gtt.mapped = nullptr;
                mw.expert_file = gtt;
                for (int i = 0; i < 3; ++i) mw.expert_tensor_off[i] = aw.slot_off[i];
                mw.expert_source = 1;
                where = "native-GTT";
            } catch (const std::exception& e) {
                fprintf(stderr, "[MTP] native-GTT expert alloc failed (%s); trying userptr.\n", e.what());
            }
        }
        if (!mw.expert_file.handle && vk.externalHostSupported) {
            void* allocation = nullptr;
            if (posix_memalign(&allocation, (size_t)importAlign, aw.compact_bytes) == 0 && allocation) {
                madvise(allocation, aw.compact_bytes, MADV_HUGEPAGE);
                uint8_t* dst = reinterpret_cast<uint8_t*>(allocation);
                for (int i = 0; i < 3; ++i) {
                    madvise(aw.tensor_first[i], aw.tensor_bytes[i], MADV_WILLNEED);
                    memcpy(dst + aw.slot_off[i], aw.tensor_first[i], aw.tensor_bytes[i]);
                    const uint32_t tsh = aw.tensor_shard[i];
                    drop_gguf_cache36(t, tsh, (uint64_t)(aw.tensor_first[i] - t.mappings[tsh]), aw.tensor_bytes[i]);
                }
                try {
                    mw.expert_file = vk.create_external_host_buffer(allocation, (VkDeviceSize)aw.compact_bytes, "mtp expert pin");
                    mw.expert_host_allocation = allocation;
                    mw.expert_host_allocation_size = aw.compact_bytes;
                    for (int i = 0; i < 3; ++i) mw.expert_tensor_off[i] = aw.slot_off[i];
                    mw.expert_source = 1;
                    where = "userptr";
                } catch (...) {
                    free(allocation);
                }
            }
        }
        if (!mw.expert_file.handle)
            throw std::runtime_error("[MTP] failed to place MTP expert weights in VRAM/GTT/userptr");
        const std::string mb = "blk." + std::to_string(ml) + ".";
        mw.exp_gate = expert_view36(t, mb + "ffn_gate_exps.weight", mw);
        mw.exp_up   = expert_view36(t, mb + "ffn_up_exps.weight", mw);
        mw.exp_down = expert_view36(t, mb + "ffn_down_exps.weight", mw);
        fprintf(stderr, "[MTP] blk.%d experts: %.1f MiB (%s, %s)\n",
                ml, double(aw.compact_bytes) / (1024.0 * 1024.0), where, ggml_type_name36(mw.exp_gate.type));
    }
}

static bool parse_split_suffix36(const std::string& path, int& idx, int& count) {
    const size_t len = path.size();
    if (len < 20 || path.compare(len - 5, 5, ".gguf") != 0) return false;
    const size_t s = len - 20;
    if (path[s] != '-' || path.compare(s + 6, 4, "-of-") != 0) return false;
    for (int i = 0; i < 5; i++)
        if (!isdigit((unsigned char)path[s + 1 + i]) || !isdigit((unsigned char)path[s + 10 + i])) return false;
    idx = atoi(path.substr(s + 1, 5).c_str());
    count = atoi(path.substr(s + 10, 5).c_str());
    return idx >= 1 && count >= idx;
}
static std::string make_split_path36(const std::string& path, int idx, int count) {
    char suffix[32];
    snprintf(suffix, sizeof(suffix), "-%05d-of-%05d.gguf", idx, count);
    return path.substr(0, path.size() - 20) + suffix;
}
static std::vector<int> parse_csv_ints36(const std::string& s, const char* label) {
    std::vector<int> v; std::stringstream ss(s); std::string x;
    while (std::getline(ss, x, ',')) {
        if (x.empty()) throw std::runtime_error(std::string("empty value in ") + label);
        char* end = nullptr; long parsed = strtol(x.c_str(), &end, 10);
        if (!end || *end != '\0') throw std::runtime_error(std::string(label) + " must be comma-separated ints");
        v.push_back((int)parsed);
    }
    if (v.empty()) throw std::runtime_error(std::string(label) + " cannot be empty");
    return v;
}
static std::vector<int> default_split36(int layers, int n) {
    if (n <= 0 || n > layers) throw std::runtime_error("invalid GPU count for layer split");
    std::vector<int> a((size_t)n, layers / n);
    for (int i = 0; i < layers % n; i++) a[(size_t)i]++;
    return a;
}

static uint64_t projected_static_bytes36(const Transformer36& t, const std::string& name) {
    const auto it = t.tensors.find(name);
    if (it == t.tensors.end()) return 0;
    const TensorInfo36& ti = it->second;
    const bool f32_vector = name.find("ffn_gate_inp") != std::string::npos ||
                            name.find("norm")         != std::string::npos ||
                            name.find("conv1d")       != std::string::npos ||
                            name.find("ssm_dt")       != std::string::npos ||
                            name.find("ssm_a")        != std::string::npos;
    uint64_t nel = 0;
    try { nel = tensor_elements36(ti); } catch (...) { return 0; }
    if (f32_vector) return nel * 4;
    if (ti.type != GGML_TYPE_F32 && ti.type != GGML_TYPE_F16 && ti.type != GGML_TYPE_BF16 &&
        t.config.quant_static && is_quant_mv_supported36(ti.type))
        return tensor_bytes36(ti);
    return nel * 2;
}

struct ProjectedLayer36 { uint64_t expert = 0, stat = 0, state = 0; };

static ProjectedLayer36 project_layer36(const Transformer36& t, int l) {
    const Config36& c = t.config;
    const std::string b = "blk." + std::to_string(l) + ".";
    ProjectedLayer36 p;
    const char* routed[3] = {"ffn_down_exps.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight"};
    bool converted = false;
    for (int i = 0; i < 3; i++) {
        auto it = t.tensors.find(b + routed[i]);
        if (it != t.tensors.end() && !expert_kernel_type_ok36(it->second.type)) converted = true;
    }
    for (int i = 0; i < 3; i++) {
        auto it = t.tensors.find(b + routed[i]);
        if (it == t.tensors.end()) continue;
        try { p.expert += converted ? tensor_elements36(it->second) * 2 : tensor_bytes36(it->second); } catch (...) {}
    }
    p.expert += p.expert / 64;
    for (const auto& kv : t.tensors) {
        if (kv.first.compare(0, b.size(), b) != 0) continue;
        bool isRouted = false;
        for (int i = 0; i < 3; i++) if (kv.first == b + routed[i]) isRouted = true;
        if (!isRouted) p.stat += projected_static_bytes36(t, kv.first);
    }
    p.state = (((l + 1) % c.full_interval) != 0)
        ? (3ull * 8192 * 4 + 32ull * 128 * 128 * 4)
        : (2ull * (uint64_t)c.seq * 72 * 4);
    return p;
}

static std::vector<int> vram_weighted_split36(const Transformer36& t) {
    const Config36& c = t.config;
    const int layers = c.layers;
    const size_t n = g_devices36.size();
    if (n == 0) throw std::runtime_error("no Vulkan device selected");
    if (n > (size_t)layers || getenv("QWEN36_EVEN_SPLIT")) return default_split36(layers, (int)n);
    const double GiB = 1024.0 * 1024.0 * 1024.0;
    std::vector<ProjectedLayer36> proj((size_t)layers);
    for (int l = 0; l < layers; l++) proj[(size_t)l] = project_layer36(t, l);

    const uint64_t misc = (96ull << 20) + (16ull << 20);
    const uint64_t embdBytes = projected_static_bytes36(t, "token_embd.weight");
    const uint64_t headBytes = projected_static_bytes36(t, "output.weight")
                             + projected_static_bytes36(t, "output_hc_norm.weight")
                             + projected_static_bytes36(t, "output_hc_down.weight")
                             + projected_static_bytes36(t, "output_hc_up.weight");
    std::vector<uint64_t> fixed(n, misc), cap(n, 0), freeArr(n, 0);
    bool usable = false;
    for (size_t i = 0; i < n; i++) {
        VulkanCompute* dev = g_devices36[i].get();
        const bool hostStatic = (c.gpu_layers == 0 && dev->externalHostSupported);
        const bool embdHosted = hostStatic || (i == 0 && getenv("QWEN36_HOST_EMBD") != nullptr && dev->externalHostSupported);
        if (i == 0 && !embdHosted) fixed[i] += embdBytes;
        if (i + 1 == n && !hostStatic) fixed[i] += headBytes;
        const uint64_t driverSlack = dev->memoryBudgetAvailable ? (192ull << 20) : (320ull << 20);
        const uint64_t freeVram = dev->free_device_local_estimate();
        freeArr[i] = freeVram;
        cap[i] = freeVram > fixed[i] + driverSlack ? freeVram - fixed[i] - driverSlack : 0;
        if (freeVram > 0.5 * GiB) usable = true;
    }
    if (!usable) return default_split36(layers, (int)n);

    std::vector<uint64_t> pre((size_t)layers + 1, 0);
    std::vector<double> preTraffic((size_t)layers + 1, 0.0);
    const double expShare = (double)c.experts_used / (double)c.experts;
    for (int l = 0; l < layers; l++) {
        const auto& pl = proj[(size_t)l];
        pre[(size_t)l + 1] = pre[(size_t)l] + pl.expert + pl.stat + pl.state;
        double tr = (double)pl.stat + (double)pl.expert * expShare + (double)pl.state * 2.0 + double(12ull << 20);
        preTraffic[(size_t)l + 1] = preTraffic[(size_t)l] + tr;
    }
    std::vector<double> speed(n, 1.0);
    std::vector<uint64_t> capDP(n, 0);
    for (size_t i = 0; i < n; i++) {
        speed[i] = std::max(1.0, double(freeArr[i]) / GiB);
        capDP[i] = cap[i] > (512ull << 20) ? cap[i] - std::max<uint64_t>(cap[i] / 32, 128ull << 20) : cap[i];
    }
    const double headTraffic = (double)headBytes + double(8ull << 20);
    const double INF = 1e30;
    std::vector<std::vector<double>> best(n + 1, std::vector<double>((size_t)layers + 1, INF));
    std::vector<std::vector<int>> from(n + 1, std::vector<int>((size_t)layers + 1, -1));
    best[0][0] = 0.0;
    for (int di = 1; di <= (int)n; di++) {
        for (int p = di; p <= layers; p++) {
            for (int q = di - 1; q < p; q++) {
                if (best[(size_t)(di - 1)][(size_t)q] >= INF) continue;
                const uint64_t bytes = pre[(size_t)p] - pre[(size_t)q];
                const uint64_t over = bytes > capDP[(size_t)(di - 1)] ? bytes - capDP[(size_t)(di - 1)] : 0;
                double cost = (preTraffic[(size_t)p] - preTraffic[(size_t)q]) / speed[(size_t)(di - 1)]
                            + (double)over * 4.0 + 1.0e4 * double((p - q) * (p - q));
                if (di == (int)n) cost += headTraffic / speed[(size_t)(di - 1)];
                double tot = best[(size_t)(di - 1)][(size_t)q] + cost;
                if (tot < best[(size_t)di][(size_t)p] - 1e-9) {
                    best[(size_t)di][(size_t)p] = tot;
                    from[(size_t)di][(size_t)p] = q;
                }
            }
        }
    }
    std::vector<int> split(n, 0);
    int p = layers;
    for (int di = (int)n; di >= 1; di--) {
        int q = from[(size_t)di][(size_t)p];
        if (q < 0) return default_split36(layers, (int)n);
        split[(size_t)(di - 1)] = p - q;
        p = q;
    }
    return split;
}

// ----------------------------------------------------------------------------
// Checkpoint Loader, State Allocation & Pre-Resolved Descriptor Cache Builder

static int prefill_chunk_max36() { return 512; }
static size_t boundary_row_bytes36(const Config36& c) { return (size_t)c.dim * (size_t)c.hc_streams * 4; }

static void load_mtp_static_weights36(Transformer36& t, size_t shard_ordinal) {
    auto& c = t.config;
    auto& m = t.mtp;
    const int ml = c.mtp_layer_idx;
    if (ml < 0 || !c.is_qwen4) return;
    switch_device36(shard_ordinal);
    m.layer_idx = ml;
    m.shard = (int)shard_ordinal;
    auto& w = m.layer;
    w.shard = (int)shard_ordinal;
    w.recurrent = false;
    w.attn_slot = 0;
    w.recur_slot = -1;
    w.has_ple = false;
    w.ple_slot = -1;
    const std::string b = "blk." + std::to_string(ml) + ".";
    const bool raw_l = c.quant_static && (getenv("QWEN36_MTP_QUANT_STATIC") && atoi(getenv("QWEN36_MTP_QUANT_STATIC")) != 0);
    auto load_norm_or_ones = [&](const std::string& name, int width) -> VulkanBuffer {
        if (t.tensors.count(name)) return upload_f32_36(t, name);
        VulkanBuffer buf = vk.create_host_buffer((size_t)width * 4);
        float* p = (float*)buf.mapped;
        for (int i = 0; i < width; i++) p[i] = 1.0f;
        return buf;
    };
    const VkDeviceSize vramBefore = vk.deviceLocalBytes;
    w.attn_norm = load_norm_or_ones(b + "attn_norm.weight", c.dim);
    w.post_norm = load_norm_or_ones(b + "post_attention_norm.weight", c.dim);
    w.hc_attn_norm = upload_f32_36(t, b + "hc_attn_norm.weight");
    w.hc_ffn_norm  = upload_f32_36(t, b + "hc_ffn_norm.weight");
    std::vector<float> a_di = host_f32_36(t, tensor36(t, b + "hc_attn_down_inject.weight"));
    std::vector<float> a_up = host_f32_36(t, tensor36(t, b + "hc_attn_up.weight"));
    std::vector<float> f_di = host_f32_36(t, tensor36(t, b + "hc_ffn_down_inject.weight"));
    std::vector<float> f_up = host_f32_36(t, tensor36(t, b + "hc_ffn_up.weight"));
    const char* force32 = getenv("QWEN36_HC_F32");
    const char* q8env = getenv("QWEN36_HC_Q8");
    const bool want_q8 = !(force32 && atoi(force32) != 0) && !(q8env && atoi(q8env) == 0)
                         && ((c.dim * c.hc_streams) % 64 == 0);
    if (want_q8) {
        auto upload_hc_q8 = [&](const std::vector<float>& src, int cols, VulkanBuffer& dst) {
            const int rows = (int)(src.size() / (size_t)cols);
            const int nblk = cols / 32, sc_words = nblk / 2, row_words = sc_words + cols / 4;
            std::vector<uint32_t> packed((size_t)rows * (size_t)row_words, 0);
            for (int r = 0; r < rows; ++r) {
                const float* rp = src.data() + (size_t)r * (size_t)cols;
                uint32_t* dp = packed.data() + (size_t)r * (size_t)row_words;
                uint16_t sc16[256];
                for (int bi = 0; bi < nblk; ++bi) {
                    const float* bp = rp + bi * 32;
                    float amax = 0.0f;
                    for (int j = 0; j < 32; ++j) { float a = fabsf(bp[j]); if (a > amax) amax = a; }
                    float d = amax / 127.0f;
                    sc16[bi] = f32_f16_36(d);
                    float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
                    for (int k = 0; k < 8; ++k) {
                        auto q8 = [&](float v) -> uint32_t {
                            int q = (int)lrintf(v * id);
                            if (q < -127) q = -127; else if (q > 127) q = 127;
                            return (uint32_t)(uint8_t)(int8_t)q;
                        };
                        dp[sc_words + bi * 8 + k] = q8(bp[k*4+0]) | (q8(bp[k*4+1]) << 8)
                                                  | (q8(bp[k*4+2]) << 16) | (q8(bp[k*4+3]) << 24);
                    }
                }
                for (int si2 = 0; si2 < sc_words; ++si2)
                    dp[si2] = (uint32_t)sc16[2*si2] | ((uint32_t)sc16[2*si2+1] << 16);
            }
            dst = vk.create_device_buffer(packed.size() * 4);
            vk.upload_buffer(dst, packed.data(), packed.size() * 4);
        };
        upload_hc_q8(a_di, c.dim * c.hc_streams, w.hc_attn_down_inject);
        upload_hc_q8(a_up, 256,                  w.hc_attn_up);
        upload_hc_q8(f_di, c.dim * c.hc_streams, w.hc_ffn_down_inject);
        upload_hc_q8(f_up, 256,                  w.hc_ffn_up);
        w.hc_q8 = true; w.hc_w16 = false;
    } else {
        bool w16_a = false, w16_b = false, w16_c = false, w16_d = false;
        w.hc_attn_down_inject = upload_hc_weight_36(t, tensor36(t, b + "hc_attn_down_inject.weight"), w16_a);
        w.hc_attn_up          = upload_hc_weight_36(t, tensor36(t, b + "hc_attn_up.weight"), w16_b);
        w.hc_ffn_down_inject  = upload_hc_weight_36(t, tensor36(t, b + "hc_ffn_down_inject.weight"), w16_c);
        w.hc_ffn_up           = upload_hc_weight_36(t, tensor36(t, b + "hc_ffn_up.weight"), w16_d);
        w.hc_w16 = w16_a && w16_b && w16_c && w16_d; w.hc_q8 = false;
    }
    w.q = upload_matrix36(t, b + "attn_q.weight", false, raw_l, false);
    w.k = upload_matrix36(t, b + "attn_k.weight", false, raw_l, false);
    w.v = upload_matrix36(t, b + "attn_v.weight", false, raw_l, false);
    w.o = upload_matrix36(t, b + "attn_output.weight", false, raw_l, false);
    w.q_norm = load_norm_or_ones(b + "attn_q_norm.weight", c.head_dim);
    w.k_norm = load_norm_or_ones(b + "attn_k_norm.weight", c.head_dim);
    w.router    = upload_matrix36(t, b + "ffn_gate_inp.weight", true);
    w.sh_select = upload_matrix36(t, b + "ffn_gate_inp_shexp.weight", true);
    w.sh_gate   = upload_matrix36(t, b + "ffn_gate_shexp.weight", false, raw_l, false);
    w.sh_up     = upload_matrix36(t, b + "ffn_up_shexp.weight", false, raw_l, false);
    w.sh_down   = upload_matrix36(t, b + "ffn_down_shexp.weight", false, raw_l, false);
    m.enorm   = upload_f32_36(t, b + "nextn.enorm.weight");
    m.hnorm   = upload_f32_36(t, b + "nextn.hnorm.weight");
    m.eh_proj = upload_matrix36(t, b + "nextn.eh_proj.weight", false, raw_l, false);
    m.hc_head_norm = upload_f32_36(t, b + "nextn.hc_head_norm.weight");
    bool up16 = false;
    m.hc_head_down = upload_hc_weight_36(t, tensor36(t, b + "nextn.hc_head_down.weight"), m.hc_head_w16);
    m.hc_head_up   = upload_hc_weight_36(t, tensor36(t, b + "nextn.hc_head_up.weight"), up16);
    m.hc_head_w16  = m.hc_head_w16 && up16;
    m.enabled = true;
    fprintf(stderr, "[MTP] loaded blk.%d static+nextn weights: %.1f MiB VRAM (eh_proj=%s, hc=%s, head=%s)\n",
            ml, double(vk.deviceLocalBytes - vramBefore) / (1024.0 * 1024.0),
            ggml_type_name36(m.eh_proj.type), w.hc_q8 ? "Q8" : (w.hc_w16 ? "F16" : "F32"),
            m.hc_head_w16 ? "F16" : "F32");
}

static void load_checkpoint36(Transformer36& t, const char* path, int ctx,
                              const std::vector<int>& devices, std::vector<int> split) {
    FILE* f = fopen(path, "rb");
    if (!f) throw std::runtime_error(std::string("cannot open ") + path);
    fseeko(f, 0, SEEK_END);
    size_t file_size = (size_t)ftello(f);
    fseeko(f, 0, SEEK_SET);
    uint32_t magic = 0, ver = 0; uint64_t nt = 0, nkv = 0;
    fread(&magic, 4, 1, f); fread(&ver, 4, 1, f); fread(&nt, 8, 1, f); fread(&nkv, 8, 1, f);
    if (magic != GGUF_MAGIC || ver != 3) throw std::runtime_error("expected GGUF v3");

    uint32_t alignment = 32;
    int split_no = 0, split_count = 1;
    std::string arch;
    for (uint64_t i = 0; i < nkv; i++) {
        char* ks = gguf_string36(f); std::string key(ks); free(ks);
        uint32_t ty; fread(&ty, 4, 1, f); bool done = false;
        if (key == "tokenizer.ggml.tokens") { gguf_tokens = string_array36(f, ty); done = true; }
        else if (key == "tokenizer.ggml.merges") { gguf_merges = string_array36(f, ty); done = true; }
        else if (key == "general.architecture" && ty == 8) { char* s = gguf_string36(f); arch = s; free(s); done = true; }
        else if ((ty == 2 || ty == 3) && (key == "split.no" || key == "split.count")) {
            uint16_t v; fread(&v, 2, 1, f); done = true;
            if (key == "split.no") split_no = v; else split_count = v;
        } else if (ty == 4 || ty == 5 || ty == 10 || ty == 11) {
            uint64_t v = scalar_u64_36(f, ty); done = true;
            auto& c = t.config;
            if (key == "split.no") split_no = (int)v;
            else if (key == "split.count") split_count = (int)v;
            else if (key == "general.alignment") alignment = (uint32_t)v;
            else if (key == "qwen35moe.block_count" || key == "qwen3vlmoe.block_count" || key == "qwen4exp.block_count") c.layers = (int)v;
            else if (key == "qwen35moe.context_length" || key == "qwen4exp.context_length") c.seq = (int)v;
            else if (key == "qwen35moe.embedding_length" || key == "qwen4exp.embedding_length") c.dim = (int)v;
            else if (key == "qwen35moe.attention.head_count" || key == "qwen4exp.attention.head_count") c.heads = (int)v;
            else if (key == "qwen35moe.attention.head_count_kv" || key == "qwen4exp.attention.head_count_kv") c.kv_heads = (int)v;
            else if (key == "qwen35moe.attention.key_length" || key == "qwen4exp.attention.key_length") c.head_dim = (int)v;
            else if (key == "qwen35moe.rope.dimension_count" || key == "qwen4exp.rope.dimension_count") c.rot_dim = (int)v;
            else if (key == "qwen35moe.expert_count" || key == "qwen4exp.expert_count") c.experts = (int)v;
            else if (key == "qwen35moe.expert_used_count" || key == "qwen4exp.expert_used_count") c.experts_used = (int)v;
            else if (key == "qwen35moe.expert_feed_forward_length" || key == "qwen4exp.expert_feed_forward_length") c.expert_ff = (int)v;
            else if (key == "qwen35moe.expert_shared_feed_forward_length" || key == "qwen4exp.expert_shared_feed_forward_length") c.shared_ff = (int)v;
            else if (key == "qwen35moe.full_attention_interval" || key == "qwen4exp.full_attention_interval") c.full_interval = (int)v;
            else if (key == "qwen35moe.ssm.conv_kernel" || key == "qwen4exp.ssm.conv_kernel") c.conv_kernel = (int)v;
            else if (key == "qwen35moe.ssm.state_size" || key == "qwen4exp.ssm.state_size") c.ssm_state = (int)v;
            else if (key == "qwen35moe.ssm.group_count" || key == "qwen4exp.ssm.group_count") c.ssm_groups = (int)v;
            else if (key == "qwen35moe.ssm.time_step_rank" || key == "qwen4exp.ssm.time_step_rank") c.ssm_vheads = (int)v;
            else if (key == "qwen35moe.ssm.inner_size" || key == "qwen4exp.ssm.inner_size") c.ssm_inner = (int)v;
            else if (key == "qwen4exp.ple.ngram_size") c.ple_ngram_size = (int)v;
            else if (key == "qwen4exp.ple.heads_per_ngram") c.ple_heads_per_ngram = (int)v;
            else if (key == "qwen4exp.ple.conv_kernel") c.ple_conv_kernel = (int)v;
            else if (key == "qwen4exp.ple.eos_token_id") c.ple_eos_token_id = (uint32_t)v;
            else if (key == "qwen4exp.ple.image_token_id") c.ple_image_token_id = (uint32_t)v;
            else if (key == "qwen4exp.embedding_length_per_layer_input") c.ple_head_dim = (int)v;
        } else if (ty == 6) {
            float v; fread(&v, 4, 1, f); done = true;
            if (key == "qwen35moe.rope.freq_base" || key == "qwen4exp.rope.freq_base") t.config.rope_base = v;
            else if (key == "qwen4exp.attention.scale" || key == "qwen35moe.attention.scale") t.config.attn_scale = v;
        } else if (ty == 9) {
            uint32_t at; uint64_t n;
            fread(&at, 4, 1, f); fread(&n, 8, 1, f);
            auto read_u64_arr = [&]() {
                std::vector<uint64_t> arr((size_t)n);
                for (uint64_t e = 0; e < n; e++) arr[(size_t)e] = scalar_u64_36(f, at);
                return arr;
            };
            const bool int_arr = (at == 4 || at == 5 || at == 10 || at == 11) && n > 0 && n <= 128;
            if (int_arr && (key == "qwen35moe.rope.dimension_sections" || key == "qwen4exp.rope.dimension_sections")) {
                auto arr = read_u64_arr();
                for (size_t e = 0; e < arr.size() && e < 4; e++) t.config.rope_sections[e] = (int)arr[e];
            } else if (int_arr && key == "qwen4exp.ple.layers") {
                auto arr = read_u64_arr();
                t.config.ple_layers.clear();
                for (uint64_t v : arr) t.config.ple_layers.push_back((int)v);
            } else if (int_arr && key == "qwen4exp.ple.layer_multipliers") {
                t.config.ple_layer_multipliers = read_u64_arr();
            } else if (int_arr && key == "qwen4exp.ple.head_offsets") {
                t.config.ple_head_offsets = read_u64_arr();
            } else if (int_arr && key == "qwen4exp.ple.head_vocab_sizes") {
                t.config.ple_head_vocab_sizes = read_u64_arr();
            } else {
                for (uint64_t e = 0; e < n; e++) skip_value36(f, at);
            }
            done = true;
        }
        if (!done) skip_value36(f, ty);
    }

    t.config.is_qwen4 = (arch == "qwen4exp");
    if (!t.config.is_qwen4 && arch != "qwen35moe") throw std::runtime_error("unsupported architecture: " + arch);
    t.config.hc_streams = t.config.is_qwen4 ? QWEN4_HC_STREAMS : 1;
    if (t.config.is_qwen4 && t.config.rot_dim <= 0) {
        int pairs = t.config.rope_sections[0] + t.config.rope_sections[1] + t.config.rope_sections[2];
        if (pairs > 0) t.config.rot_dim = 2 * pairs;
    }

    for (uint64_t i = 0; i < nt; i++) {
        char* n = gguf_string36(f);
        TensorInfo36 ti; ti.name = n; free(n);
        fread(&ti.n_dims, 4, 1, f);
        for (uint32_t d = 0; d < ti.n_dims; d++) fread(&ti.dims[d], 8, 1, f);
        fread(&ti.type, 4, 1, f); fread(&ti.offset, 8, 1, f);
        if (ti.name.rfind("ple_", 0) == 0 || ti.name.rfind("engram", 0) == 0) continue;
        t.tensors.emplace(ti.name, ti);
    }

    if (split_count > 1) {
        if (split_no != 0) throw std::runtime_error("load the first shard (-00001-of-...)");
        int pi = 0, pc = 0;
        if (!parse_split_suffix36(std::string(path), pi, pc) || pc != split_count)
            throw std::runtime_error("split GGUF filename mismatch");
    }
    const size_t page = (size_t)sysconf(_SC_PAGESIZE);
    t.mappings.assign((size_t)split_count, nullptr);
    t.mapping_sizes.assign((size_t)split_count, 0);
    t.file_sizes.assign((size_t)split_count, 0);
    t.shard_data_offsets.assign((size_t)split_count, 0);
    t.fds.assign((size_t)split_count, -1);
    t.file_sizes[0] = (uint64_t)file_size;
    t.shard_data_offsets[0] = ((uint64_t)ftello(f) + alignment - 1) / alignment * alignment;
    t.mapping_sizes[0] = (file_size + page - 1) / page * page;
    t.mapping = (uint8_t*)mmap(nullptr, t.mapping_sizes[0], PROT_READ, MAP_SHARED, fileno(f), 0);
#if !defined(_WIN32)
    t.fds[0] = dup(fileno(f));
#endif
    fclose(f);
    if (t.mapping == MAP_FAILED) throw std::runtime_error("mmap failed");
    t.mappings[0] = t.mapping; t.data_offset = t.shard_data_offsets[0]; t.mapping_size = t.mapping_sizes[0];

    for (int k = 1; k < split_count; k++) {
        const std::string sp = make_split_path36(std::string(path), k + 1, split_count);
        FILE* g = fopen(sp.c_str(), "rb");
        if (!g) throw std::runtime_error("cannot open GGUF shard " + sp);
        uint32_t m2 = 0, v2 = 0; uint64_t nt2 = 0, nkv2 = 0;
        fread(&m2, 4, 1, g); fread(&v2, 4, 1, g); fread(&nt2, 8, 1, g); fread(&nkv2, 8, 1, g);
        uint32_t s_align = 32;
        for (uint64_t i = 0; i < nkv2; i++) {
            char* ks = gguf_string36(g); std::string key(ks); free(ks);
            uint32_t ty; fread(&ty, 4, 1, g);
            if (key == "general.alignment" && ty == 4) fread(&s_align, 4, 1, g);
            else skip_value36(g, ty);
        }
        for (uint64_t i = 0; i < nt2; i++) {
            char* n = gguf_string36(g);
            TensorInfo36 ti; ti.name = n; free(n); ti.shard = (uint32_t)k;
            fread(&ti.n_dims, 4, 1, g);
            for (uint32_t d = 0; d < ti.n_dims; d++) fread(&ti.dims[d], 8, 1, g);
            fread(&ti.type, 4, 1, g); fread(&ti.offset, 8, 1, g);
            if (ti.name.rfind("ple_", 0) == 0 || ti.name.rfind("engram", 0) == 0) continue;
            t.tensors[ti.name] = ti;
        }
        uint64_t sdo = ((uint64_t)ftello(g) + s_align - 1) / s_align * s_align;
        fseeko(g, 0, SEEK_END);
        size_t sfs = (size_t)ftello(g);
        size_t sms = (sfs + page - 1) / page * page;
        uint8_t* smap = (uint8_t*)mmap(nullptr, sms, PROT_READ, MAP_SHARED, fileno(g), 0);
#if !defined(_WIN32)
        t.fds[(size_t)k] = dup(fileno(g));
#endif
        fclose(g);
        if (smap == MAP_FAILED) throw std::runtime_error("mmap failed for " + sp);
        t.mappings[(size_t)k] = smap; t.mapping_sizes[(size_t)k] = sms;
        t.file_sizes[(size_t)k] = (uint64_t)sfs; t.shard_data_offsets[(size_t)k] = sdo;
    }

    while (t.config.layers > 1) {
        std::string prefix = "blk." + std::to_string(t.config.layers - 1) + ".";
        if (!t.tensors.count(prefix + "nextn.eh_proj.weight")) break;
        t.config.layers--;
        t.config.mtp_layers++;
        t.config.mtp_layer_idx = t.config.layers;
    }

    auto& c = t.config;
    c.vocab = (int)tensor36(t, "token_embd.weight").dims[1];
    if (ctx > 0) c.seq = std::min(c.seq, ctx);
    c.vocab_size = c.vocab; c.seq_len = c.seq;
    if (c.layers != 40 || c.dim != 2048 || c.experts != 256 || c.experts_used != 8 || c.expert_ff != 512 || c.full_interval != 4)
        throw std::runtime_error("this build targets 40L/2048H/256E/8E/512FF/full_interval=4");
    // Enable PLE / Engram when metadata + per_layer_token_embd.weight are present (QWEN4_NO_PLE=1 disables)
    const bool ple_disabled = getenv("QWEN4_NO_PLE") && atoi(getenv("QWEN4_NO_PLE")) != 0;
    if (!ple_disabled && c.is_qwen4 && !c.ple_layers.empty() && c.ple_ngram_size >= 2 &&
        c.ple_heads_per_ngram > 0 && c.ple_head_dim > 0 && t.tensors.count("per_layer_token_embd.weight")) {
        c.ple_n_heads = (c.ple_ngram_size - 1) * c.ple_heads_per_ngram;
        c.ple_dim = c.ple_n_heads * c.ple_head_dim;
        const auto& pti = t.tensors.at("per_layer_token_embd.weight");
        if (c.ple_dim == c.dim && (int)pti.dims[0] == c.ple_head_dim &&
            (int)c.ple_layer_multipliers.size() >= c.ple_ngram_size &&
            (int)c.ple_head_offsets.size() >= c.ple_n_heads &&
            (int)c.ple_head_vocab_sizes.size() >= c.ple_n_heads) {
            t.ple_table_ptr  = tensor_ptr36(t, pti);
            t.ple_table_type = pti.type;
            t.ple_table_rows = pti.dims[1];
            t.ple_row_bytes  = ((size_t)c.ple_head_dim / ggml_block_elems36(pti.type)) * ggml_block_size36(pti.type);
#if !defined(_WIN32)
            const uintptr_t p_off = (uintptr_t)(t.ple_table_ptr - t.mappings[pti.shard]);
            const uintptr_t p_align = p_off & ~(uintptr_t)(page - 1);
            const size_t p_len = (size_t)((p_off - p_align) + tensor_bytes36(pti));
            madvise(t.mappings[pti.shard] + p_align, p_len, MADV_RANDOM);
#endif
            c.ple_active = true;
            fprintf(stderr, "Qwen4 PLE/Engram enabled: layers=%zu, ngram=%d, heads=%d, head_dim=%d, conv_k=%d, table=%s [%d, %llu] (mmap MADV_RANDOM)\n",
                    c.ple_layers.size(), c.ple_ngram_size, c.ple_n_heads, c.ple_head_dim, c.ple_conv_kernel,
                    ggml_type_name36(pti.type), c.ple_head_dim, (unsigned long long)t.ple_table_rows);
        }
    }
    t.weights.layer.resize((size_t)c.layers);

    if (split.empty()) split = vram_weighted_split36(t);
    int begin = 0;
    for (size_t i = 0; i < devices.size(); i++) {
        auto sh = std::make_unique<Shard36>();
        sh->ordinal = (int)i;
        sh->device_index = devices[i];
        sh->layer_begin = begin;
        sh->layer_end = begin + split[i];
        for (int l = sh->layer_begin; l < sh->layer_end; l++) t.weights.layer[(size_t)l].shard = (int)i;
        g_devices36[i]->deviceLayerCount = (size_t)split[i];  // FIXED: index by ordinal i, not device_index
        g_devices36[i]->set_router_ring_size((size_t)std::max(8, split[i]));
        begin += split[i];
        t.shards.push_back(std::move(sh));
    }

    const size_t last_ordinal = t.shards.size() - 1;
    {
        switch_device36(0);
        const char* he = getenv("QWEN36_HOST_EMBD");
        const bool auto_host_embd = (t.shards.size() == 1) && !vk.isPolaris &&
                                    vk.device_local_total() > 0 &&
                                    vk.device_local_total() <= (10ull * 1024 * 1024 * 1024);
        const bool want_host_embd = he ? (atoi(he) != 0) : auto_host_embd;
        const bool host0 = (c.gpu_layers == 0 && vk.externalHostSupported) || want_host_embd;
        t.shards[0]->token = upload_matrix36(t, "token_embd.weight", false,
                                            (c.quant_static && !getenv("QWEN36_F16_EMBD")) || host0, host0);  // DEBUG (gemmq_debug.patch)
    }
    {
        switch_device36(last_ordinal);
        const bool hostL = (c.gpu_layers == 0 && vk.externalHostSupported);
        t.shards[last_ordinal]->output = upload_matrix36(t, "output.weight", false, c.quant_static || hostL, hostL);
        if (t.shards.size() == 2 && !hostL && t.shards[last_ordinal]->output.raw &&
            is_quant_mv_supported36(t.shards[last_ordinal]->output.type)) {
            const auto& ti = tensor36(t, "output.weight");
            const int k = (int)ti.dims[0], n = (int)ti.dims[1];
            const int v0 = (n / 2) & ~255;
            const size_t row_bytes = (size_t)(k / (int)ggml_block_elems36(ti.type)) * (size_t)ggml_block_size36(ti.type);
            const uint64_t bytes0 = (uint64_t)v0 * (uint64_t)row_bytes;
            if (v0 > 0 && v0 < n && bytes0 <= (uint64_t)INT32_MAX) {
                switch_device36(0);
                DeviceTensor36 out0;
                out0.k = k; out0.n = v0; out0.type = ti.type; out0.raw = true; out0.base_byte = 0;
                out0.b = vk.create_device_buffer((VkDeviceSize)bytes0);
                vk.upload_buffer(out0.b, tensor_ptr36(t, ti), bytes0);
                t.shards[0]->output = out0;
                t.shards[0]->head_split_v0 = v0;
                switch_device36(last_ordinal);
            }
        }
        auto& last_shard = *t.shards[last_ordinal];
        if (!c.is_qwen4) {
            std::string lp = "blk." + std::to_string(c.layers - 1) + ".";
            bool ok = false;
            const std::string cands[] = {
                "output_norm.weight", "norm.weight",
                lp + "ffn_norm.weight", lp + "norm.weight"
            };
            for (const std::string& cand : cands) {
                if (t.tensors.count(cand)) { last_shard.output_norm = upload_f32_36(t, cand); ok = true; break; }
            }
            if (!ok) {
                last_shard.output_norm = vk.create_host_buffer((size_t)c.dim * 4);
                float* p = (float*)last_shard.output_norm.mapped;
                for (int i = 0; i < c.dim; i++) p[i] = 1.0f;
            }
        } else {
            last_shard.hc_head_norm = upload_f32_36(t, "output_hc_norm.weight");
            bool up16 = false;
            last_shard.hc_head_down = upload_hc_weight_36(t, tensor36(t, "output_hc_down.weight"), last_shard.hc_head_w16);
            last_shard.hc_head_up   = upload_hc_weight_36(t, tensor36(t, "output_hc_up.weight"), up16);
            last_shard.hc_head_w16  = last_shard.hc_head_w16 && up16;
        }
    }

    for (size_t si = 0; si < t.shards.size(); si++) {
        auto& shd = *t.shards[si];
        switch_device36(si);
        auto load_norm_or_ones = [&](const std::string& name, int width) -> VulkanBuffer {
            if (t.tensors.count(name)) return upload_f32_36(t, name);
            VulkanBuffer buf = vk.create_host_buffer((size_t)width * 4);
            float* p = (float*)buf.mapped;
            for (int i = 0; i < width; i++) p[i] = 1.0f;
            return buf;
        };
        int as = 0, rs = 0, ps = 0;
        for (int l = shd.layer_begin; l < shd.layer_end; l++) {
            auto& w = t.weights.layer[(size_t)l];
            w.recurrent = ((l + 1) % c.full_interval) != 0;
            w.recur_slot = w.recurrent ? rs++ : -1;
            w.attn_slot  = w.recurrent ? -1 : as++;
            w.has_ple = c.ple_active && (std::find(c.ple_layers.begin(), c.ple_layers.end(), l) != c.ple_layers.end());
            w.ple_slot = w.has_ple ? ps++ : -1;
            std::string b = "blk." + std::to_string(l) + ".";
            const bool offload = (c.gpu_layers >= 0 && l >= c.gpu_layers);
            const bool raw_l = c.quant_static || offload;
            const bool host_l = offload && vk.externalHostSupported;

            w.attn_norm = load_norm_or_ones(b + "attn_norm.weight", c.dim);
            w.post_norm = load_norm_or_ones(b + "post_attention_norm.weight", c.dim);

            if (c.is_qwen4) {
                auto try_load = [&](std::initializer_list<std::string> names) -> VulkanBuffer {
                    for (const std::string& nm : names) if (t.tensors.count(nm)) return upload_f32_36(t, nm);
                    return {};
                };
                auto hc_fits = [](const std::vector<float>& h) {
                    for (float v : h) if (!(v >= -60000.0f && v <= 60000.0f)) return false;
                    return true;
                };
                auto upload_hc = [](const std::vector<float>& h, VulkanBuffer& dst, bool as16) {
                    if (!as16) { dst = vk.create_device_buffer(h.size() * 4); vk.upload_buffer(dst, h.data(), h.size() * 4); }
                    else {
                        std::vector<uint16_t> half(h.size());
                        for (size_t i = 0; i < h.size(); ++i) half[i] = f32_f16_36(h[i]);
                        dst = vk.create_device_buffer(half.size() * 2);
                        vk.upload_buffer(dst, half.data(), half.size() * 2);
                    }
                };
                auto gather_hc = [&](const std::string& base, std::vector<float>& host) {
                    if (t.tensors.count(base + "_down_inject.weight")) {
                        host = host_f32_36(t, t.tensors.at(base + "_down_inject.weight"));
                        return;
                    }
                    host = host_f32_36(t, tensor36(t, base + "_down.weight"));
                    std::vector<float> inj = host_f32_36(t, tensor36(t, base + "_inject.weight"));
                    host.insert(host.end(), inj.begin(), inj.end());
                };
                auto find_up = [&](std::initializer_list<std::string> names, std::vector<float>& host) {
                    for (const std::string& nm : names) if (t.tensors.count(nm)) { host = host_f32_36(t, t.tensors.at(nm)); return; }
                    throw std::runtime_error("missing hc up tensor");
                };
                w.hc_attn_norm = try_load({b + "hc_attn.hc_norm.weight", b + "hc_attn_norm.weight", b + "hc_attn.norm.weight"});
                w.hc_ffn_norm  = try_load({b + "hc_ffn.hc_norm.weight",  b + "hc_ffn_norm.weight",  b + "hc_ffn.norm.weight"});
                std::vector<float> a_di, a_up, f_di, f_up;
                gather_hc(b + "hc_attn", a_di); find_up({b + "hc_attn.up.weight", b + "hc_attn_up.weight"}, a_up);
                gather_hc(b + "hc_ffn",  f_di); find_up({b + "hc_ffn.up.weight",  b + "hc_ffn_up.weight"},  f_up);
                const char* force32 = getenv("QWEN36_HC_F32");
                const char* q8env = getenv("QWEN36_HC_Q8");
                bool want_q8 = !(force32 && atoi(force32) != 0) && !(q8env && atoi(q8env) == 0)
                               && ((c.dim * c.hc_streams) % 64 == 0);
                if (want_q8) {
                    auto f32_to_f16_hc = [](float f) -> uint16_t {
                        uint32_t x; memcpy(&x, &f, 4);
                        uint32_t sign = (x >> 16) & 0x8000u;
                        int32_t exp = int32_t((x >> 23) & 0xFFu) - 127 + 15;
                        uint32_t mant = x & 0x7FFFFFu;
                        if (exp <= 0) return (uint16_t)sign;
                        if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
                        return (uint16_t)(sign | (uint32_t(exp) << 10) | ((mant + 0x1000u) >> 13));
                    };
                    auto upload_hc_q8 = [&](const std::vector<float>& src, int cols, VulkanBuffer& dst) {
                        const int rows = (int)(src.size() / (size_t)cols);
                        const int nblk = cols / 32;
                        const int sc_words = nblk / 2;
                        const int q_words = cols / 4;
                        const int row_words = sc_words + q_words;
                        std::vector<uint32_t> packed((size_t)rows * (size_t)row_words, 0);
                        for (int r = 0; r < rows; ++r) {
                            const float* rp = src.data() + (size_t)r * (size_t)cols;
                            uint32_t* dp = packed.data() + (size_t)r * (size_t)row_words;
                            uint16_t sc16[256];
                            for (int b = 0; b < nblk; ++b) {
                                const float* bp = rp + b * 32;
                                float amax = 0.0f;
                                for (int j = 0; j < 32; ++j) { float a = fabsf(bp[j]); if (a > amax) amax = a; }
                                float d = amax / 127.0f;
                                sc16[b] = f32_to_f16_hc(d);
                                float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
                                for (int k = 0; k < 8; ++k) {
                                    auto q8 = [&](float v) -> uint32_t {
                                        int q = (int)lrintf(v * id);
                                        if (q < -127) q = -127; else if (q > 127) q = 127;
                                        return (uint32_t)(uint8_t)(int8_t)q;
                                    };
                                    dp[sc_words + b * 8 + k] = q8(bp[k*4+0]) | (q8(bp[k*4+1]) << 8)
                                                             | (q8(bp[k*4+2]) << 16) | (q8(bp[k*4+3]) << 24);
                                }
                            }
                            for (int s = 0; s < sc_words; ++s)
                                dp[s] = (uint32_t)sc16[2*s] | ((uint32_t)sc16[2*s+1] << 16);
                        }
                        dst = vk.create_device_buffer(packed.size() * 4);
                        vk.upload_buffer(dst, packed.data(), packed.size() * 4);
                    };
                    upload_hc_q8(a_di, c.dim * c.hc_streams, w.hc_attn_down_inject);
                    upload_hc_q8(a_up, 256,                  w.hc_attn_up);
                    upload_hc_q8(f_di, c.dim * c.hc_streams, w.hc_ffn_down_inject);
                    upload_hc_q8(f_up, 256,                  w.hc_ffn_up);
                    w.hc_q8 = true;
                    w.hc_w16 = false;
                } else {
                    bool as16 = !(force32 && atoi(force32) != 0) && hc_fits(a_di) && hc_fits(a_up) && hc_fits(f_di) && hc_fits(f_up);
                    upload_hc(a_di, w.hc_attn_down_inject, as16); upload_hc(a_up, w.hc_attn_up, as16);
                    upload_hc(f_di, w.hc_ffn_down_inject,  as16); upload_hc(f_up, w.hc_ffn_up,  as16);
                    w.hc_w16 = as16;
                    w.hc_q8 = false;
                }
            }
            if (w.has_ple) {
                w.ple_key        = upload_matrix36(t, b + "ple_key.weight", false, raw_l, host_l);
                w.ple_value      = upload_matrix36(t, b + "ple_value.weight", false, raw_l, host_l);
                w.ple_norm_key   = upload_f32_36(t, b + "ple_norm_key.weight");
                w.ple_norm_query = upload_f32_36(t, b + "ple_norm_query.weight");
                w.ple_norm_conv  = upload_f32_36(t, b + "ple_norm_conv.weight");
                w.ple_conv1d     = upload_f32_36(t, b + "ple_conv1d.weight");
            }

            if (w.recurrent) {
                if (t.tensors.count(b + "attn_qkv.weight") && t.tensors.count(b + "attn_gate.weight")) {
                    w.qkv = upload_matrix36(t, b + "attn_qkv.weight", false, raw_l, host_l);
                    w.attn_gate = upload_matrix36(t, b + "attn_gate.weight", false, raw_l, host_l);
                } else {
                    DeviceTensor36 merged = upload_matrix36(t, b + "attn_qkv_gate.weight", false, raw_l, host_l);
                    w.qkv_gate_full = merged;
                    w.qkv = dt_row_view36(merged, 0, 4 * c.dim, false);
                    w.attn_gate = dt_row_view36(merged, 4 * c.dim, 2 * c.dim, false);
                }
                w.ssm_out = upload_matrix36(t, b + "ssm_out.weight", false, raw_l, host_l);
                if (t.tensors.count(b + "ssm_alpha.weight") && t.tensors.count(b + "ssm_beta.weight")) {
                    w.alpha = upload_matrix36(t, b + "ssm_alpha.weight", true);
                    w.beta  = upload_matrix36(t, b + "ssm_beta.weight",  true);
                } else {
                    DeviceTensor36 merged = upload_matrix36(t, b + "ssm_beta_alpha.weight", true);
                    w.beta_alpha_full = merged;
                    w.beta  = dt_row_view36(merged, 0, 32, false);
                    w.alpha = dt_row_view36(merged, 32, 32, false);
                }
                w.conv = upload_f32_36(t, b + "ssm_conv1d.weight");
                w.dt   = upload_f32_36(t, b + "ssm_dt.bias");
                w.a    = upload_f32_36(t, b + "ssm_a");
                w.ssm_norm = upload_f32_36(t, b + "ssm_norm.weight");
            } else {
                w.q = upload_matrix36(t, b + "attn_q.weight", false, raw_l, host_l);
                w.k = upload_matrix36(t, b + "attn_k.weight", false, raw_l, host_l);
                w.v = upload_matrix36(t, b + "attn_v.weight", false, raw_l, host_l);
                w.o = upload_matrix36(t, b + "attn_output.weight", false, raw_l, host_l);
                w.q_norm = load_norm_or_ones(b + "attn_q_norm.weight", c.head_dim);
                w.k_norm = load_norm_or_ones(b + "attn_k_norm.weight", c.head_dim);
            }

            w.router    = upload_matrix36(t, b + "ffn_gate_inp.weight", true);
            w.sh_select = upload_matrix36(t, b + "ffn_gate_inp_shexp.weight", true);
            w.sh_gate   = upload_matrix36(t, b + "ffn_gate_shexp.weight", false, raw_l, host_l);
            w.sh_up     = upload_matrix36(t, b + "ffn_up_shexp.weight", false, raw_l, host_l);
            w.sh_down   = upload_matrix36(t, b + "ffn_down_shexp.weight", false, raw_l, host_l);

            uint64_t budget = g_convert_budget_bytes ? g_convert_budget_bytes : (vk.free_device_local_estimate() / 2);
            bool conv_layer = false; uint64_t conv_need = 0;
            const char* rnames[3] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
            for (int i = 0; i < 3; ++i) {
                auto it = t.tensors.find(b + rnames[i]);
                if (it == t.tensors.end()) continue;
                conv_need += tensor_elements36(it->second) * 2;
                if (!expert_kernel_type_ok36(it->second.type)) conv_layer = true;
            }
            uint64_t conv_delta = conv_need * 3 / 4;
            bool conv_done = false;
            if (conv_layer && !shd.convert_budget_exhausted) {
                if (shd.convert_used_bytes + conv_delta <= budget) {
                    shd.convert_used_bytes += conv_delta;
                    conv_done = true;
                } else {
                    shd.convert_budget_exhausted = true;
                }
            }
            w.exp_gate = expert_view36(t, b + "ffn_gate_exps.weight", w, conv_done);
            w.exp_up   = expert_view36(t, b + "ffn_up_exps.weight",   w, conv_done);
            w.exp_down = expert_view36(t, b + "ffn_down_exps.weight", w, conv_done);
            w.expert_converted = conv_done;
            w.convert_pending  = conv_layer && !conv_done;

            shd.expert_tensor_bytes[0] = std::max(shd.expert_tensor_bytes[0], w.exp_gate.converted ? 0 : w.exp_gate.slice_bytes);
            shd.expert_tensor_bytes[1] = std::max(shd.expert_tensor_bytes[1], w.exp_up.converted   ? 0 : w.exp_up.slice_bytes);
            shd.expert_tensor_bytes[2] = std::max(shd.expert_tensor_bytes[2], w.exp_down.converted ? 0 : w.exp_down.slice_bytes);
            fprintf(stderr, "\r[GPU %d] static layer %d/%d", shd.device_index, l + 1, c.layers);
        }
        fprintf(stderr, "\n");
    }

    {
        const char* me = getenv("QWEN36_MTP");
        if (me && atoi(me) > 0 && c.mtp_draft_k <= 0) c.mtp_draft_k = atoi(me);
        if (c.mtp_draft_k > 0) {
            if (!c.is_qwen4 || c.mtp_layer_idx < 0) {
                fprintf(stderr, "[MTP] requested (--mtp %d) but no nextn MTP layer found in GGUF; disabling.\n", c.mtp_draft_k);
                c.mtp_draft_k = 0;
            } else if (t.shards.size() > 1) {
                fprintf(stderr, "[MTP] multi-GPU MTP not yet supported; disabling.\n");
                c.mtp_draft_k = 0;
            } else {
                load_mtp_static_weights36(t, last_ordinal);
            }
        }
    }
    place_expert_layers36(t);
    bool anyStaged = false;
    for (int l = 0; l < c.layers; l++)
        if (t.weights.layer[(size_t)l].expert_source == 0 && !t.weights.layer[(size_t)l].expert_converted) anyStaged = true;
    if (anyStaged)
        for (size_t i = 0; i < t.mappings.size(); ++i)
            if (t.mappings[i]) madvise(t.mappings[i], t.mapping_sizes[i], MADV_RANDOM);
}

static VulkanCompute::Pipeline* resolve_mv16_pipe36(const DeviceTensor36& w) {
    if (w.raw) {
        if (auto* p = quant_mv_pipeline36(w.type)) return p;
    }
    return &p36_mv16;
}

static VulkanCompute::Pipeline* gu_pipe_sel36(uint32_t ty) {
    switch (ty) {
        case GGML_TYPE_IQ2_XXS: return &p36_exp_gu2;
        case GGML_TYPE_IQ2_XS:  return &p36_exp_gu_iq2xs;
        case GGML_TYPE_IQ3_XXS: return &p36_exp_gu3;
        case GGML_TYPE_IQ3_S:   return &p36_exp_gu_iq3s;
        case GGML_TYPE_IQ4_XS:  return &p36_exp_gu_iq4xs;
        case GGML_TYPE_IQ4_NL:  return &p36_exp_gu_iq4nl;
        case GGML_TYPE_Q4_K:    return &p36_exp_gu_q4k;
        case GGML_TYPE_Q5_K:    return &p36_exp_gu_q5k;
        case GGML_TYPE_Q6_K:    return &p36_exp_gu_q6k;
        case GGML_TYPE_IQ1_M:   return &p36_exp_gu_iq1m;
        default:                return &p36_exp_gu_iq2s;
    }
}

static VulkanCompute::Pipeline* down_pipe_sel36(uint32_t ty) {
    switch (ty) {
        case GGML_TYPE_IQ2_XXS: return &p36_down2xxs;
        case GGML_TYPE_IQ2_S:   return &p36_down2;
        case GGML_TYPE_IQ3_S:   return &p36_down3;
        case GGML_TYPE_IQ3_XXS: return &p36_down_xxs;
        case GGML_TYPE_IQ4_XS:  return &p36_down_iq4xs;
        case GGML_TYPE_IQ4_NL:  return &p36_down_iq4nl;
        case GGML_TYPE_IQ2_XS:  return &p36_down_iq2xs;
        case GGML_TYPE_Q4_K:    return &p36_down_q4k;
        case GGML_TYPE_Q5_K:    return &p36_down_q5k;
        case GGML_TYPE_Q6_K:    return &p36_down_q6k;
        case GGML_TYPE_IQ1_M:   return &p36_down_iq1m;
        default:                return &p36_down3;
    }
}

static void build_descriptor_caches36(Transformer36& t) {
    const auto& c = t.config;
    const bool q4 = c.is_qwen4;
    for (size_t si = 0; si < t.shards.size(); si++) {
        switch_device36(si);
        auto& shd = *t.shards[si];
        auto& s = shd.s;
        auto& sdc = shd.dc;

        if (si == 0) {
            if (shd.token.raw) sdc.p_embed = quant_embed_pipeline36(shd.token.type);
            if (!sdc.p_embed) sdc.p_embed = &p36_embed;
            sdc.ds_embed = vk.get_descriptor_set(*sdc.p_embed, {&s.x_hc, &shd.token.b});
        }
        if (si + 1 == t.shards.size()) {
            if (q4) {
                sdc.p_head_lo = shd.hc_head_w16 ? &p36_hc_lo16 : &p36_hc_lo;
                sdc.p_head_gm = shd.hc_head_w16 ? &p36_hc_gm16 : &p36_hc_gm;
                sdc.ds_head_norm = vk.get_descriptor_set(p36_hc_norm, {&s.x_hc, &shd.hc_head_norm, &s.hc_xn});
                sdc.ds_head_lo   = vk.get_descriptor_set(*sdc.p_head_lo, {&s.hc_xn, &shd.hc_head_down, &s.hc_lo});
                sdc.ds_head_gm   = vk.get_descriptor_set(*sdc.p_head_gm, {&s.hc_xn, &shd.hc_head_up, &s.hc_lo, &s.xb, &s.hc_inject});
            } else {
                sdc.ds_out_rms = vk.get_descriptor_set(p36_rms, {&s.xb, &s.x_hc, &shd.output_norm});
            }
            sdc.p_output  = resolve_mv16_pipe36(shd.output);
            sdc.ds_output = vk.get_descriptor_set(*sdc.p_output, {&s.logits, &s.xb, &shd.output.b});
            sdc.ds_gumbel_partial = vk.get_descriptor_set(pipe_gumbel_partial, {&s.logits, &s.cand, &s.out_token});
            sdc.ds_gumbel_final   = vk.get_descriptor_set(pipe_gumbel_final, {&s.cand, &s.out_token});
        } else if (si == 0 && shd.head_split_v0 > 0) {
            sdc.p_output          = resolve_mv16_pipe36(shd.output);
            sdc.ds_output         = vk.get_descriptor_set(*sdc.p_output, {&s.logits, &s.xb, &shd.output.b});
            sdc.ds_gumbel_partial = vk.get_descriptor_set(pipe_gumbel_partial, {&s.logits, &s.cand, &s.out_token});
            sdc.ds_gumbel_final   = vk.get_descriptor_set(pipe_gumbel_final, {&s.cand, &s.out_token});
        }

        for (int l = shd.layer_begin; l < shd.layer_end; l++) {
            auto& w = t.weights.layer[(size_t)l];
            auto& dc = w.dc;

            if (q4) {
                dc.p_hc_attn_lo = w.hc_q8 ? &p36_hc_lo8 : (w.hc_w16 ? &p36_hc_lo16 : &p36_hc_lo);
                dc.p_hc_attn_gm = w.hc_q8 ? &p36_hc_gm8 : (w.hc_w16 ? &p36_hc_gm16 : &p36_hc_gm);
                dc.p_hc_ffn_lo  = dc.p_hc_attn_lo;
                dc.p_hc_ffn_gm  = dc.p_hc_attn_gm;
                dc.ds_hc_attn_norm = vk.get_descriptor_set(p36_hc_norm, {&s.x_hc, &w.hc_attn_norm, &s.hc_xn});
                dc.ds_hc_attn_lo   = vk.get_descriptor_set(*dc.p_hc_attn_lo, {&s.hc_xn, &w.hc_attn_down_inject, &s.hc_lo});
                dc.ds_hc_attn_gm   = vk.get_descriptor_set(*dc.p_hc_attn_gm, {&s.hc_xn, &w.hc_attn_up, &s.hc_lo, &s.xb, &s.hc_inject});
                dc.ds_hc_ffn_cn    = vk.get_descriptor_set(p36_hc_combine_norm, {&s.x_hc, &w.hc_ffn_norm, &s.hc_xn, &s.tmp2048, &s.hc_inject});
                dc.ds_hc_ffn_lo    = vk.get_descriptor_set(*dc.p_hc_ffn_lo, {&s.hc_xn, &w.hc_ffn_down_inject, &s.hc_lo});
                dc.ds_hc_ffn_gm    = vk.get_descriptor_set(*dc.p_hc_ffn_gm, {&s.hc_xn, &w.hc_ffn_up, &s.hc_lo, &s.xb, &s.hc_inject});
            } else {
                dc.ds_rms_attn   = vk.get_descriptor_set(p36_rms, {&s.xb, &s.x_hc, &w.attn_norm});
                dc.ds_accum_norm = vk.get_descriptor_set(p36_accum_norm, {&s.x_hc, &s.tmp2048, &w.post_norm});
            }

            if (w.recurrent) {
                if (w.qkv_gate_full.b.handle) {
                    dc.p_qkv_gate   = resolve_mv16_pipe36(w.qkv_gate_full);
                    dc.ds_qkv_gate  = vk.get_descriptor_set(*dc.p_qkv_gate, {&s.gdn_y, &s.xb, &w.qkv_gate_full.b});
                    dc.ds_beta_alpha = vk.get_descriptor_set(p36_mv32, {&s.gdn_y, &s.xb, &w.beta_alpha_full.b});
                } else {
                    dc.p_qkv        = resolve_mv16_pipe36(w.qkv);
                    dc.p_attn_gate  = resolve_mv16_pipe36(w.attn_gate);
                    dc.ds_qkv       = vk.get_descriptor_set(*dc.p_qkv, {&s.gdn_y, &s.xb, &w.qkv.b});
                    dc.ds_attn_gate = vk.get_descriptor_set(*dc.p_attn_gate, {&s.z_v, &s.xb, &w.attn_gate.b});
                    dc.ds_beta      = vk.get_descriptor_set(p36_mv32, {&s.beta_v, &s.xb, &w.beta.b});
                    dc.ds_alpha     = vk.get_descriptor_set(p36_mv32, {&s.alpha_v, &s.xb, &w.alpha.b});
                }
                dc.ds_conv    = vk.get_descriptor_set(p36_conv, {&s.gdn_y, &s.conv_state, &w.conv});
                dc.ds_qknorm  = vk.get_descriptor_set(p36_qknorm, {&s.gdn_y});
                dc.ds_params  = vk.get_descriptor_set(p36_params, {&s.alpha_v, &s.beta_v, &w.a, &w.dt});
                dc.ds_delta   = vk.get_descriptor_set(p36_delta, {&s.core, &s.gdn_y, &s.alpha_v, &s.beta_v, &s.delta_state});
                dc.ds_gnorm   = vk.get_descriptor_set(p36_gnorm, {&s.gdn_out, &s.core, &s.z_v, &w.ssm_norm});
                dc.p_ssm_out  = resolve_mv16_pipe36(w.ssm_out);
                dc.ds_ssm_out = vk.get_descriptor_set(*dc.p_ssm_out, {&s.tmp2048, &s.gdn_out, &w.ssm_out.b});
            } else {
                dc.p_q = resolve_mv16_pipe36(w.q); dc.ds_q = vk.get_descriptor_set(*dc.p_q, {&s.qfull, &s.xb, &w.q.b});
                dc.p_k = resolve_mv16_pipe36(w.k); dc.ds_k = vk.get_descriptor_set(*dc.p_k, {&s.k, &s.xb, &w.k.b});
                dc.p_v = resolve_mv16_pipe36(w.v); dc.ds_v = vk.get_descriptor_set(*dc.p_v, {&s.v, &s.xb, &w.v.b});
                dc.ds_attn_prep   = vk.get_descriptor_set(p36_attn_prep,
                    {&s.q, &s.qfull, &w.q_norm, &s.k, &w.k_norm, &s.key_cache, &s.v, &s.value_cache});
                dc.ds_attn_split  = vk.get_descriptor_set(p36_attn_split,
                    {&s.attn, &s.attn_partial, &s.q, &s.qfull, &s.key_cache, &s.value_cache});
                dc.ds_attn_reduce = vk.get_descriptor_set(p36_attn_reduce,
                    {&s.attn, &s.attn_partial, &s.qfull});
                dc.p_o = resolve_mv16_pipe36(w.o); dc.ds_o = vk.get_descriptor_set(*dc.p_o, {&s.tmp2048, &s.attn, &w.o.b});
            }

            VulkanBuffer* ffn_in = q4 ? &s.xb : &s.tmp2048;
            dc.ds_router_sel = vk.get_descriptor_set(p36_mv2_32,
                {&s.router_logits, &s.shared_scalar, ffn_in, &w.router.b, &w.sh_select.b});
            if (!w.sh_gate.raw && !w.sh_up.raw) {
                dc.ds_sh_gu2 = vk.get_descriptor_set(p36_mv2_16,
                    {&s.shared_gate, &s.shared_up, ffn_in, &w.sh_gate.b, &w.sh_up.b});
            } else {
                dc.p_sh_gate  = resolve_mv16_pipe36(w.sh_gate);
                dc.p_sh_up    = resolve_mv16_pipe36(w.sh_up);
                dc.ds_sh_gate = vk.get_descriptor_set(*dc.p_sh_gate, {&s.shared_gate, ffn_in, &w.sh_gate.b});
                dc.ds_sh_up   = vk.get_descriptor_set(*dc.p_sh_up,   {&s.shared_up,   ffn_in, &w.sh_up.b});
            }
            VulkanBuffer route_log_view = vk.descriptor_view(
                s.route_log, (VkDeviceSize)((size_t)(l - shd.layer_begin) * shd.route_log_stride),
                (VkDeviceSize)((size_t)c.experts_used * sizeof(int)));
            dc.ds_top8    = vk.get_descriptor_set(p36_top8,
                {&s.router_logits, &s.route_ids, &s.route_weights,
                 w.expert_converted ? &s.route_ids_real : &route_log_view, &s.route_weights_real});
            dc.ds_sh_silu = vk.get_descriptor_set(p36_silu, {&s.shared_gate, &s.shared_up});
            dc.p_sh_down  = resolve_mv16_pipe36(w.sh_down);
            dc.ds_sh_down = vk.get_descriptor_set(*dc.p_sh_down, {&s.shared_out, &s.shared_gate, &w.sh_down.b});

            if (w.expert_converted) {
                dc.ds_exp_gu_f16   = vk.get_descriptor_set(p36_exp_gu_f16,
                    {&s.expert_gate, ffn_in, &w.exp_gate.b, &w.exp_up.b, &s.route_ids_real});
                dc.ds_exp_down_f16 = vk.get_descriptor_set(p36_exp_down_f16,
                    {&s.routed, &s.expert_gate, &w.exp_down.b, &s.route_ids_real, &s.route_weights_real});
            } else {
                VulkanBuffer* gate_w = (w.expert_source == 0) ? &s.expert_gate_cache : &w.exp_gate.b;
                VulkanBuffer* up_w   = (w.expert_source == 0) ? &s.expert_up_cache   : &w.exp_up.b;
                VulkanBuffer* down_w = (w.expert_source == 0) ? &s.expert_down_cache : &w.exp_down.b;
                dc.gu_fused_index = (w.expert_source != 0 && w.exp_gate.type == w.exp_up.type)
                                  ? expert_type_index36(w.exp_gate.type) : -1;
                const int down_idx = expert_type_index36(w.exp_down.type);
                dc.use_expert_cache = (w.expert_source == 1 && w.cache_tier >= 0 &&
                                       w.cache_tier < shd.cache_tier_count &&
                                       shd.cache_tiers[w.cache_tier].slots > 0 &&
                                       shd.cache_tiers[w.cache_tier].pool.handle != VK_NULL_HANDLE &&
                                       s.expert_cache_map.handle != VK_NULL_HANDLE &&
                                       dc.gu_fused_index >= 0 && down_idx >= 0);
                if (dc.use_expert_cache) {
                    VulkanBuffer* bank_pool = &shd.cache_tiers[w.cache_tier].pool;
                    dc.p_exp_gu_fused  = &p36_exp_gu_fused_c[dc.gu_fused_index];
                    dc.ds_exp_gu_fused = vk.get_descriptor_set(*dc.p_exp_gu_fused,
                        {&s.expert_gate, ffn_in, &w.expert_file, &s.route_ids,
                         bank_pool, &s.expert_cache_map});
                    dc.p_exp_down      = &p36_exp_down_c[down_idx];
                    dc.ds_exp_down     = vk.get_descriptor_set(*dc.p_exp_down,
                        {&s.routed, &s.expert_gate, down_w, &s.route_ids, &s.route_weights,
                         bank_pool, &s.expert_cache_map});
                } else {
                    if (dc.gu_fused_index >= 0) {
                        dc.p_exp_gu_fused  = &p36_exp_gu_fused[dc.gu_fused_index];
                        dc.ds_exp_gu_fused = vk.get_descriptor_set(*dc.p_exp_gu_fused,
                            {&s.expert_gate, ffn_in, &w.expert_file, &s.route_ids});
                    } else {
                        dc.p_exp_gate  = gu_pipe_sel36(w.exp_gate.type);
                        dc.p_exp_up    = gu_pipe_sel36(w.exp_up.type);
                        dc.ds_exp_gate = vk.get_descriptor_set(*dc.p_exp_gate, {&s.expert_gate, ffn_in, gate_w, &s.route_ids});
                        dc.ds_exp_up   = vk.get_descriptor_set(*dc.p_exp_up,   {&s.expert_up,   ffn_in, up_w,   &s.route_ids});
                        dc.ds_exp_silu = vk.get_descriptor_set(p36_silu, {&s.expert_gate, &s.expert_up});
                    }
                    dc.p_exp_down  = down_pipe_sel36(w.exp_down.type);
                    dc.ds_exp_down = vk.get_descriptor_set(*dc.p_exp_down,
                        {&s.routed, &s.expert_gate, down_w, &s.route_ids, &s.route_weights});
                }
            }

            if (w.has_ple) {
                if (!w.ple_key.raw && !w.ple_value.raw) {
                    dc.ds_ple_kv2 = vk.get_descriptor_set(p36_mv2_16,
                        {&s.ple_key, &s.ple_val, &s.ple_emb, &w.ple_key.b, &w.ple_value.b});
                } else {
                    dc.p_ple_key  = resolve_mv16_pipe36(w.ple_key);
                    dc.p_ple_val  = resolve_mv16_pipe36(w.ple_value);
                    dc.ds_ple_key = vk.get_descriptor_set(*dc.p_ple_key, {&s.ple_key, &s.ple_emb, &w.ple_key.b});
                    dc.ds_ple_val = vk.get_descriptor_set(*dc.p_ple_val, {&s.ple_val, &s.ple_emb, &w.ple_value.b});
                }
                dc.ds_ple_gate_norm = vk.get_descriptor_set(p36_ple_gate_norm,
                    {&s.x_hc, &s.ple_key, &s.ple_val, &w.ple_norm_key, &w.ple_norm_query, &w.ple_norm_conv});
                dc.ds_ple_conv_add  = vk.get_descriptor_set(p36_ple_conv_add,
                    {&s.x_hc, &s.ple_key, &s.ple_conv_state, &w.ple_conv1d});
            }
            dc.ds_hc_finish = vk.get_descriptor_set(p36_hc_finish,
                {&s.x_hc, &s.routed, &s.shared_out, &s.shared_scalar, &s.hc_inject});
            if (c.is_qwen4 && (l + 1) < (shd.layer_end)) {
                auto& wn = t.weights.layer[l + 1];
                if (wn.ple_slot < 0) {
                    dc.ds_hc_finish_norm = vk.get_descriptor_set(p36_hc_finish_norm,
                        {&s.x_hc, &s.routed, &s.shared_out, &s.shared_scalar, &s.hc_inject, &wn.hc_attn_norm, &s.hc_xn});
                }
            }
        }
        if (t.mtp.enabled && (int)si == t.mtp.shard) {
            auto& m = t.mtp;
            auto& w = m.layer;
            auto& dc = w.dc;
            dc.p_hc_attn_lo = w.hc_q8 ? &p36_hc_lo8 : (w.hc_w16 ? &p36_hc_lo16 : &p36_hc_lo);
            dc.p_hc_attn_gm = w.hc_q8 ? &p36_hc_gm8 : (w.hc_w16 ? &p36_hc_gm16 : &p36_hc_gm);
            dc.p_hc_ffn_lo  = dc.p_hc_attn_lo;
            dc.p_hc_ffn_gm  = dc.p_hc_attn_gm;
            dc.ds_hc_attn_norm = vk.get_descriptor_set(p36_hc_norm, {&s.x_hc, &w.hc_attn_norm, &s.hc_xn});
            dc.ds_hc_attn_lo   = vk.get_descriptor_set(*dc.p_hc_attn_lo, {&s.hc_xn, &w.hc_attn_down_inject, &s.hc_lo});
            dc.ds_hc_attn_gm   = vk.get_descriptor_set(*dc.p_hc_attn_gm, {&s.hc_xn, &w.hc_attn_up, &s.hc_lo, &s.xb, &s.hc_inject});
            dc.ds_hc_ffn_cn    = vk.get_descriptor_set(p36_hc_combine_norm, {&s.x_hc, &w.hc_ffn_norm, &s.hc_xn, &s.tmp2048, &s.hc_inject});
            dc.ds_hc_ffn_lo    = vk.get_descriptor_set(*dc.p_hc_ffn_lo, {&s.hc_xn, &w.hc_ffn_down_inject, &s.hc_lo});
            dc.ds_hc_ffn_gm    = vk.get_descriptor_set(*dc.p_hc_ffn_gm, {&s.hc_xn, &w.hc_ffn_up, &s.hc_lo, &s.xb, &s.hc_inject});
            dc.p_q = resolve_mv16_pipe36(w.q); dc.ds_q = vk.get_descriptor_set(*dc.p_q, {&s.qfull, &s.xb, &w.q.b});
            dc.p_k = resolve_mv16_pipe36(w.k); dc.ds_k = vk.get_descriptor_set(*dc.p_k, {&s.k, &s.xb, &w.k.b});
            dc.p_v = resolve_mv16_pipe36(w.v); dc.ds_v = vk.get_descriptor_set(*dc.p_v, {&s.v, &s.xb, &w.v.b});
            dc.ds_attn_prep   = vk.get_descriptor_set(p36_attn_prep,
                {&s.q, &s.qfull, &w.q_norm, &s.k, &w.k_norm, &m.key_cache, &s.v, &m.value_cache});
            dc.ds_attn_split  = vk.get_descriptor_set(p36_attn_split,
                {&s.attn, &s.attn_partial, &s.q, &s.qfull, &m.key_cache, &m.value_cache});
            dc.ds_attn_reduce = vk.get_descriptor_set(p36_attn_reduce, {&s.attn, &s.attn_partial, &s.qfull});
            dc.p_o = resolve_mv16_pipe36(w.o); dc.ds_o = vk.get_descriptor_set(*dc.p_o, {&s.tmp2048, &s.attn, &w.o.b});
            dc.ds_router_sel = vk.get_descriptor_set(p36_mv2_32,
                {&s.router_logits, &s.shared_scalar, &s.xb, &w.router.b, &w.sh_select.b});
            if (!w.sh_gate.raw && !w.sh_up.raw) {
                dc.ds_sh_gu2 = vk.get_descriptor_set(p36_mv2_16,
                    {&s.shared_gate, &s.shared_up, &s.xb, &w.sh_gate.b, &w.sh_up.b});
            } else {
                dc.p_sh_gate  = resolve_mv16_pipe36(w.sh_gate);
                dc.p_sh_up    = resolve_mv16_pipe36(w.sh_up);
                dc.ds_sh_gate = vk.get_descriptor_set(*dc.p_sh_gate, {&s.shared_gate, &s.xb, &w.sh_gate.b});
                dc.ds_sh_up   = vk.get_descriptor_set(*dc.p_sh_up,   {&s.shared_up,   &s.xb, &w.sh_up.b});
            }
            dc.ds_top8    = vk.get_descriptor_set(p36_top8,
                {&s.router_logits, &s.route_ids, &s.route_weights, &s.route_ids_real, &s.route_weights_real});
            dc.ds_sh_silu = vk.get_descriptor_set(p36_silu, {&s.shared_gate, &s.shared_up});
            dc.p_sh_down  = resolve_mv16_pipe36(w.sh_down);
            dc.ds_sh_down = vk.get_descriptor_set(*dc.p_sh_down, {&s.shared_out, &s.shared_gate, &w.sh_down.b});
            dc.gu_fused_index = (w.exp_gate.type == w.exp_up.type) ? expert_type_index36(w.exp_gate.type) : -1;
            if (dc.gu_fused_index >= 0) {
                dc.p_exp_gu_fused  = &p36_exp_gu_fused[dc.gu_fused_index];
                dc.ds_exp_gu_fused = vk.get_descriptor_set(*dc.p_exp_gu_fused,
                    {&s.expert_gate, &s.xb, &w.expert_file, &s.route_ids});
            } else {
                dc.p_exp_gate  = gu_pipe_sel36(w.exp_gate.type);
                dc.p_exp_up    = gu_pipe_sel36(w.exp_up.type);
                dc.ds_exp_gate = vk.get_descriptor_set(*dc.p_exp_gate, {&s.expert_gate, &s.xb, &w.exp_gate.b, &s.route_ids});
                dc.ds_exp_up   = vk.get_descriptor_set(*dc.p_exp_up,   {&s.expert_up,   &s.xb, &w.exp_up.b,   &s.route_ids});
                dc.ds_exp_silu = vk.get_descriptor_set(p36_silu, {&s.expert_gate, &s.expert_up});
            }
            dc.p_exp_down  = down_pipe_sel36(w.exp_down.type);
            dc.ds_exp_down = vk.get_descriptor_set(*dc.p_exp_down,
                {&s.routed, &s.expert_gate, &w.exp_down.b, &s.route_ids, &s.route_weights});
            dc.ds_hc_finish = vk.get_descriptor_set(p36_hc_finish,
                {&s.x_hc, &s.routed, &s.shared_out, &s.shared_scalar, &s.hc_inject});
            m.ds_embed     = vk.get_descriptor_set(*sdc.p_embed, {&m.emb_tmp, &shd.token.b});
            m.ds_eh_cat    = vk.get_descriptor_set(p36_mtp_eh_cat, {&m.eh_cat, &m.emb_tmp, &m.x_hc_save, &m.enorm, &m.hnorm});
            m.p_eh_proj    = resolve_mv16_pipe36(m.eh_proj);
            m.ds_eh_proj   = vk.get_descriptor_set(*m.p_eh_proj, {&s.x_hc, &m.eh_cat, &m.eh_proj.b});
            for (int st = 0; st < c.hc_streams; ++st) {
                VulkanBuffer eh_view = vk.descriptor_view(
                    m.eh_cat, (VkDeviceSize)((size_t)st * (size_t)(2 * c.dim) * sizeof(float)),
                    (VkDeviceSize)((size_t)(2 * c.dim) * sizeof(float)));
                m.ds_eh_proj_s[st] = vk.get_descriptor_set(*m.p_eh_proj, {&s.x_hc, &eh_view, &m.eh_proj.b});
            }
            m.p_head_lo    = m.hc_head_w16 ? &p36_hc_lo16 : &p36_hc_lo;
            m.p_head_gm    = m.hc_head_w16 ? &p36_hc_gm16 : &p36_hc_gm;
            m.ds_head_norm = vk.get_descriptor_set(p36_hc_norm, {&s.x_hc, &m.hc_head_norm, &s.hc_xn});
            m.ds_head_lo   = vk.get_descriptor_set(*m.p_head_lo, {&s.hc_xn, &m.hc_head_down, &s.hc_lo});
            m.ds_head_gm   = vk.get_descriptor_set(*m.p_head_gm, {&s.hc_xn, &m.hc_head_up, &s.hc_lo, &s.xb, &s.hc_inject});
        }
    }
}

static void alloc_state36(Transformer36& t) {
    auto& c = t.config;
    for (size_t si = 0; si < t.shards.size(); si++) {
        auto& shd = *t.shards[si];
        switch_device36(si);
        auto& s = shd.s;
        auto D = [&](size_t n) { return vk.create_device_buffer(n * 4); };

        s.x_hc    = D((size_t)c.dim * (size_t)c.hc_streams);
        s.x_mix   = D((size_t)c.dim);
        s.xb      = D((size_t)c.dim);
        s.tmp2048 = D((size_t)c.dim);
        s.qfull   = D(8192); s.q = D(4096); s.k = D(512); s.v = D(512);
        s.attn    = D(4096);
        s.attn_partial = D((size_t)c.heads * (size_t)FLASH_ATTN_MAX_SPLITS * (size_t)(c.head_dim + 2));

        s.gdn_y   = D(12352);
        s.z_v     = vk.descriptor_view(s.gdn_y, (VkDeviceSize)8192 * 4,  (VkDeviceSize)4096 * 4);
        s.beta_v  = vk.descriptor_view(s.gdn_y, (VkDeviceSize)12288 * 4, (VkDeviceSize)32 * 4);
        s.alpha_v = vk.descriptor_view(s.gdn_y, (VkDeviceSize)12320 * 4, (VkDeviceSize)32 * 4);
        s.core    = D(4096); s.gdn_out = D(4096);

        s.router_logits      = D(256);
        s.route_ids          = vk.create_host_buffer(8 * 4);
        s.route_weights      = vk.create_host_buffer(8 * 4);
        s.route_ids_real     = D(8);
        s.route_weights_real = D(8);
        shd.route_log_stride = std::max<size_t>(256, (size_t)vk.minStorageBufferOffsetAlignment);
        const size_t n_local_layers = (size_t)std::max(1, shd.layer_end - shd.layer_begin);
        s.route_log          = vk.create_readback_buffer((VkDeviceSize)(n_local_layers * shd.route_log_stride));
        if (s.route_log.mapped) memset(s.route_log.mapped, 0, (size_t)s.route_log.size);
        if (shd.cache_slots > 0) {
            const size_t pl_raw = (size_t)PREFILL_BATCH_MAX * (size_t)c.experts_used * sizeof(int);
            const size_t pl_al = std::max<size_t>(256, (size_t)vk.minStorageBufferOffsetAlignment);
            shd.prefill_log_stride = (pl_raw + pl_al - 1) & ~(pl_al - 1);
            s.prefill_route_log = vk.create_readback_buffer((VkDeviceSize)(n_local_layers * shd.prefill_log_stride));
            const size_t map_elems = (size_t)c.layers * (size_t)c.experts;
            s.expert_cache_map = D(map_elems);
            shd.cache_map_host.assign(map_elems, -1);
            shd.cache_freq.assign(map_elems, 0);
            shd.cache_slot_key.assign(shd.cache_slots, -1);
            shd.cache_slot_tick.assign(shd.cache_slots, 0);
            for (int ti = 0; ti < shd.cache_tier_count; ++ti) {
                shd.cache_tiers[ti].slot_key.assign(shd.cache_tiers[ti].slots, -1);
                shd.cache_tiers[ti].slot_tick.assign(shd.cache_tiers[ti].slots, 0);
                shd.cache_tiers[ti].used = 0;
            }
            shd.cache_used = 0;
            shd.pending_promotes.clear();
            vk.upload_buffer(s.expert_cache_map, shd.cache_map_host.data(),
                             (VkDeviceSize)(map_elems * sizeof(int32_t)));
        }

        s.expert_gate   = D(8 * 512); s.expert_up = D(8 * 512);
        s.routed        = D(2048);
        s.shared_gate   = D(512); s.shared_up = D(512); s.shared_out = D(2048); s.shared_scalar = D(1);
        s.hc_xn         = D((size_t)c.dim * (size_t)c.hc_streams);
        s.hc_lo         = D(260);
        s.hc_inject     = D(4);
        s.logits        = D((size_t)c.vocab);
        s.out_token     = vk.create_host_buffer(8);
        s.head_xb_host  = vk.create_host_buffer((VkDeviceSize)c.dim * sizeof(float));
        s.cand          = D(2 * ((size_t)c.vocab / 256 + 2));

        int attn_layers = 0, rec_layers = 0, staged_layers = 0, ple_layers = 0;
        for (int l = shd.layer_begin; l < shd.layer_end; l++) {
            const auto& wl = t.weights.layer[(size_t)l];
            if (wl.recurrent) ++rec_layers; else ++attn_layers;
            if (wl.expert_source == 0 && !wl.expert_converted) ++staged_layers;
            if (wl.has_ple) ++ple_layers;
        }
        shd.ple_layers = ple_layers;
        if (ple_layers > 0) {
            const size_t hist_len = (size_t)std::max(1, (c.ple_conv_kernel - 1) * c.ple_ngram_size);
            s.ple_emb        = D((size_t)c.ple_dim);
            s.ple_key        = D((size_t)c.dim * (size_t)c.hc_streams);
            s.ple_val        = D((size_t)c.dim);
            s.ple_conv_state = D((size_t)ple_layers * hist_len * (size_t)c.dim * (size_t)c.hc_streams);
            shd.ple_emb_host = vk.create_host_buffer((VkDeviceSize)((size_t)prefill_chunk_max36() * (size_t)c.ple_dim * 4));
            vk.clear_buffer(s.ple_conv_state);
        }
        const size_t kv_tok_words = (size_t)c.kv_heads * (size_t)((((c.head_dim >> 5) + 1) >> 1) + (c.head_dim >> 3));
        s.key_cache   = D((size_t)std::max(1, attn_layers) * (size_t)c.seq * kv_tok_words);
        s.value_cache = D((size_t)std::max(1, attn_layers) * (size_t)c.seq * kv_tok_words);
        s.conv_state  = D((size_t)std::max(1, rec_layers) * 3 * 8192);
        s.delta_state = D((size_t)std::max(1, rec_layers) * 32 * 128 * 128);

        if (staged_layers > 0) {
            // FIXED: size defer_result for the full router ring AND bind it via set_deferred_result().
            const size_t ring_slots = std::max<size_t>(8, vk.routerRingSize);
            s.defer_result = vk.create_host_buffer((VkDeviceSize)(ring_slots * 256));
            vk.set_deferred_result(s.defer_result);
            s.expert_gate_stage = vk.create_host_buffer(shd.expert_tensor_bytes[0] * (size_t)c.experts_used);
            s.expert_up_stage   = vk.create_host_buffer(shd.expert_tensor_bytes[1] * (size_t)c.experts_used);
            s.expert_down_stage = vk.create_host_buffer(shd.expert_tensor_bytes[2] * (size_t)c.experts_used);
            s.expert_gate_cache = vk.create_device_buffer(shd.expert_tensor_bytes[0] * (size_t)c.experts_used);
            s.expert_up_cache   = vk.create_device_buffer(shd.expert_tensor_bytes[1] * (size_t)c.experts_used);
            s.expert_down_cache = vk.create_device_buffer(shd.expert_tensor_bytes[2] * (size_t)c.experts_used);
            shd.prefetch_active = true;
        }

        // Batched prefill (M <= PREFILL_BATCH_MAX) activation scratch (~11 MiB/GPU)
        {
            auto& bs = s.b;
            const size_t B = (size_t)PREFILL_BATCH_MAX;
            bs.x_hc          = D(B * (size_t)c.dim * (size_t)c.hc_streams);
            bs.xb            = D(B * (size_t)c.dim);
            bs.tmp2048       = D(B * (size_t)c.dim);
            bs.hc_xn         = D(B * (size_t)c.dim * (size_t)c.hc_streams);
            bs.hc_lo         = D(B * 260);
            bs.hc_inject     = D(B * (size_t)c.hc_streams);
            bs.qfull         = D(B * 8192);
            bs.q             = D(B * 4096);
            bs.k             = D(B * 512);
            bs.v             = D(B * 512);
            bs.attn          = D(B * 4096);
            bs.gdn_y         = D(B * 12352);
            bs.core          = D(B * 4096);
            bs.gdn_out       = D(B * 4096);
            bs.router_logits = D(B * (size_t)c.experts);
            bs.route_ids     = D(B * (size_t)c.experts_used);
            bs.route_weights = D(B * (size_t)c.experts_used);
            bs.moe_tiles     = D(260 * 4);
            bs.moe_items     = D(B * (size_t)c.experts_used * 2);
            bs.expert_gate   = D(B * (size_t)c.experts_used * (size_t)c.expert_ff);
            bs.expert_up     = D(B * (size_t)c.experts_used * (size_t)c.expert_ff);
            bs.routed_slots  = D(B * (size_t)c.experts_used * (size_t)c.dim);
            bs.shared_gate   = D(B * (size_t)c.shared_ff);
            bs.shared_up     = D(B * (size_t)c.shared_ff);
            bs.shared_out    = D(B * (size_t)c.dim);
            bs.shared_scalar = D(B);
            if (ple_layers > 0) {
                bs.ple_emb = D(B * (size_t)c.ple_dim);
                bs.ple_key = D(B * (size_t)c.dim * (size_t)c.hc_streams);
                bs.ple_val = D(B * (size_t)c.dim);
            }
            if (si == 0) bs.tokens_host = vk.create_host_buffer(B * 4);
        }

        const size_t rows = (size_t)prefill_chunk_max36();
        const size_t rowb = boundary_row_bytes36(c);
        shd.boundary_in  = vk.create_host_buffer(rows * rowb);
        shd.boundary_out = vk.create_host_buffer(rows * rowb);

        vk.clear_buffer(s.key_cache);
        vk.clear_buffer(s.value_cache);
        vk.clear_buffer(s.conv_state);
        vk.clear_buffer(s.delta_state);
        fprintf(stderr, "[GPU %d] state: layers [%d,%d), %d attn / %d recurrent, KV %.1f MiB (Q4_0)\n",
                shd.device_index, shd.layer_begin, shd.layer_end, attn_layers, rec_layers,
                double((size_t)attn_layers * (size_t)c.seq * kv_tok_words * 2 * 4) / (1024.0 * 1024.0));
        if (t.mtp.enabled && (int)si == t.mtp.shard) {
            auto& m = t.mtp;
            s.snap_conv_state  = D((size_t)std::max(1, rec_layers) * 3 * 8192);
            s.snap_delta_state = D((size_t)std::max(1, rec_layers) * 32 * 128 * 128);
            if (ple_layers > 0) {
                const size_t hist_len = (size_t)std::max(1, (c.ple_conv_kernel - 1) * c.ple_ngram_size);
                s.snap_ple_conv_state = D((size_t)ple_layers * hist_len * (size_t)c.dim * (size_t)c.hc_streams);
            }
            m.key_cache   = D((size_t)c.seq * kv_tok_words);
            m.value_cache = D((size_t)c.seq * kv_tok_words);
            m.eh_cat      = D((size_t)c.hc_streams * (size_t)(2 * c.dim));
            m.x_hc_save   = D((size_t)c.dim * (size_t)c.hc_streams);
            m.emb_tmp     = D((size_t)c.dim);
            m.verify_tokens_host = vk.create_host_buffer((VkDeviceSize)PREFILL_BATCH_MAX * 4);
            m.verify_logits      = D((size_t)5 * (size_t)c.vocab);
            vk.clear_buffer(m.key_cache);
            vk.clear_buffer(m.value_cache);
            fprintf(stderr, "[MTP] state: KV %.2f MiB (Q4_0), rollback snapshots %.1f MiB VRAM (draft K=%d)\n",
                    double((size_t)c.seq * kv_tok_words * 2 * 4) / (1024.0 * 1024.0),
                    double(s.snap_conv_state.size + s.snap_delta_state.size + s.snap_ple_conv_state.size) / (1024.0 * 1024.0),
                    c.mtp_draft_k);
        }
    }
    build_descriptor_caches36(t);
}

static void free_transformer(Transformer36* t) {
    auto db = [](VulkanBuffer& b) { vk.destroy_buffer(b); };
    if (!t->shards.empty()) {
        for (auto& w : t->weights.layer) {
            switch_device36((size_t)w.shard);
            db(w.expert_file);
            if (w.expert_host_allocation) { free(w.expert_host_allocation); w.expert_host_allocation = nullptr; }
            if (w.exp_gate.converted) { db(w.exp_gate.b); free(w.exp_gate.converted_alloc); w.exp_gate.converted_alloc = nullptr; }
            if (w.exp_up.converted)   { db(w.exp_up.b);   free(w.exp_up.converted_alloc);   w.exp_up.converted_alloc = nullptr; }
            if (w.exp_down.converted) { db(w.exp_down.b); free(w.exp_down.converted_alloc); w.exp_down.converted_alloc = nullptr; }
            db(w.attn_norm); db(w.post_norm); db(w.q_norm); db(w.k_norm);
            db(w.hc_attn_norm); db(w.hc_attn_down_inject); db(w.hc_attn_up);
            db(w.hc_ffn_norm);  db(w.hc_ffn_down_inject);  db(w.hc_ffn_up);
            destroy_dt36(w.q); destroy_dt36(w.k); destroy_dt36(w.v); destroy_dt36(w.o);
            destroy_dt36(w.qkv); destroy_dt36(w.attn_gate); destroy_dt36(w.ssm_out);
            destroy_dt36(w.alpha); destroy_dt36(w.beta);
            destroy_dt36(w.qkv_gate_full); destroy_dt36(w.beta_alpha_full);
            destroy_dt36(w.router); destroy_dt36(w.sh_gate); destroy_dt36(w.sh_up);
            destroy_dt36(w.sh_down); destroy_dt36(w.sh_select);
            db(w.conv); db(w.dt); db(w.a); db(w.ssm_norm);
            destroy_dt36(w.ple_key); destroy_dt36(w.ple_value);
            db(w.ple_norm_key); db(w.ple_norm_query); db(w.ple_norm_conv); db(w.ple_conv1d);
        }
        for (size_t si = 0; si < t->shards.size(); si++) {
            auto& shd = *t->shards[si];
            switch_device36(si);
            db(shd.token.b); db(shd.output.b); db(shd.output_norm);
            db(shd.hc_head_norm); db(shd.hc_head_down); db(shd.hc_head_up);
            auto& s = shd.s;
            db(s.x_hc); db(s.x_mix); db(s.xb); db(s.tmp2048);
            db(s.hc_xn); db(s.hc_lo); db(s.hc_inject);
            db(s.ple_emb); db(s.ple_key); db(s.ple_val); db(s.ple_conv_state);
            db(shd.ple_emb_host);
            db(s.qfull); db(s.q); db(s.k); db(s.v); db(s.attn); db(s.attn_partial);
            db(s.gdn_y); db(s.core); db(s.gdn_out);
            db(s.router_logits); db(s.route_ids); db(s.route_weights);
            db(s.route_ids_real); db(s.route_weights_real); db(s.route_log); db(s.prefill_route_log);
            db(s.expert_gate); db(s.expert_up); db(s.routed);
            db(s.shared_gate); db(s.shared_up); db(s.shared_out); db(s.shared_scalar);
            db(s.logits); db(s.out_token); db(s.head_xb_host); db(s.cand);
            db(s.key_cache); db(s.value_cache); db(s.conv_state); db(s.delta_state);
            db(s.snap_conv_state); db(s.snap_delta_state); db(s.snap_ple_conv_state);
            db(s.expert_gate_stage); db(s.expert_up_stage); db(s.expert_down_stage);
            db(s.defer_result);
            db(s.expert_gate_cache); db(s.expert_up_cache); db(s.expert_down_cache);
            for (int bi = 0; bi < shd.cache_tier_count; ++bi) db(shd.cache_tiers[bi].pool);
            db(s.expert_vram_pool); db(s.expert_cache_map);
            db(s.b.x_hc); db(s.b.xb); db(s.b.tmp2048);
            db(s.b.hc_xn); db(s.b.hc_lo); db(s.b.hc_inject);
            db(s.b.qfull); db(s.b.q); db(s.b.k); db(s.b.v); db(s.b.attn);
            db(s.b.gdn_y); db(s.b.core); db(s.b.gdn_out);
            db(s.b.router_logits); db(s.b.route_ids); db(s.b.route_weights);
            db(s.b.moe_tiles); db(s.b.moe_items);
            db(s.b.expert_gate); db(s.b.expert_up); db(s.b.routed_slots);
            db(s.b.shared_gate); db(s.b.shared_up); db(s.b.shared_out); db(s.b.shared_scalar);
            db(s.b.ple_emb); db(s.b.ple_key); db(s.b.ple_val); db(s.b.tokens_host);
            db(shd.boundary_in); db(shd.boundary_out);
        }
        if (t->mtp.enabled) {
            switch_device36((size_t)t->mtp.shard);
            auto& m = t->mtp;
            auto& w = m.layer;
            db(w.expert_file);
            if (w.expert_host_allocation) { free(w.expert_host_allocation); w.expert_host_allocation = nullptr; }
            db(w.attn_norm); db(w.post_norm); db(w.q_norm); db(w.k_norm);
            db(w.hc_attn_norm); db(w.hc_attn_down_inject); db(w.hc_attn_up);
            db(w.hc_ffn_norm);  db(w.hc_ffn_down_inject);  db(w.hc_ffn_up);
            destroy_dt36(w.q); destroy_dt36(w.k); destroy_dt36(w.v); destroy_dt36(w.o);
            destroy_dt36(w.router); destroy_dt36(w.sh_gate); destroy_dt36(w.sh_up);
            destroy_dt36(w.sh_down); destroy_dt36(w.sh_select);
            db(m.enorm); db(m.hnorm); destroy_dt36(m.eh_proj);
            db(m.hc_head_norm); db(m.hc_head_down); db(m.hc_head_up);
            db(m.key_cache); db(m.value_cache); db(m.eh_cat); db(m.x_hc_save); db(m.emb_tmp); db(m.verify_tokens_host); db(m.verify_logits);
            m.enabled = false;
        }
        t->shards.clear();
    }
    for (size_t i = 0; i < g_devices36.size(); ++i)
        if (g_devices36[i]) g_pipes36[i].destroy(*g_devices36[i]);
    g_pipes36.clear();
    g_devices36.clear();
    for (size_t i = 0; i < t->mappings.size(); ++i)
        if (t->mappings[i] && t->mappings[i] != MAP_FAILED)
            munmap(t->mappings[i], t->mapping_sizes[i]);
#if !defined(_WIN32)
    for (int fd : t->fds) if (fd >= 0) close(fd);
    t->fds.clear();
#endif
    t->mappings.clear(); t->mapping_sizes.clear(); t->file_sizes.clear(); t->shard_data_offsets.clear();
    t->mapping = nullptr; t->mapping_size = 0; t->data_offset = 0;
}
