#pragma once

#include "qwen4_common.hpp"
#include "qwen4_tables.hpp"

// ----------------------------------------------------------------------------
// Converted F16 Routed Expert Shaders (r12, optimized: fused gate+up+SiLU,
// 2 rows/subgroup, 4-half coalesced loads, zero exp() in down)

// Bindings (5): 0=O (writes silu(gate)*up), 1=X, 2=WG, 3=WU, 4=IDS
// Grid: mat_groups_blk36(top * rows, 2)
static const char* glsl_expert_gu_f16 = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=256) in;
layout(set=0,binding=0) writeonly buffer O { float o[]; };
layout(set=0,binding=1) readonly buffer X { float x[]; };
layout(set=0,binding=2) readonly buffer WG { uint wg[]; };
layout(set=0,binding=3) readonly buffer WU { uint wu[]; };
layout(set=0,binding=4) readonly buffer IDS { int ids[]; };
layout(push_constant) uniform PC { int out_offset; int rows; int cols; int top; };
void main(){
    int z0 = (int(gl_WorkGroupID.x)*int(gl_NumSubgroups) + int(gl_SubgroupID)) * 2;
    int slot = z0 / rows;
    int row0 = z0 % rows;
    if(slot >= top) return;
    bool has1 = (row0 + 1) < rows;
    int lane = int(gl_SubgroupInvocationID), sz = int(gl_SubgroupSize);
    int eid = ids[slot];
    int words = cols >> 1;
    int b0 = (eid * rows + row0) * words;
    int b1 = b0 + words;
    float g0 = 0.0, u0 = 0.0, g1 = 0.0, u1 = 0.0;
    if((cols & 3) == 0 && has1){
        int pairs = cols >> 2;
        for(int p = lane; p < pairs; p += sz){
            int j = p << 1, xi = p << 2;
            vec2 xa = vec2(x[xi], x[xi+1]), xb = vec2(x[xi+2], x[xi+3]);
            g0 += dot(unpackHalf2x16(wg[b0+j]), xa) + dot(unpackHalf2x16(wg[b0+j+1]), xb);
            u0 += dot(unpackHalf2x16(wu[b0+j]), xa) + dot(unpackHalf2x16(wu[b0+j+1]), xb);
            g1 += dot(unpackHalf2x16(wg[b1+j]), xa) + dot(unpackHalf2x16(wg[b1+j+1]), xb);
            u1 += dot(unpackHalf2x16(wu[b1+j]), xa) + dot(unpackHalf2x16(wu[b1+j+1]), xb);
        }
    }else{
        for(int j = lane; j < words; j += sz){
            vec2 xv = vec2(x[2*j], x[2*j+1]);
            g0 += dot(unpackHalf2x16(wg[b0+j]), xv);
            u0 += dot(unpackHalf2x16(wu[b0+j]), xv);
            if(has1){
                g1 += dot(unpackHalf2x16(wg[b1+j]), xv);
                u1 += dot(unpackHalf2x16(wu[b1+j]), xv);
            }
        }
    }
    g0 = subgroupAdd(g0); u0 = subgroupAdd(u0);
    if(has1){ g1 = subgroupAdd(g1); u1 = subgroupAdd(u1); }
    if(subgroupElect()){
        o[out_offset + slot*rows + row0] = (g0 / (1.0 + exp(-g0))) * u0;
        if(has1) o[out_offset + slot*rows + row0 + 1] = (g1 / (1.0 + exp(-g1))) * u1;
    }
})";

// Bindings (5): 0=O, 1=A (pre-activated silu(gate)*up), 2=W, 3=IDS, 4=RW
// Grid: mat_groups_blk36(rows, 2)
static const char* glsl_expert_down_f16 = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=256) in;
layout(set=0,binding=0) writeonly buffer O { float o[]; };
layout(set=0,binding=1) readonly buffer A { float act[]; };
layout(set=0,binding=2) readonly buffer W { uint w[]; };
layout(set=0,binding=3) readonly buffer IDS { int ids[]; };
layout(set=0,binding=4) readonly buffer RW { float route[]; };
layout(push_constant) uniform PC { int base; int rows; int cols; int top; };
void main(){
    int row0 = (int(gl_WorkGroupID.x)*int(gl_NumSubgroups) + int(gl_SubgroupID)) * 2;
    if(row0 >= rows) return;
    bool has1 = (row0 + 1) < rows;
    int lane = int(gl_SubgroupInvocationID), sz = int(gl_SubgroupSize);
    int words = cols >> 1, pairs = cols >> 2;
    int base_w = base >> 1;
    float tot0 = 0.0, tot1 = 0.0;
    for(int slot = 0; slot < top; ++slot){
        int b0 = base_w + (ids[slot] * rows + row0) * words;
        int b1 = b0 + words;
        int ab = slot * cols;
        float s0 = 0.0, s1 = 0.0;
        if((cols & 3) == 0 && has1){
            for(int p = lane; p < pairs; p += sz){
                int j = p << 1, ai = ab + (p << 2);
                vec2 xa = vec2(act[ai], act[ai+1]), xb = vec2(act[ai+2], act[ai+3]);
                s0 += dot(unpackHalf2x16(w[b0+j]), xa) + dot(unpackHalf2x16(w[b0+j+1]), xb);
                s1 += dot(unpackHalf2x16(w[b1+j]), xa) + dot(unpackHalf2x16(w[b1+j+1]), xb);
            }
        }else{
            for(int j = lane; j < words; j += sz){
                vec2 xv = vec2(act[ab + 2*j], act[ab + 2*j + 1]);
                s0 += dot(unpackHalf2x16(w[b0+j]), xv);
                if(has1) s1 += dot(unpackHalf2x16(w[b1+j]), xv);
            }
        }
        s0 = subgroupAdd(s0);
        if(has1) s1 = subgroupAdd(s1);
        if(subgroupElect()){
            float rw = route[slot];
            tot0 += rw * s0;
            if(has1) tot1 += rw * s1;
        }
    }
    if(subgroupElect()){
        o[row0] = tot0;
        if(has1) o[row0 + 1] = tot1;
    }
})";

// ----------------------------------------------------------------------------
// Unified Block-Amortized Quant Helpers & Tables (all 13 quant formats)
//
// Defines:
//   - get_byte_w / get_u32_w / half_w / int8_w / scale_min_k4
//   - init_iq_tables() (must be called uniformly at top of main())
//   - quant_block_dot(rb, cols, lane, sz, x_base) -> 2-row friendly dot helper
//   - quant_elem_at(rb, index) -> scalar element lookup (used only by embedq)

static const char* glsl_quant_helpers_unified = R"(
#ifndef QW_BINDING
#define QW_BINDING 2
#endif
layout(set=0,binding=QW_BINDING) readonly buffer W { uint wdata[]; };
uint qw_word(int q) { return wdata[q]; }
#ifdef QW_CACHE_POOL
layout(set=0,binding=QW_POOL_BINDING) readonly buffer WPOOL { uint wpool[]; };
layout(set=0,binding=QW_MAP_BINDING)  readonly buffer CMAP  { int cmap[]; };
uint qw_word_p(int q) { return wpool[q]; }
#endif

uint byte_word(const uint z, int i) { return (z >> uint((i & 3) * 8)) & 255u; }
uint get_byte_w(int b) { return byte_word(qw_word(b >> 2), b); }
uint get_u32_w(int b) {
    int q = b >> 2, s = (b & 3) * 8;
    uint a = qw_word(q);
    return (s == 0) ? a : ((a >> uint(s)) | (qw_word(q + 1) << uint(32 - s)));
}
uint get_u16_w(int b) {
    uint w = qw_word(b >> 2);
    return ((b & 2) == 0) ? (w & 0xFFFFu) : (w >> 16u);
}
float half_w(int b) {
    uint w = qw_word(b >> 2);
    return ((b & 2) == 0) ? unpackHalf2x16(w).x : unpackHalf2x16(w).y;
}
int int8_w(int b) { int v = int(get_byte_w(b)); return (v >= 128) ? (v - 256) : v; }

void scale_min_k4(int j, int sc_base, out float d, out float m) {
    if (j < 4) {
        d = float(get_byte_w(sc_base + j) & 63u);
        m = float(get_byte_w(sc_base + j + 4) & 63u);
    } else {
        d = float((get_byte_w(sc_base + j + 4) & 15u) | ((get_byte_w(sc_base + j - 4) >> 6u) << 4u));
        m = float((get_byte_w(sc_base + j + 4) >> 4u) | ((get_byte_w(sc_base + j) >> 6u) << 4u));
    }
}

#if defined(QT_IQ2XXS)
#define QT_BLOCK_ELEMS 256
#define QT_BLOCK_BYTES 66
shared uvec2 iq_grid[256];
shared uint  iq_signs[128];
void init_iq_tables() {
    for (uint i = gl_LocalInvocationIndex; i < 256u; i += 256u) iq_grid[i] = iq2xxs_grid_const[i];
    for (uint i = gl_LocalInvocationIndex; i < 128u; i += 256u) iq_signs[i] = IQ_SIGNS[i];
    barrier();
}

#elif defined(QT_IQ2XS)
#define QT_BLOCK_ELEMS 256
#define QT_BLOCK_BYTES 74
shared uvec2 iq_grid[512];
shared uint  iq_signs[128];
void init_iq_tables() {
    for (uint i = gl_LocalInvocationIndex; i < 512u; i += 256u) iq_grid[i] = iq2xs_grid_e[i];
    for (uint i = gl_LocalInvocationIndex; i < 128u; i += 256u) iq_signs[i] = iq2xs_signs_e[i];
    barrier();
}

#elif defined(QT_IQ2S)
#define QT_BLOCK_ELEMS 256
#define QT_BLOCK_BYTES 82
shared uvec2 iq_grid[1024];
void init_iq_tables() {
    for (uint i = gl_LocalInvocationIndex; i < 1024u; i += 256u) iq_grid[i] = iq2s_grid_const[i];
    barrier();
}

#elif defined(QT_IQ3XXS)
#define QT_BLOCK_ELEMS 256
#define QT_BLOCK_BYTES 98
shared uint iq_grid[256];
shared uint iq_signs[128];
void init_iq_tables() {
    for (uint i = gl_LocalInvocationIndex; i < 256u; i += 256u) iq_grid[i] = iq3xxs_grid_const[i];
    for (uint i = gl_LocalInvocationIndex; i < 128u; i += 256u) iq_signs[i] = ksigns_iq3xxs[i];
    barrier();
}

#elif defined(QT_IQ3S)
#define QT_BLOCK_ELEMS 256
#define QT_BLOCK_BYTES 110
shared uint iq_grid[512];
void init_iq_tables() {
    for (uint i = gl_LocalInvocationIndex; i < 512u; i += 256u) iq_grid[i] = iq3s_grid_const[i];
    barrier();
}

#elif defined(QT_IQ4_XS) || defined(QT_IQ4_NL)
#if defined(QT_IQ4_XS)
#define QT_BLOCK_ELEMS 256
#define QT_BLOCK_BYTES 136
#else
#define QT_BLOCK_ELEMS 32
#define QT_BLOCK_BYTES 18
#endif
const float kv_iq4nl_f[16] = float[16](
    -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0,
       1.0,   13.0,  25.0,  38.0,  53.0,  69.0,  89.0, 113.0
);
shared float iq4nl_lut[16];
void init_iq_tables() {
    if (gl_LocalInvocationIndex < 16u) iq4nl_lut[gl_LocalInvocationIndex] = kv_iq4nl_f[gl_LocalInvocationIndex];
    barrier();
}

#elif defined(QT_Q4K)
#define QT_BLOCK_ELEMS 256
#define QT_BLOCK_BYTES 144
void init_iq_tables() {}

#elif defined(QT_Q5K)
#define QT_BLOCK_ELEMS 256
#define QT_BLOCK_BYTES 176
void init_iq_tables() {}

#elif defined(QT_Q6K)
#define QT_BLOCK_ELEMS 256
#define QT_BLOCK_BYTES 210
void init_iq_tables() {}

#elif defined(QT_Q4_0)
#define QT_BLOCK_ELEMS 32
#define QT_BLOCK_BYTES 18
void init_iq_tables() {}

#elif defined(QT_Q5_0)
#define QT_BLOCK_ELEMS 32
#define QT_BLOCK_BYTES 22
void init_iq_tables() {}

#elif defined(QT_Q8_0)
#define QT_BLOCK_ELEMS 32
#define QT_BLOCK_BYTES 34
void init_iq_tables() {}

#elif defined(QT_IQ1_M)
#define QT_BLOCK_ELEMS 256
#define QT_BLOCK_BYTES 56
shared uint iq_grid[1024];
void init_iq_tables() {
    for (uint i = gl_LocalInvocationIndex; i < 1024u; i += 256u) iq_grid[i] = iq1s_grid_p[i];
    barrier();
}

#else
#error "Unknown QT_* quant type define"
#endif
)";

// ----------------------------------------------------------------------------
// Per-block dot helpers (called with registers xa..xh already loaded so
// 2-row and 4-row fused kernels fetch x[] ONLY ONCE per block).

static const char* glsl_quant_dot_helpers = R"(
#if QT_BLOCK_ELEMS == 256
float dot8_block(int bb, int sub,
                 float x0, float x1, float x2, float x3,
                 float x4, float x5, float x6, float x7) {
#if defined(QT_IQ2XXS)
    int g = sub >> 2, l = sub & 3;
    uint a0 = get_u32_w(bb + 2 + g * 8);
    uint a1 = get_u32_w(bb + 6 + g * 8);
    float d = half_w(bb) * (0.5 + float(a1 >> 28u)) * 0.25;
    uvec2 gr = iq_grid[(a0 >> uint(l * 8)) & 255u];
    uint sn = iq_signs[(a1 >> uint(l * 7)) & 127u];
    uint gx = gr.x, gy = gr.y;
    return d * (
        float( gx         & 255u) * ((sn &   1u) != 0u ? -x0 : x0) +
        float((gx >>  8u) & 255u) * ((sn &   2u) != 0u ? -x1 : x1) +
        float((gx >> 16u) & 255u) * ((sn &   4u) != 0u ? -x2 : x2) +
        float((gx >> 24u) & 255u) * ((sn &   8u) != 0u ? -x3 : x3) +
        float( gy         & 255u) * ((sn &  16u) != 0u ? -x4 : x4) +
        float((gy >>  8u) & 255u) * ((sn &  32u) != 0u ? -x5 : x5) +
        float((gy >> 16u) & 255u) * ((sn &  64u) != 0u ? -x6 : x6) +
        float((gy >> 24u) & 255u) * ((sn & 128u) != 0u ? -x7 : x7)
    );
#elif defined(QT_IQ2XS)
    int g = sub >> 2, l = sub & 3;
    uint q = get_u16_w(bb + 2 + g * 8 + l * 2);
    uint sc = get_byte_w(bb + 66 + g);
    float d = half_w(bb) * (0.5 + float((l < 2) ? (sc & 15u) : (sc >> 4u))) * 0.25;
    uvec2 gr = iq_grid[q & 511u];
    uint sn = iq_signs[(q >> 9u) & 127u];
    uint gx = gr.x, gy = gr.y;
    return d * (
        float( gx         & 255u) * ((sn &   1u) != 0u ? -x0 : x0) +
        float((gx >>  8u) & 255u) * ((sn &   2u) != 0u ? -x1 : x1) +
        float((gx >> 16u) & 255u) * ((sn &   4u) != 0u ? -x2 : x2) +
        float((gx >> 24u) & 255u) * ((sn &   8u) != 0u ? -x3 : x3) +
        float( gy         & 255u) * ((sn &  16u) != 0u ? -x4 : x4) +
        float((gy >>  8u) & 255u) * ((sn &  32u) != 0u ? -x5 : x5) +
        float((gy >> 16u) & 255u) * ((sn &  64u) != 0u ? -x6 : x6) +
        float((gy >> 24u) & 255u) * ((sn & 128u) != 0u ? -x7 : x7)
    );
#elif defined(QT_IQ2S)
    int g = sub >> 2, l = sub & 3;
    uint q  = get_byte_w(bb + 2 + g * 4 + l);
    uint qh = get_byte_w(bb + 66 + g);
    uint gi = q | ((qh << uint(8 - 2 * l)) & 0x300u);
    uint sn = get_byte_w(bb + 34 + g * 4 + l);
    uint sc = get_byte_w(bb + 74 + g);
    float d = half_w(bb) * (0.5 + float((l < 2) ? (sc & 15u) : (sc >> 4u))) * 0.25;
    uvec2 gr = iq_grid[gi];
    uint gx = gr.x, gy = gr.y;
    return d * (
        float( gx         & 255u) * ((sn &   1u) != 0u ? -x0 : x0) +
        float((gx >>  8u) & 255u) * ((sn &   2u) != 0u ? -x1 : x1) +
        float((gx >> 16u) & 255u) * ((sn &   4u) != 0u ? -x2 : x2) +
        float((gx >> 24u) & 255u) * ((sn &   8u) != 0u ? -x3 : x3) +
        float( gy         & 255u) * ((sn &  16u) != 0u ? -x4 : x4) +
        float((gy >>  8u) & 255u) * ((sn &  32u) != 0u ? -x5 : x5) +
        float((gy >> 16u) & 255u) * ((sn &  64u) != 0u ? -x6 : x6) +
        float((gy >> 24u) & 255u) * ((sn & 128u) != 0u ? -x7 : x7)
    );
#elif defined(QT_IQ3XXS)
    int g = sub >> 2, l = sub & 3;
    uint gi01 = get_u16_w(bb + 2 + g * 8 + l * 2);
    uint aux  = get_u32_w(bb + 66 + g * 4);
    float db  = half_w(bb) * (0.5 + float(aux >> 28u)) * 0.5;
    uint ge0  = iq_grid[gi01 & 255u];
    uint ge1  = iq_grid[(gi01 >> 8u) & 255u];
    uint sn   = iq_signs[(aux >> uint(7 * l)) & 127u];
    return db * (
        float( ge0         & 255u) * ((sn &   1u) != 0u ? -x0 : x0) +
        float((ge0 >>  8u) & 255u) * ((sn &   2u) != 0u ? -x1 : x1) +
        float((ge0 >> 16u) & 255u) * ((sn &   4u) != 0u ? -x2 : x2) +
        float((ge0 >> 24u) & 255u) * ((sn &   8u) != 0u ? -x3 : x3) +
        float( ge1         & 255u) * ((sn &  16u) != 0u ? -x4 : x4) +
        float((ge1 >>  8u) & 255u) * ((sn &  32u) != 0u ? -x5 : x5) +
        float((ge1 >> 16u) & 255u) * ((sn &  64u) != 0u ? -x6 : x6) +
        float((ge1 >> 24u) & 255u) * ((sn & 128u) != 0u ? -x7 : x7)
    );
#elif defined(QT_IQ3S)
    int g = sub >> 2, l = sub & 3;
    int p = g >> 1;
    uint qp = get_u16_w(bb + 2 + g * 8 + l * 2);
    uint qh = get_byte_w(bb + 66 + p * 2 + (g & 1));
    uint sn = get_byte_w(bb + 74 + g * 4 + l);
    uint sc = get_byte_w(bb + 106 + p);
    float d = half_w(bb) * float(1u + 2u * (((g & 1) == 0) ? (sc & 15u) : (sc >> 4u)));
    uint pk0 = iq_grid[( qp        & 255u) | ((qh << uint(8 - 2 * l)) & 256u)];
    uint pk1 = iq_grid[((qp >> 8u) & 255u) | ((qh << uint(7 - 2 * l)) & 256u)];
    return d * (
        float( pk0         & 255u) * ((sn &   1u) != 0u ? -x0 : x0) +
        float((pk0 >>  8u) & 255u) * ((sn &   2u) != 0u ? -x1 : x1) +
        float((pk0 >> 16u) & 255u) * ((sn &   4u) != 0u ? -x2 : x2) +
        float((pk0 >> 24u) & 255u) * ((sn &   8u) != 0u ? -x3 : x3) +
        float( pk1         & 255u) * ((sn &  16u) != 0u ? -x4 : x4) +
        float((pk1 >>  8u) & 255u) * ((sn &  32u) != 0u ? -x5 : x5) +
        float((pk1 >> 16u) & 255u) * ((sn &  64u) != 0u ? -x6 : x6) +
        float((pk1 >> 24u) & 255u) * ((sn & 128u) != 0u ? -x7 : x7)
    );
#elif defined(QT_IQ4_XS)
    int ib = sub >> 2, h2 = sub & 3;
    uint w0 = qw_word(bb >> 2);
    float d = unpackHalf2x16(w0).x;
    uint sh = w0 >> 16u;
    int ls = (int(get_byte_w(bb + 4 + (ib >> 1)) >> uint((ib & 1) * 4)) & 0xF)
           | (int((sh >> uint(2 * ib)) & 3u) << 4);
    float ds = d * float(ls - 32);
    int qw = (bb + 8 + ib * 16 + (h2 & 1) * 8) >> 2;
    uint q0 = qw_word(qw);
    uint q1 = qw_word(qw + 1);
    uint shift = (h2 < 2) ? 0u : 4u;
    q0 >>= shift; q1 >>= shift;
    return ds * (
        iq4nl_lut[ q0         & 15u] * x0 + iq4nl_lut[(q0 >>  8u) & 15u] * x1 +
        iq4nl_lut[(q0 >> 16u) & 15u] * x2 + iq4nl_lut[(q0 >> 24u) & 15u] * x3 +
        iq4nl_lut[ q1         & 15u] * x4 + iq4nl_lut[(q1 >>  8u) & 15u] * x5 +
        iq4nl_lut[(q1 >> 16u) & 15u] * x6 + iq4nl_lut[(q1 >> 24u) & 15u] * x7
    );
#elif defined(QT_Q4K)
    int g = sub >> 3, h2 = sub & 7;
    bool low = h2 < 4;
    float sc_v, mn_v;
    scale_min_k4(2 * g + (low ? 0 : 1), bb + 4, sc_v, mn_v);
    vec2 dm = unpackHalf2x16(qw_word(bb >> 2));
    float ds = dm.x * sc_v;
    float mm = dm.y * mn_v;
    int qw = (bb + 16 + g * 32 + (h2 & 3) * 8) >> 2;
    uint q0 = qw_word(qw);
    uint q1 = qw_word(qw + 1);
    uint shift = low ? 0u : 4u;
    q0 >>= shift; q1 >>= shift;
    float qx = float( q0         & 15u) * x0 + float((q0 >>  8u) & 15u) * x1 +
               float((q0 >> 16u) & 15u) * x2 + float((q0 >> 24u) & 15u) * x3 +
               float( q1         & 15u) * x4 + float((q1 >>  8u) & 15u) * x5 +
               float((q1 >> 16u) & 15u) * x6 + float((q1 >> 24u) & 15u) * x7;
    float sx = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
    return ds * qx - mm * sx;
#elif defined(QT_Q5K)
    int g = sub >> 3, h2 = sub & 7;
    bool low = h2 < 4;
    int sc_idx = 2 * g + (low ? 0 : 1);
    float sc_v, mn_v;
    scale_min_k4(sc_idx, bb + 4, sc_v, mn_v);
    vec2 dm = unpackHalf2x16(qw_word(bb >> 2));
    float ds = dm.x * sc_v;
    float mm = dm.y * mn_v;
    int off = (h2 & 3) * 8;
    int qw = (bb + 48 + g * 32 + off) >> 2;
    int hw = (bb + 16 + off) >> 2;
    uint q0 = qw_word(qw);
    uint q1 = qw_word(qw + 1);
    uint h0 = qw_word(hw);
    uint h1 = qw_word(hw + 1);
    uint shift = low ? 0u : 4u;
    q0 >>= shift; q1 >>= shift;
    uint bm = 1u << uint(sc_idx);
    float qx =
        float(( q0         & 15u) + ((( h0         & bm) != 0u) ? 16u : 0u)) * x0 +
        float(((q0 >>  8u) & 15u) + ((((h0 >>  8u) & bm) != 0u) ? 16u : 0u)) * x1 +
        float(((q0 >> 16u) & 15u) + ((((h0 >> 16u) & bm) != 0u) ? 16u : 0u)) * x2 +
        float(((q0 >> 24u) & 15u) + ((((h0 >> 24u) & bm) != 0u) ? 16u : 0u)) * x3 +
        float(( q1         & 15u) + ((( h1         & bm) != 0u) ? 16u : 0u)) * x4 +
        float(((q1 >>  8u) & 15u) + ((((h1 >>  8u) & bm) != 0u) ? 16u : 0u)) * x5 +
        float(((q1 >> 16u) & 15u) + ((((h1 >> 16u) & bm) != 0u) ? 16u : 0u)) * x6 +
        float(((q1 >> 24u) & 15u) + ((((h1 >> 24u) & bm) != 0u) ? 16u : 0u)) * x7;
    float sx = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
    return ds * qx - mm * sx;
#elif defined(QT_Q6K)
    int n_ = sub >> 4, h2 = sub & 15;
    int s = h2 >> 2, off = (h2 & 3) * 8;
    int i = (off >= 16) ? 1 : 0;
    float ds = half_w(bb + 208) * float(int8_w(bb + 192 + n_ * 8 + i + 2 * s));
    int qlo = bb + n_ * 64 + (((s & 1) != 0) ? 32 : 0) + off;
    int qho = bb + 128 + n_ * 32 + off;
    uint ql0 = get_u32_w(qlo);
    uint ql1 = get_u32_w(qlo + 4);
    uint qh0 = get_u32_w(qho);
    uint qh1 = get_u32_w(qho + 4);
    uint lsh = (s < 2) ? 0u : 4u;
    uint hsh = uint(2 * s);
    ql0 >>= lsh; ql1 >>= lsh;
    qh0 >>= hsh; qh1 >>= hsh;
    float qx =
        float(( ql0         & 15u) | (( qh0         & 3u) << 4u)) * x0 +
        float(((ql0 >>  8u) & 15u) | (((qh0 >>  8u) & 3u) << 4u)) * x1 +
        float(((ql0 >> 16u) & 15u) | (((qh0 >> 16u) & 3u) << 4u)) * x2 +
        float(((ql0 >> 24u) & 15u) | (((qh0 >> 24u) & 3u) << 4u)) * x3 +
        float(( ql1         & 15u) | (( qh1         & 3u) << 4u)) * x4 +
        float(((ql1 >>  8u) & 15u) | (((qh1 >>  8u) & 3u) << 4u)) * x5 +
        float(((ql1 >> 16u) & 15u) | (((qh1 >> 16u) & 3u) << 4u)) * x6 +
        float(((ql1 >> 24u) & 15u) | (((qh1 >> 24u) & 3u) << 4u)) * x7;
    float sx = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
    return ds * (qx - 32.0 * sx);
#elif defined(QT_IQ1_M)
    int ib = sub >> 2, l = sub & 3;
    uint qs_b = get_byte_w(bb + sub);
    uint qh_nib = (get_byte_w(bb + 32 + (sub >> 1)) >> uint((sub & 1) * 4)) & 15u;
    uint gi = qs_b | ((qh_nib & 7u) << 8u);
    float delta = ((qh_nib & 8u) != 0u) ? -0.125 : 0.125;
    uint sw0 = get_u32_w(bb + 48);
    uint sw1 = get_u32_w(bb + 52);
    uint scale_u16 = ((sw0 >> 12u) & 0x000Fu)
                   | ((sw0 >> 24u) & 0x00F0u)
                   | ((sw1 >>  4u) & 0x0F00u)
                   | ((sw1 >> 16u) & 0xF000u);
    float d = unpackHalf2x16(scale_u16).x;
    uint sc_w = ((ib & 4) == 0) ? sw0 : sw1;
    uint sc_h = ((ib & 2) == 0) ? (sc_w & 0xFFFFu) : (sc_w >> 16u);
    uint sc_shift = uint(6 * (ib & 1) + ((l >= 2) ? 3 : 0));
    float dl = d * float(2u * ((sc_h >> sc_shift) & 7u) + 1u);
    uint gp = (iq_grid[gi >> 1u] >> ((gi & 1u) * 16u)) & 0xFFFFu;
    float qx =
        float(int( gp         & 3u) - 1) * x0 +
        float(int((gp >>  2u) & 3u) - 1) * x1 +
        float(int((gp >>  4u) & 3u) - 1) * x2 +
        float(int((gp >>  6u) & 3u) - 1) * x3 +
        float(int((gp >>  8u) & 3u) - 1) * x4 +
        float(int((gp >> 10u) & 3u) - 1) * x5 +
        float(int((gp >> 12u) & 3u) - 1) * x6 +
        float(int((gp >> 14u) & 3u) - 1) * x7;
    float sx = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
    return dl * (qx + delta * sx);
#endif
}

#if defined(QT_Q6K)
// 16 lanes per 256-elem Q6_K block: zero duplicate ql/qh loads, uniform even/odd fast paths
float dot16_q6k_eval(float d, uint qla, uint qlb, uint qh, uint sc0, uint sc1, int i,
                     vec4 x0, vec4 x1, vec4 x2, vec4 x3,
                     float sx0, float sx1, float sx2, float sx3) {
    int sh = i * 8;
    float s0 = float(bitfieldExtract(int(sc0), sh,      8));
    float s1 = float(bitfieldExtract(int(sc0), sh + 16, 8));
    float s2 = float(bitfieldExtract(int(sc1), sh,      8));
    float s3 = float(bitfieldExtract(int(sc1), sh + 16, 8));
    uint v0 = ( qla        & 0x0F0F0F0Fu) | (( qh        & 0x03030303u) << 4u);
    uint v1 = ( qlb        & 0x0F0F0F0Fu) | (((qh >> 2u) & 0x03030303u) << 4u);
    uint v2 = ((qla >> 4u) & 0x0F0F0F0Fu) | (((qh >> 4u) & 0x03030303u) << 4u);
    uint v3 = ((qlb >> 4u) & 0x0F0F0F0Fu) | (((qh >> 6u) & 0x03030303u) << 4u);
    float d0 = dot(vec4(float(v0 & 63u), float((v0 >> 8u) & 63u), float((v0 >> 16u) & 63u), float((v0 >> 24u) & 63u)), x0) - sx0;
    float d1 = dot(vec4(float(v1 & 63u), float((v1 >> 8u) & 63u), float((v1 >> 16u) & 63u), float((v1 >> 24u) & 63u)), x1) - sx1;
    float d2 = dot(vec4(float(v2 & 63u), float((v2 >> 8u) & 63u), float((v2 >> 16u) & 63u), float((v2 >> 24u) & 63u)), x2) - sx2;
    float d3 = dot(vec4(float(v3 & 63u), float((v3 >> 8u) & 63u), float((v3 >> 16u) & 63u), float((v3 >> 24u) & 63u)), x3) - sx3;
    return d * (s0 * d0 + s1 * d1 + s2 * d2 + s3 * d3);
}
float dot16_q6k_even(int bb, int n_, int qidx,
                     vec4 x0, vec4 x1, vec4 x2, vec4 x3,
                     float sx0, float sx1, float sx2, float sx3) {
    int q = bb >> 2;
    int ql_w = q + (n_ << 4) + qidx;
    uint qla = qw_word(ql_w);
    uint qlb = qw_word(ql_w + 8);
    uint qh  = qw_word(q + 32 + (n_ << 3) + qidx);
    int sc_w = q + 48 + (n_ << 1);
    uint sc0 = qw_word(sc_w);
    uint sc1 = qw_word(sc_w + 1);
    float d  = unpackHalf2x16(qw_word(q + 52)).x;
    return dot16_q6k_eval(d, qla, qlb, qh, sc0, sc1, qidx >> 2, x0, x1, x2, x3, sx0, sx1, sx2, sx3);
}
float dot16_q6k_odd(int bb, int n_, int qidx,
                    vec4 x0, vec4 x1, vec4 x2, vec4 x3,
                    float sx0, float sx1, float sx2, float sx3) {
    int q = bb >> 2;
    int ql_w = q + (n_ << 4) + qidx;
    uint qla = (qw_word(ql_w)     >> 16u) | (qw_word(ql_w + 1) << 16u);
    uint qlb = (qw_word(ql_w + 8) >> 16u) | (qw_word(ql_w + 9) << 16u);
    int qh_w = q + 32 + (n_ << 3) + qidx;
    uint qh  = (qw_word(qh_w)     >> 16u) | (qw_word(qh_w + 1) << 16u);
    int sc_w = q + 48 + (n_ << 1);
    uint sw0 = qw_word(sc_w);
    uint sw1 = qw_word(sc_w + 1);
    uint sw2 = qw_word(sc_w + 2);
    uint sc0 = (sw0 >> 16u) | (sw1 << 16u);
    uint sc1 = (sw1 >> 16u) | (sw2 << 16u);
    float d  = (n_ == 1) ? unpackHalf2x16(sw2).y : unpackHalf2x16(qw_word(q + 52)).y;
    return dot16_q6k_eval(d, qla, qlb, qh, sc0, sc1, qidx >> 2, x0, x1, x2, x3, sx0, sx1, sx2, sx3);
}
float dot16_q6k(int bb, int n_, int qidx,
                vec4 x0, vec4 x1, vec4 x2, vec4 x3,
                float sx0, float sx1, float sx2, float sx3) {
    if ((bb & 2) == 0) return dot16_q6k_even(bb, n_, qidx, x0, x1, x2, x3, sx0, sx1, sx2, sx3);
    return dot16_q6k_odd(bb, n_, qidx, x0, x1, x2, x3, sx0, sx1, sx2, sx3);
}
#endif

#elif defined(QT_Q8_0)
// 32-elem block, 4 int8 weights per lane (kept for any external caller)
float dot4_q8(int bb, int sub, float x0, float x1, float x2, float x3) {
    float d = half_w(bb);
    int q = int(get_u32_w(bb + 2 + sub * 4));
    return d * (
        float(bitfieldExtract(q,  0, 8)) * x0 +
        float(bitfieldExtract(q,  8, 8)) * x1 +
        float(bitfieldExtract(q, 16, 8)) * x2 +
        float(bitfieldExtract(q, 24, 8)) * x3
    );
}
// 4 lanes per 32-elem Q8_0 block (8 int8 weights per lane), uniform even/odd fast paths
float dot8_q8_words(float d, uint q0, uint q1, vec4 xa, vec4 xb) {
    int i0 = int(q0), i1 = int(q1);
    vec4 w0 = vec4(float(bitfieldExtract(i0,  0, 8)), float(bitfieldExtract(i0,  8, 8)),
                   float(bitfieldExtract(i0, 16, 8)), float(bitfieldExtract(i0, 24, 8)));
    vec4 w1 = vec4(float(bitfieldExtract(i1,  0, 8)), float(bitfieldExtract(i1,  8, 8)),
                   float(bitfieldExtract(i1, 16, 8)), float(bitfieldExtract(i1, 24, 8)));
    return d * (dot(w0, xa) + dot(w1, xb));
}
float dot8_q8_even(int bb, int sub, vec4 xa, vec4 xb) {
    int q = bb >> 2;
    uint wd = qw_word(q);
    float d = unpackHalf2x16(wd).x;
    int wq = q + (sub << 1);
    uint a = (sub == 0) ? wd : qw_word(wq);
    uint b = qw_word(wq + 1);
    uint c = qw_word(wq + 2);
    return dot8_q8_words(d, (a >> 16u) | (b << 16u), (b >> 16u) | (c << 16u), xa, xb);
}
float dot8_q8_odd(int bb, int sub, vec4 xa, vec4 xb) {
    int q = bb >> 2;
    float d = unpackHalf2x16(qw_word(q)).y;
    int wq = q + 1 + (sub << 1);
    return dot8_q8_words(d, qw_word(wq), qw_word(wq + 1), xa, xb);
}
float dot8_q8(int bb, int sub, vec4 xa, vec4 xb) {
    if ((bb & 2) == 0) return dot8_q8_even(bb, sub, xa, xb);
    return dot8_q8_odd(bb, sub, xa, xb);
}

#else
// 32-elem nibble block (Q4_0, Q5_0, IQ4_NL): 2 elements (sub, sub+16) per lane
float dot2_nib32(int bb, int sub, float xl, float xh) {
    float d = half_w(bb);
#if defined(QT_Q4_0)
    uint qb = get_byte_w(bb + 2 + sub);
    return d * (float(int(qb & 15u) - 8) * xl + float(int(qb >> 4u) - 8) * xh);
#elif defined(QT_Q5_0)
    uint qh = get_u32_w(bb + 2);
    uint qb = get_byte_w(bb + 6 + sub);
    int v0 = int(qb & 15u) | int(((qh >> uint(sub)) & 1u) << 4u);
    int v1 = int(qb >> 4u) | int(((qh >> uint(sub + 16)) & 1u) << 4u);
    return d * (float(v0 - 16) * xl + float(v1 - 16) * xh);
#elif defined(QT_IQ4_NL)
    uint qb = get_byte_w(bb + 2 + sub);
    return d * (iq4nl_lut[qb & 15u] * xl + iq4nl_lut[qb >> 4u] * xh);
#endif
}
#endif
)";

// ----------------------------------------------------------------------------
// 2-Row Blocked Row-Dot Loops (Wave32 & Wave64 agnostic, single X read for 2/4 rows)

static const char* glsl_quant_loops = R"(
void row_dot2(int rb0, int rb1, bool has1, int cols, int x_base,
              int lane, int sz, out float a0, out float a1) {
    a0 = 0.0; a1 = 0.0;
#if defined(QT_Q6K)
    int sub  = lane & 15;
    int n_   = sub >> 3;
    int qidx = sub & 7;
    int npb  = sz >> 4;
    int myp  = lane >> 4;
    int nb   = cols >> 8;
    int xoff = (n_ << 7) + (qidx << 2);
    int step = npb << 1;
    if (((nb & (step - 1)) == 0) && (((rb0 | rb1) & 3) == 0)) {
        for (int b0 = 0; b0 < nb; b0 += step) {
            int be = b0 + (myp << 1);
            int bo = be * QT_BLOCK_BYTES;
            int xe = x_base + (be << 8) + xoff;
            vec4 x0 = vec4(x[xe+ 0], x[xe+ 1], x[xe+ 2], x[xe+ 3]);
            vec4 x1 = vec4(x[xe+32], x[xe+33], x[xe+34], x[xe+35]);
            vec4 x2 = vec4(x[xe+64], x[xe+65], x[xe+66], x[xe+67]);
            vec4 x3 = vec4(x[xe+96], x[xe+97], x[xe+98], x[xe+99]);
            float sx0 = 32.0 * ((x0.x + x0.y) + (x0.z + x0.w));
            float sx1 = 32.0 * ((x1.x + x1.y) + (x1.z + x1.w));
            float sx2 = 32.0 * ((x2.x + x2.y) + (x2.z + x2.w));
            float sx3 = 32.0 * ((x3.x + x3.y) + (x3.z + x3.w));
            a0 += dot16_q6k_even(rb0 + bo, n_, qidx, x0, x1, x2, x3, sx0, sx1, sx2, sx3);
            if (has1) a1 += dot16_q6k_even(rb1 + bo, n_, qidx, x0, x1, x2, x3, sx0, sx1, sx2, sx3);
            int xo = xe + 256;
            vec4 y0 = vec4(x[xo+ 0], x[xo+ 1], x[xo+ 2], x[xo+ 3]);
            vec4 y1 = vec4(x[xo+32], x[xo+33], x[xo+34], x[xo+35]);
            vec4 y2 = vec4(x[xo+64], x[xo+65], x[xo+66], x[xo+67]);
            vec4 y3 = vec4(x[xo+96], x[xo+97], x[xo+98], x[xo+99]);
            float sy0 = 32.0 * ((y0.x + y0.y) + (y0.z + y0.w));
            float sy1 = 32.0 * ((y1.x + y1.y) + (y1.z + y1.w));
            float sy2 = 32.0 * ((y2.x + y2.y) + (y2.z + y2.w));
            float sy3 = 32.0 * ((y3.x + y3.y) + (y3.z + y3.w));
            a0 += dot16_q6k_odd(rb0 + bo + QT_BLOCK_BYTES, n_, qidx, y0, y1, y2, y3, sy0, sy1, sy2, sy3);
            if (has1) a1 += dot16_q6k_odd(rb1 + bo + QT_BLOCK_BYTES, n_, qidx, y0, y1, y2, y3, sy0, sy1, sy2, sy3);
        }
    } else {
        for (int b = myp; b < nb; b += npb) {
            int bo = b * QT_BLOCK_BYTES;
            int xi = x_base + (b << 8) + xoff;
            vec4 x0 = vec4(x[xi+ 0], x[xi+ 1], x[xi+ 2], x[xi+ 3]);
            vec4 x1 = vec4(x[xi+32], x[xi+33], x[xi+34], x[xi+35]);
            vec4 x2 = vec4(x[xi+64], x[xi+65], x[xi+66], x[xi+67]);
            vec4 x3 = vec4(x[xi+96], x[xi+97], x[xi+98], x[xi+99]);
            float sx0 = 32.0 * ((x0.x + x0.y) + (x0.z + x0.w));
            float sx1 = 32.0 * ((x1.x + x1.y) + (x1.z + x1.w));
            float sx2 = 32.0 * ((x2.x + x2.y) + (x2.z + x2.w));
            float sx3 = 32.0 * ((x3.x + x3.y) + (x3.z + x3.w));
            a0 += dot16_q6k(rb0 + bo, n_, qidx, x0, x1, x2, x3, sx0, sx1, sx2, sx3);
            if (has1) a1 += dot16_q6k(rb1 + bo, n_, qidx, x0, x1, x2, x3, sx0, sx1, sx2, sx3);
        }
    }
#elif QT_BLOCK_ELEMS == 256
    int sub = lane & 31;
    int npb = sz >> 5;
    int myp = lane >> 5;
    int nb  = cols >> 8;
    int c0  = sub << 3;
    for (int b = myp; b < nb; b += npb) {
        int xi = x_base + (b << 8) + c0;
        float x0 = x[xi+0], x1 = x[xi+1], x2 = x[xi+2], x3 = x[xi+3];
        float x4 = x[xi+4], x5 = x[xi+5], x6 = x[xi+6], x7 = x[xi+7];
        int bo = b * QT_BLOCK_BYTES;
        a0 += dot8_block(rb0 + bo, sub, x0, x1, x2, x3, x4, x5, x6, x7);
        if (has1) a1 += dot8_block(rb1 + bo, sub, x0, x1, x2, x3, x4, x5, x6, x7);
    }
#elif defined(QT_Q8_0)
    int sub  = lane & 3;
    int npb  = sz >> 2;
    int myp  = lane >> 2;
    int nb   = cols >> 5;
    int c0   = sub << 3;
    int step = npb << 1;
    if (((nb & (step - 1)) == 0) && (((rb0 | rb1) & 3) == 0)) {
        for (int b0 = 0; b0 < nb; b0 += step) {
            int be = b0 + (myp << 1);
            int bo = be * QT_BLOCK_BYTES;
            int xe = x_base + (be << 5) + c0;
            vec4 xa = vec4(x[xe+0], x[xe+1], x[xe+2], x[xe+3]);
            vec4 xb = vec4(x[xe+4], x[xe+5], x[xe+6], x[xe+7]);
            a0 += dot8_q8_even(rb0 + bo, sub, xa, xb);
            if (has1) a1 += dot8_q8_even(rb1 + bo, sub, xa, xb);
            int xo = xe + 32;
            vec4 ya = vec4(x[xo+0], x[xo+1], x[xo+2], x[xo+3]);
            vec4 yb = vec4(x[xo+4], x[xo+5], x[xo+6], x[xo+7]);
            a0 += dot8_q8_odd(rb0 + bo + QT_BLOCK_BYTES, sub, ya, yb);
            if (has1) a1 += dot8_q8_odd(rb1 + bo + QT_BLOCK_BYTES, sub, ya, yb);
        }
    } else {
        for (int b = myp; b < nb; b += npb) {
            int xi = x_base + (b << 5) + c0;
            vec4 xa = vec4(x[xi+0], x[xi+1], x[xi+2], x[xi+3]);
            vec4 xb = vec4(x[xi+4], x[xi+5], x[xi+6], x[xi+7]);
            int bo = b * QT_BLOCK_BYTES;
            a0 += dot8_q8(rb0 + bo, sub, xa, xb);
            if (has1) a1 += dot8_q8(rb1 + bo, sub, xa, xb);
        }
    }
#else
    int sub = lane & 15;
    int npb = sz >> 4;
    int myp = lane >> 4;
    int nb  = cols >> 5;
    for (int b = myp; b < nb; b += npb) {
        int xi = x_base + (b << 5) + sub;
        float xl = x[xi], xh = x[xi + 16];
        int bo = b * QT_BLOCK_BYTES;
        a0 += dot2_nib32(rb0 + bo, sub, xl, xh);
        if (has1) a1 += dot2_nib32(rb1 + bo, sub, xl, xh);
    }
#endif
}

void row_dot4_gu(int rg0, int rg1, int ru0, int ru1, bool has1, int cols,
                 int lane, int sz,
                 out float ag0, out float au0, out float ag1, out float au1) {
    ag0 = 0.0; au0 = 0.0; ag1 = 0.0; au1 = 0.0;
#if defined(QT_Q6K)
    int sub  = lane & 15;
    int n_   = sub >> 3;
    int qidx = sub & 7;
    int npb  = sz >> 4;
    int myp  = lane >> 4;
    int nb   = cols >> 8;
    int xoff = (n_ << 7) + (qidx << 2);
    int step = npb << 1;
    if (((nb & (step - 1)) == 0) && (((rg0 | rg1 | ru0 | ru1) & 3) == 0)) {
        for (int b0 = 0; b0 < nb; b0 += step) {
            int be = b0 + (myp << 1);
            int bo = be * QT_BLOCK_BYTES;
            int xe = (be << 8) + xoff;
            vec4 x0 = vec4(x[xe+ 0], x[xe+ 1], x[xe+ 2], x[xe+ 3]);
            vec4 x1 = vec4(x[xe+32], x[xe+33], x[xe+34], x[xe+35]);
            vec4 x2 = vec4(x[xe+64], x[xe+65], x[xe+66], x[xe+67]);
            vec4 x3 = vec4(x[xe+96], x[xe+97], x[xe+98], x[xe+99]);
            float sx0 = 32.0 * ((x0.x + x0.y) + (x0.z + x0.w));
            float sx1 = 32.0 * ((x1.x + x1.y) + (x1.z + x1.w));
            float sx2 = 32.0 * ((x2.x + x2.y) + (x2.z + x2.w));
            float sx3 = 32.0 * ((x3.x + x3.y) + (x3.z + x3.w));
            ag0 += dot16_q6k_even(rg0 + bo, n_, qidx, x0, x1, x2, x3, sx0, sx1, sx2, sx3);
            au0 += dot16_q6k_even(ru0 + bo, n_, qidx, x0, x1, x2, x3, sx0, sx1, sx2, sx3);
            if (has1) {
                ag1 += dot16_q6k_even(rg1 + bo, n_, qidx, x0, x1, x2, x3, sx0, sx1, sx2, sx3);
                au1 += dot16_q6k_even(ru1 + bo, n_, qidx, x0, x1, x2, x3, sx0, sx1, sx2, sx3);
            }
            int xo = xe + 256;
            vec4 y0 = vec4(x[xo+ 0], x[xo+ 1], x[xo+ 2], x[xo+ 3]);
            vec4 y1 = vec4(x[xo+32], x[xo+33], x[xo+34], x[xo+35]);
            vec4 y2 = vec4(x[xo+64], x[xo+65], x[xo+66], x[xo+67]);
            vec4 y3 = vec4(x[xo+96], x[xo+97], x[xo+98], x[xo+99]);
            float sy0 = 32.0 * ((y0.x + y0.y) + (y0.z + y0.w));
            float sy1 = 32.0 * ((y1.x + y1.y) + (y1.z + y1.w));
            float sy2 = 32.0 * ((y2.x + y2.y) + (y2.z + y2.w));
            float sy3 = 32.0 * ((y3.x + y3.y) + (y3.z + y3.w));
            ag0 += dot16_q6k_odd(rg0 + bo + QT_BLOCK_BYTES, n_, qidx, y0, y1, y2, y3, sy0, sy1, sy2, sy3);
            au0 += dot16_q6k_odd(ru0 + bo + QT_BLOCK_BYTES, n_, qidx, y0, y1, y2, y3, sy0, sy1, sy2, sy3);
            if (has1) {
                ag1 += dot16_q6k_odd(rg1 + bo + QT_BLOCK_BYTES, n_, qidx, y0, y1, y2, y3, sy0, sy1, sy2, sy3);
                au1 += dot16_q6k_odd(ru1 + bo + QT_BLOCK_BYTES, n_, qidx, y0, y1, y2, y3, sy0, sy1, sy2, sy3);
            }
        }
    } else {
        for (int b = myp; b < nb; b += npb) {
            int bo = b * QT_BLOCK_BYTES;
            int xi = (b << 8) + xoff;
            vec4 x0 = vec4(x[xi+ 0], x[xi+ 1], x[xi+ 2], x[xi+ 3]);
            vec4 x1 = vec4(x[xi+32], x[xi+33], x[xi+34], x[xi+35]);
            vec4 x2 = vec4(x[xi+64], x[xi+65], x[xi+66], x[xi+67]);
            vec4 x3 = vec4(x[xi+96], x[xi+97], x[xi+98], x[xi+99]);
            float sx0 = 32.0 * ((x0.x + x0.y) + (x0.z + x0.w));
            float sx1 = 32.0 * ((x1.x + x1.y) + (x1.z + x1.w));
            float sx2 = 32.0 * ((x2.x + x2.y) + (x2.z + x2.w));
            float sx3 = 32.0 * ((x3.x + x3.y) + (x3.z + x3.w));
            ag0 += dot16_q6k(rg0 + bo, n_, qidx, x0, x1, x2, x3, sx0, sx1, sx2, sx3);
            au0 += dot16_q6k(ru0 + bo, n_, qidx, x0, x1, x2, x3, sx0, sx1, sx2, sx3);
            if (has1) {
                ag1 += dot16_q6k(rg1 + bo, n_, qidx, x0, x1, x2, x3, sx0, sx1, sx2, sx3);
                au1 += dot16_q6k(ru1 + bo, n_, qidx, x0, x1, x2, x3, sx0, sx1, sx2, sx3);
            }
        }
    }
#elif QT_BLOCK_ELEMS == 256
    int sub = lane & 31;
    int npb = sz >> 5;
    int myp = lane >> 5;
    int nb  = cols >> 8;
    int c0  = sub << 3;
    for (int b = myp; b < nb; b += npb) {
        int xi = (b << 8) + c0;
        float x0 = x[xi+0], x1 = x[xi+1], x2 = x[xi+2], x3 = x[xi+3];
        float x4 = x[xi+4], x5 = x[xi+5], x6 = x[xi+6], x7 = x[xi+7];
        int bo = b * QT_BLOCK_BYTES;
        ag0 += dot8_block(rg0 + bo, sub, x0, x1, x2, x3, x4, x5, x6, x7);
        au0 += dot8_block(ru0 + bo, sub, x0, x1, x2, x3, x4, x5, x6, x7);
        if (has1) {
            ag1 += dot8_block(rg1 + bo, sub, x0, x1, x2, x3, x4, x5, x6, x7);
            au1 += dot8_block(ru1 + bo, sub, x0, x1, x2, x3, x4, x5, x6, x7);
        }
    }
#elif defined(QT_Q8_0)
    int sub  = lane & 3;
    int npb  = sz >> 2;
    int myp  = lane >> 2;
    int nb   = cols >> 5;
    int c0   = sub << 3;
    int step = npb << 1;
    if (((nb & (step - 1)) == 0) && (((rg0 | rg1 | ru0 | ru1) & 3) == 0)) {
        for (int b0 = 0; b0 < nb; b0 += step) {
            int be = b0 + (myp << 1);
            int bo = be * QT_BLOCK_BYTES;
            int xe = (be << 5) + c0;
            vec4 xa = vec4(x[xe+0], x[xe+1], x[xe+2], x[xe+3]);
            vec4 xb = vec4(x[xe+4], x[xe+5], x[xe+6], x[xe+7]);
            ag0 += dot8_q8_even(rg0 + bo, sub, xa, xb);
            au0 += dot8_q8_even(ru0 + bo, sub, xa, xb);
            if (has1) {
                ag1 += dot8_q8_even(rg1 + bo, sub, xa, xb);
                au1 += dot8_q8_even(ru1 + bo, sub, xa, xb);
            }
            int xo = xe + 32;
            vec4 ya = vec4(x[xo+0], x[xo+1], x[xo+2], x[xo+3]);
            vec4 yb = vec4(x[xo+4], x[xo+5], x[xo+6], x[xo+7]);
            ag0 += dot8_q8_odd(rg0 + bo + QT_BLOCK_BYTES, sub, ya, yb);
            au0 += dot8_q8_odd(ru0 + bo + QT_BLOCK_BYTES, sub, ya, yb);
            if (has1) {
                ag1 += dot8_q8_odd(rg1 + bo + QT_BLOCK_BYTES, sub, ya, yb);
                au1 += dot8_q8_odd(ru1 + bo + QT_BLOCK_BYTES, sub, ya, yb);
            }
        }
    } else {
        for (int b = myp; b < nb; b += npb) {
            int xi = (b << 5) + c0;
            vec4 xa = vec4(x[xi+0], x[xi+1], x[xi+2], x[xi+3]);
            vec4 xb = vec4(x[xi+4], x[xi+5], x[xi+6], x[xi+7]);
            int bo = b * QT_BLOCK_BYTES;
            ag0 += dot8_q8(rg0 + bo, sub, xa, xb);
            au0 += dot8_q8(ru0 + bo, sub, xa, xb);
            if (has1) {
                ag1 += dot8_q8(rg1 + bo, sub, xa, xb);
                au1 += dot8_q8(ru1 + bo, sub, xa, xb);
            }
        }
    }
#else
    int sub = lane & 15;
    int npb = sz >> 4;
    int myp = lane >> 4;
    int nb  = cols >> 5;
    for (int b = myp; b < nb; b += npb) {
        int xi = (b << 5) + sub;
        float xl = x[xi], xh = x[xi + 16];
        int bo = b * QT_BLOCK_BYTES;
        ag0 += dot2_nib32(rg0 + bo, sub, xl, xh);
        au0 += dot2_nib32(ru0 + bo, sub, xl, xh);
        if (has1) {
            ag1 += dot2_nib32(rg1 + bo, sub, xl, xh);
            au1 += dot2_nib32(ru1 + bo, sub, xl, xh);
        }
    }
#endif
}
)";

// ----------------------------------------------------------------------------
// Shader Entry-Point Bodies (Static Matvec, Unfused GU, Fused GU+SiLU, Down, Embed)

// Static quantized matvec (2 rows/subgroup). Bindings (3): 0=O, 1=X, 2=W
static const char* glsl_quant_static_mv_body = R"(
layout(local_size_x=256) in;
layout(set=0,binding=0) buffer O { float o[]; };
layout(set=0,binding=1) readonly buffer X { float x[]; };
layout(push_constant) uniform PC { int k; int n; int accum; int out_offset; int base_byte; int block_bytes; int block_elems; };
%%LOOPS%%
void main(){
    init_iq_tables();
    int row0 = (int(gl_WorkGroupID.x)*int(gl_NumSubgroups) + int(gl_SubgroupID)) * 2;
    if(row0 >= n) return;
    bool has1 = (row0 + 1) < n;
    int lane = int(gl_SubgroupInvocationID), sz = int(gl_SubgroupSize);
    int stride = (k / QT_BLOCK_ELEMS) * QT_BLOCK_BYTES;
    int rb0 = base_byte + row0 * stride;
    float v0, v1;
    row_dot2(rb0, rb0 + stride, has1, k, 0, lane, sz, v0, v1);
    v0 = subgroupAdd(v0);
    if(has1) v1 = subgroupAdd(v1);
    if(subgroupElect()){
        o[out_offset + row0] = (accum != 0 ? o[out_offset + row0] : 0.0) + v0;
        if(has1) o[out_offset + row0 + 1] = (accum != 0 ? o[out_offset + row0 + 1] : 0.0) + v1;
    }
}
)";

// Unfused expert gate/up (2 rows/subgroup, used for staged or mixed-quant layers).
// Bindings (4): 0=O, 1=X, 2=W, 3=IDS
static const char* glsl_quant_expert_gu_body = R"(
layout(local_size_x=256) in;
layout(set=0,binding=0) writeonly buffer O { float outv[]; };
layout(set=0,binding=1) readonly buffer X { float x[]; };
layout(set=0,binding=3) readonly buffer IDS { int ids[]; };
layout(push_constant) uniform PC { int base_byte; int rows; int cols; int top; };
%%LOOPS%%
void main(){
    init_iq_tables();
    int z0 = (int(gl_WorkGroupID.x)*int(gl_NumSubgroups) + int(gl_SubgroupID)) * 2;
    int slot = z0 / rows, row0 = z0 % rows;
    if(slot >= top) return;
    bool has1 = (row0 + 1) < rows;
    int lane = int(gl_SubgroupInvocationID), sz = int(gl_SubgroupSize);
    int stride = (cols / QT_BLOCK_ELEMS) * QT_BLOCK_BYTES;
    int rb0 = base_byte + (ids[slot] * rows + row0) * stride;
    float v0, v1;
    row_dot2(rb0, rb0 + stride, has1, cols, 0, lane, sz, v0, v1);
    v0 = subgroupAdd(v0);
    if(has1) v1 = subgroupAdd(v1);
    if(subgroupElect()){
        outv[slot * rows + row0] = v0;
        if(has1) outv[slot * rows + row0 + 1] = v1;
    }
}
)";

// Fused expert gate+up+SiLU (2 rows/subgroup -> 4 weight rows per X fetch).
// Writes silu(gate)*up directly to O (binding 0); eliminates up write + down exp().
// Bindings (4): 0=O, 1=X, 2=W, 3=IDS
static const char* glsl_quant_expert_gu_fused_body = R"(
layout(local_size_x=256) in;
layout(set=0,binding=0) writeonly buffer O { float outv[]; };
layout(set=0,binding=1) readonly buffer X { float x[]; };
layout(set=0,binding=3) readonly buffer IDS { int ids[]; };
layout(push_constant) uniform PC { int base_gate; int base_up; int rows; int cols; int top; };
%%LOOPS%%
void main(){
    init_iq_tables();
    int z0 = (int(gl_WorkGroupID.x)*int(gl_NumSubgroups) + int(gl_SubgroupID)) * 2;
    int slot = z0 / rows, row0 = z0 % rows;
    if(slot >= top) return;
    bool has1 = (row0 + 1) < rows;
    int lane = int(gl_SubgroupInvocationID), sz = int(gl_SubgroupSize);
    int stride = (cols / QT_BLOCK_ELEMS) * QT_BLOCK_BYTES;
    int off = (ids[slot] * rows + row0) * stride;
    float g0, u0, g1, u1;
    row_dot4_gu(base_gate + off, base_gate + off + stride,
                base_up + off,   base_up + off + stride,
                has1, cols, lane, sz, g0, u0, g1, u1);
    g0 = subgroupAdd(g0); u0 = subgroupAdd(u0);
    if(has1){ g1 = subgroupAdd(g1); u1 = subgroupAdd(u1); }
    if(subgroupElect()){
        outv[slot * rows + row0] = (g0 / (1.0 + exp(-g0))) * u0;
        if(has1) outv[slot * rows + row0 + 1] = (g1 / (1.0 + exp(-g1))) * u1;
    }
}
)";

// Expert down projection (2 rows/subgroup, reads pre-activated silu(gate)*up).
// Zero exp() calls, 5 bindings: 0=O, 1=X (pre-activated expert_gate), 2=W, 3=IDS, 4=RW.
static const char* glsl_quant_expert_down_body = R"(
layout(local_size_x=256) in;
layout(set=0,binding=0) writeonly buffer O { float outv[]; };
layout(set=0,binding=1) readonly buffer X { float x[]; };
layout(set=0,binding=3) readonly buffer IDS { int ids[]; };
layout(set=0,binding=4) readonly buffer RW { float route[]; };
layout(push_constant) uniform PC { int base_byte; int rows; int cols; int top; };
%%LOOPS%%
void main(){
    init_iq_tables();
    int row0 = (int(gl_WorkGroupID.x)*int(gl_NumSubgroups) + int(gl_SubgroupID)) * 2;
    if(row0 >= rows) return;
    bool has1 = (row0 + 1) < rows;
    int lane = int(gl_SubgroupInvocationID), sz = int(gl_SubgroupSize);
    int stride = (cols / QT_BLOCK_ELEMS) * QT_BLOCK_BYTES;
    float tot0 = 0.0, tot1 = 0.0;
    for(int slot = 0; slot < top; ++slot){
        int rb0 = base_byte + (ids[slot] * rows + row0) * stride;
        float s0, s1;
        row_dot2(rb0, rb0 + stride, has1, cols, slot * cols, lane, sz, s0, s1);
        float rw = route[slot];
        tot0 += rw * s0;
        if(has1) tot1 += rw * s1;
    }
    tot0 = subgroupAdd(tot0);
    if(has1) tot1 = subgroupAdd(tot1);
    if(subgroupElect()){
        outv[row0] = tot0;
        if(has1) outv[row0 + 1] = tot1;
    }
}
)";

// Cache-aware fused expert gate+up+SiLU (6 bindings: 0=O, 1=X, 2=W, 3=IDS, 4=WPOOL, 5=CMAP)
static const char* glsl_quant_expert_gu_fused_c_body = R"(
layout(local_size_x=256) in;
layout(set=0,binding=0) writeonly buffer O { float outv[]; };
layout(set=0,binding=1) readonly buffer X { float x[]; };
layout(set=0,binding=3) readonly buffer IDS { int ids[]; };
layout(push_constant) uniform PC {
    int base_gate; int base_up; int rows; int cols; int top;
    int cmap_base; int slot_bytes; int pool_off_gate; int pool_off_up;
};
%%LOOPS%%
void main(){
    init_iq_tables();
    int z0 = (int(gl_WorkGroupID.x)*int(gl_NumSubgroups) + int(gl_SubgroupID)) * 2;
    int slot = z0 / rows, row0 = z0 % rows;
    if(slot >= top) return;
    bool has1 = (row0 + 1) < rows;
    int lane = int(gl_SubgroupInvocationID), sz = int(gl_SubgroupSize);
    int stride = (cols / QT_BLOCK_ELEMS) * QT_BLOCK_BYTES;
    int eid = ids[slot];
    if(eid < 0) return;
    int cslot = cmap[cmap_base + eid];
    if(slot_bytes < 0 && cslot < 0) return;
    int sbytes = abs(slot_bytes);
    float g0, u0, g1, u1;
    if(cslot >= 0){
        int pb = cslot * sbytes;
        int rg0 = pb + pool_off_gate + row0 * stride;
        int ru0 = pb + pool_off_up   + row0 * stride;
        p_row_dot4_gu(rg0, rg0 + stride, ru0, ru0 + stride,
                      has1, cols, lane, sz, g0, u0, g1, u1);
    }else{
        int off = (eid * rows + row0) * stride;
        int rg0 = base_gate + off;
        int ru0 = base_up   + off;
        row_dot4_gu(rg0, rg0 + stride, ru0, ru0 + stride,
                    has1, cols, lane, sz, g0, u0, g1, u1);
    }
    g0 = subgroupAdd(g0); u0 = subgroupAdd(u0);
    if(has1){ g1 = subgroupAdd(g1); u1 = subgroupAdd(u1); }
    if(subgroupElect()){
        outv[slot * rows + row0] = (g0 / (1.0 + exp(-g0))) * u0;
        if(has1) outv[slot * rows + row0 + 1] = (g1 / (1.0 + exp(-g1))) * u1;
    }
}
)";

// Cache-aware expert down projection (7 bindings: 0=O, 1=X, 2=W, 3=IDS, 4=RW, 5=WPOOL, 6=CMAP)
static const char* glsl_quant_expert_down_c_body = R"(
layout(local_size_x=256) in;
layout(set=0,binding=0) writeonly buffer O { float outv[]; };
layout(set=0,binding=1) readonly buffer X { float x[]; };
layout(set=0,binding=3) readonly buffer IDS { int ids[]; };
layout(set=0,binding=4) readonly buffer RW { float route[]; };
layout(push_constant) uniform PC {
    int base_byte; int rows; int cols; int top;
    int cmap_base; int slot_bytes; int pool_off_down; int unused;
};
%%LOOPS%%
void main(){
    init_iq_tables();
    int row0 = (int(gl_WorkGroupID.x)*int(gl_NumSubgroups) + int(gl_SubgroupID)) * 2;
    if(row0 >= rows) return;
    bool has1 = (row0 + 1) < rows;
    int lane = int(gl_SubgroupInvocationID), sz = int(gl_SubgroupSize);
    int stride = (cols / QT_BLOCK_ELEMS) * QT_BLOCK_BYTES;
    float tot0 = 0.0, tot1 = 0.0;
    for(int slot = 0; slot < top; ++slot){
        int eid = ids[slot];
        if(eid < 0) continue;
        int cslot = cmap[cmap_base + eid];
        if(slot_bytes < 0 && cslot < 0) continue;
        int sbytes = abs(slot_bytes);
        float s0, s1;
        if(cslot >= 0){
            int rb0 = cslot * sbytes + pool_off_down + row0 * stride;
            p_row_dot2(rb0, rb0 + stride, has1, cols, slot * cols, lane, sz, s0, s1);
        }else{
            int rb0 = base_byte + (eid * rows + row0) * stride;
            row_dot2(rb0, rb0 + stride, has1, cols, slot * cols, lane, sz, s0, s1);
        }
        float rw = route[slot];
        tot0 += rw * s0;
        if(has1) tot1 += rw * s1;
    }
    tot0 = subgroupAdd(tot0);
    if(has1) tot1 = subgroupAdd(tot1);
    if(subgroupElect()){
        outv[row0] = tot0;
        if(has1) outv[row0 + 1] = tot1;
    }
}
)";

// Scalar element decoder for token embedding lookup (all 13 quant formats).
// Bindings (2): 0=O, 1=W (via #define QW_BINDING 1).
static const char* glsl_quant_embed_body = R"(
layout(local_size_x=256) in;
layout(set=0,binding=0) writeonly buffer O { float o[]; };
layout(push_constant) uniform PC { int k; int n; int accum; int out_offset; int base_byte; int block_bytes; int block_elems; };
float elem_at(int rb, int c){
    int blk = c / QT_BLOCK_ELEMS;
    int within = c - blk * QT_BLOCK_ELEMS;
    int bb = rb + blk * QT_BLOCK_BYTES;
#if defined(QT_Q8_0)
    return half_w(bb) * float(int8_w(bb + 2 + within));
#elif defined(QT_Q4_0)
    int qidx = (within < 16) ? within : (within - 16);
    uint q = get_byte_w(bb + 2 + qidx);
    int nib = (within < 16) ? int(q & 15u) : int(q >> 4u);
    return half_w(bb) * float(nib - 8);
#elif defined(QT_Q5_0)
    uint qh = get_u32_w(bb + 2);
    int qidx = (within < 16) ? within : (within - 16);
    uint q = get_byte_w(bb + 6 + qidx);
    int nib = (within < 16) ? int(q & 15u) : int(q >> 4u);
    int v = nib | int(((qh >> uint(within)) & 1u) << 4u);
    return half_w(bb) * float(v - 16);
#elif defined(QT_IQ4_NL)
    int qidx = (within < 16) ? within : (within - 16);
    uint q = get_byte_w(bb + 2 + qidx);
    int nib = (within < 16) ? int(q & 15u) : int(q >> 4u);
    return half_w(bb) * iq4nl_lut[nib];
#elif defined(QT_IQ4_XS)
    int ib = within >> 5, j = within & 31;
    uint sh = get_byte_w(bb + 2) | (get_byte_w(bb + 3) << 8u);
    int ls = (int(get_byte_w(bb + 4 + (ib >> 1)) >> uint((ib & 1) * 4)) & 0xF)
           | (int((sh >> uint(2 * ib)) & 3u) << 4);
    uint q = get_byte_w(bb + 8 + ib * 16 + (j & 15));
    int nib = (j < 16) ? int(q & 15u) : int(q >> 4u);
    return half_w(bb) * float(ls - 32) * iq4nl_lut[nib];
#elif defined(QT_Q4K)
    int g = within >> 6, l = within & 63;
    float s1, m1, s2, m2;
    scale_min_k4(2 * g, bb + 4, s1, m1);
    scale_min_k4(2 * g + 1, bb + 4, s2, m2);
    if(l < 32) return half_w(bb) * s1 * float(get_byte_w(bb + 16 + g*32 + l) & 15u) - half_w(bb + 2) * m1;
    return half_w(bb) * s2 * float(get_byte_w(bb + 16 + g*32 + l - 32) >> 4u) - half_w(bb + 2) * m2;
#elif defined(QT_Q5K)
    int g = within >> 6, l = within & 63;
    float s1, m1, s2, m2;
    scale_min_k4(2 * g, bb + 4, s1, m1);
    scale_min_k4(2 * g + 1, bb + 4, s2, m2);
    if(l < 32){
        int a = int(get_byte_w(bb + 48 + g*32 + l) & 15u);
        if((get_byte_w(bb + 16 + l) & (1u << uint(2*g))) != 0u) a += 16;
        return half_w(bb) * s1 * float(a) - half_w(bb + 2) * m1;
    }
    int b = int(get_byte_w(bb + 48 + g*32 + l - 32) >> 4u);
    if((get_byte_w(bb + 16 + l - 32) & (1u << uint(2*g + 1))) != 0u) b += 16;
    return half_w(bb) * s2 * float(b) - half_w(bb + 2) * m2;
#elif defined(QT_Q6K)
    int n_ = within >> 7, m_ = within & 127, l = m_ & 31, s = m_ >> 5, i = l >> 4;
    uint ql = get_byte_w(bb + n_*64 + (((s & 1) != 0) ? 32 : 0) + l);
    uint qh = get_byte_w(bb + 128 + n_*32 + l);
    int v = ((s < 2) ? int(ql & 15u) : int(ql >> 4u)) | int(((qh >> uint(2*s)) & 3u) << 4u);
    return half_w(bb + 208) * float(int8_w(bb + 192 + n_*8 + i + 2*s)) * float(v - 32);
#elif defined(QT_IQ2XXS)
    int g = within >> 5, l = (within >> 3) & 3, j = within & 7;
    uint a0 = get_u32_w(bb + 2 + g*8), a1 = get_u32_w(bb + 6 + g*8);
    float d = half_w(bb) * (0.5 + float(a1 >> 28u)) * 0.25;
    uvec2 gr = iq_grid[(a0 >> uint(l*8)) & 255u];
    uint v = (((j < 4) ? gr.x : gr.y) >> uint((j & 3) * 8)) & 255u;
    uint sn = iq_signs[(a1 >> uint(l*7)) & 127u];
    return d * float(v) * (((sn & (1u << uint(j))) != 0u) ? -1.0 : 1.0);
#elif defined(QT_IQ2XS)
    int g = within >> 5, l = (within >> 3) & 3, j = within & 7;
    int qoff = bb + 2 + g*8 + l*2;
    uint q = get_byte_w(qoff) | (get_byte_w(qoff + 1) << 8u);
    uint sc = get_byte_w(bb + 66 + g);
    float d = half_w(bb) * (0.5 + float((l < 2) ? (sc & 15u) : (sc >> 4u))) * 0.25;
    uvec2 gr = iq_grid[q & 511u];
    uint v = (((j < 4) ? gr.x : gr.y) >> uint((j & 3) * 8)) & 255u;
    uint sn = iq_signs[(q >> 9u) & 127u];
    return d * float(v) * (((sn & (1u << uint(j))) != 0u) ? -1.0 : 1.0);
#elif defined(QT_IQ2S)
    int g = within >> 5, l = (within >> 3) & 3, j = within & 7;
    uint q = get_byte_w(bb + 2 + g*4 + l);
    uint qh = get_byte_w(bb + 66 + g);
    uint gi = q | ((qh << uint(8 - 2*l)) & 0x300u);
    uint sn = get_byte_w(bb + 34 + g*4 + l);
    uint sc = get_byte_w(bb + 74 + g);
    float d = half_w(bb) * (0.5 + float((l < 2) ? (sc & 15u) : (sc >> 4u))) * 0.25;
    uvec2 gr = iq_grid[gi];
    uint v = (((j < 4) ? gr.x : gr.y) >> uint((j & 3) * 8)) & 255u;
    return d * float(v) * (((sn & (1u << uint(j))) != 0u) ? -1.0 : 1.0);
#elif defined(QT_IQ3XXS)
    int g = within >> 5, l = (within >> 3) & 3, j = within & 7;
    uint gi = get_byte_w(bb + 2 + g*8 + (within & 31) / 4);
    uint ge = iq_grid[gi];
    uint mag = (ge >> uint((within & 3) * 8)) & 255u;
    uint aux = get_u32_w(bb + 66 + g*4);
    float db = half_w(bb) * (0.5 + float(aux >> 28u)) * 0.5;
    uint sn = iq_signs[(aux >> uint(7*l)) & 127u];
    return db * float(mag) * (((sn & (1u << uint(j))) != 0u) ? -1.0 : 1.0);
#elif defined(QT_IQ3S)
    int g = within >> 5, l = (within >> 3) & 3, j = within & 7;
    int p = g >> 1;
    uint qh = get_byte_w(bb + 66 + p*2 + (g & 1));
    int qb = bb + 2 + g*8;
    uint gi = (j < 4) ? (get_byte_w(qb + 2*l) | ((qh << uint(8 - 2*l)) & 256u))
                      : (get_byte_w(qb + 2*l + 1) | ((qh << uint(7 - 2*l)) & 256u));
    uint v = (iq_grid[gi] >> uint((j & 3) * 8)) & 255u;
    uint sn = get_byte_w(bb + 74 + g*4 + l);
    uint sc = get_byte_w(bb + 106 + p);
    float d = half_w(bb) * float(1u + 2u * (((g & 1) == 0) ? (sc & 15u) : (sc >> 4u)));
    return d * float(v) * (((sn & (1u << uint(j))) != 0u) ? -1.0 : 1.0);
#elif defined(QT_IQ1_M)
    int sub = within >> 3, j = within & 7, ib = sub >> 2, l = sub & 3;
    uint qs_b = get_byte_w(bb + sub);
    uint qh_nib = (get_byte_w(bb + 32 + (sub >> 1)) >> uint((sub & 1) * 4)) & 15u;
    uint gi = qs_b | ((qh_nib & 7u) << 8u);
    float delta = ((qh_nib & 8u) != 0u) ? -0.125 : 0.125;
    uint sw0 = get_u32_w(bb + 48), sw1 = get_u32_w(bb + 52);
    uint scale_u16 = ((sw0 >> 12u) & 0x000Fu) | ((sw0 >> 24u) & 0x00F0u)
                   | ((sw1 >>  4u) & 0x0F00u) | ((sw1 >> 16u) & 0xF000u);
    float d = unpackHalf2x16(scale_u16).x;
    uint sc_w = ((ib & 4) == 0) ? sw0 : sw1;
    uint sc_h = ((ib & 2) == 0) ? (sc_w & 0xFFFFu) : (sc_w >> 16u);
    uint sc_shift = uint(6 * (ib & 1) + ((l >= 2) ? 3 : 0));
    float dl = d * float(2u * ((sc_h >> sc_shift) & 7u) + 1u);
    uint gp = (iq_grid[gi >> 1u] >> ((gi & 1u) * 16u)) & 0xFFFFu;
    return dl * (float(int((gp >> uint(j * 2)) & 3u) - 1) + delta);
#endif
}
void main(){
    init_iq_tables();
    int i = int(gl_GlobalInvocationID.x);
    if(i < k * accum){
        int stride = (k / QT_BLOCK_ELEMS) * QT_BLOCK_BYTES;
        o[i] = elem_at(base_byte + n * stride, i % k);
    }
}
)";

// ----------------------------------------------------------------------------
// Unified Shader Builder

static const char* qt_define_for_type36(uint32_t ty) {
    switch (ty) {
        case GGML_TYPE_Q4_0:    return "QT_Q4_0";
        case GGML_TYPE_Q5_0:    return "QT_Q5_0";
        case GGML_TYPE_Q8_0:    return "QT_Q8_0";
        case GGML_TYPE_Q4_K:    return "QT_Q4K";
        case GGML_TYPE_Q5_K:    return "QT_Q5K";
        case GGML_TYPE_Q6_K:    return "QT_Q6K";
        case GGML_TYPE_IQ4_NL:  return "QT_IQ4_NL";
        case GGML_TYPE_IQ4_XS:  return "QT_IQ4_XS";
        case GGML_TYPE_IQ2_XS:  return "QT_IQ2XS";
        case GGML_TYPE_IQ2_XXS: return "QT_IQ2XXS";
        case GGML_TYPE_IQ2_S:   return "QT_IQ2S";
        case GGML_TYPE_IQ3_XXS: return "QT_IQ3XXS";
        case GGML_TYPE_IQ3_S:   return "QT_IQ3S";
        case GGML_TYPE_IQ1_M:   return "QT_IQ1_M";
        default:                return nullptr;
    }
}

static bool qt_needs_iq_tables_file36(uint32_t ty) {
    return ty == GGML_TYPE_IQ2_XXS || ty == GGML_TYPE_IQ2_S ||
           ty == GGML_TYPE_IQ3_XXS || ty == GGML_TYPE_IQ3_S;
}

static const std::string& build_iq1s_glsl_table36() {
    static const std::string tbl = []() {
        auto pack16 = [](int idx) -> uint32_t {
            uint64_t w = iq1s_grid_36[idx];
            uint32_t p = 0;
            for (int j = 0; j < 8; ++j) {
                int8_t v = (int8_t)((w >> (j * 8)) & 0xFFu);
                if (v < -1 || v > 1) throw std::runtime_error("iq1s_grid_36 value out of {-1,0,1}");
                p |= ((uint32_t)(v + 1)) << (j * 2);
            }
            return p;
        };
        std::string s = "const uint iq1s_grid_p[1024] = uint[1024](\n";
        char buf[32];
        for (int i = 0; i < 1024; ++i) {
            uint32_t w32 = pack16(2 * i) | (pack16(2 * i + 1) << 16);
            snprintf(buf, sizeof(buf), "%uu%s", w32, (i == 1023) ? "" : ((i & 7) == 7 ? ",\n" : ","));
            s += buf;
        }
        s += "\n);\n";
        return s;
    }();
    return tbl;
}

static std::string build_unified_quant_shader36(const std::string& iq_tables,
                                                const char* body,
                                                uint32_t ty,
                                                bool use_subgroups,
                                                int w_binding = 2,
                                                int pool_binding = -1,
                                                int map_binding = -1) {
    const char* def = qt_define_for_type36(ty);
    if (!def) throw std::runtime_error("unsupported quant shader type " + std::to_string(ty));
    std::string out = "#version 450\n";
    if (use_subgroups) {
        out += "#extension GL_KHR_shader_subgroup_basic : require\n";
        out += "#extension GL_KHR_shader_subgroup_arithmetic : require\n";
    }
    out += std::string("#define ") + def + " 1\n";
    out += "#define QW_BINDING " + std::to_string(w_binding) + "\n";
    if (pool_binding >= 0 && map_binding >= 0) {
        out += "#define QW_CACHE_POOL 1\n";
        out += "#define QW_POOL_BINDING " + std::to_string(pool_binding) + "\n";
        out += "#define QW_MAP_BINDING "  + std::to_string(map_binding)  + "\n";
    }
    if (qt_needs_iq_tables_file36(ty)) out += iq_tables;
    if (ty == GGML_TYPE_IQ2_XS) out += glsl_iq2xs_tables;
    if (ty == GGML_TYPE_IQ1_M)  out += build_iq1s_glsl_table36();
    out += glsl_quant_helpers_unified;
    if (use_subgroups) out += glsl_quant_dot_helpers;
    std::string loops(glsl_quant_loops);
    if (pool_binding >= 0 && map_binding >= 0 && use_subgroups) {
        std::string h(glsl_quant_helpers_unified);
        const size_t h0 = h.find("uint get_byte_w");
        const size_t h1 = h.find("#if defined(QT_IQ2XXS)");
        if (h0 != std::string::npos && h1 != std::string::npos && h1 > h0) {
            std::string pcode = h.substr(h0, h1 - h0) + "\n"
                              + std::string(glsl_quant_dot_helpers) + "\n"
                              + std::string(glsl_quant_loops);
            auto rename_fn = [](std::string& s, const char* from, const char* to) {
                const size_t flen = strlen(from), tlen = strlen(to);
                auto is_id = [](char ch) {
                    return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
                           (ch >= '0' && ch <= '9') || ch == '_';
                };
                size_t p = 0;
                while ((p = s.find(from, p)) != std::string::npos) {
                    const bool ok_pre = (p == 0) || !is_id(s[p - 1]);
                    const bool ok_post = (p + flen < s.size()) && (s[p + flen] == '(');
                    if (ok_pre && ok_post) { s.replace(p, flen, to); p += tlen; }
                    else { p += flen; }
                }
            };
            rename_fn(pcode, "qw_word",        "qw_word_p");
            rename_fn(pcode, "get_byte_w",     "p_get_byte_w");
            rename_fn(pcode, "get_u16_w",      "p_get_u16_w");
            rename_fn(pcode, "get_u32_w",      "p_get_u32_w");
            rename_fn(pcode, "half_w",         "p_half_w");
            rename_fn(pcode, "int8_w",         "p_int8_w");
            rename_fn(pcode, "scale_min_k4",   "p_scale_min_k4");
            rename_fn(pcode, "dot8_block",     "p_dot8_block");
            rename_fn(pcode, "dot16_q6k_eval", "p_dot16_q6k_eval");
            rename_fn(pcode, "dot16_q6k_even", "p_dot16_q6k_even");
            rename_fn(pcode, "dot16_q6k_odd",  "p_dot16_q6k_odd");
            rename_fn(pcode, "dot16_q6k",      "p_dot16_q6k");
            rename_fn(pcode, "dot4_q8",        "p_dot4_q8");
            rename_fn(pcode, "dot8_q8_words",  "p_dot8_q8_words");
            rename_fn(pcode, "dot8_q8_even",   "p_dot8_q8_even");
            rename_fn(pcode, "dot8_q8_odd",    "p_dot8_q8_odd");
            rename_fn(pcode, "dot8_q8",        "p_dot8_q8");
            rename_fn(pcode, "dot2_nib32",     "p_dot2_nib32");
            rename_fn(pcode, "row_dot2",       "p_row_dot2");
            rename_fn(pcode, "row_dot4_gu",    "p_row_dot4_gu");
            loops += "\n" + pcode;
        }
    }
    std::string b(body);
    const std::string marker = "%%LOOPS%%";
    size_t pos = b.find(marker);
    if (pos != std::string::npos) b.replace(pos, marker.size(), loops);
    out += b;
    return out;
}