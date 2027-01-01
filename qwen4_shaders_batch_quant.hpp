#pragma once

#include "qwen4_common.hpp"
#include "qwen4_shaders_quant.hpp"
#include "qwen4_shaders_batch.hpp"

// ----------------------------------------------------------------------------
// GPU MoE Router Bucketizer (1 workgroup, M * top <= 256)
//
// Input:  route_ids[M * top]
// Output: tiles[0] = ivec4(num_tiles, total_items, 0, 0)
//         tiles[1 + t] = ivec4(expert_id, start_idx, count_1_to_8, 0)
//         items[idx] = ivec2(token_m, router_slot)

static const char* glsl_moe_group = R"(
#version 450
layout(local_size_x=256) in;
layout(set=0,binding=0) readonly buffer IDS { int route_ids[]; };
layout(set=0,binding=1) writeonly buffer TILES { ivec4 tiles[]; };
layout(set=0,binding=2) writeonly buffer ITEMS { ivec2 items[]; };
layout(push_constant) uniform PC { int M; int top; int n_exp; int unused; };

shared int counts[256];
shared int offsets[256];
shared int write_cur[256];
shared int tile_off[256];

void main(){
    int t = int(gl_LocalInvocationID.x);
    counts[t] = 0;
    barrier();

    int total = M * top;
    for(int i = t; i < total; i += 256){
        int e = route_ids[i];
        if(e >= 0 && e < n_exp) atomicAdd(counts[e], 1);
    }
    barrier();

    if(t == 0){
        int acc_i = 0, acc_t = 0;
        for(int e = 0; e < n_exp; ++e){
            int c = counts[e];
            offsets[e] = acc_i;
            write_cur[e] = acc_i;
            tile_off[e] = acc_t;
            acc_i += c;
            acc_t += (c + 7) >> 3;
        }
        tiles[0] = ivec4(acc_t, acc_i, 0, 0);
    }
    barrier();

    for(int i = t; i < total; i += 256){
        int e = route_ids[i];
        if(e >= 0 && e < n_exp){
            int dst = atomicAdd(write_cur[e], 1);
            items[dst] = ivec2(i / top, i % top);
        }
    }

    if(t < n_exp){
        int c = counts[t];
        int base = offsets[t];
        int tb = tile_off[t];
        int nt = (c + 7) >> 3;
        for(int k = 0; k < nt; ++k){
            int off = base + k * 8;
            int cnt = min(8, c - k * 8);
            tiles[1 + tb + k] = ivec4(t, off, cnt, 0);
        }
    }
}
)";

// ----------------------------------------------------------------------------
// Block-Amortized Weight Decoders (decode 1 sub-line ONCE, reuse across BM=8)

static const char* glsl_quant_decode_helpers = R"(
#if QT_BLOCK_ELEMS == 256
void decode8_block(int bb, int sub,
                   out float w0, out float w1, out float w2, out float w3,
                   out float w4, out float w5, out float w6, out float w7) {
#if defined(QT_IQ2XXS)
    int g = sub >> 2, l = sub & 3;
    uint a0 = get_u32_w(bb + 2 + g * 8);
    uint a1 = get_u32_w(bb + 6 + g * 8);
    float d = half_w(bb) * (0.5 + float(a1 >> 28u)) * 0.25;
    uvec2 gr = iq_grid[(a0 >> uint(l * 8)) & 255u];
    uint sn = iq_signs[(a1 >> uint(l * 7)) & 127u];
    uint gx = gr.x, gy = gr.y;
    w0 = d * float( gx         & 255u) * ((sn &   1u) != 0u ? -1.0 : 1.0);
    w1 = d * float((gx >>  8u) & 255u) * ((sn &   2u) != 0u ? -1.0 : 1.0);
    w2 = d * float((gx >> 16u) & 255u) * ((sn &   4u) != 0u ? -1.0 : 1.0);
    w3 = d * float((gx >> 24u) & 255u) * ((sn &   8u) != 0u ? -1.0 : 1.0);
    w4 = d * float( gy         & 255u) * ((sn &  16u) != 0u ? -1.0 : 1.0);
    w5 = d * float((gy >>  8u) & 255u) * ((sn &  32u) != 0u ? -1.0 : 1.0);
    w6 = d * float((gy >> 16u) & 255u) * ((sn &  64u) != 0u ? -1.0 : 1.0);
    w7 = d * float((gy >> 24u) & 255u) * ((sn & 128u) != 0u ? -1.0 : 1.0);
#elif defined(QT_IQ2XS)
    int g = sub >> 2, l = sub & 3;
    int qoff = bb + 2 + g * 8 + l * 2;
    uint q = get_byte_w(qoff) | (get_byte_w(qoff + 1) << 8u);
    uint sc = get_byte_w(bb + 66 + g);
    float d = half_w(bb) * (0.5 + float((l < 2) ? (sc & 15u) : (sc >> 4u))) * 0.25;
    uvec2 gr = iq_grid[q & 511u];
    uint sn = iq_signs[(q >> 9u) & 127u];
    uint gx = gr.x, gy = gr.y;
    w0 = d * float( gx         & 255u) * ((sn &   1u) != 0u ? -1.0 : 1.0);
    w1 = d * float((gx >>  8u) & 255u) * ((sn &   2u) != 0u ? -1.0 : 1.0);
    w2 = d * float((gx >> 16u) & 255u) * ((sn &   4u) != 0u ? -1.0 : 1.0);
    w3 = d * float((gx >> 24u) & 255u) * ((sn &   8u) != 0u ? -1.0 : 1.0);
    w4 = d * float( gy         & 255u) * ((sn &  16u) != 0u ? -1.0 : 1.0);
    w5 = d * float((gy >>  8u) & 255u) * ((sn &  32u) != 0u ? -1.0 : 1.0);
    w6 = d * float((gy >> 16u) & 255u) * ((sn &  64u) != 0u ? -1.0 : 1.0);
    w7 = d * float((gy >> 24u) & 255u) * ((sn & 128u) != 0u ? -1.0 : 1.0);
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
    w0 = d * float( gx         & 255u) * ((sn &   1u) != 0u ? -1.0 : 1.0);
    w1 = d * float((gx >>  8u) & 255u) * ((sn &   2u) != 0u ? -1.0 : 1.0);
    w2 = d * float((gx >> 16u) & 255u) * ((sn &   4u) != 0u ? -1.0 : 1.0);
    w3 = d * float((gx >> 24u) & 255u) * ((sn &   8u) != 0u ? -1.0 : 1.0);
    w4 = d * float( gy         & 255u) * ((sn &  16u) != 0u ? -1.0 : 1.0);
    w5 = d * float((gy >>  8u) & 255u) * ((sn &  32u) != 0u ? -1.0 : 1.0);
    w6 = d * float((gy >> 16u) & 255u) * ((sn &  64u) != 0u ? -1.0 : 1.0);
    w7 = d * float((gy >> 24u) & 255u) * ((sn & 128u) != 0u ? -1.0 : 1.0);
#elif defined(QT_IQ3XXS)
    int g = sub >> 2, l = sub & 3;
    uint gi01 = get_u32_w(bb + 2 + g * 8 + l * 2);
    uint aux  = get_u32_w(bb + 66 + g * 4);
    float db  = half_w(bb) * (0.5 + float(aux >> 28u)) * 0.5;
    uint ge0  = iq_grid[gi01 & 255u];
    uint ge1  = iq_grid[(gi01 >> 8u) & 255u];
    uint sn   = iq_signs[(aux >> uint(7 * l)) & 127u];
    w0 = db * float( ge0         & 255u) * ((sn &   1u) != 0u ? -1.0 : 1.0);
    w1 = db * float((ge0 >>  8u) & 255u) * ((sn &   2u) != 0u ? -1.0 : 1.0);
    w2 = db * float((ge0 >> 16u) & 255u) * ((sn &   4u) != 0u ? -1.0 : 1.0);
    w3 = db * float((ge0 >> 24u) & 255u) * ((sn &   8u) != 0u ? -1.0 : 1.0);
    w4 = db * float( ge1         & 255u) * ((sn &  16u) != 0u ? -1.0 : 1.0);
    w5 = db * float((ge1 >>  8u) & 255u) * ((sn &  32u) != 0u ? -1.0 : 1.0);
    w6 = db * float((ge1 >> 16u) & 255u) * ((sn &  64u) != 0u ? -1.0 : 1.0);
    w7 = db * float((ge1 >> 24u) & 255u) * ((sn & 128u) != 0u ? -1.0 : 1.0);
#elif defined(QT_IQ3S)
    int g = sub >> 2, l = sub & 3;
    int p = g >> 1;
    uint qp = get_u32_w(bb + 2 + g * 8 + l * 2);
    uint qh = get_byte_w(bb + 66 + p * 2 + (g & 1));
    uint sn = get_byte_w(bb + 74 + g * 4 + l);
    uint sc = get_byte_w(bb + 106 + p);
    float d = half_w(bb) * float(1u + 2u * (((g & 1) == 0) ? (sc & 15u) : (sc >> 4u)));
    uint pk0 = iq_grid[( qp        & 255u) | ((qh << uint(8 - 2 * l)) & 256u)];
    uint pk1 = iq_grid[((qp >> 8u) & 255u) | ((qh << uint(7 - 2 * l)) & 256u)];
    w0 = d * float( pk0         & 255u) * ((sn &   1u) != 0u ? -1.0 : 1.0);
    w1 = d * float((pk0 >>  8u) & 255u) * ((sn &   2u) != 0u ? -1.0 : 1.0);
    w2 = d * float((pk0 >> 16u) & 255u) * ((sn &   4u) != 0u ? -1.0 : 1.0);
    w3 = d * float((pk0 >> 24u) & 255u) * ((sn &   8u) != 0u ? -1.0 : 1.0);
    w4 = d * float( pk1         & 255u) * ((sn &  16u) != 0u ? -1.0 : 1.0);
    w5 = d * float((pk1 >>  8u) & 255u) * ((sn &  32u) != 0u ? -1.0 : 1.0);
    w6 = d * float((pk1 >> 16u) & 255u) * ((sn &  64u) != 0u ? -1.0 : 1.0);
    w7 = d * float((pk1 >> 24u) & 255u) * ((sn & 128u) != 0u ? -1.0 : 1.0);
#elif defined(QT_IQ4_XS)
    int ib = sub >> 2, h2 = sub & 3;
    float d = half_w(bb);
    uint sh = get_byte_w(bb + 2) | (get_byte_w(bb + 3) << 8u);
    int ls = (int(get_byte_w(bb + 4 + (ib >> 1)) >> uint((ib & 1) * 4)) & 0xF)
           | (int((sh >> uint(2 * ib)) & 3u) << 4);
    float ds = d * float(ls - 32);
    int qo = bb + 8 + ib * 16 + (h2 & 1) * 8;
    uint q0 = get_u32_w(qo), q1 = get_u32_w(qo + 4);
    uint shift = (h2 < 2) ? 0u : 4u;
    q0 >>= shift; q1 >>= shift;
    w0 = ds * iq4nl_lut[ q0         & 15u]; w1 = ds * iq4nl_lut[(q0 >>  8u) & 15u];
    w2 = ds * iq4nl_lut[(q0 >> 16u) & 15u]; w3 = ds * iq4nl_lut[(q0 >> 24u) & 15u];
    w4 = ds * iq4nl_lut[ q1         & 15u]; w5 = ds * iq4nl_lut[(q1 >>  8u) & 15u];
    w6 = ds * iq4nl_lut[(q1 >> 16u) & 15u]; w7 = ds * iq4nl_lut[(q1 >> 24u) & 15u];
#elif defined(QT_Q4K)
    int g = sub >> 3, h2 = sub & 7;
    bool low = h2 < 4;
    float sc_v, mn_v;
    scale_min_k4(2 * g + (low ? 0 : 1), bb + 4, sc_v, mn_v);
    float ds = half_w(bb) * sc_v, mm = half_w(bb + 2) * mn_v;
    int qo = bb + 16 + g * 32 + (h2 & 3) * 8;
    uint q0 = get_u32_w(qo), q1 = get_u32_w(qo + 4);
    uint shift = low ? 0u : 4u;
    q0 >>= shift; q1 >>= shift;
    w0 = ds * float( q0         & 15u) - mm; w1 = ds * float((q0 >>  8u) & 15u) - mm;
    w2 = ds * float((q0 >> 16u) & 15u) - mm; w3 = ds * float((q0 >> 24u) & 15u) - mm;
    w4 = ds * float( q1         & 15u) - mm; w5 = ds * float((q1 >>  8u) & 15u) - mm;
    w6 = ds * float((q1 >> 16u) & 15u) - mm; w7 = ds * float((q1 >> 24u) & 15u) - mm;
#elif defined(QT_Q5K)
    int g = sub >> 3, h2 = sub & 7;
    bool low = h2 < 4;
    int sc_idx = 2 * g + (low ? 0 : 1);
    float sc_v, mn_v;
    scale_min_k4(sc_idx, bb + 4, sc_v, mn_v);
    float ds = half_w(bb) * sc_v, mm = half_w(bb + 2) * mn_v;
    int off = (h2 & 3) * 8;
    uint q0 = get_u32_w(bb + 48 + g * 32 + off), q1 = get_u32_w(bb + 48 + g * 32 + off + 4);
    uint h0 = get_u32_w(bb + 16 + off),          h1 = get_u32_w(bb + 16 + off + 4);
    uint shift = low ? 0u : 4u;
    q0 >>= shift; q1 >>= shift;
    uint bm = 1u << uint(sc_idx);
    w0 = ds * float(( q0         & 15u) + ((( h0         & bm) != 0u) ? 16u : 0u)) - mm;
    w1 = ds * float(((q0 >>  8u) & 15u) + ((((h0 >>  8u) & bm) != 0u) ? 16u : 0u)) - mm;
    w2 = ds * float(((q0 >> 16u) & 15u) + ((((h0 >> 16u) & bm) != 0u) ? 16u : 0u)) - mm;
    w3 = ds * float(((q0 >> 24u) & 15u) + ((((h0 >> 24u) & bm) != 0u) ? 16u : 0u)) - mm;
    w4 = ds * float(( q1         & 15u) + ((( h1         & bm) != 0u) ? 16u : 0u)) - mm;
    w5 = ds * float(((q1 >>  8u) & 15u) + ((((h1 >>  8u) & bm) != 0u) ? 16u : 0u)) - mm;
    w6 = ds * float(((q1 >> 16u) & 15u) + ((((h1 >> 16u) & bm) != 0u) ? 16u : 0u)) - mm;
    w7 = ds * float(((q1 >> 24u) & 15u) + ((((h1 >> 24u) & bm) != 0u) ? 16u : 0u)) - mm;
#elif defined(QT_Q6K)
    int n_ = sub >> 4, h2 = sub & 15;
    int s = h2 >> 2, off = (h2 & 3) * 8;
    int i = (off >= 16) ? 1 : 0;
    float ds = half_w(bb + 208) * float(int8_w(bb + 192 + n_ * 8 + i + 2 * s));
    int qlo = bb + n_ * 64 + (((s & 1) != 0) ? 32 : 0) + off;
    int qho = bb + 128 + n_ * 32 + off;
    uint ql0 = get_u32_w(qlo), ql1 = get_u32_w(qlo + 4);
    uint qh0 = get_u32_w(qho), qh1 = get_u32_w(qho + 4);
    uint lsh = (s < 2) ? 0u : 4u, hsh = uint(2 * s);
    ql0 >>= lsh; ql1 >>= lsh; qh0 >>= hsh; qh1 >>= hsh;
    w0 = ds * (float(( ql0         & 15u) | (( qh0         & 3u) << 4u)) - 32.0);
    w1 = ds * (float(((ql0 >>  8u) & 15u) | (((qh0 >>  8u) & 3u) << 4u)) - 32.0);
    w2 = ds * (float(((ql0 >> 16u) & 15u) | (((qh0 >> 16u) & 3u) << 4u)) - 32.0);
    w3 = ds * (float(((ql0 >> 24u) & 15u) | (((qh0 >> 24u) & 3u) << 4u)) - 32.0);
    w4 = ds * (float(( ql1         & 15u) | (( qh1         & 3u) << 4u)) - 32.0);
    w5 = ds * (float(((ql1 >>  8u) & 15u) | (((qh1 >>  8u) & 3u) << 4u)) - 32.0);
    w6 = ds * (float(((ql1 >> 16u) & 15u) | (((qh1 >> 16u) & 3u) << 4u)) - 32.0);
    w7 = ds * (float(((ql1 >> 24u) & 15u) | (((qh1 >> 24u) & 3u) << 4u)) - 32.0);
#elif defined(QT_IQ1_M)
    int ib = sub >> 2, l = sub & 3;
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
    w0 = dl * (float(int( gp         & 3u) - 1) + delta);
    w1 = dl * (float(int((gp >>  2u) & 3u) - 1) + delta);
    w2 = dl * (float(int((gp >>  4u) & 3u) - 1) + delta);
    w3 = dl * (float(int((gp >>  6u) & 3u) - 1) + delta);
    w4 = dl * (float(int((gp >>  8u) & 3u) - 1) + delta);
    w5 = dl * (float(int((gp >> 10u) & 3u) - 1) + delta);
    w6 = dl * (float(int((gp >> 12u) & 3u) - 1) + delta);
    w7 = dl * (float(int((gp >> 14u) & 3u) - 1) + delta);
#endif
}

#elif defined(QT_Q8_0)
void decode4_q8(int bb, int sub, out float w0, out float w1, out float w2, out float w3) {
    float d = half_w(bb);
    int q = int(get_u32_w(bb + 2 + sub * 4));
    w0 = d * float(bitfieldExtract(q,  0, 8));
    w1 = d * float(bitfieldExtract(q,  8, 8));
    w2 = d * float(bitfieldExtract(q, 16, 8));
    w3 = d * float(bitfieldExtract(q, 24, 8));
}

#else
void decode2_nib32(int bb, int sub, out float wl, out float wh) {
    float d = half_w(bb);
#if defined(QT_Q4_0)
    uint qb = get_byte_w(bb + 2 + sub);
    wl = d * float(int(qb & 15u) - 8);
    wh = d * float(int(qb >> 4u) - 8);
#elif defined(QT_Q5_0)
    uint qh = get_u32_w(bb + 2);
    uint qb = get_byte_w(bb + 6 + sub);
    int v0 = int(qb & 15u) | int(((qh >> uint(sub)) & 1u) << 4u);
    int v1 = int(qb >> 4u) | int(((qh >> uint(sub + 16)) & 1u) << 4u);
    wl = d * float(v0 - 16);
    wh = d * float(v1 - 16);
#elif defined(QT_IQ4_NL)
    uint qb = get_byte_w(bb + 2 + sub);
    wl = d * iq4nl_lut[qb & 15u];
    wh = d * iq4nl_lut[qb >> 4u];
#endif
}
#endif
)";

// ----------------------------------------------------------------------------
// Batched Row-Dot Helper (8 scalar accumulators, arbitrary X row offsets)

static const char* glsl_quant_batch_dot8 = R"(
void row_dot_m8(int rb, int cols, int cnt, int lane, int sz,
                int xb0, int xb1, int xb2, int xb3, int xb4, int xb5, int xb6, int xb7,
                out float a0, out float a1, out float a2, out float a3,
                out float a4, out float a5, out float a6, out float a7) {
    a0=0.0; a1=0.0; a2=0.0; a3=0.0; a4=0.0; a5=0.0; a6=0.0; a7=0.0;
#if defined(QT_Q6K)
    int sub = lane & 15, n_ = sub >> 3, qidx = sub & 7;
    int npb = sz >> 4, myp = lane >> 4, nb = cols >> 8;
    int xoff = (n_ << 7) + (qidx << 2);
    int sh = (qidx >> 2) * 8;
    for(int b = myp; b < nb; b += npb){
        int bb = rb + b * QT_BLOCK_BYTES;
        int q = bb >> 2;
        int ql_w = q + (n_ << 4) + qidx;
        int qh_w = q + 32 + (n_ << 3) + qidx;
        int sc_w = q + 48 + (n_ << 1);
        uint qla, qlb, qh, sc0, sc1;
        float d;
        if((bb & 2) == 0){
            qla = qw_word(ql_w); qlb = qw_word(ql_w + 8);
            qh  = qw_word(qh_w);
            sc0 = qw_word(sc_w); sc1 = qw_word(sc_w + 1);
            d   = unpackHalf2x16(qw_word(q + 52)).x;
        }else{
            qla = (qw_word(ql_w)     >> 16u) | (qw_word(ql_w + 1) << 16u);
            qlb = (qw_word(ql_w + 8) >> 16u) | (qw_word(ql_w + 9) << 16u);
            qh  = (qw_word(qh_w)     >> 16u) | (qw_word(qh_w + 1) << 16u);
            uint sw0 = qw_word(sc_w), sw1 = qw_word(sc_w + 1), sw2 = qw_word(sc_w + 2);
            sc0 = (sw0 >> 16u) | (sw1 << 16u); sc1 = (sw1 >> 16u) | (sw2 << 16u);
            d   = (n_ == 1) ? unpackHalf2x16(sw2).y : unpackHalf2x16(qw_word(q + 52)).y;
        }
        float s0 = d * float(bitfieldExtract(int(sc0), sh,      8));
        float s1 = d * float(bitfieldExtract(int(sc0), sh + 16, 8));
        float s2 = d * float(bitfieldExtract(int(sc1), sh,      8));
        float s3 = d * float(bitfieldExtract(int(sc1), sh + 16, 8));
        uint v0 = ( qla        & 0x0F0F0F0Fu) | (( qh        & 0x03030303u) << 4u);
        uint v1 = ( qlb        & 0x0F0F0F0Fu) | (((qh >> 2u) & 0x03030303u) << 4u);
        uint v2 = ((qla >> 4u) & 0x0F0F0F0Fu) | (((qh >> 4u) & 0x03030303u) << 4u);
        uint v3 = ((qlb >> 4u) & 0x0F0F0F0Fu) | (((qh >> 6u) & 0x03030303u) << 4u);
        vec4 w0 = s0 * (vec4(float(v0 & 63u), float((v0>>8u)&63u), float((v0>>16u)&63u), float((v0>>24u)&63u)) - 32.0);
        vec4 w1 = s1 * (vec4(float(v1 & 63u), float((v1>>8u)&63u), float((v1>>16u)&63u), float((v1>>24u)&63u)) - 32.0);
        vec4 w2 = s2 * (vec4(float(v2 & 63u), float((v2>>8u)&63u), float((v2>>16u)&63u), float((v2>>24u)&63u)) - 32.0);
        vec4 w3 = s3 * (vec4(float(v3 & 63u), float((v3>>8u)&63u), float((v3>>16u)&63u), float((v3>>24u)&63u)) - 32.0);
        int off = (b << 8) + xoff;
        int i;
        i=xb0+off; a0 += dot(w0,vec4(x[i],x[i+1],x[i+2],x[i+3]))+dot(w1,vec4(x[i+32],x[i+33],x[i+34],x[i+35]))+dot(w2,vec4(x[i+64],x[i+65],x[i+66],x[i+67]))+dot(w3,vec4(x[i+96],x[i+97],x[i+98],x[i+99]));
        if(cnt>1){ i=xb1+off; a1 += dot(w0,vec4(x[i],x[i+1],x[i+2],x[i+3]))+dot(w1,vec4(x[i+32],x[i+33],x[i+34],x[i+35]))+dot(w2,vec4(x[i+64],x[i+65],x[i+66],x[i+67]))+dot(w3,vec4(x[i+96],x[i+97],x[i+98],x[i+99])); }
        if(cnt>2){ i=xb2+off; a2 += dot(w0,vec4(x[i],x[i+1],x[i+2],x[i+3]))+dot(w1,vec4(x[i+32],x[i+33],x[i+34],x[i+35]))+dot(w2,vec4(x[i+64],x[i+65],x[i+66],x[i+67]))+dot(w3,vec4(x[i+96],x[i+97],x[i+98],x[i+99])); }
        if(cnt>3){ i=xb3+off; a3 += dot(w0,vec4(x[i],x[i+1],x[i+2],x[i+3]))+dot(w1,vec4(x[i+32],x[i+33],x[i+34],x[i+35]))+dot(w2,vec4(x[i+64],x[i+65],x[i+66],x[i+67]))+dot(w3,vec4(x[i+96],x[i+97],x[i+98],x[i+99])); }
        if(cnt>4){ i=xb4+off; a4 += dot(w0,vec4(x[i],x[i+1],x[i+2],x[i+3]))+dot(w1,vec4(x[i+32],x[i+33],x[i+34],x[i+35]))+dot(w2,vec4(x[i+64],x[i+65],x[i+66],x[i+67]))+dot(w3,vec4(x[i+96],x[i+97],x[i+98],x[i+99])); }
        if(cnt>5){ i=xb5+off; a5 += dot(w0,vec4(x[i],x[i+1],x[i+2],x[i+3]))+dot(w1,vec4(x[i+32],x[i+33],x[i+34],x[i+35]))+dot(w2,vec4(x[i+64],x[i+65],x[i+66],x[i+67]))+dot(w3,vec4(x[i+96],x[i+97],x[i+98],x[i+99])); }
        if(cnt>6){ i=xb6+off; a6 += dot(w0,vec4(x[i],x[i+1],x[i+2],x[i+3]))+dot(w1,vec4(x[i+32],x[i+33],x[i+34],x[i+35]))+dot(w2,vec4(x[i+64],x[i+65],x[i+66],x[i+67]))+dot(w3,vec4(x[i+96],x[i+97],x[i+98],x[i+99])); }
        if(cnt>7){ i=xb7+off; a7 += dot(w0,vec4(x[i],x[i+1],x[i+2],x[i+3]))+dot(w1,vec4(x[i+32],x[i+33],x[i+34],x[i+35]))+dot(w2,vec4(x[i+64],x[i+65],x[i+66],x[i+67]))+dot(w3,vec4(x[i+96],x[i+97],x[i+98],x[i+99])); }
    }
#elif QT_BLOCK_ELEMS == 256
    int sub = lane & 31, npb = sz >> 5, myp = lane >> 5, nb = cols >> 8, c0 = sub << 3;
    for(int b = myp; b < nb; b += npb){
        float w0,w1,w2,w3,w4,w5,w6,w7;
        decode8_block(rb + b * QT_BLOCK_BYTES, sub, w0,w1,w2,w3,w4,w5,w6,w7);
        int off = (b << 8) + c0;
        int i;
        i=xb0+off; a0 += w0*x[i]+w1*x[i+1]+w2*x[i+2]+w3*x[i+3]+w4*x[i+4]+w5*x[i+5]+w6*x[i+6]+w7*x[i+7];
        if(cnt>1){ i=xb1+off; a1 += w0*x[i]+w1*x[i+1]+w2*x[i+2]+w3*x[i+3]+w4*x[i+4]+w5*x[i+5]+w6*x[i+6]+w7*x[i+7]; }
        if(cnt>2){ i=xb2+off; a2 += w0*x[i]+w1*x[i+1]+w2*x[i+2]+w3*x[i+3]+w4*x[i+4]+w5*x[i+5]+w6*x[i+6]+w7*x[i+7]; }
        if(cnt>3){ i=xb3+off; a3 += w0*x[i]+w1*x[i+1]+w2*x[i+2]+w3*x[i+3]+w4*x[i+4]+w5*x[i+5]+w6*x[i+6]+w7*x[i+7]; }
        if(cnt>4){ i=xb4+off; a4 += w0*x[i]+w1*x[i+1]+w2*x[i+2]+w3*x[i+3]+w4*x[i+4]+w5*x[i+5]+w6*x[i+6]+w7*x[i+7]; }
        if(cnt>5){ i=xb5+off; a5 += w0*x[i]+w1*x[i+1]+w2*x[i+2]+w3*x[i+3]+w4*x[i+4]+w5*x[i+5]+w6*x[i+6]+w7*x[i+7]; }
        if(cnt>6){ i=xb6+off; a6 += w0*x[i]+w1*x[i+1]+w2*x[i+2]+w3*x[i+3]+w4*x[i+4]+w5*x[i+5]+w6*x[i+6]+w7*x[i+7]; }
        if(cnt>7){ i=xb7+off; a7 += w0*x[i]+w1*x[i+1]+w2*x[i+2]+w3*x[i+3]+w4*x[i+4]+w5*x[i+5]+w6*x[i+6]+w7*x[i+7]; }
    }
#elif defined(QT_Q8_0)
    int sub = lane & 3, npb = sz >> 2, myp = lane >> 2, nb = cols >> 5, c0 = sub << 3;
    for(int b = myp; b < nb; b += npb){
        int bb = rb + b * QT_BLOCK_BYTES;
        int q = bb >> 2;
        float d;
        uint q0, q1;
        if((bb & 2) == 0){
            uint wd = qw_word(q); d = unpackHalf2x16(wd).x;
            int wq = q + (sub << 1);
            uint wa = (sub == 0) ? wd : qw_word(wq);
            uint wb = qw_word(wq + 1), wc = qw_word(wq + 2);
            q0 = (wa >> 16u) | (wb << 16u); q1 = (wb >> 16u) | (wc << 16u);
        }else{
            d = unpackHalf2x16(qw_word(q)).y;
            int wq = q + 1 + (sub << 1);
            q0 = qw_word(wq); q1 = qw_word(wq + 1);
        }
        int i0 = int(q0), i1 = int(q1);
        vec4 w0 = d * vec4(float(bitfieldExtract(i0,0,8)), float(bitfieldExtract(i0,8,8)), float(bitfieldExtract(i0,16,8)), float(bitfieldExtract(i0,24,8)));
        vec4 w1 = d * vec4(float(bitfieldExtract(i1,0,8)), float(bitfieldExtract(i1,8,8)), float(bitfieldExtract(i1,16,8)), float(bitfieldExtract(i1,24,8)));
        int off = (b << 5) + c0;
        int i;
        i=xb0+off; a0 += dot(w0,vec4(x[i],x[i+1],x[i+2],x[i+3]))+dot(w1,vec4(x[i+4],x[i+5],x[i+6],x[i+7]));
        if(cnt>1){ i=xb1+off; a1 += dot(w0,vec4(x[i],x[i+1],x[i+2],x[i+3]))+dot(w1,vec4(x[i+4],x[i+5],x[i+6],x[i+7])); }
        if(cnt>2){ i=xb2+off; a2 += dot(w0,vec4(x[i],x[i+1],x[i+2],x[i+3]))+dot(w1,vec4(x[i+4],x[i+5],x[i+6],x[i+7])); }
        if(cnt>3){ i=xb3+off; a3 += dot(w0,vec4(x[i],x[i+1],x[i+2],x[i+3]))+dot(w1,vec4(x[i+4],x[i+5],x[i+6],x[i+7])); }
        if(cnt>4){ i=xb4+off; a4 += dot(w0,vec4(x[i],x[i+1],x[i+2],x[i+3]))+dot(w1,vec4(x[i+4],x[i+5],x[i+6],x[i+7])); }
        if(cnt>5){ i=xb5+off; a5 += dot(w0,vec4(x[i],x[i+1],x[i+2],x[i+3]))+dot(w1,vec4(x[i+4],x[i+5],x[i+6],x[i+7])); }
        if(cnt>6){ i=xb6+off; a6 += dot(w0,vec4(x[i],x[i+1],x[i+2],x[i+3]))+dot(w1,vec4(x[i+4],x[i+5],x[i+6],x[i+7])); }
        if(cnt>7){ i=xb7+off; a7 += dot(w0,vec4(x[i],x[i+1],x[i+2],x[i+3]))+dot(w1,vec4(x[i+4],x[i+5],x[i+6],x[i+7])); }
    }
#else
    int sub = lane & 15, npb = sz >> 4, myp = lane >> 4, nb = cols >> 5;
    for(int b = myp; b < nb; b += npb){
        float wl, wh;
        decode2_nib32(rb + b * QT_BLOCK_BYTES, sub, wl, wh);
        int off = (b << 5) + sub;
        int i;
        i=xb0+off; a0 += wl*x[i] + wh*x[i+16];
        if(cnt>1){ i=xb1+off; a1 += wl*x[i] + wh*x[i+16]; }
        if(cnt>2){ i=xb2+off; a2 += wl*x[i] + wh*x[i+16]; }
        if(cnt>3){ i=xb3+off; a3 += wl*x[i] + wh*x[i+16]; }
        if(cnt>4){ i=xb4+off; a4 += wl*x[i] + wh*x[i+16]; }
        if(cnt>5){ i=xb5+off; a5 += wl*x[i] + wh*x[i+16]; }
        if(cnt>6){ i=xb6+off; a6 += wl*x[i] + wh*x[i+16]; }
        if(cnt>7){ i=xb7+off; a7 += wl*x[i] + wh*x[i+16]; }
    }
#endif
    a0 = subgroupAdd(a0);
    if(cnt>1) a1 = subgroupAdd(a1);
    if(cnt>2) a2 = subgroupAdd(a2);
    if(cnt>3) a3 = subgroupAdd(a3);
    if(cnt>4) a4 = subgroupAdd(a4);
    if(cnt>5) a5 = subgroupAdd(a5);
    if(cnt>6) a6 = subgroupAdd(a6);
    if(cnt>7) a7 = subgroupAdd(a7);
}
)";

// ----------------------------------------------------------------------------
// Batched Quantized Entry-Point Bodies

// 1. Batched static quantized GEMM (BM = 8). Bindings (3): 0=O, 1=X, 2=W
static const char* glsl_gemm_quant_static_body = R"(
layout(local_size_x=256) in;
layout(set=0,binding=0) buffer O { float o[]; };
layout(set=0,binding=1) readonly buffer X { float x[]; };
layout(push_constant) uniform PC { int k; int n; int M; int accum; int out_offset; int o_stride; int base_byte; };
%%BDOT%%
void main(){
    init_iq_tables();
    int row = int(gl_WorkGroupID.x) * int(gl_NumSubgroups) + int(gl_SubgroupID);
    int m_base = int(gl_WorkGroupID.y) * 8;
    if(row >= n || m_base >= M) return;
    int cnt = min(8, M - m_base);
    int lane = int(gl_SubgroupInvocationID), sz = int(gl_SubgroupSize);
    int stride = (k / QT_BLOCK_ELEMS) * QT_BLOCK_BYTES;
    int rb = base_byte + row * stride;
    int b0 = m_base * k;
    float a0,a1,a2,a3,a4,a5,a6,a7;
    row_dot_m8(rb, k, cnt, lane, sz,
               b0, b0+k, b0+2*k, b0+3*k, b0+4*k, b0+5*k, b0+6*k, b0+7*k,
               a0,a1,a2,a3,a4,a5,a6,a7);
    if(subgroupElect()){
        int ob = m_base * o_stride + out_offset + row;
        o[ob] = (accum != 0 ? o[ob] : 0.0) + a0; ob += o_stride;
        if(cnt>1){ o[ob] = (accum != 0 ? o[ob] : 0.0) + a1; ob += o_stride; }
        if(cnt>2){ o[ob] = (accum != 0 ? o[ob] : 0.0) + a2; ob += o_stride; }
        if(cnt>3){ o[ob] = (accum != 0 ? o[ob] : 0.0) + a3; ob += o_stride; }
        if(cnt>4){ o[ob] = (accum != 0 ? o[ob] : 0.0) + a4; ob += o_stride; }
        if(cnt>5){ o[ob] = (accum != 0 ? o[ob] : 0.0) + a5; ob += o_stride; }
        if(cnt>6){ o[ob] = (accum != 0 ? o[ob] : 0.0) + a6; ob += o_stride; }
        if(cnt>7){ o[ob] = (accum != 0 ? o[ob] : 0.0) + a7; }
    }
}
)";

// 2. Grouped MoE Fused Gate+Up+SiLU GEMM (reads each expert weight ONCE per tile).
// Bindings (5): 0=O ([M,top,rows]), 1=X ([M,cols]), 2=W (expert_file), 3=TILES, 4=ITEMS
static const char* glsl_gemm_expert_gu_fused_body = R"(
layout(local_size_x=256) in;
layout(set=0,binding=0) writeonly buffer O { float outv[]; };
layout(set=0,binding=1) readonly buffer X { float x[]; };
layout(set=0,binding=3) readonly buffer TILES { ivec4 tiles[]; };
layout(set=0,binding=4) readonly buffer ITEMS { ivec2 items[]; };
layout(push_constant) uniform PC { int base_gate; int base_up; int rows; int cols; int top; };
%%BDOT%%
void main(){
    int tile_id = int(gl_WorkGroupID.y);
    if(tile_id >= tiles[0].x) return;  // uniform exit before init_iq_tables()
    init_iq_tables();
    int row = int(gl_WorkGroupID.x) * int(gl_NumSubgroups) + int(gl_SubgroupID);
    if(row >= rows) return;
    ivec4 tl = tiles[1 + tile_id];
    int eid = tl.x, off = tl.y, cnt = tl.z;
    int lane = int(gl_SubgroupInvocationID), sz = int(gl_SubgroupSize);

    ivec2 it0 = items[off];
    ivec2 it1 = (cnt>1) ? items[off+1] : it0;
    ivec2 it2 = (cnt>2) ? items[off+2] : it0;
    ivec2 it3 = (cnt>3) ? items[off+3] : it0;
    ivec2 it4 = (cnt>4) ? items[off+4] : it0;
    ivec2 it5 = (cnt>5) ? items[off+5] : it0;
    ivec2 it6 = (cnt>6) ? items[off+6] : it0;
    ivec2 it7 = (cnt>7) ? items[off+7] : it0;

    int stride = (cols / QT_BLOCK_ELEMS) * QT_BLOCK_BYTES;
    int eoff = (eid * rows + row) * stride;
    float g0,g1,g2,g3,g4,g5,g6,g7;
    float u0,u1,u2,u3,u4,u5,u6,u7;
    row_dot_m8(base_gate + eoff, cols, cnt, lane, sz,
               it0.x*cols, it1.x*cols, it2.x*cols, it3.x*cols,
               it4.x*cols, it5.x*cols, it6.x*cols, it7.x*cols,
               g0,g1,g2,g3,g4,g5,g6,g7);
    row_dot_m8(base_up + eoff, cols, cnt, lane, sz,
               it0.x*cols, it1.x*cols, it2.x*cols, it3.x*cols,
               it4.x*cols, it5.x*cols, it6.x*cols, it7.x*cols,
               u0,u1,u2,u3,u4,u5,u6,u7);
    if(subgroupElect()){
        outv[(it0.x * top + it0.y) * rows + row] = (g0 / (1.0 + exp(-g0))) * u0;
        if(cnt>1) outv[(it1.x * top + it1.y) * rows + row] = (g1 / (1.0 + exp(-g1))) * u1;
        if(cnt>2) outv[(it2.x * top + it2.y) * rows + row] = (g2 / (1.0 + exp(-g2))) * u2;
        if(cnt>3) outv[(it3.x * top + it3.y) * rows + row] = (g3 / (1.0 + exp(-g3))) * u3;
        if(cnt>4) outv[(it4.x * top + it4.y) * rows + row] = (g4 / (1.0 + exp(-g4))) * u4;
        if(cnt>5) outv[(it5.x * top + it5.y) * rows + row] = (g5 / (1.0 + exp(-g5))) * u5;
        if(cnt>6) outv[(it6.x * top + it6.y) * rows + row] = (g6 / (1.0 + exp(-g6))) * u6;
        if(cnt>7) outv[(it7.x * top + it7.y) * rows + row] = (g7 / (1.0 + exp(-g7))) * u7;
    }
}
)";

// 3. Grouped MoE Unfused Gate/Up GEMM (for mixed-quant gate/up layers).
// Bindings (5): 0=O ([M,top,rows]), 1=X ([M,cols]), 2=W, 3=TILES, 4=ITEMS
static const char* glsl_gemm_expert_gu_body = R"(
layout(local_size_x=256) in;
layout(set=0,binding=0) writeonly buffer O { float outv[]; };
layout(set=0,binding=1) readonly buffer X { float x[]; };
layout(set=0,binding=3) readonly buffer TILES { ivec4 tiles[]; };
layout(set=0,binding=4) readonly buffer ITEMS { ivec2 items[]; };
layout(push_constant) uniform PC { int base_byte; int rows; int cols; int top; };
%%BDOT%%
void main(){
    int tile_id = int(gl_WorkGroupID.y);
    if(tile_id >= tiles[0].x) return;
    init_iq_tables();
    int row = int(gl_WorkGroupID.x) * int(gl_NumSubgroups) + int(gl_SubgroupID);
    if(row >= rows) return;
    ivec4 tl = tiles[1 + tile_id];
    int eid = tl.x, off = tl.y, cnt = tl.z;
    int lane = int(gl_SubgroupInvocationID), sz = int(gl_SubgroupSize);

    ivec2 it0 = items[off];
    ivec2 it1 = (cnt>1) ? items[off+1] : it0;
    ivec2 it2 = (cnt>2) ? items[off+2] : it0;
    ivec2 it3 = (cnt>3) ? items[off+3] : it0;
    ivec2 it4 = (cnt>4) ? items[off+4] : it0;
    ivec2 it5 = (cnt>5) ? items[off+5] : it0;
    ivec2 it6 = (cnt>6) ? items[off+6] : it0;
    ivec2 it7 = (cnt>7) ? items[off+7] : it0;

    int stride = (cols / QT_BLOCK_ELEMS) * QT_BLOCK_BYTES;
    int rb = base_byte + (eid * rows + row) * stride;
    float a0,a1,a2,a3,a4,a5,a6,a7;
    row_dot_m8(rb, cols, cnt, lane, sz,
               it0.x*cols, it1.x*cols, it2.x*cols, it3.x*cols,
               it4.x*cols, it5.x*cols, it6.x*cols, it7.x*cols,
               a0,a1,a2,a3,a4,a5,a6,a7);
    if(subgroupElect()){
        outv[(it0.x * top + it0.y) * rows + row] = a0;
        if(cnt>1) outv[(it1.x * top + it1.y) * rows + row] = a1;
        if(cnt>2) outv[(it2.x * top + it2.y) * rows + row] = a2;
        if(cnt>3) outv[(it3.x * top + it3.y) * rows + row] = a3;
        if(cnt>4) outv[(it4.x * top + it4.y) * rows + row] = a4;
        if(cnt>5) outv[(it5.x * top + it5.y) * rows + row] = a5;
        if(cnt>6) outv[(it6.x * top + it6.y) * rows + row] = a6;
        if(cnt>7) outv[(it7.x * top + it7.y) * rows + row] = a7;
    }
}
)";

// 4. Grouped MoE Weighted Down GEMM (conflict-free write to [M, top, rows],
//    reduced into x_hc by glsl_hc_finish_batched with reduce_top=8).
// Bindings (6): 0=O ([M,top,rows]), 1=X ([M,top,cols]), 2=W, 3=TILES, 4=ITEMS, 5=RW ([M,top])
static const char* glsl_gemm_expert_down_body = R"(
layout(local_size_x=256) in;
layout(set=0,binding=0) writeonly buffer O { float outv[]; };
layout(set=0,binding=1) readonly buffer X { float x[]; };
layout(set=0,binding=3) readonly buffer TILES { ivec4 tiles[]; };
layout(set=0,binding=4) readonly buffer ITEMS { ivec2 items[]; };
layout(set=0,binding=5) readonly buffer RW { float rw[]; };
layout(push_constant) uniform PC { int base_byte; int rows; int cols; int top; };
%%BDOT%%
void main(){
    int tile_id = int(gl_WorkGroupID.y);
    if(tile_id >= tiles[0].x) return;
    init_iq_tables();
    int row = int(gl_WorkGroupID.x) * int(gl_NumSubgroups) + int(gl_SubgroupID);
    if(row >= rows) return;
    ivec4 tl = tiles[1 + tile_id];
    int eid = tl.x, off = tl.y, cnt = tl.z;
    int lane = int(gl_SubgroupInvocationID), sz = int(gl_SubgroupSize);

    ivec2 it0 = items[off];
    ivec2 it1 = (cnt>1) ? items[off+1] : it0;
    ivec2 it2 = (cnt>2) ? items[off+2] : it0;
    ivec2 it3 = (cnt>3) ? items[off+3] : it0;
    ivec2 it4 = (cnt>4) ? items[off+4] : it0;
    ivec2 it5 = (cnt>5) ? items[off+5] : it0;
    ivec2 it6 = (cnt>6) ? items[off+6] : it0;
    ivec2 it7 = (cnt>7) ? items[off+7] : it0;

    int p0 = it0.x*top+it0.y, p1 = it1.x*top+it1.y, p2 = it2.x*top+it2.y, p3 = it3.x*top+it3.y;
    int p4 = it4.x*top+it4.y, p5 = it5.x*top+it5.y, p6 = it6.x*top+it6.y, p7 = it7.x*top+it7.y;

    int stride = (cols / QT_BLOCK_ELEMS) * QT_BLOCK_BYTES;
    int rb = base_byte + (eid * rows + row) * stride;
    float a0,a1,a2,a3,a4,a5,a6,a7;
    row_dot_m8(rb, cols, cnt, lane, sz,
               p0*cols, p1*cols, p2*cols, p3*cols, p4*cols, p5*cols, p6*cols, p7*cols,
               a0,a1,a2,a3,a4,a5,a6,a7);
    if(subgroupElect()){
        outv[p0 * rows + row] = a0 * rw[p0];
        if(cnt>1) outv[p1 * rows + row] = a1 * rw[p1];
        if(cnt>2) outv[p2 * rows + row] = a2 * rw[p2];
        if(cnt>3) outv[p3 * rows + row] = a3 * rw[p3];
        if(cnt>4) outv[p4 * rows + row] = a4 * rw[p4];
        if(cnt>5) outv[p5 * rows + row] = a5 * rw[p5];
        if(cnt>6) outv[p6 * rows + row] = a6 * rw[p6];
        if(cnt>7) outv[p7 * rows + row] = a7 * rw[p7];
    }
}
)";

// 2b. Cache-aware Grouped MoE Fused Gate+Up+SiLU GEMM (bindings: 0=O, 1=X, 2=W, 3=TILES, 4=ITEMS, 5=WPOOL, 6=CMAP)
static const char* glsl_gemm_expert_gu_fused_c_body = R"(
layout(local_size_x=256) in;
layout(set=0,binding=0) writeonly buffer O { float outv[]; };
layout(set=0,binding=1) readonly buffer X { float x[]; };
layout(set=0,binding=3) readonly buffer TILES { ivec4 tiles[]; };
layout(set=0,binding=4) readonly buffer ITEMS { ivec2 items[]; };
layout(push_constant) uniform PC {
    int base_gate; int base_up; int rows; int cols; int top;
    int cmap_base; int slot_bytes; int pool_off_gate; int pool_off_up;
};
%%BDOT%%
void main(){
    int tile_id = int(gl_WorkGroupID.y);
    if(tile_id >= tiles[0].x) return;
    init_iq_tables();
    int row = int(gl_WorkGroupID.x) * int(gl_NumSubgroups) + int(gl_SubgroupID);
    if(row >= rows) return;
    ivec4 tl = tiles[1 + tile_id];
    int eid = tl.x, off = tl.y, cnt = tl.z;
    int lane = int(gl_SubgroupInvocationID), sz = int(gl_SubgroupSize);
    ivec2 it0 = items[off];
    ivec2 it1 = (cnt>1) ? items[off+1] : it0;
    ivec2 it2 = (cnt>2) ? items[off+2] : it0;
    ivec2 it3 = (cnt>3) ? items[off+3] : it0;
    ivec2 it4 = (cnt>4) ? items[off+4] : it0;
    ivec2 it5 = (cnt>5) ? items[off+5] : it0;
    ivec2 it6 = (cnt>6) ? items[off+6] : it0;
    ivec2 it7 = (cnt>7) ? items[off+7] : it0;
    int stride = (cols / QT_BLOCK_ELEMS) * QT_BLOCK_BYTES;
    int cslot = cmap[cmap_base + eid];
    float g0,g1,g2,g3,g4,g5,g6,g7;
    float u0,u1,u2,u3,u4,u5,u6,u7;
    if(cslot >= 0){
        int pb = cslot * slot_bytes;
        p_row_dot_m8(pb + pool_off_gate + row * stride, cols, cnt, lane, sz,
                     it0.x*cols, it1.x*cols, it2.x*cols, it3.x*cols,
                     it4.x*cols, it5.x*cols, it6.x*cols, it7.x*cols,
                     g0,g1,g2,g3,g4,g5,g6,g7);
        p_row_dot_m8(pb + pool_off_up + row * stride, cols, cnt, lane, sz,
                     it0.x*cols, it1.x*cols, it2.x*cols, it3.x*cols,
                     it4.x*cols, it5.x*cols, it6.x*cols, it7.x*cols,
                     u0,u1,u2,u3,u4,u5,u6,u7);
    }else{
        int eoff = (eid * rows + row) * stride;
        row_dot_m8(base_gate + eoff, cols, cnt, lane, sz,
                   it0.x*cols, it1.x*cols, it2.x*cols, it3.x*cols,
                   it4.x*cols, it5.x*cols, it6.x*cols, it7.x*cols,
                   g0,g1,g2,g3,g4,g5,g6,g7);
        row_dot_m8(base_up + eoff, cols, cnt, lane, sz,
                   it0.x*cols, it1.x*cols, it2.x*cols, it3.x*cols,
                   it4.x*cols, it5.x*cols, it6.x*cols, it7.x*cols,
                   u0,u1,u2,u3,u4,u5,u6,u7);
    }
    if(subgroupElect()){
        outv[(it0.x * top + it0.y) * rows + row] = (g0 / (1.0 + exp(-g0))) * u0;
        if(cnt>1) outv[(it1.x * top + it1.y) * rows + row] = (g1 / (1.0 + exp(-g1))) * u1;
        if(cnt>2) outv[(it2.x * top + it2.y) * rows + row] = (g2 / (1.0 + exp(-g2))) * u2;
        if(cnt>3) outv[(it3.x * top + it3.y) * rows + row] = (g3 / (1.0 + exp(-g3))) * u3;
        if(cnt>4) outv[(it4.x * top + it4.y) * rows + row] = (g4 / (1.0 + exp(-g4))) * u4;
        if(cnt>5) outv[(it5.x * top + it5.y) * rows + row] = (g5 / (1.0 + exp(-g5))) * u5;
        if(cnt>6) outv[(it6.x * top + it6.y) * rows + row] = (g6 / (1.0 + exp(-g6))) * u6;
        if(cnt>7) outv[(it7.x * top + it7.y) * rows + row] = (g7 / (1.0 + exp(-g7))) * u7;
    }
}
)";

// 4b. Cache-aware Grouped MoE Weighted Down GEMM (bindings: 0=O, 1=X, 2=W, 3=TILES, 4=ITEMS, 5=RW, 6=WPOOL, 7=CMAP)
static const char* glsl_gemm_expert_down_c_body = R"(
layout(local_size_x=256) in;
layout(set=0,binding=0) writeonly buffer O { float outv[]; };
layout(set=0,binding=1) readonly buffer X { float x[]; };
layout(set=0,binding=3) readonly buffer TILES { ivec4 tiles[]; };
layout(set=0,binding=4) readonly buffer ITEMS { ivec2 items[]; };
layout(set=0,binding=5) readonly buffer RW { float rw[]; };
layout(push_constant) uniform PC {
    int base_byte; int rows; int cols; int top;
    int cmap_base; int slot_bytes; int pool_off_down; int unused;
};
%%BDOT%%
void main(){
    int tile_id = int(gl_WorkGroupID.y);
    if(tile_id >= tiles[0].x) return;
    init_iq_tables();
    int row = int(gl_WorkGroupID.x) * int(gl_NumSubgroups) + int(gl_SubgroupID);
    if(row >= rows) return;
    ivec4 tl = tiles[1 + tile_id];
    int eid = tl.x, off = tl.y, cnt = tl.z;
    int lane = int(gl_SubgroupInvocationID), sz = int(gl_SubgroupSize);
    ivec2 it0 = items[off];
    ivec2 it1 = (cnt>1) ? items[off+1] : it0;
    ivec2 it2 = (cnt>2) ? items[off+2] : it0;
    ivec2 it3 = (cnt>3) ? items[off+3] : it0;
    ivec2 it4 = (cnt>4) ? items[off+4] : it0;
    ivec2 it5 = (cnt>5) ? items[off+5] : it0;
    ivec2 it6 = (cnt>6) ? items[off+6] : it0;
    ivec2 it7 = (cnt>7) ? items[off+7] : it0;
    int p0 = it0.x*top+it0.y, p1 = it1.x*top+it1.y, p2 = it2.x*top+it2.y, p3 = it3.x*top+it3.y;
    int p4 = it4.x*top+it4.y, p5 = it5.x*top+it5.y, p6 = it6.x*top+it6.y, p7 = it7.x*top+it7.y;
    int stride = (cols / QT_BLOCK_ELEMS) * QT_BLOCK_BYTES;
    int cslot = cmap[cmap_base + eid];
    float a0,a1,a2,a3,a4,a5,a6,a7;
    if(cslot >= 0){
        int rb = cslot * slot_bytes + pool_off_down + row * stride;
        p_row_dot_m8(rb, cols, cnt, lane, sz,
                     p0*cols, p1*cols, p2*cols, p3*cols, p4*cols, p5*cols, p6*cols, p7*cols,
                     a0,a1,a2,a3,a4,a5,a6,a7);
    }else{
        int rb = base_byte + (eid * rows + row) * stride;
        row_dot_m8(rb, cols, cnt, lane, sz,
                   p0*cols, p1*cols, p2*cols, p3*cols, p4*cols, p5*cols, p6*cols, p7*cols,
                   a0,a1,a2,a3,a4,a5,a6,a7);
    }
    if(subgroupElect()){
        outv[p0 * rows + row] = a0 * rw[p0];
        if(cnt>1) outv[p1 * rows + row] = a1 * rw[p1];
        if(cnt>2) outv[p2 * rows + row] = a2 * rw[p2];
        if(cnt>3) outv[p3 * rows + row] = a3 * rw[p3];
        if(cnt>4) outv[p4 * rows + row] = a4 * rw[p4];
        if(cnt>5) outv[p5 * rows + row] = a5 * rw[p5];
        if(cnt>6) outv[p6 * rows + row] = a6 * rw[p6];
        if(cnt>7) outv[p7 * rows + row] = a7 * rw[p7];
    }
}
)";

// 5. Batched quantized embed (reuses block decoders directly).
// Bindings (3): 0=O ([M, streams, dim]), 1=W (via QW_BINDING=1), 2=TOKS ([M])
// Grid: (1, M, 1), local_size_x = 256.
static const char* glsl_embed_quant_batched_body = R"(
layout(local_size_x=256) in;
layout(set=0,binding=0) writeonly buffer O { float o[]; };
layout(set=0,binding=2) readonly buffer T { int toks[]; };
layout(push_constant) uniform PC { int k; int M; int streams; int base_byte; };
void main(){
    init_iq_tables();
    int m = int(gl_WorkGroupID.y);
    if(m >= M) return;
    int t = int(gl_LocalInvocationID.x);
    int tok = toks[m];
    int stride = (k / QT_BLOCK_ELEMS) * QT_BLOCK_BYTES;
    int rb = base_byte + tok * stride;
    int mbase = m * streams * k;
#if QT_BLOCK_ELEMS == 256
    int nb = k >> 8;
    int blk0 = t >> 5, sub = t & 31;
    for(int b = blk0; b < nb; b += 8){
        float w0,w1,w2,w3,w4,w5,w6,w7;
        decode8_block(rb + b * QT_BLOCK_BYTES, sub, w0,w1,w2,w3,w4,w5,w6,w7);
        int c0 = (b << 8) + (sub << 3);
        for(int s = 0; s < streams; ++s){
            int dst = mbase + s * k + c0;
            o[dst+0]=w0; o[dst+1]=w1; o[dst+2]=w2; o[dst+3]=w3;
            o[dst+4]=w4; o[dst+5]=w5; o[dst+6]=w6; o[dst+7]=w7;
        }
    }
#elif defined(QT_Q8_0)
    int nb = k >> 5;
    int blk0 = t >> 3, sub = t & 7;
    for(int b = blk0; b < nb; b += 32){
        float w0,w1,w2,w3;
        decode4_q8(rb + b * QT_BLOCK_BYTES, sub, w0,w1,w2,w3);
        int c0 = (b << 5) + (sub << 2);
        for(int s = 0; s < streams; ++s){
            int dst = mbase + s * k + c0;
            o[dst+0]=w0; o[dst+1]=w1; o[dst+2]=w2; o[dst+3]=w3;
        }
    }
#else
    int nb = k >> 5;
    int blk0 = t >> 4, sub = t & 15;
    for(int b = blk0; b < nb; b += 16){
        float wl, wh;
        decode2_nib32(rb + b * QT_BLOCK_BYTES, sub, wl, wh);
        int c0 = (b << 5) + sub;
        for(int s = 0; s < streams; ++s){
            int dst = mbase + s * k + c0;
            o[dst] = wl; o[dst + 16] = wh;
        }
    }
#endif
}
)";

// ----------------------------------------------------------------------------
// Grouped F16 Converted Expert GEMMs (for any FP16-converted layers)

static const char* glsl_gemm_expert_gu_f16_batched = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=256) in;
layout(set=0,binding=0) writeonly buffer O { float outv[]; };
layout(set=0,binding=1) readonly buffer X { float x[]; };
layout(set=0,binding=2) readonly buffer WG { uint wg[]; };
layout(set=0,binding=3) readonly buffer WU { uint wu[]; };
layout(set=0,binding=4) readonly buffer TILES { ivec4 tiles[]; };
layout(set=0,binding=5) readonly buffer ITEMS { ivec2 items[]; };
layout(push_constant) uniform PC { int unused0; int rows; int cols; int top; };
void main(){
    int tile_id = int(gl_WorkGroupID.y);
    if(tile_id >= tiles[0].x) return;
    int row = int(gl_WorkGroupID.x) * int(gl_NumSubgroups) + int(gl_SubgroupID);
    if(row >= rows) return;
    ivec4 tl = tiles[1 + tile_id];
    int eid = tl.x, off = tl.y, cnt = tl.z;
    int lane = int(gl_SubgroupInvocationID), sz = int(gl_SubgroupSize);
    ivec2 it0 = items[off];
    ivec2 it1 = (cnt>1)?items[off+1]:it0; ivec2 it2 = (cnt>2)?items[off+2]:it0; ivec2 it3 = (cnt>3)?items[off+3]:it0;
    ivec2 it4 = (cnt>4)?items[off+4]:it0; ivec2 it5 = (cnt>5)?items[off+5]:it0; ivec2 it6 = (cnt>6)?items[off+6]:it0; ivec2 it7 = (cnt>7)?items[off+7]:it0;
    int words = cols >> 1, wb = (eid * rows + row) * words;
    float g0=0.0,g1=0.0,g2=0.0,g3=0.0,g4=0.0,g5=0.0,g6=0.0,g7=0.0;
    float u0=0.0,u1=0.0,u2=0.0,u3=0.0,u4=0.0,u5=0.0,u6=0.0,u7=0.0;
    for(int j = lane; j < words; j += sz){
        vec2 hg = unpackHalf2x16(wg[wb + j]);
        vec2 hu = unpackHalf2x16(wu[wb + j]);
        int c = j << 1;
        vec2 xv;
        xv=vec2(x[it0.x*cols+c],x[it0.x*cols+c+1]); g0+=dot(hg,xv); u0+=dot(hu,xv);
        if(cnt>1){ xv=vec2(x[it1.x*cols+c],x[it1.x*cols+c+1]); g1+=dot(hg,xv); u1+=dot(hu,xv); }
        if(cnt>2){ xv=vec2(x[it2.x*cols+c],x[it2.x*cols+c+1]); g2+=dot(hg,xv); u2+=dot(hu,xv); }
        if(cnt>3){ xv=vec2(x[it3.x*cols+c],x[it3.x*cols+c+1]); g3+=dot(hg,xv); u3+=dot(hu,xv); }
        if(cnt>4){ xv=vec2(x[it4.x*cols+c],x[it4.x*cols+c+1]); g4+=dot(hg,xv); u4+=dot(hu,xv); }
        if(cnt>5){ xv=vec2(x[it5.x*cols+c],x[it5.x*cols+c+1]); g5+=dot(hg,xv); u5+=dot(hu,xv); }
        if(cnt>6){ xv=vec2(x[it6.x*cols+c],x[it6.x*cols+c+1]); g6+=dot(hg,xv); u6+=dot(hu,xv); }
        if(cnt>7){ xv=vec2(x[it7.x*cols+c],x[it7.x*cols+c+1]); g7+=dot(hg,xv); u7+=dot(hu,xv); }
    }
    g0=subgroupAdd(g0); u0=subgroupAdd(u0);
    if(cnt>1){ g1=subgroupAdd(g1); u1=subgroupAdd(u1); }
    if(cnt>2){ g2=subgroupAdd(g2); u2=subgroupAdd(u2); }
    if(cnt>3){ g3=subgroupAdd(g3); u3=subgroupAdd(u3); }
    if(cnt>4){ g4=subgroupAdd(g4); u4=subgroupAdd(u4); }
    if(cnt>5){ g5=subgroupAdd(g5); u5=subgroupAdd(u5); }
    if(cnt>6){ g6=subgroupAdd(g6); u6=subgroupAdd(u6); }
    if(cnt>7){ g7=subgroupAdd(g7); u7=subgroupAdd(u7); }
    if(subgroupElect()){
        outv[(it0.x*top+it0.y)*rows+row] = (g0/(1.0+exp(-g0)))*u0;
        if(cnt>1) outv[(it1.x*top+it1.y)*rows+row] = (g1/(1.0+exp(-g1)))*u1;
        if(cnt>2) outv[(it2.x*top+it2.y)*rows+row] = (g2/(1.0+exp(-g2)))*u2;
        if(cnt>3) outv[(it3.x*top+it3.y)*rows+row] = (g3/(1.0+exp(-g3)))*u3;
        if(cnt>4) outv[(it4.x*top+it4.y)*rows+row] = (g4/(1.0+exp(-g4)))*u4;
        if(cnt>5) outv[(it5.x*top+it5.y)*rows+row] = (g5/(1.0+exp(-g5)))*u5;
        if(cnt>6) outv[(it6.x*top+it6.y)*rows+row] = (g6/(1.0+exp(-g6)))*u6;
        if(cnt>7) outv[(it7.x*top+it7.y)*rows+row] = (g7/(1.0+exp(-g7)))*u7;
    }
}
)";

static const char* glsl_gemm_expert_down_f16_batched = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=256) in;
layout(set=0,binding=0) writeonly buffer O { float outv[]; };
layout(set=0,binding=1) readonly buffer X { float x[]; };
layout(set=0,binding=2) readonly buffer W { uint w[]; };
layout(set=0,binding=3) readonly buffer TILES { ivec4 tiles[]; };
layout(set=0,binding=4) readonly buffer ITEMS { ivec2 items[]; };
layout(set=0,binding=5) readonly buffer RW { float rw[]; };
layout(push_constant) uniform PC { int base; int rows; int cols; int top; };
void main(){
    int tile_id = int(gl_WorkGroupID.y);
    if(tile_id >= tiles[0].x) return;
    int row = int(gl_WorkGroupID.x) * int(gl_NumSubgroups) + int(gl_SubgroupID);
    if(row >= rows) return;
    ivec4 tl = tiles[1 + tile_id];
    int eid = tl.x, off = tl.y, cnt = tl.z;
    int lane = int(gl_SubgroupInvocationID), sz = int(gl_SubgroupSize);
    ivec2 it0 = items[off];
    ivec2 it1 = (cnt>1)?items[off+1]:it0; ivec2 it2 = (cnt>2)?items[off+2]:it0; ivec2 it3 = (cnt>3)?items[off+3]:it0;
    ivec2 it4 = (cnt>4)?items[off+4]:it0; ivec2 it5 = (cnt>5)?items[off+5]:it0; ivec2 it6 = (cnt>6)?items[off+6]:it0; ivec2 it7 = (cnt>7)?items[off+7]:it0;
    int p0=it0.x*top+it0.y, p1=it1.x*top+it1.y, p2=it2.x*top+it2.y, p3=it3.x*top+it3.y;
    int p4=it4.x*top+it4.y, p5=it5.x*top+it5.y, p6=it6.x*top+it6.y, p7=it7.x*top+it7.y;
    int words = cols >> 1, wb = (base >> 1) + (eid * rows + row) * words;
    float a0=0.0,a1=0.0,a2=0.0,a3=0.0,a4=0.0,a5=0.0,a6=0.0,a7=0.0;
    for(int j = lane; j < words; j += sz){
        vec2 hw = unpackHalf2x16(w[wb + j]);
        int c = j << 1;
        a0 += dot(hw, vec2(x[p0*cols+c], x[p0*cols+c+1]));
        if(cnt>1) a1 += dot(hw, vec2(x[p1*cols+c], x[p1*cols+c+1]));
        if(cnt>2) a2 += dot(hw, vec2(x[p2*cols+c], x[p2*cols+c+1]));
        if(cnt>3) a3 += dot(hw, vec2(x[p3*cols+c], x[p3*cols+c+1]));
        if(cnt>4) a4 += dot(hw, vec2(x[p4*cols+c], x[p4*cols+c+1]));
        if(cnt>5) a5 += dot(hw, vec2(x[p5*cols+c], x[p5*cols+c+1]));
        if(cnt>6) a6 += dot(hw, vec2(x[p6*cols+c], x[p6*cols+c+1]));
        if(cnt>7) a7 += dot(hw, vec2(x[p7*cols+c], x[p7*cols+c+1]));
    }
    a0=subgroupAdd(a0);
    if(cnt>1) a1=subgroupAdd(a1); if(cnt>2) a2=subgroupAdd(a2); if(cnt>3) a3=subgroupAdd(a3);
    if(cnt>4) a4=subgroupAdd(a4); if(cnt>5) a5=subgroupAdd(a5); if(cnt>6) a6=subgroupAdd(a6); if(cnt>7) a7=subgroupAdd(a7);
    if(subgroupElect()){
        outv[p0*rows+row] = a0 * rw[p0];
        if(cnt>1) outv[p1*rows+row] = a1 * rw[p1];
        if(cnt>2) outv[p2*rows+row] = a2 * rw[p2];
        if(cnt>3) outv[p3*rows+row] = a3 * rw[p3];
        if(cnt>4) outv[p4*rows+row] = a4 * rw[p4];
        if(cnt>5) outv[p5*rows+row] = a5 * rw[p5];
        if(cnt>6) outv[p6*rows+row] = a6 * rw[p6];
        if(cnt>7) outv[p7*rows+row] = a7 * rw[p7];
    }
}
)";

// ----------------------------------------------------------------------------
// Batched Quant Shader Builder

static std::string build_unified_quant_batch_shader36(const std::string& iq_tables,
                                                      const char* body,
                                                      uint32_t ty,
                                                      bool use_subgroups,
                                                      int w_binding = 2,
                                                      int pool_binding = -1,
                                                      int map_binding = -1) {
    const char* def = qt_define_for_type36(ty);
    if (!def) throw std::runtime_error("unsupported batched quant shader type " + std::to_string(ty));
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
    out += glsl_quant_decode_helpers;
    std::string bdot(glsl_quant_batch_dot8);
    if (pool_binding >= 0 && map_binding >= 0 && use_subgroups) {
        std::string h(glsl_quant_helpers_unified);
        const size_t h0 = h.find("uint get_byte_w");
        const size_t h1 = h.find("#if defined(QT_IQ2XXS)");
        if (h0 != std::string::npos && h1 != std::string::npos && h1 > h0) {
            std::string pcode = h.substr(h0, h1 - h0) + "\n"
                              + std::string(glsl_quant_decode_helpers) + "\n"
                              + std::string(glsl_quant_batch_dot8);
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
            rename_fn(pcode, "qw_word",       "qw_word_p");
            rename_fn(pcode, "get_byte_w",    "p_get_byte_w");
            rename_fn(pcode, "get_u16_w",     "p_get_u16_w");
            rename_fn(pcode, "get_u32_w",     "p_get_u32_w");
            rename_fn(pcode, "half_w",        "p_half_w");
            rename_fn(pcode, "int8_w",        "p_int8_w");
            rename_fn(pcode, "scale_min_k4",  "p_scale_min_k4");
            rename_fn(pcode, "decode8_block", "p_decode8_block");
            rename_fn(pcode, "decode4_q8",    "p_decode4_q8");
            rename_fn(pcode, "decode2_nib32", "p_decode2_nib32");
            rename_fn(pcode, "row_dot_m8",    "p_row_dot_m8");
            bdot += "\n" + pcode;
        }
    }
    std::string b(body);
    const std::string marker = "%%BDOT%%";
    size_t pos = b.find(marker);
    if (pos != std::string::npos) b.replace(pos, marker.size(), bdot);
    out += b;
    return out;
}