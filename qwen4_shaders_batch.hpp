#pragma once

#include "qwen4_common.hpp"

constexpr int PREFILL_BATCH_MAX = 32;

// ----------------------------------------------------------------------------
// Batched Push Constant Structs

struct PCGemm36 { int k, n, M, accum, out_offset, o_stride; };
struct PCGemm2_36 { int k, n0, n1, M, accum; };
struct PCGemmQ36 { int k, n, M, accum, out_offset, o_stride, base_byte; };
struct PCRmsB36 { int size, M, x_stride, o_stride; };
struct PCHCLoB36 { int n_out, in_dim, n_lo; float inv_hc; int M; };
struct PCHCGmB36 { int dim, n_lo, has_inject, hc, M; };
struct PCHCFinishB36 { int dim, hc, mode, M, reduce_top; };
struct PCGdnConvB36 { int slot, channels, M, stride, save_m0; };
struct PCGdnUpdB36 { int slot, heads, dim, q_heads, M, save_m0; };
struct PCGdnNormB36 { int heads, dim, act, y_stride, z_off; };
struct PCAttnCausB36 { int pos0, seq, slot, kv_heads, kv_mul, head_dim; float scale; };
struct PCPleConvB36 { int slot, channels, kern, dil, M, save_m0; };
struct PCMoeGrp36 { int M, top, n_exp, unused; };
struct PCExpGuB36 { int base_gate, base_up, rows, cols, top; };
struct PCExpDnB36 { int base_byte, rows, cols, top; };

// ----------------------------------------------------------------------------
// Batched Embed (F16)

static const char* glsl_embed_f16_batched = R"(
#version 450
layout(local_size_x=256) in;
layout(set=0,binding=0) writeonly buffer O { float o[]; };
layout(set=0,binding=1) readonly buffer W { uint w[]; };
layout(set=0,binding=2) readonly buffer T { int toks[]; };
layout(push_constant) uniform PC { int batch; int dim; int streams; int unused; };
float half_at(int i){ uint z = w[i >> 1]; return unpackHalf2x16((i & 1) == 0 ? z : (z >> 16)).x; }
void main(){
    int b = int(gl_WorkGroupID.y);
    int i = int(gl_WorkGroupID.x) * 256 + int(gl_LocalInvocationID.x);
    int total = dim * streams;
    if(b >= batch || i >= total) return;
    int tok = toks[b];
    o[b * total + i] = half_at(tok * dim + (i % dim));
}
)";

// ----------------------------------------------------------------------------
// Batched F16 & F32 GEMM (BM = 8 tokens/tile, 1 row/subgroup, scalar regs)

static const char* glsl_gemm_f16_batched = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=256) in;
layout(set=0,binding=0) buffer O { float o[]; };
layout(set=0,binding=1) readonly buffer X { float x[]; };
layout(set=0,binding=2) readonly buffer W { uint w[]; };
layout(push_constant) uniform PC { int k; int n; int M; int accum; int out_offset; int o_stride; };
void main(){
    int row = int(gl_WorkGroupID.x) * int(gl_NumSubgroups) + int(gl_SubgroupID);
    int m_base = int(gl_WorkGroupID.y) * 8;
    if(row >= n || m_base >= M) return;
    int m_cnt = min(8, M - m_base);
    int lane = int(gl_SubgroupInvocationID), sz = int(gl_SubgroupSize);
    float a0=0.0, a1=0.0, a2=0.0, a3=0.0, a4=0.0, a5=0.0, a6=0.0, a7=0.0;
    int words = k >> 1;
    int wb = row * words;
    int xb0 = m_base * k;

    if((k & 3) == 0 && m_cnt == 8){
        int pairs = k >> 2;
        for(int p = lane; p < pairs; p += sz){
            int j = p << 1, c = p << 2;
            vec2 h0 = unpackHalf2x16(w[wb + j]);
            vec2 h1 = unpackHalf2x16(w[wb + j + 1]);
            int xi = xb0 + c;
            a0 += dot(h0, vec2(x[xi], x[xi+1])) + dot(h1, vec2(x[xi+2], x[xi+3])); xi += k;
            a1 += dot(h0, vec2(x[xi], x[xi+1])) + dot(h1, vec2(x[xi+2], x[xi+3])); xi += k;
            a2 += dot(h0, vec2(x[xi], x[xi+1])) + dot(h1, vec2(x[xi+2], x[xi+3])); xi += k;
            a3 += dot(h0, vec2(x[xi], x[xi+1])) + dot(h1, vec2(x[xi+2], x[xi+3])); xi += k;
            a4 += dot(h0, vec2(x[xi], x[xi+1])) + dot(h1, vec2(x[xi+2], x[xi+3])); xi += k;
            a5 += dot(h0, vec2(x[xi], x[xi+1])) + dot(h1, vec2(x[xi+2], x[xi+3])); xi += k;
            a6 += dot(h0, vec2(x[xi], x[xi+1])) + dot(h1, vec2(x[xi+2], x[xi+3])); xi += k;
            a7 += dot(h0, vec2(x[xi], x[xi+1])) + dot(h1, vec2(x[xi+2], x[xi+3]));
        }
    }else{
        for(int j = lane; j < words; j += sz){
            vec2 h = unpackHalf2x16(w[wb + j]);
            int xi = xb0 + (j << 1);
            a0 += dot(h, vec2(x[xi], x[xi+1])); xi += k;
            if(m_cnt > 1){ a1 += dot(h, vec2(x[xi], x[xi+1])); xi += k; }
            if(m_cnt > 2){ a2 += dot(h, vec2(x[xi], x[xi+1])); xi += k; }
            if(m_cnt > 3){ a3 += dot(h, vec2(x[xi], x[xi+1])); xi += k; }
            if(m_cnt > 4){ a4 += dot(h, vec2(x[xi], x[xi+1])); xi += k; }
            if(m_cnt > 5){ a5 += dot(h, vec2(x[xi], x[xi+1])); xi += k; }
            if(m_cnt > 6){ a6 += dot(h, vec2(x[xi], x[xi+1])); xi += k; }
            if(m_cnt > 7){ a7 += dot(h, vec2(x[xi], x[xi+1])); }
        }
    }
    a0 = subgroupAdd(a0);
    if(m_cnt > 1) a1 = subgroupAdd(a1);
    if(m_cnt > 2) a2 = subgroupAdd(a2);
    if(m_cnt > 3) a3 = subgroupAdd(a3);
    if(m_cnt > 4) a4 = subgroupAdd(a4);
    if(m_cnt > 5) a5 = subgroupAdd(a5);
    if(m_cnt > 6) a6 = subgroupAdd(a6);
    if(m_cnt > 7) a7 = subgroupAdd(a7);
    if(subgroupElect()){
        int ob = m_base * o_stride + out_offset + row;
        o[ob] = (accum != 0 ? o[ob] : 0.0) + a0; ob += o_stride;
        if(m_cnt > 1){ o[ob] = (accum != 0 ? o[ob] : 0.0) + a1; ob += o_stride; }
        if(m_cnt > 2){ o[ob] = (accum != 0 ? o[ob] : 0.0) + a2; ob += o_stride; }
        if(m_cnt > 3){ o[ob] = (accum != 0 ? o[ob] : 0.0) + a3; ob += o_stride; }
        if(m_cnt > 4){ o[ob] = (accum != 0 ? o[ob] : 0.0) + a4; ob += o_stride; }
        if(m_cnt > 5){ o[ob] = (accum != 0 ? o[ob] : 0.0) + a5; ob += o_stride; }
        if(m_cnt > 6){ o[ob] = (accum != 0 ? o[ob] : 0.0) + a6; ob += o_stride; }
        if(m_cnt > 7){ o[ob] = (accum != 0 ? o[ob] : 0.0) + a7; }
    }
}
)";

static const char* glsl_gemm_f32_batched = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=256) in;
layout(set=0,binding=0) buffer O { float o[]; };
layout(set=0,binding=1) readonly buffer X { vec4 x4[]; };
layout(set=0,binding=2) readonly buffer W { vec4 w4[]; };
layout(push_constant) uniform PC { int k; int n; int M; int accum; int out_offset; int o_stride; };
void main(){
    int row = int(gl_WorkGroupID.x) * int(gl_NumSubgroups) + int(gl_SubgroupID);
    int m_base = int(gl_WorkGroupID.y) * 8;
    if(row >= n || m_base >= M) return;
    int m_cnt = min(8, M - m_base);
    int lane = int(gl_SubgroupInvocationID), sz = int(gl_SubgroupSize);
    float a0=0.0, a1=0.0, a2=0.0, a3=0.0, a4=0.0, a5=0.0, a6=0.0, a7=0.0;
    int k4 = k >> 2, wb = row * k4, xb0 = m_base * k4;
    for(int c = lane; c < k4; c += sz){
        vec4 wv = w4[wb + c];
        int xi = xb0 + c;
        a0 += dot(wv, x4[xi]); xi += k4;
        if(m_cnt > 1){ a1 += dot(wv, x4[xi]); xi += k4; }
        if(m_cnt > 2){ a2 += dot(wv, x4[xi]); xi += k4; }
        if(m_cnt > 3){ a3 += dot(wv, x4[xi]); xi += k4; }
        if(m_cnt > 4){ a4 += dot(wv, x4[xi]); xi += k4; }
        if(m_cnt > 5){ a5 += dot(wv, x4[xi]); xi += k4; }
        if(m_cnt > 6){ a6 += dot(wv, x4[xi]); xi += k4; }
        if(m_cnt > 7){ a7 += dot(wv, x4[xi]); }
    }
    a0 = subgroupAdd(a0);
    if(m_cnt > 1) a1 = subgroupAdd(a1);
    if(m_cnt > 2) a2 = subgroupAdd(a2);
    if(m_cnt > 3) a3 = subgroupAdd(a3);
    if(m_cnt > 4) a4 = subgroupAdd(a4);
    if(m_cnt > 5) a5 = subgroupAdd(a5);
    if(m_cnt > 6) a6 = subgroupAdd(a6);
    if(m_cnt > 7) a7 = subgroupAdd(a7);
    if(subgroupElect()){
        int ob = m_base * o_stride + out_offset + row;
        o[ob] = (accum != 0 ? o[ob] : 0.0) + a0; ob += o_stride;
        if(m_cnt > 1){ o[ob] = (accum != 0 ? o[ob] : 0.0) + a1; ob += o_stride; }
        if(m_cnt > 2){ o[ob] = (accum != 0 ? o[ob] : 0.0) + a2; ob += o_stride; }
        if(m_cnt > 3){ o[ob] = (accum != 0 ? o[ob] : 0.0) + a3; ob += o_stride; }
        if(m_cnt > 4){ o[ob] = (accum != 0 ? o[ob] : 0.0) + a4; ob += o_stride; }
        if(m_cnt > 5){ o[ob] = (accum != 0 ? o[ob] : 0.0) + a5; ob += o_stride; }
        if(m_cnt > 6){ o[ob] = (accum != 0 ? o[ob] : 0.0) + a6; ob += o_stride; }
        if(m_cnt > 7){ o[ob] = (accum != 0 ? o[ob] : 0.0) + a7; }
    }
}
)";

static const char* glsl_gemm2_f16_batched = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=256) in;
layout(set=0,binding=0) buffer O0 { float o0[]; };
layout(set=0,binding=1) buffer O1 { float o1[]; };
layout(set=0,binding=2) readonly buffer X { float x[]; };
layout(set=0,binding=3) readonly buffer W0 { uint w0[]; };
layout(set=0,binding=4) readonly buffer W1 { uint w1[]; };
layout(push_constant) uniform PC { int k; int n0; int n1; int M; int accum; };
void main(){
    int row = int(gl_WorkGroupID.x) * int(gl_NumSubgroups) + int(gl_SubgroupID);
    int m_base = int(gl_WorkGroupID.y) * 8;
    if(row >= n0 + n1 || m_base >= M) return;
    int m_cnt = min(8, M - m_base);
    int lane = int(gl_SubgroupInvocationID), sz = int(gl_SubgroupSize);
    bool is0 = row < n0;
    int r = is0 ? row : (row - n0);
    int words = k >> 1, wb = r * words, xb0 = m_base * k;
    float a0=0.0, a1=0.0, a2=0.0, a3=0.0, a4=0.0, a5=0.0, a6=0.0, a7=0.0;
    for(int j = lane; j < words; j += sz){
        vec2 h = unpackHalf2x16(is0 ? w0[wb + j] : w1[wb + j]);
        int xi = xb0 + (j << 1);
        a0 += dot(h, vec2(x[xi], x[xi+1])); xi += k;
        if(m_cnt > 1){ a1 += dot(h, vec2(x[xi], x[xi+1])); xi += k; }
        if(m_cnt > 2){ a2 += dot(h, vec2(x[xi], x[xi+1])); xi += k; }
        if(m_cnt > 3){ a3 += dot(h, vec2(x[xi], x[xi+1])); xi += k; }
        if(m_cnt > 4){ a4 += dot(h, vec2(x[xi], x[xi+1])); xi += k; }
        if(m_cnt > 5){ a5 += dot(h, vec2(x[xi], x[xi+1])); xi += k; }
        if(m_cnt > 6){ a6 += dot(h, vec2(x[xi], x[xi+1])); xi += k; }
        if(m_cnt > 7){ a7 += dot(h, vec2(x[xi], x[xi+1])); }
    }
    a0 = subgroupAdd(a0);
    if(m_cnt > 1) a1 = subgroupAdd(a1);
    if(m_cnt > 2) a2 = subgroupAdd(a2);
    if(m_cnt > 3) a3 = subgroupAdd(a3);
    if(m_cnt > 4) a4 = subgroupAdd(a4);
    if(m_cnt > 5) a5 = subgroupAdd(a5);
    if(m_cnt > 6) a6 = subgroupAdd(a6);
    if(m_cnt > 7) a7 = subgroupAdd(a7);
    if(subgroupElect()){
        if(is0){
            int ob = m_base * n0 + r;
            o0[ob] = (accum != 0 ? o0[ob] : 0.0) + a0; ob += n0;
            if(m_cnt > 1){ o0[ob] = (accum != 0 ? o0[ob] : 0.0) + a1; ob += n0; }
            if(m_cnt > 2){ o0[ob] = (accum != 0 ? o0[ob] : 0.0) + a2; ob += n0; }
            if(m_cnt > 3){ o0[ob] = (accum != 0 ? o0[ob] : 0.0) + a3; ob += n0; }
            if(m_cnt > 4){ o0[ob] = (accum != 0 ? o0[ob] : 0.0) + a4; ob += n0; }
            if(m_cnt > 5){ o0[ob] = (accum != 0 ? o0[ob] : 0.0) + a5; ob += n0; }
            if(m_cnt > 6){ o0[ob] = (accum != 0 ? o0[ob] : 0.0) + a6; ob += n0; }
            if(m_cnt > 7){ o0[ob] = (accum != 0 ? o0[ob] : 0.0) + a7; }
        }else{
            int ob = m_base * n1 + r;
            o1[ob] = (accum != 0 ? o1[ob] : 0.0) + a0; ob += n1;
            if(m_cnt > 1){ o1[ob] = (accum != 0 ? o1[ob] : 0.0) + a1; ob += n1; }
            if(m_cnt > 2){ o1[ob] = (accum != 0 ? o1[ob] : 0.0) + a2; ob += n1; }
            if(m_cnt > 3){ o1[ob] = (accum != 0 ? o1[ob] : 0.0) + a3; ob += n1; }
            if(m_cnt > 4){ o1[ob] = (accum != 0 ? o1[ob] : 0.0) + a4; ob += n1; }
            if(m_cnt > 5){ o1[ob] = (accum != 0 ? o1[ob] : 0.0) + a5; ob += n1; }
            if(m_cnt > 6){ o1[ob] = (accum != 0 ? o1[ob] : 0.0) + a6; ob += n1; }
            if(m_cnt > 7){ o1[ob] = (accum != 0 ? o1[ob] : 0.0) + a7; }
        }
    }
}
)";

static const char* glsl_gemm2_f32_batched = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=256) in;
layout(set=0,binding=0) buffer O0 { float o0[]; };
layout(set=0,binding=1) buffer O1 { float o1[]; };
layout(set=0,binding=2) readonly buffer X { vec4 x4[]; };
layout(set=0,binding=3) readonly buffer W0 { vec4 w04[]; };
layout(set=0,binding=4) readonly buffer W1 { vec4 w14[]; };
layout(push_constant) uniform PC { int k; int n0; int n1; int M; int accum; };
void main(){
    int row = int(gl_WorkGroupID.x) * int(gl_NumSubgroups) + int(gl_SubgroupID);
    int m_base = int(gl_WorkGroupID.y) * 8;
    if(row >= n0 + n1 || m_base >= M) return;
    int m_cnt = min(8, M - m_base);
    int lane = int(gl_SubgroupInvocationID), sz = int(gl_SubgroupSize);
    bool is0 = row < n0;
    int r = is0 ? row : (row - n0);
    int k4 = k >> 2, wb = r * k4, xb0 = m_base * k4;
    float a0=0.0, a1=0.0, a2=0.0, a3=0.0, a4=0.0, a5=0.0, a6=0.0, a7=0.0;
    for(int c = lane; c < k4; c += sz){
        vec4 wv = is0 ? w04[wb + c] : w14[wb + c];
        int xi = xb0 + c;
        a0 += dot(wv, x4[xi]); xi += k4;
        if(m_cnt > 1){ a1 += dot(wv, x4[xi]); xi += k4; }
        if(m_cnt > 2){ a2 += dot(wv, x4[xi]); xi += k4; }
        if(m_cnt > 3){ a3 += dot(wv, x4[xi]); xi += k4; }
        if(m_cnt > 4){ a4 += dot(wv, x4[xi]); xi += k4; }
        if(m_cnt > 5){ a5 += dot(wv, x4[xi]); xi += k4; }
        if(m_cnt > 6){ a6 += dot(wv, x4[xi]); xi += k4; }
        if(m_cnt > 7){ a7 += dot(wv, x4[xi]); }
    }
    a0 = subgroupAdd(a0);
    if(m_cnt > 1) a1 = subgroupAdd(a1);
    if(m_cnt > 2) a2 = subgroupAdd(a2);
    if(m_cnt > 3) a3 = subgroupAdd(a3);
    if(m_cnt > 4) a4 = subgroupAdd(a4);
    if(m_cnt > 5) a5 = subgroupAdd(a5);
    if(m_cnt > 6) a6 = subgroupAdd(a6);
    if(m_cnt > 7) a7 = subgroupAdd(a7);
    if(subgroupElect()){
        if(is0){
            int ob = m_base * n0 + r;
            o0[ob] = (accum != 0 ? o0[ob] : 0.0) + a0; ob += n0;
            if(m_cnt > 1){ o0[ob] = (accum != 0 ? o0[ob] : 0.0) + a1; ob += n0; }
            if(m_cnt > 2){ o0[ob] = (accum != 0 ? o0[ob] : 0.0) + a2; ob += n0; }
            if(m_cnt > 3){ o0[ob] = (accum != 0 ? o0[ob] : 0.0) + a3; ob += n0; }
            if(m_cnt > 4){ o0[ob] = (accum != 0 ? o0[ob] : 0.0) + a4; ob += n0; }
            if(m_cnt > 5){ o0[ob] = (accum != 0 ? o0[ob] : 0.0) + a5; ob += n0; }
            if(m_cnt > 6){ o0[ob] = (accum != 0 ? o0[ob] : 0.0) + a6; ob += n0; }
            if(m_cnt > 7){ o0[ob] = (accum != 0 ? o0[ob] : 0.0) + a7; }
        }else{
            int ob = m_base * n1 + r;
            o1[ob] = (accum != 0 ? o1[ob] : 0.0) + a0; ob += n1;
            if(m_cnt > 1){ o1[ob] = (accum != 0 ? o1[ob] : 0.0) + a1; ob += n1; }
            if(m_cnt > 2){ o1[ob] = (accum != 0 ? o1[ob] : 0.0) + a2; ob += n1; }
            if(m_cnt > 3){ o1[ob] = (accum != 0 ? o1[ob] : 0.0) + a3; ob += n1; }
            if(m_cnt > 4){ o1[ob] = (accum != 0 ? o1[ob] : 0.0) + a4; ob += n1; }
            if(m_cnt > 5){ o1[ob] = (accum != 0 ? o1[ob] : 0.0) + a5; ob += n1; }
            if(m_cnt > 6){ o1[ob] = (accum != 0 ? o1[ob] : 0.0) + a6; ob += n1; }
            if(m_cnt > 7){ o1[ob] = (accum != 0 ? o1[ob] : 0.0) + a7; }
        }
    }
}
)";

// ----------------------------------------------------------------------------
// Batched Norms & Hyper-Connections

static const char* glsl_rms_batched = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=256) in;
layout(set=0,binding=0) writeonly buffer O { float o[]; };
layout(set=0,binding=1) readonly buffer X { float x[]; };
layout(set=0,binding=2) readonly buffer W { float weight[]; };
layout(push_constant) uniform PC { int size; int M; int x_stride; int o_stride; };
shared float sdata[16];
void main(){
    int m = int(gl_WorkGroupID.x);
    if(m >= M) return;
    int tid = int(gl_LocalInvocationID.x);
    int xb = m * x_stride, ob = m * o_stride;
    float ss = 0.0;
    for(int j = tid; j < size; j += 256){ float v = x[xb + j]; ss += v * v; }
    ss = subgroupAdd(ss);
    if(subgroupElect()) sdata[gl_SubgroupID] = ss;
    barrier();
    if(tid == 0){
        float tot = 0.0;
        for(uint i = 0; i < gl_NumSubgroups; ++i) tot += sdata[i];
        sdata[0] = inversesqrt(tot / float(size) + 1e-6);
    }
    barrier();
    float sc = sdata[0];
    for(int j = tid; j < size; j += 256) o[ob + j] = weight[j] * (sc * x[xb + j]);
}
)";

static const char* glsl_accum_rmsnorm_batched = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=256) in;
layout(set=0,binding=0) buffer X { float x[]; };
layout(set=0,binding=1) buffer XB { float xb[]; };
layout(set=0,binding=2) readonly buffer W { float weight[]; };
layout(push_constant) uniform PC { int size; int M; int unused0; int unused1; };
shared float sdata[16];
void main(){
    int m = int(gl_WorkGroupID.x);
    if(m >= M) return;
    int tid = int(gl_LocalInvocationID.x);
    int base = m * size;
    float ss = 0.0;
    for(int j = tid; j < size; j += 256){
        float v = x[base + j] + xb[base + j];
        x[base + j] = v;
        ss += v * v;
    }
    ss = subgroupAdd(ss);
    if(subgroupElect()) sdata[gl_SubgroupID] = ss;
    barrier();
    if(tid == 0){
        float tot = 0.0;
        for(uint i = 0; i < gl_NumSubgroups; ++i) tot += sdata[i];
        sdata[0] = inversesqrt(tot / float(size) + 1e-6);
    }
    barrier();
    float sc = sdata[0];
    for(int j = tid; j < size; j += 256) xb[base + j] = weight[j] * (sc * x[base + j]);
}
)";

static const char* glsl_hc_norm_batched = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=256) in;
layout(set=0,binding=0) readonly buffer R { float res[]; };
layout(set=0,binding=1) readonly buffer N { float norm[]; };
layout(set=0,binding=2) writeonly buffer O { float xn[]; };
layout(push_constant) uniform PC { int dim; int hc; int M; int unused; };
shared float red[16];
void main(){
    int s = int(gl_WorkGroupID.x), m = int(gl_WorkGroupID.y);
    if(s >= hc || m >= M) return;
    int t = int(gl_LocalInvocationID.x);
    int nbase = s * dim;
    int base = (m * hc + s) * dim;
    float acc = 0.0;
    for(int i = t; i < dim; i += 256){ float v = res[base + i]; acc += v * v; }
    acc = subgroupAdd(acc);
    if(subgroupElect()) red[gl_SubgroupID] = acc;
    barrier();
    if(t == 0){
        float tot = 0.0;
        for(uint k = 0; k < gl_NumSubgroups; ++k) tot += red[k];
        red[0] = inversesqrt(tot / float(dim) + 1e-6);
    }
    barrier();
    float inv = red[0];
    for(int i = t; i < dim; i += 256) xn[base + i] = res[base + i] * inv * norm[nbase + i];
}
)";

// Batched hc_lo (templated via #define DI_F16 0/1). Output stride = 260 floats/token.
static const char* glsl_hc_lo_batched = R"(#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=256) in;
layout(set=0,binding=0) readonly buffer X { float xn[]; };
#if DI_F16
layout(set=0,binding=1) readonly buffer DI { uint di[]; };
#else
layout(set=0,binding=1) readonly buffer DI { float dif[]; };
#endif
layout(set=0,binding=2) writeonly buffer O { float lo[]; };
layout(push_constant) uniform PC { int n_out; int in_dim; int n_lo; float inv_hc; int M; };
void main(){
    int row = int(gl_WorkGroupID.x) * int(gl_NumSubgroups) + int(gl_SubgroupID);
    int m_base = int(gl_WorkGroupID.y) * 8;
    if(row >= n_out || m_base >= M) return;
    int m_cnt = min(8, M - m_base);
    int lane = int(gl_SubgroupInvocationID), sz = int(gl_SubgroupSize);
    float a0=0.0, a1=0.0, a2=0.0, a3=0.0, a4=0.0, a5=0.0, a6=0.0, a7=0.0;
    int xb0 = m_base * in_dim;
#if DI_F16
    int words = in_dim >> 1, wb = row * words;
    for(int j = lane; j < words; j += sz){
        vec2 h = unpackHalf2x16(di[wb + j]);
        int xi = xb0 + (j << 1);
        a0 += dot(h, vec2(xn[xi], xn[xi+1])); xi += in_dim;
        if(m_cnt > 1){ a1 += dot(h, vec2(xn[xi], xn[xi+1])); xi += in_dim; }
        if(m_cnt > 2){ a2 += dot(h, vec2(xn[xi], xn[xi+1])); xi += in_dim; }
        if(m_cnt > 3){ a3 += dot(h, vec2(xn[xi], xn[xi+1])); xi += in_dim; }
        if(m_cnt > 4){ a4 += dot(h, vec2(xn[xi], xn[xi+1])); xi += in_dim; }
        if(m_cnt > 5){ a5 += dot(h, vec2(xn[xi], xn[xi+1])); xi += in_dim; }
        if(m_cnt > 6){ a6 += dot(h, vec2(xn[xi], xn[xi+1])); xi += in_dim; }
        if(m_cnt > 7){ a7 += dot(h, vec2(xn[xi], xn[xi+1])); }
    }
#else
    int wb = row * in_dim;
    for(int c = lane; c < in_dim; c += sz){
        float wv = dif[wb + c];
        int xi = xb0 + c;
        a0 += wv * xn[xi]; xi += in_dim;
        if(m_cnt > 1){ a1 += wv * xn[xi]; xi += in_dim; }
        if(m_cnt > 2){ a2 += wv * xn[xi]; xi += in_dim; }
        if(m_cnt > 3){ a3 += wv * xn[xi]; xi += in_dim; }
        if(m_cnt > 4){ a4 += wv * xn[xi]; xi += in_dim; }
        if(m_cnt > 5){ a5 += wv * xn[xi]; xi += in_dim; }
        if(m_cnt > 6){ a6 += wv * xn[xi]; xi += in_dim; }
        if(m_cnt > 7){ a7 += wv * xn[xi]; }
    }
#endif
    a0 = subgroupAdd(a0);
    if(m_cnt > 1) a1 = subgroupAdd(a1);
    if(m_cnt > 2) a2 = subgroupAdd(a2);
    if(m_cnt > 3) a3 = subgroupAdd(a3);
    if(m_cnt > 4) a4 = subgroupAdd(a4);
    if(m_cnt > 5) a5 = subgroupAdd(a5);
    if(m_cnt > 6) a6 = subgroupAdd(a6);
    if(m_cnt > 7) a7 = subgroupAdd(a7);
    if(subgroupElect()){
        bool do_silu = row < n_lo;
        int ob = m_base * 260 + row;
        float v;
        v = a0 * inv_hc; lo[ob] = do_silu ? v / (1.0 + exp(-v)) : v; ob += 260;
        if(m_cnt > 1){ v = a1 * inv_hc; lo[ob] = do_silu ? v / (1.0 + exp(-v)) : v; ob += 260; }
        if(m_cnt > 2){ v = a2 * inv_hc; lo[ob] = do_silu ? v / (1.0 + exp(-v)) : v; ob += 260; }
        if(m_cnt > 3){ v = a3 * inv_hc; lo[ob] = do_silu ? v / (1.0 + exp(-v)) : v; ob += 260; }
        if(m_cnt > 4){ v = a4 * inv_hc; lo[ob] = do_silu ? v / (1.0 + exp(-v)) : v; ob += 260; }
        if(m_cnt > 5){ v = a5 * inv_hc; lo[ob] = do_silu ? v / (1.0 + exp(-v)) : v; ob += 260; }
        if(m_cnt > 6){ v = a6 * inv_hc; lo[ob] = do_silu ? v / (1.0 + exp(-v)) : v; ob += 260; }
        if(m_cnt > 7){ v = a7 * inv_hc; lo[ob] = do_silu ? v / (1.0 + exp(-v)) : v; }
    }
}
)";

// Batched hc_gm (templated via #define UP_F16 0/1). Reads up weights ONCE for BM=8 tokens.
static const char* glsl_hc_gm_batched = R"(#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=128) in;
layout(set=0,binding=0) readonly buffer X { float xn[]; };
#if UP_F16
layout(set=0,binding=1) readonly buffer U { uint up[]; };
#else
layout(set=0,binding=1) readonly buffer U { float up[]; };
#endif
layout(set=0,binding=2) readonly buffer L { float lo[]; };
layout(set=0,binding=3) writeonly buffer O { float mixed[]; };
layout(set=0,binding=4) writeonly buffer W { float wbuf[]; };
layout(push_constant) uniform PC { int dim; int n_lo; int has_inject; int hc; int M; };
shared float shv[8][8];
void main(){
    int ii = int(gl_WorkGroupID.x);
    int m_base = int(gl_WorkGroupID.y) * 8;
    if(ii >= dim || m_base >= M) return;
    int m_cnt = min(8, M - m_base);
    int t = int(gl_LocalInvocationID.x);
    int sg = int(gl_SubgroupID), ns = int(gl_NumSubgroups);
    int lane = int(gl_SubgroupInvocationID), sz = int(gl_SubgroupSize);
    int hc_dim = hc * dim;
    int lb0 = m_base * 260;

    for(int r = sg; r < hc; r += ns){
        int base = (r * dim + ii) * n_lo;
        float a0=0.0, a1=0.0, a2=0.0, a3=0.0, a4=0.0, a5=0.0, a6=0.0, a7=0.0;
#if UP_F16
        int words = n_lo >> 1, wb = base >> 1;
        for(int j = lane; j < words; j += sz){
            vec2 h = unpackHalf2x16(up[wb + j]);
            int li = lb0 + (j << 1);
            a0 += dot(h, vec2(lo[li], lo[li+1])); li += 260;
            if(m_cnt > 1){ a1 += dot(h, vec2(lo[li], lo[li+1])); li += 260; }
            if(m_cnt > 2){ a2 += dot(h, vec2(lo[li], lo[li+1])); li += 260; }
            if(m_cnt > 3){ a3 += dot(h, vec2(lo[li], lo[li+1])); li += 260; }
            if(m_cnt > 4){ a4 += dot(h, vec2(lo[li], lo[li+1])); li += 260; }
            if(m_cnt > 5){ a5 += dot(h, vec2(lo[li], lo[li+1])); li += 260; }
            if(m_cnt > 6){ a6 += dot(h, vec2(lo[li], lo[li+1])); li += 260; }
            if(m_cnt > 7){ a7 += dot(h, vec2(lo[li], lo[li+1])); }
        }
#else
        for(int j = lane; j < n_lo; j += sz){
            float uv = up[base + j];
            int li = lb0 + j;
            a0 += uv * lo[li]; li += 260;
            if(m_cnt > 1){ a1 += uv * lo[li]; li += 260; }
            if(m_cnt > 2){ a2 += uv * lo[li]; li += 260; }
            if(m_cnt > 3){ a3 += uv * lo[li]; li += 260; }
            if(m_cnt > 4){ a4 += uv * lo[li]; li += 260; }
            if(m_cnt > 5){ a5 += uv * lo[li]; li += 260; }
            if(m_cnt > 6){ a6 += uv * lo[li]; li += 260; }
            if(m_cnt > 7){ a7 += uv * lo[li]; }
        }
#endif
        a0 = subgroupAdd(a0);
        if(m_cnt > 1) a1 = subgroupAdd(a1);
        if(m_cnt > 2) a2 = subgroupAdd(a2);
        if(m_cnt > 3) a3 = subgroupAdd(a3);
        if(m_cnt > 4) a4 = subgroupAdd(a4);
        if(m_cnt > 5) a5 = subgroupAdd(a5);
        if(m_cnt > 6) a6 = subgroupAdd(a6);
        if(m_cnt > 7) a7 = subgroupAdd(a7);
        if(subgroupElect()){
            int xi = m_base * hc_dim + r * dim + ii;
            shv[r][0] = xn[xi] * (1.0 / (1.0 + exp(-a0))); xi += hc_dim;
            if(m_cnt > 1){ shv[r][1] = xn[xi] * (1.0 / (1.0 + exp(-a1))); xi += hc_dim; }
            if(m_cnt > 2){ shv[r][2] = xn[xi] * (1.0 / (1.0 + exp(-a2))); xi += hc_dim; }
            if(m_cnt > 3){ shv[r][3] = xn[xi] * (1.0 / (1.0 + exp(-a3))); xi += hc_dim; }
            if(m_cnt > 4){ shv[r][4] = xn[xi] * (1.0 / (1.0 + exp(-a4))); xi += hc_dim; }
            if(m_cnt > 5){ shv[r][5] = xn[xi] * (1.0 / (1.0 + exp(-a5))); xi += hc_dim; }
            if(m_cnt > 6){ shv[r][6] = xn[xi] * (1.0 / (1.0 + exp(-a6))); xi += hc_dim; }
            if(m_cnt > 7){ shv[r][7] = xn[xi] * (1.0 / (1.0 + exp(-a7))); }
        }
    }
    barrier();
    if(t < m_cnt){
        float sum = 0.0;
        for(int s = 0; s < hc; ++s) sum += shv[s][t];
        mixed[(m_base + t) * dim + ii] = sum / float(hc);
    }
    if(has_inject != 0 && ii == 0 && t < m_cnt * hc){
        int dm = t / hc, s = t % hc;
        float v = lo[(m_base + dm) * 260 + n_lo + s];
        wbuf[(m_base + dm) * hc + s] = 2.0 / (1.0 + exp(-v));
    }
}
)";

static const char* glsl_hc_combine_norm_batched = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=256) in;
layout(set=0,binding=0) buffer R { float res[]; };
layout(set=0,binding=1) readonly buffer N { float norm[]; };
layout(set=0,binding=2) writeonly buffer O { float xn[]; };
layout(set=0,binding=3) readonly buffer B { float block[]; };
layout(set=0,binding=4) readonly buffer W { float wbuf[]; };
layout(push_constant) uniform PC { int dim; int hc; int M; int unused; };
shared float red[16];
void main(){
    int s = int(gl_WorkGroupID.x), m = int(gl_WorkGroupID.y);
    if(s >= hc || m >= M) return;
    int t = int(gl_LocalInvocationID.x);
    int nbase = s * dim;
    int rbase = (m * hc + s) * dim;
    int bbase = m * dim;
    float ws = wbuf[m * hc + s];
    float acc = 0.0;
    for(int i = t; i < dim; i += 256){
        float x = res[rbase + i] + block[bbase + i] * ws;
        res[rbase + i] = x;
        acc += x * x;
    }
    acc = subgroupAdd(acc);
    if(subgroupElect()) red[gl_SubgroupID] = acc;
    barrier();
    if(t == 0){
        float tot = 0.0;
        for(uint k = 0; k < gl_NumSubgroups; ++k) tot += red[k];
        red[0] = inversesqrt(tot / float(dim) + 1e-6);
    }
    barrier();
    float inv = red[0];
    for(int i = t; i < dim; i += 256) xn[rbase + i] = res[rbase + i] * inv * norm[nbase + i];
}
)";

// Fuses optional 8-slot grouped-expert sum + shared gate + HC scatter-add.
static const char* glsl_hc_finish_batched = R"(
#version 450
layout(local_size_x=256) in;
layout(set=0,binding=0) buffer R { float res[]; };
layout(set=0,binding=1) readonly buffer T { float routed[]; };
layout(set=0,binding=2) readonly buffer S { float shv[]; };
layout(set=0,binding=3) readonly buffer G { float sg[]; };
layout(set=0,binding=4) readonly buffer W { float wbuf[]; };
layout(push_constant) uniform PC { int dim; int hc; int mode; int M; int reduce_top; };
void main(){
    int m = int(gl_WorkGroupID.y);
    int i = int(gl_WorkGroupID.x) * 256 + int(gl_LocalInvocationID.x);
    if(m >= M || i >= dim) return;
    float rv = 0.0;
    if(reduce_top > 0){
        int rb = m * reduce_top * dim + i;
        for(int s = 0; s < reduce_top; ++s) rv += routed[rb + s * dim];
    }else{
        rv = routed[m * dim + i];
    }
    float v = rv + shv[m * dim + i] / (1.0 + exp(-sg[m]));
    if(mode != 0){ res[m * dim + i] += v; return; }
    int rbase = m * hc * dim + i;
    int wbase = m * hc;
    for(int s = 0; s < hc; ++s) res[rbase + s * dim] += v * wbuf[wbase + s];
}
)";

// ----------------------------------------------------------------------------
// Batched GDN Mixers (Register-Resident State Across M Tokens!)

static const char* glsl_gdn_conv_batched = R"(
#version 450
layout(local_size_x=256) in;
layout(set=0,binding=0) buffer QKV { float qkv[]; };
layout(set=0,binding=1) buffer H { float hist[]; };
layout(set=0,binding=2) readonly buffer W { float cw[]; };
layout(set=0,binding=3) writeonly buffer SH { float snap_hist[]; };
layout(push_constant) uniform PC { int slot; int channels; int M; int stride; int save_m0; };
void main(){
    int c = int(gl_GlobalInvocationID.x);
    if(c >= channels) return;
    int hb = slot * 3 * channels + c;
    float h0 = hist[hb], h1 = hist[hb + channels], h2 = hist[hb + 2 * channels];
    float w0 = cw[c*4], w1 = cw[c*4+1], w2 = cw[c*4+2], w3 = cw[c*4+3];
    for(int m = 0; m < M; ++m){
        int idx = m * stride + c;
        float x = qkv[idx];
        float z = h0 * w0 + h1 * w1 + h2 * w2 + x * w3;
        h0 = h1; h1 = h2; h2 = x;
        qkv[idx] = z / (1.0 + exp(-z));
        if(save_m0 != 0 && m == 0){
            snap_hist[hb] = h0;
            snap_hist[hb + channels] = h1;
            snap_hist[hb + 2 * channels] = h2;
        }
    }
    hist[hb] = h0;
    hist[hb + channels] = h1;
    hist[hb + 2 * channels] = h2;
}
)";

static const char* glsl_gdn_qk_norm_batched = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=128) in;
layout(set=0,binding=0) buffer A { float qkv[]; };
layout(push_constant) uniform PC { int heads; int dim; int k_offset; int stride; };
shared float sq[8], sk[8];
void main(){
    int h = int(gl_WorkGroupID.x), m = int(gl_WorkGroupID.y), i = int(gl_LocalInvocationID.x);
    if(h >= heads) return;
    int base = m * stride;
    float q = qkv[base + h * dim + i];
    float k = qkv[base + k_offset + h * dim + i];
    float q2 = subgroupAdd(q * q);
    float k2 = subgroupAdd(k * k);
    if(subgroupElect()){ sq[gl_SubgroupID] = q2; sk[gl_SubgroupID] = k2; }
    barrier();
    if(i == 0){
        float tq = 0.0, tk = 0.0;
        for(uint s = 0; s < gl_NumSubgroups; ++s){ tq += sq[s]; tk += sk[s]; }
        sq[0] = inversesqrt(tq + 1e-6);
        sk[0] = inversesqrt(tk + 1e-6);
    }
    barrier();
    qkv[base + h * dim + i]            = q * sq[0];
    qkv[base + k_offset + h * dim + i] = k * sk[0];
}
)";

static const char* glsl_gdn_params_batched = R"(
#version 450
layout(local_size_x=32) in;
layout(set=0,binding=0) buffer Y { float y[]; };
layout(set=0,binding=1) readonly buffer SA { float av[]; };
layout(set=0,binding=2) readonly buffer DT { float dt[]; };
layout(push_constant) uniform PC { int count; int M; int stride; int beta_off; };
void main(){
    int m = int(gl_WorkGroupID.x), i = int(gl_LocalInvocationID.x);
    if(m >= M || i >= count) return;
    int bb = m * stride + beta_off + i;
    int ab = bb + count;
    float z = y[ab] + dt[i];
    float sp = max(z, 0.0) + log(1.0 + exp(-abs(z)));
    y[ab] = exp(sp * av[i]);
    y[bb] = 1.0 / (1.0 + exp(-y[bb]));
}
)";

// Register-resident batched GDN state update: loads state4 ONCE, steps across
// all M tokens entirely in registers, writes state4 ONCE (M-fold state BW win).
static const char* glsl_gdn_update_batched = R"(
#version 450
layout(local_size_x=256) in;
layout(set=0,binding=0) writeonly buffer O { float core[]; };
layout(set=0,binding=1) readonly buffer QKV { vec4 qkv4[]; };
layout(set=0,binding=2) buffer ST { vec4 state4[]; };
layout(set=0,binding=3) writeonly buffer SST { vec4 snap_state4[]; };
layout(push_constant) uniform PC { int slot; int heads; int dim; int q_heads; int M; int save_m0; };

shared float sh_kv[256];
shared float sh_za[256];
shared float sh_pd[8];
shared float sh_delta[32];

void main(){
    int t     = int(gl_LocalInvocationID.x);
    int wg    = int(gl_WorkGroupID.x);
    int h     = wg >> 2;
    if(h >= heads) return;
    int part  = wg & 3;
    int col_l = t >> 3;
    int chunk = t & 7;
    int col   = part * 32 + col_l;
    int qh    = (heads == q_heads) ? h : (h % q_heads);
    int d4    = dim >> 2;
    int r4    = chunk * 4;
    int sb4   = ((slot * heads + h) * dim + col) * d4 + r4;
    float inv_sqrt_d = inversesqrt(float(dim));

    vec4 s0 = state4[sb4 + 0];
    vec4 s1 = state4[sb4 + 1];
    vec4 s2 = state4[sb4 + 2];
    vec4 s3 = state4[sb4 + 3];

    for(int m = 0; m < M; ++m){
        int mb4   = m * 3088;  // 12352 floats / 4
        int qa_b4 = mb4 + qh * d4 + r4;
        int qb_b4 = mb4 + 512 + qh * d4 + r4;
        float bt  = qkv4[mb4 + 3072 + (h >> 2)][h & 3];
        float d   = qkv4[mb4 + 3080 + (h >> 2)][h & 3];

        vec4 qa0 = qkv4[qa_b4 + 0], qa1 = qkv4[qa_b4 + 1], qa2 = qkv4[qa_b4 + 2], qa3 = qkv4[qa_b4 + 3];
        vec4 qb0 = qkv4[qb_b4 + 0], qb1 = qkv4[qb_b4 + 1], qb2 = qkv4[qb_b4 + 2], qb3 = qkv4[qb_b4 + 3];

        sh_kv[t] = dot(s0, qb0) + dot(s1, qb1) + dot(s2, qb2) + dot(s3, qb3);
        sh_za[t] = dot(s0, qa0) + dot(s1, qa1) + dot(s2, qa2) + dot(s3, qa3);
        if(col_l == 0)
            sh_pd[chunk] = dot(qa0, qb0) + dot(qa1, qb1) + dot(qa2, qb2) + dot(qa3, qb3);
        barrier();

        if(t < 32){
            int b8 = t * 8;
            float kv_c = sh_kv[b8+0]+sh_kv[b8+1]+sh_kv[b8+2]+sh_kv[b8+3]+sh_kv[b8+4]+sh_kv[b8+5]+sh_kv[b8+6]+sh_kv[b8+7];
            float za_c = sh_za[b8+0]+sh_za[b8+1]+sh_za[b8+2]+sh_za[b8+3]+sh_za[b8+4]+sh_za[b8+5]+sh_za[b8+6]+sh_za[b8+7];
            float qdot = sh_pd[0]+sh_pd[1]+sh_pd[2]+sh_pd[3]+sh_pd[4]+sh_pd[5]+sh_pd[6]+sh_pd[7];
            int cidx = m * 12352 + 4096 + h * dim + (part * 32 + t);
            float x_col = qkv4[cidx >> 2][cidx & 3];
            float dl = (x_col - d * kv_c) * bt;
            core[m * 4096 + h * dim + part * 32 + t] = (d * za_c + dl * qdot) * inv_sqrt_d;
            sh_delta[t] = dl;
        }
        barrier();

        vec4 vd = vec4(d), vdl = vec4(sh_delta[col_l]);
        s0 = vd * s0 + qb0 * vdl;
        s1 = vd * s1 + qb1 * vdl;
        s2 = vd * s2 + qb2 * vdl;
        s3 = vd * s3 + qb3 * vdl;
        if(save_m0 != 0 && m == 0){
            snap_state4[sb4 + 0] = s0;
            snap_state4[sb4 + 1] = s1;
            snap_state4[sb4 + 2] = s2;
            snap_state4[sb4 + 3] = s3;
        }
    }

    state4[sb4 + 0] = s0;
    state4[sb4 + 1] = s1;
    state4[sb4 + 2] = s2;
    state4[sb4 + 3] = s3;
}
)";

static const char* glsl_gdn_norm_gate_batched = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=128) in;
layout(set=0,binding=0) writeonly buffer O { float outv[]; };
layout(set=0,binding=1) readonly buffer C { float core[]; };
layout(set=0,binding=2) readonly buffer Y { float gdn_y[]; };
layout(set=0,binding=3) readonly buffer N { float normw[]; };
layout(push_constant) uniform PC { int heads; int dim; int act; int y_stride; int z_off; };
shared float s[8];
void main(){
    int h = int(gl_WorkGroupID.x), m = int(gl_WorkGroupID.y), i = int(gl_LocalInvocationID.x);
    if(h >= heads) return;
    int idx = m * heads * dim + h * dim + i;
    float v = core[idx];
    float ss = subgroupAdd(v * v);
    if(subgroupElect()) s[gl_SubgroupID] = ss;
    barrier();
    if(i == 0){
        float tot = 0.0;
        for(uint k = 0; k < gl_NumSubgroups; ++k) tot += s[k];
        s[0] = inversesqrt(tot / float(dim) + 1e-6);
    }
    barrier();
    float z = gdn_y[m * y_stride + z_off + h * dim + i];
    float si = (act != 0) ? (1.0 / (1.0 + exp(-z))) : (z / (1.0 + exp(-z)));
    outv[idx] = v * s[0] * normw[i] * si;
}
)";

// ----------------------------------------------------------------------------
// Batched Full Attention (Prep + Causal Online-Softmax)

static const char* glsl_full_attn_prep_batched = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=256) in;
layout(set=0,binding=0) writeonly buffer Q { float q[]; };
layout(set=0,binding=1) readonly buffer QF { float qf[]; };
layout(set=0,binding=2) readonly buffer QN { float qnormw[]; };
layout(set=0,binding=3) readonly buffer K { float k[]; };
layout(set=0,binding=4) readonly buffer KN { float knormw[]; };
layout(set=0,binding=5) writeonly buffer KC { uint kcache[]; };
layout(set=0,binding=6) readonly buffer V { float v[]; };
layout(set=0,binding=7) writeonly buffer VC { uint vcache[]; };
layout(push_constant) uniform PC { int pos0; int seq; int slot; int heads; int kv_heads; int head_dim; int rot_dim; float theta; };
shared float s[16];
shared float sh_v[256];
shared float sh_d[8];
shared uint  sh_q[256];
shared uint  sh_out[36];

void quantize_sh_v_to_q4(int head_dim, int t){
    int nblk = head_dim >> 5;
    int scale_words = (nblk + 1) >> 1;
    int nibble_words = head_dim >> 3;
    if(t < nblk){
        int b0 = t << 5;
        float amax = 0.0, vmax = 0.0;
        for(int j = 0; j < 32; ++j){
            float fv = sh_v[b0 + j];
            float af = abs(fv);
            if(af > amax){ amax = af; vmax = fv; }
        }
        float d = clamp(vmax * (-0.125), -65504.0, 65504.0);
        uint dh = packHalf2x16(vec2(d, 0.0)) & 0xFFFFu;
        sh_d[t] = unpackHalf2x16(dh).x;
    }
    barrier();
    if(t < head_dim){
        float d = sh_d[t >> 5];
        float id = (d != 0.0) ? (1.0 / d) : 0.0;
        sh_q[t] = uint(clamp(int(floor(sh_v[t] * id + 8.5)), 0, 15));
    }
    barrier();
    if(t < scale_words){
        float d0 = sh_d[2 * t];
        float d1 = (2 * t + 1 < nblk) ? sh_d[2 * t + 1] : 0.0;
        sh_out[t] = packHalf2x16(vec2(d0, d1));
    }
    if(t < nibble_words){
        int q0 = t << 3;
        sh_out[scale_words + t] =
            (sh_q[q0 + 0])        | (sh_q[q0 + 1] << 4u)  |
            (sh_q[q0 + 2] << 8u)  | (sh_q[q0 + 3] << 12u) |
            (sh_q[q0 + 4] << 16u) | (sh_q[q0 + 5] << 20u) |
            (sh_q[q0 + 6] << 24u) | (sh_q[q0 + 7] << 28u);
    }
    barrier();
}

void main(){
    int wg = int(gl_WorkGroupID.x), m = int(gl_WorkGroupID.y), t = int(gl_LocalInvocationID.x);
    int pos = pos0 + m;
    int half_rot = rot_dim >> 1;
    if(wg < heads){
        int h = wg;
        int qf_b = m * heads * head_dim * 2 + h * head_dim * 2;
        float v = (t < head_dim) ? qf[qf_b + t] : 0.0;
        float ss = subgroupAdd(v * v);
        if(subgroupElect()) s[gl_SubgroupID] = ss;
        barrier();
        if(t == 0){
            float tot = 0.0;
            for(uint i = 0; i < gl_NumSubgroups; ++i) tot += s[i];
            s[0] = inversesqrt(tot / float(head_dim) + 1e-6);
        }
        barrier();
        if(t < head_dim) sh_v[t] = v * s[0] * qnormw[t];
        barrier();
        int qb = m * heads * head_dim + h * head_dim;
        if(t < half_rot){
            float a = sh_v[t], c = sh_v[t + half_rot];
            float f = float(pos) / pow(theta, float(t) / float(half_rot));
            float co = cos(f), si = sin(f);
            q[qb + t] = a * co - c * si;
            q[qb + t + half_rot] = a * si + c * co;
        }else if(t >= rot_dim && t < head_dim){
            q[qb + t] = sh_v[t];
        }
    }else if(wg < heads + kv_heads){
        int h = wg - heads;
        int kb = m * kv_heads * head_dim + h * head_dim;
        float v = (t < head_dim) ? k[kb + t] : 0.0;
        float ss = subgroupAdd(v * v);
        if(subgroupElect()) s[gl_SubgroupID] = ss;
        barrier();
        if(t == 0){
            float tot = 0.0;
            for(uint i = 0; i < gl_NumSubgroups; ++i) tot += s[i];
            s[0] = inversesqrt(tot / float(head_dim) + 1e-6);
        }
        barrier();
        if(t < head_dim) sh_v[t] = v * s[0] * knormw[t];
        barrier();
        if(t < half_rot){
            float a = sh_v[t], c = sh_v[t + half_rot];
            float f = float(pos) / pow(theta, float(t) / float(half_rot));
            float co = cos(f), si = sin(f);
            sh_v[t] = a * co - c * si;
            sh_v[t + half_rot] = a * si + c * co;
        }
        barrier();
        quantize_sh_v_to_q4(head_dim, t);
        int head_words = (((head_dim >> 5) + 1) >> 1) + (head_dim >> 3);
        int base = ((slot * seq + pos) * kv_heads + h) * head_words;
        if(t < head_words) kcache[base + t] = sh_out[t];
    }else{
        int h = wg - heads - kv_heads;
        if(h < kv_heads){
            int vb = m * kv_heads * head_dim + h * head_dim;
            if(t < head_dim) sh_v[t] = v[vb + t];
            barrier();
            quantize_sh_v_to_q4(head_dim, t);
            int head_words = (((head_dim >> 5) + 1) >> 1) + (head_dim >> 3);
            int base = ((slot * seq + pos) * kv_heads + h) * head_words;
            if(t < head_words) vcache[base + t] = sh_out[t];
        }
    }
})";

static const char* glsl_full_attn_causal_batched = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=256) in;
layout(set=0,binding=0) writeonly buffer O { float outv[]; };
layout(set=0,binding=1) readonly buffer Q { float q[]; };
layout(set=0,binding=2) readonly buffer QF { float qf[]; };
layout(set=0,binding=3) readonly buffer KC { uint kc[]; };
layout(set=0,binding=4) readonly buffer VC { uint vc[]; };
layout(push_constant) uniform PC { int pos0; int seq; int slot; int kv_heads; int kv_mul; int head_dim; float scale; };
shared float sh_dot[2][16][8];

float dequant_kc(int base, int sc_w, bool sc_hi, int nb_w, uint nb_sh){
    vec2 sc2 = unpackHalf2x16(kc[base + sc_w]);
    float d = sc_hi ? sc2.y : sc2.x;
    uint q = (kc[base + nb_w] >> nb_sh) & 15u;
    return d * float(int(q) - 8);
}
float dequant_vc(int base, int sc_w, bool sc_hi, int nb_w, uint nb_sh){
    vec2 sc2 = unpackHalf2x16(vc[base + sc_w]);
    float d = sc_hi ? sc2.y : sc2.x;
    uint q = (vc[base + nb_w] >> nb_sh) & 15u;
    return d * float(int(q) - 8);
}

void main(){
    int h = int(gl_WorkGroupID.x), m_tok = int(gl_WorkGroupID.y), tid = int(gl_LocalInvocationID.x);
    int sg = int(gl_SubgroupID);
    uint ns = gl_NumSubgroups;
    int heads = kv_heads * kv_mul;
    int kh = h / kv_mul;
    float scale_f = (scale != 0.0) ? scale : inversesqrt(float(head_dim));
    int nblk = head_dim >> 5;
    int scale_words = (nblk + 1) >> 1;
    int head_words = scale_words + (head_dim >> 3);
    int kv_stride = kv_heads * head_words;
    int cb = slot * seq * kv_stride + kh * head_words;
    int sc_w = tid >> 6;
    bool sc_hi = ((tid >> 5) & 1) != 0;
    int nb_w = scale_words + (tid >> 3);
    uint nb_sh = uint((tid & 7) << 2);
    int t_end = pos0 + m_tok + 1;

    float q_val = (tid < head_dim) ? q[(m_tok * heads + h) * head_dim + tid] : 0.0;
    float m = -3.402823e38, l = 0.0, acc = 0.0;
    int ping = 0;
    for(int t = 0; t < t_end; t += 4){
        int rem = min(4, t_end - t);
        float p0 = 0.0, p1 = 0.0, p2 = 0.0, p3 = 0.0;
        if(tid < head_dim){
            int kb0 = cb + t * kv_stride;
            p0 = q_val * dequant_kc(kb0, sc_w, sc_hi, nb_w, nb_sh);
            if(rem > 1) p1 = q_val * dequant_kc(kb0 + kv_stride, sc_w, sc_hi, nb_w, nb_sh);
            if(rem > 2) p2 = q_val * dequant_kc(kb0 + 2 * kv_stride, sc_w, sc_hi, nb_w, nb_sh);
            if(rem > 3) p3 = q_val * dequant_kc(kb0 + 3 * kv_stride, sc_w, sc_hi, nb_w, nb_sh);
        }
        p0 = subgroupAdd(p0);
        if(rem > 1) p1 = subgroupAdd(p1);
        if(rem > 2) p2 = subgroupAdd(p2);
        if(rem > 3) p3 = subgroupAdd(p3);
        if(subgroupElect()){
            sh_dot[ping][sg][0] = p0; sh_dot[ping][sg][1] = p1;
            sh_dot[ping][sg][2] = p2; sh_dot[ping][sg][3] = p3;
        }
        barrier();
        if(tid < head_dim){
            float sc0 = 0.0, sc1 = 0.0, sc2 = 0.0, sc3 = 0.0;
            for(uint i = 0; i < ns; ++i){
                sc0 += sh_dot[ping][i][0];
                if(rem > 1) sc1 += sh_dot[ping][i][1];
                if(rem > 2) sc2 += sh_dot[ping][i][2];
                if(rem > 3) sc3 += sh_dot[ping][i][3];
            }
            int vb0 = cb + t * kv_stride;
            float sc_arr[4] = float[4](sc0 * scale_f, sc1 * scale_f, sc2 * scale_f, sc3 * scale_f);
            for(int k = 0; k < rem; ++k){
                float sc = sc_arr[k];
                float m_new = max(m, sc);
                float alpha = (l > 0.0) ? exp(m - m_new) : 0.0;
                float w = exp(sc - m_new);
                l = l * alpha + w;
                acc = acc * alpha + w * dequant_vc(vb0 + k * kv_stride, sc_w, sc_hi, nb_w, nb_sh);
                m = m_new;
            }
        }
        ping ^= 1;
    }
    if(tid < head_dim){
        float z = (l > 0.0) ? (acc / l) : 0.0;
        float gate = 1.0 / (1.0 + exp(-qf[(m_tok * heads + h) * head_dim * 2 + head_dim + tid]));
        outv[(m_tok * heads + h) * head_dim + tid] = z * gate;
    }
})";

// ----------------------------------------------------------------------------
// Batched Top-K Router & Batched PLE

static const char* glsl_top8_batched = R"(
#version 450
layout(local_size_x=64) in;
layout(set=0,binding=0) readonly buffer L { float logits[]; };
layout(set=0,binding=1) writeonly buffer I { int ids[]; };
layout(set=0,binding=2) writeonly buffer W { float weights[]; };
layout(push_constant) uniform PC { int n; int top; int M; int unused; };
const float NEG_INF = -3.402823e38;
shared float rv[64];
shared int   ri[64];
shared float sv[16];
shared int   si[16];
void main(){
    int m = int(gl_WorkGroupID.x);
    if(m >= M) return;
    int t = int(gl_LocalInvocationID.x);
    int topc = min(top, 16);
    int lb = m * n, ob = m * top;
    float lv[4]; int li[4];
    for(int k = 0; k < 4; ++k){
        int idx = t + k * 64;
        lv[k] = (idx < n) ? logits[lb + idx] : NEG_INF;
        li[k] = idx;
    }
    for(int r = 0; r < topc; ++r){
        float bv = NEG_INF; int bi = n;
        for(int k = 0; k < 4; ++k)
            if(lv[k] > bv || (lv[k] == bv && li[k] < bi)){ bv = lv[k]; bi = li[k]; }
        rv[t] = bv; ri[t] = bi;
        barrier();
        for(int s = 32; s > 0; s >>= 1){
            if(t < s){
                float v0 = rv[t], v1 = rv[t + s];
                int i0 = ri[t], i1 = ri[t + s];
                if(v1 > v0 || (v1 == v0 && i1 < i0)){ rv[t] = v1; ri[t] = i1; }
            }
            barrier();
        }
        int win = ri[0];
        if(t == 0){ sv[r] = rv[0]; si[r] = win; }
        for(int k = 0; k < 4; ++k) if(li[k] == win) lv[k] = NEG_INF;
        barrier();
    }
    if(t < topc){
        float mx = sv[0], sm = 0.0;
        for(int j = 0; j < topc; ++j) sm += exp(sv[j] - mx);
        ids[ob + t] = si[t];
        weights[ob + t] = exp(sv[t] - mx) / sm;
    }
}
)";

static const char* glsl_ple_gate_norm_batched = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=256) in;
layout(set=0,binding=0) buffer R { float x_hc[]; };
layout(set=0,binding=1) buffer K { float key_io[]; };
layout(set=0,binding=2) readonly buffer V { float val_in[]; };
layout(set=0,binding=3) readonly buffer NK { float nk[]; };
layout(set=0,binding=4) readonly buffer NQ { float nq[]; };
layout(set=0,binding=5) readonly buffer NC { float nc[]; };
layout(push_constant) uniform PC { int dim; int hc; int M; int unused; };
shared float red_k[16], red_q[16], red_v[16];
void main(){
    int s = int(gl_WorkGroupID.x), m = int(gl_WorkGroupID.y), t = int(gl_LocalInvocationID.x);
    if(s >= hc || m >= M) return;
    int nbase = s * dim;
    int base = (m * hc + s) * dim;
    int vbase = m * dim;
    float ssk = 0.0, ssq = 0.0, ssv = 0.0;
    for(int i = t; i < dim; i += 256){
        float kv = key_io[base + i], qv = x_hc[base + i], vv = val_in[vbase + i];
        ssk += kv * kv; ssq += qv * qv; ssv += vv * vv;
    }
    ssk = subgroupAdd(ssk); ssq = subgroupAdd(ssq); ssv = subgroupAdd(ssv);
    if(subgroupElect()){ red_k[gl_SubgroupID] = ssk; red_q[gl_SubgroupID] = ssq; red_v[gl_SubgroupID] = ssv; }
    barrier();
    if(t == 0){
        float tk = 0.0, tq = 0.0, tv = 0.0;
        for(uint k = 0; k < gl_NumSubgroups; ++k){ tk += red_k[k]; tq += red_q[k]; tv += red_v[k]; }
        red_k[0] = inversesqrt(tk / float(dim) + 1e-6);
        red_q[0] = inversesqrt(tq / float(dim) + 1e-6);
        red_v[0] = tv / float(dim);
    }
    barrier();
    float inv_k = red_k[0], inv_q = red_q[0], mean_v2 = red_v[0];
    float dt = 0.0;
    for(int i = t; i < dim; i += 256)
        dt += (key_io[base + i] * inv_k * nk[nbase + i]) * (x_hc[base + i] * inv_q * nq[nbase + i]);
    dt = subgroupAdd(dt);
    if(subgroupElect()) red_k[gl_SubgroupID] = dt;
    barrier();
    if(t == 0){
        float tot = 0.0;
        for(uint k = 0; k < gl_NumSubgroups; ++k) tot += red_k[k];
        float sc = tot * inversesqrt(float(dim));
        float mag = sqrt(max(abs(sc), 1e-6));
        float sgn = (sc > 0.0) ? 1.0 : ((sc < 0.0) ? -1.0 : 0.0);
        float gate = 1.0 / (1.0 + exp(-(sgn * mag)));
        red_k[0] = gate;
        red_q[0] = inversesqrt(gate * gate * mean_v2 + 1e-6);
    }
    barrier();
    float gate = red_k[0], inv_g = red_q[0];
    for(int i = t; i < dim; i += 256){
        float gv = val_in[vbase + i] * gate;
        x_hc[base + i] += gv;
        key_io[base + i] = gv * inv_g * nc[nbase + i];
    }
}
)";

static const char* glsl_ple_conv_add_batched = R"(
#version 450
layout(local_size_x=256) in;
layout(set=0,binding=0) buffer R { float x_hc[]; };
layout(set=0,binding=1) readonly buffer X { float normed[]; };
layout(set=0,binding=2) buffer H { float hist[]; };
layout(set=0,binding=3) readonly buffer W { float cw[]; };
layout(set=0,binding=4) writeonly buffer SH { float snap_hist[]; };
layout(push_constant) uniform PC { int slot; int channels; int kern; int dil; int M; int save_m0; };
void main(){
    int c = int(gl_GlobalInvocationID.x);
    if(c >= channels) return;
    int hist_len = (kern - 1) * dil;
    int base = slot * hist_len * channels + c;
    for(int m = 0; m < M; ++m){
        int idx = m * channels + c;
        float cur = normed[idx];
        float z = 0.0;
        for(int k = 0; k < kern - 1; ++k){
            int pos = hist_len - (kern - 1 - k) * dil;
            z += hist[base + pos * channels] * cw[c * kern + k];
        }
        z += cur * cw[c * kern + (kern - 1)];
        for(int p = 0; p < hist_len - 1; ++p)
            hist[base + p * channels] = hist[base + (p + 1) * channels];
        if(hist_len > 0) hist[base + (hist_len - 1) * channels] = cur;
        if(save_m0 != 0 && m == 0){
            for(int p = 0; p < hist_len; ++p)
                snap_hist[base + p * channels] = hist[base + p * channels];
        }
        x_hc[idx] += z / (1.0 + exp(-z));
    }
}
)";

static std::string hc_lo_batched_src36(int di_f16) {
    const char* tail = strstr(glsl_hc_lo_batched, "\nlayout(local_size_x");
    if (!tail) throw std::runtime_error("hc_lo_batched_src36: layout line not found");
    return std::string(glsl_hc_lo_batched, tail + 1)
         + std::string("#define DI_F16 ") + char('0' + di_f16) + '\n'
         + std::string(tail + 1);
}

static std::string hc_gm_batched_src36(int up_f16) {
    const char* tail = strstr(glsl_hc_gm_batched, "\nlayout(local_size_x");
    if (!tail) throw std::runtime_error("hc_gm_batched_src36: layout line not found");
    return std::string(glsl_hc_gm_batched, tail + 1)
         + std::string("#define UP_F16 ") + char('0' + up_f16) + '\n'
         + std::string(tail + 1);
}


static const char* glsl_hc_lo8_batched = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=256) in;
layout(set=0,binding=0) readonly buffer X { vec4 xn4[]; };
layout(set=0,binding=1) readonly buffer DI { uint di[]; };
layout(set=0,binding=2) writeonly buffer O { float lo[]; };
layout(push_constant) uniform PC { int n_out; int in_dim; int n_lo; float inv_hc; int M; };
void main(){
    int row = int(gl_WorkGroupID.x) * int(gl_NumSubgroups) + int(gl_SubgroupID);
    int m_base = int(gl_WorkGroupID.y) * 8;
    if(row >= n_out || m_base >= M) return;
    int m_cnt = min(8, M - m_base);
    int lane = int(gl_SubgroupInvocationID), sz = int(gl_SubgroupSize);
    int nblk = in_dim >> 5;
    int sc_words = in_dim >> 6;
    int q_words  = in_dim >> 2;
    int rb = row * (sc_words + q_words);
    int qb = rb + sc_words;
    int xb0 = m_base * q_words;
    int sub = lane & 1, myp = lane >> 1, npb = sz >> 1;
    float a0=0.0, a1=0.0, a2=0.0, a3=0.0, a4=0.0, a5=0.0, a6=0.0, a7=0.0;
    for(int b = myp; b < nblk; b += npb){
        vec2 sc2 = unpackHalf2x16(di[rb + (b >> 1)]);
        float d = ((b & 1) != 0) ? sc2.y : sc2.x;
        int j = (b << 3) + (sub << 2);
        int q = qb + j;
        int p0 = int(di[q+0]), p1 = int(di[q+1]), p2 = int(di[q+2]), p3 = int(di[q+3]);
        vec4 w0 = d * vec4(bitfieldExtract(p0,0,8), bitfieldExtract(p0,8,8), bitfieldExtract(p0,16,8), bitfieldExtract(p0,24,8));
        vec4 w1 = d * vec4(bitfieldExtract(p1,0,8), bitfieldExtract(p1,8,8), bitfieldExtract(p1,16,8), bitfieldExtract(p1,24,8));
        vec4 w2 = d * vec4(bitfieldExtract(p2,0,8), bitfieldExtract(p2,8,8), bitfieldExtract(p2,16,8), bitfieldExtract(p2,24,8));
        vec4 w3 = d * vec4(bitfieldExtract(p3,0,8), bitfieldExtract(p3,8,8), bitfieldExtract(p3,16,8), bitfieldExtract(p3,24,8));
        int xi = xb0 + j;
        a0 += dot(w0,xn4[xi])+dot(w1,xn4[xi+1])+dot(w2,xn4[xi+2])+dot(w3,xn4[xi+3]); xi += q_words;
        if(m_cnt > 1){ a1 += dot(w0,xn4[xi])+dot(w1,xn4[xi+1])+dot(w2,xn4[xi+2])+dot(w3,xn4[xi+3]); xi += q_words; }
        if(m_cnt > 2){ a2 += dot(w0,xn4[xi])+dot(w1,xn4[xi+1])+dot(w2,xn4[xi+2])+dot(w3,xn4[xi+3]); xi += q_words; }
        if(m_cnt > 3){ a3 += dot(w0,xn4[xi])+dot(w1,xn4[xi+1])+dot(w2,xn4[xi+2])+dot(w3,xn4[xi+3]); xi += q_words; }
        if(m_cnt > 4){ a4 += dot(w0,xn4[xi])+dot(w1,xn4[xi+1])+dot(w2,xn4[xi+2])+dot(w3,xn4[xi+3]); xi += q_words; }
        if(m_cnt > 5){ a5 += dot(w0,xn4[xi])+dot(w1,xn4[xi+1])+dot(w2,xn4[xi+2])+dot(w3,xn4[xi+3]); xi += q_words; }
        if(m_cnt > 6){ a6 += dot(w0,xn4[xi])+dot(w1,xn4[xi+1])+dot(w2,xn4[xi+2])+dot(w3,xn4[xi+3]); xi += q_words; }
        if(m_cnt > 7){ a7 += dot(w0,xn4[xi])+dot(w1,xn4[xi+1])+dot(w2,xn4[xi+2])+dot(w3,xn4[xi+3]); }
    }
    a0 = subgroupAdd(a0);
    if(m_cnt > 1) a1 = subgroupAdd(a1);
    if(m_cnt > 2) a2 = subgroupAdd(a2);
    if(m_cnt > 3) a3 = subgroupAdd(a3);
    if(m_cnt > 4) a4 = subgroupAdd(a4);
    if(m_cnt > 5) a5 = subgroupAdd(a5);
    if(m_cnt > 6) a6 = subgroupAdd(a6);
    if(m_cnt > 7) a7 = subgroupAdd(a7);
    if(subgroupElect()){
        bool do_silu = row < n_lo;
        int ob = m_base * 260 + row;
        float v;
        v = a0 * inv_hc; lo[ob] = do_silu ? v / (1.0 + exp(-v)) : v; ob += 260;
        if(m_cnt > 1){ v = a1 * inv_hc; lo[ob] = do_silu ? v / (1.0 + exp(-v)) : v; ob += 260; }
        if(m_cnt > 2){ v = a2 * inv_hc; lo[ob] = do_silu ? v / (1.0 + exp(-v)) : v; ob += 260; }
        if(m_cnt > 3){ v = a3 * inv_hc; lo[ob] = do_silu ? v / (1.0 + exp(-v)) : v; ob += 260; }
        if(m_cnt > 4){ v = a4 * inv_hc; lo[ob] = do_silu ? v / (1.0 + exp(-v)) : v; ob += 260; }
        if(m_cnt > 5){ v = a5 * inv_hc; lo[ob] = do_silu ? v / (1.0 + exp(-v)) : v; ob += 260; }
        if(m_cnt > 6){ v = a6 * inv_hc; lo[ob] = do_silu ? v / (1.0 + exp(-v)) : v; ob += 260; }
        if(m_cnt > 7){ v = a7 * inv_hc; lo[ob] = do_silu ? v / (1.0 + exp(-v)) : v; }
    }
})";

static const char* glsl_hc_gm8_batched = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=128) in;
layout(set=0,binding=0) readonly buffer X { float xn[]; };
layout(set=0,binding=1) readonly buffer U { uint up[]; };
layout(set=0,binding=2) readonly buffer L { vec4 lo4[]; };
layout(set=0,binding=3) writeonly buffer O { float mixed[]; };
layout(set=0,binding=4) writeonly buffer W { float wbuf[]; };
layout(push_constant) uniform PC { int dim; int n_lo; int has_inject; int hc; int M; };
shared float shv[8][8];
void main(){
    int ii = int(gl_WorkGroupID.x);
    int m_base = int(gl_WorkGroupID.y) * 8;
    if(ii >= dim || m_base >= M) return;
    int m_cnt = min(8, M - m_base);
    int t = int(gl_LocalInvocationID.x);
    int sg = int(gl_SubgroupID), ns = int(gl_NumSubgroups);
    int lane = int(gl_SubgroupInvocationID), sz = int(gl_SubgroupSize);
    int nblk = n_lo >> 5;
    int sc_words = n_lo >> 6;
    int row_words = sc_words + (n_lo >> 2);
    int hc_dim = hc * dim;
    int lb0 = m_base * 65;
    int sub = lane & 3, myp = lane >> 2, npb = sz >> 2;

    for(int r = sg; r < hc; r += ns){
        int rb = (r * dim + ii) * row_words;
        int qb = rb + sc_words;
        float a0=0.0, a1=0.0, a2=0.0, a3=0.0, a4=0.0, a5=0.0, a6=0.0, a7=0.0;
        for(int b = myp; b < nblk; b += npb){
            vec2 sc2 = unpackHalf2x16(up[rb + (b >> 1)]);
            float d = ((b & 1) != 0) ? sc2.y : sc2.x;
            int j = (b << 3) + (sub << 1);
            int p0 = int(up[qb + j + 0]), p1 = int(up[qb + j + 1]);
            vec4 w0 = d * vec4(bitfieldExtract(p0,0,8), bitfieldExtract(p0,8,8), bitfieldExtract(p0,16,8), bitfieldExtract(p0,24,8));
            vec4 w1 = d * vec4(bitfieldExtract(p1,0,8), bitfieldExtract(p1,8,8), bitfieldExtract(p1,16,8), bitfieldExtract(p1,24,8));
            int li = lb0 + j;
            a0 += dot(w0, lo4[li]) + dot(w1, lo4[li+1]); li += 65;
            if(m_cnt > 1){ a1 += dot(w0, lo4[li]) + dot(w1, lo4[li+1]); li += 65; }
            if(m_cnt > 2){ a2 += dot(w0, lo4[li]) + dot(w1, lo4[li+1]); li += 65; }
            if(m_cnt > 3){ a3 += dot(w0, lo4[li]) + dot(w1, lo4[li+1]); li += 65; }
            if(m_cnt > 4){ a4 += dot(w0, lo4[li]) + dot(w1, lo4[li+1]); li += 65; }
            if(m_cnt > 5){ a5 += dot(w0, lo4[li]) + dot(w1, lo4[li+1]); li += 65; }
            if(m_cnt > 6){ a6 += dot(w0, lo4[li]) + dot(w1, lo4[li+1]); li += 65; }
            if(m_cnt > 7){ a7 += dot(w0, lo4[li]) + dot(w1, lo4[li+1]); }
        }
        a0 = subgroupAdd(a0);
        if(m_cnt > 1) a1 = subgroupAdd(a1);
        if(m_cnt > 2) a2 = subgroupAdd(a2);
        if(m_cnt > 3) a3 = subgroupAdd(a3);
        if(m_cnt > 4) a4 = subgroupAdd(a4);
        if(m_cnt > 5) a5 = subgroupAdd(a5);
        if(m_cnt > 6) a6 = subgroupAdd(a6);
        if(m_cnt > 7) a7 = subgroupAdd(a7);
        if(subgroupElect()){
            int xi = m_base * hc_dim + r * dim + ii;
            shv[r][0] = xn[xi] * (1.0 / (1.0 + exp(-a0))); xi += hc_dim;
            if(m_cnt > 1){ shv[r][1] = xn[xi] * (1.0 / (1.0 + exp(-a1))); xi += hc_dim; }
            if(m_cnt > 2){ shv[r][2] = xn[xi] * (1.0 / (1.0 + exp(-a2))); xi += hc_dim; }
            if(m_cnt > 3){ shv[r][3] = xn[xi] * (1.0 / (1.0 + exp(-a3))); xi += hc_dim; }
            if(m_cnt > 4){ shv[r][4] = xn[xi] * (1.0 / (1.0 + exp(-a4))); xi += hc_dim; }
            if(m_cnt > 5){ shv[r][5] = xn[xi] * (1.0 / (1.0 + exp(-a5))); xi += hc_dim; }
            if(m_cnt > 6){ shv[r][6] = xn[xi] * (1.0 / (1.0 + exp(-a6))); xi += hc_dim; }
            if(m_cnt > 7){ shv[r][7] = xn[xi] * (1.0 / (1.0 + exp(-a7))); }
        }
    }
    barrier();
    if(t < m_cnt){
        float sum = 0.0;
        for(int s = 0; s < hc; ++s) sum += shv[s][t];
        mixed[(m_base + t) * dim + ii] = sum / float(hc);
    }
    if(has_inject != 0 && ii == 0 && t < m_cnt * hc){
        int dm = t / hc, s = t % hc;
        int idx = (m_base + dm) * 260 + n_lo + s;
        float v = lo4[idx >> 2][idx & 3];
        wbuf[(m_base + dm) * hc + s] = 2.0 / (1.0 + exp(-v));
    }
})";



static const char* glsl_gdn_conv_qknorm_batched = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=128) in;
layout(set=0,binding=0) buffer QKV { float qkv[]; };
layout(set=0,binding=1) buffer H { float hist[]; };
layout(set=0,binding=2) readonly buffer W { float cw[]; };
layout(push_constant) uniform PC { int slot; int channels; int M; int stride; };
shared float sh_q[16][128];
shared float sh_k[16][128];
shared float sq[8], sk[8];
void main(){
    int m = int(gl_WorkGroupID.y);
    int tid = int(gl_LocalInvocationID.x);
    if(m >= M) return;
    int hb = slot * 3 * channels;
    // Step 1: conv + SiLU across all 8192 channels for token m
    for(int c = tid; c < channels; c += 128){
        int hidx = hb + c;
        float h0 = hist[hidx], h1 = hist[hidx + channels], h2 = hist[hidx + 2 * channels];
        float w0 = cw[c*4], w1 = cw[c*4+1], w2 = cw[c*4+2], w3 = cw[c*4+3];
        int idx = m * stride + c;
        float x = qkv[idx];
        float z = h0 * w0 + h1 * w1 + h2 * w2 + x * w3;
        if(m == 0){
            hist[hidx] = h1;
            hist[hidx + channels] = h2;
            hist[hidx + 2 * channels] = x;
        }else if(m == 1){
            hist[hidx] = h2;
            hist[hidx + channels] = x;
        }else if(m == M - 1){
            hist[hidx + 2 * channels] = x;
        }
        qkv[idx] = z / (1.0 + exp(-z));
    }
    barrier();
    // Step 2: L2-normalize Q (0..2047) and K (2048..4095) per head
    int base = m * stride;
    for(int h = 0; h < 16; ++h){
        float q = qkv[base + h * 128 + tid];
        float k = qkv[base + 2048 + h * 128 + tid];
        float q2 = subgroupAdd(q * q);
        float k2 = subgroupAdd(k * k);
        if(subgroupElect()){ sq[gl_SubgroupID] = q2; sk[gl_SubgroupID] = k2; }
        barrier();
        if(tid == 0){
            float tq = 0.0, tk = 0.0;
            for(uint s = 0; s < gl_NumSubgroups; ++s){ tq += sq[s]; tk += sk[s]; }
            sq[0] = inversesqrt(tq + 1e-6);
            sk[0] = inversesqrt(tk + 1e-6);
        }
        barrier();
        sh_q[h][tid] = q * sq[0];
        sh_k[h][tid] = k * sk[0];
    }
    barrier();
    for(int h = 0; h < 16; ++h){
        qkv[base + h * 128 + tid] = sh_q[h][tid];
        qkv[base + 2048 + h * 128 + tid] = sh_k[h][tid];
    }
}
)";

