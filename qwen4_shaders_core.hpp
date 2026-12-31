#pragma once

#include "qwen4_common.hpp"

// ----------------------------------------------------------------------------
// Core Shaders: Norms, F16/F32 Matvecs, FlashDecoding Attention, GDN, Top-K, HC

static const char* glsl_rmsnorm = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x = 256) in;
layout(set=0, binding=0) buffer O { float o[]; };
layout(set=0, binding=1) readonly buffer X { float x[]; };
layout(set=0, binding=2) readonly buffer W { float weight[]; };
layout(push_constant) uniform PC { int size; int elementsPerThread; int weight_offset; int in_offset; int out_offset; };
shared float sdata[16];
void main() {
    int tid = int(gl_LocalInvocationID.x);
    float ss = 0.0;
    for (int j = tid; j < size; j += 256) {
        float v = x[in_offset + j];
        ss += v * v;
    }
    ss = subgroupAdd(ss);
    if (subgroupElect()) sdata[gl_SubgroupID] = ss;
    barrier();
    if (tid == 0) {
        float tot = 0.0;
        for (uint i = 0; i < gl_NumSubgroups; ++i) tot += sdata[i];
        sdata[0] = inversesqrt(tot / float(size) + 1e-6);
    }
    barrier();
    float scale = sdata[0];
    for (int j = tid; j < size; j += 256) {
        o[out_offset + j] = weight[weight_offset + j] * (scale * x[in_offset + j]);
    }
}
)";

static const char* glsl_accum_rmsnorm = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x = 256) in;
layout(set=0, binding=0) buffer X { float x[]; };
layout(set=0, binding=1) buffer XB { float xb[]; };
layout(set=0, binding=2) readonly buffer W { float weight[]; };
layout(push_constant) uniform PC { int size; int elementsPerThread; int weight_offset; };
shared float sdata[16];
void main() {
    int tid = int(gl_LocalInvocationID.x);
    float ss = 0.0;
    for (int j = tid; j < size; j += 256) {
        float value = x[j] + xb[j];
        x[j] = value;
        ss += value * value;
    }
    ss = subgroupAdd(ss);
    if (subgroupElect()) sdata[gl_SubgroupID] = ss;
    barrier();
    if (tid == 0) {
        float tot = 0.0;
        for (uint i = 0; i < gl_NumSubgroups; ++i) tot += sdata[i];
        sdata[0] = inversesqrt(tot / float(size) + 1e-6);
    }
    barrier();
    float scale = sdata[0];
    for (int j = tid; j < size; j += 256) {
        xb[j] = weight[weight_offset + j] * (scale * x[j]);
    }
}
)";

static const char* glsl_matvec_f16 = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=256) in;
layout(set=0,binding=0) buffer O { float o[]; };
layout(set=0,binding=1) readonly buffer X { float x[]; };
layout(set=0,binding=2) readonly buffer W { uint w[]; };
layout(push_constant) uniform PC { int k; int n; int accum; int out_offset; };
float half_at(int i) { uint z=w[i>>1]; return unpackHalf2x16((i&1)==0?z:(z>>16)).x; }
void main(){
    int row=int(gl_WorkGroupID.x)*int(gl_NumSubgroups)+int(gl_SubgroupID);
    if(row>=n)return;
    int lane=int(gl_SubgroupInvocationID); float v=0.0;
    int base=row*k;
    for(int c=lane;c<k;c+=int(gl_SubgroupSize)) v += half_at(base+c)*x[c];
    v=subgroupAdd(v);
    if(subgroupElect()) o[out_offset+row]=(accum!=0?o[out_offset+row]:0.0)+v;
})";

static const char* glsl_matvec_f16_wide = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=256) in;
layout(set=0,binding=0) buffer O { float o[]; };
layout(set=0,binding=1) readonly buffer X { float x[]; };
layout(set=0,binding=2) readonly buffer W { uint w[]; };
layout(push_constant) uniform PC { int k; int n; int accum; int out_offset; };
void main(){
    int row=int(gl_WorkGroupID.x)*int(gl_NumSubgroups)+int(gl_SubgroupID);
    if(row>=n)return;
    int lane=int(gl_SubgroupInvocationID);
    int sz=int(gl_SubgroupSize);
    int base=row*k;
    float v=0.0;
    if((k&1)==0){
        int words=k>>1;
        for(int j=lane;j<words;j+=sz){
            vec2 h=unpackHalf2x16(w[(base>>1)+j]);
            v+=h.x*x[2*j]+h.y*x[2*j+1];
        }
    }else{
        for(int c=lane;c<k;c+=sz){
            int i=base+c;
            uint z=w[i>>1];
            v+=unpackHalf2x16((i&1)==0?z:(z>>16)).x*x[c];
        }
    }
    v=subgroupAdd(v);
    if(subgroupElect()) o[out_offset+row]=(accum!=0?o[out_offset+row]:0.0)+v;
})";

// 4 rows/subgroup + 4-half (2x u32) coalesced vector inner loop when (k & 3) == 0.
static const char* glsl_matvec_f16_blk4 = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=256) in;
layout(set=0,binding=0) buffer O { float o[]; };
layout(set=0,binding=1) readonly buffer X { float x[]; };
layout(set=0,binding=2) readonly buffer W { uint w[]; };
layout(push_constant) uniform PC { int k; int n; int accum; int out_offset; };
void main(){
    int row0=(int(gl_WorkGroupID.x)*int(gl_NumSubgroups)+int(gl_SubgroupID))*4;
    if(row0>=n)return;
    int nr=min(4,n-row0);
    int lane=int(gl_SubgroupInvocationID);
    int sz=int(gl_SubgroupSize);
    float v0=0.0,v1=0.0,v2=0.0,v3=0.0;
    if((k&3)==0 && nr==4){
        int words=k>>1;
        int pairs=k>>2;
        int b0=row0*words, b1=b0+words, b2=b1+words, b3=b2+words;
        for(int p=lane;p<pairs;p+=sz){
            int j=p<<1;
            int xi=p<<2;
            vec2 xa=vec2(x[xi],x[xi+1]);
            vec2 xb=vec2(x[xi+2],x[xi+3]);
            v0+=dot(unpackHalf2x16(w[b0+j]),xa)+dot(unpackHalf2x16(w[b0+j+1]),xb);
            v1+=dot(unpackHalf2x16(w[b1+j]),xa)+dot(unpackHalf2x16(w[b1+j+1]),xb);
            v2+=dot(unpackHalf2x16(w[b2+j]),xa)+dot(unpackHalf2x16(w[b2+j+1]),xb);
            v3+=dot(unpackHalf2x16(w[b3+j]),xa)+dot(unpackHalf2x16(w[b3+j+1]),xb);
        }
    }else if((k&1)==0){
        int words=k>>1;
        for(int j=lane;j<words;j+=sz){
            vec2 xv=vec2(x[2*j],x[2*j+1]);
            if(nr>0) v0+=dot(unpackHalf2x16(w[row0*words+j]),xv);
            if(nr>1) v1+=dot(unpackHalf2x16(w[(row0+1)*words+j]),xv);
            if(nr>2) v2+=dot(unpackHalf2x16(w[(row0+2)*words+j]),xv);
            if(nr>3) v3+=dot(unpackHalf2x16(w[(row0+3)*words+j]),xv);
        }
    }else{
        for(int c=lane;c<k;c+=sz){
            float xv=x[c];
            int i; uint z;
            if(nr>0){i=row0*k+c;z=w[i>>1];v0+=unpackHalf2x16((i&1)==0?z:(z>>16)).x*xv;}
            if(nr>1){i=(row0+1)*k+c;z=w[i>>1];v1+=unpackHalf2x16((i&1)==0?z:(z>>16)).x*xv;}
            if(nr>2){i=(row0+2)*k+c;z=w[i>>1];v2+=unpackHalf2x16((i&1)==0?z:(z>>16)).x*xv;}
            if(nr>3){i=(row0+3)*k+c;z=w[i>>1];v3+=unpackHalf2x16((i&1)==0?z:(z>>16)).x*xv;}
        }
    }
    v0=subgroupAdd(v0);
    if(nr>1)v1=subgroupAdd(v1);
    if(nr>2)v2=subgroupAdd(v2);
    if(nr>3)v3=subgroupAdd(v3);
    if(subgroupElect()){
        o[out_offset+row0]=(accum!=0?o[out_offset+row0]:0.0)+v0;
        if(nr>1)o[out_offset+row0+1]=(accum!=0?o[out_offset+row0+1]:0.0)+v1;
        if(nr>2)o[out_offset+row0+2]=(accum!=0?o[out_offset+row0+2]:0.0)+v2;
        if(nr>3)o[out_offset+row0+3]=(accum!=0?o[out_offset+row0+3]:0.0)+v3;
    }
}
)";

static const char* glsl_matvec_f32 = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=256) in;
layout(set=0,binding=0) buffer O { float o[]; };
layout(set=0,binding=1) readonly buffer X { float x[]; };
layout(set=0,binding=2) readonly buffer W { float w[]; };
layout(push_constant) uniform PC { int k; int n; int accum; int out_offset; };
void main(){
    int row=int(gl_WorkGroupID.x)*int(gl_NumSubgroups)+int(gl_SubgroupID);
    if(row>=n)return;
    int lane=int(gl_SubgroupInvocationID);
    int sz=int(gl_SubgroupSize);
    float v=0.0;
    int base=row*k;
    if((k&3)==0){
        int k4=k>>2;
        for(int p=lane;p<k4;p+=sz){
            int c=p<<2;
            v += w[base+c]*x[c] + w[base+c+1]*x[c+1] + w[base+c+2]*x[c+2] + w[base+c+3]*x[c+3];
        }
    }else{
        for(int c=lane;c<k;c+=sz) v += w[base+c]*x[c];
    }
    v=subgroupAdd(v);
    if(subgroupElect()) o[out_offset+row]=(accum!=0?o[out_offset+row]:0.0)+v;
})";

static const char* glsl_matvec2_f16 = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=256) in;
layout(set=0,binding=0) buffer O0 { float o0[]; };
layout(set=0,binding=1) buffer O1 { float o1[]; };
layout(set=0,binding=2) readonly buffer X { float x[]; };
layout(set=0,binding=3) readonly buffer W0 { uint w0[]; };
layout(set=0,binding=4) readonly buffer W1 { uint w1[]; };
layout(push_constant) uniform PC { int k; int n0; int n1; int accum; };
float half0(int i){uint z=w0[i>>1];return unpackHalf2x16((i&1)==0?z:(z>>16)).x;}
float half1(int i){uint z=w1[i>>1];return unpackHalf2x16((i&1)==0?z:(z>>16)).x;}
void main(){
    int row=int(gl_WorkGroupID.x)*int(gl_NumSubgroups)+int(gl_SubgroupID);
    if(row>=n0+n1)return;
    int lane=int(gl_SubgroupInvocationID); float v=0.0;
    if(row<n0){
        int base=row*k;
        for(int c=lane;c<k;c+=int(gl_SubgroupSize)) v+=half0(base+c)*x[c];
        v=subgroupAdd(v);
        if(subgroupElect()) o0[row]=(accum!=0?o0[row]:0.0)+v;
    }else{
        int r1=row-n0; int base=r1*k;
        for(int c=lane;c<k;c+=int(gl_SubgroupSize)) v+=half1(base+c)*x[c];
        v=subgroupAdd(v);
        if(subgroupElect()) o1[r1]=(accum!=0?o1[r1]:0.0)+v;
    }
})";

static const char* glsl_matvec2_f16_wide = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=256) in;
layout(set=0,binding=0) buffer O0 { float o0[]; };
layout(set=0,binding=1) buffer O1 { float o1[]; };
layout(set=0,binding=2) readonly buffer X { float x[]; };
layout(set=0,binding=3) readonly buffer W0 { uint w0[]; };
layout(set=0,binding=4) readonly buffer W1 { uint w1[]; };
layout(push_constant) uniform PC { int k; int n0; int n1; int accum; };
void main(){
    int row=int(gl_WorkGroupID.x)*int(gl_NumSubgroups)+int(gl_SubgroupID);
    if(row>=n0+n1)return;
    int lane=int(gl_SubgroupInvocationID), sz=int(gl_SubgroupSize);
    float v=0.0;
    if(row<n0){
        int base=row*k;
        if((k&1)==0){
            int words=k>>1;
            for(int j=lane;j<words;j+=sz) v+=dot(unpackHalf2x16(w0[(base>>1)+j]),vec2(x[2*j],x[2*j+1]));
        }else{
            for(int c=lane;c<k;c+=sz){int i=base+c;uint z=w0[i>>1];v+=unpackHalf2x16((i&1)==0?z:(z>>16)).x*x[c];}
        }
        v=subgroupAdd(v);
        if(subgroupElect()) o0[row]=(accum!=0?o0[row]:0.0)+v;
    }else{
        int r1=row-n0, base=r1*k;
        if((k&1)==0){
            int words=k>>1;
            for(int j=lane;j<words;j+=sz) v+=dot(unpackHalf2x16(w1[(base>>1)+j]),vec2(x[2*j],x[2*j+1]));
        }else{
            for(int c=lane;c<k;c+=sz){int i=base+c;uint z=w1[i>>1];v+=unpackHalf2x16((i&1)==0?z:(z>>16)).x*x[c];}
        }
        v=subgroupAdd(v);
        if(subgroupElect()) o1[r1]=(accum!=0?o1[r1]:0.0)+v;
    }
})";

// 2 rows/subgroup with branch-hoisted w0/w1 fast paths and 4-half coalesced loads.
static const char* glsl_matvec2_f16_blk2 = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=256) in;
layout(set=0,binding=0) buffer O0 { float o0[]; };
layout(set=0,binding=1) buffer O1 { float o1[]; };
layout(set=0,binding=2) readonly buffer X { float x[]; };
layout(set=0,binding=3) readonly buffer W0 { uint w0[]; };
layout(set=0,binding=4) readonly buffer W1 { uint w1[]; };
layout(push_constant) uniform PC { int k; int n0; int n1; int accum; };
void main(){
    int row0=(int(gl_WorkGroupID.x)*int(gl_NumSubgroups)+int(gl_SubgroupID))*2;
    if(row0>=n0+n1)return;
    bool a0=row0<n0; int r0=a0?row0:row0-n0;
    int row1=row0+1; bool has1=row1<n0+n1; bool a1=row1<n0; int r1=a1?row1:row1-n0;
    int lane=int(gl_SubgroupInvocationID), sz=int(gl_SubgroupSize);
    float v0=0.0, v1=0.0;
    if((k&3)==0 && has1 && a0==a1){
        int words=k>>1, pairs=k>>2;
        int b0=r0*words, b1=r1*words;
        if(a0){
            for(int p=lane;p<pairs;p+=sz){
                int j=p<<1, xi=p<<2;
                vec2 xa=vec2(x[xi],x[xi+1]), xb=vec2(x[xi+2],x[xi+3]);
                v0+=dot(unpackHalf2x16(w0[b0+j]),xa)+dot(unpackHalf2x16(w0[b0+j+1]),xb);
                v1+=dot(unpackHalf2x16(w0[b1+j]),xa)+dot(unpackHalf2x16(w0[b1+j+1]),xb);
            }
        }else{
            for(int p=lane;p<pairs;p+=sz){
                int j=p<<1, xi=p<<2;
                vec2 xa=vec2(x[xi],x[xi+1]), xb=vec2(x[xi+2],x[xi+3]);
                v0+=dot(unpackHalf2x16(w1[b0+j]),xa)+dot(unpackHalf2x16(w1[b0+j+1]),xb);
                v1+=dot(unpackHalf2x16(w1[b1+j]),xa)+dot(unpackHalf2x16(w1[b1+j+1]),xb);
            }
        }
    }else if((k&1)==0){
        int words=k>>1, b0=r0*words, b1=r1*words;
        for(int j=lane;j<words;j+=sz){
            vec2 xv=vec2(x[2*j],x[2*j+1]);
            v0+=dot(unpackHalf2x16(a0?w0[b0+j]:w1[b0+j]),xv);
            if(has1) v1+=dot(unpackHalf2x16(a1?w0[b1+j]:w1[b1+j]),xv);
        }
    }else{
        for(int c=lane;c<k;c+=sz){
            float xv=x[c];
            int i=r0*k+c; uint z=a0?w0[i>>1]:w1[i>>1];
            v0+=unpackHalf2x16((i&1)==0?z:(z>>16)).x*xv;
            if(has1){i=r1*k+c;z=a1?w0[i>>1]:w1[i>>1];v1+=unpackHalf2x16((i&1)==0?z:(z>>16)).x*xv;}
        }
    }
    v0=subgroupAdd(v0);
    if(has1) v1=subgroupAdd(v1);
    if(subgroupElect()){
        if(a0)o0[row0]=(accum!=0?o0[row0]:0.0)+v0; else o1[r0]=(accum!=0?o1[r0]:0.0)+v0;
        if(has1){if(a1)o0[row1]=(accum!=0?o0[row1]:0.0)+v1; else o1[r1]=(accum!=0?o1[r1]:0.0)+v1;}
    }
}
)";

static const char* glsl_matvec2_f32 = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=256) in;
layout(set=0,binding=0) buffer O0 { float o0[]; };
layout(set=0,binding=1) buffer O1 { float o1[]; };
layout(set=0,binding=2) readonly buffer X { vec4 x4[]; };
layout(set=0,binding=3) readonly buffer W0 { vec4 w04[]; };
layout(set=0,binding=4) readonly buffer W1 { vec4 w14[]; };
layout(push_constant) uniform PC { int k; int n0; int n1; int accum; };
void main(){
    int row=int(gl_WorkGroupID.x)*int(gl_NumSubgroups)+int(gl_SubgroupID);
    if(row>=n0+n1)return;
    int lane=int(gl_SubgroupInvocationID), sz=int(gl_SubgroupSize);
    int k4=k>>2;
    float v=0.0;
    if(row<n0){
        int base4=row*k4;
        int p=lane;
        for(;p+sz<k4;p+=sz*2) v+=dot(w04[base4+p],x4[p])+dot(w04[base4+p+sz],x4[p+sz]);
        if(p<k4) v+=dot(w04[base4+p],x4[p]);
        v=subgroupAdd(v);
        if(subgroupElect()) o0[row]=(accum!=0?o0[row]:0.0)+v;
    }else{
        int r1=row-n0, base4=r1*k4;
        int p=lane;
        for(;p+sz<k4;p+=sz*2) v+=dot(w14[base4+p],x4[p])+dot(w14[base4+p+sz],x4[p+sz]);
        if(p<k4) v+=dot(w14[base4+p],x4[p]);
        v=subgroupAdd(v);
        if(subgroupElect()) o1[r1]=(accum!=0?o1[r1]:0.0)+v;
    }
})";

static const char* glsl_embed_f16 = R"(
#version 450
layout(local_size_x=256) in;
layout(set=0,binding=0) writeonly buffer O { float o[]; };
layout(set=0,binding=1) readonly buffer W { uint w[]; };
layout(push_constant) uniform PC { int token; int dim; int streams; };
float half_at(int i){uint z=w[i>>1];return unpackHalf2x16((i&1)==0?z:(z>>16)).x;}
void main(){int i=int(gl_GlobalInvocationID.x);int total=dim*streams;if(i<total)o[i]=half_at(token*dim+(i%dim));}
)";

// Legacy single-task prep shaders (kept for pipeline struct compatibility)
static const char* glsl_full_q_norm_rope = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=256) in;
layout(set=0,binding=0) writeonly buffer Q { float q[]; };
layout(set=0,binding=1) readonly buffer QF { float qf[]; };
layout(set=0,binding=2) readonly buffer N { float normw[]; };
layout(push_constant) uniform PC { int pos; int heads; int head_dim; int rot_dim; float theta; };
shared float s[16];
shared float sh_v[256];
void main(){
    int h=int(gl_WorkGroupID.x), t=int(gl_LocalInvocationID.x);
    if(h>=heads) return;
    float v = (t < head_dim) ? qf[h*head_dim*2 + t] : 0.0;
    float ss = subgroupAdd(v*v);
    if(subgroupElect()) s[gl_SubgroupID] = ss;
    barrier();
    if(t==0){ float tot=0.0; for(uint i=0;i<gl_NumSubgroups;++i) tot+=s[i]; s[0]=inversesqrt(tot/float(head_dim)+1e-6); }
    barrier();
    if(t < head_dim) sh_v[t] = v * s[0] * normw[t];
    barrier();
    int b = h * head_dim;
    int half_rot = rot_dim >> 1;
    if(t < half_rot){
        float a=sh_v[t], c=sh_v[t+half_rot];
        float f=float(pos)/pow(theta,float(t)/float(half_rot));
        float co=cos(f), si=sin(f);
        q[b+t]=a*co-c*si;
        q[b+t+half_rot]=a*si+c*co;
    }else if(t >= rot_dim && t < head_dim){
        q[b+t]=sh_v[t];
    }
})";

static const char* glsl_full_k_norm_store = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=256) in;
layout(set=0,binding=0) readonly buffer K { float k[]; };
layout(set=0,binding=1) readonly buffer N { float normw[]; };
layout(set=0,binding=2) writeonly buffer C { float cache[]; };
layout(push_constant) uniform PC { int pos; int seq; int slot; int heads; int head_dim; int rot_dim; float theta; };
shared float s[16];
shared float sh_v[256];
void main(){
    int h=int(gl_WorkGroupID.x), t=int(gl_LocalInvocationID.x);
    if(h>=heads) return;
    float v = (t < head_dim) ? k[h*head_dim + t] : 0.0;
    float ss = subgroupAdd(v*v);
    if(subgroupElect()) s[gl_SubgroupID] = ss;
    barrier();
    if(t==0){ float tot=0.0; for(uint i=0;i<gl_NumSubgroups;++i) tot+=s[i]; s[0]=inversesqrt(tot/float(head_dim)+1e-6); }
    barrier();
    if(t < head_dim) sh_v[t] = v * s[0] * normw[t];
    barrier();
    int base = (slot*seq + pos)*heads*head_dim + h*head_dim;
    int half_rot = rot_dim >> 1;
    if(t < half_rot){
        float a=sh_v[t], c=sh_v[t+half_rot];
        float f=float(pos)/pow(theta,float(t)/float(half_rot));
        float co=cos(f), si=sin(f);
        cache[base+t]=a*co-c*si;
        cache[base+t+half_rot]=a*si+c*co;
    }else if(t >= rot_dim && t < head_dim){
        cache[base+t]=sh_v[t];
    }
})";

static const char* glsl_full_v_store = R"(
#version 450
layout(local_size_x=256) in;
layout(set=0,binding=0) readonly buffer V { float v[]; };
layout(set=0,binding=1) writeonly buffer C { float cache[]; };
layout(push_constant) uniform PC { int pos; int seq; int slot; int count; };
void main(){int i=int(gl_GlobalInvocationID.x);if(i<count)cache[(slot*seq+pos)*count+i]=v[i];}
)";

// Fused Q-norm+RoPE, K-norm+RoPE+cache-store, and V-cache-store.
// Uses subgroupAdd + shared-memory RoPE (zero global read-after-write, zero memoryBarrierBuffer).
static const char* glsl_full_attn_prep = R"(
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
layout(push_constant) uniform PC { int pos; int seq; int slot; int heads; int kv_heads; int head_dim; int rot_dim; float theta; };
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
    int wg = int(gl_WorkGroupID.x), t = int(gl_LocalInvocationID.x);
    int half_rot = rot_dim >> 1;
    if(wg < heads){
        int h = wg;
        float v = (t < head_dim) ? qf[h*head_dim*2 + t] : 0.0;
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
        int b = h * head_dim;
        if(t < half_rot){
            float a = sh_v[t], c = sh_v[t + half_rot];
            float f = float(pos) / pow(theta, float(t) / float(half_rot));
            float co = cos(f), si = sin(f);
            q[b + t] = a * co - c * si;
            q[b + t + half_rot] = a * si + c * co;
        }else if(t >= rot_dim && t < head_dim){
            q[b + t] = sh_v[t];
        }
    }else if(wg < heads + kv_heads){
        int h = wg - heads;
        float v = (t < head_dim) ? k[h*head_dim + t] : 0.0;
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
            if(t < head_dim) sh_v[t] = v[h * head_dim + t];
            barrier();
            quantize_sh_v_to_q4(head_dim, t);
            int head_words = (((head_dim >> 5) + 1) >> 1) + (head_dim >> 3);
            int base = ((slot * seq + pos) * kv_heads + h) * head_words;
            if(t < head_words) vcache[base + t] = sh_out[t];
        }
    }
})";

// FlashDecoding Split-KV Attention (Pass 1):
// Grid = (heads, num_splits, 1), local_size_x = 256.
// Coalesced 256-wide KC/VC reads, online softmax, 4 KV positions per barrier
// via double-buffered sh_dot[2][16][4]. When num_splits == 1, applies the gate
// and writes outv[] directly (no Pass 2 needed).
static const char* glsl_full_attention_split = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=256) in;
layout(set=0,binding=0) writeonly buffer O { float outv[]; };
layout(set=0,binding=1) writeonly buffer P { float partial[]; };
layout(set=0,binding=2) readonly buffer Q { float q[]; };
layout(set=0,binding=3) readonly buffer QF { float qf[]; };
layout(set=0,binding=4) readonly buffer KC { uint kc[]; };
layout(set=0,binding=5) readonly buffer VC { uint vc[]; };
layout(push_constant) uniform PC {
    int pos; int seq; int slot; int kv_heads; int kv_mul; int head_dim; float scale; int num_splits;
};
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
    int h = int(gl_WorkGroupID.x);
    int sp = int(gl_WorkGroupID.y);
    int tid = int(gl_LocalInvocationID.x);
    int sg = int(gl_SubgroupID);
    uint ns = gl_NumSubgroups;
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

    int total_t = pos + 1;
    int chunk = (total_t + num_splits - 1) / num_splits;
    int t_start = sp * chunk;
    int t_end = min(total_t, t_start + chunk);

    float q_val = (tid < head_dim) ? q[h * head_dim + tid] : 0.0;
    float m = -3.402823e38;
    float l = 0.0;
    float acc = 0.0;

    int ping = 0;
    for(int t = t_start; t < t_end; t += 4){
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
            sh_dot[ping][sg][0] = p0;
            sh_dot[ping][sg][1] = p1;
            sh_dot[ping][sg][2] = p2;
            sh_dot[ping][sg][3] = p3;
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

    if(num_splits == 1){
        if(tid < head_dim){
            float z = (l > 0.0) ? (acc / l) : 0.0;
            float gate = 1.0 / (1.0 + exp(-qf[h * head_dim * 2 + head_dim + tid]));
            outv[h * head_dim + tid] = z * gate;
        }
    }else{
        int pbase = (h * num_splits + sp) * (head_dim + 2);
        if(tid < head_dim) partial[pbase + tid] = acc;
        if(tid == 0){
            partial[pbase + head_dim]     = m;
            partial[pbase + head_dim + 1] = l;
        }
    }
})";

// FlashDecoding Split-KV Attention (Pass 2, used when num_splits > 1):
// Grid = (heads, 1, 1), local_size_x = 256. Zero barriers.
static const char* glsl_full_attention_reduce = R"(
#version 450
layout(local_size_x=256) in;
layout(set=0,binding=0) writeonly buffer O { float outv[]; };
layout(set=0,binding=1) readonly buffer P { float partial[]; };
layout(set=0,binding=2) readonly buffer QF { float qf[]; };
layout(push_constant) uniform PC { int head_dim; int num_splits; int unused0; int unused1; };
void main(){
    int h = int(gl_WorkGroupID.x);
    int tid = int(gl_LocalInvocationID.x);
    if(tid >= head_dim) return;
    int stride = head_dim + 2;
    int hbase = h * num_splits * stride;

    float m_max = -3.402823e38;
    for(int sp = 0; sp < num_splits; ++sp){
        int b = hbase + sp * stride;
        if(partial[b + head_dim + 1] > 0.0) m_max = max(m_max, partial[b + head_dim]);
    }
    float l_sum = 0.0, acc_sum = 0.0;
    for(int sp = 0; sp < num_splits; ++sp){
        int b = hbase + sp * stride;
        float l_sp = partial[b + head_dim + 1];
        if(l_sp > 0.0){
            float w = exp(partial[b + head_dim] - m_max);
            l_sum   += l_sp * w;
            acc_sum += partial[b + tid] * w;
        }
    }
    float z = (l_sum > 0.0) ? (acc_sum / l_sum) : 0.0;
    float gate = 1.0 / (1.0 + exp(-qf[h * head_dim * 2 + head_dim + tid]));
    outv[h * head_dim + tid] = z * gate;
})";

static const char* glsl_gdn_conv = R"(
#version 450
layout(local_size_x=256) in;
layout(set=0,binding=0) buffer QKV { float qkv[]; };
layout(set=0,binding=1) buffer H { float hist[]; };
layout(set=0,binding=2) readonly buffer W { float cw[]; };
layout(push_constant) uniform PC { int slot; int channels; int unused0; int unused1; };
void main(){
    int c=int(gl_GlobalInvocationID.x);
    if(c>=channels)return;
    int b=slot*3*channels+c;
    float h0=hist[b], h1=hist[b+channels], h2=hist[b+2*channels], x=qkv[c];
    float z=h0*cw[c*4]+h1*cw[c*4+1]+h2*cw[c*4+2]+x*cw[c*4+3];
    hist[b]=h1; hist[b+channels]=h2; hist[b+2*channels]=x;
    qkv[c]=z/(1.0+exp(-z));
})";

static const char* glsl_gdn_qk_norm = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=128) in;
layout(set=0,binding=0) buffer A { float qkv[]; };
layout(push_constant) uniform PC { int heads; int dim; int k_offset; int unused; };
shared float sq[8], sk[8];
void main(){
    int h=int(gl_WorkGroupID.x), i=int(gl_LocalInvocationID.x);
    if(h>=heads) return;
    float q = qkv[h*dim + i];
    float k = qkv[k_offset + h*dim + i];
    float q2 = subgroupAdd(q*q);
    float k2 = subgroupAdd(k*k);
    if(subgroupElect()){ sq[gl_SubgroupID]=q2; sk[gl_SubgroupID]=k2; }
    barrier();
    if(i==0){
        float tq=0.0, tk=0.0;
        for(uint s=0; s<gl_NumSubgroups; ++s){ tq+=sq[s]; tk+=sk[s]; }
        sq[0] = inversesqrt(tq + 1e-6);
        sk[0] = inversesqrt(tk + 1e-6);
    }
    barrier();
    qkv[h*dim + i]            = q * sq[0];
    qkv[k_offset + h*dim + i] = k * sk[0];
})";

static const char* glsl_gdn_params = R"(
#version 450
layout(local_size_x=32) in;
layout(set=0,binding=0) buffer A { float alpha[]; };
layout(set=0,binding=1) buffer B { float beta[]; };
layout(set=0,binding=2) readonly buffer SA { float av[]; };
layout(set=0,binding=3) readonly buffer DT { float dt[]; };
layout(push_constant) uniform PC { int count; int unused0; int unused1; int unused2; };
void main(){
    int i=int(gl_GlobalInvocationID.x);
    if(i<count){
        float z=alpha[i]+dt[i];
        float sp=max(z,0.0)+log(1.0+exp(-abs(z)));
        alpha[i]=exp(sp*av[i]);
        beta[i]=1.0/(1.0+exp(-beta[i]));
    }
})";

// Fixed & vec4-vectorized tiled GDN state update (local 256, grid heads*4 = 128).
// 1x 128-bit read + 1x 128-bit write of the fp32 state; second state pass
// eliminated algebraically; qb0..3 kept in registers for Phase C.
static const char* glsl_gdn_update = R"(
#version 450
layout(local_size_x=256) in;
layout(set=0,binding=0) writeonly buffer O { float core[]; };
layout(set=0,binding=1) readonly buffer QKV { vec4 qkv4[]; };
layout(set=0,binding=2) readonly buffer A { float decay[]; };
layout(set=0,binding=3) readonly buffer B { float beta[]; };
layout(set=0,binding=4) buffer ST { vec4 state4[]; };
layout(push_constant) uniform PC { int slot; int heads; int dim; int q_heads; };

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
    int col_l = t >> 3;           // 0..31 column in workgroup
    int chunk = t & 7;            // 0..7 chunk of 16 rows (4 vec4s)
    int col   = part * 32 + col_l;
    int qh    = (heads == q_heads) ? h : (h % q_heads);
    int d4    = dim >> 2;         // 32 vec4s for dim=128
    int r4    = chunk * 4;
    int sb4   = ((slot * heads + h) * dim + col) * d4 + r4;
    int qa_b4 = qh * d4 + r4;
    int qb_b4 = 512 + qh * d4 + r4;   // 2048 floats / 4 = 512
    float d   = decay[h];
    float bt  = beta[h];

    vec4 s0 = state4[sb4 + 0];
    vec4 s1 = state4[sb4 + 1];
    vec4 s2 = state4[sb4 + 2];
    vec4 s3 = state4[sb4 + 3];

    vec4 qa0 = qkv4[qa_b4 + 0];
    vec4 qa1 = qkv4[qa_b4 + 1];
    vec4 qa2 = qkv4[qa_b4 + 2];
    vec4 qa3 = qkv4[qa_b4 + 3];

    vec4 qb0 = qkv4[qb_b4 + 0];
    vec4 qb1 = qkv4[qb_b4 + 1];
    vec4 qb2 = qkv4[qb_b4 + 2];
    vec4 qb3 = qkv4[qb_b4 + 3];

    sh_kv[t] = dot(s0, qb0) + dot(s1, qb1) + dot(s2, qb2) + dot(s3, qb3);
    sh_za[t] = dot(s0, qa0) + dot(s1, qa1) + dot(s2, qa2) + dot(s3, qa3);
    if(col_l == 0){
        sh_pd[chunk] = dot(qa0, qb0) + dot(qa1, qb1) + dot(qa2, qb2) + dot(qa3, qb3);
    }
    barrier();

    if(t < 32){
        int b8 = t * 8;
        float kv_c = sh_kv[b8+0] + sh_kv[b8+1] + sh_kv[b8+2] + sh_kv[b8+3]
                   + sh_kv[b8+4] + sh_kv[b8+5] + sh_kv[b8+6] + sh_kv[b8+7];
        float za_c = sh_za[b8+0] + sh_za[b8+1] + sh_za[b8+2] + sh_za[b8+3]
                   + sh_za[b8+4] + sh_za[b8+5] + sh_za[b8+6] + sh_za[b8+7];
        float qdot = sh_pd[0] + sh_pd[1] + sh_pd[2] + sh_pd[3]
                   + sh_pd[4] + sh_pd[5] + sh_pd[6] + sh_pd[7];
        int cidx = 4096 + h * dim + (part * 32 + t);
        float x_col = qkv4[cidx >> 2][cidx & 3];
        float dl = (x_col - d * kv_c) * bt;
        float z  = d * za_c + dl * qdot;
        core[h * dim + part * 32 + t] = z * inversesqrt(float(dim));
        sh_delta[t] = dl;
    }
    barrier();

    vec4 vd  = vec4(d);
    vec4 vdl = vec4(sh_delta[col_l]);
    state4[sb4 + 0] = vd * s0 + qb0 * vdl;
    state4[sb4 + 1] = vd * s1 + qb1 * vdl;
    state4[sb4 + 2] = vd * s2 + qb2 * vdl;
    state4[sb4 + 3] = vd * s3 + qb3 * vdl;
}
)";

static const char* glsl_gdn_norm_gate = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=128) in;
layout(set=0,binding=0) writeonly buffer O { float outv[]; };
layout(set=0,binding=1) readonly buffer C { float core[]; };
layout(set=0,binding=2) readonly buffer Z { float gate[]; };
layout(set=0,binding=3) readonly buffer N { float normw[]; };
layout(push_constant) uniform PC { int heads; int dim; int act; int unused1; };
shared float s[8];
void main(){
    int h=int(gl_WorkGroupID.x), i=int(gl_LocalInvocationID.x);
    if(h>=heads) return;
    float v = core[h*dim + i];
    float ss = subgroupAdd(v*v);
    if(subgroupElect()) s[gl_SubgroupID] = ss;
    barrier();
    if(i==0){
        float tot=0.0;
        for(uint k=0; k<gl_NumSubgroups; ++k) tot+=s[k];
        s[0] = inversesqrt(tot / float(dim) + 1e-6);
    }
    barrier();
    float z = gate[h*dim + i];
    float si = (act != 0) ? (1.0 / (1.0 + exp(-z))) : (z / (1.0 + exp(-z)));
    outv[h*dim + i] = v * s[0] * normw[i] * si;
})";

// Fixed Top-K tournament shader: excludes prior winners on each round and
// register-caches all 256 logits (4 per thread) for a single global memory pass.
static const char* glsl_top8 = R"(
#version 450
layout(local_size_x=64) in;
layout(set=0,binding=0) readonly buffer L { float logits[]; };
layout(set=0,binding=1) writeonly buffer I { int ids[]; };
layout(set=0,binding=2) writeonly buffer W { float weights[]; };
layout(set=0,binding=3) writeonly buffer IR { int ids_real[]; };
layout(set=0,binding=4) writeonly buffer WR { float weights_real[]; };
layout(push_constant) uniform PC { int n; int top; int unused0; int unused1; };

const float NEG_INF = -3.402823e38;
shared float rv[64];
shared int   ri[64];
shared float sv[16];
shared int   si[16];

void main(){
    int t = int(gl_LocalInvocationID.x);
    int topc = min(top, 16);
    if(topc <= 0 || n <= 0) return;

    if(n <= 256){
        // Fast register-cached path: load all <=256 logits once into 4 regs/thread.
        float lv[4];
        int   li[4];
        for(int k = 0; k < 4; ++k){
            int idx = t + k * 64;
            lv[k] = (idx < n) ? logits[idx] : NEG_INF;
            li[k] = idx;
        }
        for(int r = 0; r < topc; ++r){
            float bv = NEG_INF; int bi = n;
            for(int k = 0; k < 4; ++k){
                if(lv[k] > bv || (lv[k] == bv && li[k] < bi)){ bv = lv[k]; bi = li[k]; }
            }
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
            for(int k = 0; k < 4; ++k){
                if(li[k] == win) lv[k] = NEG_INF;
            }
            barrier();
        }
    }else{
        for(int r = 0; r < topc; ++r){
            float bv = NEG_INF; int bi = n;
            for(int i = t; i < n; i += 64){
                bool taken = false;
                for(int p = 0; p < r; ++p) if(si[p] == i){ taken = true; break; }
                if(taken) continue;
                float v = logits[i];
                if(v > bv || (v == bv && i < bi)){ bv = v; bi = i; }
            }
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
            if(t == 0){ sv[r] = rv[0]; si[r] = ri[0]; }
            barrier();
        }
    }

    if(t < topc){
        float m = sv[0], sm = 0.0;
        for(int j = 0; j < topc; ++j) sm += exp(sv[j] - m);
        float w = exp(sv[t] - m) / sm;
        ids[t] = si[t]; weights[t] = w;
        ids_real[t] = si[t]; weights_real[t] = w;
    }
}
)";

static const char* glsl_silu_mul = R"(
#version 450
layout(local_size_x=256) in;
layout(set=0,binding=0) buffer G { float gate[]; };
layout(set=0,binding=1) readonly buffer U { float up[]; };
layout(push_constant) uniform PC { int n; int unused0; int unused1; int unused2; };
void main(){int i=int(gl_GlobalInvocationID.x);if(i<n){float v=gate[i];gate[i]=v/(1.0+exp(-v))*up[i];}}
)";

static const char* glsl_gumbel_partial = R"(
#version 450
layout(local_size_x=256) in;
layout(set=0,binding=0) readonly buffer L { float logits[]; };
layout(set=0,binding=1) writeonly buffer C { vec2 cand[]; };
layout(set=0,binding=2) readonly buffer O { int out_token[]; };
layout(push_constant) uniform PC { int n; float temp; uint seed; int noisy; };
shared float s_value[256];
shared int s_index[256];
void main(){
    int g=int(gl_WorkGroupID.x), t=int(gl_LocalInvocationID.x);
    int i=g*256+t;
    float best=-3.402823e38; int bi=0;
    if(i<n){
        int is_noisy = noisy & 1;
        int min_p_q  = (noisy >> 1) & 1023;
        int gi       = i + (noisy >> 11);
        float v=logits[i];
        bool keep = true;
        if(is_noisy!=0){
            if(min_p_q > 0){
                float vmax = intBitsToFloat(out_token[1]);
                float thresh = vmax + max(temp, 1e-8) * log(float(min_p_q) * 0.001);
                if(v < thresh) keep = false;
            }
            if(keep){
                uint h=seed^(uint(gi)*0x9E3779B1u);
                h^=h>>16; h*=0x85EBCA6Bu; h^=h>>13; h*=0xC2B2AE35u; h^=h>>16;
                float rv=min((float(h>>8u)+0.5)*(1.0/16777216.0), 1.0-1e-6);
                float e=(rv<1e-3)?(rv+0.5*rv*rv):-log(1.0-rv);
                v=v/max(temp,1e-8)-log(e);
            }
        }
        if(keep){ best=v; bi=gi; }
    }
    s_value[t]=best; s_index[t]=bi; barrier();
    for(int stride=128;stride>0;stride>>=1){
        if(t<stride&&s_value[t+stride]>s_value[t]){s_value[t]=s_value[t+stride];s_index[t]=s_index[t+stride];}
        barrier();
    }
    if(t==0) cand[g]=vec2(s_value[0],intBitsToFloat(s_index[0]));
})";

static const char* glsl_gumbel_final = R"(
#version 450
layout(local_size_x=256) in;
layout(set=0,binding=0) readonly buffer C { vec2 cand[]; };
layout(set=0,binding=1) writeonly buffer O { int out_token[]; };
layout(push_constant) uniform PC { int groups; int unused0; int unused1; int unused2; };
shared float s_value[256];
shared int s_index[256];
void main(){
    int t=int(gl_LocalInvocationID.x);
    float best=-3.402823e38; int bi=0;
    for(int g=t; g<groups; g+=256){
        if(cand[g].x>best){ best=cand[g].x; bi=floatBitsToInt(cand[g].y); }
    }
    s_value[t]=best; s_index[t]=bi; barrier();
    for(int stride=128;stride>0;stride>>=1){
        if(t<stride&&s_value[t+stride]>s_value[t]){s_value[t]=s_value[t+stride];s_index[t]=s_index[t+stride];}
        barrier();
    }
    if(t==0){ out_token[0]=s_index[0]; out_token[1]=floatBitsToInt(s_value[0]); }
})";

// ----------------------------------------------------------------------------
// Qwen4 Hyper-Connection Shaders

static const char* glsl_hc_norm = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=256) in;
layout(set=0,binding=0) readonly buffer R { float res[]; };
layout(set=0,binding=1) readonly buffer N { float norm[]; };
layout(set=0,binding=2) writeonly buffer O { float xn[]; };
layout(push_constant) uniform PC { int dim; int unused0; int unused1; int unused2; };
shared float red[16];
void main(){
    int s=int(gl_WorkGroupID.x), t=int(gl_LocalInvocationID.x);
    int base=s*dim; float acc=0.0;
    for(int i=t;i<dim;i+=256){ float v=res[base+i]; acc+=v*v; }
    acc=subgroupAdd(acc);
    if(subgroupElect()) red[gl_SubgroupID]=acc;
    barrier();
    if(t==0){
        float tot=0.0;
        for(uint k=0;k<gl_NumSubgroups;++k) tot+=red[k];
        red[0]=inversesqrt(tot/float(dim)+1e-6);
    }
    barrier();
    float inv=red[0];
    for(int i=t;i<dim;i+=256) xn[base+i]=res[base+i]*inv*norm[base+i];
})";

static const char* glsl_hc_lo = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=256) in;
layout(set=0,binding=0) readonly buffer X { float xn[]; };
layout(set=0,binding=1) readonly buffer DI { float di[]; };
layout(set=0,binding=2) writeonly buffer O { float lo[]; };
layout(push_constant) uniform PC { int n_out; int in_dim; int n_lo; float inv_hc; };
shared float red[16];
void main(){
    int j=int(gl_WorkGroupID.x); if(j>=n_out) return;
    int t=int(gl_LocalInvocationID.x);
    int base=j*in_dim; float acc=0.0;
    for(int r=t;r<in_dim;r+=256) acc+=di[base+r]*xn[r];
    acc=subgroupAdd(acc);
    if(subgroupElect()) red[gl_SubgroupID]=acc;
    barrier();
    if(t==0){
        float tot=0.0;
        for(uint k=0;k<gl_NumSubgroups;++k) tot+=red[k];
        float v=tot*inv_hc;
        lo[j]=(j<n_lo)? v/(1.0+exp(-v)) : v;
    }
})";

static const char* glsl_hc_lo16 = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=256) in;
layout(set=0,binding=0) readonly buffer X { float xn[]; };
layout(set=0,binding=1) readonly buffer DI { uint di[]; };
layout(set=0,binding=2) writeonly buffer O { float lo[]; };
layout(push_constant) uniform PC { int n_out; int in_dim; int n_lo; float inv_hc; };
shared float red[16];
void main(){
    int j=int(gl_WorkGroupID.x); if(j>=n_out) return;
    int t=int(gl_LocalInvocationID.x);
    int words=in_dim>>1, base=j*words;
    float acc=0.0;
    for(int r=t;r<words;r+=256) acc+=dot(unpackHalf2x16(di[base+r]),vec2(xn[2*r],xn[2*r+1]));
    acc=subgroupAdd(acc);
    if(subgroupElect()) red[gl_SubgroupID]=acc;
    barrier();
    if(t==0){
        float tot=0.0;
        for(uint k=0;k<gl_NumSubgroups;++k) tot+=red[k];
        float v=tot*inv_hc;
        lo[j]=(j<n_lo)? v/(1.0+exp(-v)) : v;
    }
})";

static const char* glsl_hc_lo_blk4 = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=256) in;
layout(set=0,binding=0) readonly buffer X { float xn[]; };
layout(set=0,binding=1) readonly buffer DI { float dif[]; };
layout(set=0,binding=2) writeonly buffer O { float lo[]; };
layout(push_constant) uniform PC { int n_out; int in_dim; int n_lo; float inv_hc; };
void main(){
    int row0=(int(gl_WorkGroupID.x)*int(gl_NumSubgroups)+int(gl_SubgroupID))*4;
    if(row0>=n_out)return;
    int nr=min(4,n_out-row0);
    int lane=int(gl_SubgroupInvocationID), sz=int(gl_SubgroupSize);
    float v0=0.0,v1=0.0,v2=0.0,v3=0.0;
    if(nr==4){
        int b0=row0*in_dim, b1=b0+in_dim, b2=b1+in_dim, b3=b2+in_dim;
        for(int r=lane;r<in_dim;r+=sz){
            float xv=xn[r];
            v0+=dif[b0+r]*xv; v1+=dif[b1+r]*xv; v2+=dif[b2+r]*xv; v3+=dif[b3+r]*xv;
        }
    }else{
        for(int r=lane;r<in_dim;r+=sz){
            float xv=xn[r];
            if(nr>0)v0+=dif[row0*in_dim+r]*xv;
            if(nr>1)v1+=dif[(row0+1)*in_dim+r]*xv;
            if(nr>2)v2+=dif[(row0+2)*in_dim+r]*xv;
        }
    }
    v0=subgroupAdd(v0);
    if(nr>1)v1=subgroupAdd(v1);
    if(nr>2)v2=subgroupAdd(v2);
    if(nr>3)v3=subgroupAdd(v3);
    if(subgroupElect()){
        float v=v0*inv_hc; lo[row0]=(row0<n_lo)?v/(1.0+exp(-v)):v;
        if(nr>1){v=v1*inv_hc; lo[row0+1]=((row0+1)<n_lo)?v/(1.0+exp(-v)):v;}
        if(nr>2){v=v2*inv_hc; lo[row0+2]=((row0+2)<n_lo)?v/(1.0+exp(-v)):v;}
        if(nr>3){v=v3*inv_hc; lo[row0+3]=((row0+3)<n_lo)?v/(1.0+exp(-v)):v;}
    }
})";

static const char* glsl_hc_lo16_blk4 = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=256) in;
layout(set=0,binding=0) readonly buffer X { float xn[]; };
layout(set=0,binding=1) readonly buffer DI { uint di[]; };
layout(set=0,binding=2) writeonly buffer O { float lo[]; };
layout(push_constant) uniform PC { int n_out; int in_dim; int n_lo; float inv_hc; };
void main(){
    int row0=(int(gl_WorkGroupID.x)*int(gl_NumSubgroups)+int(gl_SubgroupID))*4;
    if(row0>=n_out)return;
    int nr=min(4,n_out-row0);
    int lane=int(gl_SubgroupInvocationID), sz=int(gl_SubgroupSize);
    float v0=0.0,v1=0.0,v2=0.0,v3=0.0;
    if((in_dim&3)==0 && nr==4){
        int words=in_dim>>1, pairs=in_dim>>2;
        int b0=row0*words, b1=b0+words, b2=b1+words, b3=b2+words;
        for(int p=lane;p<pairs;p+=sz){
            int j=p<<1, xi=p<<2;
            vec2 xa=vec2(xn[xi],xn[xi+1]), xb=vec2(xn[xi+2],xn[xi+3]);
            v0+=dot(unpackHalf2x16(di[b0+j]),xa)+dot(unpackHalf2x16(di[b0+j+1]),xb);
            v1+=dot(unpackHalf2x16(di[b1+j]),xa)+dot(unpackHalf2x16(di[b1+j+1]),xb);
            v2+=dot(unpackHalf2x16(di[b2+j]),xa)+dot(unpackHalf2x16(di[b2+j+1]),xb);
            v3+=dot(unpackHalf2x16(di[b3+j]),xa)+dot(unpackHalf2x16(di[b3+j+1]),xb);
        }
    }else if((in_dim&1)==0){
        int words=in_dim>>1;
        for(int j=lane;j<words;j+=sz){
            vec2 xv=vec2(xn[2*j],xn[2*j+1]);
            if(nr>0)v0+=dot(unpackHalf2x16(di[row0*words+j]),xv);
            if(nr>1)v1+=dot(unpackHalf2x16(di[(row0+1)*words+j]),xv);
            if(nr>2)v2+=dot(unpackHalf2x16(di[(row0+2)*words+j]),xv);
            if(nr>3)v3+=dot(unpackHalf2x16(di[(row0+3)*words+j]),xv);
        }
    }
    v0=subgroupAdd(v0);
    if(nr>1)v1=subgroupAdd(v1);
    if(nr>2)v2=subgroupAdd(v2);
    if(nr>3)v3=subgroupAdd(v3);
    if(subgroupElect()){
        float v=v0*inv_hc; lo[row0]=(row0<n_lo)?v/(1.0+exp(-v)):v;
        if(nr>1){v=v1*inv_hc; lo[row0+1]=((row0+1)<n_lo)?v/(1.0+exp(-v)):v;}
        if(nr>2){v=v2*inv_hc; lo[row0+2]=((row0+2)<n_lo)?v/(1.0+exp(-v)):v;}
        if(nr>3){v=v3*inv_hc; lo[row0+3]=((row0+3)<n_lo)?v/(1.0+exp(-v)):v;}
    }
})";

// Row-parallel fused gate+mix: local_size_x=128 gives 4 subgroups on Wave32
// (100% active for hc=4) and 2 subgroups on Wave64 (2 streams/subgroup).
static const char* glsl_hc_gate_mixed_rows = R"(#version 450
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
layout(push_constant) uniform PC { int dim; int n_lo; int has_inject; int hc; };

shared float shv[8];

void main(){
    int ii   = int(gl_WorkGroupID.x);
    if(ii >= dim) return;
    int t    = int(gl_LocalInvocationID.x);
    int sg   = int(gl_SubgroupID), ns = int(gl_NumSubgroups);
    int lane = int(gl_SubgroupInvocationID), sz = int(gl_SubgroupSize);

    for(int r = sg; r < hc; r += ns){
        int base = (r * dim + ii) * n_lo;
        float acc = 0.0;
#if UP_F16
        int words = n_lo >> 1;
        int wbase = base >> 1;
        for(int j = lane; j < words; j += sz){
            acc += dot(unpackHalf2x16(up[wbase + j]), vec2(lo[2*j], lo[2*j + 1]));
        }
#else
        for(int j = lane; j < n_lo; j += sz){
            acc += up[base + j] * lo[j];
        }
#endif
        acc = subgroupAdd(acc);
        if(subgroupElect())
            shv[r] = xn[r * dim + ii] * (1.0 / (1.0 + exp(-acc)));
    }
    barrier();

    if(t == 0){
        float a = 0.0;
        for(int s = 0; s < hc; ++s) a += shv[s];
        mixed[ii] = a / float(hc);
    }
    if(has_inject != 0 && ii == 0 && t < hc){
        float v = lo[n_lo + t];
        wbuf[t] = 2.0 / (1.0 + exp(-v));
    }
}
)";

static const char* glsl_hc_combine_norm = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=256) in;
layout(set=0,binding=0) buffer R { float res[]; };
layout(set=0,binding=1) readonly buffer N { float norm[]; };
layout(set=0,binding=2) writeonly buffer O { float xn[]; };
layout(set=0,binding=3) readonly buffer B { float block[]; };
layout(set=0,binding=4) readonly buffer W { float wbuf[]; };
layout(push_constant) uniform PC { int dim; int unused0; int unused1; int unused2; };
shared float red[16];
void main(){
    int s=int(gl_WorkGroupID.x), t=int(gl_LocalInvocationID.x);
    int base=s*dim; float ws=wbuf[s]; float acc=0.0;
    for(int i=t;i<dim;i+=256){
        float x=res[base+i]+block[i]*ws;
        res[base+i]=x; acc+=x*x;
    }
    acc=subgroupAdd(acc);
    if(subgroupElect()) red[gl_SubgroupID]=acc;
    barrier();
    if(t==0){
        float tot=0.0;
        for(uint k=0;k<gl_NumSubgroups;++k) tot+=red[k];
        red[0]=inversesqrt(tot/float(dim)+1e-6);
    }
    barrier();
    float inv=red[0];
    for(int i=t;i<dim;i+=256) xn[base+i]=res[base+i]*inv*norm[base+i];
})";

static const char* glsl_hc_finish = R"(
#version 450
layout(local_size_x=256) in;
layout(set=0,binding=0) buffer R { float res[]; };
layout(set=0,binding=1) readonly buffer T { float routed[]; };
layout(set=0,binding=2) readonly buffer S { float shv[]; };
layout(set=0,binding=3) readonly buffer G { float sg[]; };
layout(set=0,binding=4) readonly buffer W { float wbuf[]; };
layout(push_constant) uniform PC { int dim; int hc; int mode; int unused1; };
void main(){
    int i=int(gl_GlobalInvocationID.x); if(i>=dim) return;
    float v=routed[i]+shv[i]/(1.0+exp(-sg[0]));
    if(mode!=0){ res[i]+=v; return; }
    for(int s=0;s<hc;s++) res[s*dim+i]+=v*wbuf[s];
})";

// Qwen4 PLE / Engram fused gate + grouped norms + partial residual add:
//   key_n   = rms_norm(key_io) * nk
//   query_n = rms_norm(x_hc)   * nq
//   gate    = sigmoid(sgn(dot(key_n, query_n)/sqrt(dim)) * sqrt(max(|s|, 1e-6)))
//   gated   = val_in * gate
//   x_hc   += gated
//   key_io  = rms_norm(gated) * nc  (in-place output for dilated conv1d)
static const char* glsl_ple_gate_norm = R"(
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
layout(push_constant) uniform PC { int dim; int unused0; int unused1; int unused2; };
shared float red_k[16];
shared float red_q[16];
shared float red_v[16];
void main(){
    int s = int(gl_WorkGroupID.x);
    int t = int(gl_LocalInvocationID.x);
    int base = s * dim;
    float ssk = 0.0, ssq = 0.0, ssv = 0.0;
    for(int i = t; i < dim; i += 256){
        float kv = key_io[base + i];
        float qv = x_hc[base + i];
        float vv = val_in[i];
        ssk += kv * kv;
        ssq += qv * qv;
        ssv += vv * vv;
    }
    ssk = subgroupAdd(ssk);
    ssq = subgroupAdd(ssq);
    ssv = subgroupAdd(ssv);
    if(subgroupElect()){
        red_k[gl_SubgroupID] = ssk;
        red_q[gl_SubgroupID] = ssq;
        red_v[gl_SubgroupID] = ssv;
    }
    barrier();
    if(t == 0){
        float tk = 0.0, tq = 0.0, tv = 0.0;
        for(uint k = 0; k < gl_NumSubgroups; ++k){
            tk += red_k[k]; tq += red_q[k]; tv += red_v[k];
        }
        red_k[0] = inversesqrt(tk / float(dim) + 1e-6);
        red_q[0] = inversesqrt(tq / float(dim) + 1e-6);
        red_v[0] = tv / float(dim);
    }
    barrier();
    float inv_k = red_k[0], inv_q = red_q[0], mean_v2 = red_v[0];
    float dt = 0.0;
    for(int i = t; i < dim; i += 256){
        float kn = key_io[base + i] * inv_k * nk[base + i];
        float qn = x_hc[base + i]   * inv_q * nq[base + i];
        dt += kn * qn;
    }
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
        float gv = val_in[i] * gate;
        x_hc[base + i] += gv;
        key_io[base + i] = gv * inv_g * nc[base + i];
    }
})";

// Qwen4 PLE / Engram dilated causal depthwise conv1d + SiLU + residual add:
//   out[c] = silu(sum_{k=0}^{K-1} w[c*K + k] * x[t - (K-1-k)*dil, c])
//   x_hc[c] += out[c]
static const char* glsl_ple_conv_add = R"(
#version 450
layout(local_size_x=256) in;
layout(set=0,binding=0) buffer R { float x_hc[]; };
layout(set=0,binding=1) readonly buffer X { float normed[]; };
layout(set=0,binding=2) buffer H { float hist[]; };
layout(set=0,binding=3) readonly buffer W { float cw[]; };
layout(push_constant) uniform PC { int slot; int channels; int kern; int dil; };
void main(){
    int c = int(gl_GlobalInvocationID.x);
    if(c >= channels) return;
    int hist_len = (kern - 1) * dil;
    int base = slot * hist_len * channels + c;
    float cur = normed[c];
    float z = 0.0;
    for(int k = 0; k < kern - 1; ++k){
        int pos = hist_len - (kern - 1 - k) * dil;
        z += hist[base + pos * channels] * cw[c * kern + k];
    }
    z += cur * cw[c * kern + (kern - 1)];
    for(int p = 0; p < hist_len - 1; ++p){
        hist[base + p * channels] = hist[base + (p + 1) * channels];
    }
    if(hist_len > 0) hist[base + (hist_len - 1) * channels] = cur;
    x_hc[c] += z / (1.0 + exp(-z));
})";

static const char* glsl_hc_lo8_blk4 = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=128) in;
layout(set=0,binding=0) readonly buffer X { vec4 xn4[]; };
layout(set=0,binding=1) readonly buffer DI { uint di[]; };
layout(set=0,binding=2) writeonly buffer O { float lo[]; };
layout(push_constant) uniform PC { int n_out; int in_dim; int n_lo; float inv_hc; };

void main(){
    int row = int(gl_WorkGroupID.x) * int(gl_NumSubgroups) + int(gl_SubgroupID);
    if(row >= n_out) return;
    int lane = int(gl_SubgroupInvocationID), sz = int(gl_SubgroupSize);
    int nblk = in_dim >> 5;
    int sc_words = in_dim >> 6;
    int row_words = sc_words + (in_dim >> 2);
    int sub = lane & 1;
    int myp = lane >> 1;
    int npb = sz >> 1;
    int rb = row * row_words;
    int qb = rb + sc_words;
    float acc = 0.0;
    for(int b = myp; b < nblk; b += npb){
        vec2 sc2 = unpackHalf2x16(di[rb + (b >> 1)]);
        float d = ((b & 1) != 0) ? sc2.y : sc2.x;
        int j = (b << 3) + (sub << 2);
        int q = qb + j;
        int p0 = int(di[q + 0]);
        int p1 = int(di[q + 1]);
        int p2 = int(di[q + 2]);
        int p3 = int(di[q + 3]);
        float s =
            dot(vec4(bitfieldExtract(p0, 0, 8), bitfieldExtract(p0, 8, 8), bitfieldExtract(p0, 16, 8), bitfieldExtract(p0, 24, 8)), xn4[j + 0]) +
            dot(vec4(bitfieldExtract(p1, 0, 8), bitfieldExtract(p1, 8, 8), bitfieldExtract(p1, 16, 8), bitfieldExtract(p1, 24, 8)), xn4[j + 1]) +
            dot(vec4(bitfieldExtract(p2, 0, 8), bitfieldExtract(p2, 8, 8), bitfieldExtract(p2, 16, 8), bitfieldExtract(p2, 24, 8)), xn4[j + 2]) +
            dot(vec4(bitfieldExtract(p3, 0, 8), bitfieldExtract(p3, 8, 8), bitfieldExtract(p3, 16, 8), bitfieldExtract(p3, 24, 8)), xn4[j + 3]);
        acc += d * s;
    }
    acc = subgroupAdd(acc);
    if(subgroupElect()){
        float v = acc * inv_hc;
        lo[row] = (row < n_lo) ? v / (1.0 + exp(-v)) : v;
    }
})";

static const char* glsl_hc_gm8_rows = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=32) in;
layout(set=0,binding=0) readonly buffer X { float xn[]; };
layout(set=0,binding=1) readonly buffer U { uint up[]; };
layout(set=0,binding=2) readonly buffer L { vec4 lo4[]; };
layout(set=0,binding=3) writeonly buffer O { float mixed[]; };
layout(set=0,binding=4) writeonly buffer W { float wbuf[]; };
layout(push_constant) uniform PC { int dim; int n_lo; int has_inject; int hc; };

float dot8_up(int rb, int sc_words, int sc_idx, bool sc_hi, int j, vec4 l0, vec4 l1){
    vec2 sc2 = unpackHalf2x16(up[rb + sc_idx]);
    float d = sc_hi ? sc2.y : sc2.x;
    int q = rb + sc_words + j;
    int p0 = int(up[q + 0]);
    int p1 = int(up[q + 1]);
    return d * (
        dot(vec4(bitfieldExtract(p0, 0, 8), bitfieldExtract(p0, 8, 8), bitfieldExtract(p0, 16, 8), bitfieldExtract(p0, 24, 8)), l0) +
        dot(vec4(bitfieldExtract(p1, 0, 8), bitfieldExtract(p1, 8, 8), bitfieldExtract(p1, 16, 8), bitfieldExtract(p1, 24, 8)), l1)
    );
}

void main(){
    int ii = int(gl_WorkGroupID.x);
    if(ii >= dim) return;
    int t = int(gl_LocalInvocationID.x);
    if(n_lo == 256 && hc == 4){
        int j = t << 1;
        int b = t >> 2;
        int sc_idx = b >> 1;
        bool sc_hi = (b & 1) != 0;
        vec4 l0 = lo4[j + 0];
        vec4 l1 = lo4[j + 1];
        int stride_r = dim * 68;
        int rb0 = ii * 68;
        int rb1 = rb0 + stride_r;
        int rb2 = rb1 + stride_r;
        int rb3 = rb2 + stride_r;
        float a0 = dot8_up(rb0, 4, sc_idx, sc_hi, j, l0, l1);
        float a1 = dot8_up(rb1, 4, sc_idx, sc_hi, j, l0, l1);
        float a2 = dot8_up(rb2, 4, sc_idx, sc_hi, j, l0, l1);
        float a3 = dot8_up(rb3, 4, sc_idx, sc_hi, j, l0, l1);
        a0 = subgroupAdd(a0);
        a1 = subgroupAdd(a1);
        a2 = subgroupAdd(a2);
        a3 = subgroupAdd(a3);
        if(t == 0){
            float sum = xn[ii]           / (1.0 + exp(-a0))
                      + xn[dim + ii]     / (1.0 + exp(-a1))
                      + xn[2 * dim + ii] / (1.0 + exp(-a2))
                      + xn[3 * dim + ii] / (1.0 + exp(-a3));
            mixed[ii] = sum * 0.25;
        }
    }else{
        int nblk = n_lo >> 5;
        int sc_words = n_lo >> 6;
        int row_words = sc_words + (n_lo >> 2);
        int sub = t & 3;
        int myp = t >> 2;
        float sum = 0.0;
        for(int r = 0; r < hc; ++r){
            int rb = (r * dim + ii) * row_words;
            float acc = 0.0;
            for(int b = myp; b < nblk; b += 8){
                int j = (b << 3) + (sub << 1);
                acc += dot8_up(rb, sc_words, b >> 1, (b & 1) != 0, j, lo4[j], lo4[j + 1]);
            }
            acc = subgroupAdd(acc);
            if(t == 0) sum += xn[r * dim + ii] / (1.0 + exp(-acc));
        }
        if(t == 0) mixed[ii] = sum / float(hc);
    }
    if(has_inject != 0 && ii == 0 && t < hc){
        int idx = n_lo + t;
        float v = lo4[idx >> 2][idx & 3];
        wbuf[t] = 2.0 / (1.0 + exp(-v));
    }
})";



static const char* glsl_gdn_conv_qknorm_64wg = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=128) in;
layout(set=0,binding=0) buffer QKV { float qkv[]; };
layout(set=0,binding=1) buffer H { float hist[]; };
layout(set=0,binding=2) readonly buffer W { float cw[]; };
layout(push_constant) uniform PC { int slot; int channels; int unused0; int unused1; };
shared float red[8];
void main(){
    int wg = int(gl_WorkGroupID.x);
    int i  = int(gl_LocalInvocationID.x);
    int c  = wg * 128 + i;
    if(c >= channels) return;
    int b = slot * 3 * channels + c;
    float h0 = hist[b], h1 = hist[b + channels], h2 = hist[b + 2 * channels], x = qkv[c];
    float z = h0 * cw[c*4] + h1 * cw[c*4+1] + h2 * cw[c*4+2] + x * cw[c*4+3];
    hist[b] = h1; hist[b + channels] = h2; hist[b + 2 * channels] = x;
    float y = z / (1.0 + exp(-z));
    if(wg < 32){
        float y2 = subgroupAdd(y * y);
        if(subgroupElect()) red[gl_SubgroupID] = y2;
        barrier();
        if(i == 0){
            float tot = 0.0;
            for(uint s = 0u; s < gl_NumSubgroups; ++s) tot += red[s];
            red[0] = inversesqrt(tot + 1e-6);
        }
        barrier();
        y *= red[0];
    }
    qkv[c] = y;
})";



static const char* glsl_hc_finish_norm = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=256) in;
layout(set=0,binding=0) buffer R { float res[]; };
layout(set=0,binding=1) readonly buffer T { float routed[]; };
layout(set=0,binding=2) readonly buffer S { float shv[]; };
layout(set=0,binding=3) readonly buffer G { float sg[]; };
layout(set=0,binding=4) readonly buffer W { float wbuf[]; };
layout(set=0,binding=5) readonly buffer N { float norm[]; };
layout(set=0,binding=6) writeonly buffer O { float xn[]; };
layout(push_constant) uniform PC { int dim; int hc; int mode; int unused1; };
shared float red[16];
void main(){
    int s = int(gl_WorkGroupID.x), t = int(gl_LocalInvocationID.x);
    int base = s * dim;
    float ws = wbuf[s];
    float gate = 1.0 / (1.0 + exp(-sg[0]));
    float acc = 0.0;
    for(int i = t; i < dim; i += 256){
        float v = routed[i] + shv[i] * gate;
        float x = res[base + i] + v * ws;
        res[base + i] = x;
        acc += x * x;
    }
    acc = subgroupAdd(acc);
    if(subgroupElect()) red[gl_SubgroupID] = acc;
    barrier();
    if(t == 0){
        float tot = 0.0;
        for(uint k = 0u; k < gl_NumSubgroups; ++k) tot += red[k];
        red[0] = inversesqrt(tot / float(dim) + 1e-6);
    }
    barrier();
    float inv = red[0];
    for(int i = t; i < dim; i += 256) xn[base + i] = res[base + i] * inv * norm[base + i];
})";

// Qwen4 MTP input fusion: rmsnorm(emb, enorm) + per-stream rmsnorm(x_hc, hnorm) -> [hc, 2*dim]
static const char* glsl_mtp_eh_cat = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=256) in;
layout(set=0,binding=0) writeonly buffer O  { float eh_cat[]; };
layout(set=0,binding=1) readonly  buffer E  { float emb[]; };
layout(set=0,binding=2) readonly  buffer H  { float x_hc[]; };
layout(set=0,binding=3) readonly  buffer EN { float enorm[]; };
layout(set=0,binding=4) readonly  buffer HN { float hnorm[]; };
layout(push_constant) uniform PC { int dim; int hc; int order; int fusion; };
shared float red_e[16];
shared float red_h[16];
shared float inv_s[8];
void main(){
    int s = int(gl_WorkGroupID.x);
    if(s >= hc) return;
    int t = int(gl_LocalInvocationID.x);
    float sse = 0.0;
    for(int i = t; i < dim; i += 256){ float ev = emb[i]; sse += ev * ev; }
    sse = subgroupAdd(sse);
    if(subgroupElect()) red_e[gl_SubgroupID] = sse;
    barrier();
    if(t == 0){
        float te = 0.0;
        for(uint k = 0u; k < gl_NumSubgroups; ++k) te += red_e[k];
        red_e[0] = inversesqrt(te / float(dim) + 1e-6);
    }
    barrier();
    float inv_e = red_e[0];
    if(fusion == 0 || fusion == 3){
        int hbase = s * dim;
        float ssh = 0.0;
        if(fusion == 0){
            for(int i = t; i < dim; i += 256){ float hv = x_hc[hbase + i]; ssh += hv * hv; }
        }else{
            int tot = hc * dim;
            for(int i = t; i < tot; i += 256){ float hv = x_hc[i]; ssh += hv * hv; }
        }
        ssh = subgroupAdd(ssh);
        if(subgroupElect()) red_h[gl_SubgroupID] = ssh;
        barrier();
        if(t == 0){
            float th = 0.0;
            for(uint k = 0u; k < gl_NumSubgroups; ++k) th += red_h[k];
            float denom = (fusion == 0) ? float(dim) : float(hc * dim);
            red_h[0] = inversesqrt(th / denom + 1e-6);
        }
        barrier();
        float inv_h = red_h[0];
        int obase = s * (2 * dim);
        int off_e = (order == 0) ? obase : (obase + dim);
        int off_h = (order == 0) ? (obase + dim) : obase;
        for(int i = t; i < dim; i += 256){
            eh_cat[off_e + i] = emb[i] * inv_e * enorm[i];
            eh_cat[off_h + i] = x_hc[hbase + i] * inv_h * hnorm[hbase + i];
        }
    }else{
        if(s != 0) return;
        if(fusion == 4){
            float ssh = 0.0;
            int tot = hc * dim;
            for(int i = t; i < tot; i += 256){ float hv = x_hc[i]; ssh += hv * hv; }
            ssh = subgroupAdd(ssh);
            if(subgroupElect()) red_h[gl_SubgroupID] = ssh;
            barrier();
            if(t == 0){
                float th = 0.0;
                for(uint k = 0u; k < gl_NumSubgroups; ++k) th += red_h[k];
                float ih = inversesqrt(th / float(tot) + 1e-6);
                for(int r = 0; r < hc; ++r) inv_s[r] = ih;
            }
            barrier();
        }else{
            for(int r = 0; r < hc; ++r){
                int hb = r * dim;
                float ssh = 0.0;
                for(int i = t; i < dim; i += 256){ float hv = x_hc[hb + i]; ssh += hv * hv; }
                ssh = subgroupAdd(ssh);
                if(subgroupElect()) red_h[gl_SubgroupID] = ssh;
                barrier();
                if(t == 0){
                    float th = 0.0;
                    for(uint k = 0u; k < gl_NumSubgroups; ++k) th += red_h[k];
                    inv_s[r] = inversesqrt(th / float(dim) + 1e-6);
                }
                barrier();
            }
        }
        float scale_h = (fusion == 2) ? 1.0 : (1.0 / float(hc));
        int off_e = (order == 0) ? 0 : dim;
        int off_h = (order == 0) ? dim : 0;
        for(int i = t; i < dim; i += 256){
            eh_cat[off_e + i] = emb[i] * inv_e * enorm[i];
            float hs = 0.0;
            for(int r = 0; r < hc; ++r) hs += x_hc[r * dim + i] * inv_s[r] * hnorm[r * dim + i];
            eh_cat[off_h + i] = hs * scale_h;
        }
    }
})";

