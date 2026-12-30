// Goose-Torch GPU: AnTT-Verified Karpathy nanoGPT on RTX 5080 (Vulkan SPIR-V).
//
// Complete character-level Pre-LN Transformer Language Model trained end-to-end on
// Karpathy's Tiny Shakespeare dataset (1.11M chars, V=65) directly on the RTX 5080.
// Built on top of `examples/goose_torch/` (`gpu/torch_verified_glsl.goose` emitted
// by `goose-antt emit-gpu` from AnTT-verified kernels):
//   - gt_rmsnorm_denom : pole-free RMSNorm denominator
//   - gt_causal_mask   : exact zero future-token leakage in self-attention
//   - gt_softmax_shift : overflow-free max-shifted softmax
//   - gt_gelu_approx   : SFU-free smooth GELU activation
//   - gt_cross_entropy : non-negative cross-entropy loss
//   - gt_adamw_step    : bounded AdamW weight update

import std;
import os;
import math;
import vk_compute;
import torch_verified_glsl;

// 0. GPU-side step counter + AdamW bias-correction + Tiny Shakespeare batch sampler
let SHADER_STEP_TICK = embed_shader("comp", """
#version 450
layout(local_size_x = 1) in;
layout(set = 1, binding = 0) buffer StateBuf { uint state[]; }; // [step, n_max, 0, 0]
layout(set = 1, binding = 1) buffer BcBuf    { float bc[]; };   // [inv_bc1, inv_bc2, 0, 0]
void main() {
    uint s = state[0] + 1u;
    state[0] = s;
    float fs = float(s);
    bc[0] = 1.0 / (1.0 - pow(0.9, fs));
    bc[1] = 1.0 / (1.0 - pow(0.999, fs));
}
""");

let SHADER_SAMPLE_BATCH = embed_shader("comp", """
#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer DataBuf  { uint data[]; };
layout(set = 0, binding = 1) readonly buffer StateBuf { uint state[]; }; // [step, n_max, B, T]
layout(set = 1, binding = 0) buffer TokBuf            { uint tok[]; };
layout(set = 1, binding = 1) buffer TgtBuf            { uint tgt[]; };
void main() {
    uint bt = gl_GlobalInvocationID.x;
    uint B = state[2], T = state[3];
    if (bt >= B * T) return;
    uint b = bt / T;
    uint t = bt - b * T;
    uint x = (state[0] * 747796405u + b * 2891336453u + 277803737u);
    x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    x = (x >> 22u) ^ x;
    uint pos = x % state[1];
    tok[bt] = data[pos + t];
    tgt[bt] = data[pos + t + 1u];
}
""");

// 1. vec4 Token + Positional Embedding Forward: X[b, t, c4] = wte[tok[b, t], c4] + wpe[t, c4]
let SHADER_EMB_FWD = embed_shader("comp", """
#version 450
layout(local_size_x = 128) in;
layout(set = 0, binding = 0) readonly buffer TokBuf { uint tok[]; };
layout(set = 0, binding = 1) readonly buffer WteBuf { vec4 wte[]; };
layout(set = 0, binding = 2) readonly buffer WpeBuf { vec4 wpe[]; };
layout(set = 0, binding = 3) readonly buffer CfgBuf { uint cfg[]; }; // [B, T, C]
layout(set = 1, binding = 0) buffer OutBuf          { vec4 X[]; };
void main() {
    uint B = cfg[0], T = cfg[1], C4 = cfg[2] >> 2u;
    uint idx = gl_GlobalInvocationID.x;
    if (idx >= B * T * C4) return;
    uint c4 = idx % C4;
    uint bt = idx / C4;
    uint t = bt % T;
    uint v = tok[bt];
    X[idx] = wte[v * C4 + c4] + wpe[t * C4 + c4];
}
""");

// 2. Split-BT=8 Parallel vec4 Embedding Backward (65x8 = 520 WGs, 64 iters/thread!)
let SHADER_EMB_BWD_WTE = embed_shader("comp", """
#version 450
layout(local_size_x = 32, local_size_y = 8) in;
layout(set = 0, binding = 0) readonly buffer TokBuf { uint tok[]; };
layout(set = 0, binding = 1) readonly buffer DXBuf  { vec4 dX[]; };
layout(set = 0, binding = 2) readonly buffer CfgBuf { uint cfg[]; }; // [BT, V, C]
layout(set = 1, binding = 0) buffer PartBuf         { vec4 Part[]; }; // [8, V, C/4]
shared vec4 sSum[256]; // 8 x 32
void main() {
    uint BT = cfg[0], V = cfg[1], C4 = cfg[2] >> 2u;
    uint v = gl_WorkGroupID.x;
    uint sz = gl_WorkGroupID.y;
    uint lx = gl_LocalInvocationID.x;
    uint ly = gl_LocalInvocationID.y;
    uint chunk = BT >> 3u;
    uint b0 = sz * chunk;
    uint b1 = b0 + chunk;
    vec4 acc = vec4(0.0);
    if (v < V && lx < C4) {
        for (uint bt = b0 + ly; bt < b1; bt += 8u) {
            if (tok[bt] == v) acc += dX[bt * C4 + lx];
        }
    }
    sSum[ly * 32u + lx] = acc;
    barrier();
    if (ly < 4u) sSum[ly * 32u + lx] += sSum[(ly + 4u) * 32u + lx];
    barrier();
    if (ly < 2u) sSum[ly * 32u + lx] += sSum[(ly + 2u) * 32u + lx];
    barrier();
    if (ly == 0u && v < V && lx < C4) Part[sz * (V * C4) + v * C4 + lx] = sSum[lx] + sSum[32u + lx];
}
""");

let SHADER_WTE_REDUCE = embed_shader("comp", """
#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer PartBuf { vec4 Part[]; };
layout(set = 0, binding = 1) readonly buffer CfgBuf  { uint cfg[]; }; // [BT, V, C]
layout(set = 1, binding = 0) buffer DWteBuf          { vec4 dwte[]; };
void main() {
    uint VC4 = cfg[1] * (cfg[2] >> 2u);
    uint i = gl_GlobalInvocationID.x;
    if (i >= VC4) return;
    vec4 s = Part[i] + Part[VC4 + i] + Part[2u * VC4 + i] + Part[3u * VC4 + i]
           + Part[4u * VC4 + i] + Part[5u * VC4 + i] + Part[6u * VC4 + i] + Part[7u * VC4 + i];
    dwte[i] = s;
}
""");

let SHADER_EMB_BWD_WPE = embed_shader("comp", """
#version 450
layout(local_size_x = 16, local_size_y = 16) in;
layout(set = 0, binding = 0) readonly buffer DXBuf  { float dX[]; };
layout(set = 0, binding = 1) readonly buffer CfgBuf { uint cfg[]; }; // [B, T, C]
layout(set = 1, binding = 0) buffer DWpeBuf         { float dwpe[]; };
shared float sSum[256];
void main() {
    uint B = cfg[0], T = cfg[1], C = cfg[2];
    uint t = gl_WorkGroupID.y;
    uint c = gl_WorkGroupID.x * 16u + gl_LocalInvocationID.x;
    uint ly = gl_LocalInvocationID.y;
    uint lx = gl_LocalInvocationID.x;
    float acc = 0.0;
    if (t < T && c < C) {
        for (uint b = ly; b < B; b += 16u) acc += dX[(b * T + t) * C + c];
    }
    sSum[ly * 16u + lx] = acc;
    barrier();
    for (uint s = 8u; s > 0u; s >>= 1u) {
        if (ly < s) sSum[ly * 16u + lx] += sSum[(ly + s) * 16u + lx];
        barrier();
    }
    if (ly == 0u && t < T && c < C) dwpe[t * C + c] = sSum[lx];
}
""");

// 3. vec4 1-Warp-Per-Row RMSNorm Forward (32 threads = 128 channels, AnTT gt_rmsnorm_denom)
let SHADER_RMSNORM_FWD = embed_shader("comp", """
#version 450
layout(local_size_x = 32) in;
layout(set = 0, binding = 0) readonly buffer XBuf   { vec4 X[]; };
layout(set = 0, binding = 1) readonly buffer GBuf   { vec4 G[]; };
layout(set = 0, binding = 2) readonly buffer CfgBuf { uint cfg[]; }; // [M=BT, C=128]
layout(set = 1, binding = 0) buffer YBuf            { vec4 Y[]; };
layout(set = 1, binding = 1) buffer RstdBuf         { float Rstd[]; };
""", VERIFIED_GLSL, """
shared float sRed[32];
void main() {
    uint M = cfg[0], C = cfg[1];
    uint C4 = C >> 2u;
    uint row = gl_WorkGroupID.x;
    uint c4 = gl_LocalInvocationID.x;
    if (row >= M || c4 >= C4) return;
    vec4 x = X[row * C4 + c4];
    sRed[c4] = dot(x, x);
    barrier();
    for (uint s = 16u; s > 0u; s >>= 1u) {
        if (c4 < s) sRed[c4] += sRed[c4 + s];
        barrier();
    }
    float rstd = inversesqrt(gt_rmsnorm_denom(sRed[0] / float(C), 0.000244140625));
    if (c4 == 0u) Rstd[row] = rstd;
    Y[row * C4 + c4] = (x * rstd) * G[c4];
}
""");

// 4. vec4 1-Warp-Per-Row RMSNorm Backward dX (32 threads = 128 channels)
let SHADER_RMSNORM_BWD_DX = embed_shader("comp", """
#version 450
layout(local_size_x = 32) in;
layout(set = 0, binding = 0) readonly buffer XBuf    { vec4 X[]; };
layout(set = 0, binding = 1) readonly buffer GBuf    { vec4 G[]; };
layout(set = 0, binding = 2) readonly buffer RstdBuf { float Rstd[]; };
layout(set = 0, binding = 3) readonly buffer DYBuf   { vec4 dY[]; };
layout(set = 0, binding = 4) readonly buffer CfgBuf  { uint cfg[]; }; // [M, C=128, add_to_dx]
layout(set = 1, binding = 0) buffer DXBuf            { vec4 dX[]; };
shared float sDot[32];
void main() {
    uint M = cfg[0], C = cfg[1], add_dx = cfg[2];
    uint C4 = C >> 2u;
    uint row = gl_WorkGroupID.x;
    uint c4 = gl_LocalInvocationID.x;
    if (row >= M || c4 >= C4) return;
    uint idx = row * C4 + c4;
    vec4 x = X[idx];
    vec4 dy_g = dY[idx] * G[c4];
    sDot[c4] = dot(dy_g, x);
    barrier();
    for (uint s = 16u; s > 0u; s >>= 1u) {
        if (c4 < s) sDot[c4] += sDot[c4 + s];
        barrier();
    }
    float rstd = Rstd[row];
    float scale = sDot[0] * (rstd * rstd / float(C));
    vec4 gx = rstd * (dy_g - x * scale);
    if (add_dx != 0u) dX[idx] += gx;
    else dX[idx] = gx;
}
""");

// Coalesced Split-M=16 RMSNorm Backward dG (32x8 WG, 100% coalesced along C!)
let SHADER_RMSNORM_BWD_DG = embed_shader("comp", """
#version 450
layout(local_size_x = 32, local_size_y = 8) in;
layout(set = 0, binding = 0) readonly buffer XBuf    { float X[]; };
layout(set = 0, binding = 1) readonly buffer RstdBuf { float Rstd[]; };
layout(set = 0, binding = 2) readonly buffer DYBuf   { float dY[]; };
layout(set = 0, binding = 3) readonly buffer CfgBuf  { uint cfg[]; }; // [M, C]
layout(set = 1, binding = 0) buffer PartBuf          { float Part[]; }; // [16, C]
shared float sSum[256]; // 8 x 32
void main() {
    uint M = cfg[0], C = cfg[1];
    uint lx = gl_LocalInvocationID.x;
    uint ly = gl_LocalInvocationID.y;
    uint c = gl_WorkGroupID.x * 32u + lx;
    uint sz = gl_WorkGroupID.y;
    uint chunk = M >> 4u;
    uint r0 = sz * chunk;
    uint r1 = r0 + chunk;
    float acc = 0.0;
    if (c < C) {
        for (uint row = r0 + ly; row < r1; row += 8u) {
            acc += dY[row * C + c] * X[row * C + c] * Rstd[row];
        }
    }
    sSum[ly * 32u + lx] = acc;
    barrier();
    if (ly < 4u) sSum[ly * 32u + lx] += sSum[(ly + 4u) * 32u + lx];
    barrier();
    if (ly < 2u) sSum[ly * 32u + lx] += sSum[(ly + 2u) * 32u + lx];
    barrier();
    if (ly == 0u && c < C) Part[sz * C + c] = sSum[lx] + sSum[32u + lx];
}
""");

// 5a. vec4 32x64 K_TILE=32 (16x8 WG, 128-bit LDG/LDS/STG, optimal SM wave utilization) GEMM Forward
let SHADER_GEMM_FWD_V4 = embed_shader("comp", """
#version 450
layout(local_size_x = 16, local_size_y = 8) in;
layout(set = 0, binding = 0) readonly buffer XBuf   { vec4 X[]; };
layout(set = 0, binding = 1) readonly buffer WBuf   { vec4 W[]; };
layout(set = 0, binding = 2) readonly buffer CfgBuf { uint cfg[]; }; // [M, K, N]
layout(set = 1, binding = 0) buffer YBuf            { vec4 Y[]; };
shared vec4 sA[256]; // 32 x 8
shared vec4 sB[512]; // 32 x 16
void main() {
    uint K = cfg[1], N = cfg[2];
    uint K4 = K >> 2u, N4 = N >> 2u;
    uint bm = gl_WorkGroupID.y * 32u;
    uint bn4 = gl_WorkGroupID.x * 16u;
    uint ly = gl_LocalInvocationID.y;
    uint lx = gl_LocalInvocationID.x;
    uint tid = ly * 16u + lx;
    uint a_row = tid >> 3u;
    uint a_col4 = tid & 7u;

    vec4 c0 = vec4(0.0), c1 = vec4(0.0), c2 = vec4(0.0), c3 = vec4(0.0);
    for (uint tk4 = 0u; tk4 < K4; tk4 += 8u) {
        sA[tid]        = X[(bm + a_row) * K4 + tk4 + a_col4];
        sA[tid + 128u] = X[(bm + a_row + 16u) * K4 + tk4 + a_col4];
        uint tk = tk4 << 2u;
        sB[ly * 16u + lx]         = W[(tk + ly) * N4 + bn4 + lx];
        sB[(ly + 8u) * 16u + lx]  = W[(tk + ly + 8u) * N4 + bn4 + lx];
        sB[(ly + 16u) * 16u + lx] = W[(tk + ly + 16u) * N4 + bn4 + lx];
        sB[(ly + 24u) * 16u + lx] = W[(tk + ly + 24u) * N4 + bn4 + lx];
        barrier();
        for (uint k4 = 0u; k4 < 8u; k4++) {
            vec4 a0 = sA[ly * 8u + k4];
            vec4 a1 = sA[(ly + 8u) * 8u + k4];
            vec4 a2 = sA[(ly + 16u) * 8u + k4];
            vec4 a3 = sA[(ly + 24u) * 8u + k4];
            uint kb = (k4 << 6u) + lx;
            vec4 b0 = sB[kb], b1 = sB[kb + 16u], b2 = sB[kb + 32u], b3 = sB[kb + 48u];
            c0 += a0.x * b0 + a0.y * b1 + a0.z * b2 + a0.w * b3;
            c1 += a1.x * b0 + a1.y * b1 + a1.z * b2 + a1.w * b3;
            c2 += a2.x * b0 + a2.y * b1 + a2.z * b2 + a2.w * b3;
            c3 += a3.x * b0 + a3.y * b1 + a3.z * b2 + a3.w * b3;
        }
        barrier();
    }
    uint col4 = bn4 + lx;
    Y[(bm + ly) * N4 + col4]       = c0; Y[(bm + ly + 8u) * N4 + col4]  = c1;
    Y[(bm + ly + 16u) * N4 + col4] = c2; Y[(bm + ly + 24u) * N4 + col4] = c3;
}
""");

// 5b. Fused vec4 32x64 K_TILE=32 GEMM + Residual Add: Y = Res + X @ W
let SHADER_GEMM_FWD_ADD = embed_shader("comp", """
#version 450
layout(local_size_x = 16, local_size_y = 8) in;
layout(set = 0, binding = 0) readonly buffer XBuf   { vec4 X[]; };
layout(set = 0, binding = 1) readonly buffer WBuf   { vec4 W[]; };
layout(set = 0, binding = 2) readonly buffer ResBuf { vec4 Res[]; };
layout(set = 0, binding = 3) readonly buffer CfgBuf { uint cfg[]; }; // [M, K, N]
layout(set = 1, binding = 0) buffer YBuf            { vec4 Y[]; };
shared vec4 sA[256]; // 32 x 8
shared vec4 sB[512]; // 32 x 16
void main() {
    uint K = cfg[1], N = cfg[2];
    uint K4 = K >> 2u, N4 = N >> 2u;
    uint bm = gl_WorkGroupID.y * 32u;
    uint bn4 = gl_WorkGroupID.x * 16u;
    uint ly = gl_LocalInvocationID.y;
    uint lx = gl_LocalInvocationID.x;
    uint tid = ly * 16u + lx;
    uint a_row = tid >> 3u;
    uint a_col4 = tid & 7u;

    vec4 c0 = vec4(0.0), c1 = vec4(0.0), c2 = vec4(0.0), c3 = vec4(0.0);
    for (uint tk4 = 0u; tk4 < K4; tk4 += 8u) {
        sA[tid]        = X[(bm + a_row) * K4 + tk4 + a_col4];
        sA[tid + 128u] = X[(bm + a_row + 16u) * K4 + tk4 + a_col4];
        uint tk = tk4 << 2u;
        sB[ly * 16u + lx]         = W[(tk + ly) * N4 + bn4 + lx];
        sB[(ly + 8u) * 16u + lx]  = W[(tk + ly + 8u) * N4 + bn4 + lx];
        sB[(ly + 16u) * 16u + lx] = W[(tk + ly + 16u) * N4 + bn4 + lx];
        sB[(ly + 24u) * 16u + lx] = W[(tk + ly + 24u) * N4 + bn4 + lx];
        barrier();
        for (uint k4 = 0u; k4 < 8u; k4++) {
            vec4 a0 = sA[ly * 8u + k4];
            vec4 a1 = sA[(ly + 8u) * 8u + k4];
            vec4 a2 = sA[(ly + 16u) * 8u + k4];
            vec4 a3 = sA[(ly + 24u) * 8u + k4];
            uint kb = (k4 << 6u) + lx;
            vec4 b0 = sB[kb], b1 = sB[kb + 16u], b2 = sB[kb + 32u], b3 = sB[kb + 48u];
            c0 += a0.x * b0 + a0.y * b1 + a0.z * b2 + a0.w * b3;
            c1 += a1.x * b0 + a1.y * b1 + a1.z * b2 + a1.w * b3;
            c2 += a2.x * b0 + a2.y * b1 + a2.z * b2 + a2.w * b3;
            c3 += a3.x * b0 + a3.y * b1 + a3.z * b2 + a3.w * b3;
        }
        barrier();
    }
    uint col4 = bn4 + lx;
    uint i0 = (bm + ly) * N4 + col4,       i1 = (bm + ly + 8u) * N4 + col4;
    uint i2 = (bm + ly + 16u) * N4 + col4, i3 = (bm + ly + 24u) * N4 + col4;
    Y[i0] = Res[i0] + c0; Y[i1] = Res[i1] + c1; Y[i2] = Res[i2] + c2; Y[i3] = Res[i3] + c3;
}
""");

// 5c. Fused vec4 32x64 K_TILE=32 GEMM + AnTT gt_gelu_approx: Pre = X @ W, Y = gt_gelu_approx(Pre)
let SHADER_GEMM_FWD_GELU = embed_shader("comp", """
#version 450
layout(local_size_x = 16, local_size_y = 8) in;
layout(set = 0, binding = 0) readonly buffer XBuf   { vec4 X[]; };
layout(set = 0, binding = 1) readonly buffer WBuf   { vec4 W[]; };
layout(set = 0, binding = 2) readonly buffer CfgBuf { uint cfg[]; }; // [M, K, N]
layout(set = 1, binding = 0) buffer PreBuf          { vec4 Pre[]; };
layout(set = 1, binding = 1) buffer YBuf            { vec4 Y[]; };
""", VERIFIED_GLSL, """
shared vec4 sA[256]; // 32 x 8
shared vec4 sB[512]; // 32 x 16
vec4 gelu4(vec4 v) {
    return vec4(gt_gelu_approx(v.x), gt_gelu_approx(v.y), gt_gelu_approx(v.z), gt_gelu_approx(v.w));
}
void main() {
    uint K = cfg[1], N = cfg[2];
    uint K4 = K >> 2u, N4 = N >> 2u;
    uint bm = gl_WorkGroupID.y * 32u;
    uint bn4 = gl_WorkGroupID.x * 16u;
    uint ly = gl_LocalInvocationID.y;
    uint lx = gl_LocalInvocationID.x;
    uint tid = ly * 16u + lx;
    uint a_row = tid >> 3u;
    uint a_col4 = tid & 7u;

    vec4 c0 = vec4(0.0), c1 = vec4(0.0), c2 = vec4(0.0), c3 = vec4(0.0);
    for (uint tk4 = 0u; tk4 < K4; tk4 += 8u) {
        sA[tid]        = X[(bm + a_row) * K4 + tk4 + a_col4];
        sA[tid + 128u] = X[(bm + a_row + 16u) * K4 + tk4 + a_col4];
        uint tk = tk4 << 2u;
        sB[ly * 16u + lx]         = W[(tk + ly) * N4 + bn4 + lx];
        sB[(ly + 8u) * 16u + lx]  = W[(tk + ly + 8u) * N4 + bn4 + lx];
        sB[(ly + 16u) * 16u + lx] = W[(tk + ly + 16u) * N4 + bn4 + lx];
        sB[(ly + 24u) * 16u + lx] = W[(tk + ly + 24u) * N4 + bn4 + lx];
        barrier();
        for (uint k4 = 0u; k4 < 8u; k4++) {
            vec4 a0 = sA[ly * 8u + k4];
            vec4 a1 = sA[(ly + 8u) * 8u + k4];
            vec4 a2 = sA[(ly + 16u) * 8u + k4];
            vec4 a3 = sA[(ly + 24u) * 8u + k4];
            uint kb = (k4 << 6u) + lx;
            vec4 b0 = sB[kb], b1 = sB[kb + 16u], b2 = sB[kb + 32u], b3 = sB[kb + 48u];
            c0 += a0.x * b0 + a0.y * b1 + a0.z * b2 + a0.w * b3;
            c1 += a1.x * b0 + a1.y * b1 + a1.z * b2 + a1.w * b3;
            c2 += a2.x * b0 + a2.y * b1 + a2.z * b2 + a2.w * b3;
            c3 += a3.x * b0 + a3.y * b1 + a3.z * b2 + a3.w * b3;
        }
        barrier();
    }
    uint col4 = bn4 + lx;
    uint i0 = (bm + ly) * N4 + col4,       i1 = (bm + ly + 8u) * N4 + col4;
    uint i2 = (bm + ly + 16u) * N4 + col4, i3 = (bm + ly + 24u) * N4 + col4;
    Pre[i0] = c0; Y[i0] = gelu4(c0); Pre[i1] = c1; Y[i1] = gelu4(c1);
    Pre[i2] = c2; Y[i2] = gelu4(c2); Pre[i3] = c3; Y[i3] = gelu4(c3);
}
""");

// 6a. vec4 32x64 K_TILE=32 GEMM Backward dX[M, K] = dY @ W^T
let SHADER_GEMM_BWD_DX_V4 = embed_shader("comp", """
#version 450
layout(local_size_x = 16, local_size_y = 8) in;
layout(set = 0, binding = 0) readonly buffer DYBuf  { vec4 dY[]; };
layout(set = 0, binding = 1) readonly buffer WBuf   { vec4 W[]; };
layout(set = 0, binding = 2) readonly buffer CfgBuf { uint cfg[]; }; // [M, K, N]
layout(set = 1, binding = 0) buffer DXBuf           { vec4 dX[]; };
shared vec4 sA[256]; // 32 x 8
shared vec4 sB[512]; // 32 x 16
void main() {
    uint K = cfg[1], N = cfg[2];
    uint K4 = K >> 2u, N4 = N >> 2u;
    uint bm = gl_WorkGroupID.y * 32u;
    uint bk = gl_WorkGroupID.x * 64u;
    uint ly = gl_LocalInvocationID.y;
    uint lx = gl_LocalInvocationID.x;
    uint tid = ly * 16u + lx;
    uint row16 = tid >> 3u;
    uint col4 = tid & 7u;

    vec4 c0 = vec4(0.0), c1 = vec4(0.0), c2 = vec4(0.0), c3 = vec4(0.0);
    for (uint tn4 = 0u; tn4 < N4; tn4 += 8u) {
        sA[tid]        = dY[(bm + row16) * N4 + tn4 + col4];
        sA[tid + 128u] = dY[(bm + row16 + 16u) * N4 + tn4 + col4];
        uint kb0 = bk + (row16 << 2u);
        vec4 w0 = W[(kb0)      * N4 + tn4 + col4];
        vec4 w1 = W[(kb0 + 1u) * N4 + tn4 + col4];
        vec4 w2 = W[(kb0 + 2u) * N4 + tn4 + col4];
        vec4 w3 = W[(kb0 + 3u) * N4 + tn4 + col4];
        uint nb = col4 << 2u;
        sB[(nb)      * 16u + row16] = vec4(w0.x, w1.x, w2.x, w3.x);
        sB[(nb + 1u) * 16u + row16] = vec4(w0.y, w1.y, w2.y, w3.y);
        sB[(nb + 2u) * 16u + row16] = vec4(w0.z, w1.z, w2.z, w3.z);
        sB[(nb + 3u) * 16u + row16] = vec4(w0.w, w1.w, w2.w, w3.w);
        barrier();
        for (uint n4 = 0u; n4 < 8u; n4++) {
            vec4 a0 = sA[ly * 8u + n4];
            vec4 a1 = sA[(ly + 8u) * 8u + n4];
            vec4 a2 = sA[(ly + 16u) * 8u + n4];
            vec4 a3 = sA[(ly + 24u) * 8u + n4];
            uint nbase = (n4 << 6u) + lx;
            vec4 b0 = sB[nbase], b1 = sB[nbase + 16u], b2 = sB[nbase + 32u], b3 = sB[nbase + 48u];
            c0 += a0.x * b0 + a0.y * b1 + a0.z * b2 + a0.w * b3;
            c1 += a1.x * b0 + a1.y * b1 + a1.z * b2 + a1.w * b3;
            c2 += a2.x * b0 + a2.y * b1 + a2.z * b2 + a2.w * b3;
            c3 += a3.x * b0 + a3.y * b1 + a3.z * b2 + a3.w * b3;
        }
        barrier();
    }
    uint k4 = (bk >> 2u) + lx;
    dX[(bm + ly) * K4 + k4]       = c0; dX[(bm + ly + 8u) * K4 + k4]  = c1;
    dX[(bm + ly + 16u) * K4 + k4] = c2; dX[(bm + ly + 24u) * K4 + k4] = c3;
}
""");

// 6b. Fused vec4 32x64 GEMM Backward dX + GELU Backward (eliminates pi_gel_b + 2 barriers/step!)
let SHADER_GEMM_BWD_DX_GELU = embed_shader("comp", """
#version 450
layout(local_size_x = 16, local_size_y = 8) in;
layout(set = 0, binding = 0) readonly buffer DYBuf  { vec4 dY[]; };
layout(set = 0, binding = 1) readonly buffer WBuf   { vec4 W[]; };
layout(set = 0, binding = 2) readonly buffer PreBuf { vec4 Pre[]; };
layout(set = 0, binding = 3) readonly buffer CfgBuf { uint cfg[]; }; // [M, K, N]
layout(set = 1, binding = 0) buffer DXBuf           { vec4 dX[]; };
shared vec4 sA[256]; // 32 x 8
shared vec4 sB[512]; // 32 x 16
vec4 gelu_bwd4(vec4 x, vec4 dy) {
    vec4 z = 1.703125 * x;
    vec4 denom = vec4(1.0) + abs(z);
    vec4 sig = vec4(0.5) + (0.5 * z) / denom;
    vec4 dsig = vec4(0.5) / (denom * denom);
    return dy * (sig + z * dsig);
}
void main() {
    uint K = cfg[1], N = cfg[2];
    uint K4 = K >> 2u, N4 = N >> 2u;
    uint bm = gl_WorkGroupID.y * 32u;
    uint bk = gl_WorkGroupID.x * 64u;
    uint ly = gl_LocalInvocationID.y;
    uint lx = gl_LocalInvocationID.x;
    uint tid = ly * 16u + lx;
    uint row16 = tid >> 3u;
    uint col4 = tid & 7u;

    vec4 c0 = vec4(0.0), c1 = vec4(0.0), c2 = vec4(0.0), c3 = vec4(0.0);
    for (uint tn4 = 0u; tn4 < N4; tn4 += 8u) {
        sA[tid]        = dY[(bm + row16) * N4 + tn4 + col4];
        sA[tid + 128u] = dY[(bm + row16 + 16u) * N4 + tn4 + col4];
        uint kb0 = bk + (row16 << 2u);
        vec4 w0 = W[(kb0)      * N4 + tn4 + col4];
        vec4 w1 = W[(kb0 + 1u) * N4 + tn4 + col4];
        vec4 w2 = W[(kb0 + 2u) * N4 + tn4 + col4];
        vec4 w3 = W[(kb0 + 3u) * N4 + tn4 + col4];
        uint nb = col4 << 2u;
        sB[(nb)      * 16u + row16] = vec4(w0.x, w1.x, w2.x, w3.x);
        sB[(nb + 1u) * 16u + row16] = vec4(w0.y, w1.y, w2.y, w3.y);
        sB[(nb + 2u) * 16u + row16] = vec4(w0.z, w1.z, w2.z, w3.z);
        sB[(nb + 3u) * 16u + row16] = vec4(w0.w, w1.w, w2.w, w3.w);
        barrier();
        for (uint n4 = 0u; n4 < 8u; n4++) {
            vec4 a0 = sA[ly * 8u + n4];
            vec4 a1 = sA[(ly + 8u) * 8u + n4];
            vec4 a2 = sA[(ly + 16u) * 8u + n4];
            vec4 a3 = sA[(ly + 24u) * 8u + n4];
            uint nbase = (n4 << 6u) + lx;
            vec4 b0 = sB[nbase], b1 = sB[nbase + 16u], b2 = sB[nbase + 32u], b3 = sB[nbase + 48u];
            c0 += a0.x * b0 + a0.y * b1 + a0.z * b2 + a0.w * b3;
            c1 += a1.x * b0 + a1.y * b1 + a1.z * b2 + a1.w * b3;
            c2 += a2.x * b0 + a2.y * b1 + a2.z * b2 + a2.w * b3;
            c3 += a3.x * b0 + a3.y * b1 + a3.z * b2 + a3.w * b3;
        }
        barrier();
    }
    uint k4 = (bk >> 2u) + lx;
    uint i0 = (bm + ly) * K4 + k4,       i1 = (bm + ly + 8u) * K4 + k4;
    uint i2 = (bm + ly + 16u) * K4 + k4, i3 = (bm + ly + 24u) * K4 + k4;
    dX[i0] = gelu_bwd4(Pre[i0], c0); dX[i1] = gelu_bwd4(Pre[i1], c1);
    dX[i2] = gelu_bwd4(Pre[i2], c2); dX[i3] = gelu_bwd4(Pre[i3], c3);
}
""");

// 7a. Split-K=16 vec4 32x64 M_TILE=32 GEMM Backward dW[K, N] = X^T @ dY (8 barriers/WG!)
let SHADER_GEMM_BWD_DW_V4 = embed_shader("comp", """
#version 450
layout(local_size_x = 16, local_size_y = 8) in;
layout(set = 0, binding = 0) readonly buffer XBuf   { vec4 X[]; };
layout(set = 0, binding = 1) readonly buffer DYBuf  { vec4 dY[]; };
layout(set = 0, binding = 2) readonly buffer CfgBuf { uint cfg[]; }; // [M, K, N]
layout(set = 1, binding = 0) buffer PartBuf         { vec4 Part[]; }; // [16, K, N/4]
shared vec4 sA[256]; // 32 x 8
shared vec4 sB[512]; // 32 x 16
void main() {
    uint M = cfg[0], K = cfg[1], N = cfg[2];
    uint K4 = K >> 2u, N4 = N >> 2u;
    uint bk4 = gl_WorkGroupID.y * 8u;
    uint bn4 = gl_WorkGroupID.x * 16u;
    uint sz = gl_WorkGroupID.z;
    uint ly = gl_LocalInvocationID.y;
    uint lx = gl_LocalInvocationID.x;
    uint tid = ly * 16u + lx;
    uint a_m = tid >> 3u;
    uint a_k4 = tid & 7u;
    uint chunk = M >> 4u;
    uint m0 = sz * chunk;
    uint m1 = m0 + chunk;

    vec4 c0 = vec4(0.0), c1 = vec4(0.0), c2 = vec4(0.0), c3 = vec4(0.0);
    for (uint tm = m0; tm < m1; tm += 32u) {
        sA[tid]                   = X[(tm + a_m) * K4 + bk4 + a_k4];
        sA[tid + 128u]            = X[(tm + a_m + 16u) * K4 + bk4 + a_k4];
        sB[ly * 16u + lx]         = dY[(tm + ly) * N4 + bn4 + lx];
        sB[(ly + 8u) * 16u + lx]  = dY[(tm + ly + 8u) * N4 + bn4 + lx];
        sB[(ly + 16u) * 16u + lx] = dY[(tm + ly + 16u) * N4 + bn4 + lx];
        sB[(ly + 24u) * 16u + lx] = dY[(tm + ly + 24u) * N4 + bn4 + lx];
        barrier();
        for (uint m = 0u; m < 32u; m++) {
            vec4 a = sA[m * 8u + ly];
            vec4 b = sB[m * 16u + lx];
            c0 += a.x * b;
            c1 += a.y * b;
            c2 += a.z * b;
            c3 += a.w * b;
        }
        barrier();
    }
    uint pbase4 = sz * (K * N4);
    uint rk = (bk4 + ly) << 2u;
    uint col4 = bn4 + lx;
    Part[pbase4 + (rk)      * N4 + col4] = c0;
    Part[pbase4 + (rk + 1u) * N4 + col4] = c1;
    Part[pbase4 + (rk + 2u) * N4 + col4] = c2;
    Part[pbase4 + (rk + 3u) * N4 + col4] = c3;
}
""");

let SHADER_SPLITK_REDUCE = embed_shader("comp", """
#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer PartBuf { vec4 Part[]; };
layout(set = 0, binding = 1) readonly buffer CfgBuf  { uint cfg[]; }; // [M, K, N]
layout(set = 1, binding = 0) buffer DWBuf            { vec4 dW[]; };
void main() {
    uint KN4 = (cfg[1] * cfg[2]) >> 2u;
    uint i = gl_GlobalInvocationID.x;
    if (i >= KN4) return;
    vec4 s = vec4(0.0);
    for (uint k = 0u; k < 16u; k++) s += Part[k * KN4 + i];
    dW[i] = s;
}
""");

// 8. 1-Pass 16x16 4-Way Split FlashAttention Forward (10 barriers total vs 24, gy=4 -> 1024 WGs!)
let SHADER_ATTN_FWD = embed_shader("comp", """
#version 450
layout(local_size_x = 16, local_size_y = 16) in;
layout(set = 0, binding = 0) readonly buffer QkvBuf { vec4 QKV[]; };
layout(set = 0, binding = 1) readonly buffer CfgBuf { uint cfg[]; }; // [B, T=64, C=128, H=4]
layout(set = 1, binding = 0) buffer OutBuf          { float Out[]; };
layout(set = 1, binding = 1) buffer PBuf            { float P[]; };
""", VERIFIED_GLSL, """
shared vec4 sQ[128];    // 16 x 8 vec4
shared vec4 sK[512];    // 64 x 8 vec4
shared float sV[2112];  // 64 x 33 float
shared float sP[1024];     // 16 x 64
shared float sRed[256];    // 16 x 16 (max reduction)
shared float sRedSum[256]; // 16 x 16 (sum reduction, eliminates WAR race on sRed)
void main() {
    uint B = cfg[0], T = cfg[1], C = cfg[2], H = cfg[3];
    uint C4 = C >> 2u;
    uint bh = gl_WorkGroupID.x;
    uint sub = gl_WorkGroupID.y; // 0..3 (16 rows per WG)
    uint lx = gl_LocalInvocationID.x; // 0..15
    uint ly = gl_LocalInvocationID.y; // 0..15 (row within 16-row slice!)
    if (bh >= B * H) return;
    uint h = bh % H;
    uint b = bh / H;
    float scale = 0.1767766953;
    uint t_base = sub * 16u;

    uint tid = ly * 16u + lx; // 0..255
    uint lt0 = tid >> 3u;     // 0..31
    uint ld4 = tid & 7u;      // 0..7
    if (tid < 128u) {
        sQ[tid] = QKV[(b * T + t_base + lt0) * (3u * C4) + h * 8u + ld4];
    }
    uint rq0 = (b * T + lt0) * (3u * C4) + h * 8u + ld4;
    uint rq1 = (b * T + lt0 + 32u) * (3u * C4) + h * 8u + ld4;
    sK[lt0 * 8u + ld4]         = QKV[rq0 + C4];
    sK[(lt0 + 32u) * 8u + ld4] = QKV[rq1 + C4];
    vec4 v0 = QKV[rq0 + 2u * C4];
    vec4 v1 = QKV[rq1 + 2u * C4];
    uint vb0 = lt0 * 33u + (ld4 << 2u);
    uint vb1 = (lt0 + 32u) * 33u + (ld4 << 2u);
    sV[vb0] = v0.x; sV[vb0+1u] = v0.y; sV[vb0+2u] = v0.z; sV[vb0+3u] = v0.w;
    sV[vb1] = v1.x; sV[vb1+1u] = v1.y; sV[vb1+2u] = v1.z; sV[vb1+3u] = v1.w;
    barrier();

    uint t = t_base + ly;
    uint qt = ly * 8u;
    uint s0 = lx, s1 = lx + 16u, s2 = lx + 32u, s3 = lx + 48u;
    float sc0 = gt_causal_mask(float(t), float(s0));
    float sc1 = gt_causal_mask(float(t), float(s1));
    float sc2 = gt_causal_mask(float(t), float(s2));
    float sc3 = gt_causal_mask(float(t), float(s3));
    if (s0 <= t) {
        uint k0 = s0 * 8u;
        sc0 += (dot(sQ[qt], sK[k0]) + dot(sQ[qt+1u], sK[k0+1u]) + dot(sQ[qt+2u], sK[k0+2u]) + dot(sQ[qt+3u], sK[k0+3u])
              + dot(sQ[qt+4u], sK[k0+4u]) + dot(sQ[qt+5u], sK[k0+5u]) + dot(sQ[qt+6u], sK[k0+6u]) + dot(sQ[qt+7u], sK[k0+7u])) * scale;
    }
    if (s1 <= t) {
        uint k1 = s1 * 8u;
        sc1 += (dot(sQ[qt], sK[k1]) + dot(sQ[qt+1u], sK[k1+1u]) + dot(sQ[qt+2u], sK[k1+2u]) + dot(sQ[qt+3u], sK[k1+3u])
              + dot(sQ[qt+4u], sK[k1+4u]) + dot(sQ[qt+5u], sK[k1+5u]) + dot(sQ[qt+6u], sK[k1+6u]) + dot(sQ[qt+7u], sK[k1+7u])) * scale;
    }
    if (s2 <= t) {
        uint k2 = s2 * 8u;
        sc2 += (dot(sQ[qt], sK[k2]) + dot(sQ[qt+1u], sK[k2+1u]) + dot(sQ[qt+2u], sK[k2+2u]) + dot(sQ[qt+3u], sK[k2+3u])
              + dot(sQ[qt+4u], sK[k2+4u]) + dot(sQ[qt+5u], sK[k2+5u]) + dot(sQ[qt+6u], sK[k2+6u]) + dot(sQ[qt+7u], sK[k2+7u])) * scale;
    }
    if (s3 <= t) {
        uint k3 = s3 * 8u;
        sc3 += (dot(sQ[qt], sK[k3]) + dot(sQ[qt+1u], sK[k3+1u]) + dot(sQ[qt+2u], sK[k3+2u]) + dot(sQ[qt+3u], sK[k3+3u])
              + dot(sQ[qt+4u], sK[k3+4u]) + dot(sQ[qt+5u], sK[k3+5u]) + dot(sQ[qt+6u], sK[k3+6u]) + dot(sQ[qt+7u], sK[k3+7u])) * scale;
    }
    uint rb = ly * 16u;
    sRed[rb + lx] = max(max(sc0, sc1), max(sc2, sc3));
    barrier();
    for (uint st = 8u; st > 0u; st >>= 1u) {
        if (lx < st) sRed[rb + lx] = max(sRed[rb + lx], sRed[rb + lx + st]);
        barrier();
    }
    float mx = sRed[rb];
    float e0 = (s0 <= t) ? exp(gt_softmax_shift(sc0, mx)) : 0.0;
    float e1 = (s1 <= t) ? exp(gt_softmax_shift(sc1, mx)) : 0.0;
    float e2 = (s2 <= t) ? exp(gt_softmax_shift(sc2, mx)) : 0.0;
    float e3 = (s3 <= t) ? exp(gt_softmax_shift(sc3, mx)) : 0.0;
    sRedSum[rb + lx] = (e0 + e1) + (e2 + e3);
    barrier();
    for (uint st = 8u; st > 0u; st >>= 1u) {
        if (lx < st) sRedSum[rb + lx] += sRedSum[rb + lx + st];
        barrier();
    }
    float inv_s = 1.0 / sRedSum[rb];
    float p0 = e0 * inv_s, p1 = e1 * inv_s, p2 = e2 * inv_s, p3 = e3 * inv_s;
    uint p_base = (bh * T + t) * T;
    uint pb = ly * 64u;
    P[p_base + s0] = p0; P[p_base + s1] = p1; P[p_base + s2] = p2; P[p_base + s3] = p3;
    sP[pb + s0] = p0; sP[pb + s1] = p1; sP[pb + s2] = p2; sP[pb + s3] = p3;
    barrier();

    float acc0 = 0.0, acc1 = 0.0;
    for (uint s = 0u; s <= t; s++) {
        float pv = sP[pb + s];
        uint vs = s * 33u + lx;
        acc0 += pv * sV[vs];
        acc1 += pv * sV[vs + 16u];
    }
    uint ob = (b * T + t) * C + h * 32u + lx;
    Out[ob]       = acc0;
    Out[ob + 16u] = acc1;
}
""");

// 9. 1-Pass 16x16 4-Way Split FlashAttention Backward Q (6 barriers total vs 14, gy=4 -> 1024 WGs!)
let SHADER_ATTN_BWD_Q = embed_shader("comp", """
#version 450
layout(local_size_x = 16, local_size_y = 16) in;
layout(set = 0, binding = 0) readonly buffer QkvBuf  { vec4 QKV[]; };
layout(set = 0, binding = 1) readonly buffer PBuf    { float P[]; };
layout(set = 0, binding = 2) readonly buffer DOutBuf { vec4 dOut[]; };
layout(set = 0, binding = 3) readonly buffer CfgBuf  { uint cfg[]; }; // [B, T=64, C=128, H=4]
layout(set = 1, binding = 0) buffer DQkvBuf          { float dQKV[]; };
layout(set = 1, binding = 1) buffer DSBuf            { float dS[]; };
shared vec4 sDO[128];   // 16 x 8 vec4
shared vec4 sV[512];    // 64 x 8 vec4
shared float sK[2112];  // 64 x 33 float
shared float sDS[1024]; // 16 x 64
shared float sRed[256]; // 16 x 16
void main() {
    uint B = cfg[0], T = cfg[1], C = cfg[2], H = cfg[3];
    uint C4 = C >> 2u;
    uint bh = gl_WorkGroupID.x;
    uint sub = gl_WorkGroupID.y; // 0..3
    uint lx = gl_LocalInvocationID.x;
    uint ly = gl_LocalInvocationID.y;
    if (bh >= B * H) return;
    uint h = bh % H;
    uint b = bh / H;
    float scale = 0.1767766953;
    uint t_base = sub * 16u;

    uint tid = ly * 16u + lx;
    uint lt0 = tid >> 3u;
    uint ld4 = tid & 7u;
    if (tid < 128u) {
        sDO[tid] = dOut[(b * T + t_base + lt0) * C4 + h * 8u + ld4];
    }
    uint rq0 = (b * T + lt0) * (3u * C4) + h * 8u + ld4;
    uint rq1 = (b * T + lt0 + 32u) * (3u * C4) + h * 8u + ld4;
    sV[lt0 * 8u + ld4]         = QKV[rq0 + 2u * C4];
    sV[(lt0 + 32u) * 8u + ld4] = QKV[rq1 + 2u * C4];
    vec4 k0 = QKV[rq0 + C4];
    vec4 k1 = QKV[rq1 + C4];
    uint kb0 = lt0 * 33u + (ld4 << 2u);
    uint kb1 = (lt0 + 32u) * 33u + (ld4 << 2u);
    sK[kb0] = k0.x; sK[kb0+1u] = k0.y; sK[kb0+2u] = k0.z; sK[kb0+3u] = k0.w;
    sK[kb1] = k1.x; sK[kb1+1u] = k1.y; sK[kb1+2u] = k1.z; sK[kb1+3u] = k1.w;
    barrier();

    uint t = t_base + ly;
    uint p_base = (bh * T + t) * T;
    uint s0 = lx, s1 = lx + 16u, s2 = lx + 32u, s3 = lx + 48u;
    float p0 = P[p_base + s0], p1 = P[p_base + s1], p2 = P[p_base + s2], p3 = P[p_base + s3];
    float dp0 = 0.0, dp1 = 0.0, dp2 = 0.0, dp3 = 0.0;
    uint dt = ly * 8u;
    if (s0 <= t) {
        uint v0 = s0 * 8u;
        dp0 = dot(sDO[dt], sV[v0]) + dot(sDO[dt+1u], sV[v0+1u]) + dot(sDO[dt+2u], sV[v0+2u]) + dot(sDO[dt+3u], sV[v0+3u])
            + dot(sDO[dt+4u], sV[v0+4u]) + dot(sDO[dt+5u], sV[v0+5u]) + dot(sDO[dt+6u], sV[v0+6u]) + dot(sDO[dt+7u], sV[v0+7u]);
    }
    if (s1 <= t) {
        uint v1 = s1 * 8u;
        dp1 = dot(sDO[dt], sV[v1]) + dot(sDO[dt+1u], sV[v1+1u]) + dot(sDO[dt+2u], sV[v1+2u]) + dot(sDO[dt+3u], sV[v1+3u])
            + dot(sDO[dt+4u], sV[v1+4u]) + dot(sDO[dt+5u], sV[v1+5u]) + dot(sDO[dt+6u], sV[v1+6u]) + dot(sDO[dt+7u], sV[v1+7u]);
    }
    if (s2 <= t) {
        uint v2 = s2 * 8u;
        dp2 = dot(sDO[dt], sV[v2]) + dot(sDO[dt+1u], sV[v2+1u]) + dot(sDO[dt+2u], sV[v2+2u]) + dot(sDO[dt+3u], sV[v2+3u])
            + dot(sDO[dt+4u], sV[v2+4u]) + dot(sDO[dt+5u], sV[v2+5u]) + dot(sDO[dt+6u], sV[v2+6u]) + dot(sDO[dt+7u], sV[v2+7u]);
    }
    if (s3 <= t) {
        uint v3 = s3 * 8u;
        dp3 = dot(sDO[dt], sV[v3]) + dot(sDO[dt+1u], sV[v3+1u]) + dot(sDO[dt+2u], sV[v3+2u]) + dot(sDO[dt+3u], sV[v3+3u])
            + dot(sDO[dt+4u], sV[v3+4u]) + dot(sDO[dt+5u], sV[v3+5u]) + dot(sDO[dt+6u], sV[v3+6u]) + dot(sDO[dt+7u], sV[v3+7u]);
    }
    uint rb = ly * 16u;
    sRed[rb + lx] = (p0 * dp0 + p1 * dp1) + (p2 * dp2 + p3 * dp3);
    barrier();
    for (uint st = 8u; st > 0u; st >>= 1u) {
        if (lx < st) sRed[rb + lx] += sRed[rb + lx + st];
        barrier();
    }
    float dot_p_dp = sRed[rb];
    float ds0 = (s0 <= t) ? (p0 * (dp0 - dot_p_dp) * scale) : 0.0;
    float ds1 = (s1 <= t) ? (p1 * (dp1 - dot_p_dp) * scale) : 0.0;
    float ds2 = (s2 <= t) ? (p2 * (dp2 - dot_p_dp) * scale) : 0.0;
    float ds3 = (s3 <= t) ? (p3 * (dp3 - dot_p_dp) * scale) : 0.0;
    uint pb = ly * 64u;
    dS[p_base + s0] = ds0; dS[p_base + s1] = ds1; dS[p_base + s2] = ds2; dS[p_base + s3] = ds3;
    sDS[pb + s0] = ds0; sDS[pb + s1] = ds1; sDS[pb + s2] = ds2; sDS[pb + s3] = ds3;
    barrier();

    float acc0 = 0.0, acc1 = 0.0;
    for (uint s = 0u; s <= t; s++) {
        float dsv = sDS[pb + s];
        uint ks = s * 33u + lx;
        acc0 += dsv * sK[ks];
        acc1 += dsv * sK[ks + 16u];
    }
    uint qb = (b * T + t) * (3u * C) + h * 32u + lx;
    dQKV[qb]       = acc0;
    dQKV[qb + 16u] = acc1;
}
""");

let SHADER_ATTN_BWD_KV = embed_shader("comp", """
#version 450
layout(local_size_x = 8, local_size_y = 32) in;
layout(set = 0, binding = 0) readonly buffer QkvBuf  { vec4 QKV[]; };
layout(set = 0, binding = 1) readonly buffer PBuf    { float P[]; };
layout(set = 0, binding = 2) readonly buffer DOutBuf { vec4 dOut[]; };
layout(set = 0, binding = 3) readonly buffer DSBuf   { float dS[]; };
layout(set = 0, binding = 4) readonly buffer CfgBuf  { uint cfg[]; }; // [B, T=64, C=128, H=4]
layout(set = 1, binding = 0) buffer DQkvBuf          { vec4 dQKV[]; };
shared vec4 sQ[512];  // 64 x 8 vec4
shared vec4 sDO[512]; // 64 x 8 vec4
void main() {
    uint B = cfg[0], T = cfg[1], C = cfg[2], H = cfg[3];
    uint C4 = C >> 2u;
    uint bh = gl_WorkGroupID.x;
    uint lx = gl_LocalInvocationID.x; // 0..7 (d4)
    uint ly = gl_LocalInvocationID.y; // 0..31 (s)
    if (bh >= B * H) return;
    uint h = bh % H;
    uint b = bh / H;

    sQ[ly * 8u + lx]         = QKV[(b * T + ly) * (3u * C4) + h * 8u + lx];
    sQ[(ly + 32u) * 8u + lx] = QKV[(b * T + ly + 32u) * (3u * C4) + h * 8u + lx];
    sDO[ly * 8u + lx]         = dOut[(b * T + ly) * C4 + h * 8u + lx];
    sDO[(ly + 32u) * 8u + lx] = dOut[(b * T + ly + 32u) * C4 + h * 8u + lx];
    barrier();

    uint s_arr0 = ly;
    uint s_arr1 = 63u - ly;
    for (uint it = 0u; it < 2u; it++) {
        uint s = (it == 0u) ? s_arr0 : s_arr1;
        vec4 ak = vec4(0.0), av = vec4(0.0);
        for (uint t = s; t < T; t++) {
            uint p_idx = (bh * T + t) * T + s;
            float ds_v = dS[p_idx];
            float p_v  = P[p_idx];
            uint tb = t * 8u + lx;
            ak += ds_v * sQ[tb];
            av += p_v  * sDO[tb];
        }
        uint rq = (b * T + s) * (3u * C4) + h * 8u + lx;
        dQKV[rq + C4]      = ak;
        dQKV[rq + 2u * C4] = av;
    }
}
""");

// 12. Fused Softmax + Cross-Entropy (64 threads/WG, V_PAD=128 stride for vec4 lm_head, AnTT gt_softmax_shift & gt_cross_entropy)
let SHADER_CE = embed_shader("comp", """
#version 450
layout(local_size_x = 64) in;
layout(set = 0, binding = 0) readonly buffer LogitBuf { float Logits[]; };
layout(set = 0, binding = 1) readonly buffer TgtBuf   { uint Tgt[]; };
layout(set = 0, binding = 2) readonly buffer CfgBuf   { uint cfg[]; }; // [BT, V=65, V_PAD=128]
layout(set = 1, binding = 0) buffer DLogitBuf         { float dLogits[]; };
layout(set = 1, binding = 1) buffer LossBuf           { float Losses[]; };
""", VERIFIED_GLSL, """
void main() {
    uint BT = cfg[0], V = cfg[1], VP = cfg[2];
    uint row = gl_GlobalInvocationID.x;
    if (row >= BT) return;
    uint base = row * VP;
    float mx = Logits[base];
    for (uint v = 1u; v < V; v++) mx = max(mx, Logits[base + v]);
    float sum_e = 0.0;
    for (uint v = 0u; v < V; v++) {
        float e = exp(gt_softmax_shift(Logits[base + v], mx));
        dLogits[base + v] = e;
        sum_e += e;
    }
    uint y = Tgt[row];
    Losses[row] = gt_cross_entropy(log(sum_e), gt_softmax_shift(Logits[base + y], mx));
    float inv_s = 1.0 / sum_e;
    float inv_bt = 1.0 / float(BT);
    for (uint v = 0u; v < V; v++) {
        float p = dLogits[base + v] * inv_s;
        dLogits[base + v] = (p - ((v == y) ? 1.0 : 0.0)) * inv_bt;
    }
    for (uint v = V; v < VP; v++) dLogits[base + v] = 0.0;
}
""");

// 13. vec4 AnTT-Verified AdamW Parameter Update (uses gt_adamw_step; shared GPU BcBuf!)
let SHADER_ADAMW = embed_shader("comp", """
#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer GradBuf { vec4 grad[]; };
layout(set = 0, binding = 1) readonly buffer CfgBuf  { float cfg[]; }; // [n, lr, wd, b1, b2, eps]
layout(set = 0, binding = 2) readonly buffer BcBuf   { float bc[]; };  // [inv_bc1, inv_bc2]
layout(set = 1, binding = 0) buffer WBuf             { vec4 W[]; };
layout(set = 1, binding = 1) buffer MBuf             { vec4 M[]; };
layout(set = 1, binding = 2) buffer VBuf             { vec4 V[]; };
""", VERIFIED_GLSL, """
void main() {
    uint n4 = uint(cfg[0]) >> 2u;
    uint i = gl_GlobalInvocationID.x;
    if (i >= n4) return;
    float lr = cfg[1], wd = cfg[2], b1 = cfg[3], b2 = cfg[4], eps = cfg[5];
    float inv_bc1 = bc[0], inv_bc2 = bc[1];
    vec4 g = grad[i];
    vec4 m = b1 * M[i] + (1.0 - b1) * g;
    vec4 v = b2 * V[i] + (1.0 - b2) * g * g;
    M[i] = m; V[i] = v;
    vec4 inv_d = vec4(1.0) / (sqrt(v * inv_bc2) + vec4(eps));
    vec4 w = W[i];
    vec4 mc = m * inv_bc1;
    W[i] = vec4(
        gt_adamw_step(w.x, mc.x, inv_d.x, lr, wd),
        gt_adamw_step(w.y, mc.y, inv_d.y, lr, wd),
        gt_adamw_step(w.z, mc.z, inv_d.z, lr, wd),
        gt_adamw_step(w.w, mc.w, inv_d.w, lr, wd)
    );
}
""");

struct ParamBuf {
    n: i64,
    wd: f32,
    w: i64,
    dw: i64,
    m: i64,
    v: i64,
    cfg: i64,
    pipe: i64,
}

fn make_param(n: i64, std_dev: f32, init_val: f32, wd: f32, lr: f32, g_adam_bc: i64, rng: u64&) -> ParamBuf {
    var host: f32[>..] = []; host.resize(n, init_val);
    if std_dev > 0.0 {
        for i in 0..n {
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            let u: f32 = ((rng & 0xffffff) * 5.9604645e-8) * 2.0 - 1.0;
            host[i] = u * std_dev;
        }
    }
    var zeros: f32[>..] = []; zeros.resize(n, 0.0);
    let bw = vk_buf_create(n * 4); let _ = vk_upload_f32(bw, host);
    let bdw = vk_buf_create(n * 4);
    let bm = vk_buf_create(n * 4); let _ = vk_upload_f32(bm, zeros);
    let bv = vk_buf_create(n * 4); let _ = vk_upload_f32(bv, zeros);
    let bcfg = vk_buf_create_host(24);
    let _ = vk_upload_f32(bcfg, [n as f32, lr, wd, 0.9, 0.999, 1.0e-8]);
    let p = vk_pipe_create(SHADER_ADAMW, 3, 3);
    let _ = vk_pipe_bind(p, [bdw, bcfg, g_adam_bc], [bw, bm, bv]);
    return ParamBuf { n: n, wd: wd, w: bw, dw: bdw, m: bm, v: bv, cfg: bcfg, pipe: p };
}

fn main() {
    var text: u8[>..] = [];
    if !read_file("/tmp/opencode/shakespeare/input.txt", text) || text.len < 10000 {
        print("nanogpt_gpu: failed to read /tmp/opencode/shakespeare/input.txt");
        exit(1);
    }

    // Build character vocabulary (exact Karpathy Tiny Shakespeare V=65)
    var seen: u8[256] = [0; 256];
    for ch in text { seen[ch] = 1; }
    var itos: u8[>..] = [];
    var stoi: u32[256] = [0; 256];
    for c in 0..256 {
        if seen[c] != 0 {
            stoi[c] = itos.len as u32;
            itos.push(c as u8);
        }
    }
    let V: i64 = itos.len;
    let V_PAD: i64 = 128; // padded stride for vec4 lm_head GEMMs (cols V..V_PAD-1 ignored by CE/inference, dLogits=0)
    var data: u32[>..] = []; data.resize(text.len, 0);
    for i in 0..text.len { data[i] = stoi[text[i]]; }
    let n_train = (data.len * 9) / 10;

    // Model hyperparameters: 2-layer Pre-LN Transformer (C=128, 4 heads, T=64, B=64)
    let B: i64 = 64;
    let T: i64 = 64;
    let BT: i64 = B * T;
    let C: i64 = 128;
    let H: i64 = 4;
    let FFN: i64 = 512;
    let n_steps: i64 = 1000;

    if vk_init() != 0 { print("vk_init failed"); exit(2); }
    vk_print_device();

    let lr: f32 = 0.003;
    let g_data = vk_buf_create(data.len * 4);
    let _ = vk_upload_u32(g_data, data);
    let g_step_state = vk_buf_create(16);
    let _ = vk_upload_u32(g_step_state, [0 as u32, (n_train - T - 1) as u32, B as u32, T as u32]);
    let g_adam_bc = vk_buf_create(16);

    var rng: u64 = 0x517cc1b727220a95;
    // Embeddings & LM Head
    let p_wte = make_param(V * C, 0.04, 0.0, 0.01, lr, g_adam_bc, rng);
    let p_wpe = make_param(T * C, 0.04, 0.0, 0.01, lr, g_adam_bc, rng);
    let p_lnf = make_param(C, 0.0, 1.0, 0.0, lr, g_adam_bc, rng);
    let p_lmh = make_param(C * V_PAD, 0.04, 0.0, 0.01, lr, g_adam_bc, rng);

    // Layer 0 & Layer 1 parameters (Pre-LN Attention + GELU MLP)
    var p_ln1: ParamBuf[>..] = []; var p_qkv: ParamBuf[>..] = []; var p_prj: ParamBuf[>..] = [];
    var p_ln2: ParamBuf[>..] = []; var p_fc1: ParamBuf[>..] = []; var p_fc2: ParamBuf[>..] = [];
    for _ in 0..2 {
        p_ln1.push(make_param(C, 0.0, 1.0, 0.0, lr, g_adam_bc, rng));
        p_qkv.push(make_param(C * 3 * C, 0.05, 0.0, 0.01, lr, g_adam_bc, rng));
        p_prj.push(make_param(C * C, 0.035, 0.0, 0.01, lr, g_adam_bc, rng));
        p_ln2.push(make_param(C, 0.0, 1.0, 0.0, lr, g_adam_bc, rng));
        p_fc1.push(make_param(C * FFN, 0.05, 0.0, 0.01, lr, g_adam_bc, rng));
        p_fc2.push(make_param(FFN * C, 0.025, 0.0, 0.01, lr, g_adam_bc, rng));
    }

    // Batch input/target buffers (host-mapped for fast zero-staging upload!)
    let g_tok = vk_buf_create_host(BT * 4);
    let g_tgt = vk_buf_create_host(BT * 4);

    // Activations per layer
    let g_x0 = vk_buf_create(BT * C * 4);
    let g_x1 = vk_buf_create(BT * C * 4);
    let g_x2 = vk_buf_create(BT * C * 4);
    let x_in: i64[2] = [g_x0, g_x1];
    let x_out: i64[2] = [g_x1, g_x2];

    var g_ln1y: i64[2] = [0; 2]; var g_rstd1: i64[2] = [0; 2];
    var g_qkv: i64[2] = [0; 2];  var g_att: i64[2] = [0; 2]; var g_P: i64[2] = [0; 2];
    var g_res1: i64[2] = [0; 2];
    var g_ln2y: i64[2] = [0; 2]; var g_rstd2: i64[2] = [0; 2];
    var g_fc1: i64[2] = [0; 2];  var g_gelu: i64[2] = [0; 2];
    for l in 0..2 {
        g_ln1y[l] = vk_buf_create(BT * C * 4); g_rstd1[l] = vk_buf_create(BT * 4);
        g_qkv[l] = vk_buf_create(BT * 3 * C * 4); g_att[l] = vk_buf_create(BT * C * 4);
        g_P[l] = vk_buf_create(B * H * T * T * 4);
        g_res1[l] = vk_buf_create(BT * C * 4);
        g_ln2y[l] = vk_buf_create(BT * C * 4); g_rstd2[l] = vk_buf_create(BT * 4);
        g_fc1[l] = vk_buf_create(BT * FFN * 4); g_gelu[l] = vk_buf_create(BT * FFN * 4);
    }

    let g_lnfy = vk_buf_create(BT * C * 4);
    let g_rstdf = vk_buf_create(BT * 4);
    let g_logits = vk_buf_create(BT * V_PAD * 4);
    let g_logits_inf = vk_buf_create_host(T * V_PAD * 4);
    let g_dlogits = vk_buf_create(BT * V_PAD * 4);
    let g_losses = vk_buf_create_host(BT * 4);

    // Scratch gradient buffers (reused across layers during backward!)
    let g_dx = vk_buf_create(BT * C * 4);
    let g_dx2 = vk_buf_create(BT * C * 4);
    let g_dqkv = vk_buf_create(BT * 3 * C * 4);
    let g_datt = vk_buf_create(BT * C * 4);
    let g_dS = vk_buf_create(B * H * T * T * 4);
    let g_dfc1 = vk_buf_create(BT * FFN * 4);
    let g_dw_part = vk_buf_create(16 * FFN * C * 4); // Split-K=16 scratch for dW reductions
    let g_dg_part = vk_buf_create(16 * C * 4);       // Split-M=16 scratch for RMSNorm dG
    let cfg_dg = vk_buf_create_host(16); let _ = vk_upload_u32(cfg_dg, [0 as u32, 1, C as u32, 0]);

    // Static shape config buffers
    let cfg_emb = vk_buf_create_host(16);  let _ = vk_upload_u32(cfg_emb, [B as u32, T as u32, C as u32, 0]);
    let cfg_wte = vk_buf_create_host(16);  let _ = vk_upload_u32(cfg_wte, [BT as u32, V as u32, C as u32, 0]);
    let cfg_rms = vk_buf_create_host(16);  let _ = vk_upload_u32(cfg_rms, [BT as u32, C as u32, 0, 0]);
    let cfg_rmsa = vk_buf_create_host(16); let _ = vk_upload_u32(cfg_rmsa, [BT as u32, C as u32, 1, 0]);
    let cfg_qkv = vk_buf_create_host(16);  let _ = vk_upload_u32(cfg_qkv, [BT as u32, C as u32, (3 * C) as u32, 0]);
    let cfg_att = vk_buf_create_host(16);  let _ = vk_upload_u32(cfg_att, [B as u32, T as u32, C as u32, H as u32]);
    let cfg_cc = vk_buf_create_host(16);   let _ = vk_upload_u32(cfg_cc, [BT as u32, C as u32, C as u32, 0]);
    let cfg_fc1 = vk_buf_create_host(16);  let _ = vk_upload_u32(cfg_fc1, [BT as u32, C as u32, FFN as u32, 0]);
    let cfg_fc2 = vk_buf_create_host(16);  let _ = vk_upload_u32(cfg_fc2, [BT as u32, FFN as u32, C as u32, 0]);
    let cfg_lmh = vk_buf_create_host(16);  let _ = vk_upload_u32(cfg_lmh, [BT as u32, C as u32, V_PAD as u32, 0]);
    let cfg_ce = vk_buf_create_host(16);   let _ = vk_upload_u32(cfg_ce, [BT as u32, V as u32, V_PAD as u32, 0]);

    // Build & bind all forward + backward pipelines
    let pi_step_tick = vk_pipe_create(SHADER_STEP_TICK, 0, 2);
    let _ = vk_pipe_bind(pi_step_tick, [], [g_step_state, g_adam_bc]);
    let pi_sample_batch = vk_pipe_create(SHADER_SAMPLE_BATCH, 2, 2);
    let _ = vk_pipe_bind(pi_sample_batch, [g_data, g_step_state], [g_tok, g_tgt]);

    let pi_emb_f = vk_pipe_create(SHADER_EMB_FWD, 4, 1);
    let _ = vk_pipe_bind(pi_emb_f, [g_tok, p_wte.w, p_wpe.w, cfg_emb], [g_x0]);
    let pi_wte_b = vk_pipe_create(SHADER_EMB_BWD_WTE, 3, 1);
    let _ = vk_pipe_bind(pi_wte_b, [g_tok, g_dx, cfg_wte], [g_dw_part]);
    let pi_wte_br = vk_pipe_create(SHADER_WTE_REDUCE, 2, 1);
    let _ = vk_pipe_bind(pi_wte_br, [g_dw_part, cfg_wte], [p_wte.dw]);
    let pi_wpe_b = vk_pipe_create(SHADER_EMB_BWD_WPE, 2, 1);
    let _ = vk_pipe_bind(pi_wpe_b, [g_dx, cfg_emb], [p_wpe.dw]);

    var pi_ln1_f: i64[2] = [0; 2]; var pi_qkv_f: i64[2] = [0; 2]; var pi_att_f: i64[2] = [0; 2];
    var pi_prj_f: i64[2] = [0; 2];
    var pi_ln2_f: i64[2] = [0; 2]; var pi_fc1_f: i64[2] = [0; 2];
    var pi_fc2_f: i64[2] = [0; 2];

    var pi_fc2_dx: i64[2] = [0; 2]; var pi_fc2_dw: i64[2] = [0; 2]; var pi_fc2_dwr: i64[2] = [0; 2];
    var pi_fc1_dx: i64[2] = [0; 2]; var pi_fc1_dw: i64[2] = [0; 2]; var pi_fc1_dwr: i64[2] = [0; 2];
    var pi_ln2_dx: i64[2] = [0; 2]; var pi_ln2_dg: i64[2] = [0; 2]; var pi_ln2_dgr: i64[2] = [0; 2];
    var pi_prj_dx: i64[2] = [0; 2]; var pi_prj_dw: i64[2] = [0; 2]; var pi_prj_dwr: i64[2] = [0; 2];
    var pi_att_bq: i64[2] = [0; 2]; var pi_att_bkv: i64[2] = [0; 2];
    var pi_qkv_dx: i64[2] = [0; 2]; var pi_qkv_dw: i64[2] = [0; 2]; var pi_qkv_dwr: i64[2] = [0; 2];
    var pi_ln1_dx: i64[2] = [0; 2]; var pi_ln1_dg: i64[2] = [0; 2]; var pi_ln1_dgr: i64[2] = [0; 2];

    for l in 0..2 {
        pi_ln1_f[l] = vk_pipe_create(SHADER_RMSNORM_FWD, 3, 2);
        let _ = vk_pipe_bind(pi_ln1_f[l], [x_in[l], p_ln1[l].w, cfg_rms], [g_ln1y[l], g_rstd1[l]]);
        pi_qkv_f[l] = vk_pipe_create(SHADER_GEMM_FWD_V4, 3, 1);
        let _ = vk_pipe_bind(pi_qkv_f[l], [g_ln1y[l], p_qkv[l].w, cfg_qkv], [g_qkv[l]]);
        pi_att_f[l] = vk_pipe_create(SHADER_ATTN_FWD, 2, 2);
        let _ = vk_pipe_bind(pi_att_f[l], [g_qkv[l], cfg_att], [g_att[l], g_P[l]]);
        pi_prj_f[l] = vk_pipe_create(SHADER_GEMM_FWD_ADD, 4, 1);
        let _ = vk_pipe_bind(pi_prj_f[l], [g_att[l], p_prj[l].w, x_in[l], cfg_cc], [g_res1[l]]);
        pi_ln2_f[l] = vk_pipe_create(SHADER_RMSNORM_FWD, 3, 2);
        let _ = vk_pipe_bind(pi_ln2_f[l], [g_res1[l], p_ln2[l].w, cfg_rms], [g_ln2y[l], g_rstd2[l]]);
        pi_fc1_f[l] = vk_pipe_create(SHADER_GEMM_FWD_GELU, 3, 2);
        let _ = vk_pipe_bind(pi_fc1_f[l], [g_ln2y[l], p_fc1[l].w, cfg_fc1], [g_fc1[l], g_gelu[l]]);
        pi_fc2_f[l] = vk_pipe_create(SHADER_GEMM_FWD_ADD, 4, 1);
        let _ = vk_pipe_bind(pi_fc2_f[l], [g_gelu[l], p_fc2[l].w, g_res1[l], cfg_fc2], [x_out[l]]);

        // Backward through MLP + residual (g_dx holds incoming d(x_out[l]); fused fc2_dx + gelu_bwd!)
        pi_fc2_dx[l] = vk_pipe_create(SHADER_GEMM_BWD_DX_GELU, 4, 1);
        let _ = vk_pipe_bind(pi_fc2_dx[l], [g_dx, p_fc2[l].w, g_fc1[l], cfg_fc2], [g_dfc1]);
        pi_fc2_dw[l] = vk_pipe_create(SHADER_GEMM_BWD_DW_V4, 3, 1);
        let _ = vk_pipe_bind(pi_fc2_dw[l], [g_gelu[l], g_dx, cfg_fc2], [g_dw_part]);
        pi_fc2_dwr[l] = vk_pipe_create(SHADER_SPLITK_REDUCE, 2, 1);
        let _ = vk_pipe_bind(pi_fc2_dwr[l], [g_dw_part, cfg_fc2], [p_fc2[l].dw]);
        pi_fc1_dx[l] = vk_pipe_create(SHADER_GEMM_BWD_DX_V4, 3, 1);
        let _ = vk_pipe_bind(pi_fc1_dx[l], [g_dfc1, p_fc1[l].w, cfg_fc1], [g_dx2]);
        pi_fc1_dw[l] = vk_pipe_create(SHADER_GEMM_BWD_DW_V4, 3, 1);
        let _ = vk_pipe_bind(pi_fc1_dw[l], [g_ln2y[l], g_dfc1, cfg_fc1], [g_dw_part]);
        pi_fc1_dwr[l] = vk_pipe_create(SHADER_SPLITK_REDUCE, 2, 1);
        let _ = vk_pipe_bind(pi_fc1_dwr[l], [g_dw_part, cfg_fc1], [p_fc1[l].dw]);
        pi_ln2_dg[l] = vk_pipe_create(SHADER_RMSNORM_BWD_DG, 4, 1);
        let _ = vk_pipe_bind(pi_ln2_dg[l], [g_res1[l], g_rstd2[l], g_dx2, cfg_rms], [g_dg_part]);
        pi_ln2_dgr[l] = vk_pipe_create(SHADER_SPLITK_REDUCE, 2, 1);
        let _ = vk_pipe_bind(pi_ln2_dgr[l], [g_dg_part, cfg_dg], [p_ln2[l].dw]);
        pi_ln2_dx[l] = vk_pipe_create(SHADER_RMSNORM_BWD_DX, 5, 1);
        let _ = vk_pipe_bind(pi_ln2_dx[l], [g_res1[l], p_ln2[l].w, g_rstd2[l], g_dx2, cfg_rmsa], [g_dx]);

        // Backward through Attention + residual (g_dx now holds d(res1[l]))
        pi_prj_dx[l] = vk_pipe_create(SHADER_GEMM_BWD_DX_V4, 3, 1);
        let _ = vk_pipe_bind(pi_prj_dx[l], [g_dx, p_prj[l].w, cfg_cc], [g_datt]);
        pi_prj_dw[l] = vk_pipe_create(SHADER_GEMM_BWD_DW_V4, 3, 1);
        let _ = vk_pipe_bind(pi_prj_dw[l], [g_att[l], g_dx, cfg_cc], [g_dw_part]);
        pi_prj_dwr[l] = vk_pipe_create(SHADER_SPLITK_REDUCE, 2, 1);
        let _ = vk_pipe_bind(pi_prj_dwr[l], [g_dw_part, cfg_cc], [p_prj[l].dw]);
        pi_att_bq[l] = vk_pipe_create(SHADER_ATTN_BWD_Q, 4, 2);
        let _ = vk_pipe_bind(pi_att_bq[l], [g_qkv[l], g_P[l], g_datt, cfg_att], [g_dqkv, g_dS]);
        pi_att_bkv[l] = vk_pipe_create(SHADER_ATTN_BWD_KV, 5, 1);
        let _ = vk_pipe_bind(pi_att_bkv[l], [g_qkv[l], g_P[l], g_datt, g_dS, cfg_att], [g_dqkv]);
        pi_qkv_dx[l] = vk_pipe_create(SHADER_GEMM_BWD_DX_V4, 3, 1);
        let _ = vk_pipe_bind(pi_qkv_dx[l], [g_dqkv, p_qkv[l].w, cfg_qkv], [g_dx2]);
        pi_qkv_dw[l] = vk_pipe_create(SHADER_GEMM_BWD_DW_V4, 3, 1);
        let _ = vk_pipe_bind(pi_qkv_dw[l], [g_ln1y[l], g_dqkv, cfg_qkv], [g_dw_part]);
        pi_qkv_dwr[l] = vk_pipe_create(SHADER_SPLITK_REDUCE, 2, 1);
        let _ = vk_pipe_bind(pi_qkv_dwr[l], [g_dw_part, cfg_qkv], [p_qkv[l].dw]);
        pi_ln1_dg[l] = vk_pipe_create(SHADER_RMSNORM_BWD_DG, 4, 1);
        let _ = vk_pipe_bind(pi_ln1_dg[l], [x_in[l], g_rstd1[l], g_dx2, cfg_rms], [g_dg_part]);
        pi_ln1_dgr[l] = vk_pipe_create(SHADER_SPLITK_REDUCE, 2, 1);
        let _ = vk_pipe_bind(pi_ln1_dgr[l], [g_dg_part, cfg_dg], [p_ln1[l].dw]);
        pi_ln1_dx[l] = vk_pipe_create(SHADER_RMSNORM_BWD_DX, 5, 1);
        let _ = vk_pipe_bind(pi_ln1_dx[l], [x_in[l], p_ln1[l].w, g_rstd1[l], g_dx2, cfg_rmsa], [g_dx]);
    }

    let pi_lnf_f = vk_pipe_create(SHADER_RMSNORM_FWD, 3, 2);
    let _ = vk_pipe_bind(pi_lnf_f, [g_x2, p_lnf.w, cfg_rms], [g_lnfy, g_rstdf]);
    let pi_lmh_f = vk_pipe_create(SHADER_GEMM_FWD_V4, 3, 1);
    let _ = vk_pipe_bind(pi_lmh_f, [g_lnfy, p_lmh.w, cfg_lmh], [g_logits]);
    let pi_lmh_inf = vk_pipe_create(SHADER_GEMM_FWD_V4, 3, 1);
    let _ = vk_pipe_bind(pi_lmh_inf, [g_lnfy, p_lmh.w, cfg_lmh], [g_logits_inf]);
    let pi_ce = vk_pipe_create(SHADER_CE, 3, 2);
    let _ = vk_pipe_bind(pi_ce, [g_logits, g_tgt, cfg_ce], [g_dlogits, g_losses]);
    let pi_lmh_dx = vk_pipe_create(SHADER_GEMM_BWD_DX_V4, 3, 1);
    let _ = vk_pipe_bind(pi_lmh_dx, [g_dlogits, p_lmh.w, cfg_lmh], [g_dx2]);
    let pi_lmh_dw = vk_pipe_create(SHADER_GEMM_BWD_DW_V4, 3, 1);
    let _ = vk_pipe_bind(pi_lmh_dw, [g_lnfy, g_dlogits, cfg_lmh], [g_dw_part]);
    let pi_lmh_dwr = vk_pipe_create(SHADER_SPLITK_REDUCE, 2, 1);
    let _ = vk_pipe_bind(pi_lmh_dwr, [g_dw_part, cfg_lmh], [p_lmh.dw]);
    let pi_lnf_dg = vk_pipe_create(SHADER_RMSNORM_BWD_DG, 4, 1);
    let _ = vk_pipe_bind(pi_lnf_dg, [g_x2, g_rstdf, g_dx2, cfg_rms], [g_dg_part]);
    let pi_lnf_dgr = vk_pipe_create(SHADER_SPLITK_REDUCE, 2, 1);
    let _ = vk_pipe_bind(pi_lnf_dgr, [g_dg_part, cfg_dg], [p_lnf.dw]);
    let pi_lnf_dx = vk_pipe_create(SHADER_RMSNORM_BWD_DX, 5, 1);
    let _ = vk_pipe_bind(pi_lnf_dx, [g_x2, p_lnf.w, g_rstdf, g_dx2, cfg_rms], [g_dx]);

    // Collect all 16 parameter tensors for AdamW updates
    var all_params: ParamBuf[>..] = [];
    all_params.push(p_wte); all_params.push(p_wpe); all_params.push(p_lnf); all_params.push(p_lmh);
    for l in 0..2 {
        all_params.push(p_ln1[l]); all_params.push(p_qkv[l]); all_params.push(p_prj[l]);
        all_params.push(p_ln2[l]); all_params.push(p_fc1[l]); all_params.push(p_fc2[l]);
    }
    var total_params: i64 = 0;
    for p in all_params { total_params += p.n; }
    total_params -= C * (V_PAD - V); // exclude zero-padded lm_head columns

    var losses: f32[>..] = []; losses.resize(BT, 0.0);
    var gpu_ns: f64 = 0.0;
    var first_loss: f64 = 0.0;
    var last_loss: f64 = 0.0;

    // Evaluate initial loss (step 0) before training
    let _ = vk_cmd_begin();
    let _ = vk_cmd_dispatch(pi_sample_batch, BT / 256, 1, 1); vk_cmd_barrier();
    let _ = vk_cmd_dispatch(pi_emb_f, (BT * C) / 512, 1, 1); vk_cmd_barrier();
    for l in 0..2 {
        let _ = vk_cmd_dispatch(pi_ln1_f[l], BT, 1, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_qkv_f[l], (3 * C) / 64, BT / 32, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_att_f[l], B * H, 4, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_prj_f[l], C / 64, BT / 32, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_ln2_f[l], BT, 1, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_fc1_f[l], FFN / 64, BT / 32, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_fc2_f[l], C / 64, BT / 32, 1); vk_cmd_barrier();
    }
    let _ = vk_cmd_dispatch(pi_lnf_f, BT, 1, 1); vk_cmd_barrier();
    let _ = vk_cmd_dispatch(pi_lmh_f, V_PAD / 64, BT / 32, 1); vk_cmd_barrier();
    let _ = vk_cmd_dispatch(pi_ce, BT / 64, 1, 1);
    let _ = vk_cmd_submit_timed();
    let _ = vk_download_f32(g_losses, losses);
    var sum0: f64 = 0.0;
    for i in 0..BT { sum0 += losses[i]; }
    first_loss = sum0 / BT;
    var lm0: u8[>..] = [];
    format(lm0, "  step 0/", n_steps, " | train_loss=");
    format_flt(lm0, first_loss, 4);
    print(lm0);

    // Record 250 full training steps into ONE reusable Vulkan command buffer (only 4 submits total!)
    let BATCH_STEPS: i64 = 250;
    let _ = vk_cmd_begin_reusable();
    for _ in 0..BATCH_STEPS {
        let _ = vk_cmd_dispatch(pi_step_tick, 1, 1, 1);
        let _ = vk_cmd_dispatch(pi_emb_f, (BT * C) / 512, 1, 1);
        vk_cmd_barrier();
        for l in 0..2 {
            let _ = vk_cmd_dispatch(pi_ln1_f[l], BT, 1, 1); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_qkv_f[l], (3 * C) / 64, BT / 32, 1); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_att_f[l], B * H, 4, 1); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_prj_f[l], C / 64, BT / 32, 1); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_ln2_f[l], BT, 1, 1); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_fc1_f[l], FFN / 64, BT / 32, 1); vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_fc2_f[l], C / 64, BT / 32, 1); vk_cmd_barrier();
        }
        let _ = vk_cmd_dispatch(pi_lnf_f, BT, 1, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_lmh_f, V_PAD / 64, BT / 32, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_ce, BT / 64, 1, 1); vk_cmd_barrier();

        let _ = vk_cmd_dispatch(pi_lmh_dx, C / 64, BT / 32, 1);
        let _ = vk_cmd_dispatch(pi_lmh_dw, V_PAD / 64, C / 32, 16);
        vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_lmh_dwr, ((C * V_PAD) / 4 + 255) / 256, 1, 1);
        let _ = vk_cmd_dispatch(pi_lnf_dg, C / 32, 16, 1);
        let _ = vk_cmd_dispatch(pi_lnf_dx, BT, 1, 1);
        vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_lnf_dgr, 1, 1, 1);

        var li: i64 = 1;
        while li >= 0 {
            let _ = vk_cmd_dispatch(pi_fc2_dx[li], FFN / 64, BT / 32, 1);
            let _ = vk_cmd_dispatch(pi_fc2_dw[li], C / 64, FFN / 32, 16);
            vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_fc2_dwr[li], ((FFN * C) / 4 + 255) / 256, 1, 1);
            let _ = vk_cmd_dispatch(pi_fc1_dx[li], C / 64, BT / 32, 1);
            vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_fc1_dw[li], FFN / 64, C / 32, 16);
            let _ = vk_cmd_dispatch(pi_ln2_dg[li], C / 32, 16, 1);
            let _ = vk_cmd_dispatch(pi_ln2_dx[li], BT, 1, 1);
            vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_fc1_dwr[li], ((C * FFN) / 4 + 255) / 256, 1, 1);
            let _ = vk_cmd_dispatch(pi_ln2_dgr[li], 1, 1, 1);
            let _ = vk_cmd_dispatch(pi_prj_dx[li], C / 64, BT / 32, 1);
            vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_prj_dw[li], C / 64, C / 32, 16);
            let _ = vk_cmd_dispatch(pi_att_bq[li], B * H, 4, 1);
            vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_prj_dwr[li], ((C * C) / 4 + 255) / 256, 1, 1);
            let _ = vk_cmd_dispatch(pi_att_bkv[li], B * H, 1, 1);
            vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_qkv_dx[li], C / 64, BT / 32, 1);
            let _ = vk_cmd_dispatch(pi_qkv_dw[li], (3 * C) / 64, C / 32, 16);
            vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_qkv_dwr[li], ((C * 3 * C) / 4 + 255) / 256, 1, 1);
            let _ = vk_cmd_dispatch(pi_ln1_dg[li], C / 32, 16, 1);
            let _ = vk_cmd_dispatch(pi_ln1_dx[li], BT, 1, 1);
            vk_cmd_barrier();
            let _ = vk_cmd_dispatch(pi_ln1_dgr[li], 1, 1, 1);
            li -= 1;
        }
        let _ = vk_cmd_dispatch(pi_wte_b, V, 8, 1);
        let _ = vk_cmd_dispatch(pi_wpe_b, C / 16, T, 1);
        vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_wte_br, ((V * (C / 4)) + 255) / 256, 1, 1);
        let _ = vk_cmd_dispatch(pi_sample_batch, BT / 256, 1, 1);
        vk_cmd_barrier();
        for p in all_params {
            let _ = vk_cmd_dispatch(p.pipe, (p.n / 4 + 255) / 256, 1, 1);
        }
        vk_cmd_barrier();
    }
    if vk_cmd_end() != 0 { print("nanogpt_gpu: vk_cmd_end failed"); exit(3); }

    let t0 = clock_ns();
    let n_chunks = n_steps / BATCH_STEPS;
    for chunk in 0..n_chunks {
        let chunk_ns = vk_cmd_resubmit_timed();
        if chunk_ns < 0.0 { print("nanogpt_gpu: GPU dispatch failed"); exit(3); }
        gpu_ns += chunk_ns;
        let done = (chunk + 1) * BATCH_STEPS;
        if done == 250 || done == 500 || done == 750 || done == n_steps {
            let _ = vk_download_f32(g_losses, losses);
            var sum_l: f64 = 0.0;
            for i in 0..BT { sum_l += losses[i]; }
            let avg_l = sum_l / BT;
            last_loss = avg_l;
            var lm: u8[>..] = [];
            format(lm, "  step ", done, "/", n_steps, " | train_loss=");
            format_flt(lm, avg_l, 4);
            print(lm);
        }
    }
    let wall_ms = (clock_ns() - t0) / 1000000.0;
    let tok_s = (n_steps * BT) / (gpu_ns / 1.0e9);

    // Autoregressive Shakespeare generation (160 tokens from prompt "ROMEO:\n", B=1 inference!)
    let B_inf: i64 = 1;
    let BT_inf: i64 = B_inf * T;
    let _ = vk_upload_u32(cfg_emb, [B_inf as u32, T as u32, C as u32, 0]);
    let _ = vk_upload_u32(cfg_rms, [BT_inf as u32, C as u32, 0, 0]);
    let _ = vk_upload_u32(cfg_qkv, [BT_inf as u32, C as u32, (3 * C) as u32, 0]);
    let _ = vk_upload_u32(cfg_att, [B_inf as u32, T as u32, C as u32, H as u32]);
    let _ = vk_upload_u32(cfg_cc,  [BT_inf as u32, C as u32, C as u32, 0]);
    let _ = vk_upload_u32(cfg_fc1, [BT_inf as u32, C as u32, FFN as u32, 0]);
    let _ = vk_upload_u32(cfg_fc2, [BT_inf as u32, FFN as u32, C as u32, 0]);
    let _ = vk_upload_u32(cfg_lmh, [BT_inf as u32, C as u32, V_PAD as u32, 0]);

    let prompt = "ROMEO:\n";
    var ctx: u32[>..] = [];
    for ch in prompt { ctx.push(stoi[ch]); }
    let n_gen: i64 = 160;
    var tok_inf: u32[>..] = []; tok_inf.resize(BT_inf, 0);
    var logits_out: f32[>..] = []; logits_out.resize(BT_inf * V_PAD, 0.0);

    // Pre-record the reusable B=1 inference forward graph ONCE!
    let _ = vk_cmd_begin_reusable();
    let _ = vk_cmd_dispatch(pi_emb_f, (BT_inf * C) / 512, 1, 1); vk_cmd_barrier();
    for l in 0..2 {
        let _ = vk_cmd_dispatch(pi_ln1_f[l], BT_inf, 1, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_qkv_f[l], (3 * C) / 64, BT_inf / 32, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_att_f[l], B_inf * H, 4, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_prj_f[l], C / 64, BT_inf / 32, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_ln2_f[l], BT_inf, 1, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_fc1_f[l], FFN / 64, BT_inf / 32, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_fc2_f[l], C / 64, BT_inf / 32, 1); vk_cmd_barrier();
    }
    let _ = vk_cmd_dispatch(pi_lnf_f, BT_inf, 1, 1); vk_cmd_barrier();
    let _ = vk_cmd_dispatch(pi_lmh_inf, V_PAD / 64, BT_inf / 32, 1);
    if vk_cmd_end() != 0 { print("nanogpt_gpu: inference vk_cmd_end failed"); exit(4); }

    var gen_gpu_ns: f64 = 0.0;
    let t_gen0 = clock_ns();
    for _ in 0..n_gen {
        let start = if ctx.len > T { ctx.len - T } else { 0 };
        let cur_len = ctx.len - start;
        for t in 0..T {
            tok_inf[t] = if t < cur_len { ctx[start + t] } else { 0 };
        }
        let _ = vk_upload_u32(g_tok, tok_inf);
        let g_ns = vk_cmd_resubmit_timed();
        if g_ns < 0.0 { print("nanogpt_gpu: inference dispatch failed"); exit(4); }
        gen_gpu_ns += g_ns;
        let _ = vk_download_f32(g_logits_inf, logits_out);

        // Temperature sampling (T=0.8) from row (cur_len - 1)
        let row_off = (cur_len - 1) * V_PAD;
        var mx: f32 = logits_out[row_off];
        for v in 1..V { if logits_out[row_off + v] > mx { mx = logits_out[row_off + v]; } }
        var probs: f64[>..] = []; probs.resize(V, 0.0);
        var psum: f64 = 0.0;
        for v in 0..V {
            let p = exp(((logits_out[row_off + v] - mx) / 0.8) as f64);
            probs[v] = p;
            psum += p;
        }
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        let r_pick = ((rng & 0xffffff) * 5.9604645e-8) * psum;
        var cdf: f64 = 0.0;
        var next_tok: u32 = 0;
        for v in 0..V {
            cdf += probs[v];
            if cdf >= r_pick { next_tok = v as u32; break; }
        }
        ctx.push(next_tok);
    }
    let gen_wall_ms = (clock_ns() - t_gen0) / 1000000.0;
    let gen_tok_s = n_gen / (gen_wall_ms / 1000.0);

    var sample: u8[>..] = [];
    for tok in ctx { sample.push(itos[tok]); }

    var msg: u8[>..] = [];
    format(msg, "Goose-Torch GPU nanoGPT ok | params=", total_params, " | train ", n_steps, " steps (");
    format(msg, n_steps * BT, " tok): GPU=");
    format_flt(msg, gpu_ns / 1000000.0, 1);
    format(msg, " ms (wall=");
    format_flt(msg, wall_ms, 1);
    format(msg, " ms, ");
    format_flt(msg, tok_s / 1000.0, 1);
    format(msg, " K tok/s) | infer ", n_gen, " tok: ");
    format_flt(msg, gen_wall_ms, 2);
    format(msg, " ms (");
    format_flt(msg, gen_tok_s, 0);
    format(msg, " tok/s, GPU=");
    format_flt(msg, gen_gpu_ns / 1000000.0, 2);
    format(msg, " ms) | loss ");
    format_flt(msg, first_loss, 3);
    format(msg, " -> ");
    format_flt(msg, last_loss, 3);
    print(msg);
    print("--- nanoGPT generated Shakespeare sample ---");
    print(sample);
    vk_shutdown();
}
