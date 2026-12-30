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

// 1. Token + Positional Embedding Forward: X[b, t, c] = wte[tok[b, t], c] + wpe[t, c]
let SHADER_EMB_FWD = embed_shader("comp", """
#version 450
layout(local_size_x = 128) in;
layout(set = 0, binding = 0) readonly buffer TokBuf { uint tok[]; };
layout(set = 0, binding = 1) readonly buffer WteBuf { float wte[]; };
layout(set = 0, binding = 2) readonly buffer WpeBuf { float wpe[]; };
layout(set = 0, binding = 3) readonly buffer CfgBuf { uint cfg[]; }; // [B, T, C]
layout(set = 1, binding = 0) buffer OutBuf          { float X[]; };
void main() {
    uint B = cfg[0], T = cfg[1], C = cfg[2];
    uint idx = gl_GlobalInvocationID.x;
    if (idx >= B * T * C) return;
    uint c = idx % C;
    uint bt = idx / C;
    uint t = bt % T;
    uint v = tok[bt];
    X[idx] = wte[v * C + c] + wpe[t * C + c];
}
""");

// 2. Embedding Backward (atomic-free, deterministic): dwte[v, c] and dwpe[t, c]
let SHADER_EMB_BWD_WTE = embed_shader("comp", """
#version 450
layout(local_size_x = 128) in;
layout(set = 0, binding = 0) readonly buffer TokBuf { uint tok[]; };
layout(set = 0, binding = 1) readonly buffer DXBuf  { float dX[]; };
layout(set = 0, binding = 2) readonly buffer CfgBuf { uint cfg[]; }; // [BT, V, C]
layout(set = 1, binding = 0) buffer DWteBuf         { float dwte[]; };
void main() {
    uint BT = cfg[0], V = cfg[1], C = cfg[2];
    uint idx = gl_GlobalInvocationID.x;
    if (idx >= V * C) return;
    uint v = idx / C;
    uint c = idx % C;
    float acc = 0.0;
    for (uint bt = 0u; bt < BT; bt++) {
        if (tok[bt] == v) acc += dX[bt * C + c];
    }
    dwte[idx] = acc;
}
""");

let SHADER_EMB_BWD_WPE = embed_shader("comp", """
#version 450
layout(local_size_x = 128) in;
layout(set = 0, binding = 0) readonly buffer DXBuf  { float dX[]; };
layout(set = 0, binding = 1) readonly buffer CfgBuf { uint cfg[]; }; // [B, T, C]
layout(set = 1, binding = 0) buffer DWpeBuf         { float dwpe[]; };
void main() {
    uint B = cfg[0], T = cfg[1], C = cfg[2];
    uint idx = gl_GlobalInvocationID.x;
    if (idx >= T * C) return;
    uint t = idx / C;
    uint c = idx % C;
    float acc = 0.0;
    for (uint b = 0u; b < B; b++) {
        acc += dX[(b * T + t) * C + c];
    }
    dwpe[idx] = acc;
}
""");

// 3. RMSNorm Forward (AnTT-verified gt_rmsnorm_denom)
let SHADER_RMSNORM_FWD = embed_shader("comp", """
#version 450
layout(local_size_x = 128) in;
layout(set = 0, binding = 0) readonly buffer XBuf   { float X[]; };
layout(set = 0, binding = 1) readonly buffer GBuf   { float G[]; };
layout(set = 0, binding = 2) readonly buffer CfgBuf { uint cfg[]; }; // [M=BT, C]
layout(set = 1, binding = 0) buffer YBuf            { float Y[]; };
layout(set = 1, binding = 1) buffer RstdBuf         { float Rstd[]; };
""", VERIFIED_GLSL, """
void main() {
    uint M = cfg[0], C = cfg[1];
    uint row = gl_GlobalInvocationID.x;
    if (row >= M) return;
    uint base = row * C;
    float ss = 0.0;
    for (uint c = 0u; c < C; c++) {
        float v = X[base + c];
        ss += v * v;
    }
    float mean_sq = ss / float(C);
    float rstd = inversesqrt(gt_rmsnorm_denom(mean_sq, 0.000244140625));
    Rstd[row] = rstd;
    for (uint c = 0u; c < C; c++) {
        Y[base + c] = X[base + c] * rstd * G[c];
    }
}
""");

// 4. RMSNorm Backward (dX with optional residual add + dg)
let SHADER_RMSNORM_BWD_DX = embed_shader("comp", """
#version 450
layout(local_size_x = 128) in;
layout(set = 0, binding = 0) readonly buffer XBuf    { float X[]; };
layout(set = 0, binding = 1) readonly buffer GBuf    { float G[]; };
layout(set = 0, binding = 2) readonly buffer RstdBuf { float Rstd[]; };
layout(set = 0, binding = 3) readonly buffer DYBuf   { float dY[]; };
layout(set = 0, binding = 4) readonly buffer CfgBuf  { uint cfg[]; }; // [M, C, add_to_dx]
layout(set = 1, binding = 0) buffer DXBuf            { float dX[]; };
void main() {
    uint M = cfg[0], C = cfg[1], add_dx = cfg[2];
    uint row = gl_GlobalInvocationID.x;
    if (row >= M) return;
    uint base = row * C;
    float rstd = Rstd[row];
    float dot = 0.0;
    for (uint c = 0u; c < C; c++) {
        dot += (dY[base + c] * G[c]) * X[base + c];
    }
    float scale = dot * (rstd * rstd / float(C));
    for (uint c = 0u; c < C; c++) {
        float gx = rstd * (dY[base + c] * G[c] - X[base + c] * scale);
        if (add_dx != 0u) dX[base + c] += gx;
        else dX[base + c] = gx;
    }
}
""");

let SHADER_RMSNORM_BWD_DG = embed_shader("comp", """
#version 450
layout(local_size_x = 128) in;
layout(set = 0, binding = 0) readonly buffer XBuf    { float X[]; };
layout(set = 0, binding = 1) readonly buffer RstdBuf { float Rstd[]; };
layout(set = 0, binding = 2) readonly buffer DYBuf   { float dY[]; };
layout(set = 0, binding = 3) readonly buffer CfgBuf  { uint cfg[]; }; // [M, C]
layout(set = 1, binding = 0) buffer DGBuf            { float dG[]; };
void main() {
    uint M = cfg[0], C = cfg[1];
    uint c = gl_GlobalInvocationID.x;
    if (c >= C) return;
    float acc = 0.0;
    for (uint row = 0u; row < M; row++) {
        acc += dY[row * C + c] * X[row * C + c] * Rstd[row];
    }
    dG[c] = acc;
}
""");

// 5. 16x16 Shared-Memory Tiled GEMM Forward: Y[M, N] = X[M, K] @ W[K, N]
let SHADER_GEMM_FWD = embed_shader("comp", """
#version 450
layout(local_size_x = 16, local_size_y = 16) in;
layout(set = 0, binding = 0) readonly buffer XBuf   { float X[]; };
layout(set = 0, binding = 1) readonly buffer WBuf   { float W[]; };
layout(set = 0, binding = 2) readonly buffer CfgBuf { uint cfg[]; }; // [M, K, N]
layout(set = 1, binding = 0) buffer YBuf            { float Y[]; };
shared float sA[256];
shared float sB[256];
void main() {
    uint M = cfg[0], K = cfg[1], N = cfg[2];
    uint row = gl_GlobalInvocationID.y;
    uint col = gl_GlobalInvocationID.x;
    uint lr = gl_LocalInvocationID.y;
    uint lc = gl_LocalInvocationID.x;
    float acc = 0.0;
    for (uint t = 0u; t < K; t += 16u) {
        sA[lr * 16u + lc] = (row < M && t + lc < K) ? X[row * K + (t + lc)] : 0.0;
        sB[lr * 16u + lc] = (t + lr < K && col < N) ? W[(t + lr) * N + col] : 0.0;
        barrier();
        for (uint k = 0u; k < 16u; k++) acc += sA[lr * 16u + k] * sB[k * 16u + lc];
        barrier();
    }
    if (row < M && col < N) Y[row * N + col] = acc;
}
""");

// 6. 16x16 Shared-Memory Tiled GEMM Backward dX[M, K] = dY[M, N] @ W^T[N, K]
let SHADER_GEMM_BWD_DX = embed_shader("comp", """
#version 450
layout(local_size_x = 16, local_size_y = 16) in;
layout(set = 0, binding = 0) readonly buffer DYBuf  { float dY[]; };
layout(set = 0, binding = 1) readonly buffer WBuf   { float W[]; };
layout(set = 0, binding = 2) readonly buffer CfgBuf { uint cfg[]; }; // [M, K, N]
layout(set = 1, binding = 0) buffer DXBuf           { float dX[]; };
shared float sA[256];
shared float sB[256];
void main() {
    uint M = cfg[0], K = cfg[1], N = cfg[2];
    uint row = gl_GlobalInvocationID.y;
    uint col = gl_GlobalInvocationID.x;
    uint lr = gl_LocalInvocationID.y;
    uint lc = gl_LocalInvocationID.x;
    float acc = 0.0;
    for (uint t = 0u; t < N; t += 16u) {
        sA[lr * 16u + lc] = (row < M && t + lc < N) ? dY[row * N + (t + lc)] : 0.0;
        sB[lr * 16u + lc] = (col < K && t + lr < N) ? W[col * N + (t + lr)] : 0.0;
        barrier();
        for (uint n = 0u; n < 16u; n++) acc += sA[lr * 16u + n] * sB[n * 16u + lc];
        barrier();
    }
    if (row < M && col < K) dX[row * K + col] = acc;
}
""");

// 7. 16x16 Shared-Memory Tiled GEMM Backward dW[K, N] = X^T[K, M] @ dY[M, N]
//    Uses 16x16 tiles so small weight matrices (128x128 -> 64 WGs, 128x512 -> 256 WGs)
//    saturate all 84 SMs on the RTX 5080.
let SHADER_GEMM_BWD_DW = embed_shader("comp", """
#version 450
layout(local_size_x = 16, local_size_y = 16) in;
layout(set = 0, binding = 0) readonly buffer XBuf   { float X[]; };
layout(set = 0, binding = 1) readonly buffer DYBuf  { float dY[]; };
layout(set = 0, binding = 2) readonly buffer CfgBuf { uint cfg[]; }; // [M, K, N]
layout(set = 1, binding = 0) buffer DWBuf           { float dW[]; };
shared float sA[256];
shared float sB[256];
void main() {
    uint M = cfg[0], K = cfg[1], N = cfg[2];
    uint row = gl_GlobalInvocationID.y;
    uint col = gl_GlobalInvocationID.x;
    uint lr = gl_LocalInvocationID.y;
    uint lc = gl_LocalInvocationID.x;
    float acc = 0.0;
    for (uint t = 0u; t < M; t += 16u) {
        sA[lr * 16u + lc] = (t + lc < M && row < K) ? X[(t + lc) * K + row] : 0.0;
        sB[lr * 16u + lc] = (t + lr < M && col < N) ? dY[(t + lr) * N + col] : 0.0;
        barrier();
        for (uint m = 0u; m < 16u; m++) acc += sA[lr * 16u + m] * sB[m * 16u + lc];
        barrier();
    }
    if (row < K && col < N) dW[row * N + col] = acc;
}
""");

// 8. Multi-Head Causal Self-Attention Forward (AnTT-verified gt_causal_mask & gt_softmax_shift)
//    QKV shape: [B, T, 3*C], P shape: [B, H, T, T], Out shape: [B, T, C]
let SHADER_ATTN_FWD = embed_shader("comp", """
#version 450
layout(local_size_x = 64) in;
layout(set = 0, binding = 0) readonly buffer QkvBuf { float QKV[]; };
layout(set = 0, binding = 1) readonly buffer CfgBuf { uint cfg[]; }; // [B, T, C, H]
layout(set = 1, binding = 0) buffer OutBuf          { float Out[]; };
layout(set = 1, binding = 1) buffer PBuf            { float P[]; };
""", VERIFIED_GLSL, """
void main() {
    uint B = cfg[0], T = cfg[1], C = cfg[2], H = cfg[3];
    uint D = C / H;
    uint idx = gl_GlobalInvocationID.x; // [0, B * H * T)
    if (idx >= B * H * T) return;
    uint t = idx % T;
    uint bh = idx / T;
    uint h = bh % H;
    uint b = bh / H;
    float scale = inversesqrt(float(D));
    uint q_off = (b * T + t) * (3u * C) + h * D;
    uint p_base = ((b * H + h) * T + t) * T;

    float scores[64];
    float mx = -1e9;
    for (uint s = 0u; s < T; s++) {
        float mask = gt_causal_mask(float(t), float(s));
        float sc = mask;
        if (s <= t) {
            uint k_off = (b * T + s) * (3u * C) + C + h * D;
            float dot = 0.0;
            for (uint d = 0u; d < D; d++) dot += QKV[q_off + d] * QKV[k_off + d];
            sc = dot * scale + mask;
        }
        scores[s] = sc;
        if (sc > mx) mx = sc;
    }
    float sum_e = 0.0;
    for (uint s = 0u; s < T; s++) {
        float e = (s <= t) ? exp(gt_softmax_shift(scores[s], mx)) : 0.0;
        scores[s] = e;
        sum_e += e;
    }
    float inv_s = 1.0 / sum_e;
    for (uint s = 0u; s < T; s++) P[p_base + s] = scores[s] * inv_s;

    uint o_off = (b * T + t) * C + h * D;
    for (uint d = 0u; d < D; d++) {
        float acc = 0.0;
        for (uint s = 0u; s <= t; s++) {
            uint v_off = (b * T + s) * (3u * C) + 2u * C + h * D;
            acc += (scores[s] * inv_s) * QKV[v_off + d];
        }
        Out[o_off + d] = acc;
    }
}
""");

// 9. Multi-Head Causal Self-Attention Backward (Pass 1: dS & dQ; Pass 2: dK & dV — zero atomics!)
let SHADER_ATTN_BWD_Q = embed_shader("comp", """
#version 450
layout(local_size_x = 64) in;
layout(set = 0, binding = 0) readonly buffer QkvBuf  { float QKV[]; };
layout(set = 0, binding = 1) readonly buffer PBuf    { float P[]; };
layout(set = 0, binding = 2) readonly buffer DOutBuf { float dOut[]; };
layout(set = 0, binding = 3) readonly buffer CfgBuf  { uint cfg[]; }; // [B, T, C, H]
layout(set = 1, binding = 0) buffer DQkvBuf          { float dQKV[]; };
layout(set = 1, binding = 1) buffer DSBuf            { float dS[]; };
void main() {
    uint B = cfg[0], T = cfg[1], C = cfg[2], H = cfg[3];
    uint D = C / H;
    uint idx = gl_GlobalInvocationID.x;
    if (idx >= B * H * T) return;
    uint t = idx % T;
    uint bh = idx / T;
    uint h = bh % H;
    uint b = bh / H;
    float scale = inversesqrt(float(D));
    uint do_off = (b * T + t) * C + h * D;
    uint p_base = ((b * H + h) * T + t) * T;

    float dp[64];
    float dot_p_dp = 0.0;
    for (uint s = 0u; s < T; s++) {
        float v = 0.0;
        if (s <= t) {
            uint v_off = (b * T + s) * (3u * C) + 2u * C + h * D;
            for (uint d = 0u; d < D; d++) v += dOut[do_off + d] * QKV[v_off + d];
        }
        dp[s] = v;
        dot_p_dp += P[p_base + s] * v;
    }
    for (uint s = 0u; s < T; s++) {
        float ds_val = (s <= t) ? (P[p_base + s] * (dp[s] - dot_p_dp) * scale) : 0.0;
        dS[p_base + s] = ds_val;
    }
    uint dq_off = (b * T + t) * (3u * C) + h * D;
    for (uint d = 0u; d < D; d++) {
        float acc = 0.0;
        for (uint s = 0u; s <= t; s++) {
            uint k_off = (b * T + s) * (3u * C) + C + h * D;
            acc += dS[p_base + s] * QKV[k_off + d];
        }
        dQKV[dq_off + d] = acc;
    }
}
""");

let SHADER_ATTN_BWD_KV = embed_shader("comp", """
#version 450
layout(local_size_x = 64) in;
layout(set = 0, binding = 0) readonly buffer QkvBuf  { float QKV[]; };
layout(set = 0, binding = 1) readonly buffer PBuf    { float P[]; };
layout(set = 0, binding = 2) readonly buffer DOutBuf { float dOut[]; };
layout(set = 0, binding = 3) readonly buffer DSBuf   { float dS[]; };
layout(set = 0, binding = 4) readonly buffer CfgBuf  { uint cfg[]; }; // [B, T, C, H]
layout(set = 1, binding = 0) buffer DQkvBuf          { float dQKV[]; };
void main() {
    uint B = cfg[0], T = cfg[1], C = cfg[2], H = cfg[3];
    uint D = C / H;
    uint idx = gl_GlobalInvocationID.x;
    if (idx >= B * H * T) return;
    uint s = idx % T;
    uint bh = idx / T;
    uint h = bh % H;
    uint b = bh / H;
    uint dk_off = (b * T + s) * (3u * C) + C + h * D;
    uint dv_off = (b * T + s) * (3u * C) + 2u * C + h * D;

    for (uint d = 0u; d < D; d++) {
        float acc_k = 0.0;
        float acc_v = 0.0;
        for (uint t = s; t < T; t++) {
            uint p_idx = ((b * H + h) * T + t) * T + s;
            uint q_off = (b * T + t) * (3u * C) + h * D;
            uint do_off = (b * T + t) * C + h * D;
            acc_k += dS[p_idx] * QKV[q_off + d];
            acc_v += P[p_idx] * dOut[do_off + d];
        }
        dQKV[dk_off + d] = acc_k;
        dQKV[dv_off + d] = acc_v;
    }
}
""");

// 10. SFU-free GELU Forward & Backward (AnTT-verified gt_gelu_approx)
let SHADER_GELU_FWD = embed_shader("comp", """
#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer XBuf   { float X[]; };
layout(set = 0, binding = 1) readonly buffer CfgBuf { uint cfg[]; }; // [N]
layout(set = 1, binding = 0) buffer YBuf            { float Y[]; };
""", VERIFIED_GLSL, """
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= cfg[0]) return;
    Y[i] = gt_gelu_approx(X[i]);
}
""");

let SHADER_GELU_BWD = embed_shader("comp", """
#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer XBuf   { float X[]; };
layout(set = 0, binding = 1) readonly buffer DYBuf  { float dY[]; };
layout(set = 0, binding = 2) readonly buffer CfgBuf { uint cfg[]; }; // [N]
layout(set = 1, binding = 0) buffer DXBuf           { float dX[]; };
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= cfg[0]) return;
    float x = X[i];
    float z = 1.703125 * x;
    float az = abs(z);
    float denom = 1.0 + az;
    float sig = 0.5 + (0.5 * z) / denom;
    float dsig = 0.5 / (denom * denom);
    dX[i] = dY[i] * (sig + z * dsig);
}
""");

// 11. Residual Addition: Out = A + B
let SHADER_ADD = embed_shader("comp", """
#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer ABuf   { float A[]; };
layout(set = 0, binding = 1) readonly buffer BBuf   { float B[]; };
layout(set = 0, binding = 2) readonly buffer CfgBuf { uint cfg[]; }; // [N]
layout(set = 1, binding = 0) buffer OutBuf          { float Out[]; };
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= cfg[0]) return;
    Out[i] = A[i] + B[i];
}
""");

// 12. Fused Softmax + Cross-Entropy (V=65, AnTT-verified gt_softmax_shift & gt_cross_entropy)
let SHADER_CE = embed_shader("comp", """
#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer LogitBuf { float Logits[]; };
layout(set = 0, binding = 1) readonly buffer TgtBuf   { uint Tgt[]; };
layout(set = 0, binding = 2) readonly buffer CfgBuf   { uint cfg[]; }; // [BT, V=65]
layout(set = 1, binding = 0) buffer DLogitBuf         { float dLogits[]; };
layout(set = 1, binding = 1) buffer LossBuf           { float Losses[]; };
""", VERIFIED_GLSL, """
void main() {
    uint BT = cfg[0], V = cfg[1];
    uint row = gl_GlobalInvocationID.x;
    if (row >= BT) return;
    uint base = row * V;
    float mx = Logits[base];
    for (uint v = 1u; v < V; v++) mx = max(mx, Logits[base + v]);
    float sum_e = 0.0;
    for (uint v = 0u; v < V; v++) sum_e += exp(gt_softmax_shift(Logits[base + v], mx));
    uint y = Tgt[row];
    float lse = log(sum_e);
    Losses[row] = gt_cross_entropy(lse, gt_softmax_shift(Logits[base + y], mx));
    float inv_s = 1.0 / sum_e;
    float inv_bt = 1.0 / float(BT);
    for (uint v = 0u; v < V; v++) {
        float p = exp(gt_softmax_shift(Logits[base + v], mx)) * inv_s;
        dLogits[base + v] = (p - ((v == y) ? 1.0 : 0.0)) * inv_bt;
    }
}
""");

// 13. AnTT-Verified AdamW Parameter Update (uses gt_adamw_step)
let SHADER_ADAMW = embed_shader("comp", """
#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer GradBuf { float grad[]; };
layout(set = 0, binding = 1) readonly buffer CfgBuf  { float cfg[]; }; // [n, lr, wd, b1, b2, inv_bc1, inv_bc2, eps]
layout(set = 1, binding = 0) buffer WBuf             { float W[]; };
layout(set = 1, binding = 1) buffer MBuf             { float M[]; };
layout(set = 1, binding = 2) buffer VBuf             { float V[]; };
""", VERIFIED_GLSL, """
void main() {
    uint n = uint(cfg[0]);
    uint i = gl_GlobalInvocationID.x;
    if (i >= n) return;
    float lr = cfg[1], wd = cfg[2], b1 = cfg[3], b2 = cfg[4];
    float inv_bc1 = cfg[5], inv_bc2 = cfg[6], eps = cfg[7];
    float g = grad[i];
    float m = b1 * M[i] + (1.0 - b1) * g;
    float v = b2 * V[i] + (1.0 - b2) * g * g;
    M[i] = m; V[i] = v;
    float inv_denom = 1.0 / (sqrt(v * inv_bc2) + eps);
    W[i] = gt_adamw_step(W[i], m * inv_bc1, inv_denom, lr, wd);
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

fn make_param(n: i64, std_dev: f32, init_val: f32, wd: f32, rng: u64&) -> ParamBuf {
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
    let bcfg = vk_buf_create_host(32);
    let p = vk_pipe_create(SHADER_ADAMW, 2, 3);
    let _ = vk_pipe_bind(p, [bdw, bcfg], [bw, bm, bv]);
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

    var rng: u64 = 0x517cc1b727220a95;
    // Embeddings & LM Head
    let p_wte = make_param(V * C, 0.04, 0.0, 0.01, rng);
    let p_wpe = make_param(T * C, 0.04, 0.0, 0.01, rng);
    let p_lnf = make_param(C, 0.0, 1.0, 0.0, rng);
    let p_lmh = make_param(C * V, 0.04, 0.0, 0.01, rng);

    // Layer 0 & Layer 1 parameters (Pre-LN Attention + GELU MLP)
    var p_ln1: ParamBuf[>..] = []; var p_qkv: ParamBuf[>..] = []; var p_prj: ParamBuf[>..] = [];
    var p_ln2: ParamBuf[>..] = []; var p_fc1: ParamBuf[>..] = []; var p_fc2: ParamBuf[>..] = [];
    for _ in 0..2 {
        p_ln1.push(make_param(C, 0.0, 1.0, 0.0, rng));
        p_qkv.push(make_param(C * 3 * C, 0.05, 0.0, 0.01, rng));
        p_prj.push(make_param(C * C, 0.035, 0.0, 0.01, rng));
        p_ln2.push(make_param(C, 0.0, 1.0, 0.0, rng));
        p_fc1.push(make_param(C * FFN, 0.05, 0.0, 0.01, rng));
        p_fc2.push(make_param(FFN * C, 0.025, 0.0, 0.01, rng));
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
    var g_prj: i64[2] = [0; 2];  var g_res1: i64[2] = [0; 2];
    var g_ln2y: i64[2] = [0; 2]; var g_rstd2: i64[2] = [0; 2];
    var g_fc1: i64[2] = [0; 2];  var g_gelu: i64[2] = [0; 2]; var g_fc2: i64[2] = [0; 2];
    for l in 0..2 {
        g_ln1y[l] = vk_buf_create(BT * C * 4); g_rstd1[l] = vk_buf_create(BT * 4);
        g_qkv[l] = vk_buf_create(BT * 3 * C * 4); g_att[l] = vk_buf_create(BT * C * 4);
        g_P[l] = vk_buf_create(B * H * T * T * 4); g_prj[l] = vk_buf_create(BT * C * 4);
        g_res1[l] = vk_buf_create(BT * C * 4);
        g_ln2y[l] = vk_buf_create(BT * C * 4); g_rstd2[l] = vk_buf_create(BT * 4);
        g_fc1[l] = vk_buf_create(BT * FFN * 4); g_gelu[l] = vk_buf_create(BT * FFN * 4);
        g_fc2[l] = vk_buf_create(BT * C * 4);
    }

    let g_lnfy = vk_buf_create(BT * C * 4);
    let g_rstdf = vk_buf_create(BT * 4);
    let g_logits = vk_buf_create(BT * V * 4);
    let g_logits_inf = vk_buf_create_host(T * V * 4);
    let g_dlogits = vk_buf_create(BT * V * 4);
    let g_losses = vk_buf_create_host(BT * 4);

    // Scratch gradient buffers (reused across layers during backward!)
    let g_dx = vk_buf_create(BT * C * 4);
    let g_dx2 = vk_buf_create(BT * C * 4);
    let g_dqkv = vk_buf_create(BT * 3 * C * 4);
    let g_datt = vk_buf_create(BT * C * 4);
    let g_dS = vk_buf_create(B * H * T * T * 4);
    let g_dfc1 = vk_buf_create(BT * FFN * 4);
    let g_dgelu = vk_buf_create(BT * FFN * 4);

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
    let cfg_lmh = vk_buf_create_host(16);  let _ = vk_upload_u32(cfg_lmh, [BT as u32, C as u32, V as u32, 0]);
    let cfg_gel = vk_buf_create_host(16);  let _ = vk_upload_u32(cfg_gel, [(BT * FFN) as u32, 0, 0, 0]);
    let cfg_add = vk_buf_create_host(16);  let _ = vk_upload_u32(cfg_add, [(BT * C) as u32, 0, 0, 0]);
    let cfg_ce = vk_buf_create_host(16);   let _ = vk_upload_u32(cfg_ce, [BT as u32, V as u32, 0, 0]);

    // Build & bind all forward + backward pipelines
    let pi_emb_f = vk_pipe_create(SHADER_EMB_FWD, 4, 1);
    let _ = vk_pipe_bind(pi_emb_f, [g_tok, p_wte.w, p_wpe.w, cfg_emb], [g_x0]);
    let pi_wte_b = vk_pipe_create(SHADER_EMB_BWD_WTE, 3, 1);
    let _ = vk_pipe_bind(pi_wte_b, [g_tok, g_dx, cfg_wte], [p_wte.dw]);
    let pi_wpe_b = vk_pipe_create(SHADER_EMB_BWD_WPE, 2, 1);
    let _ = vk_pipe_bind(pi_wpe_b, [g_dx, cfg_emb], [p_wpe.dw]);

    var pi_ln1_f: i64[2] = [0; 2]; var pi_qkv_f: i64[2] = [0; 2]; var pi_att_f: i64[2] = [0; 2];
    var pi_prj_f: i64[2] = [0; 2]; var pi_add1_f: i64[2] = [0; 2];
    var pi_ln2_f: i64[2] = [0; 2]; var pi_fc1_f: i64[2] = [0; 2]; var pi_gel_f: i64[2] = [0; 2];
    var pi_fc2_f: i64[2] = [0; 2]; var pi_add2_f: i64[2] = [0; 2];

    var pi_fc2_dx: i64[2] = [0; 2]; var pi_fc2_dw: i64[2] = [0; 2];
    var pi_gel_b: i64[2] = [0; 2];  var pi_fc1_dx: i64[2] = [0; 2]; var pi_fc1_dw: i64[2] = [0; 2];
    var pi_ln2_dx: i64[2] = [0; 2]; var pi_ln2_dg: i64[2] = [0; 2];
    var pi_prj_dx: i64[2] = [0; 2]; var pi_prj_dw: i64[2] = [0; 2];
    var pi_att_bq: i64[2] = [0; 2]; var pi_att_bkv: i64[2] = [0; 2];
    var pi_qkv_dx: i64[2] = [0; 2]; var pi_qkv_dw: i64[2] = [0; 2];
    var pi_ln1_dx: i64[2] = [0; 2]; var pi_ln1_dg: i64[2] = [0; 2];

    for l in 0..2 {
        pi_ln1_f[l] = vk_pipe_create(SHADER_RMSNORM_FWD, 3, 2);
        let _ = vk_pipe_bind(pi_ln1_f[l], [x_in[l], p_ln1[l].w, cfg_rms], [g_ln1y[l], g_rstd1[l]]);
        pi_qkv_f[l] = vk_pipe_create(SHADER_GEMM_FWD, 3, 1);
        let _ = vk_pipe_bind(pi_qkv_f[l], [g_ln1y[l], p_qkv[l].w, cfg_qkv], [g_qkv[l]]);
        pi_att_f[l] = vk_pipe_create(SHADER_ATTN_FWD, 2, 2);
        let _ = vk_pipe_bind(pi_att_f[l], [g_qkv[l], cfg_att], [g_att[l], g_P[l]]);
        pi_prj_f[l] = vk_pipe_create(SHADER_GEMM_FWD, 3, 1);
        let _ = vk_pipe_bind(pi_prj_f[l], [g_att[l], p_prj[l].w, cfg_cc], [g_prj[l]]);
        pi_add1_f[l] = vk_pipe_create(SHADER_ADD, 3, 1);
        let _ = vk_pipe_bind(pi_add1_f[l], [x_in[l], g_prj[l], cfg_add], [g_res1[l]]);
        pi_ln2_f[l] = vk_pipe_create(SHADER_RMSNORM_FWD, 3, 2);
        let _ = vk_pipe_bind(pi_ln2_f[l], [g_res1[l], p_ln2[l].w, cfg_rms], [g_ln2y[l], g_rstd2[l]]);
        pi_fc1_f[l] = vk_pipe_create(SHADER_GEMM_FWD, 3, 1);
        let _ = vk_pipe_bind(pi_fc1_f[l], [g_ln2y[l], p_fc1[l].w, cfg_fc1], [g_fc1[l]]);
        pi_gel_f[l] = vk_pipe_create(SHADER_GELU_FWD, 2, 1);
        let _ = vk_pipe_bind(pi_gel_f[l], [g_fc1[l], cfg_gel], [g_gelu[l]]);
        pi_fc2_f[l] = vk_pipe_create(SHADER_GEMM_FWD, 3, 1);
        let _ = vk_pipe_bind(pi_fc2_f[l], [g_gelu[l], p_fc2[l].w, cfg_fc2], [g_fc2[l]]);
        pi_add2_f[l] = vk_pipe_create(SHADER_ADD, 3, 1);
        let _ = vk_pipe_bind(pi_add2_f[l], [g_res1[l], g_fc2[l], cfg_add], [x_out[l]]);

        // Backward through MLP + residual (g_dx holds incoming d(x_out[l]))
        pi_fc2_dx[l] = vk_pipe_create(SHADER_GEMM_BWD_DX, 3, 1);
        let _ = vk_pipe_bind(pi_fc2_dx[l], [g_dx, p_fc2[l].w, cfg_fc2], [g_dgelu]);
        pi_fc2_dw[l] = vk_pipe_create(SHADER_GEMM_BWD_DW, 3, 1);
        let _ = vk_pipe_bind(pi_fc2_dw[l], [g_gelu[l], g_dx, cfg_fc2], [p_fc2[l].dw]);
        pi_gel_b[l] = vk_pipe_create(SHADER_GELU_BWD, 3, 1);
        let _ = vk_pipe_bind(pi_gel_b[l], [g_fc1[l], g_dgelu, cfg_gel], [g_dfc1]);
        pi_fc1_dx[l] = vk_pipe_create(SHADER_GEMM_BWD_DX, 3, 1);
        let _ = vk_pipe_bind(pi_fc1_dx[l], [g_dfc1, p_fc1[l].w, cfg_fc1], [g_dx2]);
        pi_fc1_dw[l] = vk_pipe_create(SHADER_GEMM_BWD_DW, 3, 1);
        let _ = vk_pipe_bind(pi_fc1_dw[l], [g_ln2y[l], g_dfc1, cfg_fc1], [p_fc1[l].dw]);
        pi_ln2_dg[l] = vk_pipe_create(SHADER_RMSNORM_BWD_DG, 4, 1);
        let _ = vk_pipe_bind(pi_ln2_dg[l], [g_res1[l], g_rstd2[l], g_dx2, cfg_rms], [p_ln2[l].dw]);
        pi_ln2_dx[l] = vk_pipe_create(SHADER_RMSNORM_BWD_DX, 5, 1);
        let _ = vk_pipe_bind(pi_ln2_dx[l], [g_res1[l], p_ln2[l].w, g_rstd2[l], g_dx2, cfg_rmsa], [g_dx]);

        // Backward through Attention + residual (g_dx now holds d(res1[l]))
        pi_prj_dx[l] = vk_pipe_create(SHADER_GEMM_BWD_DX, 3, 1);
        let _ = vk_pipe_bind(pi_prj_dx[l], [g_dx, p_prj[l].w, cfg_cc], [g_datt]);
        pi_prj_dw[l] = vk_pipe_create(SHADER_GEMM_BWD_DW, 3, 1);
        let _ = vk_pipe_bind(pi_prj_dw[l], [g_att[l], g_dx, cfg_cc], [p_prj[l].dw]);
        pi_att_bq[l] = vk_pipe_create(SHADER_ATTN_BWD_Q, 4, 2);
        let _ = vk_pipe_bind(pi_att_bq[l], [g_qkv[l], g_P[l], g_datt, cfg_att], [g_dqkv, g_dS]);
        pi_att_bkv[l] = vk_pipe_create(SHADER_ATTN_BWD_KV, 5, 1);
        let _ = vk_pipe_bind(pi_att_bkv[l], [g_qkv[l], g_P[l], g_datt, g_dS, cfg_att], [g_dqkv]);
        pi_qkv_dx[l] = vk_pipe_create(SHADER_GEMM_BWD_DX, 3, 1);
        let _ = vk_pipe_bind(pi_qkv_dx[l], [g_dqkv, p_qkv[l].w, cfg_qkv], [g_dx2]);
        pi_qkv_dw[l] = vk_pipe_create(SHADER_GEMM_BWD_DW, 3, 1);
        let _ = vk_pipe_bind(pi_qkv_dw[l], [g_ln1y[l], g_dqkv, cfg_qkv], [p_qkv[l].dw]);
        pi_ln1_dg[l] = vk_pipe_create(SHADER_RMSNORM_BWD_DG, 4, 1);
        let _ = vk_pipe_bind(pi_ln1_dg[l], [x_in[l], g_rstd1[l], g_dx2, cfg_rms], [p_ln1[l].dw]);
        pi_ln1_dx[l] = vk_pipe_create(SHADER_RMSNORM_BWD_DX, 5, 1);
        let _ = vk_pipe_bind(pi_ln1_dx[l], [x_in[l], p_ln1[l].w, g_rstd1[l], g_dx2, cfg_rmsa], [g_dx]);
    }

    let pi_lnf_f = vk_pipe_create(SHADER_RMSNORM_FWD, 3, 2);
    let _ = vk_pipe_bind(pi_lnf_f, [g_x2, p_lnf.w, cfg_rms], [g_lnfy, g_rstdf]);
    let pi_lmh_f = vk_pipe_create(SHADER_GEMM_FWD, 3, 1);
    let _ = vk_pipe_bind(pi_lmh_f, [g_lnfy, p_lmh.w, cfg_lmh], [g_logits]);
    let pi_lmh_inf = vk_pipe_create(SHADER_GEMM_FWD, 3, 1);
    let _ = vk_pipe_bind(pi_lmh_inf, [g_lnfy, p_lmh.w, cfg_lmh], [g_logits_inf]);
    let pi_ce = vk_pipe_create(SHADER_CE, 3, 2);
    let _ = vk_pipe_bind(pi_ce, [g_logits, g_tgt, cfg_ce], [g_dlogits, g_losses]);
    let pi_lmh_dx = vk_pipe_create(SHADER_GEMM_BWD_DX, 3, 1);
    let _ = vk_pipe_bind(pi_lmh_dx, [g_dlogits, p_lmh.w, cfg_lmh], [g_dx2]);
    let pi_lmh_dw = vk_pipe_create(SHADER_GEMM_BWD_DW, 3, 1);
    let _ = vk_pipe_bind(pi_lmh_dw, [g_lnfy, g_dlogits, cfg_lmh], [p_lmh.dw]);
    let pi_lnf_dg = vk_pipe_create(SHADER_RMSNORM_BWD_DG, 4, 1);
    let _ = vk_pipe_bind(pi_lnf_dg, [g_x2, g_rstdf, g_dx2, cfg_rms], [p_lnf.dw]);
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

    var tok_batch: u32[>..] = []; tok_batch.resize(BT, 0);
    var tgt_batch: u32[>..] = []; tgt_batch.resize(BT, 0);
    var losses: f32[>..] = []; losses.resize(BT, 0.0);

    let lr: f32 = 0.003;
    var b1_pow: f64 = 1.0;
    var b2_pow: f64 = 1.0;
    var gpu_ns: f64 = 0.0;
    var first_loss: f64 = 0.0;
    var last_loss: f64 = 0.0;

    // Record the entire Forward -> Loss -> Backward -> AdamW training graph ONCE!
    let _ = vk_cmd_begin_reusable();
    let _ = vk_cmd_dispatch(pi_emb_f, (BT * C) / 128, 1, 1);
    vk_cmd_barrier();
    for l in 0..2 {
        let _ = vk_cmd_dispatch(pi_ln1_f[l], BT / 128, 1, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_qkv_f[l], (3 * C) / 16, BT / 16, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_att_f[l], (B * H * T) / 64, 1, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_prj_f[l], C / 16, BT / 16, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_add1_f[l], (BT * C) / 256, 1, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_ln2_f[l], BT / 128, 1, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_fc1_f[l], FFN / 16, BT / 16, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_gel_f[l], (BT * FFN) / 256, 1, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_fc2_f[l], C / 16, BT / 16, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_add2_f[l], (BT * C) / 256, 1, 1); vk_cmd_barrier();
    }
    let _ = vk_cmd_dispatch(pi_lnf_f, BT / 128, 1, 1); vk_cmd_barrier();
    let _ = vk_cmd_dispatch(pi_lmh_f, (V + 15) / 16, BT / 16, 1); vk_cmd_barrier();
    let _ = vk_cmd_dispatch(pi_ce, BT / 256, 1, 1); vk_cmd_barrier();

    let _ = vk_cmd_dispatch(pi_lmh_dx, C / 16, BT / 16, 1);
    let _ = vk_cmd_dispatch(pi_lmh_dw, (V + 15) / 16, C / 16, 1);
    vk_cmd_barrier();
    let _ = vk_cmd_dispatch(pi_lnf_dg, C / 128, 1, 1);
    let _ = vk_cmd_dispatch(pi_lnf_dx, BT / 128, 1, 1);
    vk_cmd_barrier();

    var li: i64 = 1;
    while li >= 0 {
        let _ = vk_cmd_dispatch(pi_fc2_dx[li], FFN / 16, BT / 16, 1);
        let _ = vk_cmd_dispatch(pi_fc2_dw[li], C / 16, FFN / 16, 1);
        vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_gel_b[li], (BT * FFN) / 256, 1, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_fc1_dx[li], C / 16, BT / 16, 1);
        let _ = vk_cmd_dispatch(pi_fc1_dw[li], FFN / 16, C / 16, 1);
        vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_ln2_dg[li], C / 128, 1, 1);
        let _ = vk_cmd_dispatch(pi_ln2_dx[li], BT / 128, 1, 1);
        vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_prj_dx[li], C / 16, BT / 16, 1);
        let _ = vk_cmd_dispatch(pi_prj_dw[li], C / 16, C / 16, 1);
        vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_att_bq[li], (B * H * T) / 64, 1, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_att_bkv[li], (B * H * T) / 64, 1, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_qkv_dx[li], C / 16, BT / 16, 1);
        let _ = vk_cmd_dispatch(pi_qkv_dw[li], (3 * C) / 16, C / 16, 1);
        vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_ln1_dg[li], C / 128, 1, 1);
        let _ = vk_cmd_dispatch(pi_ln1_dx[li], BT / 128, 1, 1);
        vk_cmd_barrier();
        li -= 1;
    }
    let _ = vk_cmd_dispatch(pi_wte_b, (V * C + 127) / 128, 1, 1);
    let _ = vk_cmd_dispatch(pi_wpe_b, (T * C) / 128, 1, 1);
    vk_cmd_barrier();
    for p in all_params {
        let _ = vk_cmd_dispatch(p.pipe, (p.n + 255) / 256, 1, 1);
    }
    if vk_cmd_end() != 0 { print("nanogpt_gpu: vk_cmd_end failed"); exit(3); }

    let t0 = clock_ns();
    for step in 0..n_steps {
        for b in 0..B {
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            let pos = ((rng & 0x7fffffff) as i64) % (n_train - T - 1);
            for t in 0..T {
                tok_batch[b * T + t] = data[pos + t];
                tgt_batch[b * T + t] = data[pos + t + 1];
            }
        }
        let _ = vk_upload_u32(g_tok, tok_batch);
        let _ = vk_upload_u32(g_tgt, tgt_batch);

        b1_pow *= 0.9; b2_pow *= 0.999;
        let inv_bc1: f32 = (1.0 / (1.0 - b1_pow)) as f32;
        let inv_bc2: f32 = (1.0 / (1.0 - b2_pow)) as f32;
        for p in all_params {
            let _ = vk_upload_f32(p.cfg, [p.n as f32, lr, p.wd, 0.9, 0.999, inv_bc1, inv_bc2, 1.0e-8]);
        }

        let step_ns = vk_cmd_resubmit_timed();
        if step_ns < 0.0 { print("nanogpt_gpu: GPU dispatch failed"); exit(3); }
        gpu_ns += step_ns;

        if step == 0 || step == 249 || step == 499 || step == 749 || step == n_steps - 1 {
            let _ = vk_download_f32(g_losses, losses);
            var sum_l: f64 = 0.0;
            for i in 0..BT { sum_l += losses[i]; }
            let avg_l = sum_l / BT;
            if step == 0 { first_loss = avg_l; }
            last_loss = avg_l;
            var lm: u8[>..] = [];
            format(lm, "  step ", step + 1, "/", n_steps, " | train_loss=");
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
    let _ = vk_upload_u32(cfg_lmh, [BT_inf as u32, C as u32, V as u32, 0]);
    let _ = vk_upload_u32(cfg_gel, [(BT_inf * FFN) as u32, 0, 0, 0]);
    let _ = vk_upload_u32(cfg_add, [(BT_inf * C) as u32, 0, 0, 0]);

    let prompt = "ROMEO:\n";
    var ctx: u32[>..] = [];
    for ch in prompt { ctx.push(stoi[ch]); }
    let n_gen: i64 = 160;
    var tok_inf: u32[>..] = []; tok_inf.resize(BT_inf, 0);
    var logits_out: f32[>..] = []; logits_out.resize(BT_inf * V, 0.0);

    // Pre-record the reusable B=1 inference forward graph ONCE!
    let _ = vk_cmd_begin_reusable();
    let _ = vk_cmd_dispatch(pi_emb_f, (BT_inf * C) / 128, 1, 1); vk_cmd_barrier();
    for l in 0..2 {
        let _ = vk_cmd_dispatch(pi_ln1_f[l], (BT_inf + 127) / 128, 1, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_qkv_f[l], (3 * C) / 16, BT_inf / 16, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_att_f[l], (B_inf * H * T) / 64, 1, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_prj_f[l], C / 16, BT_inf / 16, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_add1_f[l], (BT_inf * C) / 256, 1, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_ln2_f[l], (BT_inf + 127) / 128, 1, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_fc1_f[l], FFN / 16, BT_inf / 16, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_gel_f[l], (BT_inf * FFN) / 256, 1, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_fc2_f[l], C / 16, BT_inf / 16, 1); vk_cmd_barrier();
        let _ = vk_cmd_dispatch(pi_add2_f[l], (BT_inf * C) / 256, 1, 1); vk_cmd_barrier();
    }
    let _ = vk_cmd_dispatch(pi_lnf_f, (BT_inf + 127) / 128, 1, 1); vk_cmd_barrier();
    let _ = vk_cmd_dispatch(pi_lmh_inf, (V + 15) / 16, BT_inf / 16, 1);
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
        let row_off = (cur_len - 1) * V;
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
