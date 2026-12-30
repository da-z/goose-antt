// Goose-Torch GPU: Real MNIST Handwritten Digit Recognition Trainer (RTX 5080 Vulkan SPIR-V).
//
// Trains a 784 -> 256 -> 10 neural network end-to-end on the official 60,000-image
// MNIST training set and evaluates on all 10,000 held-out test images on the RTX 5080.
// Every activation, gradient, softmax shift, cross-entropy loss, and AdamW update
// comes directly from `gpu/torch_verified_glsl.goose` (emitted by `goose-antt emit-gpu`
// from `examples/goose_torch/torch_core.goose`).

import std;
import os;
import math;
import vk_compute;
import torch_verified_glsl;

// 1. Forward Layer 1: H[b, j] = gt_relu(sum_k X[off + b, k] * W1[k, j] + b1[j])
//    16x16 shared-memory tiled GEMM (B=256, K=784, N=256)
let SHADER_L1_FWD = embed_shader("comp", """
#version 450
layout(local_size_x = 16, local_size_y = 16) in;
layout(set = 0, binding = 0) readonly buffer XBuf   { float X[]; };
layout(set = 0, binding = 1) readonly buffer W1Buf  { float W1[]; };
layout(set = 0, binding = 2) readonly buffer B1Buf  { float b1[]; };
layout(set = 0, binding = 3) readonly buffer CfgBuf { uint cfg[]; }; // [B, K, N, batch_off]
layout(set = 1, binding = 0) buffer HBuf            { float H[]; };
""", VERIFIED_GLSL, """
shared float sA[256];
shared float sB[256];
void main() {
    uint B = cfg[0], K = cfg[1], N = cfg[2], off = cfg[3];
    uint row = gl_GlobalInvocationID.y;
    uint col = gl_GlobalInvocationID.x;
    uint lr = gl_LocalInvocationID.y;
    uint lc = gl_LocalInvocationID.x;
    float acc = 0.0;
    for (uint t = 0u; t < K; t += 16u) {
        sA[lr * 16u + lc] = (row < B && t + lc < K) ? X[(off + row) * K + (t + lc)] : 0.0;
        sB[lr * 16u + lc] = (t + lr < K && col < N) ? W1[(t + lr) * N + col] : 0.0;
        barrier();
        for (uint k = 0u; k < 16u; k++) acc += sA[lr * 16u + k] * sB[k * 16u + lc];
        barrier();
    }
    if (row < B && col < N) {
        H[row * N + col] = gt_relu(acc + b1[col]);
    }
}
""");

// 2. Forward Layer 2: Logits[b, c] = sum_j H[b, j] * W2[j, c] + b2[c]
let SHADER_L2_FWD = embed_shader("comp", """
#version 450
layout(local_size_x = 16, local_size_y = 16) in;
layout(set = 0, binding = 0) readonly buffer HBuf   { float H[]; };
layout(set = 0, binding = 1) readonly buffer W2Buf  { float W2[]; };
layout(set = 0, binding = 2) readonly buffer B2Buf  { float b2[]; };
layout(set = 0, binding = 3) readonly buffer CfgBuf { uint cfg[]; }; // [B, K=256, N=10]
layout(set = 1, binding = 0) buffer OutBuf          { float Logits[]; };
void main() {
    uint B = cfg[0], K = cfg[1], N = cfg[2];
    uint row = gl_GlobalInvocationID.y;
    uint col = gl_GlobalInvocationID.x;
    if (row >= B || col >= N) return;
    float acc = b2[col];
    uint hbase = row * K;
    for (uint k = 0u; k < K; k++) {
        acc += H[hbase + k] * W2[k * N + col];
    }
    Logits[row * N + col] = acc;
}
""");

// 3. Fused Softmax + Cross-Entropy Forward & Backward (AnTT-verified shift & loss)
let SHADER_SOFTMAX_CE = embed_shader("comp", """
#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer LogitBuf { float Logits[]; };
layout(set = 0, binding = 1) readonly buffer YBuf     { uint Y[]; };
layout(set = 0, binding = 2) readonly buffer CfgBuf   { uint cfg[]; }; // [B, C=10, off]
layout(set = 1, binding = 0) buffer DLogitBuf         { float dLogits[]; };
layout(set = 1, binding = 1) buffer StatBuf           { float stats[]; }; // [2*b]=loss, [2*b+1]=correct
""", VERIFIED_GLSL, """
void main() {
    uint B = cfg[0], C = cfg[1], off = cfg[2];
    uint b = gl_GlobalInvocationID.x;
    if (b >= B) return;
    uint base = b * C;
    float mx = Logits[base];
    uint best = 0u;
    for (uint c = 1u; c < C; c++) {
        float v = Logits[base + c];
        if (v > mx) { mx = v; best = c; }
    }
    float sum_e = 0.0;
    float ex[10];
    for (uint c = 0u; c < C; c++) {
        float sh = gt_softmax_shift(Logits[base + c], mx);
        float e = exp(sh);
        ex[c] = e;
        sum_e += e;
    }
    uint y = Y[off + b];
    float lse = log(sum_e);
    float target_sh = gt_softmax_shift(Logits[base + y], mx);
    stats[b * 2u] = gt_cross_entropy(lse, target_sh);
    stats[b * 2u + 1u] = (best == y) ? 1.0 : 0.0;

    float inv_s = 1.0 / sum_e;
    float inv_b = 1.0 / float(B);
    for (uint c = 0u; c < C; c++) {
        float p = ex[c] * inv_s;
        dLogits[base + c] = (p - ((c == y) ? 1.0 : 0.0)) * inv_b;
    }
}
""");

// 4. Backward Layer 2 dH = gt_relu_bwd(H, dLogits @ W2^T)
let SHADER_L2_BWD_DH = embed_shader("comp", """
#version 450
layout(local_size_x = 16, local_size_y = 16) in;
layout(set = 0, binding = 0) readonly buffer DLogitBuf { float dLogits[]; };
layout(set = 0, binding = 1) readonly buffer W2Buf     { float W2[]; };
layout(set = 0, binding = 2) readonly buffer HBuf      { float H[]; };
layout(set = 0, binding = 3) readonly buffer CfgBuf    { uint cfg[]; }; // [B, H_dim, C]
layout(set = 1, binding = 0) buffer DHBuf              { float dH[]; };
""", VERIFIED_GLSL, """
void main() {
    uint B = cfg[0], Hdim = cfg[1], C = cfg[2];
    uint row = gl_GlobalInvocationID.y;
    uint col = gl_GlobalInvocationID.x;
    if (row >= B || col >= Hdim) return;
    float acc = 0.0;
    uint dbase = row * C;
    uint wbase = col * C;
    for (uint c = 0u; c < C; c++) {
        acc += dLogits[dbase + c] * W2[wbase + c];
    }
    dH[row * Hdim + col] = gt_relu_bwd(H[row * Hdim + col], acc);
}
""");

// 5. Generic Linear dW = A^T @ dY (with optional batch offset into A)
let SHADER_LINEAR_DW = embed_shader("comp", """
#version 450
layout(local_size_x = 16, local_size_y = 16) in;
layout(set = 0, binding = 0) readonly buffer ABuf   { float A[]; };
layout(set = 0, binding = 1) readonly buffer DYBuf  { float dY[]; };
layout(set = 0, binding = 2) readonly buffer CfgBuf { uint cfg[]; }; // [B, K_in, N_out, a_off]
layout(set = 1, binding = 0) buffer DWBuf           { float dW[]; };
void main() {
    uint B = cfg[0], K = cfg[1], N = cfg[2], a_off = cfg[3];
    uint k = gl_GlobalInvocationID.y;
    uint n = gl_GlobalInvocationID.x;
    if (k >= K || n >= N) return;
    float acc = 0.0;
    for (uint b = 0u; b < B; b++) {
        acc += A[(a_off + b) * K + k] * dY[b * N + n];
    }
    dW[k * N + n] = acc;
}
""");

// 6. Bias gradient db[n] = sum_b dY[b, n]
let SHADER_LINEAR_DB = embed_shader("comp", """
#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer DYBuf  { float dY[]; };
layout(set = 0, binding = 1) readonly buffer CfgBuf { uint cfg[]; }; // [B, N]
layout(set = 1, binding = 0) buffer DBBuf           { float db[]; };
void main() {
    uint B = cfg[0], N = cfg[1];
    uint n = gl_GlobalInvocationID.x;
    if (n >= N) return;
    float acc = 0.0;
    for (uint b = 0u; b < B; b++) acc += dY[b * N + n];
    db[n] = acc;
}
""");

// 7. AnTT-Verified AdamW Parameter Update (uses gt_adamw_step)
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
    M[i] = m;
    V[i] = v;
    float m_hat = m * inv_bc1;
    float v_hat = v * inv_bc2;
    float inv_denom = 1.0 / (sqrt(v_hat) + eps);
    W[i] = gt_adamw_step(W[i], m_hat, inv_denom, lr, wd);
}
""");

fn load_idx_images(path: const u8[:], n_imgs: i64, out: f32[>..]&) -> bool {
    var raw: u8[>..] = [];
    if !read_file(path, raw) { return false; }
    let expect = 16 + n_imgs * 784;
    if raw.len < expect { return false; }
    out.resize(n_imgs * 784, 0.0);
    for i in 0..n_imgs * 784 {
        out[i] = raw[16 + i] * (1.0 / 255.0);
    }
    return true;
}

fn load_idx_labels(path: const u8[:], n_imgs: i64, out: u32[>..]&) -> bool {
    var raw: u8[>..] = [];
    if !read_file(path, raw) { return false; }
    if raw.len < 8 + n_imgs { return false; }
    out.resize(n_imgs, 0);
    for i in 0..n_imgs {
        out[i] = raw[8 + i];
    }
    return true;
}

fn init_he(arr: f32[:], fan_in: i64, seed: u64&) {
    let scale: f32 = sqrt(2.0 / fan_in) as f32;
    for i in 0..arr.len {
        seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
        let u: f32 = ((seed & 0xffffff) * 5.9604645e-8) * 2.0 - 1.0;
        arr[i] = u * scale;
    }
}

fn main() {
    let n_train: i64 = 60000;
    let n_test: i64 = 10000;
    let k_in: i64 = 784;
    let h_dim: i64 = 256;
    let n_cls: i64 = 10;
    let batch: i64 = 256;
    let n_batches: i64 = n_train / batch; // 234 batches/epoch
    let n_epochs: i64 = 10;

    var x_train: f32[>..] = [];
    var y_train: u32[>..] = [];
    var x_test: f32[>..] = [];
    var y_test: u32[>..] = [];
    if !load_idx_images("/tmp/opencode/mnist/train-images-idx3-ubyte", n_train, x_train)
        || !load_idx_labels("/tmp/opencode/mnist/train-labels-idx1-ubyte", n_train, y_train)
        || !load_idx_images("/tmp/opencode/mnist/t10k-images-idx3-ubyte", n_test, x_test)
        || !load_idx_labels("/tmp/opencode/mnist/t10k-labels-idx1-ubyte", n_test, y_test)
    {
        print("mnist_train_gpu: failed to load MNIST files from /tmp/opencode/mnist/");
        exit(1);
    }

    if vk_init() != 0 { print("vk_init failed"); exit(2); }
    vk_print_device();

    // Initialize weights with He initialization
    var rng: u64 = 0x123456789abcdef1;
    var w1: f32[>..] = []; w1.resize(k_in * h_dim, 0.0); init_he(w1, k_in, rng);
    var b1: f32[>..] = []; b1.resize(h_dim, 0.0);
    var w2: f32[>..] = []; w2.resize(h_dim * n_cls, 0.0); init_he(w2, h_dim, rng);
    var b2: f32[>..] = []; b2.resize(n_cls, 0.0);
    var zeros_w1: f32[>..] = []; zeros_w1.resize(k_in * h_dim, 0.0);
    var zeros_b1: f32[>..] = []; zeros_b1.resize(h_dim, 0.0);
    var zeros_w2: f32[>..] = []; zeros_w2.resize(h_dim * n_cls, 0.0);
    var zeros_b2: f32[>..] = []; zeros_b2.resize(n_cls, 0.0);

    // Allocate GPU VRAM buffers (all 60K train + 10K test resident on RTX 5080!)
    let g_xtr = vk_buf_create(n_train * k_in * 4);
    let g_ytr = vk_buf_create(n_train * 4);
    let g_xte = vk_buf_create(n_test * k_in * 4);
    let g_yte = vk_buf_create(n_test * 4);
    let _ = vk_upload_f32(g_xtr, x_train);
    let _ = vk_upload_u32(g_ytr, y_train);
    let _ = vk_upload_f32(g_xte, x_test);
    let _ = vk_upload_u32(g_yte, y_test);

    let g_w1 = vk_buf_create(w1.len * 4); let _ = vk_upload_f32(g_w1, w1);
    let g_b1 = vk_buf_create(b1.len * 4); let _ = vk_upload_f32(g_b1, b1);
    let g_w2 = vk_buf_create(w2.len * 4); let _ = vk_upload_f32(g_w2, w2);
    let g_b2 = vk_buf_create(b2.len * 4); let _ = vk_upload_f32(g_b2, b2);

    let g_dw1 = vk_buf_create(w1.len * 4);
    let g_db1 = vk_buf_create(b1.len * 4);
    let g_dw2 = vk_buf_create(w2.len * 4);
    let g_db2 = vk_buf_create(b2.len * 4);

    let g_mw1 = vk_buf_create(w1.len * 4); let _ = vk_upload_f32(g_mw1, zeros_w1);
    let g_vw1 = vk_buf_create(w1.len * 4); let _ = vk_upload_f32(g_vw1, zeros_w1);
    let g_mb1 = vk_buf_create(b1.len * 4); let _ = vk_upload_f32(g_mb1, zeros_b1);
    let g_vb1 = vk_buf_create(b1.len * 4); let _ = vk_upload_f32(g_vb1, zeros_b1);
    let g_mw2 = vk_buf_create(w2.len * 4); let _ = vk_upload_f32(g_mw2, zeros_w2);
    let g_vw2 = vk_buf_create(w2.len * 4); let _ = vk_upload_f32(g_vw2, zeros_w2);
    let g_mb2 = vk_buf_create(b2.len * 4); let _ = vk_upload_f32(g_mb2, zeros_b2);
    let g_vb2 = vk_buf_create(b2.len * 4); let _ = vk_upload_f32(g_vb2, zeros_b2);

    // Activations & gradients (sized for max(batch, n_test) so test eval runs in 1 pass!)
    let g_h = vk_buf_create(n_test * h_dim * 4);
    let g_dh = vk_buf_create(batch * h_dim * 4);
    let g_logits = vk_buf_create(n_test * n_cls * 4);
    let g_dlogits = vk_buf_create(n_test * n_cls * 4);
    let g_stats = vk_buf_create(n_test * 2 * 4);

    // Host-mapped config buffers (zero staging allocation per step!)
    let g_cfg_l1 = vk_buf_create_host(16);
    let g_cfg_l2 = vk_buf_create_host(16);
    let g_cfg_sm = vk_buf_create_host(16);
    let g_cfg_dh = vk_buf_create_host(16);
    let g_cfg_dw2 = vk_buf_create_host(16);
    let g_cfg_db2 = vk_buf_create_host(16);
    let g_cfg_dw1 = vk_buf_create_host(16);
    let g_cfg_db1 = vk_buf_create_host(16);
    let g_cfg_aw1 = vk_buf_create_host(32);
    let g_cfg_ab1 = vk_buf_create_host(32);
    let g_cfg_aw2 = vk_buf_create_host(32);
    let g_cfg_ab2 = vk_buf_create_host(32);

    // Create compute pipelines
    let p_l1 = vk_pipe_create(SHADER_L1_FWD, 4, 1);
    let p_l2 = vk_pipe_create(SHADER_L2_FWD, 4, 1);
    let p_sm = vk_pipe_create(SHADER_SOFTMAX_CE, 3, 2);
    let p_dh = vk_pipe_create(SHADER_L2_BWD_DH, 4, 1);
    let p_dw2 = vk_pipe_create(SHADER_LINEAR_DW, 3, 1);
    let p_db2 = vk_pipe_create(SHADER_LINEAR_DB, 2, 1);
    let p_dw1 = vk_pipe_create(SHADER_LINEAR_DW, 3, 1);
    let p_db1 = vk_pipe_create(SHADER_LINEAR_DB, 2, 1);
    let p_aw1 = vk_pipe_create(SHADER_ADAMW, 2, 3);
    let p_ab1 = vk_pipe_create(SHADER_ADAMW, 2, 3);
    let p_aw2 = vk_pipe_create(SHADER_ADAMW, 2, 3);
    let p_ab2 = vk_pipe_create(SHADER_ADAMW, 2, 3);

    // Static descriptor bindings for training
    let _ = vk_pipe_bind(p_l1, [g_xtr, g_w1, g_b1, g_cfg_l1], [g_h]);
    let _ = vk_pipe_bind(p_l2, [g_h, g_w2, g_b2, g_cfg_l2], [g_logits]);
    let _ = vk_pipe_bind(p_sm, [g_logits, g_ytr, g_cfg_sm], [g_dlogits, g_stats]);
    let _ = vk_pipe_bind(p_dh, [g_dlogits, g_w2, g_h, g_cfg_dh], [g_dh]);
    let _ = vk_pipe_bind(p_dw2, [g_h, g_dlogits, g_cfg_dw2], [g_dw2]);
    let _ = vk_pipe_bind(p_db2, [g_dlogits, g_cfg_db2], [g_db2]);
    let _ = vk_pipe_bind(p_dw1, [g_xtr, g_dh, g_cfg_dw1], [g_dw1]);
    let _ = vk_pipe_bind(p_db1, [g_dh, g_cfg_db1], [g_db1]);
    let _ = vk_pipe_bind(p_aw1, [g_dw1, g_cfg_aw1], [g_w1, g_mw1, g_vw1]);
    let _ = vk_pipe_bind(p_ab1, [g_db1, g_cfg_ab1], [g_b1, g_mb1, g_vb1]);
    let _ = vk_pipe_bind(p_aw2, [g_dw2, g_cfg_aw2], [g_w2, g_mw2, g_vw2]);
    let _ = vk_pipe_bind(p_ab2, [g_db2, g_cfg_ab2], [g_b2, g_mb2, g_vb2]);

    // Upload static shape configs
    let _ = vk_upload_u32(g_cfg_l2, [batch as u32, h_dim as u32, n_cls as u32, 0]);
    let _ = vk_upload_u32(g_cfg_dh, [batch as u32, h_dim as u32, n_cls as u32, 0]);
    let _ = vk_upload_u32(g_cfg_dw2, [batch as u32, h_dim as u32, n_cls as u32, 0]);
    let _ = vk_upload_u32(g_cfg_db2, [batch as u32, n_cls as u32, 0, 0]);
    let _ = vk_upload_u32(g_cfg_db1, [batch as u32, h_dim as u32, 0, 0]);

    // Test-eval pipelines (bound to x_test / y_test)
    let p_l1_te = vk_pipe_create(SHADER_L1_FWD, 4, 1);
    let p_sm_te = vk_pipe_create(SHADER_SOFTMAX_CE, 3, 2);
    let _ = vk_pipe_bind(p_l1_te, [g_xte, g_w1, g_b1, g_cfg_l1], [g_h]);
    let _ = vk_pipe_bind(p_sm_te, [g_logits, g_yte, g_cfg_sm], [g_dlogits, g_stats]);

    let lr: f32 = 0.002;
    let wd: f32 = 0.0001;
    let b1_a: f32 = 0.9;
    let b2_a: f32 = 0.999;
    let eps_a: f32 = 1.0e-8;
    var b1_pow: f64 = 1.0;
    var b2_pow: f64 = 1.0;
    var total_train_ns: f64 = 0.0;
    var step: i64 = 0;

    let t_wall0 = clock_ns();
    for ep in 0..n_epochs {
        for bi in 0..n_batches {
            step += 1;
            let off = (bi * batch) as u32;
            b1_pow *= 0.9;
            b2_pow *= 0.999;
            let inv_bc1: f32 = (1.0 / (1.0 - b1_pow)) as f32;
            let inv_bc2: f32 = (1.0 / (1.0 - b2_pow)) as f32;

            let _ = vk_upload_u32(g_cfg_l1, [batch as u32, k_in as u32, h_dim as u32, off]);
            let _ = vk_upload_u32(g_cfg_sm, [batch as u32, n_cls as u32, off, 0]);
            let _ = vk_upload_u32(g_cfg_dw1, [batch as u32, k_in as u32, h_dim as u32, off]);
            let _ = vk_upload_f32(g_cfg_aw1, [w1.len as f32, lr, wd, b1_a, b2_a, inv_bc1, inv_bc2, eps_a]);
            let _ = vk_upload_f32(g_cfg_ab1, [b1.len as f32, lr, 0.0, b1_a, b2_a, inv_bc1, inv_bc2, eps_a]);
            let _ = vk_upload_f32(g_cfg_aw2, [w2.len as f32, lr, wd, b1_a, b2_a, inv_bc1, inv_bc2, eps_a]);
            let _ = vk_upload_f32(g_cfg_ab2, [b2.len as f32, lr, 0.0, b1_a, b2_a, inv_bc1, inv_bc2, eps_a]);

            // Record entire Forward -> Loss -> Backward -> AdamW step into ONE GPU submission!
            let _ = vk_cmd_begin();
            let _ = vk_cmd_dispatch(p_l1, h_dim / 16, batch / 16, 1);
            vk_cmd_barrier();
            let _ = vk_cmd_dispatch(p_l2, (n_cls + 15) / 16, batch / 16, 1);
            vk_cmd_barrier();
            let _ = vk_cmd_dispatch(p_sm, batch / 256, 1, 1);
            vk_cmd_barrier();
            let _ = vk_cmd_dispatch(p_dh, h_dim / 16, batch / 16, 1);
            let _ = vk_cmd_dispatch(p_dw2, (n_cls + 15) / 16, h_dim / 16, 1);
            let _ = vk_cmd_dispatch(p_db2, 1, 1, 1);
            vk_cmd_barrier();
            let _ = vk_cmd_dispatch(p_dw1, h_dim / 16, k_in / 16, 1);
            let _ = vk_cmd_dispatch(p_db1, 1, 1, 1);
            vk_cmd_barrier();
            let _ = vk_cmd_dispatch(p_aw1, (w1.len + 255) / 256, 1, 1);
            let _ = vk_cmd_dispatch(p_ab1, 1, 1, 1);
            let _ = vk_cmd_dispatch(p_aw2, (w2.len + 255) / 256, 1, 1);
            let _ = vk_cmd_dispatch(p_ab2, 1, 1, 1);
            let step_ns = vk_cmd_submit_timed();
            if step_ns < 0.0 { print("mnist_train_gpu: GPU dispatch failed"); exit(3); }
            total_train_ns += step_ns;
        }
    }
    let wall_ms = (clock_ns() - t_wall0) / 1000000.0;

    // Evaluate all 10,000 held-out MNIST test images in ONE GPU pass!
    let _ = vk_upload_u32(g_cfg_l1, [n_test as u32, k_in as u32, h_dim as u32, 0]);
    let _ = vk_upload_u32(g_cfg_l2, [n_test as u32, h_dim as u32, n_cls as u32, 0]);
    let _ = vk_upload_u32(g_cfg_sm, [n_test as u32, n_cls as u32, 0, 0]);
    let _ = vk_cmd_begin();
    let _ = vk_cmd_dispatch(p_l1_te, h_dim / 16, (n_test + 15) / 16, 1);
    vk_cmd_barrier();
    let _ = vk_cmd_dispatch(p_l2, (n_cls + 15) / 16, (n_test + 15) / 16, 1);
    vk_cmd_barrier();
    let _ = vk_cmd_dispatch(p_sm_te, (n_test + 255) / 256, 1, 1);
    let eval_ns = vk_cmd_submit_timed();

    var stats: f32[>..] = []; stats.resize(n_test * 2, 0.0);
    let _ = vk_download_f32(g_stats, stats);
    var te_loss: f64 = 0.0;
    var te_corr: f64 = 0.0;
    for i in 0..n_test {
        te_loss += stats[i * 2];
        te_corr += stats[i * 2 + 1];
    }
    let acc_pct = (te_corr / n_test) * 100.0;
    let avg_loss = te_loss / n_test;

    var msg: u8[>..] = [];
    format(msg, "Goose-Torch GPU MNIST ok | 10 epochs (600K imgs) | GPU=");
    format_flt(msg, total_train_ns / 1000000.0, 1);
    format(msg, " ms (wall=");
    format_flt(msg, wall_ms, 1);
    format(msg, " ms) | 10K test eval=");
    format_flt(msg, eval_ns / 1000000.0, 2);
    format(msg, " ms | test_loss=");
    format_flt(msg, avg_loss, 4);
    format(msg, " | test_acc=");
    format_flt(msg, acc_pct, 2);
    format(msg, "%");
    print(msg);
    vk_shutdown();
}
