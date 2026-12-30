// AnTT-Verified Goose GPU Engine: Quantum Chemistry Boys F_0..F_4 (RTX 5080 Vulkan 1.4 SPIR-V).
//
// Embeds the exact GLSL 450 kernels emitted by `goose-antt emit-gpu examples/quantum_chem`
// (sealed by `antt-core --kernel proved` with zero axioms, 10 contracts) into a Vulkan 1.4
// SPIR-V compute shader via Goose's built-in `embed_shader("comp", ...)`.
//
// Evaluates 16,777,216 ERI quartets x 64 passes = 1.07 BILLION Boys F_0..F_4 evaluations
// (5.37 BILLION Boys orders) on the RTX 5080 using AnTT-verified `[6/6]` Pade + downward
// recursion and asymptotic branch.

import std;
import vk_compute;
import qchem_verified_glsl;

let QCHEM_SHADER = embed_shader("comp", """
#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer TBuf { float t_in[]; };
layout(set = 1, binding = 0) buffer OutBuf      { float sum_out[]; };
""", VERIFIED_GLSL, """
void main() {
    uint i = gl_GlobalInvocationID.x;
    float t0 = t_in[i & 16383u];
    float acc = 0.0;
    for (int r = 0; r < 64; r++) {
        float t = t0 + float(r) * 0.015625;
        float f0, f1, f2, f3, f4;
        if (t < 20.0) {
            float e = exp(-t);
            f4 = boys_f4_pade(t);
            f3 = boys_downward_step(t, f4, e, 1.0 / 7.0);
            f2 = boys_downward_step(t, f3, e, 1.0 / 5.0);
            f1 = boys_downward_step(t, f2, e, 1.0 / 3.0);
            f0 = boys_downward_step(t, f1, e, 1.0);
        } else {
            float isqrt = inversesqrt(t);
            float inv2t = 0.5 * isqrt * isqrt;
            f0 = boys_asymp_f0(isqrt);
            f1 = boys_asymp_step(f0, inv2t, 1.0);
            f2 = boys_asymp_step(f1, inv2t, 3.0);
            f3 = boys_asymp_step(f2, inv2t, 5.0);
            f4 = boys_asymp_step(f3, inv2t, 7.0);
        }
        acc += (f0 + f1 + f2 + f3 + f4);
    }
    sum_out[i] = acc;
}
""");

fn main() {
    if vk_init() != 0 { print("vk_init failed"); exit(1); }
    vk_print_device();

    let n_threads: i64 = 1048576;
    let n_reps: i64 = 64;
    let n_iters: i64 = 20;
    let pool_n: i64 = 16384;

    var t_pool: f32[>..] = []; t_pool.resize(pool_n, 0.0);
    var out_buf: f32[>..] = []; out_buf.resize(n_threads, 0.0);
    var st: u64 = 0x9e3779b97f4a7c15;
    for k in 0..pool_n {
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        let u0: f32 = (st & 0xffffff) * 5.9604645e-8;
        t_pool[k] = u0 * 40.0;
    }

    let b_t = vk_buf_create(pool_n * 4);
    let b_o = vk_buf_create(n_threads * 4);
    let _ = vk_upload_f32(b_t, t_pool);

    let pipe = vk_pipe_create(QCHEM_SHADER, 1, 1);
    if pipe < 0 { print("vk_pipe_create failed"); exit(2); }
    let ro: i64[1] = [b_t];
    let rw: i64[1] = [b_o];
    let _ = vk_pipe_bind(pipe, ro, rw);

    let groups = n_threads / 256;
    let _ = vk_dispatch_timed(pipe, groups, 1, 1, 2);
    let dt_ns = vk_dispatch_timed(pipe, groups, 1, 1, n_iters);

    let _ = vk_download_f32(b_o, out_buf);
    var sum16k: f64 = 0.0;
    for k in 0..16384 { sum16k += out_buf[k]; }

    let ms = dt_ns / 1000000.0;
    let total_pts = (n_threads * n_reps * n_iters) as f64;
    let gpts = total_pts / dt_ns;
    var msg: u8[>..] = [];
    format(msg, "Goose GPU (Vulkan SPIR-V, AnTT-verified) | pts=", n_threads * n_reps, "x", n_iters, " | ");
    format_flt(msg, ms, 2);
    format(msg, " ms (");
    format_flt(msg, gpts, 1);
    format(msg, " G pts/s) | sum16k=");
    format_flt(msg, sum16k, 1);
    print(msg);
    vk_shutdown();
}
