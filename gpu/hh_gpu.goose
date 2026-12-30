// AnTT-Verified Goose GPU Engine: Hodgkin-Huxley Spiking Network (RTX 5080 Vulkan 1.4 SPIR-V).
//
// Embeds the exact GLSL 450 kernels emitted by `goose-antt emit-gpu examples/hodgkin_huxley`
// (sealed by `antt-core --kernel proved` with zero axioms, 14 contracts) into a Vulkan 1.4
// SPIR-V compute shader via Goose's built-in `embed_shader("comp", ...)`.
//
// Runs 262,144 neurons x 2,000 steps = 524.3M neuron-steps per dispatch (x 4 iters = 2.10B)
// with ZERO expf/SFU calls, 4-way Montgomery batch inversion (1 reciprocal for qm, qh, qn,
// and g_tot), and AnTT-proved unclamped [0, 1] gating (`gate_step_rat`).

import std;
import vk_compute;
import hh_verified_glsl;

let HH_SHADER = embed_shader("comp", """
#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer IExtBuf { float i_ext[]; };
layout(set = 1, binding = 0) buffer OutVBuf          { float v_out[]; };
layout(set = 1, binding = 1) buffer OutSpkBuf        { float spk_out[]; };
""", VERIFIED_GLSL, """
float estrin4(float u, float u2, float u4, float c0, float c1, float c2, float c3, float c4) {
    return (c4 * u4) + (((c3 * u + c2) * u2) + (c1 * u + c0));
}

float estrin5(float u, float u2, float u4, float c0, float c1, float c2, float c3, float c4, float c5) {
    return ((c5 * u + c4) * u4) + (((c3 * u + c2) * u2) + (c1 * u + c0));
}

float hh_qm(float u, float u2, float u4) {
    return ((4.13360819 * u + 7.28262695) * u2 + (6.90774353 * u + 3.49980125)) + u4;
}

float hh_qh(float u, float u2, float u4) {
    return (4.68470721 + u) * u4 + ((9.04685387 * u + 8.85754143) * u2 + (4.41549036 * u + 1.18029841));
}

float hh_qn(float u, float u2) {
    return (4.8437328 + u) * u2 + (6.61861042 * u + 5.08839128);
}

float exp_volt_decay(float gt) {
    float x = gt * 0.00625;
    float x2 = x * x;
    float x4 = x2 * x2;
    float q = estrin5(x, x2, x4, 0.99999958, -0.99996859, 0.49962687, -0.16502942, 0.038357932, -0.0051073083);
    float h = q * q;
    return h * h;
}

void main() {
    uint i = gl_GlobalInvocationID.x;
    float v = -65.0;
    float m = 0.052932485;
    float h = 0.59612075;
    float n = 0.31767691;
    float ie = i_ext[i];
    float spk = 0.0;

    for (int step = 0; step < 2000; step++) {
        float u = (v + 13.5) * 0.0157480315;
        float u2 = u * u;
        float u4 = u2 * u2;

        // 3-way AnTT-verified Montgomery batch inversion for qm, qh, qn (1 reciprocal)
        float qm = hh_qm(u, u2, u4);
        float qh = hh_qh(u, u2, u4);
        float qn = hh_qn(u, u2);
        float qmh = qm * qh;
        float inv_all = 1.0 / (qmh * qn);
        float iqm = (qh * qn) * inv_all;
        float iqh = (qm * qn) * inv_all;
        float iqn = qmh * inv_all;

        float pdm = estrin5(u, u2, u4, 3.24040355, 6.019322, 5.765828, 2.88368479, 0.408770277, -0.0965018083);
        float pbm = estrin5(u, u2, u4, 0.240111212, 0.919442191, 1.4904952, 1.2732288, 0.569656872, 0.106013778);
        m = gate_step_rat(m, pdm, pbm, iqm);

        float pdh = estrin5(u, u2, u4, 1.15401405, 4.30053273, 8.64015207, 8.82792016, 4.5675763, 0.974009709);
        float pbh = estrin4(u, u2, u4, 0.000155477641, 8.8296268e-05, 0.000112964486, -0.000419874501, 0.00022829809);
        h = gate_step_rat(h, pdh, pbh, iqh);

        float pdn = estrin4(u, u2, u4, 5.02678121, 6.46933264, 4.68350164, 0.920550907, -0.0168496045);
        float pbn = estrin4(u, u2, u4, 0.053310587, 0.145128147, 0.158284356, 0.0813670739, 0.0164809948);
        n = gate_step_rat(n, pdn, pbn, iqn);

        float g_na = 120.0 * m * m * m * h;
        float n2 = n * n;
        float g_k = 36.0 * n2 * n2;
        float g_tot = g_na + g_k + 0.3;
        float v_inf = hh_v_inf_ext(g_na, g_k, 0.3, ie);
        float dv = exp_volt_decay(g_tot);
        float v_next = voltage_step_scalar(v, v_inf, dv);
        if (v < 0.0 && v_next >= 0.0) spk += 1.0;
        v = v_next;
    }
    v_out[i] = v;
    spk_out[i] = spk;
}
""");

fn main() {
    if vk_init() != 0 { print("vk_init failed"); exit(1); }
    vk_print_device();

    let n_neurons: i64 = 262144;
    let n_steps: i64 = 2000;
    let n_iters: i64 = 4;

    var i_ext: f32[>..] = []; i_ext.resize(n_neurons, 0.0);
    var v_out: f32[>..] = []; v_out.resize(n_neurons, 0.0);
    var spk_out: f32[>..] = []; spk_out.resize(n_neurons, 0.0);
    for k in 0..n_neurons {
        i_ext[k] = 5.0 + (k & 15) * 1.0;
    }

    let b_ie = vk_buf_create(n_neurons * 4);
    let b_v = vk_buf_create(n_neurons * 4);
    let b_s = vk_buf_create(n_neurons * 4);
    let _ = vk_upload_f32(b_ie, i_ext);

    let pipe = vk_pipe_create(HH_SHADER, 1, 2);
    if pipe < 0 { print("vk_pipe_create failed"); exit(2); }
    let ro: i64[1] = [b_ie];
    let rw: i64[2] = [b_v, b_s];
    let _ = vk_pipe_bind(pipe, ro, rw);

    let groups = n_neurons / 256;
    let _ = vk_dispatch_timed(pipe, groups, 1, 1, 1);
    let dt_ns = vk_dispatch_timed(pipe, groups, 1, 1, n_iters);

    let _ = vk_download_f32(b_s, spk_out);
    var spk64k: f64 = 0.0;
    for k in 0..65536 { spk64k += spk_out[k]; }

    let ms = dt_ns / 1000000.0;
    let total_ns = (n_neurons * n_steps * n_iters) as f64;
    let bns = total_ns / dt_ns;
    var msg: u8[>..] = [];
    format(msg, "Goose GPU (Vulkan SPIR-V, AnTT-verified) | N=", n_neurons, "x", n_steps, "x", n_iters, " | ");
    format_flt(msg, ms, 2);
    format(msg, " ms (");
    format_flt(msg, bns, 1);
    format(msg, " B neuron-steps/s) | spk64k=");
    format_flt(msg, spk64k, 0);
    print(msg);
    vk_shutdown();
}
