// Goose GPU AnTT-Verified O(L log L) 2-for-1 Real-Packed FFT S4/Hyena SSM
// (Vulkan 1.4 SPIR-V, zero hand-written GLSL).
//
// Benchmarks B = 512 channels x L = 4,096 sequence length (8.59B direct causal FLOPs per pass)
// using 4 compiled pure-Goose Vulkan compute shaders calling AnTT-verified kernels from
// `examples/ssm_hyena/ssm_core.goose`.

import math;
import vk_compute;
import ssm_hyena_shaders;

fn host_fft_1d(re: f32[:], im: f32[:], m: i64) {
    var log2_m: i64 = 0;
    var tmp = m;
    while tmp > 1 { log2_m += 1; tmp >>= 1; }
    for i in 0..m {
        var x = i;
        var r: i64 = 0;
        for _ in 0..log2_m {
            r = (r << 1) | (x & 1);
            x >>= 1;
        }
        if i < r {
            let tr = re[i]; re[i] = re[r]; re[r] = tr;
            let ti = im[i]; im[i] = im[r]; im[r] = ti;
        }
    }
    let pi: f64 = 3.14159265358979323846;
    var half: i64 = 1;
    while half < m {
        let step = half * 2;
        let hf: f64 = half;
        let ang_step = -pi / hf;
        var base: i64 = 0;
        while base < m {
            for k in 0..half {
                let kf: f64 = k;
                let ang = ang_step * kf;
                let wr = cos(ang) as f32;
                let wi = sin(ang) as f32;
                let p = base + k;
                let q = p + half;
                let ur = re[p]; let ui = im[p];
                let qr = re[q]; let qi = im[q];
                let vr = qr * wr - qi * wi;
                let vi = qr * wi + qi * wr;
                re[p] = ur + vr; im[p] = ui + vi;
                re[q] = ur - vr; im[q] = ui - vi;
            }
            base += step;
        }
        half = step;
    }
}

fn main() {
    let n_ch: i64 = 512;
    let seq_len: i64 = 4096;
    let m: i64 = 8192;
    let n_pairs: i64 = n_ch / 2;
    let total_u = n_ch * seq_len;
    let total_h = n_ch * m;
    let total_pair = n_pairs * m;

    if vk_init() != 0 {
        print("vk_init failed\n");
        return;
    }
    vk_print_device();

    var u_host: f32[>..] = []; u_host.resize(total_u, 0.0);
    var g_host: f32[>..] = []; g_host.resize(total_u, 0.0);
    var y_host: f32[>..] = []; y_host.resize(total_u, 0.0);
    var h_time: f32[>..] = []; h_time.resize(total_u, 0.0);
    var h_spec_r: f32[>..] = []; h_spec_r.resize(total_h, 0.0);
    var h_spec_i: f32[>..] = []; h_spec_i.resize(total_h, 0.0);
    var tmp_r: f32[>..] = []; tmp_r.resize(m, 0.0);
    var tmp_i: f32[>..] = []; tmp_i.resize(m, 0.0);

    let n_ch_f: f64 = n_ch;
    for ch in 0..n_ch {
        let ch_f: f64 = ch;
        let decay: f32 = (0.95 + 0.04 * (ch_f / n_ch_f)) as f32;
        var h_val: f32 = 0.05;
        let u_off = ch * seq_len;
        for t in 0..seq_len {
            let tf: f64 = t;
            let u_val = 0.001 * (sin(0.013 * (tf + 1.0) + 0.37 * ch_f) + 0.5 * cos(0.071 * tf - 0.19 * ch_f));
            let g_val = sin(0.029 * tf + 0.53 * ch_f);
            u_host[u_off + t] = u_val as f32;
            g_host[u_off + t] = g_val as f32;
            h_time[u_off + t] = h_val;
            tmp_r[t] = h_val;
            tmp_i[t] = 0.0;
            h_val = h_val * decay;
        }
        for t in seq_len..m {
            tmp_r[t] = 0.0;
            tmp_i[t] = 0.0;
        }
        host_fft_1d(tmp_r, tmp_i, m);
        let h_off = ch * m;
        for k in 0..m {
            h_spec_r[h_off + k] = tmp_r[k];
            h_spec_i[h_off + k] = tmp_i[k];
        }
    }

    let b_u  = vk_buf_create(total_u * 4);
    let b_g  = vk_buf_create(total_u * 4);
    let b_y  = vk_buf_create(total_u * 4);
    let b_hr = vk_buf_create(total_h * 4);
    let b_hi = vk_buf_create(total_h * 4);
    let b_tr = vk_buf_create(total_pair * 4);
    let b_ti = vk_buf_create(total_pair * 4);
    let b_zr = vk_buf_create(total_pair * 4);
    let b_zi = vk_buf_create(total_pair * 4);

    vk_upload_f32(b_u, u_host);
    vk_upload_f32(b_g, g_host);
    vk_upload_f32(b_hr, h_spec_r);
    vk_upload_f32(b_hi, h_spec_i);

    let p_fwd1 = vk_pipe_create(SHADER_SSM_FWD_P1_GPU, 1, 2);
    let ro_f1: i64[1] = [b_u];
    let rw_f1: i64[2] = [b_tr, b_ti];
    vk_pipe_bind(p_fwd1, ro_f1, rw_f1);

    let p_fwd2 = vk_pipe_create(SHADER_SSM_FWD_P2_GPU, 2, 2);
    let ro_f2: i64[2] = [b_tr, b_ti];
    let rw_f2: i64[2] = [b_zr, b_zi];
    vk_pipe_bind(p_fwd2, ro_f2, rw_f2);

    let p_inv1 = vk_pipe_create(SHADER_SSM_INV_P1_GPU, 4, 2);
    let ro_i1: i64[4] = [b_zr, b_zi, b_hr, b_hi];
    let rw_i1: i64[2] = [b_tr, b_ti];
    vk_pipe_bind(p_inv1, ro_i1, rw_i1);

    let p_inv2 = vk_pipe_create(SHADER_SSM_INV_P2_GPU, 3, 1);
    let ro_i2: i64[3] = [b_tr, b_ti, b_g];
    let rw_i2: i64[1] = [b_y];
    vk_pipe_bind(p_inv2, ro_i2, rw_i2);

    for pass in 0..2 {
        let reps: i64 = if pass == 0 { 1 } else { 8 };
        vk_cmd_begin_reusable();
        for _ in 0..reps {
            vk_cmd_dispatch(p_fwd1, 32, n_pairs, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_fwd2, 32, n_pairs, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_inv1, 32, n_pairs, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_inv2, 32, n_pairs, 1); vk_cmd_barrier();
        }
        vk_cmd_end();

        if pass == 0 {
            let _ = vk_cmd_resubmit_timed();
            vk_download_f32(b_y, y_host);
            var max_err: f64 = 0.0;
            for t in 0..seq_len {
                var acc0: f64 = 0.0;
                var acc1: f64 = 0.0;
                for s in 0..(t + 1) {
                    let hv0: f64 = h_time[t - s];
                    let uv0: f64 = u_host[s];
                    acc0 += hv0 * uv0;
                    let hv1: f64 = h_time[seq_len + (t - s)];
                    let uv1: f64 = u_host[seq_len + s];
                    acc1 += hv1 * uv1;
                }
                let g0: f64 = g_host[t];
                let g1: f64 = g_host[seq_len + t];
                let y0: f64 = y_host[t];
                let y1: f64 = y_host[seq_len + t];
                let r0 = y0 - acc0 * g0;
                let d0 = if r0 < 0.0 { -r0 } else { r0 };
                let r1 = y1 - acc1 * g1;
                let d1 = if r1 < 0.0 { -r1 } else { r1 };
                if d0 > max_err { max_err = d0; }
                if d1 > max_err { max_err = d1; }
            }
            var y_sq: f64 = 0.0;
            for i in 0..total_u {
                let v: f64 = y_host[i];
                y_sq += v * v;
            }
            print("Goose GPU S4/Hyena verify: y_l2=", sqrt(y_sq), " max_err=", max_err, "\n");
        } else {
            let _ = vk_cmd_resubmit_timed();
            var best_ms: f64 = 1.0e9;
            for _ in 0..10 {
                let ns: f64 = vk_cmd_resubmit_timed();
                let ms = (ns * 1.0e-6) / 8.0;
                if ms < best_ms { best_ms = ms; }
            }
            let seq_f64: f64 = seq_len;
            let seq1_f64: f64 = seq_len + 1;
            let eq_flops = n_ch_f * seq_f64 * seq1_f64;
            let tflops = (eq_flops / (best_ms * 1.0e-3)) * 1.0e-12;
            print("Goose GPU S4/Hyena (B=512, L=4096, 2-for-1 Four-Step FFT): ",
                  best_ms, " ms/pass | ", tflops, " T eff-FLOP/s\n");
        }
    }

    vk_shutdown();
}
