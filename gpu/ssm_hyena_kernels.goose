// Idiomatic Goose GPU kernels for AnTT-Verified O(L log L) 2-for-1 Real-Packed FFT S4/Hyena SSM.
//
// Type-checked by `goose check` AND transpiled directly to Vulkan 1.4 SPIR-V via
// `goose-antt compile-gpu` using the AnTT-verified `examples/ssm_hyena` core
// (`ssm_cmul_re`, `ssm_cmul_im`, `ssm_bfly_add`, `ssm_bfly_sub`, `ssm_hyena_gate`,
// `ssm_causal_mask`). Zero hand-written GLSL.
//
// Four-Step Cooley-Tukey decomposition for M = 2L = 8,192 = 64 x 128 across B = 512 channels
// (256 real-packed pairs x L = 4,096 tokens = 8.59B direct causal FLOPs).

import math;
import gpu_lang;
import ssm_core from "../examples/ssm_hyena";

// Pass 1: Causal 2-for-1 load (u0 + i*u1) + 64-pt column forward FFT + Four-Step twiddle.
// Dispatch: (32, 256, 1) workgroups x 256 threads (4 columns of 64 per WG, 256 channel pairs).
fn ssm_fwd_p1_gpu(
    buf_tr: f32[:],        // [256 * 8192] intermediate real (k1 * 128 + n2)
    buf_ti: f32[:],        // [256 * 8192] intermediate imag
    u_buf: const f32[:],   // [512 * 4096] input signals
) {
    gpu_workgroup(256, 1, 1);
    var s_re: f32[256] = [0.0; 256];
    var s_im: f32[256] = [0.0; 256];

    let wg_x: u32 = gpu_wg_x();
    let pair: u32 = gpu_wg_y();
    let lid: u32 = gpu_lx();
    let c: u32 = lid >> 6;
    let n1: u32 = lid & 63;
    let n2: u32 = wg_x * 4 + c;
    let base: u32 = c * 64;

    // 6-bit reversal of n1
    let br6: u32 = ((n1 & 1) << 5) | ((n1 & 2) << 3) | ((n1 & 4) << 1)
                 | ((n1 & 8) >> 1) | ((n1 & 16) >> 3) | ((n1 & 32) >> 5);
    let t: u32 = n1 * 128 + n2;
    let ch0: u32 = pair * 2;
    let ch1: u32 = ch0 + 1;
    var vr0: f32 = 0.0;
    var vi0: f32 = 0.0;
    if ssm_causal_mask(t as f32, 4096.0) {
        vr0 = u_buf[ch0 * 4096 + t];
        vi0 = u_buf[ch1 * 4096 + t];
    }
    s_re[base + br6] = vr0;
    s_im[base + br6] = vi0;
    gpu_barrier();

    // 6-stage radix-2 forward FFT (len = 64)
    var half: u32 = 1;
    while half < 64 {
        if (n1 & half) == 0 {
            let p: u32 = base + n1;
            let q: u32 = p + half;
            let k: u32 = n1 & (half - 1);
            let ang: f32 = -3.141592653589793 * (k as f32) / (half as f32);
            let wr: f32 = cos(ang);
            let wi: f32 = sin(ang);
            let ur: f32 = s_re[p];
            let ui: f32 = s_im[p];
            let qr: f32 = s_re[q];
            let qi: f32 = s_im[q];
            let vr: f32 = ssm_cmul_re(qr, qi, wr, wi);
            let vi: f32 = ssm_cmul_im(qr, qi, wr, wi);
            s_re[p] = ssm_bfly_add(ur, vr);
            s_im[p] = ssm_bfly_add(ui, vi);
            s_re[q] = ssm_bfly_sub(ur, vr);
            s_im[q] = ssm_bfly_sub(ui, vi);
        }
        gpu_barrier();
        half = half * 2;
    }

    // Four-Step twiddle W_8192^(k1 * n2) where k1 = n1
    let xr: f32 = s_re[base + n1];
    let xi: f32 = s_im[base + n1];
    let tang: f32 = -0.0007669903939428206 * ((n1 * n2) as f32);
    let tr: f32 = cos(tang);
    let ti: f32 = sin(tang);
    let out_idx: u32 = pair * 8192 + n1 * 128 + n2;
    buf_tr[out_idx] = ssm_cmul_re(xr, xi, tr, ti);
    buf_ti[out_idx] = ssm_cmul_im(xr, xi, tr, ti);
}

// Pass 2: 128-pt row forward FFT -> natural frequency order Z[pair * 8192 + k2 * 64 + k1].
// Dispatch: (32, 256, 1) workgroups x 256 threads (2 rows of 128 per WG).
fn ssm_fwd_p2_gpu(
    buf_zr: f32[:],          // [256 * 8192] spectrum Z real
    buf_zi: f32[:],          // [256 * 8192] spectrum Z imag
    buf_tr: const f32[:],    // [256 * 8192] intermediate real
    buf_ti: const f32[:],    // [256 * 8192] intermediate imag
) {
    gpu_workgroup(256, 1, 1);
    var s_re: f32[256] = [0.0; 256];
    var s_im: f32[256] = [0.0; 256];

    let wg_x: u32 = gpu_wg_x();
    let pair: u32 = gpu_wg_y();
    let lid: u32 = gpu_lx();
    let r: u32 = lid >> 7;
    let n2: u32 = lid & 127;
    let k1: u32 = wg_x * 2 + r;
    let base: u32 = r * 128;

    // 7-bit reversal of n2
    let br7: u32 = ((n2 & 1) << 6) | ((n2 & 2) << 4) | ((n2 & 4) << 2)
                 | (n2 & 8)
                 | ((n2 & 16) >> 2) | ((n2 & 32) >> 4) | ((n2 & 64) >> 6);
    let in_idx: u32 = pair * 8192 + k1 * 128 + n2;
    s_re[base + br7] = buf_tr[in_idx];
    s_im[base + br7] = buf_ti[in_idx];
    gpu_barrier();

    // 7-stage radix-2 forward FFT (len = 128)
    var half: u32 = 1;
    while half < 128 {
        if (n2 & half) == 0 {
            let p: u32 = base + n2;
            let q: u32 = p + half;
            let k: u32 = n2 & (half - 1);
            let ang: f32 = -3.141592653589793 * (k as f32) / (half as f32);
            let wr: f32 = cos(ang);
            let wi: f32 = sin(ang);
            let ur: f32 = s_re[p];
            let ui: f32 = s_im[p];
            let qr: f32 = s_re[q];
            let qi: f32 = s_im[q];
            let vr: f32 = ssm_cmul_re(qr, qi, wr, wi);
            let vi: f32 = ssm_cmul_im(qr, qi, wr, wi);
            s_re[p] = ssm_bfly_add(ur, vr);
            s_im[p] = ssm_bfly_add(ui, vi);
            s_re[q] = ssm_bfly_sub(ur, vr);
            s_im[q] = ssm_bfly_sub(ui, vi);
        }
        gpu_barrier();
        half = half * 2;
    }

    // Write natural frequency order k = k2 * 64 + k1 (where k2 = n2)
    let out_idx: u32 = pair * 8192 + n2 * 64 + k1;
    buf_zr[out_idx] = s_re[base + n2];
    buf_zi[out_idx] = s_im[base + n2];
}

// Pass 3 (FUSED): Hermitian unpack + spectral multiply by cached H0/H1 + 1/M scale +
// re-pack W = Y0 + i*Y1 + 64-pt column inverse FFT + Four-Step inverse twiddle.
// Dispatch: (32, 256, 1) workgroups x 256 threads (4 columns of 64 per WG).
fn ssm_inv_p1_gpu(
    buf_tr: f32[:],          // [256 * 8192] intermediate real (t1 * 128 + a2)
    buf_ti: f32[:],          // [256 * 8192] intermediate imag
    buf_zr: const f32[:],    // [256 * 8192] spectrum Z real
    buf_zi: const f32[:],    // [256 * 8192] spectrum Z imag
    h_spec_r: const f32[:],  // [512 * 8192] cached filter spectrum real
    h_spec_i: const f32[:],  // [512 * 8192] cached filter spectrum imag
) {
    gpu_workgroup(256, 1, 1);
    var s_re: f32[256] = [0.0; 256];
    var s_im: f32[256] = [0.0; 256];

    let wg_x: u32 = gpu_wg_x();
    let pair: u32 = gpu_wg_y();
    let lid: u32 = gpu_lx();
    let c: u32 = lid >> 6;
    let a1: u32 = lid & 63;
    let a2: u32 = wg_x * 4 + c;
    let base: u32 = c * 64;

    let k: u32 = a1 * 128 + a2;
    let km: u32 = (8192 - k) & 8191;
    let p_off: u32 = pair * 8192;
    let zrk: f32 = buf_zr[p_off + k];
    let zik: f32 = buf_zi[p_off + k];
    let zrm: f32 = buf_zr[p_off + km];
    let zim: f32 = buf_zi[p_off + km];

    let u0r: f32 = 0.5 * (zrk + zrm);
    let u0i: f32 = 0.5 * (zik - zim);
    let u1r: f32 = 0.5 * (zik + zim);
    let u1i: f32 = 0.5 * (zrm - zrk);

    let h0_idx: u32 = (pair * 2) * 8192 + k;
    let h1_idx: u32 = (pair * 2 + 1) * 8192 + k;
    let inv_m: f32 = 0.0001220703125; // exact 1.0 / 8192.0 = 2^-13
    let y0r: f32 = ssm_cmul_re(u0r, u0i, h_spec_r[h0_idx], h_spec_i[h0_idx]) * inv_m;
    let y0i: f32 = ssm_cmul_im(u0r, u0i, h_spec_r[h0_idx], h_spec_i[h0_idx]) * inv_m;
    let y1r: f32 = ssm_cmul_re(u1r, u1i, h_spec_r[h1_idx], h_spec_i[h1_idx]) * inv_m;
    let y1i: f32 = ssm_cmul_im(u1r, u1i, h_spec_r[h1_idx], h_spec_i[h1_idx]) * inv_m;

    let br6: u32 = ((a1 & 1) << 5) | ((a1 & 2) << 3) | ((a1 & 4) << 1)
                 | ((a1 & 8) >> 1) | ((a1 & 16) >> 3) | ((a1 & 32) >> 5);
    s_re[base + br6] = y0r - y1i;
    s_im[base + br6] = y0i + y1r;
    gpu_barrier();

    // 6-stage radix-2 inverse FFT (len = 64, +ang)
    var half: u32 = 1;
    while half < 64 {
        if (a1 & half) == 0 {
            let p: u32 = base + a1;
            let q: u32 = p + half;
            let kk: u32 = a1 & (half - 1);
            let ang: f32 = 3.141592653589793 * (kk as f32) / (half as f32);
            let wr: f32 = cos(ang);
            let wi: f32 = sin(ang);
            let ur: f32 = s_re[p];
            let ui: f32 = s_im[p];
            let qr: f32 = s_re[q];
            let qi: f32 = s_im[q];
            let vr: f32 = ssm_cmul_re(qr, qi, wr, wi);
            let vi: f32 = ssm_cmul_im(qr, qi, wr, wi);
            s_re[p] = ssm_bfly_add(ur, vr);
            s_im[p] = ssm_bfly_add(ui, vi);
            s_re[q] = ssm_bfly_sub(ur, vr);
            s_im[q] = ssm_bfly_sub(ui, vi);
        }
        gpu_barrier();
        half = half * 2;
    }

    // Four-Step inverse twiddle W_8192^(-t1 * a2) where t1 = a1
    let xr: f32 = s_re[base + a1];
    let xi: f32 = s_im[base + a1];
    let tang: f32 = 0.0007669903939428206 * ((a1 * a2) as f32);
    let tr: f32 = cos(tang);
    let ti: f32 = sin(tang);
    let out_idx: u32 = pair * 8192 + a1 * 128 + a2;
    buf_tr[out_idx] = ssm_cmul_re(xr, xi, tr, ti);
    buf_ti[out_idx] = ssm_cmul_im(xr, xi, tr, ti);
}

// Pass 4 (FUSED): 128-pt row inverse FFT + causal truncation + Hyena multiplicative output gate.
// Dispatch: (32, 256, 1) workgroups x 256 threads (2 rows of 128 per WG).
fn ssm_inv_p2_gpu(
    y_buf: f32[:],           // [512 * 4096] gated causal outputs
    buf_tr: const f32[:],    // [256 * 8192] intermediate real
    buf_ti: const f32[:],    // [256 * 8192] intermediate imag
    g_buf: const f32[:],     // [512 * 4096] Hyena gates
) {
    gpu_workgroup(256, 1, 1);
    var s_re: f32[256] = [0.0; 256];
    var s_im: f32[256] = [0.0; 256];

    let wg_x: u32 = gpu_wg_x();
    let pair: u32 = gpu_wg_y();
    let lid: u32 = gpu_lx();
    let r: u32 = lid >> 7;
    let a2: u32 = lid & 127;
    let t1: u32 = wg_x * 2 + r;
    let base: u32 = r * 128;

    let br7: u32 = ((a2 & 1) << 6) | ((a2 & 2) << 4) | ((a2 & 4) << 2)
                 | (a2 & 8)
                 | ((a2 & 16) >> 2) | ((a2 & 32) >> 4) | ((a2 & 64) >> 6);
    let in_idx: u32 = pair * 8192 + t1 * 128 + a2;
    s_re[base + br7] = buf_tr[in_idx];
    s_im[base + br7] = buf_ti[in_idx];
    gpu_barrier();

    // 7-stage radix-2 inverse FFT (len = 128, +ang)
    var half: u32 = 1;
    while half < 128 {
        if (a2 & half) == 0 {
            let p: u32 = base + a2;
            let q: u32 = p + half;
            let kk: u32 = a2 & (half - 1);
            let ang: f32 = 3.141592653589793 * (kk as f32) / (half as f32);
            let wr: f32 = cos(ang);
            let wi: f32 = sin(ang);
            let ur: f32 = s_re[p];
            let ui: f32 = s_im[p];
            let qr: f32 = s_re[q];
            let qi: f32 = s_im[q];
            let vr: f32 = ssm_cmul_re(qr, qi, wr, wi);
            let vi: f32 = ssm_cmul_im(qr, qi, wr, wi);
            s_re[p] = ssm_bfly_add(ur, vr);
            s_im[p] = ssm_bfly_add(ui, vi);
            s_re[q] = ssm_bfly_sub(ur, vr);
            s_im[q] = ssm_bfly_sub(ui, vi);
        }
        gpu_barrier();
        half = half * 2;
    }

    // Time index t = t2 * 64 + t1 (where t2 = a2). Truncate causally and apply Hyena gate.
    let t: u32 = a2 * 64 + t1;
    if ssm_causal_mask(t as f32, 4096.0) {
        let idx0: u32 = (pair * 2) * 4096 + t;
        let idx1: u32 = (pair * 2 + 1) * 4096 + t;
        y_buf[idx0] = ssm_hyena_gate(s_re[base + a2], g_buf[idx0]);
        y_buf[idx1] = ssm_hyena_gate(s_im[base + a2], g_buf[idx1]);
    }
}
