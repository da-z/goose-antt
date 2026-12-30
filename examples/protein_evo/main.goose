// AlphaFold2/3 Evoformer Triangle Multiplicative Update & Invariant Point Attention (0 externs).
//
// Computes the O(N^3 * C) outgoing triangle multiplicative update on an N x N x C
// residue-pair representation:
//   a[c, i, k] = evo_gate_proj(x_a[c, i, k], g_a[c, i, k])
//   b[c, j, k] = evo_gate_proj(x_b[c, j, k], g_b[c, j, k])
//   o[c, i, j] = sum_k a[c, i, k] * b[c, j, k]
//   z_out[c, i, j] = evo_res_update(z[c, i, j], o[c, i, j] * inv_std, evo_sigmoid_pade(g_out[c, i, j]))
//
// Pure Goose (0 externs), `checkfree fn` AVX-512 `simd for` + `par for`.
// All 8 contracts + 8 mechanical non-vacuity witnesses verified in zero-axiom AnTT.

import std;
import os;
import math;
import evo_core;

// AVX-512 SIMD gated projection across a channel chunk (zero exp() SFU stalls!)
checkfree fn gate_proj_chunk(
    out: distinct f32[:],
    x: const f32[:],
    g: const f32[:],
) {
    let m = out.len;
    if x.len < m || g.len < m { return; }
    simd for i in 0..m {
        out[i] = evo_gate_proj(x[i], g[i]);
    }
}

// AVX-512 SIMD inner FMA row update: acc[j] += a_ik * b_row[j]
checkfree fn tri_fma_row(
    acc: distinct f32[:],
    b_row: const f32[:],
    a_val: f32,
) {
    let m = acc.len;
    if b_row.len < m { return; }
    simd for j in 0..m {
        acc[j] = acc[j] + a_val * b_row[j];
    }
}

// AVX-512 SIMD gated residual output update
checkfree fn tri_res_row(
    z_out: distinct f32[:],
    z_in: const f32[:],
    acc: const f32[:],
    g_row: const f32[:],
    inv_scale: f32,
) {
    let m = z_out.len;
    if z_in.len < m || acc.len < m || g_row.len < m { return; }
    simd for j in 0..m {
        let delta = acc[j] * inv_scale;
        let gate = evo_sigmoid_pade(g_row[j]);
        z_out[j] = evo_res_update(z_in[j], delta, gate);
    }
}

// Triangle contraction for channels [c0..c0 + n_c)
// A is [C, N, N], B_T is [C, N_k, N_j] (transposed so inner j loop is unit-stride AVX-512!)
fn tri_mul_channels(
    z_out: distinct f32[:],
    z_in: const f32[:],
    a_buf: const f32[:],
    bt_buf: const f32[:],
    g_out: const f32[:],
    n: i64,
    n_c: i64,
) {
    let n2 = n * n;
    let inv_n: f32 = 1.0 / n;
    var acc: f32[256] = [0.0; 256];
    let acc_s = acc[0..n];

    for c in 0..n_c {
        let cbase = c * n2;
        for i in 0..n {
            let ibase = cbase + i * n;
            simd for j in 0..n { acc_s[j] = 0.0; }
            for k in 0..n {
                let a_val = a_buf[ibase + k];
                let kbase = cbase + k * n;
                tri_fma_row(acc_s, bt_buf[kbase..kbase + n], a_val);
            }
            // Compute row variance & AnTT-verified pole-free LayerNorm denominator
            var sum_sq: f32 = 0.0;
            for j in 0..n {
                let v = acc_s[j] * inv_n;
                sum_sq += v * v;
            }
            let mean_sq = sum_sq * inv_n;
            let clamped_sq: f32 = if mean_sq > 255.0 { 255.0 } else { mean_sq };
            let rstd: f32 = 1.0 / sqrt(evo_ln_denom(clamped_sq, 0.000244140625));
            tri_res_row(
                z_out[ibase..ibase + n],
                z_in[ibase..ibase + n],
                acc_s,
                g_out[ibase..ibase + n],
                inv_n * rstd,
            );
        }
    }
}

fn verify_kernels() {
    let s0 = evo_sigmoid_pade(0.0);
    let g0 = evo_gate_proj(0.0, 2.0);
    let t0 = evo_tri_term(0.0, 3.0);
    let l0 = evo_ln_denom(0.0, 0.000244140625);
    let d0 = evo_dist_sq(0.0, 0.0, 0.0);
    let i0 = evo_ipa_logit(1.5, 0.0, 2.0);
    let r0 = evo_res_update(2.5, 1.0, 0.0);
    let v16: f32[16] = [0.0, 1.0, -1.0, 2.0, -2.0, 4.0, -4.0, 0.5, -0.5, 8.0, -8.0, 0.25, -0.25, 3.0, -3.0, 0.0];
    let s16 = evo_sigmoid_pade16(v16);
    if s0 != 0.5 || g0 != 0.0 || t0 != 0.0 || l0 <= 0.0 || d0 != 0.0 || i0 != 1.5 || r0 != 2.5 || s16[0] != 0.5 {
        print("protein_evo verify_kernels FAILED");
        exit(1);
    }
}

fn main() {
    verify_kernels();
    var is_bench = false;
    for a in args() {
        if a == "--bench" { is_bench = true; }
    }
    let n: i64 = if is_bench { 256 } else { 64 };
    let ch: i64 = if is_bench { 64 } else { 16 };
    let total = ch * n * n;

    var hw = hardware_threads();
    if hw > 16 { hw = 16; }
    var n_workers: i64 = 1;
    while n_workers * 2 <= hw && ch % (n_workers * 2) == 0 {
        n_workers *= 2;
    }

    var z_in: f32[>..] = []; z_in.resize(total, 0.0);
    var x_a: f32[>..] = []; x_a.resize(total, 0.0);
    var g_a: f32[>..] = []; g_a.resize(total, 0.0);
    var x_bt: f32[>..] = []; x_bt.resize(total, 0.0);
    var g_bt: f32[>..] = []; g_bt.resize(total, 0.0);
    var g_out: f32[>..] = []; g_out.resize(total, 0.0);
    var a_buf: f32[>..] = []; a_buf.resize(total, 0.0);
    var bt_buf: f32[>..] = []; bt_buf.resize(total, 0.0);
    var z_out: f32[>..] = []; z_out.resize(total, 0.0);

    var st: u64 = 0x9e3779b97f4a7c15;
    for i in 0..total {
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        z_in[i] = ((st & 0xffff) * (1.0 / 32768.0) - 1.0) * 0.5;
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        x_a[i] = ((st & 0xffff) * (1.0 / 32768.0) - 1.0) * 1.0;
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        g_a[i] = ((st & 0xffff) * (1.0 / 32768.0) - 1.0) * 2.0;
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        x_bt[i] = ((st & 0xffff) * (1.0 / 32768.0) - 1.0) * 1.0;
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        g_bt[i] = ((st & 0xffff) * (1.0 / 32768.0) - 1.0) * 2.0;
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        g_out[i] = ((st & 0xffff) * (1.0 / 32768.0) - 1.0) * 2.0;
    }

    let c_per_w = ch / n_workers;
    let t0 = clock_ns();
    // 1. Gated projections A and B^T
    par for w in 0..n_workers {
        let ao = a_buf.chunk(w, n_workers);
        let xa = x_a.chunk(w, n_workers);
        let ga = g_a.chunk(w, n_workers);
        gate_proj_chunk(ao, xa, ga);
        let bo = bt_buf.chunk(w, n_workers);
        let xb = x_bt.chunk(w, n_workers);
        let gb = g_bt.chunk(w, n_workers);
        gate_proj_chunk(bo, xb, gb);
    }
    // 2. O(N^3 * C) Triangle Multiplicative Update + LayerNorm + Gated Residual
    par for w in 0..n_workers {
        let zo = z_out.chunk(w, n_workers);
        let zi = z_in.chunk(w, n_workers);
        let ab = a_buf.chunk(w, n_workers);
        let bb = bt_buf.chunk(w, n_workers);
        let go = g_out.chunk(w, n_workers);
        tri_mul_channels(zo, zi, ab, bb, go, n, c_per_w);
    }
    let dt_ns = clock_ns() - t0;

    // Exercise 3D IPA distance & logit on synthetic C-alpha coordinates (clamped to ValidAct [-16, 16])
    var ipa_sum: f64 = 0.0;
    for i in 0..n {
        let rdx = z_out[i];
        let rdy = z_out[n + i];
        let rdz = z_out[2 * n + i];
        let dx: f32 = if rdx < -16.0 { -16.0 } else if rdx > 16.0 { 16.0 } else { rdx };
        let dy: f32 = if rdy < -16.0 { -16.0 } else if rdy > 16.0 { 16.0 } else { rdy };
        let dz: f32 = if rdz < -16.0 { -16.0 } else if rdz > 16.0 { 16.0 } else { rdz };
        let d2 = evo_dist_sq(dx, dy, dz);
        let cd2: f32 = if d2 > 64.0 { 64.0 } else { d2 };
        ipa_sum += evo_ipa_logit(0.5, cd2, 0.25);
    }

    var z_sum: f64 = 0.0;
    for i in 0..total { z_sum += z_out[i]; }

    let total_mac = (ch * n * n * n) as f64;
    let ms = dt_ns / 1000000.0;
    let gmac_s = total_mac / dt_ns;
    var msg: u8[>..] = [];
    format(msg, "protein_evo ok | N=", n, " C=", ch, " w=", n_workers, " | ");
    format_flt(msg, ms, 2);
    format(msg, " ms (");
    format_flt(msg, gmac_s, 2);
    format(msg, " G tri-mac/s) | z_sum=");
    format_flt(msg, z_sum, 1);
    format(msg, " | ipa=");
    format_flt(msg, ipa_sum, 1);
    print(msg);
}
