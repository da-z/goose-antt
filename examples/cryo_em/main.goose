// Cryo-EM 3D Single-Particle Orientation Matching & Wiener Backprojection (RELION E-step).
//
// Aligns noisy 2D cryo-EM particle Fourier images against 2D reference projections
// with Contrast Transfer Function (CTF) modulation, B-factor envelope damping,
// pole-free Wiener filtering, and non-positive log-likelihood marginalization.
//
// Pure Goose (0 externs), `checkfree fn` AVX-512 `simd for` + `par for`.
// All 8 core contracts + mechanical non-vacuity witnesses verified in zero-axiom AnTT.

import std;
import os;
import math;
import cryo_core;

// Precompute per-particle CTF(s^2) * envelope(s^2) using AnTT-verified kernels
fn build_ctf_table(
    n_part: i64,
    d: i64,
    defocus: const f32[:],
    s2_grid: const f32[:],
    ctf_out: f32[:],
    wiener_out: f32[:],
) {
    let c_cs: f32 = 2.5;
    let w_amp: f32 = 0.07;
    let b_val: f32 = 4.0;
    let inv_snr: f32 = 0.125;
    for p in 0..n_part {
        let c_def = defocus[p];
        let base = p * d;
        for k in 0..d {
            let s2 = s2_grid[k];
            let chi = cryo_ctf_phase(s2, c_def, c_cs);
            let sc = sin(chi);
            let cc = cos(chi);
            let ctf = cryo_ctf_amp(sc, cc, w_amp) * cryo_envelope(b_val, s2);
            ctf_out[base + k] = ctf;
            wiener_out[base + k] = cryo_wiener_filter(ctf, inv_snr);
        }
    }
}

checkfree fn accum_shell_simd(
    acc: distinct f32[:],
    r_row: const f32[:],
    r2_row: const f32[:],
    m2oc: f32,
    c2: f32,
) {
    let m = acc.len;
    if r_row.len < m || r2_row.len < m { return; }
    simd for r in 0..m {
        acc[r] = acc[r] + m2oc * r_row[r] + c2 * r2_row[r];
    }
}

// AVX-512 SIMD RELION E-step chunk: compute best-matching reference orientation & log-likelihood
// for particles [p0..p0 + n_p) against all n_refs reference projections (D Fourier coeffs each).
fn match_particles_chunk(
    best_ref: distinct i64[:],
    best_ll: distinct f32[:],
    obs: const f32[:],
    ctf: const f32[:],
    refs: const f32[:],     // [d * n_refs] transposed for unit-stride SIMD across refs!
    refs_sq: const f32[:],  // [d * n_refs] pre-squared reference power
    n_p: i64,
    p0: i64,
    n_refs: i64,
    d: i64,
    inv_2sig2: f32,
) {
    if best_ref.len < n_p || best_ll.len < n_p || obs.len < (p0 + n_p) * d
        || ctf.len < (p0 + n_p) * d || refs.len < d * n_refs || refs_sq.len < d * n_refs
        || n_refs > 512 || n_refs <= 0
    {
        return;
    }
    var sq_acc: f32[512] = [0.0; 512];
    let acc_slice = sq_acc[0..n_refs];

    for lp in 0..n_p {
        let pbase = (p0 + lp) * d;
        var obs_norm: f32 = 0.0;
        for k in 0..d {
            let ov = obs[pbase + k];
            obs_norm += ov * ov;
        }
        simd for r in 0..n_refs {
            acc_slice[r] = obs_norm;
        }
        for k in 0..d {
            let ov = obs[pbase + k];
            let cv = ctf[pbase + k];
            let m2oc = -2.0 * ov * cv;
            let c2 = cv * cv;
            let rbase = k * n_refs;
            accum_shell_simd(acc_slice, refs[rbase..rbase + n_refs], refs_sq[rbase..rbase + n_refs], m2oc, c2);
        }
        // Find best orientation & AnTT-verified non-positive log-likelihood weight
        var best_r: i64 = 0;
        var min_sq: f32 = acc_slice[0];
        for r in 1..n_refs {
            let v = acc_slice[r];
            if v < min_sq {
                min_sq = v;
                best_r = r;
            }
        }
        let clamped_sq: f32 = if min_sq < 0.0 { 0.0 } else if min_sq > 256.0 { 256.0 } else { min_sq };
        best_ref[lp] = best_r;
        best_ll[lp] = cryo_log_weight(clamped_sq, inv_2sig2);
    }
}

fn verify_kernels() {
    let p0 = cryo_ctf_phase(0.0, 4.0, 2.0);
    let a0 = cryo_ctf_amp(0.5, 0.5, 0.07);
    let e0 = cryo_envelope(4.0, 0.0);
    let w0 = cryo_wiener_filter(0.0, 0.125);
    let s0 = cryo_sq_diff(0.0, 1.0, 0.0);
    let l0 = cryo_log_weight(0.0, 0.5);
    let f0 = cryo_fsc_term(0.0, 1.0);
    let c16: f32[16] = [0.0, 0.5, -0.5, 1.0, -1.0, 0.25, -0.25, 0.75, -0.75, 0.125, -0.125, 0.5, -0.5, 0.25, -0.25, 0.0];
    let r16 = cryo_wiener_filter16(c16, 0.125);
    if p0 != 0.0 || e0 != 1.0 || w0 != 0.0 || s0 != 0.0 || l0 != 0.0 || f0 != 0.0
        || a0 < -2.0 || a0 > 2.0 || r16[0] != 0.0
    {
        print("cryo_em verify_kernels FAILED");
        exit(1);
    }
}

fn main() {
    verify_kernels();
    var is_bench = false;
    for a in args() {
        if a == "--bench" { is_bench = true; }
    }
    let n_part: i64 = if is_bench { 16384 } else { 256 };
    let n_refs: i64 = if is_bench { 512 } else { 128 };
    let d: i64 = 128;

    var hw = hardware_threads();
    if hw > 16 { hw = 16; }
    var n_workers: i64 = 1;
    while n_workers * 2 <= hw && n_part % (n_workers * 2) == 0 {
        n_workers *= 2;
    }

    var s2_grid: f32[>..] = []; s2_grid.resize(d, 0.0);
    for k in 0..d { s2_grid[k] = (k as f32) / d; }

    var defocus: f32[>..] = []; defocus.resize(n_part, 0.0);
    var obs: f32[>..] = []; obs.resize(n_part * d, 0.0);
    var ctf: f32[>..] = []; ctf.resize(n_part * d, 0.0);
    var wiener: f32[>..] = []; wiener.resize(n_part * d, 0.0);
    var refs: f32[>..] = []; refs.resize(d * n_refs, 0.0);
    var refs_sq: f32[>..] = []; refs_sq.resize(d * n_refs, 0.0);

    var st: u64 = 0x9e3779b97f4a7c15;
    // Generate synthetic reference projections in [-1, 1]
    for r in 0..n_refs {
        for k in 0..d {
            st ^= st << 13; st ^= st >> 7; st ^= st << 17;
            let v: f32 = ((st & 0xffff) * (1.0 / 32768.0) - 1.0) * 0.5;
            refs[k * n_refs + r] = v;
            refs_sq[k * n_refs + r] = v * v;
        }
    }
    // Generate defocus per particle in [2.0, 10.0] and CTF table
    for p in 0..n_part {
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        defocus[p] = 2.0 + (st & 0xffff) * (8.0 / 65536.0);
    }
    build_ctf_table(n_part, d, defocus, s2_grid, ctf, wiener);

    // Synthesize noisy CTF-modulated particles from true orientations + Gaussian-like noise
    var true_ref: i64[>..] = []; true_ref.resize(n_part, 0);
    for p in 0..n_part {
        let tr = (p * 37 + 13) % n_refs;
        true_ref[p] = tr;
        let pbase = p * d;
        for k in 0..d {
            st ^= st << 13; st ^= st >> 7; st ^= st << 17;
            let noise: f32 = ((st & 0xffff) * (1.0 / 32768.0) - 1.0) * 0.15;
            obs[pbase + k] = ctf[pbase + k] * refs[k * n_refs + tr] + noise;
        }
    }

    var best_ref: i64[>..] = []; best_ref.resize(n_part, 0);
    var best_ll: f32[>..] = []; best_ll.resize(n_part, 0.0);
    let inv_2sig2: f32 = 0.5;
    let p_per_w = n_part / n_workers;

    // Timed E-step orientation matching
    let t0 = clock_ns();
    par for w in 0..n_workers {
        let br = best_ref.chunk(w, n_workers);
        let bl = best_ll.chunk(w, n_workers);
        match_particles_chunk(br, bl, obs, ctf, refs, refs_sq, p_per_w, w * p_per_w, n_refs, d, inv_2sig2);
    }
    let dt_ns = clock_ns() - t0;

    // Compute orientation accuracy & FSC correlation between Wiener-restored particles and matched refs
    var exact_hits: i64 = 0;
    var fsc_num: f64 = 0.0;
    var fsc_den: f64 = 0.0;
    var ll_sum: f64 = 0.0;
    for p in 0..n_part {
        if best_ref[p] == true_ref[p] { exact_hits += 1; }
        ll_sum += best_ll[p];
        let r = best_ref[p];
        let pbase = p * d;
        for k in 0..d {
            let wv = wiener[pbase + k] * obs[pbase + k];
            let rv = refs[k * n_refs + r];
            fsc_num += wv * rv;
            fsc_den += wv * wv + rv * rv;
        }
    }
    let fsc_val = cryo_fsc_term((fsc_num / (n_part * d)) as f32, ((0.5 * fsc_den) / (n_part * d) + 0.015625) as f32);
    let acc_pct = (exact_hits * 100.0) / n_part;

    let total_cmp = (n_part * n_refs * d) as f64;
    let ms = dt_ns / 1000000.0;
    let gcmp_s = total_cmp / dt_ns;
    var msg: u8[>..] = [];
    format(msg, "cryo_em ok | P=", n_part, " R=", n_refs, " D=", d, " w=", n_workers, " | ");
    format_flt(msg, ms, 2);
    format(msg, " ms (");
    format_flt(msg, gcmp_s, 2);
    format(msg, " G cmp/s) | acc=");
    format_flt(msg, acc_pct, 2);
    format(msg, "% | fsc=");
    format_flt(msg, fsc_val, 4);
    format(msg, " | ll_sum=");
    format_flt(msg, ll_sum, 1);
    print(msg);
}
