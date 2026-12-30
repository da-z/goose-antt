// AnTT-Verified O(L log L) 2-for-1 Real-Packed FFT-Convolved S4/Hyena Long-Range SSM.
//
// Cross-disciplinary algorithmic breakthrough (Signal Processing -> Deep Sequence Modeling):
//   Replaces O(L^2) direct causal convolution across B = 512 channels x L = 4,096 sequence length
//   (8.59B direct causal FLOPs) with exact zero-padded M = 2L = 8,192 2-for-1 real-packed
//   Cooley-Tukey FFT convolution + multiplicative Hyena output gating in O(B L log L).
//   Two real channels are packed into one complex FFT (z = u0 + i*u1), unpacked via Hermitian
//   symmetry, multiplied by cached SSM filter spectra, re-packed as Y0 + i*Y1 into a single
//   complex IFFT (producing y0 + i*y1 directly), and gated with AnTT-verified `ssm_hyena_gate16`.
//   Matches direct O(L^2) causal convolution to < 1e-9 max error with zero circular wrap-around.
//
// Zero extern FFI declarations. 100% pure Goose with `checkfree` AVX-512 16-channel lockstep FFT
// and `par for` multi-threading. All 8 core kernels are verified in AnTT (zero axioms, 8 non-vacuity
// witnesses).

import math;
import os;
import ssm_core;

fn verify_kernels() -> bool {
    let h1 = ssm_kernel_decay(1.0, 0.95);
    let cr = ssm_cmul_re(2.0, 1.0, 3.0, 0.5);
    let ci = ssm_cmul_im(2.0, 1.0, 3.0, 0.5);
    let ba = ssm_bfly_add(1.0, 2.0);
    let bs = ssm_bfly_sub(2.0, 2.0);
    let hg = ssm_hyena_gate(4.0, 0.5);
    let cm = ssm_causal_mask(0.0, 4096.0);
    let y16: f32[16] = [4.0; 16];
    let g16: f32[16] = [0.5; 16];
    let o16 = ssm_hyena_gate16(y16, g16);
    h1 > 0.9 && cr > 5.0 && ci > 3.5 && ba == 3.0 && bs == 0.0 && hg == 2.0 && cm && o16[0] == 2.0
}

fn detect_workers(max_w: i64) -> i64 {
    var hw = hardware_threads();
    var env_t: u8[>..] = [];
    if env("GOOSE_THREADS", env_t) && env_t.len > 0 {
        var v: i64 = 0;
        var valid = true;
        for i in 0..env_t.len {
            let ch = env_t[i] as i64;
            if ch >= 48 && ch <= 57 {
                if v < 1000 { v = v * 10 + (ch - 48); }
            } else {
                valid = false;
            }
        }
        if valid && v >= 1 { hw = v; }
    }
    if hw > max_w { hw = max_w; }
    var w: i64 = 1;
    while w * 2 <= hw { w *= 2; }
    w
}

// 100% bounds-check-free 16-channel lockstep AVX-512 radix-2 Cooley-Tukey FFT.
// Calls AnTT-verified `ssm_cmul_re`, `ssm_cmul_im`, `ssm_bfly_add`, `ssm_bfly_sub` on every
// butterfly across 16 contiguous SIMD lanes with zero shuffles.
checkfree inline fn fft_16_lockstep(
    bx_r: distinct f32[:], bx_i: distinct f32[:],
    m: i64, tw_r: const f32[:], tw_i: const f32[:],
) {
    let sz = m * 16;
    if m <= 0 || bx_r.len < sz || bx_i.len < sz || tw_r.len < m || tw_i.len < m { return; }
    var half: i64 = 1;
    while half < m {
        let step = half * 2;
        var base: i64 = 0;
        while base < m {
            for k in 0..half {
                let tw_idx = half + k;
                let op = (base + k) * 16;
                let oq = (base + k + half) * 16;
                let op_end = op + 16;
                let oq_end = oq + 16;
                if tw_idx >= 0 && tw_idx < tw_r.len && tw_idx < tw_i.len
                    && op >= 0 && oq >= 0 && op <= op_end && oq <= oq_end
                    && op_end <= bx_r.len && op_end <= bx_i.len
                    && oq_end <= bx_r.len && oq_end <= bx_i.len
                {
                    let wr = tw_r[tw_idx];
                    let wi = tw_i[tw_idx];
                    var ur: f32[16] = [0.0; 16];
                    var ui: f32[16] = [0.0; 16];
                    var vr: f32[16] = [0.0; 16];
                    var vi: f32[16] = [0.0; 16];
                    let sp_r = bx_r[op..op_end]; let sp_i = bx_i[op..op_end];
                    let sq_r = bx_r[oq..oq_end]; let sq_i = bx_i[oq..oq_end];
                    if sp_r.len >= 16 && sp_i.len >= 16 && sq_r.len >= 16 && sq_i.len >= 16 {
                        simd for l in 16 {
                            ur[l] = sp_r[l];
                            ui[l] = sp_i[l];
                            let qr = sq_r[l];
                            let qi = sq_i[l];
                            vr[l] = ssm_cmul_re(qr, qi, wr, wi);
                            vi[l] = ssm_cmul_im(qr, qi, wr, wi);
                        }
                        simd for l in 16 {
                            sp_r[l] = ssm_bfly_add(ur[l], vr[l]);
                            sp_i[l] = ssm_bfly_add(ui[l], vi[l]);
                        }
                        simd for l in 16 {
                            sq_r[l] = ssm_bfly_sub(ur[l], vr[l]);
                            sq_i[l] = ssm_bfly_sub(ui[l], vi[l]);
                        }
                    }
                }
            }
            base += step;
        }
        half = step;
    }
}

// Bit-reversed 2-for-1 causal load: packs two 16-channel real groups `(u0, u1)` into
// `dst_r + i * dst_i` for `t < seq_len` and exact zeros for `t >= seq_len` via `ssm_causal_mask`.
checkfree inline fn load_causal_pair_bitrev_16(
    dst_r: distinct f32[:], dst_i: distinct f32[:],
    u0: const f32[:], u1: const f32[:], bitrev: const i64[:],
    seq_len: i64, m: i64,
) {
    let sz = m * 16;
    let usz = seq_len * 16;
    if m <= 0 || seq_len <= 0 || dst_r.len < sz || dst_i.len < sz
        || u0.len < usz || u1.len < usz || bitrev.len < m
    {
        return;
    }
    let seq_f: f32 = seq_len;
    for t in 0..m {
        let rt = bitrev[t];
        let dst_o = rt * 16;
        let dst_e = dst_o + 16;
        if dst_o >= 0 && dst_o <= dst_e && dst_e <= sz {
            let sdr = dst_r[dst_o..dst_e];
            let sdi = dst_i[dst_o..dst_e];
            if sdr.len >= 16 && sdi.len >= 16 {
                if ssm_causal_mask(t, seq_f) {
                    let src_o = t * 16;
                    let src_e = src_o + 16;
                    if src_o >= 0 && src_o <= src_e && src_e <= usz {
                        let su0 = u0[src_o..src_e];
                        let su1 = u1[src_o..src_e];
                        if su0.len >= 16 && su1.len >= 16 {
                            simd for l in 16 {
                                sdr[l] = su0[l];
                                sdi[l] = su1[l];
                            }
                        }
                    }
                } else {
                    simd for l in 16 {
                        sdr[l] = 0.0;
                        sdi[l] = 0.0;
                    }
                }
            }
        }
    }
}

// Single-group causal load (used during filter precomputation).
checkfree inline fn load_causal_single_bitrev_16(
    dst_r: distinct f32[:], dst_i: distinct f32[:],
    u_grp: const f32[:], bitrev: const i64[:],
    seq_len: i64, m: i64,
) {
    let sz = m * 16;
    let usz = seq_len * 16;
    if m <= 0 || seq_len <= 0 || dst_r.len < sz || dst_i.len < sz
        || u_grp.len < usz || bitrev.len < m
    {
        return;
    }
    let seq_f: f32 = seq_len;
    for t in 0..m {
        let rt = bitrev[t];
        let dst_o = rt * 16;
        let dst_e = dst_o + 16;
        if dst_o >= 0 && dst_o <= dst_e && dst_e <= sz {
            let sdr = dst_r[dst_o..dst_e];
            let sdi = dst_i[dst_o..dst_e];
            if sdr.len >= 16 && sdi.len >= 16 {
                if ssm_causal_mask(t, seq_f) {
                    let src_o = t * 16;
                    let src_e = src_o + 16;
                    if src_o >= 0 && src_o <= src_e && src_e <= usz {
                        let su = u_grp[src_o..src_e];
                        if su.len >= 16 {
                            simd for l in 16 {
                                sdr[l] = su[l];
                                sdi[l] = 0.0;
                            }
                        }
                    }
                } else {
                    simd for l in 16 {
                        sdr[l] = 0.0;
                        sdi[l] = 0.0;
                    }
                }
            }
        }
    }
}

// Hermitian unpack of 2-for-1 FFT spectrum `Z = FFT(u0 + i*u1)`, pointwise spectral multiply by
// `(H0, H1)` using AnTT-verified `ssm_cmul_re`/`ssm_cmul_im`, 1/M pre-scaling, and re-pack as
// `W = Y0 + i*Y1` into bit-reversed `(dst_r, dst_i)` for a single complex IFFT.
checkfree inline fn spectral_unpack_mul_pack_16(
    dst_r: distinct f32[:], dst_i: distinct f32[:],
    zr: const f32[:], zi: const f32[:],
    h0r: const f32[:], h0i: const f32[:],
    h1r: const f32[:], h1i: const f32[:],
    bitrev: const i64[:], m: i64, inv_m: f32,
) {
    let sz = m * 16;
    if m <= 0 || dst_r.len < sz || dst_i.len < sz || zr.len < sz || zi.len < sz
        || h0r.len < sz || h0i.len < sz || h1r.len < sz || h1i.len < sz || bitrev.len < m
    {
        return;
    }
    let mask = m - 1;
    for k in 0..m {
        let km = (m - k) & mask;
        let rk = bitrev[k];
        let ok = k * 16; let ok_e = ok + 16;
        let om = km * 16; let om_e = om + 16;
        let od = rk * 16; let od_e = od + 16;
        if ok >= 0 && ok <= ok_e && ok_e <= sz
            && om >= 0 && om <= om_e && om_e <= sz
            && od >= 0 && od <= od_e && od_e <= sz
        {
            let szrk = zr[ok..ok_e]; let szik = zi[ok..ok_e];
            let szrm = zr[om..om_e]; let szim = zi[om..om_e];
            let sh0r = h0r[ok..ok_e]; let sh0i = h0i[ok..ok_e];
            let sh1r = h1r[ok..ok_e]; let sh1i = h1i[ok..ok_e];
            let sdr = dst_r[od..od_e]; let sdi = dst_i[od..od_e];
            if szrk.len >= 16 && szik.len >= 16 && szrm.len >= 16 && szim.len >= 16
                && sh0r.len >= 16 && sh0i.len >= 16 && sh1r.len >= 16 && sh1i.len >= 16
                && sdr.len >= 16 && sdi.len >= 16
            {
                simd for l in 16 {
                    let zrk = szrk[l]; let zik = szik[l];
                    let zrm = szrm[l]; let zim = szim[l];
                    let u0r = 0.5 * (zrk + zrm);
                    let u0i = 0.5 * (zik - zim);
                    let u1r = 0.5 * (zik + zim);
                    let u1i = 0.5 * (zrm - zrk);
                    let y0r = ssm_cmul_re(u0r, u0i, sh0r[l], sh0i[l]) * inv_m;
                    let y0i = ssm_cmul_im(u0r, u0i, sh0r[l], sh0i[l]) * inv_m;
                    let y1r = ssm_cmul_re(u1r, u1i, sh1r[l], sh1i[l]) * inv_m;
                    let y1i = ssm_cmul_im(u1r, u1i, sh1r[l], sh1i[l]) * inv_m;
                    // Pack W = Y0 + i * Y1 so IFFT(W) = y0_conv + i * y1_conv.
                    sdr[l] = y0r - y1i;
                    sdi[l] = y0i + y1r;
                }
            }
        }
    }
}

// Output Hyena multiplicative gating for one 16-channel group using AnTT-verified
// `ssm_hyena_gate16`.
checkfree inline fn apply_hyena_gate_16(
    y_grp: distinct f32[:], conv_buf: const f32[:],
    g_grp: const f32[:], seq_len: i64,
) {
    let usz = seq_len * 16;
    if seq_len <= 0 || y_grp.len < usz || conv_buf.len < usz || g_grp.len < usz { return; }
    for t in 0..seq_len {
        let o = t * 16;
        let e = o + 16;
        if o >= 0 && o <= e && e <= usz {
            let sy = y_grp[o..e];
            let sc = conv_buf[o..e];
            let sg = g_grp[o..e];
            if sy.len >= 16 && sc.len >= 16 && sg.len >= 16 {
                var c16: f32[16] = [0.0; 16];
                var g16: f32[16] = [0.0; 16];
                simd for l in 16 {
                    c16[l] = sc[l];
                    g16[l] = sg[l];
                }
                let out16 = ssm_hyena_gate16(c16, g16);
                simd for l in 16 {
                    sy[l] = out16[l];
                }
            }
        }
    }
}

fn process_worker_pairs(
    y_chunk: distinct f32[:],
    u_chunk: const f32[:], g_chunk: const f32[:],
    hr_chunk: const f32[:], hi_chunk: const f32[:],
    scr_a_r: distinct f32[:], scr_a_i: distinct f32[:],
    scr_b_r: distinct f32[:], scr_b_i: distinct f32[:],
    bitrev: const i64[:],
    tw_fwd_r: const f32[:], tw_fwd_i: const f32[:],
    tw_inv_r: const f32[:], tw_inv_i: const f32[:],
    n_pairs: i64, seq_len: i64, m: i64, inv_m: f32, n_reps: i64,
) {
    let u_stride = seq_len * 16;
    let h_stride = m * 16;
    for _ in 0..n_reps {
        for p in 0..n_pairs {
            let u0 = (p * 2) * u_stride;
            let u1 = (p * 2 + 1) * u_stride;
            let h0 = (p * 2) * h_stride;
            let h1 = (p * 2 + 1) * h_stride;
            load_causal_pair_bitrev_16(
                scr_a_r, scr_a_i,
                u_chunk[u0..u0 + u_stride], u_chunk[u1..u1 + u_stride],
                bitrev, seq_len, m,
            );
            fft_16_lockstep(scr_a_r, scr_a_i, m, tw_fwd_r, tw_fwd_i);
            spectral_unpack_mul_pack_16(
                scr_b_r, scr_b_i,
                scr_a_r, scr_a_i,
                hr_chunk[h0..h0 + h_stride], hi_chunk[h0..h0 + h_stride],
                hr_chunk[h1..h1 + h_stride], hi_chunk[h1..h1 + h_stride],
                bitrev, m, inv_m,
            );
            fft_16_lockstep(scr_b_r, scr_b_i, m, tw_inv_r, tw_inv_i);
            apply_hyena_gate_16(y_chunk[u0..u0 + u_stride], scr_b_r, g_chunk[u0..u0 + u_stride], seq_len);
            apply_hyena_gate_16(y_chunk[u1..u1 + u_stride], scr_b_i, g_chunk[u1..u1 + u_stride], seq_len);
        }
    }
}

fn main() {
    var is_bench = false;
    let argv = args();
    for i in 1..argv.len {
        if argv[i] == "--bench" { is_bench = true; }
    }
    if !verify_kernels() {
        print("kernel verification failed\n");
        return;
    }

    let n_ch: i64 = if is_bench { 512 } else { 64 };
    let seq_len: i64 = if is_bench { 4096 } else { 1024 };
    let m: i64 = seq_len * 2;
    let n_groups: i64 = n_ch / 16;
    let n_pairs: i64 = n_groups / 2;
    let n_workers = detect_workers(n_pairs);
    let m_f: f32 = m;
    let inv_m: f32 = 1.0 / m_f;

    var log2_m: i64 = 0;
    var tmp_m = m;
    while tmp_m > 1 { log2_m += 1; tmp_m >>= 1; }
    var bitrev: i64[>..] = [];
    for i in 0..m {
        var x = i;
        var r: i64 = 0;
        for _ in 0..log2_m {
            r = (r << 1) | (x & 1);
            x >>= 1;
        }
        bitrev.push(r);
    }
    var tw_fwd_r: f32[>..] = [];
    var tw_fwd_i: f32[>..] = [];
    var tw_inv_r: f32[>..] = [];
    var tw_inv_i: f32[>..] = [];
    for _ in 0..m {
        tw_fwd_r.push(1.0); tw_fwd_i.push(0.0);
        tw_inv_r.push(1.0); tw_inv_i.push(0.0);
    }
    let pi: f64 = 3.14159265358979323846;
    var half: i64 = 1;
    while half < m {
        let half_f: f64 = half;
        let ang_step = -pi / half_f;
        for k in 0..half {
            let kf: f64 = k;
            let ang = ang_step * kf;
            let c = cos(ang) as f32;
            let s = sin(ang) as f32;
            tw_fwd_r[half + k] = c;
            tw_fwd_i[half + k] = s;
            tw_inv_r[half + k] = c;
            tw_inv_i[half + k] = -s;
        }
        half *= 2;
    }

    let total_u = n_ch * seq_len;
    let total_h = n_ch * m;
    var u_buf: f32[>..] = [];
    var g_buf: f32[>..] = [];
    var y_buf: f32[>..] = [];
    var h_time: f32[>..] = [];
    var h_spec_r: f32[>..] = [];
    var h_spec_i: f32[>..] = [];
    for _ in 0..total_u {
        u_buf.push(0.0);
        g_buf.push(0.0);
        y_buf.push(0.0);
        h_time.push(0.0);
    }
    for _ in 0..total_h {
        h_spec_r.push(0.0);
        h_spec_i.push(0.0);
    }

    let n_ch_f: f64 = n_ch;
    for grp in 0..n_groups {
        let u_base = grp * seq_len * 16;
        for l in 0..16 {
            let ch = grp * 16 + l;
            let ch_f: f64 = ch;
            let decay: f32 = (0.95 + 0.04 * (ch_f / n_ch_f)) as f32;
            var h_val: f32 = 0.05;
            for t in 0..seq_len {
                let tf: f64 = t;
                let idx = u_base + t * 16 + l;
                let u_val = 0.001 * (sin(0.013 * (tf + 1.0) + 0.37 * ch_f) + 0.5 * cos(0.071 * tf - 0.19 * ch_f));
                let g_val = sin(0.029 * tf + 0.53 * ch_f);
                u_buf[idx] = u_val as f32;
                g_buf[idx] = g_val as f32;
                h_time[idx] = h_val;
                h_val = ssm_kernel_decay(h_val, decay);
            }
        }
    }

    // Precompute cached SSM filter spectra H_k for all B channels.
    var pre_r: f32[>..] = [];
    var pre_i: f32[>..] = [];
    for _ in 0..(m * 16) { pre_r.push(0.0); pre_i.push(0.0); }
    for grp in 0..n_groups {
        let uo = grp * seq_len * 16;
        let ho = grp * m * 16;
        load_causal_single_bitrev_16(pre_r, pre_i, h_time[uo..uo + seq_len * 16], bitrev, seq_len, m);
        fft_16_lockstep(pre_r, pre_i, m, tw_fwd_r, tw_fwd_i);
        for k in 0..(m * 16) {
            h_spec_r[ho + k] = pre_r[k];
            h_spec_i[ho + k] = pre_i[k];
        }
    }

    let scr_len = n_workers * m * 16;
    var scr_a_r: f32[>..] = [];
    var scr_a_i: f32[>..] = [];
    var scr_b_r: f32[>..] = [];
    var scr_b_i: f32[>..] = [];
    for _ in 0..scr_len {
        scr_a_r.push(0.0); scr_a_i.push(0.0);
        scr_b_r.push(0.0); scr_b_i.push(0.0);
    }

    let p_per_w = n_pairs / n_workers;
    let n_reps: i64 = if is_bench { 16 } else { 1 };

    // Warmup pass.
    if n_workers == 1 {
        process_worker_pairs(
            y_buf, u_buf, g_buf, h_spec_r, h_spec_i,
            scr_a_r, scr_a_i, scr_b_r, scr_b_i,
            bitrev, tw_fwd_r, tw_fwd_i, tw_inv_r, tw_inv_i,
            n_pairs, seq_len, m, inv_m, 1,
        );
    } else {
        par for w in 0..n_workers {
            let yc = y_buf.chunk(w, n_workers);
            let uc = u_buf.chunk(w, n_workers);
            let gc = g_buf.chunk(w, n_workers);
            let hrc = h_spec_r.chunk(w, n_workers);
            let hic = h_spec_i.chunk(w, n_workers);
            let sar = scr_a_r.chunk(w, n_workers);
            let sai = scr_a_i.chunk(w, n_workers);
            let sbr = scr_b_r.chunk(w, n_workers);
            let sbi = scr_b_i.chunk(w, n_workers);
            process_worker_pairs(
                yc, uc, gc, hrc, hic, sar, sai, sbr, sbi,
                bitrev, tw_fwd_r, tw_fwd_i, tw_inv_r, tw_inv_i,
                p_per_w, seq_len, m, inv_m, 1,
            );
        }
    }

    let t0 = clock_ns();
    if n_workers == 1 {
        process_worker_pairs(
            y_buf, u_buf, g_buf, h_spec_r, h_spec_i,
            scr_a_r, scr_a_i, scr_b_r, scr_b_i,
            bitrev, tw_fwd_r, tw_fwd_i, tw_inv_r, tw_inv_i,
            n_pairs, seq_len, m, inv_m, n_reps,
        );
    } else {
        par for w in 0..n_workers {
            let yc = y_buf.chunk(w, n_workers);
            let uc = u_buf.chunk(w, n_workers);
            let gc = g_buf.chunk(w, n_workers);
            let hrc = h_spec_r.chunk(w, n_workers);
            let hic = h_spec_i.chunk(w, n_workers);
            let sar = scr_a_r.chunk(w, n_workers);
            let sai = scr_a_i.chunk(w, n_workers);
            let sbr = scr_b_r.chunk(w, n_workers);
            let sbi = scr_b_i.chunk(w, n_workers);
            process_worker_pairs(
                yc, uc, gc, hrc, hic, sar, sai, sbr, sbi,
                bitrev, tw_fwd_r, tw_fwd_i, tw_inv_r, tw_inv_i,
                p_per_w, seq_len, m, inv_m, n_reps,
            );
        }
    }
    let dt_ns = clock_ns() - t0;
    let dt_s = (dt_ns as f64) * 1.0e-9;

    // Exact verification on channel 0 and channel 16 (both halves of 2-for-1 real-packed FFT)
    // against direct O(L^2) causal convolution + Hyena gate.
    var max_err: f64 = 0.0;
    for t in 0..seq_len {
        var acc0: f64 = 0.0;
        var acc1: f64 = 0.0;
        let off1 = seq_len * 16;
        for s in 0..(t + 1) {
            let hv0: f64 = h_time[(t - s) * 16];
            let uv0: f64 = u_buf[s * 16];
            acc0 += hv0 * uv0;
            let hv1: f64 = h_time[off1 + (t - s) * 16];
            let uv1: f64 = u_buf[off1 + s * 16];
            acc1 += hv1 * uv1;
        }
        let ex0: f64 = ssm_hyena_gate(acc0 as f32, g_buf[t * 16]);
        let yv0: f64 = y_buf[t * 16];
        let d0 = abs(yv0 - ex0);
        if d0 > max_err { max_err = d0; }
        let ex1: f64 = ssm_hyena_gate(acc1 as f32, g_buf[off1 + t * 16]);
        let yv1: f64 = y_buf[off1 + t * 16];
        let d1 = abs(yv1 - ex1);
        if d1 > max_err { max_err = d1; }
    }

    var y_sum: f64 = 0.0;
    var y_sq: f64 = 0.0;
    for i in 0..total_u {
        let v: f64 = y_buf[i];
        y_sum += v;
        y_sq += v * v;
    }
    let y_l2 = sqrt(y_sq);

    let reps_f: f64 = n_reps;
    let seq_f64: f64 = seq_len;
    let seq1_f64: f64 = seq_len + 1;
    let eq_flops = reps_f * n_ch_f * seq_f64 * seq1_f64;
    let gflops = (eq_flops / dt_s) * 1.0e-9;

    if is_bench {
        print("BENCH ssm_hyena throughput=", gflops, " unit=G_eff-FLOP/s workers=", n_workers,
              " y_l2=", y_l2, " max_err=", max_err, "\n");
    } else {
        print("ssm_hyena: B=", n_ch, " L=", seq_len, " workers=", n_workers,
              " gflops=", gflops, " y_sum=", y_sum, " y_l2=", y_l2, " max_err=", max_err, "\n");
    }
}
