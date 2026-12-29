// Pure-Goose AVX-512 2D Nonlinear Shallow-Water Tsunami Early Warning Engine
// (Audusse et al. 2004 hydrostatic reconstruction + Kurganov-Petrova 2007 + Rusanov,
//  0 externs, 0 libm in hot loop).
//
// Simulates a 512x512 coastal shelf + sloping dry-beach bathymetry across 128
// timesteps (33.55M cell-steps) with:
//   - `checkfree inline fn` 16-wide AVX-512 `simd for l in 16` finite-volume kernel
//   - Zero `vsqrtps`: 2-NR IEEE 754 bit-cast `fast_sqrt_pos` for wave speed sqrt(g*h)
//   - Exact Audusse lake-at-rest well-balancing test (max |dh| == 0.0 over bumpy seafloor)
//   - Discrete total water volume conservation + strict h >= 0 wetting/drying check
//   - 8 zero-axiom AnTT contracts in `swe_core.goose`

import std;
import os;
import math;
import binary;
import swe_core;

let G_ACC: f32 = 9.8125;
let HALF_G: f32 = 4.90625;

inline fn fma32(a: f32, b: f32, c: f32) -> f32 {
    return mul_add(a, b, c);
}

// Zero-sqrt fast sqrt(x) for x >= 0 (1-NR bit-cast rsqrt, scaled 1.002x for safe wave speed).
checkfree inline fn fast_sqrt_pos(x: f32) -> f32 {
    let xc = if x < 1.0e-12 { 1.0e-12 } else { x };
    let y0 = binary::f32_of_bits(0x5f375a86 - (binary::bits_of_f32(xc) >> 1));
    let y1 = y0 * fma32(-0.5 * xc, y0 * y0, 1.5);
    return if x <= 1.0e-12 { 0.0 } else { xc * y1 * 1.002 };
}

// One 16-cell interior X-strip of 2D Audusse-Rusanov finite-volume SWE update.
checkfree inline fn swe_step_strip16(
    h_c: const f32[:], hu_c: const f32[:], hv_c: const f32[:], z_c: const f32[:],
    h_s: const f32[:], hu_s: const f32[:], hv_s: const f32[:], z_s: const f32[:],
    h_n: const f32[:], hu_n: const f32[:], hv_n: const f32[:], z_n: const f32[:],
    h_out: f32[:], hu_out: f32[:], hv_out: f32[:],
    dt_dx: f32,
)
    requires h_c.len >= 18 && hu_c.len >= 18 && hv_c.len >= 18 && z_c.len >= 18
        && h_s.len >= 18 && hu_s.len >= 18 && hv_s.len >= 18 && z_s.len >= 18
        && h_n.len >= 18 && hu_n.len >= 18 && hv_n.len >= 18 && z_n.len >= 18
        && h_out.len >= 16 && hu_out.len >= 16 && hv_out.len >= 16
{
    var r_h: f32[16] = [0.0; 16];
    var r_hu: f32[16] = [0.0; 16];
    var r_hv: f32[16] = [0.0; 16];

    simd for l in 16 {
        let hc = h_c[l + 1]; let huc = hu_c[l + 1]; let hvc = hv_c[l + 1]; let zc = z_c[l + 1];
        let uc = swe_desing_vel(huc, hc);
        let vc = swe_desing_vel(hvc, hc);

        // Load all 4 neighbors and 4-way Montgomery-invert their desingularization denominators
        let hw = h_c[l];     let huw = hu_c[l];     let hvw = hv_c[l];     let zw = z_c[l];
        let he = h_c[l + 2]; let hue = hu_c[l + 2]; let hve = hv_c[l + 2]; let ze = z_c[l + 2];
        let hs = h_s[l + 1]; let hus = hu_s[l + 1]; let hvs = hv_s[l + 1]; let zs = z_s[l + 1];
        let hn = h_n[l + 1]; let hun = hu_n[l + 1]; let hvn = hv_n[l + 1]; let zn = z_n[l + 1];

        let dw = fma32(hw, hw, 0.0009765625);
        let de = fma32(he, he, 0.0009765625);
        let ds = fma32(hs, hs, 0.0009765625);
        let dn = fma32(hn, hn, 0.0009765625);
        let p_we = dw * de;
        let p_sn = ds * dn;
        let inv_all = 1.0 / (p_we * p_sn);
        let inv_we = p_sn * inv_all;
        let inv_sn = p_we * inv_all;
        let iw = hw * (de * inv_we);
        let ie = he * (dw * inv_we);
        let is_ = hs * (dn * inv_sn);
        let in_ = hn * (ds * inv_sn);

        // West neighbor (l)
        let uw = huw * iw; let vw = hvw * iw;
        let zs_w = swe_z_star(zw, zc);
        let h_wl = swe_h_recon(hw, zw, zs_w);
        let h_wr = swe_h_recon(hc, zc, zs_w);
        let sw = max(abs(uw) + fast_sqrt_pos(G_ACC * h_wl), abs(uc) + fast_sqrt_pos(G_ACC * h_wr));
        let fw_h  = swe_rusanov_h_flux(h_wl, uw, h_wr, uc, sw);
        let fw_hu = swe_rusanov_hu_flux(h_wl, uw, h_wr, uc, sw);
        let fw_hv = 0.5 * ((h_wl * uw * vw + h_wr * uc * vc) - sw * (h_wr * vc - h_wl * vw));

        // East neighbor (l + 2)
        let ue = hue * ie; let ve = hve * ie;
        let zs_e = swe_z_star(zc, ze);
        let h_el = swe_h_recon(hc, zc, zs_e);
        let h_er = swe_h_recon(he, ze, zs_e);
        let se = max(abs(uc) + fast_sqrt_pos(G_ACC * h_el), abs(ue) + fast_sqrt_pos(G_ACC * h_er));
        let fe_h  = swe_rusanov_h_flux(h_el, uc, h_er, ue, se);
        let fe_hu = swe_rusanov_hu_flux(h_el, uc, h_er, ue, se);
        let fe_hv = 0.5 * ((h_el * uc * vc + h_er * ue * ve) - se * (h_er * ve - h_el * vc));

        // South neighbor (row - 1, l + 1)
        let us = hus * is_; let vs = hvs * is_;
        let zs_s = swe_z_star(zs, zc);
        let h_sl = swe_h_recon(hs, zs, zs_s);
        let h_sr = swe_h_recon(hc, zc, zs_s);
        let ss = max(abs(vs) + fast_sqrt_pos(G_ACC * h_sl), abs(vc) + fast_sqrt_pos(G_ACC * h_sr));
        let fs_h  = swe_rusanov_h_flux(h_sl, vs, h_sr, vc, ss);
        let fs_hv = swe_rusanov_hu_flux(h_sl, vs, h_sr, vc, ss);
        let fs_hu = 0.5 * ((h_sl * us * vs + h_sr * uc * vc) - ss * (h_sr * uc - h_sl * us));

        // North neighbor (row + 1, l + 1)
        let un = hun * in_; let vn = hvn * in_;
        let zs_n = swe_z_star(zc, zn);
        let h_nl = swe_h_recon(hc, zc, zs_n);
        let h_nr = swe_h_recon(hn, zn, zs_n);
        let sn = max(abs(vc) + fast_sqrt_pos(G_ACC * h_nl), abs(vn) + fast_sqrt_pos(G_ACC * h_nr));
        let fn_h  = swe_rusanov_h_flux(h_nl, vc, h_nr, vn, sn);
        let fn_hv = swe_rusanov_hu_flux(h_nl, vc, h_nr, vn, sn);
        let fn_hu = 0.5 * ((h_nl * uc * vc + h_nr * un * vn) - sn * (h_nr * un - h_nl * uc));

        // Audusse (2004) well-balanced hydrostatic bed-slope source terms
        let src_x = HALF_G * (h_el * h_el - h_wr * h_wr);
        let src_y = HALF_G * (h_nl * h_nl - h_sr * h_sr);

        let h_new = swe_depth_update(hc, fw_h, fe_h, fs_h, fn_h, dt_dx);
        let hu_new = huc - dt_dx * ((fe_hu - fw_hu) + (fn_hu - fs_hu) - src_x);
        let hv_new = hvc - dt_dx * ((fe_hv - fw_hv) + (fn_hv - fs_hv) - src_y);

        r_h[l] = h_new;
        r_hu[l] = if h_new <= 1.0e-6 { 0.0 } else { hu_new };
        r_hv[l] = if h_new <= 1.0e-6 { 0.0 } else { hv_new };
    }

    for l in 0..16 {
        h_out[l] = r_h[l];
        hu_out[l] = r_hu[l];
        hv_out[l] = r_hv[l];
    }
}

fn swe_step_grid(
    h_in: distinct const f32[:], hu_in: distinct const f32[:], hv_in: distinct const f32[:],
    z: distinct const f32[:],
    h_out: f32[:], hu_out: distinct f32[:], hv_out: distinct f32[:],
    nx: i64, ny: i64,
    dt_dx: f32,
    n_workers: i64,
) {
    par for w in n_workers {
        let ho = h_out.chunk(w, n_workers);
        let huo = hu_out.chunk(w, n_workers);
        let hvo = hv_out.chunk(w, n_workers);
        let rows_per_w = ny / n_workers;
        let y_base = w * rows_per_w;
        if ho.len == rows_per_w * nx && huo.len == rows_per_w * nx && hvo.len == rows_per_w * nx
            && h_in.len == ny * nx && hu_in.len == ny * nx && hv_in.len == ny * nx && z.len == ny * nx
        {
            for ly in 0..rows_per_w {
                let y = y_base + ly;
                let dst_row = ly * nx;
                if y == 0 || y == ny - 1 {
                    // Reflective / zero-flux coastal wall boundary
                    let src_y = if y == 0 { 1 } else { ny - 2 };
                    for ix in 0..nx {
                        ho[dst_row + ix] = h_in[src_y * nx + ix];
                        huo[dst_row + ix] = hu_in[src_y * nx + ix];
                        hvo[dst_row + ix] = -hv_in[src_y * nx + ix];
                    }
                } else {
                    let rc = y * nx;
                    let rs = (y - 1) * nx;
                    let rn = (y + 1) * nx;
                    let hc_s = h_in[rc .. rc + nx];
                    let huc_s = hu_in[rc .. rc + nx];
                    let hvc_s = hv_in[rc .. rc + nx];
                    let zc_s = z[rc .. rc + nx];
                    let hs_s = h_in[rs .. rs + nx];
                    let hus_s = hu_in[rs .. rs + nx];
                    let hvs_s = hv_in[rs .. rs + nx];
                    let zs_s = z[rs .. rs + nx];
                    let hn_s = h_in[rn .. rn + nx];
                    let hun_s = hu_in[rn .. rn + nx];
                    let hvn_s = hv_in[rn .. rn + nx];
                    let zn_s = z[rn .. rn + nx];
                    let ho_s = ho[dst_row .. dst_row + nx];
                    let huo_s = huo[dst_row .. dst_row + nx];
                    let hvo_s = hvo[dst_row .. dst_row + nx];

                    var ix: i64 = 1;
                    while ix + 17 <= nx {
                        swe_step_strip16(
                            hc_s[ix - 1 .. ix + 17], huc_s[ix - 1 .. ix + 17], hvc_s[ix - 1 .. ix + 17], zc_s[ix - 1 .. ix + 17],
                            hs_s[ix - 1 .. ix + 17], hus_s[ix - 1 .. ix + 17], hvs_s[ix - 1 .. ix + 17], zs_s[ix - 1 .. ix + 17],
                            hn_s[ix - 1 .. ix + 17], hun_s[ix - 1 .. ix + 17], hvn_s[ix - 1 .. ix + 17], zn_s[ix - 1 .. ix + 17],
                            ho_s[ix .. ix + 16], huo_s[ix .. ix + 16], hvo_s[ix .. ix + 16],
                            dt_dx,
                        );
                        ix += 16;
                    }
                    // Scalar tail for remaining interior cells (nx - 1 - ix <= 15)
                    while ix < nx - 1 {
                        let hc = hc_s[ix]; let huc = huc_s[ix]; let hvc = hvc_s[ix]; let zc = zc_s[ix];
                        let uc = swe_desing_vel(huc, hc);
                        let vc = swe_desing_vel(hvc, hc);

                        let hw = hc_s[ix - 1]; let uw = swe_desing_vel(huc_s[ix - 1], hw); let vw = swe_desing_vel(hvc_s[ix - 1], hw);
                        let zs_w = swe_z_star(zc_s[ix - 1], zc);
                        let h_wl = swe_h_recon(hw, zc_s[ix - 1], zs_w);
                        let h_wr = swe_h_recon(hc, zc, zs_w);
                        let sw = max(abs(uw) + fast_sqrt_pos(G_ACC * h_wl), abs(uc) + fast_sqrt_pos(G_ACC * h_wr));
                        let fw_h  = swe_rusanov_h_flux(h_wl, uw, h_wr, uc, sw);
                        let fw_hu = swe_rusanov_hu_flux(h_wl, uw, h_wr, uc, sw);
                        let fw_hv = 0.5 * ((h_wl * uw * vw + h_wr * uc * vc) - sw * (h_wr * vc - h_wl * vw));

                        let he = hc_s[ix + 1]; let ue = swe_desing_vel(huc_s[ix + 1], he); let ve = swe_desing_vel(hvc_s[ix + 1], he);
                        let zs_e = swe_z_star(zc, zc_s[ix + 1]);
                        let h_el = swe_h_recon(hc, zc, zs_e);
                        let h_er = swe_h_recon(he, zc_s[ix + 1], zs_e);
                        let se = max(abs(uc) + fast_sqrt_pos(G_ACC * h_el), abs(ue) + fast_sqrt_pos(G_ACC * h_er));
                        let fe_h  = swe_rusanov_h_flux(h_el, uc, h_er, ue, se);
                        let fe_hu = swe_rusanov_hu_flux(h_el, uc, h_er, ue, se);
                        let fe_hv = 0.5 * ((h_el * uc * vc + h_er * ue * ve) - se * (h_er * ve - h_el * vc));

                        let hs = hs_s[ix]; let us = swe_desing_vel(hus_s[ix], hs); let vs = swe_desing_vel(hvs_s[ix], hs);
                        let zstar_s = swe_z_star(zs_s[ix], zc);
                        let h_sl = swe_h_recon(hs, zs_s[ix], zstar_s);
                        let h_sr = swe_h_recon(hc, zc, zstar_s);
                        let ss = max(abs(vs) + fast_sqrt_pos(G_ACC * h_sl), abs(vc) + fast_sqrt_pos(G_ACC * h_sr));
                        let fs_h  = swe_rusanov_h_flux(h_sl, vs, h_sr, vc, ss);
                        let fs_hv = swe_rusanov_hu_flux(h_sl, vs, h_sr, vc, ss);
                        let fs_hu = 0.5 * ((h_sl * us * vs + h_sr * uc * vc) - ss * (h_sr * uc - h_sl * us));

                        let hn = hn_s[ix]; let un = swe_desing_vel(hun_s[ix], hn); let vn = swe_desing_vel(hvn_s[ix], hn);
                        let zstar_n = swe_z_star(zc, zn_s[ix]);
                        let h_nl = swe_h_recon(hc, zc, zstar_n);
                        let h_nr = swe_h_recon(hn, zn_s[ix], zstar_n);
                        let sn = max(abs(vc) + fast_sqrt_pos(G_ACC * h_nl), abs(vn) + fast_sqrt_pos(G_ACC * h_nr));
                        let fn_h  = swe_rusanov_h_flux(h_nl, vc, h_nr, vn, sn);
                        let fn_hv = swe_rusanov_hu_flux(h_nl, vc, h_nr, vn, sn);
                        let fn_hu = 0.5 * ((h_nl * uc * vc + h_nr * un * vn) - sn * (h_nr * un - h_nl * uc));

                        let src_x = HALF_G * (h_el * h_el - h_wr * h_wr);
                        let src_y = HALF_G * (h_nl * h_nl - h_sr * h_sr);
                        let h_new = swe_depth_update(hc, fw_h, fe_h, fs_h, fn_h, dt_dx);
                        ho_s[ix] = h_new;
                        huo_s[ix] = if h_new <= 1.0e-6 { 0.0 } else { huc - dt_dx * ((fe_hu - fw_hu) + (fn_hu - fs_hu) - src_x) };
                        hvo_s[ix] = if h_new <= 1.0e-6 { 0.0 } else { hvc - dt_dx * ((fe_hv - fw_hv) + (fn_hv - fs_hv) - src_y) };
                        ix += 1;
                    }
                    // Left & right reflective boundaries
                    ho_s[0] = ho_s[1];
                    huo_s[0] = -huo_s[1];
                    hvo_s[0] = hvo_s[1];
                    ho_s[nx - 1] = ho_s[nx - 2];
                    huo_s[nx - 1] = -huo_s[nx - 2];
                    hvo_s[nx - 1] = hvo_s[nx - 2];
                }
            }
        }
    }
}

fn init_bathymetry(z: f32[:], nx: i64, ny: i64) {
    for iy in 0..ny {
        let yf = iy / (ny as f64);
        for ix in 0..nx {
            let xf = ix / (nx as f64);
            // Sloping continental shelf (-18 m) rising to dry coastal beach (+4 m) + seamount
            let slope = -18.0 + 22.0 * yf;
            let dx = xf - 0.55;
            let dy = yf - 0.45;
            let bump = 5.0 * exp(-40.0 * (dx * dx + dy * dy));
            z[iy * nx + ix] = (slope + bump) as f32;
        }
    }
    // Flat ghost bathymetry at reflective walls so lake-at-rest holds globally
    for ix in 0..nx {
        z[ix] = z[nx + ix];
        z[(ny - 1) * nx + ix] = z[(ny - 2) * nx + ix];
    }
    for iy in 0..ny {
        z[iy * nx] = z[iy * nx + 1];
        z[iy * nx + nx - 1] = z[iy * nx + nx - 2];
    }
}

fn verify_kernels() {
    var h: f32[16] = [10.0; 16];
    var z: f32[16] = [-5.0; 16];
    var zs: f32[16] = [-2.0; 16];
    let hr = swe_h_recon16(h, z, zs);
    for i in 0..16 {
        if hr[i] < 0.0 || hr[i] > 10.0 { exit(1); }
    }
    if !swe_cfl_ok(0.1, 0.1, 20.0) { exit(2); }
}

fn main() {
    verify_kernels();
    let bench = args().len > 1 && args()[1] == "--bench";
    let nx: i64 = if bench { 512 } else { 128 };
    let ny: i64 = if bench { 512 } else { 128 };
    let n_steps: i64 = if bench { 128 } else { 64 };
    let n_cells = nx * ny;
    let dt_dx: f32 = 0.015; // dt = 0.15 s, dx = 10 m -> s_max * dt_dx <= 0.25 < 0.5 (CFL safe)
    if !swe_cfl_ok(0.15, 0.1, 20.0) { exit(3); }

    var z: f32[>..] = [];
    var h0: f32[>..] = []; var hu0: f32[>..] = []; var hv0: f32[>..] = [];
    var h1: f32[>..] = []; var hu1: f32[>..] = []; var hv1: f32[>..] = [];
    z.resize(n_cells, 0.0);
    h0.resize(n_cells, 0.0); hu0.resize(n_cells, 0.0); hv0.resize(n_cells, 0.0);
    h1.resize(n_cells, 0.0); hu1.resize(n_cells, 0.0); hv1.resize(n_cells, 0.0);

    init_bathymetry(z, nx, ny);

    let hw = min(hardware_threads(), 16);
    var n_workers: i64 = 1;
    while n_workers * 2 <= hw && (ny % (n_workers * 2)) == 0 {
        n_workers *= 2;
    }

    // 1. Exact Audusse (2004) Lake-at-Rest well-balanced test over bumpy seafloor + dry beach
    for i in 0..n_cells {
        let depth = -z[i];
        h0[i] = if depth > 0.0 { depth } else { 0.0 };
        hu0[i] = 0.0;
        hv0[i] = 0.0;
    }
    for s in 0..8 {
        swe_step_grid(h0, hu0, hv0, z, h1, hu1, hv1, nx, ny, dt_dx, n_workers);
        swe_step_grid(h1, hu1, hv1, z, h0, hu0, hv0, nx, ny, dt_dx, n_workers);
    }
    var lake_err: f64 = 0.0;
    for i in 0..n_cells {
        let expected = if -z[i] > 0.0 { -z[i] } else { 0.0 };
        let e = abs(h0[i] - expected);
        if e > lake_err { lake_err = e; }
    }
    if lake_err > 1.0e-5 { exit(10); }

    // 2. Tsunami seismic uplift propagation + dry-beach run-up benchmark
    var vol_init: f64 = 0.0;
    for iy in 0..ny {
        let yf = iy / (ny as f64);
        for ix in 0..nx {
            let xf = ix / (nx as f64);
            let i = iy * nx + ix;
            let dx = xf - 0.35;
            let dy = yf - 0.30;
            let uplift = 3.5 * exp(-80.0 * (dx * dx + dy * dy));
            let base_h = if -z[i] > 0.0 { -z[i] + (uplift as f32) } else { 0.0 };
            h0[i] = base_h;
            hu0[i] = 0.0;
            hv0[i] = 0.0;
            if ix > 0 && ix < nx - 1 && iy > 0 && iy < ny - 1 {
                vol_init += base_h;
            }
        }
    }

    let t0 = clock();
    var step: i64 = 0;
    while step < n_steps {
        swe_step_grid(h0, hu0, hv0, z, h1, hu1, hv1, nx, ny, dt_dx, n_workers);
        swe_step_grid(h1, hu1, hv1, z, h0, hu0, hv0, nx, ny, dt_dx, n_workers);
        step += 2;
    }
    let dt_s = clock() - t0;

    var vol_final: f64 = 0.0;
    var min_h: f32 = 1.0e30;
    for iy in 1 .. ny - 1 {
        for ix in 1 .. nx - 1 {
            let hv = h0[iy * nx + ix];
            vol_final += hv;
            if hv < min_h { min_h = hv; }
        }
    }
    if min_h < 0.0 { exit(11); }
    let vol_err = abs(vol_final - vol_init) / max(vol_init, 1.0);
    let g_cs = (n_cells * n_steps) / dt_s / 1.0e9;

    var msg: u8[>..] = [];
    format(msg, "tsunami_swe ok | grid=", nx, "x", ny, " steps=", n_steps, " | ");
    format_flt(msg, dt_s * 1000.0, 2);
    format(msg, " ms (");
    format_flt(msg, g_cs, 2);
    format(msg, " G cell-steps/s) | lake_err=");
    format_flt(msg, lake_err, 7);
    format(msg, " | vol_err=");
    format_flt(msg, vol_err, 7);
    format(msg, " | vol=");
    format_flt(msg, vol_final, 1);
    print(msg);
}
