// Pure-Goose AVX-512 3D Elastic Seismic Wave Propagation (Virieux 1986 Staggered-Grid FDTD,
// 0 externs, 0 libm in hot loops).
//
// Simulates 3D P-wave and S-wave propagation from a Ricker-wavelet earthquake source
// through a 128x128x64 heterogeneous crustal model (sedimentary basin over granite
// bedrock) with sponge absorbing boundaries across 40 staggered velocity-stress steps
// (41.94M 3D elastic cell-steps) using:
//   - `checkfree inline fn` 16-wide AVX-512 `simd for l in 16` velocity & stress kernels
//   - Direct calls to verified `seismic_core` functions in both velocity and stress loops
//   - `par for` Z-slab `.chunk()` multi-core partitioning (power-of-two worker divisor)
//   - Exact zero-source equilibrium check + total kinetic energy + 8 zero-axiom AnTT contracts

import std;
import os;
import math;
import seismic_core;

// Full-row staggered velocity update (`checkfree` AVX-512, 16 voxels/step).
checkfree inline fn vel_row_step(
    vx: f32[:], vy: distinct f32[:], vz: distinct f32[:],
    sxx_c: const f32[:], syy_c: const f32[:], szz_c: const f32[:],
    sxy_c: const f32[:], sxz_c: const f32[:], syz_c: const f32[:],
    syy_s: const f32[:], sxy_s: const f32[:], syz_s: const f32[:],
    szz_b: const f32[:], sxz_b: const f32[:], syz_b: const f32[:],
    inv_rho_c: const f32[:],
    nx: i64,
    damp: f32,
    dt_dx: f32,
)
    requires nx >= 18
        && vx.len >= nx && vy.len >= nx && vz.len >= nx
        && sxx_c.len >= nx && syy_c.len >= nx && szz_c.len >= nx
        && sxy_c.len >= nx && sxz_c.len >= nx && syz_c.len >= nx
        && syy_s.len >= nx && sxy_s.len >= nx && syz_s.len >= nx
        && szz_b.len >= nx && sxz_b.len >= nx && syz_b.len >= nx
        && inv_rho_c.len >= nx
{
    var ix: i64 = 1;
    while ix + 17 <= nx {
        let vx_s = vx[ix .. ix + 16];
        let vy_s = vy[ix .. ix + 16];
        let vz_s = vz[ix .. ix + 16];
        let sxx_s = sxx_c[ix - 1 .. ix + 17];
        let syy_cs = syy_c[ix - 1 .. ix + 17];
        let szz_cs = szz_c[ix - 1 .. ix + 17];
        let sxy_cs = sxy_c[ix - 1 .. ix + 17];
        let sxz_cs = sxz_c[ix - 1 .. ix + 17];
        let syz_cs = syz_c[ix - 1 .. ix + 17];
        let syy_ss = syy_s[ix - 1 .. ix + 17];
        let sxy_ss = sxy_s[ix - 1 .. ix + 17];
        let syz_ss = syz_s[ix - 1 .. ix + 17];
        let szz_bs = szz_b[ix - 1 .. ix + 17];
        let sxz_bs = sxz_b[ix - 1 .. ix + 17];
        let syz_bs = syz_b[ix - 1 .. ix + 17];
        let ir_s = inv_rho_c[ix - 1 .. ix + 17];

        var rvx: f32[16] = [0.0; 16];
        var rvy: f32[16] = [0.0; 16];
        var rvz: f32[16] = [0.0; 16];
        for l in 0..16 {
            rvx[l] = vx_s[l];
            rvy[l] = vy_s[l];
            rvz[l] = vz_s[l];
        }
        simd for l in 16 {
            let coeff = dt_dx * ir_s[l + 1];
            let div_x = seis_diff_fd(sxx_s[l + 2], sxx_s[l + 1])
                      + seis_diff_fd(sxy_cs[l + 1], sxy_ss[l + 1])
                      + seis_diff_fd(sxz_cs[l + 1], sxz_bs[l + 1]);
            let div_y = seis_diff_fd(sxy_cs[l + 1], sxy_cs[l])
                      + seis_diff_fd(syy_cs[l + 1], syy_ss[l + 1])
                      + seis_diff_fd(syz_cs[l + 1], syz_bs[l + 1]);
            let div_z = seis_diff_fd(sxz_cs[l + 1], sxz_cs[l])
                      + seis_diff_fd(syz_cs[l + 1], syz_ss[l + 1])
                      + seis_diff_fd(szz_cs[l + 1], szz_bs[l + 1]);

            rvx[l] = seis_pml_damp(seis_vel_step(rvx[l], div_x, coeff), damp);
            rvy[l] = seis_pml_damp(seis_vel_step(rvy[l], div_y, coeff), damp);
            rvz[l] = seis_pml_damp(seis_vel_step(rvz[l], div_z, coeff), damp);
        }
        for l in 0..16 {
            vx_s[l] = rvx[l];
            vy_s[l] = rvy[l];
            vz_s[l] = rvz[l];
        }
        ix += 16;
    }
    while ix < nx - 1 {
        let coeff = dt_dx * inv_rho_c[ix];
        let div_x = seis_diff_fd(sxx_c[ix + 1], sxx_c[ix])
                  + seis_diff_fd(sxy_c[ix], sxy_s[ix])
                  + seis_diff_fd(sxz_c[ix], sxz_b[ix]);
        let div_y = seis_diff_fd(sxy_c[ix], sxy_c[ix - 1])
                  + seis_diff_fd(syy_c[ix], syy_s[ix])
                  + seis_diff_fd(syz_c[ix], syz_b[ix]);
        let div_z = seis_diff_fd(sxz_c[ix], sxz_c[ix - 1])
                  + seis_diff_fd(syz_c[ix], syz_s[ix])
                  + seis_diff_fd(szz_c[ix], szz_b[ix]);
        vx[ix] = seis_pml_damp(seis_vel_step(vx[ix], div_x, coeff), damp);
        vy[ix] = seis_pml_damp(seis_vel_step(vy[ix], div_y, coeff), damp);
        vz[ix] = seis_pml_damp(seis_vel_step(vz[ix], div_z, coeff), damp);
        ix += 1;
    }
}

// Full-row staggered 6-component stress tensor update (`checkfree` AVX-512, 16 voxels/step).
checkfree inline fn stress_row_step(
    sxx: f32[:], syy: distinct f32[:], szz: distinct f32[:],
    sxy: distinct f32[:], sxz: distinct f32[:], syz: distinct f32[:],
    vx_c: const f32[:], vy_c: const f32[:], vz_c: const f32[:],
    vx_n: const f32[:], vy_n: const f32[:], vz_n: const f32[:],
    vx_t: const f32[:], vy_t: const f32[:], vz_t: const f32[:],
    lam_c: const f32[:], mu_c: const f32[:],
    nx: i64,
    dt_dx: f32,
)
    requires nx >= 18
        && sxx.len >= nx && syy.len >= nx && szz.len >= nx
        && sxy.len >= nx && sxz.len >= nx && syz.len >= nx
        && vx_c.len >= nx && vy_c.len >= nx && vz_c.len >= nx
        && vx_n.len >= nx && vy_n.len >= nx && vz_n.len >= nx
        && vx_t.len >= nx && vy_t.len >= nx && vz_t.len >= nx
        && lam_c.len >= nx && mu_c.len >= nx
{
    var ix: i64 = 1;
    while ix + 17 <= nx {
        let sxx_s = sxx[ix .. ix + 16]; let syy_s = syy[ix .. ix + 16]; let szz_s = szz[ix .. ix + 16];
        let sxy_s = sxy[ix .. ix + 16]; let sxz_s = sxz[ix .. ix + 16]; let syz_s = syz[ix .. ix + 16];
        let vxc_s = vx_c[ix - 1 .. ix + 17]; let vyc_s = vy_c[ix - 1 .. ix + 17]; let vzc_s = vz_c[ix - 1 .. ix + 17];
        let vxn_s = vx_n[ix - 1 .. ix + 17]; let vyn_s = vy_n[ix - 1 .. ix + 17]; let vzn_s = vz_n[ix - 1 .. ix + 17];
        let vxt_s = vx_t[ix - 1 .. ix + 17]; let vyt_s = vy_t[ix - 1 .. ix + 17]; let vzt_s = vz_t[ix - 1 .. ix + 17];
        let lam_s = lam_c[ix - 1 .. ix + 17]; let mu_s = mu_c[ix - 1 .. ix + 17];

        var rxx: f32[16] = [0.0; 16]; var ryy: f32[16] = [0.0; 16]; var rzz: f32[16] = [0.0; 16];
        var rxy: f32[16] = [0.0; 16]; var rxz: f32[16] = [0.0; 16]; var ryz: f32[16] = [0.0; 16];
        for l in 0..16 {
            rxx[l] = sxx_s[l]; ryy[l] = syy_s[l]; rzz[l] = szz_s[l];
            rxy[l] = sxy_s[l]; rxz[l] = sxz_s[l]; ryz[l] = syz_s[l];
        }
        simd for l in 16 {
            let lam = lam_s[l + 1];
            let mu = mu_s[l + 1];
            let two_mu = mu + mu;

            let dvx_dx = seis_diff_fd(vxc_s[l + 1], vxc_s[l]);
            let dvy_dy = seis_diff_fd(vyn_s[l + 1], vyc_s[l + 1]);
            let dvz_dz = seis_diff_fd(vzt_s[l + 1], vzc_s[l + 1]);

            let dvx_dy = seis_diff_fd(vxn_s[l + 1], vxc_s[l + 1]);
            let dvy_dx = seis_diff_fd(vyc_s[l + 2], vyc_s[l + 1]);
            let dvx_dz = seis_diff_fd(vxt_s[l + 1], vxc_s[l + 1]);
            let dvz_dx = seis_diff_fd(vzc_s[l + 2], vzc_s[l + 1]);
            let dvy_dz = seis_diff_fd(vyt_s[l + 1], vyc_s[l + 1]);
            let dvz_dy = seis_diff_fd(vzn_s[l + 1], vzc_s[l + 1]);

            rxx[l] = seis_normal_stress_step(rxx[l], dvx_dx, dvy_dy, dvz_dz, lam, two_mu, dt_dx);
            ryy[l] = seis_normal_stress_step(ryy[l], dvy_dy, dvx_dx, dvz_dz, lam, two_mu, dt_dx);
            rzz[l] = seis_normal_stress_step(rzz[l], dvz_dz, dvx_dx, dvy_dy, lam, two_mu, dt_dx);
            rxy[l] = seis_shear_stress_step(rxy[l], dvx_dy, dvy_dx, mu, dt_dx);
            rxz[l] = seis_shear_stress_step(rxz[l], dvx_dz, dvz_dx, mu, dt_dx);
            ryz[l] = seis_shear_stress_step(ryz[l], dvy_dz, dvz_dy, mu, dt_dx);
        }
        for l in 0..16 {
            sxx_s[l] = rxx[l]; syy_s[l] = ryy[l]; szz_s[l] = rzz[l];
            sxy_s[l] = rxy[l]; sxz_s[l] = rxz[l]; syz_s[l] = ryz[l];
        }
        ix += 16;
    }
    while ix < nx - 1 {
        let lam = lam_c[ix];
        let mu = mu_c[ix];
        let two_mu = mu + mu;
        let dvx_dx = seis_diff_fd(vx_c[ix], vx_c[ix - 1]);
        let dvy_dy = seis_diff_fd(vy_n[ix], vy_c[ix]);
        let dvz_dz = seis_diff_fd(vz_t[ix], vz_c[ix]);
        let dvx_dy = seis_diff_fd(vx_n[ix], vx_c[ix]);
        let dvy_dx = seis_diff_fd(vy_c[ix + 1], vy_c[ix]);
        let dvx_dz = seis_diff_fd(vx_t[ix], vx_c[ix]);
        let dvz_dx = seis_diff_fd(vz_c[ix + 1], vz_c[ix]);
        let dvy_dz = seis_diff_fd(vy_t[ix], vy_c[ix]);
        let dvz_dy = seis_diff_fd(vz_n[ix], vz_c[ix]);
        sxx[ix] = seis_normal_stress_step(sxx[ix], dvx_dx, dvy_dy, dvz_dz, lam, two_mu, dt_dx);
        syy[ix] = seis_normal_stress_step(syy[ix], dvy_dy, dvx_dx, dvz_dz, lam, two_mu, dt_dx);
        szz[ix] = seis_normal_stress_step(szz[ix], dvz_dz, dvx_dx, dvy_dy, lam, two_mu, dt_dx);
        sxy[ix] = seis_shear_stress_step(sxy[ix], dvx_dy, dvy_dx, mu, dt_dx);
        sxz[ix] = seis_shear_stress_step(sxz[ix], dvx_dz, dvz_dx, mu, dt_dx);
        syz[ix] = seis_shear_stress_step(syz[ix], dvy_dz, dvz_dy, mu, dt_dx);
        ix += 1;
    }
}

fn update_velocities(
    vx: f32[:], vy: distinct f32[:], vz: distinct f32[:],
    sxx: distinct const f32[:], syy: distinct const f32[:], szz: distinct const f32[:],
    sxy: distinct const f32[:], sxz: distinct const f32[:], syz: distinct const f32[:],
    inv_rho: distinct const f32[:],
    nx: i64, ny: i64, nz: i64,
    dt_dx: f32,
    n_workers: i64,
) {
    let plane = nx * ny;
    let total = plane * nz;
    par for w in n_workers {
        let vx_w = vx.chunk(w, n_workers);
        let vy_w = vy.chunk(w, n_workers);
        let vz_w = vz.chunk(w, n_workers);
        let z_per_w = nz / n_workers;
        let z_base = w * z_per_w;
        if vx_w.len == z_per_w * plane && vy_w.len == z_per_w * plane && vz_w.len == z_per_w * plane
            && sxx.len == total && syy.len == total && szz.len == total
            && sxy.len == total && sxz.len == total && syz.len == total && inv_rho.len == total
        {
            for lz in 0..z_per_w {
                let z = z_base + lz;
                if z == 0 || z == nz - 1 { continue; }
                let z_damp: f32 = if z < 6 || z >= nz - 6 { 0.04 } else { 0.0 };
                let zc_off = z * plane;
                let zb_off = (z - 1) * plane;
                let dst_z = lz * plane;
                for iy in 1 .. ny - 1 {
                    let y_damp: f32 = if iy < 6 || iy >= ny - 6 { 0.04 } else { z_damp };
                    let rc = zc_off + iy * nx;
                    let rs = zc_off + (iy - 1) * nx;
                    let rb = zb_off + iy * nx;
                    let dst_r = dst_z + iy * nx;
                    if nx >= 18 {
                        vel_row_step(
                            vx_w[dst_r .. dst_r + nx], vy_w[dst_r .. dst_r + nx], vz_w[dst_r .. dst_r + nx],
                            sxx[rc .. rc + nx], syy[rc .. rc + nx], szz[rc .. rc + nx],
                            sxy[rc .. rc + nx], sxz[rc .. rc + nx], syz[rc .. rc + nx],
                            syy[rs .. rs + nx], sxy[rs .. rs + nx], syz[rs .. rs + nx],
                            szz[rb .. rb + nx], sxz[rb .. rb + nx], syz[rb .. rb + nx],
                            inv_rho[rc .. rc + nx],
                            nx, y_damp, dt_dx,
                        );
                    }
                }
            }
        }
    }
}

fn update_stresses(
    sxx: f32[:], syy: distinct f32[:], szz: distinct f32[:],
    sxy: distinct f32[:], sxz: distinct f32[:], syz: distinct f32[:],
    vx: distinct const f32[:], vy: distinct const f32[:], vz: distinct const f32[:],
    lam: distinct const f32[:], mu: distinct const f32[:],
    nx: i64, ny: i64, nz: i64,
    dt_dx: f32,
    n_workers: i64,
) {
    let plane = nx * ny;
    let total = plane * nz;
    par for w in n_workers {
        let sxx_w = sxx.chunk(w, n_workers);
        let syy_w = syy.chunk(w, n_workers);
        let szz_w = szz.chunk(w, n_workers);
        let sxy_w = sxy.chunk(w, n_workers);
        let sxz_w = sxz.chunk(w, n_workers);
        let syz_w = syz.chunk(w, n_workers);
        let z_per_w = nz / n_workers;
        let z_base = w * z_per_w;
        if sxx_w.len == z_per_w * plane && syy_w.len == z_per_w * plane && szz_w.len == z_per_w * plane
            && sxy_w.len == z_per_w * plane && sxz_w.len == z_per_w * plane && syz_w.len == z_per_w * plane
            && vx.len == total && vy.len == total && vz.len == total && lam.len == total && mu.len == total
        {
            for lz in 0..z_per_w {
                let z = z_base + lz;
                if z == 0 || z == nz - 1 { continue; }
                let zc_off = z * plane;
                let zt_off = (z + 1) * plane;
                let dst_z = lz * plane;
                for iy in 1 .. ny - 1 {
                    let rc = zc_off + iy * nx;
                    let rn = zc_off + (iy + 1) * nx;
                    let rt = zt_off + iy * nx;
                    let dst_r = dst_z + iy * nx;
                    if nx >= 18 {
                        stress_row_step(
                            sxx_w[dst_r .. dst_r + nx], syy_w[dst_r .. dst_r + nx], szz_w[dst_r .. dst_r + nx],
                            sxy_w[dst_r .. dst_r + nx], sxz_w[dst_r .. dst_r + nx], syz_w[dst_r .. dst_r + nx],
                            vx[rc .. rc + nx], vy[rc .. rc + nx], vz[rc .. rc + nx],
                            vx[rn .. rn + nx], vy[rn .. rn + nx], vz[rn .. rn + nx],
                            vx[rt .. rt + nx], vy[rt .. rt + nx], vz[rt .. rt + nx],
                            lam[rc .. rc + nx], mu[rc .. rc + nx],
                            nx, dt_dx,
                        );
                    }
                }
            }
        }
    }
}

fn verify_kernels() {
    var v: f32[16] = [0.5; 16];
    var ds: f32[16] = [1.0; 16];
    let vo = seis_vel_step16(v, ds, 0.05);
    for i in 0..16 {
        if vo[i] < -256.0 || vo[i] > 256.0 { exit(1); }
    }
    if !seis_cfl_ok(0.05, 6.0) { exit(2); }
}

fn main() {
    verify_kernels();
    let bench = args().len > 1 && args()[1] == "--bench";
    let nx: i64 = if bench { 128 } else { 64 };
    let ny: i64 = if bench { 128 } else { 64 };
    let nz: i64 = if bench { 64 } else { 32 };
    let n_steps: i64 = if bench { 40 } else { 20 };
    let total = nx * ny * nz;
    let dt_dx: f32 = 0.06; // vp_max = 6.0 km/s -> dt_dx * vp_max = 0.36 <= 0.5 (CFL safe)
    if !seis_cfl_ok(dt_dx, 6.0) { exit(3); }

    var vx: f32[>..] = []; var vy: f32[>..] = []; var vz: f32[>..] = [];
    var sxx: f32[>..] = []; var syy: f32[>..] = []; var szz: f32[>..] = [];
    var sxy: f32[>..] = []; var sxz: f32[>..] = []; var syz: f32[>..] = [];
    var lam: f32[>..] = []; var mu: f32[>..] = []; var inv_rho: f32[>..] = []; var rho: f32[>..] = [];

    vx.resize(total, 0.0); vy.resize(total, 0.0); vz.resize(total, 0.0);
    sxx.resize(total, 0.0); syy.resize(total, 0.0); szz.resize(total, 0.0);
    sxy.resize(total, 0.0); sxz.resize(total, 0.0); syz.resize(total, 0.0);
    lam.resize(total, 0.0); mu.resize(total, 0.0); inv_rho.resize(total, 0.0); rho.resize(total, 0.0);

    // 2-layer heterogeneous crust: sedimentary basin (z < nz/2) over granite bedrock
    // (all Lame moduli lam, mu, 2*mu <= 53.3 <= 64, strictly inside ValidModulus)
    let plane = nx * ny;
    for iz in 0..nz {
        let is_sed = iz < nz / 2;
        let r: f32 = if is_sed { 2.2 } else { 2.6 };
        let vp: f32 = if is_sed { 3.5 } else { 5.5 };
        let vs: f32 = if is_sed { 2.0 } else { 3.2 };
        let m_val = r * vs * vs;
        let l_val = r * vp * vp - 2.0 * m_val;
        let ir = 1.0 / r;
        let base_z = iz * plane;
        for i in 0..plane {
            rho[base_z + i] = r;
            inv_rho[base_z + i] = ir;
            mu[base_z + i] = m_val;
            lam[base_z + i] = l_val;
        }
    }

    let hw = min(hardware_threads(), 16);
    var n_workers: i64 = 1;
    while n_workers * 2 <= hw && (nz % (n_workers * 2)) == 0 {
        n_workers *= 2;
    }

    // 1. Zero-source equilibrium test
    update_velocities(vx, vy, vz, sxx, syy, szz, sxy, sxz, syz, inv_rho, nx, ny, nz, dt_dx, n_workers);
    update_stresses(sxx, syy, szz, sxy, sxz, syz, vx, vy, vz, lam, mu, nx, ny, nz, dt_dx, n_workers);
    var eq_err: f64 = 0.0;
    for i in 0..total {
        let e = abs(vx[i]) + abs(vy[i]) + abs(vz[i]);
        if e > eq_err { eq_err = e; }
    }
    if eq_err > 0.0 { exit(10); }

    // 2. 3D Earthquake Ricker-wavelet explosive moment-tensor source benchmark
    let src_idx = (nz / 2) * plane + (ny / 2) * nx + (nx / 2);
    let t0 = clock();
    for step in 0..n_steps {
        let tau = (step - 10) * 0.18;
        let a = 3.141592653589793 * tau;
        let ricker = ((1.0 - 2.0 * a * a) * exp(-a * a)) as f32;
        sxx[src_idx] += ricker * 10.0;
        syy[src_idx] += ricker * 10.0;
        szz[src_idx] += ricker * 10.0;

        update_velocities(vx, vy, vz, sxx, syy, szz, sxy, sxz, syz, inv_rho, nx, ny, nz, dt_dx, n_workers);
        update_stresses(sxx, syy, szz, sxy, sxz, syz, vx, vy, vz, lam, mu, nx, ny, nz, dt_dx, n_workers);
    }
    let dt_s = clock() - t0;

    var total_ke: f64 = 0.0;
    for i in 0..total {
        total_ke += seis_ke_density(vx[i], vy[i], vz[i], rho[i]);
    }
    if !(total_ke > 0.0) { exit(11); }
    let g_cs = (total * n_steps) / dt_s / 1.0e9;

    var msg: u8[>..] = [];
    format(msg, "seismic_fdtd ok | grid=", nx, "x", ny, "x", nz, " steps=", n_steps, " | ");
    format_flt(msg, dt_s * 1000.0, 2);
    format(msg, " ms (");
    format_flt(msg, g_cs, 2);
    format(msg, " G cell-steps/s) | eq_err=");
    format_flt(msg, eq_err, 7);
    format(msg, " | ke=");
    format_flt(msg, total_ke, 2);
    print(msg);
}
