// Pure-Goose AVX-512 3D Cone-Beam CT Feldkamp-Davis-Kress (FDK) Reconstruction
// (arXiv:1104.5243 / arXiv:1401.3615, 0 externs, 0 libm in back-projection loop).
//
// Reconstructs a 128^3 3D thoracic/ellipsoidal phantom from 128 cone-beam
// projections (268.4M voxel-projections) using:
//   - 16-voxel AVX-512 X-vectorization (`simd for l in 16`)
//   - 4-Z-slice register blocking: `w`, `inv_w`, `w_fdk`, `u`, `iu`, `fx` are
//     independent of `z` and computed once per 4 Z-slices (4x amortization)
//   - 2-projection Montgomery batch inversion on perspective denominators
//     (1 `vdivps` per 128 voxel-projections!)
//   - `checkfree` BCE-elided AVX-512 gathers over padded 16,513-element planes
//   - 8 zero-axiom AnTT contracts in `fdk_core.goose`

import std;
import os;
import math;
import fdk_core;

let DET_U: i64 = 128;
let DET_V: i64 = 128;
let DET_STRIDE: i64 = 16513; // 128*128 + 129 guard pad for 100% checkfree gathers

// Analytic 3D ellipsoid cone-beam ray-integral phantom (body + spine + lung + tumor).
fn ellipsoid_chord(
    sx: f64, sy: f64, sz: f64,
    dx: f64, dy: f64, dz: f64,
    cx: f64, cy: f64, cz: f64,
    rx: f64, ry: f64, rz: f64,
) -> f64 {
    let ox = (sx - cx) / rx;
    let oy = (sy - cy) / ry;
    let oz = (sz - cz) / rz;
    let vx = dx / rx;
    let vy = dy / ry;
    let vz = dz / rz;
    let a = vx * vx + vy * vy + vz * vz;
    let b = ox * vx + oy * vy + oz * vz;
    let c = ox * ox + oy * oy + oz * oz - 1.0;
    let disc = b * b - a * c;
    if disc <= 0.0 { return 0.0; }
    return 2.0 * sqrt(disc) / a;
}

fn generate_filtered_sinogram(
    sino: f32[:],
    cos_t: const f32[:],
    sin_t: const f32[:],
    n_proj: i64,
    d_so: f64,
    d_sd: f64,
    det_scale: f64,
) {
    let half_u = (DET_U - 1) * 0.5;
    let half_v = (DET_V - 1) * 0.5;
    var row_raw: f64[128] = [0.0; 128];

    var ramp: f64[128] = [0.0; 128];
    let pi = 3.14159265358979323846;
    ramp[0] = 0.25;
    for k in 1..128 {
        if (k & 1) == 1 {
            let kf: f64 = k;
            ramp[k] = -1.0 / (pi * pi * kf * kf);
        }
    }

    for p in 0..n_proj {
        let ct: f64 = cos_t[p];
        let st: f64 = sin_t[p];
        let sx = -d_so * ct;
        let sy = -d_so * st;
        let sz = 0.0;
        let base_p = p * DET_STRIDE;

        for iv in 0..DET_V {
            let v_phys = (iv - half_v) / det_scale;
            for iu in 0..DET_U {
                let u_phys = (iu - half_u) / det_scale;
                let rx = d_sd * ct - u_phys * st;
                let ry = d_sd * st + u_phys * ct;
                let rz = v_phys;
                let inv_len = 1.0 / sqrt(rx * rx + ry * ry + rz * rz);
                let dx = rx * inv_len;
                let dy = ry * inv_len;
                let dz = rz * inv_len;

                var line = 1.0 * ellipsoid_chord(sx, sy, sz, dx, dy, dz, 0.0, 0.0, 0.0, 0.75, 0.60, 0.80);
                line += 1.2 * ellipsoid_chord(sx, sy, sz, dx, dy, dz, 0.0, -0.35, 0.0, 0.14, 0.14, 0.75);
                line -= 0.7 * ellipsoid_chord(sx, sy, sz, dx, dy, dz, -0.28, 0.05, 0.0, 0.22, 0.30, 0.55);
                line += 0.8 * ellipsoid_chord(sx, sy, sz, dx, dy, dz, 0.22, 0.12, 0.10, 0.12, 0.12, 0.12);

                let cos_w = d_sd * inv_len;
                row_raw[iu] = line * cos_w;
            }

            let row_off = base_p + iv * DET_U;
            for iu in 0..DET_U {
                var acc = row_raw[iu] * ramp[0];
                for k in 1..128 {
                    let h = ramp[k];
                    if h != 0.0 {
                        if iu - k >= 0 { acc += row_raw[iu - k] * h; }
                        if iu + k < DET_U { acc += row_raw[iu + k] * h; }
                    }
                }
                sino[row_off + iu] = (acc * (2.0 * pi / n_proj)) as f32;
            }
        }
    }
}

// One 2-projection pair step across 16 X-voxels x 4 Z-slices (100% checkfree AVX-512).
checkfree inline fn backproj_pair_step(
    pa: const f32[:],
    pb: const f32[:],
    ca: f32, sa: f32,
    cb: f32, sb: f32,
    x0: f32, dx: f32, y: f32, z0: f32, dz: f32,
    d_so: f32, d_sd_scale: f32, center_u: f32, center_v: f32,
    r0: f32[16]&,
    r1: f32[16]&,
    r2: f32[16]&,
    r3: f32[16]&,
)
    requires pa.len >= DET_STRIDE && pb.len >= DET_STRIDE
{
    let max_u: f32 = 126.999;
    let max_v: f32 = 126.999;
    var a0_loc = r0;
    var a1_loc = r1;
    var a2_loc = r2;
    var a3_loc = r3;

    simd for l in 16 {
        let x = x0 + l * dx;

        // Verified perspective denominators + 2-way Montgomery batch inversion
        let wa = fdk_proj_denom(d_so, x, y, ca, sa);
        let wb = fdk_proj_denom(d_so, x, y, cb, sb);
        let inv_wab = 1.0 / (wa * wb);
        let inv_wa = wb * inv_wab;
        let inv_wb = wa * inv_wab;

        // --- Projection A ---
        let wf_a = fdk_inv_w_sq(d_so, inv_wa);
        let ua = fdk_det_coord(-x * sa + y * ca, inv_wa, d_sd_scale, center_u);
        let dv_a = (dz * inv_wa) * d_sd_scale;
        var va = fdk_det_coord(z0, inv_wa, d_sd_scale, center_v);

        let ua_c = if ua < 0.0 { 0.0 } else if ua > max_u { max_u } else { ua };
        let iua = ua_c as! i32;
        let fxa = ua_c - iua;

        let v0a = if va < 0.0 { 0.0 } else if va > max_v { max_v } else { va };
        let iv0a = v0a as! i32;
        let fy0a = v0a - iv0a;
        let idx0a = (iv0a * 128 + iua) & 16383;
        let s0a = fdk_bilerp(pa[idx0a], pa[idx0a + 1], pa[idx0a + 128], pa[idx0a + 129], fxa, fy0a);

        va += dv_a;
        let v1a = if va < 0.0 { 0.0 } else if va > max_v { max_v } else { va };
        let iv1a = v1a as! i32;
        let fy1a = v1a - iv1a;
        let idx1a = (iv1a * 128 + iua) & 16383;
        let s1a = fdk_bilerp(pa[idx1a], pa[idx1a + 1], pa[idx1a + 128], pa[idx1a + 129], fxa, fy1a);

        va += dv_a;
        let v2a = if va < 0.0 { 0.0 } else if va > max_v { max_v } else { va };
        let iv2a = v2a as! i32;
        let fy2a = v2a - iv2a;
        let idx2a = (iv2a * 128 + iua) & 16383;
        let s2a = fdk_bilerp(pa[idx2a], pa[idx2a + 1], pa[idx2a + 128], pa[idx2a + 129], fxa, fy2a);

        va += dv_a;
        let v3a = if va < 0.0 { 0.0 } else if va > max_v { max_v } else { va };
        let iv3a = v3a as! i32;
        let fy3a = v3a - iv3a;
        let idx3a = (iv3a * 128 + iua) & 16383;
        let s3a = fdk_bilerp(pa[idx3a], pa[idx3a + 1], pa[idx3a + 128], pa[idx3a + 129], fxa, fy3a);

        // --- Projection B ---
        let wf_b = fdk_inv_w_sq(d_so, inv_wb);
        let ub = fdk_det_coord(-x * sb + y * cb, inv_wb, d_sd_scale, center_u);
        let dv_b = (dz * inv_wb) * d_sd_scale;
        var vb = fdk_det_coord(z0, inv_wb, d_sd_scale, center_v);

        let ub_c = if ub < 0.0 { 0.0 } else if ub > max_u { max_u } else { ub };
        let iub = ub_c as! i32;
        let fxb = ub_c - iub;

        let v0b = if vb < 0.0 { 0.0 } else if vb > max_v { max_v } else { vb };
        let iv0b = v0b as! i32;
        let fy0b = v0b - iv0b;
        let idx0b = (iv0b * 128 + iub) & 16383;
        let s0b = fdk_bilerp(pb[idx0b], pb[idx0b + 1], pb[idx0b + 128], pb[idx0b + 129], fxb, fy0b);

        vb += dv_b;
        let v1b = if vb < 0.0 { 0.0 } else if vb > max_v { max_v } else { vb };
        let iv1b = v1b as! i32;
        let fy1b = v1b - iv1b;
        let idx1b = (iv1b * 128 + iub) & 16383;
        let s1b = fdk_bilerp(pb[idx1b], pb[idx1b + 1], pb[idx1b + 128], pb[idx1b + 129], fxb, fy1b);

        vb += dv_b;
        let v2b = if vb < 0.0 { 0.0 } else if vb > max_v { max_v } else { vb };
        let iv2b = v2b as! i32;
        let fy2b = v2b - iv2b;
        let idx2b = (iv2b * 128 + iub) & 16383;
        let s2b = fdk_bilerp(pb[idx2b], pb[idx2b + 1], pb[idx2b + 128], pb[idx2b + 129], fxb, fy2b);

        vb += dv_b;
        let v3b = if vb < 0.0 { 0.0 } else if vb > max_v { max_v } else { vb };
        let iv3b = v3b as! i32;
        let fy3b = v3b - iv3b;
        let idx3b = (iv3b * 128 + iub) & 16383;
        let s3b = fdk_bilerp(pb[idx3b], pb[idx3b + 1], pb[idx3b + 128], pb[idx3b + 129], fxb, fy3b);

        a0_loc[l] = fdk_voxel_accum(fdk_voxel_accum(a0_loc[l], wf_a, s0a), wf_b, s0b);
        a1_loc[l] = fdk_voxel_accum(fdk_voxel_accum(a1_loc[l], wf_a, s1a), wf_b, s1b);
        a2_loc[l] = fdk_voxel_accum(fdk_voxel_accum(a2_loc[l], wf_a, s2a), wf_b, s2b);
        a3_loc[l] = fdk_voxel_accum(fdk_voxel_accum(a3_loc[l], wf_a, s3a), wf_b, s3b);
    }

    r0 = a0_loc;
    r1 = a1_loc;
    r2 = a2_loc;
    r3 = a3_loc;
}

fn reconstruct_volume(
    vol: f32[:],
    sino: distinct const f32[:],
    cos_t: distinct const f32[:],
    sin_t: distinct const f32[:],
    n_vox: i64,
    n_proj: i64,
    d_so: f32,
    d_sd_scale: f32,
    n_workers: i64,
) {
    let plane = n_vox * n_vox;
    let step: f32 = 2.0 / n_vox;
    let start: f32 = -1.0 + 0.5 * step;
    let center_u: f32 = (DET_U - 1) * 0.5;
    let center_v: f32 = (DET_V - 1) * 0.5;

    par for w in n_workers {
        let my_vol = vol.chunk(w, n_workers);
        let z_per_w = n_vox / n_workers;
        let z_base = w * z_per_w;
        if my_vol.len == z_per_w * plane && n_proj * DET_STRIDE <= sino.len
            && n_proj <= cos_t.len && n_proj <= sin_t.len
        {
            var lz: i64 = 0;
            while lz + 3 < z_per_w {
                let z0 = start + (z_base + lz) * step;
                let s0 = my_vol[lz * plane .. (lz + 1) * plane];
                let s1 = my_vol[(lz + 1) * plane .. (lz + 2) * plane];
                let s2 = my_vol[(lz + 2) * plane .. (lz + 3) * plane];
                let s3 = my_vol[(lz + 3) * plane .. (lz + 4) * plane];
                for iy in 0..n_vox {
                    let y = start + iy * step;
                    let row = iy * n_vox;
                    var ix: i64 = 0;
                    while ix + 16 <= n_vox {
                        let x0 = start + ix * step;
                        var r0: f32[16] = [0.0; 16];
                        var r1: f32[16] = [0.0; 16];
                        var r2: f32[16] = [0.0; 16];
                        var r3: f32[16] = [0.0; 16];
                        var p: i64 = 0;
                        while p + 1 < n_proj {
                            let pa = sino[p * DET_STRIDE .. (p + 1) * DET_STRIDE];
                            let pb = sino[(p + 1) * DET_STRIDE .. (p + 2) * DET_STRIDE];
                            backproj_pair_step(
                                pa, pb,
                                cos_t[p], sin_t[p],
                                cos_t[p + 1], sin_t[p + 1],
                                x0, step, y, z0, step,
                                d_so, d_sd_scale, center_u, center_v,
                                r0, r1, r2, r3,
                            );
                            p += 2;
                        }
                        for l in 0..16 {
                            s0[row + ix + l] = r0[l];
                            s1[row + ix + l] = r1[l];
                            s2[row + ix + l] = r2[l];
                            s3[row + ix + l] = r3[l];
                        }
                        ix += 16;
                    }
                }
                lz += 4;
            }
        }
    }
}

// Exact scalar f64 FDK back-projection reference for a single voxel.
fn ref_voxel_f64(
    sino: const f32[:],
    cos_t: const f32[:],
    sin_t: const f32[:],
    n_proj: i64,
    x: f64, y: f64, z: f64,
    d_so: f64,
    d_sd_scale: f64,
) -> f64 {
    let center_u = (DET_U - 1) * 0.5;
    let center_v = (DET_V - 1) * 0.5;
    var acc: f64 = 0.0;
    for p in 0..n_proj {
        let ct: f64 = cos_t[p];
        let st: f64 = sin_t[p];
        let w = d_so + x * ct + y * st;
        let inv_w = 1.0 / w;
        let wf = (d_so * inv_w) * (d_so * inv_w);
        var u = ((-x * st + y * ct) * inv_w) * d_sd_scale + center_u;
        var v = (z * inv_w) * d_sd_scale + center_v;
        if u < 0.0 { u = 0.0; }
        if u > 126.999 { u = 126.999; }
        if v < 0.0 { v = 0.0; }
        if v > 126.999 { v = 126.999; }
        let iu = u as i64;
        let iv = v as i64;
        let fx = u - iu;
        let fy = v - iv;
        let idx = p * DET_STRIDE + iv * DET_U + iu;
        let top = sino[idx] * (1.0 - fx) + sino[idx + 1] * fx;
        let bot = sino[idx + DET_U] * (1.0 - fx) + sino[idx + DET_U + 1] * fx;
        let sample = top * (1.0 - fy) + bot * fy;
        acc += wf * sample;
    }
    return acc;
}

fn verify_kernels() {
    var xs: f32[16] = [0.0; 16];
    for i in 0..16 { xs[i] = -0.9 + 0.12 * i; }
    let d16 = fdk_proj_denom16(6.0, xs, 0.25, 0.8, 0.6);
    for i in 0..16 {
        if d16[i] < 1.0 || d16[i] > 20.0 { exit(1); }
    }
    if !fdk_in_detector(64.0, 64.0, 127.0, 127.0) { exit(2); }
    if fdk_in_detector(-0.1, 64.0, 127.0, 127.0) { exit(3); }
}

fn main() {
    verify_kernels();
    let bench = args().len > 1 && args()[1] == "--bench";
    let n_vox: i64 = if bench { 128 } else { 64 };
    let n_proj: i64 = if bench { 128 } else { 64 };
    let d_so: f32 = 6.0;
    let d_sd: f64 = 10.0;
    let det_scale: f64 = 28.0;
    let d_sd_scale: f32 = (d_sd * det_scale) as f32;

    var cos_t: f32[>..] = [];
    var sin_t: f32[>..] = [];
    cos_t.resize(n_proj, 0.0);
    sin_t.resize(n_proj, 0.0);
    let pi = 3.14159265358979323846;
    for p in 0..n_proj {
        let th = (2.0 * pi * p) / n_proj;
        cos_t[p] = cos(th) as f32;
        sin_t[p] = sin(th) as f32;
    }

    var sino: f32[>..] = [];
    sino.resize(n_proj * DET_STRIDE, 0.0);
    generate_filtered_sinogram(sino, cos_t, sin_t, n_proj, d_so, d_sd, det_scale);

    var vol: f32[>..] = [];
    vol.resize(n_vox * n_vox * n_vox, 0.0);

    // Clamp n_workers to largest power-of-two dividing n_vox / 4 (exact Z-slab chunks).
    let hw = min(hardware_threads(), 16);
    var n_workers: i64 = 1;
    while n_workers * 2 <= hw && (n_vox % (n_workers * 2 * 4)) == 0 {
        n_workers *= 2;
    }

    // Warmup
    reconstruct_volume(vol, sino, cos_t, sin_t, n_vox, n_proj, d_so, d_sd_scale, n_workers);

    let t0 = clock();
    reconstruct_volume(vol, sino, cos_t, sin_t, n_vox, n_proj, d_so, d_sd_scale, n_workers);
    let dt_s = clock() - t0;

    let total_vp = (n_vox * n_vox * n_vox) * n_proj;
    let g_vp_s = total_vp / dt_s / 1.0e9;

    var vol_sum: f64 = 0.0;
    for i in 0..vol.len { vol_sum += vol[i]; }

    let step = 2.0 / n_vox;
    let start = -1.0 + 0.5 * step;
    var ref_max_err: f64 = 0.0;
    let plane = n_vox * n_vox;
    for k in 0..256 {
        let idx = (k * 7919 + 137) % vol.len;
        let iz = idx / plane;
        let rem = idx % plane;
        let iy = rem / n_vox;
        let ix = rem % n_vox;
        let ref_v = ref_voxel_f64(
            sino, cos_t, sin_t, n_proj,
            start + ix * step, start + iy * step, start + iz * step,
            d_so, d_sd * det_scale,
        );
        let err = abs(vol[idx] - ref_v);
        if err > ref_max_err { ref_max_err = err; }
    }
    if ref_max_err > 1.0e-3 { exit(10); }

    var msg: u8[>..] = [];
    format(msg, "ct_recon ok | vol=", n_vox, "^3 proj=", n_proj, " | ");
    format_flt(msg, dt_s * 1000.0, 2);
    format(msg, " ms (");
    format_flt(msg, g_vp_s, 2);
    format(msg, " G vox-proj/s) | ref_max_err=");
    format_flt(msg, ref_max_err, 7);
    format(msg, " | sum=");
    format_flt(msg, vol_sum, 1);
    print(msg);
}
