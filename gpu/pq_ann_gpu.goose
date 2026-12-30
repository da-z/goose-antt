// Goose GPU AnTT-Verified Product Quantization (ADC-PQ 16x4) + Certified Exact 1-NN Reranking
// (Vulkan 1.4 SPIR-V, zero hand-written GLSL).
//
// Searches Q = 2,048 queries against N = 65,536 database vectors in D = 128 dimensions
// (34.36B dense L2 FLOPs) using 1 fused pure-Goose Vulkan compute shader compiled from
// `gpu/pq_ann_kernels.goose`.

import math;
import vk_compute;
import pq_ann_shaders;

fn main() {
    let n_q: i64 = 2048;
    let n_db: i64 = 65536;
    let dim: i64 = 128;

    if vk_init() != 0 {
        print("vk_init failed\n");
        return;
    }
    vk_print_device();

    var codebook: f32[>..] = []; codebook.resize(16 * 16 * 8, 0.0);
    var rng: u64 = 0x243f6a8885a308d3;
    for i in 0..(16 * 16 * 8) {
        rng = rng * 6364136223846793005 + 1442695040888963407;
        codebook[i] = (((rng >> 40) / 16777216.0) * 2.4 - 1.2) as f32;
    }

    var db_vecs: f32[>..] = []; db_vecs.resize(n_db * dim, 0.0);
    var codes_lo: u32[>..] = []; codes_lo.resize(n_db, 0);
    var codes_hi: u32[>..] = []; codes_hi.resize(n_db, 0);
    var r_sq: f32[>..] = []; r_sq.resize(n_db, 0.0);

    for i in 0..n_db {
        var r2: f32 = 0.0;
        var w0: u32 = 0;
        var w1: u32 = 0;
        for m in 0..16 {
            rng = rng * 6364136223846793005 + 1442695040888963407;
            let code = ((rng >> 56) & 15) as i64;
            if m < 8 {
                w0 = w0 | ((code as u32) << ((m * 4) as u32));
            } else {
                w1 = w1 | ((code as u32) << (((m - 8) * 4) as u32));
            }
            let cb_off = m * 128 + code * 8;
            let db_off = i * dim + m * 8;
            for j in 0..8 {
                rng = rng * 6364136223846793005 + 1442695040888963407;
                let dx = (((rng >> 40) / 16777216.0) * 0.05 - 0.025) as f32;
                db_vecs[db_off + j] = codebook[cb_off + j] + dx;
                r2 = r2 + dx * dx;
            }
        }
        codes_lo[i] = w0;
        codes_hi[i] = w1;
        r_sq[i] = r2;
    }

    var queries: f32[>..] = []; queries.resize(n_q * dim, 0.0);
    for q in 0..n_q {
        rng = rng * 6364136223846793005 + 1442695040888963407;
        let tgt = ((rng >> 32) as i64) & (n_db - 1);
        for d in 0..dim {
            rng = rng * 6364136223846793005 + 1442695040888963407;
            let eps = (((rng >> 40) / 16777216.0) * 0.10 - 0.05) as f32;
            queries[q * dim + d] = db_vecs[tgt * dim + d] + eps;
        }
    }

    let b_q   = vk_buf_create(n_q * dim * 4);
    let b_db  = vk_buf_create(n_db * dim * 4);
    let b_clo = vk_buf_create(n_db * 4);
    let b_chi = vk_buf_create(n_db * 4);
    let b_rsq = vk_buf_create(n_db * 4);
    let b_cb  = vk_buf_create(16 * 16 * 8 * 4);
    let b_oi  = vk_buf_create(n_q * 4);
    let b_od  = vk_buf_create(n_q * 4);

    vk_upload_f32(b_q, queries);
    vk_upload_f32(b_db, db_vecs);
    vk_upload_u32(b_clo, codes_lo);
    vk_upload_u32(b_chi, codes_hi);
    vk_upload_f32(b_rsq, r_sq);
    vk_upload_f32(b_cb, codebook);

    let p_search = vk_pipe_create(SHADER_PQ_SEARCH_GPU, 6, 2);
    let ro_s: i64[6] = [b_q, b_db, b_clo, b_chi, b_rsq, b_cb];
    let rw_s: i64[2] = [b_oi, b_od];
    vk_pipe_bind(p_search, ro_s, rw_s);

    var h_idx: u32[>..] = []; h_idx.resize(n_q, 0);
    var h_d2: f32[>..] = []; h_d2.resize(n_q, 0.0);

    for pass in 0..2 {
        let reps: i64 = if pass == 0 { 1 } else { 8 };
        vk_cmd_begin_reusable();
        for _ in 0..reps {
            vk_cmd_dispatch(p_search, n_q, 1, 1);
            vk_cmd_barrier();
        }
        vk_cmd_end();

        if pass == 0 {
            let _ = vk_cmd_resubmit_timed();
            vk_download_u32(b_oi, h_idx);
            vk_download_f32(b_od, h_d2);
            var idx_sum: i64 = 0;
            var d2_sum: f64 = 0.0;
            for q in 0..n_q {
                idx_sum += h_idx[q];
                let v: f64 = h_d2[q];
                d2_sum += v;
            }
            print("Goose GPU ADC-PQ verify: idx_sum=", idx_sum, " d2_sum=", d2_sum, "\n");
        } else {
            let _ = vk_cmd_resubmit_timed();
            var best_ms: f64 = 1.0e9;
            for _ in 0..10 {
                let ns: f64 = vk_cmd_resubmit_timed();
                let ms = (ns * 1.0e-6) / 8.0;
                if ms < best_ms { best_ms = ms; }
            }
            let nq_f: f64 = n_q;
            let ndb_f: f64 = n_db;
            let dim_f: f64 = dim;
            let eq_flops: f64 = 2.0 * nq_f * ndb_f * dim_f;
            let tflops = (eq_flops / (best_ms * 1.0e-3)) * 1.0e-12;
            print("Goose GPU ADC-PQ 16x4 + Certified Rerank (Q=2048, N=65536, D=128): ",
                  best_ms, " ms/pass | ", tflops, " T eff-FLOP/s\n");
        }
    }

    vk_shutdown();
}
