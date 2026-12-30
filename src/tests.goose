// Native Goose regression and soundness test suite for `goose-antt`.
//
// Run with:
//   ./bin/goose run src/tests.goose
//
// Covers lexer/parser, manifest validation, tautology & axiom rejection,
// multi-output `simd for` scoping/shadowing checks, and FFI policy enforcement.

import std;
import os;
import strbuf;
import ast;
import lexer;
import manifest;
import parser;
import gpu_check;
import emit_types;
import emit_needs;
import emit_model;
import runner;

fn check_true(cond: bool, msg: const u8[:]) {
    if !cond {
        var out: u8[>..] = [];
        format(out, "FAIL: ", msg, "\n");
        write_stderr(out);
        exit(1);
    }
}

fn check_emit_rejects(goose_src: const u8[:], manifest_json: const u8[:], expected_sub: const u8[:], label: const u8[:]) {
    var m = ProjectManifest {};
    var err: u8[>..] = [];
    if !load_manifest_text(manifest_json, m, err) {
        check_true(find(err, expected_sub) >= 0, label);
        return;
    }
    var pool = AstPool {};
    let fid = parse_goose(goose_src, "a.goose", "a.goose", pool, err);
    if fid == NO_ID {
        check_true(find(err, expected_sub) >= 0, label);
        return;
    }
    var aliases: TypeAliasEntry[>..] = [];
    var prefixes: TypePrefixEntry[>..] = [];
    var plan_arena: u8[>..] = [];
    var plans: ContractPlan[>..] = [];
    var ordered: i64[>..] = [];
    var model_lib: u8[>..] = [];
    var emitted = EmittedFiles {};

    let ok = collect_type_aliases(pool, aliases, err)
        && collect_type_prefixes(pool, m.arena, m.type_prefixes, prefixes, err)
        && build_plans(m, pool, plan_arena, plans, err)
        && build_model_targets(m, pool, plans, ordered, err)
        && emit_model_module(m, pool, ordered, prefixes, aliases, model_lib, err)
        && emit_all_projects(m, pool, "/tmp", model_lib, emitted, err);
    if ok {
        var msg: u8[>..] = [];
        format(msg, label, " unexpectedly succeeded (expected error containing '", expected_sub, "')");
        check_true(false, msg);
    }
    if find(err, expected_sub) < 0 {
        var msg: u8[>..] = [];
        format(msg, label, " got '", err, "', expected '", expected_sub, "'");
        check_true(false, msg);
    }
}

fn test_lexer_and_parser() {
    var arena: u8[>..] = [];
    var toks: Token[>..] = [];
    var err: u8[>..] = [];
    let ok = lex_goose("fn f(x: u64) -> u64 { return (x as! u64) >> 1; }", "t.goose", arena, toks, err);
    check_true(ok, "lexer basic");

    var pool = AstPool {};
    let fid = parse_goose(
        "struct Pair { a: u64, b: u64 }\nfn f(x: u64) -> Pair { return Pair { a: x, b: x + 1 }; }\n",
        "t.goose", "t.goose", pool, err
    );
    check_true(fid != NO_ID, "parser struct + fn");
    check_true(pool.files[fid].structs_len == 1, "struct count");
    check_true(pool.files[fid].fns_len == 1, "fn count");
}

fn test_tautology_and_axiom_rejection() {
    let src = "fn id(x: u64) -> u64 { return x; }\n";
    check_emit_rejects(
        src,
        "{\"name\":\"t\",\"sources\":[\"a.goose\"],\"contracts\":[{\"func\":\"id\",\"ensures-antt\":\"⊤\"}]}",
        "tautolog",
        "reject tautological ensures"
    );
    check_emit_rejects(
        src,
        "{\"name\":\"t\",\"sources\":[\"a.goose\"],\"axioms\":[\"bad_ax\"],\"contracts\":[{\"func\":\"id\",\"ensures-antt\":\"result ≡ x\"}]}",
        "axiom",
        "reject declared axioms"
    );
}

fn test_multi_output_simd_rejections() {
    let man = "{\"name\":\"t\",\"sources\":[\"a.goose\"],\"contracts\":[{\"func\":\"f\",\"ensures-antt\":\"result.a.l0 ≡ x.l0\"}]}";

    // Shadowing a generated SIMD lane parameter (`x__l`) must be rejected.
    check_emit_rejects(
        "struct Pair { a: u64[8], b: u64[8] }\nfn f(x: u64[8]) -> Pair { var a: u64[8] = [0; 8]; var b: u64[8] = [0; 8]; simd for l in 8 { let u = x[l]; let x__l: u64 = 0; a[l] = u + x[l]; b[l] = x__l; } return Pair { a: a, b: b }; }\n",
        man,
        "shadows",
        "reject lane parameter shadowing"
    );

    // Duplicate assignment to the same output array inside `simd for`.
    check_emit_rejects(
        "struct Pair { a: u64[8], b: u64[8] }\nfn f(x: u64[8]) -> Pair { var a: u64[8] = [0; 8]; var b: u64[8] = [0; 8]; simd for l in 8 { a[l] = x[l]; a[l] = x[l]; b[l] = x[l]; } return Pair { a: a, b: b }; }\n",
        man,
        "AssignStmt",
        "reject duplicate output assignment"
    );

    // Read-after-write of a SIMD output array inside `simd for`.
    check_emit_rejects(
        "struct Pair { a: u64[8], b: u64[8] }\nfn f(x: u64[8]) -> Pair { var a: u64[8] = [0; 8]; var b: u64[8] = [0; 8]; simd for l in 8 { a[l] = x[l]; b[l] = a[l]; } return Pair { a: a, b: b }; }\n",
        man,
        "cannot read",
        "reject output array read inside simd for"
    );
}

fn test_ffi_policy() {
    var m = ProjectManifest {};
    var err: u8[>..] = [];
    let ok = load_manifest_text(
        "{\"name\":\"t\",\"sources\":[\"a.goose\"],\"contracts\":[{\"func\":\"f\",\"ensures-antt\":\"result ≡ x\"}]}",
        m, err
    );
    check_true(ok, "manifest for ffi test");

    var ext_arena: u8[>..] = [];
    var externs: ExternAuditEntry[>..] = [];
    externs.push(ExternAuditEntry {
        file: sym_add(ext_arena, "a.goose"),
        name: sym_add(ext_arena, "secret_c_fn"),
        c_symbol: sym_add(ext_arena, "secret_c_fn"),
        is_pure: false,
        line: 3,
    });
    var lines: u8[>..] = [];
    let allowed = enforce_ffi_policy(m, ext_arena, externs, lines, err);
    check_true(!allowed, "reject unlisted extern");
    check_true(find(err, "allow-ffi") >= 0, "ffi error mentions allow-ffi");
}

fn test_gpu_safety_checker() {
    // 1. Reject gpu_barrier() inside thread-divergent if (lx < 16)
    {
        var pool = AstPool {};
        var err: u8[>..] = [];
        let src = "fn bad_bar(out: distinct f32[:]) { gpu_workgroup(64, 1, 1); let lx: u32 = gpu_lx(); if lx < 16 { gpu_barrier(); } out[lx] = 1.0; }";
        check_true(parse_goose(src, "t.goose", "t.goose", pool, err) >= 0, "parse bad_bar");
        let _, ok = check_gpu_kernel_safety(pool, pool.fns[0], err);
        check_true(!ok, "reject divergent gpu_barrier");
        check_true(find(err, "non-uniform barrier") >= 0, "error mentions non-uniform barrier");
    }
    // 2. Reject gpu_barrier() after a thread-divergent early return
    {
        var pool = AstPool {};
        var err: u8[>..] = [];
        let src = "fn bad_ret(out: distinct f32[:]) { gpu_workgroup(64, 1, 1); let lx: u32 = gpu_lx(); if lx == 0 { return; } gpu_barrier(); out[lx] = 1.0; }";
        check_true(parse_goose(src, "t.goose", "t.goose", pool, err) >= 0, "parse bad_ret");
        let _, ok = check_gpu_kernel_safety(pool, pool.fns[0], err);
        check_true(!ok, "reject barrier after divergent return");
    }
    // 3. Reject shared memory exceeding 48 KB (49152 bytes)
    {
        var pool = AstPool {};
        var err: u8[>..] = [];
        let src = "fn bad_smem(out: distinct f32[:]) { gpu_workgroup(64, 1, 1); var s_big: f32[16384] = [0.0; 16384]; out[0] = s_big[0]; }";
        check_true(parse_goose(src, "t.goose", "t.goose", pool, err) >= 0, "parse bad_smem");
        let _, ok = check_gpu_kernel_safety(pool, pool.fns[0], err);
        check_true(!ok, "reject >48 KB shared memory");
        check_true(find(err, "48 KB") >= 0, "error mentions 48 KB");
    }
    // 4. Reject constant out-of-bounds shared memory index
    {
        var pool = AstPool {};
        var err: u8[>..] = [];
        let src = "fn bad_oob(out: distinct f32[:]) { gpu_workgroup(64, 1, 1); var s_a: f32[32] = [0.0; 32]; out[0] = s_a[32]; }";
        check_true(parse_goose(src, "t.goose", "t.goose", pool, err) >= 0, "parse bad_oob");
        let _, ok = check_gpu_kernel_safety(pool, pool.fns[0], err);
        check_true(!ok, "reject constant SMEM OOB");
        check_true(find(err, "out of bounds") >= 0, "error mentions out of bounds");
    }
    // 5. Accept workgroup-uniform early return before gpu_barrier()
    {
        var pool = AstPool {};
        var err: u8[>..] = [];
        let src = "fn good_wg(out: distinct f32[:], act: const u32[:]) { gpu_workgroup(64, 1, 1); var s_a: f32[64] = [0.0; 64]; let wg: u32 = gpu_wg_x(); let lx: u32 = gpu_lx(); if act[wg] == 0 { return; } s_a[lx] = 1.0; gpu_barrier(); out[wg * 64 + lx] = s_a[0]; }";
        check_true(parse_goose(src, "t.goose", "t.goose", pool, err) >= 0, "parse good_wg");
        let smem_b, ok = check_gpu_kernel_safety(pool, pool.fns[0], err);
        check_true(ok, "accept uniform early return + valid SMEM");
        check_true(smem_b == 256, "exact SMEM byte count = 256");
    }
    // 6. Reject back-edge divergent break in while loop before gpu_barrier()
    {
        var pool = AstPool {};
        var err: u8[>..] = [];
        let src = "fn bad_loop_brk(out: distinct f32[:]) { gpu_workgroup(64, 1, 1); let lx: u32 = gpu_lx(); var s: u32 = 8; while s > 0 { gpu_barrier(); if lx == 0 { break; } s = s - 1; } out[lx] = 1.0; }";
        check_true(parse_goose(src, "t.goose", "t.goose", pool, err) >= 0, "parse bad_loop_brk");
        let _, ok = check_gpu_kernel_safety(pool, pool.fns[0], err);
        check_true(!ok, "reject barrier with back-edge divergent break");
    }
    // 7. Reject divergent return inside loop followed by post-loop gpu_barrier()
    {
        var pool = AstPool {};
        var err: u8[>..] = [];
        let src = "fn bad_loop_ret(out: distinct f32[:]) { gpu_workgroup(64, 1, 1); let lx: u32 = gpu_lx(); for i in 0..4 { if lx == 0 { return; } } gpu_barrier(); out[lx] = 1.0; }";
        check_true(parse_goose(src, "t.goose", "t.goose", pool, err) >= 0, "parse bad_loop_ret");
        let _, ok = check_gpu_kernel_safety(pool, pool.fns[0], err);
        check_true(!ok, "reject post-loop barrier after in-loop divergent return");
    }
    // 8. Reject gpu_subgroup_barrier() under gpu_ly() when wg_x < 32, accept when wg_x == 32
    {
        var pool = AstPool {};
        var err: u8[>..] = [];
        let src = "fn bad_sg(out: distinct f32[:]) { gpu_workgroup(16, 4, 1); let ly: u32 = gpu_ly(); if ly == 0 { gpu_subgroup_barrier(); } out[0] = 1.0; }";
        check_true(parse_goose(src, "t.goose", "t.goose", pool, err) >= 0, "parse bad_sg");
        let _, ok = check_gpu_kernel_safety(pool, pool.fns[0], err);
        check_true(!ok, "reject subgroup barrier under gpu_ly when wg_x == 16");
    }
    {
        var pool = AstPool {};
        var err: u8[>..] = [];
        let src = "fn good_sg(out: distinct f32[:]) { gpu_workgroup(32, 4, 1); let ly: u32 = gpu_ly(); if ly == 0 { gpu_subgroup_barrier(); } out[0] = 1.0; }";
        check_true(parse_goose(src, "t.goose", "t.goose", pool, err) >= 0, "parse good_sg");
        let _, ok = check_gpu_kernel_safety(pool, pool.fns[0], err);
        check_true(ok, "accept subgroup barrier under gpu_ly when wg_x == 32");
    }
    // 9. Reject gpu_barrier() inside par for
    {
        var pool = AstPool {};
        var err: u8[>..] = [];
        let src = "fn bad_par(out: distinct f32[:]) { par for i in 0..100 { gpu_barrier(); out[i] = 1.0; } }";
        check_true(parse_goose(src, "t.goose", "t.goose", pool, err) >= 0, "parse bad_par");
        let _, ok = check_gpu_kernel_safety(pool, pool.fns[0], err);
        check_true(!ok, "reject barrier inside par for");
    }
    // 10. Reject negative constant SMEM index and check F16/Vec4 byte sizing
    {
        var pool = AstPool {};
        var err: u8[>..] = [];
        let src = "fn bad_neg(out: distinct f32[:]) { gpu_workgroup(64, 1, 1); var s_a: f32[16] = [0.0; 16]; out[0] = s_a[-1]; }";
        check_true(parse_goose(src, "t.goose", "t.goose", pool, err) >= 0, "parse bad_neg");
        let _, ok = check_gpu_kernel_safety(pool, pool.fns[0], err);
        check_true(!ok, "reject negative constant SMEM index");
    }
    {
        var pool = AstPool {};
        var err: u8[>..] = [];
        let src = "fn good_types(out: distinct f32[:]) { gpu_workgroup(64, 1, 1); var s_h: F16[16] = [0; 16]; var s_v: Vec4[4] = [0; 4]; out[0] = 1.0; }";
        check_true(parse_goose(src, "t.goose", "t.goose", pool, err) >= 0, "parse good_types");
        let smem_b, ok = check_gpu_kernel_safety(pool, pool.fns[0], err);
        check_true(ok && smem_b == 96, "exact F16(32B) + Vec4(64B) = 96B");
    }
    // 11. Reject cross-warp SMEM WAR race: broadcast read sRed[0] followed by sRed[lx] write with no barrier
    {
        var pool = AstPool {};
        var err: u8[>..] = [];
        let src = "fn bad_war(out: distinct f32[:]) { gpu_workgroup(64, 1, 1); var sRed: f32[64] = [0.0; 64]; let lx: u32 = gpu_lx(); sRed[lx] = 1.0; gpu_barrier(); let mx: f32 = sRed[0]; sRed[lx] = mx; out[lx] = sRed[lx]; }";
        check_true(parse_goose(src, "t.goose", "t.goose", pool, err) >= 0, "parse bad_war");
        let _, ok = check_gpu_kernel_safety(pool, pool.fns[0], err);
        check_true(!ok, "reject cross-warp SMEM WAR race on sRed[0]");
    }
    // 12. Accept broadcast read sRed[0] followed by gpu_barrier() before sRed[lx] write
    {
        var pool = AstPool {};
        var err: u8[>..] = [];
        let src = "fn good_war(out: distinct f32[:]) { gpu_workgroup(64, 1, 1); var sRed: f32[64] = [0.0; 64]; let lx: u32 = gpu_lx(); sRed[lx] = 1.0; gpu_barrier(); let mx: f32 = sRed[0]; gpu_barrier(); sRed[lx] = mx; gpu_barrier(); out[lx] = sRed[0]; }";
        check_true(parse_goose(src, "t.goose", "t.goose", pool, err) >= 0, "parse good_war");
        let _, ok = check_gpu_kernel_safety(pool, pool.fns[0], err);
        check_true(ok, "accept barrier-separated SMEM read-then-write");
    }
    // 13. Reject cross-warp SMEM RAW race: write sRed[lx] followed by broadcast read sRed[0] with no barrier
    {
        var pool = AstPool {};
        var err: u8[>..] = [];
        let src = "fn bad_raw(out: distinct f32[:]) { gpu_workgroup(64, 1, 1); var sRed: f32[64] = [0.0; 64]; let lx: u32 = gpu_lx(); sRed[lx] = 1.0; out[lx] = sRed[0]; }";
        check_true(parse_goose(src, "t.goose", "t.goose", pool, err) >= 0, "parse bad_raw");
        let _, ok = check_gpu_kernel_safety(pool, pool.fns[0], err);
        check_true(!ok, "reject cross-warp SMEM RAW race without barrier");
    }
    // 14. Reject loop back-edge WAR race: missing gpu_barrier() at end of tiled loop
    {
        var pool = AstPool {};
        var err: u8[>..] = [];
        let src = "fn bad_loop_war(out: distinct f32[:]) { gpu_workgroup(64, 1, 1); var sT: f32[64] = [0.0; 64]; let lx: u32 = gpu_lx(); var acc: f32 = 0.0; for k in 0..4 { sT[lx] = 1.0; gpu_barrier(); acc = acc + sT[0]; } out[lx] = acc; }";
        check_true(parse_goose(src, "t.goose", "t.goose", pool, err) >= 0, "parse bad_loop_war");
        let _, ok = check_gpu_kernel_safety(pool, pool.fns[0], err);
        check_true(!ok, "reject loop back-edge SMEM WAR race");
    }
    // 15. Accept tiled loop with end-of-loop gpu_barrier()
    {
        var pool = AstPool {};
        var err: u8[>..] = [];
        let src = "fn good_loop_war(out: distinct f32[:]) { gpu_workgroup(64, 1, 1); var sT: f32[64] = [0.0; 64]; let lx: u32 = gpu_lx(); var acc: f32 = 0.0; for k in 0..4 { sT[lx] = 1.0; gpu_barrier(); acc = acc + sT[0]; gpu_barrier(); } out[lx] = acc; }";
        check_true(parse_goose(src, "t.goose", "t.goose", pool, err) >= 0, "parse good_loop_war");
        let _, ok = check_gpu_kernel_safety(pool, pool.fns[0], err);
        check_true(ok, "accept tiled loop with end-of-loop gpu_barrier()");
    }
    // 16. Reject coop_load_a_row RAW race (no barrier between sA write and coop_load)
    {
        var pool = AstPool {};
        var err: u8[>..] = [];
        let src = "fn bad_coop_raw(out: distinct f32[:]) { gpu_workgroup(32, 4, 1); var sA: F16[256] = [0; 256]; let lx: u32 = gpu_lx(); sA[lx] = 0; coop_load_a_row(a0, sA, 0, 16); out[lx] = 1.0; }";
        check_true(parse_goose(src, "t.goose", "t.goose", pool, err) >= 0, "parse bad_coop_raw");
        let _, ok = check_gpu_kernel_safety(pool, pool.fns[0], err);
        check_true(!ok, "reject coop_load_a_row RAW race without barrier");
    }
}

fn main() {
    test_lexer_and_parser();
    test_tautology_and_axiom_rejection();
    test_multi_output_simd_rejections();
    test_ffi_policy();
    test_gpu_safety_checker();
    print("goose-antt native tests: all passed\n");
}
