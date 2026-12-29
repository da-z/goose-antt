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

fn main() {
    test_lexer_and_parser();
    test_tautology_and_axiom_rejection();
    test_multi_output_simd_rejections();
    test_ffi_policy();
    print("goose-antt native tests: all passed\n");
}
