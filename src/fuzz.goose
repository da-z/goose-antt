// Spec static linter, AnTT mutation fuzzer, and IEEE 754 boundary fuzzer.
//
// Catches four classes of specification bugs:
//   1. Unconstrained parameters in `requires-antt`
//   2. Bare `IsFinite result` postconditions with no bound or relation
//   3. Contracted functions never called outside `verify_kernels()`
//   4. Surviving mutants (mutated kernels that still pass `antt check`, exposing
//      weak postconditions or vacuous preconditions) and NaN/Inf/range slack
//      on adversarial IEEE 754 boundary inputs.

import std;
import os;
import strbuf;
import ast;
import manifest;
import parser;
import emit_needs;
import runner;

fn is_ident_byte(ch: u8) -> bool {
    return (ch >= 'a' && ch <= 'z')
        || (ch >= 'A' && ch <= 'Z')
        || (ch >= '0' && ch <= '9')
        || ch == '_';
}

// Check if `ident` occurs as a whole identifier token in `text`.
fn has_ident_token(text: const u8[:], ident: const u8[:]) -> bool {
    if ident.len == 0 || text.len < ident.len { return false; }
    var i: i64 = 0;
    while i + ident.len <= text.len {
        var matched = true;
        for j in 0..ident.len {
            if text[i + j] != ident[j] {
                matched = false;
                break;
            }
        }
        if matched {
            let left_ok = i == 0 || !is_ident_byte(text[i - 1]);
            let right_ok = (i + ident.len == text.len) || !is_ident_byte(text[i + ident.len]);
            if left_ok && right_ok { return true; }
        }
        i += 1;
    }
    return false;
}

fn trim_ws(s: const u8[:]) -> const u8[:] {
    var lo: i64 = 0;
    var hi: i64 = s.len;
    while lo < hi && (s[lo] == ' ' || s[lo] == '\t' || s[lo] == '\n' || s[lo] == '\r') {
        lo += 1;
    }
    while hi > lo && (s[hi - 1] == ' ' || s[hi - 1] == '\t' || s[hi - 1] == '\n' || s[hi - 1] == '\r') {
        hi -= 1;
    }
    return s[lo..hi];
}

// Check whether `fn_name` is called anywhere inside `pool` starting from `entry`
// outside `verify_kernels` (direct or 1-hop through another non-verify function).
fn is_called_from_hot_code(
    pool: const AstPool&,
    target: const u8[:],
    entry_file_idx: i64,
) -> bool {
    // Collect direct callees of every non-verify_kernels function in the package.
    var direct_callers: Sym[>..] = [];
    for fi in 0..pool.files.len {
        let sf = pool.files[fi];
        for k in 0..sf.fns_len {
            let fd = pool.fns[sf.fns_off + k];
            let fname = sym_str(pool.arena, fd.name);
            if fname == "verify_kernels" || fname == target || fd.body_expr == NO_ID {
                continue;
            }
            var callees: Sym[>..] = [];
            collect_callees(pool, fd.body_expr, false, callees);
            for c in callees {
                if sym_str(pool.arena, c) == target {
                    if fi == entry_file_idx { return true; }
                    direct_callers.push(fd.name);
                    break;
                }
            }
        }
    }
    // Check if any direct caller (e.g. a helper in *_core.goose) is called from entry.
    if entry_file_idx >= 0 && entry_file_idx < pool.files.len && direct_callers.len > 0 {
        let sf = pool.files[entry_file_idx];
        for k in 0..sf.fns_len {
            let fd = pool.fns[sf.fns_off + k];
            let fname = sym_str(pool.arena, fd.name);
            if fname == "verify_kernels" || fd.body_expr == NO_ID {
                continue;
            }
            var callees: Sym[>..] = [];
            collect_callees(pool, fd.body_expr, false, callees);
            for c in callees {
                let cname = sym_str(pool.arena, c);
                for dc in direct_callers {
                    if cname == sym_str(pool.arena, dc) {
                        return true;
                    }
                }
            }
        }
    }
    return false;
}

// Static spec-quality and hot-loop coupling linter (used by `audit` and `fuzz`).
fn lint_package_specs(
    pkg_dir: const u8[:],
    m: const ProjectManifest&,
    out: u8[>..]&,
    warn_count: i64&,
) -> bool {
    warn_count = 0;
    var pool = AstPool {};
    var parse_err: u8[>..] = [];

    // Parse entry file first (index 0) and all source files.
    var entry_idx: i64 = -1;
    let entry_rel = sym_str(m.arena, m.entry);
    if entry_rel.len > 0 {
        var entry_abs: u8[>..] = [];
        join_norm_path(pkg_dir, entry_rel, entry_abs);
        var src: u8[>..] = [];
        if read_file(entry_abs, src) {
            let fid = parse_goose(src, entry_abs, entry_rel, pool, parse_err);
            if fid >= 0 { entry_idx = fid; }
        }
    }
    for i in 0..m.sources.len {
        let rel = sym_str(m.arena, m.sources[i]);
        if rel == entry_rel { continue; }
        var abs_p: u8[>..] = [];
        join_norm_path(pkg_dir, rel, abs_p);
        var src: u8[>..] = [];
        if read_file(abs_p, src) {
            let _ = parse_goose(src, abs_p, rel, pool, parse_err);
        }
    }

    for i in 0..m.contracts.len {
        let c = m.contracts[i];
        let fn_name = sym_str(m.arena, c.func);
        let req = trim_ws(sym_str(m.arena, c.requires_antt));
        let ens = trim_ws(sym_str(m.arena, c.ensures_antt));

        // 1. Weak postcondition: bare `IsFinite result`
        if ens == "IsFinite result" {
            format(out, "spec warning: ", fn_name, ": weak ensures-antt (only 'IsFinite result', no bound or relation)\n");
            warn_count += 1;
        }

        // 2. Unconstrained parameters when requires-antt is non-empty
        var fn_err: u8[>..] = [];
        let fn_id, found = find_fn(pool, fn_name, sym_str(m.arena, c.file), fn_err);
        if found && req.len > 0 {
            let fd = pool.fns[fn_id];
            for p in 0..fd.params_len {
                let pd = pool.params[fd.params_off + p];
                let pname = sym_str(pool.arena, pd.name);
                if !has_ident_token(req, pname) {
                    format(out, "spec warning: ", fn_name, ": parameter '", pname, "' is not constrained in requires-antt\n");
                    warn_count += 1;
                }
            }
        }

        // 3. Hot-loop coupling check (only when entry file differs from source)
        if entry_idx >= 0 && m.sources.len > 0 && sym_str(m.arena, c.file) != entry_rel {
            if !is_called_from_hot_code(pool, fn_name, entry_idx) {
                format(out, "spec warning: ", fn_name, ": never called outside verify_kernels() (not coupled to hot loop)\n");
                warn_count += 1;
            }
        }
    }
    return true;
}

struct MutantSite {
    file_rel: Sym,
    func_name: Sym,
    line_no: i64,
    byte_off: i64,
    old_len: i64,
    desc: Sym,
    replacement: Sym,
}

fn find_fn_byte_span(src: const u8[:], start_line: i64) -> i64, i64 {
    var line: i64 = 1;
    var i: i64 = 0;
    while i < src.len && line < start_line {
        if src[i] == '\n' { line += 1; }
        i += 1;
    }
    // Find opening '{' of function body
    var body_start: i64 = -1;
    var j = i;
    while j < src.len {
        if src[j] == '{' {
            body_start = j;
            break;
        }
        j += 1;
    }
    if body_start < 0 { return -1, -1; }
    var depth: i64 = 0;
    var k = body_start;
    while k < src.len {
        let ch = src[k];
        if ch == '/' && k + 1 < src.len && src[k + 1] == '/' {
            while k < src.len && src[k] != '\n' { k += 1; }
            continue;
        }
        if ch == '{' { depth += 1; }
        else if ch == '}' {
            depth -= 1;
            if depth == 0 { return body_start, k; }
        }
        k += 1;
    }
    return -1, -1;
}

fn match_at(src: const u8[:], pos: i64, pat: const u8[:]) -> bool {
    if pos + pat.len > src.len { return false; }
    for i in 0..pat.len {
        if src[pos + i] != pat[i] { return false; }
    }
    return true;
}

fn collect_mutants_in_fn(
    src: const u8[:],
    file_rel: const u8[:],
    func_name: const u8[:],
    start_line: i64,
    arena: u8[>..]&,
    sites: MutantSite[>..]&,
) {
    let lo, hi = find_fn_byte_span(src, start_line);
    if lo < 0 || hi <= lo { return; }

    var line = start_line;
    var p: i64 = 0;
    while p < lo {
        if src[p] == '\n' { line += 1; }
        p += 1;
    }

    var i = lo;
    while i < hi {
        if src[i] == '\n' {
            line += 1;
            i += 1;
            continue;
        }
        // Skip line comments
        if src[i] == '/' && i + 1 < hi && src[i + 1] == '/' {
            while i < hi && src[i] != '\n' { i += 1; }
            continue;
        }
        // Skip `simd for` header lines (don't mutate loop syntax)
        if match_at(src, i, "simd for ") {
            while i < hi && src[i] != '{' {
                if src[i] == '\n' { line += 1; }
                i += 1;
            }
            continue;
        }

        // Comparison & arithmetic operator mutations (space-delimited for safety)
        if match_at(src, i, " <= ") {
            sites.push(MutantSite {
                file_rel: sym_add(arena, file_rel), func_name: sym_add(arena, func_name),
                line_no: line, byte_off: i, old_len: 4,
                desc: sym_add(arena, "`<=` -> `>=`"), replacement: sym_add(arena, " >= "),
            });
            i += 4; continue;
        }
        if match_at(src, i, " >= ") {
            sites.push(MutantSite {
                file_rel: sym_add(arena, file_rel), func_name: sym_add(arena, func_name),
                line_no: line, byte_off: i, old_len: 4,
                desc: sym_add(arena, "`>=` -> `<=`"), replacement: sym_add(arena, " <= "),
            });
            i += 4; continue;
        }
        if match_at(src, i, " < ") {
            sites.push(MutantSite {
                file_rel: sym_add(arena, file_rel), func_name: sym_add(arena, func_name),
                line_no: line, byte_off: i, old_len: 3,
                desc: sym_add(arena, "`<` -> `>`"), replacement: sym_add(arena, " > "),
            });
            i += 3; continue;
        }
        if match_at(src, i, " > ") {
            sites.push(MutantSite {
                file_rel: sym_add(arena, file_rel), func_name: sym_add(arena, func_name),
                line_no: line, byte_off: i, old_len: 3,
                desc: sym_add(arena, "`>` -> `<`"), replacement: sym_add(arena, " < "),
            });
            i += 3; continue;
        }
        if match_at(src, i, " == ") {
            sites.push(MutantSite {
                file_rel: sym_add(arena, file_rel), func_name: sym_add(arena, func_name),
                line_no: line, byte_off: i, old_len: 4,
                desc: sym_add(arena, "`==` -> `!=`"), replacement: sym_add(arena, " != "),
            });
            i += 4; continue;
        }
        if match_at(src, i, " + ") {
            sites.push(MutantSite {
                file_rel: sym_add(arena, file_rel), func_name: sym_add(arena, func_name),
                line_no: line, byte_off: i, old_len: 3,
                desc: sym_add(arena, "`+` -> `-`"), replacement: sym_add(arena, " - "),
            });
            i += 3; continue;
        }
        if match_at(src, i, " - ") {
            sites.push(MutantSite {
                file_rel: sym_add(arena, file_rel), func_name: sym_add(arena, func_name),
                line_no: line, byte_off: i, old_len: 3,
                desc: sym_add(arena, "`-` -> `+`"), replacement: sym_add(arena, " + "),
            });
            i += 3; continue;
        }
        if match_at(src, i, " * ") {
            sites.push(MutantSite {
                file_rel: sym_add(arena, file_rel), func_name: sym_add(arena, func_name),
                line_no: line, byte_off: i, old_len: 3,
                desc: sym_add(arena, "`*` -> `+`"), replacement: sym_add(arena, " + "),
            });
            i += 3; continue;
        }
        if match_at(src, i, " / ") {
            sites.push(MutantSite {
                file_rel: sym_add(arena, file_rel), func_name: sym_add(arena, func_name),
                line_no: line, byte_off: i, old_len: 3,
                desc: sym_add(arena, "`/` -> `*`"), replacement: sym_add(arena, " * "),
            });
            i += 3; continue;
        }
        // Numeric constant perturbation mutants (bounded by non-ident/non-dot chars)
        let left_ok = i == 0 || (!is_ident_byte(src[i - 1]) && src[i - 1] != '.');
        if left_ok && match_at(src, i, "1.0") {
            let r_ok = i + 3 >= hi || (!is_ident_byte(src[i + 3]) && src[i + 3] != '.' && src[i + 3] != ';');
            if r_ok {
                sites.push(MutantSite {
                    file_rel: sym_add(arena, file_rel), func_name: sym_add(arena, func_name),
                    line_no: line, byte_off: i, old_len: 3,
                    desc: sym_add(arena, "`1.0` -> `2.0`"), replacement: sym_add(arena, "2.0"),
                });
                i += 3; continue;
            }
        }
        if left_ok && match_at(src, i, "0.5") {
            let r_ok = i + 3 >= hi || (!is_ident_byte(src[i + 3]) && src[i + 3] != '.' && src[i + 3] != ';');
            if r_ok {
                sites.push(MutantSite {
                    file_rel: sym_add(arena, file_rel), func_name: sym_add(arena, func_name),
                    line_no: line, byte_off: i, old_len: 3,
                    desc: sym_add(arena, "`0.5` -> `0.25`"), replacement: sym_add(arena, "0.25"),
                });
                i += 3; continue;
            }
        }
        i += 1;
    }
}

// Rewrite relative `../../../` mount paths in specs/antt-project.json to absolute
// paths rooted at `pkg_dir/specs` so a temp copy in /tmp/goose-antt resolves cleanly.
fn rewrite_specs_mounts(pkg_dir: const u8[:], tmp_dir: const u8[:]) -> bool {
    var src_json: u8[>..] = [];
    format(src_json, pkg_dir, "/specs/antt-project.json");
    var raw: u8[>..] = [];
    if !read_file(src_json, raw) { return true; } // package has no specs/antt-project.json

    var specs_base: u8[>..] = [];
    format(specs_base, pkg_dir, "/specs");

    var out: u8[>..] = [];
    var i: i64 = 0;
    while i < raw.len {
        if raw[i] == '"' {
            // Scan string literal
            var j = i + 1;
            while j < raw.len && raw[j] != '"' {
                if raw[j] == '\\' && j + 1 < raw.len { j += 2; }
                else { j += 1; }
            }
            let inner = raw[i + 1 .. j];
            if match_at(inner, 0, "../") && !match_at(inner, 0, "../.goose-antt") {
                var abs_m: u8[>..] = [];
                join_norm_path(specs_base, inner, abs_m);
                out.push('"');
                for b in abs_m { out.push(b); }
                out.push('"');
            } else {
                for k in i .. j + 1 { out.push(raw[k]); }
            }
            i = j + 1;
        } else {
            out.push(raw[i]);
            i += 1;
        }
    }

    var dst_json: u8[>..] = [];
    format(dst_json, tmp_dir, "/specs/antt-project.json");
    return write_file_atomic(dst_json, out);
}

// Run adversarial IEEE 754 boundary & random fuzzer on pure scalar f32 contracts.
fn run_boundary_fuzzer(
    pkg_dir: const u8[:],
    m: const ProjectManifest&,
    pool: const AstPool&,
    goose_bin: const u8[:],
    report: u8[>..]&,
) {
    // Find scalar f32->f32 contracted functions in the first source file
    if m.sources.len == 0 { return; }
    let core_rel = sym_str(m.arena, m.sources[0]);
    if !ends_with(core_rel, ".goose") { return; }
    let mod_name = core_rel[0 .. core_rel.len - 6];

    var drv: u8[>..] = [];
    format(drv, "import std;\nimport math;\nimport ", mod_name, ";\n\n");
    format(drv, "fn next_u64(s: u64&) -> u64 { s = s ^ (s << 13); s = s ^ (s >> 7); s = s ^ (s << 17); return s; }\n");
    format(drv, "fn pick_f32(s: u64&, k: i64) -> f32 {\n");
    format(drv, "    let edge: f32[12] = [0.0, 0.0625, 0.125, 0.25, 0.5, 0.75, 0.9375, 1.0, -0.5, -1.0, 2.0, 4.0];\n");
    format(drv, "    if k < 12 { return edge[k]; }\n");
    format(drv, "    let u = (next_u64(s) >> 40) * (1.0 / 16777216.0);\n");
    format(drv, "    return (u * 0.9375) as f32;\n");
    format(drv, "}\n\nfn main() {\n");
    format(drv, "    var rng: u64 = 0x9e3779b97f4a7c15;\n");

    var n_fuzzed: i64 = 0;
    for ci in 0..m.contracts.len {
        let c = m.contracts[ci];
        if sym_str(m.arena, c.file) != core_rel { continue; }
        let fname = sym_str(m.arena, c.func);
        var ferr: u8[>..] = [];
        let fn_id, ok = find_fn(pool, fname, core_rel, ferr);
        if !ok { continue; }
        let fd = pool.fns[fn_id];
        if fd.params_len == 0 || fd.params_len > 7 || fd.rets_len != 1 { continue; }
        let rty = pool.types[pool.type_ids[fd.rets_off]];
        if rty.kind != TY_NAMED || sym_str(pool.arena, rty.name) != "f32" { continue; }
        var all_f32 = true;
        for p in 0..fd.params_len {
            let pty = pool.types[pool.params[fd.params_off + p].ty];
            if pty.kind != TY_NAMED || sym_str(pool.arena, pty.name) != "f32" {
                all_f32 = false;
                break;
            }
        }
        if !all_f32 { continue; }

        format(drv, "    {\n");
        format(drv, "        var lo: f64 = 1.0e30; var hi: f64 = -1.0e30; var nans: i64 = 0;\n");
        format(drv, "        for k in 0..4096 {\n");
        for p in 0..fd.params_len {
            format(drv, "            let a", p, " = pick_f32(rng, (k + ", p * 3, ") % 64);\n");
        }
        format(drv, "            let r = ", fname, "(");
        for p in 0..fd.params_len {
            if p > 0 { format(drv, ", "); }
            format(drv, "a", p);
        }
        format(drv, ");\n");
        format(drv, "            if r != r || r > 1.0e30 || r < -1.0e30 { nans += 1; } else {\n");
        format(drv, "                if r < lo { lo = r; }\n");
        format(drv, "                if r > hi { hi = r; }\n");
        format(drv, "            }\n");
        format(drv, "        }\n");
        format(drv, "        var m: u8[>..] = [];\n");
        format(drv, "        format(m, \"  boundary ", fname, ": 4096 samples, nan/inf=\", nans, \", range=[\");\n");
        format(drv, "        format_flt(m, lo, 4); format(m, \", \"); format_flt(m, hi, 4); format(m, \"]\");\n");
        format(drv, "        print(m);\n");
        format(drv, "    }\n");
        n_fuzzed += 1;
    }
    format(drv, "}\n");

    if n_fuzzed == 0 { return; }

    var drv_path: u8[>..] = [];
    var bin_path: u8[>..] = [];
    var core_dst: u8[>..] = [];
    var core_src: u8[>..] = [];
    format(drv_path, "/tmp/goose-antt/ga_bfuzz_", sym_str(m.arena, m.name), ".goose");
    format(bin_path, "/tmp/goose-antt/ga_bfuzz_", sym_str(m.arena, m.name));
    format(core_dst, "/tmp/goose-antt/", core_rel);
    join_norm_path(pkg_dir, core_rel, core_src);

    var core_bytes: u8[>..] = [];
    if !read_file(core_src, core_bytes) { return; }
    var mk_out: u8[>..] = [];
    let _ = run_shell_cmd("mkdir -p /tmp/goose-antt", mk_out);
    let _ = write_file_atomic(core_dst, core_bytes);
    let _ = write_file_atomic(drv_path, drv);

    var cmd: u8[>..] = [];
    format(cmd, "GOOSE_CC=clang ");
    sh_quote(cmd, goose_bin);
    format(cmd, " build ");
    sh_quote(cmd, drv_path);
    format(cmd, " -o ");
    sh_quote(cmd, bin_path);
    format(cmd, " < /dev/null 2>&1 && ");
    sh_quote(cmd, bin_path);
    format(cmd, " < /dev/null 2>&1");

    var out: u8[>..] = [];
    let rc = run_shell_cmd(cmd, out);

    // Clean up temporary files
    var rm_cmd: u8[>..] = [];
    format(rm_cmd, "rm -f ");
    sh_quote(rm_cmd, drv_path);
    format(rm_cmd, " ");
    sh_quote(rm_cmd, bin_path);
    format(rm_cmd, " ");
    sh_quote(rm_cmd, core_dst);
    var rm_out: u8[>..] = [];
    let _ = run_shell_cmd(rm_cmd, rm_out);

    format(report, "boundary fuzzing (", n_fuzzed, " scalar f32 kernels x 4096 samples):\n");
    if rc == 0 {
        // Skip "built ..." first line if present
        var start: i64 = 0;
        if match_at(out, 0, "built ") {
            while start < out.len && out[start] != '\n' { start += 1; }
            if start < out.len { start += 1; }
        }
        format(report, out[start..out.len]);
    } else {
        format(report, "  (skipped: build failed)\n");
    }
}

fn fuzz_package(
    raw_pkg: const u8[:],
    max_mutants: i64,
    strict: bool,
    report: u8[>..]&,
    err: u8[>..]&,
) -> bool {
    var pkg_dir: u8[>..] = [];
    if !resolve_abs_dir(raw_pkg, pkg_dir, err) { return false; }
    var m = ProjectManifest {};
    if !load_manifest_file(pkg_dir, m, err) { return false; }

    var goose_bin: u8[>..] = [];
    if !resolve_goose_bin(goose_bin, err) { return false; }

    format(report, "=== goose-antt fuzz: ", sym_str(m.arena, m.name), " (", pkg_dir, ") ===\n");

    // 1. Static spec linter
    var lint_out: u8[>..] = [];
    var warns: i64 = 0;
    let _ = lint_package_specs(pkg_dir, m, lint_out, warns);
    format(report, "static spec lint: ", warns, " warning(s)\n");
    format(report, lint_out);

    // Parse sources to locate contracted functions
    var pool = AstPool {};
    var parse_err: u8[>..] = [];
    for i in 0..m.sources.len {
        let rel = sym_str(m.arena, m.sources[i]);
        var abs_p: u8[>..] = [];
        join_norm_path(pkg_dir, rel, abs_p);
        var src: u8[>..] = [];
        if read_file(abs_p, src) { let _ = parse_goose(src, abs_p, rel, pool, parse_err); }
    }

    // 2. Boundary fuzzer (empirical ranges + NaN/Inf detection)
    run_boundary_fuzzer(pkg_dir, m, pool, goose_bin, report);

    // 3. Collect mutation sites across contracted functions
    var mut_arena: u8[>..] = [];
    var sites: MutantSite[>..] = [];
    for ci in 0..m.contracts.len {
        let c = m.contracts[ci];
        let fn_name = sym_str(m.arena, c.func);
        let file_rel = sym_str(m.arena, c.file);
        var ferr: u8[>..] = [];
        let fn_id, found = find_fn(pool, fn_name, file_rel, ferr);
        if !found { continue; }
        let fd = pool.fns[fn_id];
        var abs_p: u8[>..] = [];
        join_norm_path(pkg_dir, file_rel, abs_p);
        var src: u8[>..] = [];
        if !read_file(abs_p, src) { continue; }
        collect_mutants_in_fn(src, file_rel, fn_name, fd.line, mut_arena, sites);
    }

    let n_run = if max_mutants > 0 && max_mutants < sites.len { max_mutants } else { sites.len };
    if n_run == 0 {
        format(report, "mutation fuzzing: 0 candidate sites\n");
        return true;
    }

    // Copy package to /tmp/goose-antt/ga_fuzz_<name>
    var tmp_dir: u8[>..] = [];
    format(tmp_dir, "/tmp/goose-antt/ga_fuzz_", sym_str(m.arena, m.name));
    var cp_cmd: u8[>..] = [];
    format(cp_cmd, "rm -rf ");
    sh_quote(cp_cmd, tmp_dir);
    format(cp_cmd, " && mkdir -p ");
    sh_quote(cp_cmd, tmp_dir);
    format(cp_cmd, " && cp -a ");
    sh_quote(cp_cmd, pkg_dir);
    format(cp_cmd, "/. ");
    sh_quote(cp_cmd, tmp_dir);
    format(cp_cmd, "/ && rm -rf ");
    sh_quote(cp_cmd, tmp_dir);
    format(cp_cmd, "/.goose-antt");
    var cp_out: u8[>..] = [];
    if run_shell_cmd(cp_cmd, cp_out) != 0 {
        format(err, "failed to copy package to temp fuzz dir: ", cp_out);
        return false;
    }
    let _ = rewrite_specs_mounts(pkg_dir, tmp_dir);

    // Warm AnTT cache once on unmutated copy
    var warm_rep: u8[>..] = [];
    var warm_err: u8[>..] = [];
    let warm_ok = verify_package(tmp_dir, VerifyOptions { no_cache: false, use_core: false }, warm_rep, warm_err);
    if !warm_ok {
        var rm_cmd: u8[>..] = [];
        format(rm_cmd, "rm -rf ");
        sh_quote(rm_cmd, tmp_dir);
        var rm_out: u8[>..] = [];
        let _ = run_shell_cmd(rm_cmd, rm_out);
        format(err, "baseline verify in fuzz sandbox failed: ", warm_err);
        return false;
    }

    var killed: i64 = 0;
    var survived: i64 = 0;
    var survived_log: u8[>..] = [];

    for mi in 0..n_run {
        let s = sites[mi];
        let rel = sym_str(mut_arena, s.file_rel);
        let fname = sym_str(mut_arena, s.func_name);
        let desc = sym_str(mut_arena, s.desc);
        let repl = sym_str(mut_arena, s.replacement);

        var orig_path: u8[>..] = [];
        var tmp_file: u8[>..] = [];
        join_norm_path(pkg_dir, rel, orig_path);
        join_norm_path(tmp_dir, rel, tmp_file);
        var orig: u8[>..] = [];
        if !read_file(orig_path, orig) { continue; }

        var mutated: u8[>..] = [];
        for k in 0..s.byte_off { mutated.push(orig[k]); }
        for k in 0..repl.len { mutated.push(repl[k]); }
        for k in s.byte_off + s.old_len .. orig.len { mutated.push(orig[k]); }

        let _ = write_file_atomic(tmp_file, mutated);
        var m_rep: u8[>..] = [];
        var m_err: u8[>..] = [];
        let still_passes = verify_package(tmp_dir, VerifyOptions { no_cache: false, use_core: false }, m_rep, m_err);
        // Restore original file
        let _ = write_file_atomic(tmp_file, orig);

        if still_passes {
            survived += 1;
            format(survived_log, "  SURVIVED: ", rel, ":", s.line_no, " in ", fname, " (", desc, ")\n");
        } else {
            killed += 1;
        }
    }

    // Clean up sandbox
    var rm_cmd: u8[>..] = [];
    format(rm_cmd, "rm -rf ");
    sh_quote(rm_cmd, tmp_dir);
    var rm_out: u8[>..] = [];
    let _ = run_shell_cmd(rm_cmd, rm_out);

    format(report, "mutation fuzzing: ", killed, "/", n_run, " killed, ", survived, " survived (of ", sites.len, " sites)\n");
    format(report, survived_log);
    if strict && survived > 0 {
        format(err, "strict fuzz failed: ", survived, " mutant(s) survived\n", report);
        return false;
    }
    return true;
}
