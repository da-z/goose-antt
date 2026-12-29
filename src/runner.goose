// End-to-end verification, Goose compiler cross-checking, and FFI auditing.

import std;
import os;
import strbuf;
import ast;
import manifest;
import parser;
import emit_types;
import emit_needs;
import emit_model;

extern fn ga_exec_cmd(cmd: const u8[:], buf: u8[:], out_len: i64&) -> i64 = "ga_exec_cmd";

struct VerifyOptions {
    no_cache: bool,
    use_core: bool,
}

struct DocFnEntry {
    file: Sym,
    name: Sym,
    is_extern: bool,
}

struct ExternAuditEntry {
    file: Sym,
    name: Sym,
    c_symbol: Sym,
    is_pure: bool,
    line: i64,
}

fn sh_quote(out: u8[>..]&, s: const u8[:]) {
    out.push('\'');
    for i in 0..s.len {
        if s[i] == '\'' {
            format(out, "'\\''");
        } else {
            out.push(s[i]);
        }
    }
    out.push('\'');
}

fn run_shell_cmd(cmd: const u8[:], out: u8[>..]&) -> i64 {
    var buf: u8[>..] = [];
    buf.resize(524288, 0);
    var n: i64 = 0;
    let rc = ga_exec_cmd(cmd, buf, n);
    out.clear();
    for i in 0..n { out.push(buf[i]); }
    return rc;
}

fn resolve_abs_dir(raw_pkg: const u8[:], out: u8[>..]&, err: u8[>..]&) -> bool {
    if !is_dir(raw_pkg) {
        if file_exists(raw_pkg) {
            format(err, "package path is not a directory: ", raw_pkg);
        } else {
            format(err, "package directory not found: ", raw_pkg);
        }
        return false;
    }
    var cmd: u8[>..] = [];
    format(cmd, "cd ");
    sh_quote(cmd, raw_pkg);
    format(cmd, " && pwd -P");
    var tmp: u8[>..] = [];
    let rc = run_shell_cmd(cmd, tmp);
    if rc != 0 || trim(tmp).len == 0 {
        format(err, "could not resolve package directory: ", raw_pkg);
        return false;
    }
    out.clear();
    format(out, trim(tmp));
    return true;
}

fn resolve_goose_bin(out: u8[>..]&, err: u8[>..]&) -> bool {
    var ev: u8[>..] = [];
    if env("GOOSE_BIN", ev) && trim(ev).len > 0 {
        let p = trim(ev);
        if file_exists(p) {
            out.clear(); format(out, p);
            return true;
        }
        format(err, "GOOSE_BIN does not exist: ", p);
        return false;
    }
    var root: u8[>..] = [];
    antt_root(root);
    var local: u8[>..] = [];
    format(local, root, "/bin/goose");
    if file_exists(local) {
        out.clear(); format(out, local);
        return true;
    }
    var which_out: u8[>..] = [];
    if run_shell_cmd("command -v goose 2>/dev/null", which_out) == 0 && trim(which_out).len > 0 {
        out.clear(); format(out, trim(which_out));
        return true;
    }
    format(err, "goose compiler not found (set GOOSE_BIN, add goose to PATH, or place bin/goose)");
    return false;
}

fn is_doc_modifier(tok: const u8[:]) -> bool {
    return tok == "extern" || tok == "pure" || tok == "inline" || tok == "checkfree"
        || tok == "simd" || tok == "recursive" || tok == "export" || tok == "trusted"
        || tok == "deprecated" || tok == "coro";
}

fn parse_goose_doc(
    rel_file: const u8[:],
    output: const u8[:],
    arena: u8[>..]&,
    entries: DocFnEntry[>..]&,
) {
    let rel_sym = sym_add(arena, rel_file);
    var pos: i64 = 0;
    while pos < output.len {
        var end = pos;
        while end < output.len && output[end] != '\n' { end += 1; }
        let line = trim(output[pos..end]);
        pos = end + 1;
        if line.len == 0 { continue; }

        // Parse leading modifiers followed by `fn` or `thread_fn` and function name.
        var p: i64 = 0;
        var is_ext = false;
        var matched_fn = false;
        while p < line.len {
            while p < line.len && (line[p] == ' ' || line[p] == '\t') { p += 1; }
            let s0 = p;
            while p < line.len && (ascii::is_alnum(line[p]) || line[p] == '_') { p += 1; }
            if p == s0 { break; }
            let word = line[s0..p];
            if is_doc_modifier(word) {
                if word == "extern" { is_ext = true; }
                continue;
            }
            if word == "thread_fn" {
                while p < line.len && (line[p] == ' ' || line[p] == '\t') { p += 1; }
                let s1 = p;
                var q = p;
                while q < line.len && (ascii::is_alnum(line[q]) || line[q] == '_') { q += 1; }
                if line[s1..q] == "fn" { p = q; }
                matched_fn = true;
                break;
            }
            if word == "fn" {
                matched_fn = true;
                break;
            }
            break;
        }
        if !matched_fn { continue; }
        while p < line.len && (line[p] == ' ' || line[p] == '\t') { p += 1; }
        let ns = p;
        while p < line.len && (ascii::is_alnum(line[p]) || line[p] == '_' || line[p] == ':') { p += 1; }
        if p == ns { continue; }
        let raw_name = line[ns..p];
        // Skip optional generic `<...>` before `(`
        while p < line.len && (line[p] == ' ' || line[p] == '\t') { p += 1; }
        if p < line.len && line[p] == '<' {
            var depth: i64 = 1;
            p += 1;
            while p < line.len && depth > 0 {
                if line[p] == '<' { depth += 1; }
                else if line[p] == '>' { depth -= 1; }
                p += 1;
            }
            while p < line.len && (line[p] == ' ' || line[p] == '\t') { p += 1; }
        }
        if p >= line.len || line[p] != '(' { continue; }
        let bare = strip_namespace(raw_name);
        entries.push(DocFnEntry {
            file: rel_sym,
            name: sym_add(arena, bare),
            is_extern: is_ext,
        });
    }
}

fn verify_doc_symbol(
    arena: const u8[:],
    entries: const DocFnEntry[:],
    name: const u8[:],
    wanted_file: const u8[:],
    label: const u8[:],
    err: u8[>..]&,
) -> bool {
    var count: i64 = 0;
    var last_ext = false;
    for e in entries {
        if sym_str(arena, e.name) == name && file_matches(sym_str(arena, e.file), wanted_file) {
            count += 1;
            last_ext = e.is_extern;
        }
    }
    if count == 0 {
        format(err, label, " '", name, "' is not present in goose doc output");
        return false;
    }
    if count > 1 {
        format(err, label, " '", name, "' is ambiguous in goose doc output");
        return false;
    }
    if last_ext {
        format(err, label, " '", name, "' is an extern FFI declaration in goose doc output");
        return false;
    }
    return true;
}

fn cross_check_doc(
    goose_bin: const u8[:],
    pkg_dir: const u8[:],
    m: const ProjectManifest&,
    err: u8[>..]&,
) -> bool {
    var arena: u8[>..] = [];
    var entries: DocFnEntry[>..] = [];
    var cmd: u8[>..] = [];
    var out: u8[>..] = [];

    for src_sym in m.sources {
        let rel = sym_str(m.arena, src_sym);
        var src_path: u8[>..] = [];
        join_norm_path(pkg_dir, rel, src_path);
        if !file_exists(src_path) {
            format(err, "source file not found: ", src_path);
            return false;
        }
        cmd.clear();
        format(cmd, "cd "); sh_quote(cmd, pkg_dir);
        format(cmd, " && "); sh_quote(cmd, goose_bin);
        format(cmd, " doc "); sh_quote(cmd, src_path);
        format(cmd, " < /dev/null 2>&1");
        let rc = run_shell_cmd(cmd, out);
        if rc != 0 {
            format(err, "goose doc failed on ", rel, ":\n", out);
            return false;
        }
        parse_goose_doc(rel, out, arena, entries);
    }

    for decl in m.contracts {
        if !verify_doc_symbol(arena, entries, sym_str(m.arena, decl.func), sym_str(m.arena, decl.file), "contract function", err) {
            return false;
        }
    }
    for fn_sym in m.model_fns {
        if !verify_doc_symbol(arena, entries, sym_str(m.arena, fn_sym), "", "model function", err) {
            return false;
        }
    }
    return true;
}

fn check_goose_program(
    goose_bin: const u8[:],
    pkg_dir: const u8[:],
    m: const ProjectManifest&,
    summary: u8[>..]&,
    err: u8[>..]&,
) -> bool {
    summary.clear();
    format(summary, "ok");

    var targets: Sym[>..] = [];
    targets.push(m.entry);
    for s in m.sources {
        if !sym_eq2(m.arena, s, m.entry) {
            targets.push(s);
        }
    }

    var cmd: u8[>..] = [];
    var out: u8[>..] = [];
    for idx in 0..targets.len {
        let rel = sym_str(m.arena, targets[idx]);
        var target_path: u8[>..] = [];
        join_norm_path(pkg_dir, rel, target_path);
        if !file_exists(target_path) {
            format(err, "Goose file not found: ", target_path);
            return false;
        }
        cmd.clear();
        format(cmd, "cd "); sh_quote(cmd, pkg_dir);
        format(cmd, " && "); sh_quote(cmd, goose_bin);
        if idx == 0 {
            format(cmd, " check --stats ");
        } else {
            format(cmd, " check ");
        }
        sh_quote(cmd, target_path);
        format(cmd, " < /dev/null 2>&1");
        let rc = run_shell_cmd(cmd, out);
        if rc != 0 {
            format(err, "goose check failed on ", rel, ":\n", out);
            return false;
        }
        if idx == 0 {
            var pos: i64 = 0;
            while pos < out.len {
                var end = pos;
                while end < out.len && out[end] != '\n' { end += 1; }
                let ln = trim(out[pos..end]);
                pos = end + 1;
                if starts_with(ln, "bce:") {
                    summary.clear();
                    format(summary, ln);
                }
            }
        }
    }
    return true;
}

fn load_sources(
    m: const ProjectManifest&,
    pkg_dir: const u8[:],
    pool: AstPool&,
    err: u8[>..]&,
) -> bool {
    var text: u8[>..] = [];
    for src_sym in m.sources {
        let rel = sym_str(m.arena, src_sym);
        var src_path: u8[>..] = [];
        join_norm_path(pkg_dir, rel, src_path);
        if !file_exists(src_path) {
            format(err, "source file not found: ", src_path);
            return false;
        }
        text.clear();
        if !read_file(src_path, text) {
            format(err, "could not read source file: ", src_path);
            return false;
        }
        let fid = parse_goose(text, rel, rel, pool, err);
        if fid == NO_ID { return false; }
    }
    return true;
}

fn collect_externs(
    pkg_dir: const u8[:],
    m: const ProjectManifest&,
    out_arena: u8[>..]&,
    externs: ExternAuditEntry[>..]&,
    err: u8[>..]&,
) -> bool {
    externs.clear();
    var cmd: u8[>..] = [];
    format(cmd, "cd "); sh_quote(cmd, pkg_dir);
    format(cmd, " && find . -not -path '*/.*' -name '*.goose' -type f | LC_ALL=C sort");
    var found: u8[>..] = [];
    let rc = run_shell_cmd(cmd, found);
    if rc != 0 {
        format(err, "failed to scan .goose files in ", pkg_dir);
        return false;
    }

    var file_list: Sym[>..] = [];
    // Add manifest sources and entry first, then any discovered .goose files.
    for s in m.sources {
        let rel = sym_str(m.arena, s);
        var seen = false;
        for f in file_list { if sym_str(out_arena, f) == rel { seen = true; break; } }
        if !seen { file_list.push(sym_add(out_arena, rel)); }
    }
    let entry_rel = sym_str(m.arena, m.entry);
    var entry_seen = false;
    for f in file_list { if sym_str(out_arena, f) == entry_rel { entry_seen = true; break; } }
    if !entry_seen { file_list.push(sym_add(out_arena, entry_rel)); }

    var pos: i64 = 0;
    while pos < found.len {
        var end = pos;
        while end < found.len && found[end] != '\n' { end += 1; }
        var ln = trim(found[pos..end]);
        pos = end + 1;
        if starts_with(ln, "./") { ln = ln[2..]; }
        if ln.len == 0 { continue; }
        var seen = false;
        for f in file_list { if sym_str(out_arena, f) == ln { seen = true; break; } }
        if !seen { file_list.push(sym_add(out_arena, ln)); }
    }

    var text: u8[>..] = [];
    for f_sym in file_list {
        let rel = sym_str(out_arena, f_sym);
        var full: u8[>..] = [];
        join_norm_path(pkg_dir, rel, full);
        if !file_exists(full) { continue; }
        text.clear();
        if !read_file(full, text) { continue; }

        var tmp_pool = AstPool {};
        let fid = parse_goose(text, rel, rel, tmp_pool, err);
        if fid == NO_ID { return false; }
        let sf = tmp_pool.files[fid];
        for fi in sf.fns_off..sf.fns_off + sf.fns_len {
            let fn_d = tmp_pool.fns[fi];
            if fn_d.is_extern {
                let fname = sym_str(tmp_pool.arena, fn_d.name);
                let csym = if sym_is_empty(fn_d.extern_sym) { fname } else { sym_str(tmp_pool.arena, fn_d.extern_sym) };
                var is_p = false;
                for mi in fn_d.mods_off..fn_d.mods_off + fn_d.mods_len {
                    if sym_eq(tmp_pool.arena, tmp_pool.syms[mi], "pure") { is_p = true; }
                }
                externs.push(ExternAuditEntry {
                    file: f_sym,
                    name: sym_add(out_arena, fname),
                    c_symbol: sym_add(out_arena, csym),
                    is_pure: is_p,
                    line: fn_d.line,
                });
            }
        }
    }
    return true;
}

fn enforce_ffi_policy(
    m: const ProjectManifest&,
    ext_arena: const u8[:],
    externs: const ExternAuditEntry[:],
    report_lines: u8[>..]&,
    err: u8[>..]&,
) -> bool {
    var unexpected: u8[>..] = [];
    var n_unexp: i64 = 0;

    for ext in externs {
        let nm = sym_str(ext_arena, ext.name);
        let cs = sym_str(ext_arena, ext.c_symbol);
        var allowed = false;
        for a in m.allow_ffi {
            let astr = sym_str(m.arena, a);
            if astr == nm || astr == cs { allowed = true; break; }
        }
        let kind = if ext.is_pure { "extern pure fn" } else { "extern fn" };
        format(report_lines, "  - ", sym_str(ext_arena, ext.file), ":", ext.line, ": ", kind, " ", nm, " -> ", cs);
        if !allowed {
            format(report_lines, " [UNLISTED in allow-ffi]");
            if n_unexp > 0 { format(unexpected, ", "); }
            format(unexpected, nm);
            n_unexp += 1;
        }
        report_lines.push('\n');
    }
    if n_unexp > 0 {
        format(err, "FFI policy rejected extern declaration(s) not listed in manifest allow-ffi: ", unexpected);
        return false;
    }
    return true;
}

fn write_emitted_files(
    pkg_dir: const u8[:],
    emitted: const EmittedFiles&,
    gen_root_out: u8[>..]&,
    err: u8[>..]&,
) -> bool {
    gen_root_out.clear();
    format(gen_root_out, pkg_dir, "/.goose-antt");

    var cmd: u8[>..] = [];
    format(cmd, "rm -rf ");
    sh_quote(cmd, str(gen_root_out, "/types/src")); format(cmd, " ");
    sh_quote(cmd, str(gen_root_out, "/model/src")); format(cmd, " ");
    sh_quote(cmd, str(gen_root_out, "/needs/src")); format(cmd, " ");
    sh_quote(cmd, str(gen_root_out, "/verify/src"));
    format(cmd, " && mkdir -p ");
    sh_quote(cmd, str(gen_root_out, "/types/src")); format(cmd, " ");
    sh_quote(cmd, str(gen_root_out, "/model/src")); format(cmd, " ");
    sh_quote(cmd, str(gen_root_out, "/needs/src")); format(cmd, " ");
    sh_quote(cmd, str(gen_root_out, "/verify/src")); format(cmd, " ");
    sh_quote(cmd, emitted.proofs_dir);
    var out: u8[>..] = [];
    if run_shell_cmd(cmd, out) != 0 {
        format(err, "failed to prepare .goose-antt output directories:\n", out);
        return false;
    }

    let ok1 = write_file_atomic(str(gen_root_out, "/types/antt-project.json"), emitted.types_json);
    let ok2 = write_file_atomic(str(gen_root_out, "/types/src/Lib.antt"), emitted.types_lib);
    let ok3 = write_file_atomic(str(gen_root_out, "/model/antt-project.json"), emitted.model_json);
    let ok4 = write_file_atomic(str(gen_root_out, "/model/src/Lib.antt"), emitted.model_lib);
    let ok5 = write_file_atomic(str(gen_root_out, "/needs/antt-project.json"), emitted.needs_json);
    let ok6 = write_file_atomic(str(gen_root_out, "/needs/src/Lib.antt"), emitted.needs_lib);
    let ok7 = write_file_atomic(str(gen_root_out, "/verify/antt-project.json"), emitted.verify_json);
    let ok8 = write_file_atomic(str(gen_root_out, "/verify/src/Lib.antt"), emitted.verify_lib);
    let ok9 = write_file_atomic(str(emitted.proofs_dir, "/antt-project.json"), emitted.proofs_json);
    if !(ok1 && ok2 && ok3 && ok4 && ok5 && ok6 && ok7 && ok8 && ok9) {
        format(err, "failed to write emitted AnTT files in ", gen_root_out);
        return false;
    }
    return true;
}

fn emit_loaded(
    pkg_dir: const u8[:],
    m: const ProjectManifest&,
    report: u8[>..]&,
    err: u8[>..]&,
) -> bool {
    var goose_bin: u8[>..] = [];
    if !resolve_goose_bin(goose_bin, err) { return false; }

    var bce_summary: u8[>..] = [];
    if !check_goose_program(goose_bin, pkg_dir, m, bce_summary, err) { return false; }
    if !cross_check_doc(goose_bin, pkg_dir, m, err) { return false; }

    var pool = AstPool {};
    if !load_sources(m, pkg_dir, pool, err) { return false; }

    var aliases: TypeAliasEntry[>..] = [];
    if !collect_type_aliases(pool, aliases, err) { return false; }
    var type_prefixes: TypePrefixEntry[>..] = [];
    if !collect_type_prefixes(pool, m.arena, m.type_prefixes, type_prefixes, err) { return false; }

    var plan_arena: u8[>..] = [];
    var plans: ContractPlan[>..] = [];
    if !build_plans(m, pool, plan_arena, plans, err) { return false; }
    var ordered_fn_ids: i64[>..] = [];
    if !build_model_targets(m, pool, plans, ordered_fn_ids, err) { return false; }

    var model_lib: u8[>..] = [];
    if !emit_model_module(m, pool, ordered_fn_ids, type_prefixes, aliases, model_lib, err) {
        return false;
    }

    var emitted = EmittedFiles {};
    if !emit_all_projects(m, pool, pkg_dir, model_lib, emitted, err) { return false; }

    var gen_root: u8[>..] = [];
    if !write_emitted_files(pkg_dir, emitted, gen_root, err) { return false; }

    format(report, "goose check: ok (", bce_summary, ")\n");
    format(report, "goose doc: ", m.contracts.len, " contract(s) verified non-extern\n");
    format(report, "emitted ", gen_root, "\n");
    return true;
}

fn emit_package(raw_pkg: const u8[:], report: u8[>..]&, err: u8[>..]&) -> bool {
    var pkg_dir: u8[>..] = [];
    if !resolve_abs_dir(raw_pkg, pkg_dir, err) { return false; }
    var m = ProjectManifest {};
    if !load_manifest_file(pkg_dir, m, err) { return false; }
    return emit_loaded(pkg_dir, m, report, err);
}

fn verify_package(raw_pkg: const u8[:], opts: VerifyOptions, report: u8[>..]&, err: u8[>..]&) -> bool {
    var pkg_dir: u8[>..] = [];
    if !resolve_abs_dir(raw_pkg, pkg_dir, err) { return false; }
    var m = ProjectManifest {};
    if !load_manifest_file(pkg_dir, m, err) { return false; }
    if !emit_loaded(pkg_dir, m, report, err) { return false; }

    var ext_arena: u8[>..] = [];
    var externs: ExternAuditEntry[>..] = [];
    if !collect_externs(pkg_dir, m, ext_arena, externs, err) { return false; }
    var ffi_lines: u8[>..] = [];
    if !enforce_ffi_policy(m, ext_arena, externs, ffi_lines, err) { return false; }

    var root: u8[>..] = [];
    antt_root(root);
    let verify_src = str(pkg_dir, "/.goose-antt/verify/src");
    let cache_dir = str(pkg_dir, "/.goose-antt/.cache");

    var prep_cmd: u8[>..] = [];
    if opts.no_cache && opts.use_core {
        format(prep_cmd, "rm -rf "); sh_quote(prep_cmd, cache_dir); format(prep_cmd, " && ");
    }
    format(prep_cmd, "mkdir -p "); sh_quote(prep_cmd, cache_dir);
    var prep_out: u8[>..] = [];
    let _ = run_shell_cmd(prep_cmd, prep_out);

    let antt_bin = str(root, "/bin/antt");
    var antt_cmd: u8[>..] = [];
    format(antt_cmd, "cd "); sh_quote(antt_cmd, pkg_dir);
    format(antt_cmd, " && ANTT_CACHE_DIR="); sh_quote(antt_cmd, cache_dir);
    format(antt_cmd, " "); sh_quote(antt_cmd, antt_bin);
    format(antt_cmd, " check -j 4 ");
    if opts.no_cache && !opts.use_core {
        format(antt_cmd, "--no-cache ");
    }
    sh_quote(antt_cmd, verify_src);
    format(antt_cmd, " < /dev/null 2>&1");

    var antt_out: u8[>..] = [];
    if run_shell_cmd(antt_cmd, antt_out) != 0 {
        format(err, "antt check failed:\n", antt_out);
        return false;
    }
    format(report, "antt check: ok\n");

    if opts.use_core {
        let core_bin = str(root, "/bin/antt-core");
        var exts: u8[>..] = [];
        for i in 0..m.native_extensions.len {
            if i > 0 { exts.push(','); }
            format(exts, sym_str(m.arena, m.native_extensions[i]));
        }
        var core_cmd: u8[>..] = [];
        format(core_cmd, "cd "); sh_quote(core_cmd, pkg_dir);
        format(core_cmd, " && "); sh_quote(core_cmd, core_bin);
        format(core_cmd, " --kernel proved --allow-native-ext "); sh_quote(core_cmd, exts);
        format(core_cmd, " --show verify.seal "); sh_quote(core_cmd, cache_dir);
        format(core_cmd, " < /dev/null 2>&1");

        var core_out: u8[>..] = [];
        if run_shell_cmd(core_cmd, core_out) != 0 {
            format(err, "antt-core failed:\n", core_out);
            return false;
        }
        format(report, "antt-core: verify.seal proved\n");
    }
    return true;
}

fn audit_package(raw_pkg: const u8[:], report: u8[>..]&, err: u8[>..]&) -> bool {
    var pkg_dir: u8[>..] = [];
    if !resolve_abs_dir(raw_pkg, pkg_dir, err) { return false; }
    var m = ProjectManifest {};
    if !load_manifest_file(pkg_dir, m, err) { return false; }

    var goose_bin: u8[>..] = [];
    if !resolve_goose_bin(goose_bin, err) { return false; }
    var bce_summary: u8[>..] = [];
    if !check_goose_program(goose_bin, pkg_dir, m, bce_summary, err) { return false; }

    var ext_arena: u8[>..] = [];
    var externs: ExternAuditEntry[>..] = [];
    if !collect_externs(pkg_dir, m, ext_arena, externs, err) { return false; }
    var ext_lines: u8[>..] = [];
    if !enforce_ffi_policy(m, ext_arena, externs, ext_lines, err) { return false; }

    format(report, "package: ", sym_str(m.arena, m.name), " (", pkg_dir, ")\n");
    format(report, "goose check: ok (", bce_summary, ")\n");
    format(report, "verified contracts: ", m.contracts.len, " (");
    for i in 0..m.contracts.len {
        if i > 0 { format(report, ", "); }
        format(report, sym_str(m.arena, m.contracts[i].func));
    }
    format(report, ")\n");
    format(report, "axioms: ", m.axioms.len, "\n");
    format(report, "trusted extern FFI declarations: ", externs.len, "\n");
    format(report, ext_lines);
    return true;
}
