// Generate the AnTT project manifests and `needs`/`verify` modules for a Goose package.

import std;
import os;
import path;
import json;
import strbuf;
import ast;
import manifest;
import emit_types;

struct ContractPlan {
    contract_idx: i64,
    fn_idx: i64,
    goal_name: Sym,   // in caller's plan_arena
    field_name: Sym,  // in caller's plan_arena
}

root struct EmittedFiles {
    types_json: u8[>..] = [],
    types_lib: u8[>..] = [],
    model_json: u8[>..] = [],
    model_lib: u8[>..] = [],
    needs_json: u8[>..] = [],
    needs_lib: u8[>..] = [],
    verify_json: u8[>..] = [],
    verify_lib: u8[>..] = [],
    proofs_json: u8[>..] = [],
    proofs_dir: u8[>..] = [],
}

struct DepRange {
    off: i64,
    len: i64,
}

fn strip_trailing_seps(p: const u8[:]) -> const u8[:] {
    var end = p.len;
    while end > 1 && (p[end - 1] == '/' || p[end - 1] == '\\') {
        end--;
    }
    return p[..end];
}

// Resolve the repository root holding bin/antt, upstream/rattle, and goose_logic.
fn antt_root(out: u8[>..]&) {
    out.clear();
    var buf: u8[>..] = [];
    if env("GOOSE_ANTT_ROOT", buf) {
        let trimmed = trim(buf);
        if trimmed.len > 0 {
            out.append(strip_trailing_seps(trimmed));
            return;
        }
    }
    buf.clear();
    if resource_dir(buf) {
        let parent, _ = path::split(buf);
        if parent.len > 0 {
            out.append(strip_trailing_seps(parent));
            return;
        }
    }
    out.append(".");
}

// Join `base` and `rel` and normalize `.` and `..` path components.
fn join_norm_path(base: const u8[:], rel: const u8[:], out: u8[>..]&) {
    out.clear();
    var joined: u8[>..] = [];
    path::join(joined, base, rel);
    if joined.len == 0 {
        out.append(".");
        return;
    }
    let is_abs = joined[0] == '/' || joined[0] == '\\';
    var seg_starts: i64[>..] = [];
    var seg_ends: i64[>..] = [];

    var i: i64 = 0;
    while i < joined.len {
        while i < joined.len && (joined[i] == '/' || joined[i] == '\\') { i++; }
        if i >= joined.len { break; }
        let start = i;
        while i < joined.len && joined[i] != '/' && joined[i] != '\\' { i++; }
        let seg = joined[start..i];
        if seg == "." {
            continue;
        }
        if seg == ".." {
            if seg_starts.len > 0 {
                let prev = joined[seg_starts[seg_starts.len - 1]..seg_ends[seg_ends.len - 1]];
                if prev != ".." {
                    seg_starts.resize(seg_starts.len - 1);
                    seg_ends.resize(seg_ends.len - 1);
                    continue;
                }
            }
            if !is_abs {
                seg_starts.push(start);
                seg_ends.push(i);
            }
            continue;
        }
        seg_starts.push(start);
        seg_ends.push(i);
    }

    if is_abs { out.push('/'); }
    for k in 0..seg_starts.len {
        if k > 0 { out.push('/'); }
        out.append(joined[seg_starts[k]..seg_ends[k]]);
    }
    if out.len == 0 { out.append("."); }
}

// Locate a single function matching `wanted_name` and `wanted_file`.
// Returns `(fn_idx, ok)` where `fn_idx == NO_ID` with `ok == true` means not found.
fn find_fn(
    pool: const AstPool&,
    wanted_name: const u8[:],
    wanted_file: const u8[:],
    err: u8[>..]&,
) -> i64, bool {
    var found: i64 = NO_ID;
    for fi in 0..pool.files.len {
        let f = pool.files[fi];
        if !file_matches(sym_str(pool.arena, f.rel_path), wanted_file) {
            continue;
        }
        for fn_idx in f.fns_off..f.fns_off + f.fns_len {
            if sym_eq(pool.arena, pool.fns[fn_idx].name, wanted_name) {
                if found != NO_ID {
                    format(err, "function '", wanted_name, "' is ambiguous: it matches multiple definitions");
                    return NO_ID, false;
                }
                found = fn_idx;
            }
        }
    }
    return found, true;
}

fn sanitize_goal(name: const u8[:], out: u8[>..]&) {
    if name.len == 0 {
        out.append("fn");
        return;
    }
    for i in 0..name.len {
        let c = name[i];
        if ascii::is_alnum(c) || c == '_' || c == '-' {
            out.push(c);
        } else {
            out.push('-');
        }
    }
}

fn valid_mount_name(name: const u8[:]) -> bool {
    if name.len == 0 || name[0] == '.' { return false; }
    for i in 0..name.len {
        let c = name[i];
        if c == '/' || c == '\\' || c == ' ' || c == '\t' || c == '\n' {
            return false;
        }
    }
    return true;
}

fn is_builtin_type_name(name: const u8[:]) -> bool {
    if is_unsigned_type(name) || is_signed_type(name) || is_float_type(name) || is_vec_name(name) {
        return true;
    }
    return name == "bool" || name == "vec2" || name == "vec3" || name == "vec4";
}

fn add_unique_prefixed(
    out_arena: u8[>..]&,
    out_syms: Sym[>..]&,
    pref: const u8[:],
    base: const u8[:],
) {
    var tmp: u8[>..] = [];
    format(tmp, pref, base);
    for i in 0..out_syms.len {
        if sym_eq(out_arena, out_syms[i], tmp) { return; }
    }
    out_syms.push(sym_add(out_arena, tmp));
}

recursive fn collect_user_types(
    pool: const AstPool&,
    ty_id: i64,
    manifest_arena: const u8[:],
    type_prefixes: const TypePrefixEntry[:],
    aliases: const TypeAliasEntry[:],
    out_arena: u8[>..]&,
    out_syms: Sym[>..]&,
    err: u8[>..]&,
) -> bool {
    if ty_id < 0 || ty_id >= pool.types.len { return true; }
    let resolved_id, rok = resolve_type_alias(pool, ty_id, aliases, err);
    if !rok { return false; }
    let ty = pool.types[resolved_id];

    if ty.kind == TY_REF || ty.kind == TY_FIXED_ARR || ty.kind == TY_DYN_ARR || ty.kind == TY_SLICE {
        return collect_user_types(
            pool, ty.inner, manifest_arena, type_prefixes, aliases, out_arena, out_syms, err,
        );
    }
    if ty.kind == TY_NAMED {
        let base = strip_namespace(sym_str(pool.arena, ty.name));
        if !is_builtin_type_name(base) {
            let pref, found = lookup_type_prefix(pool.arena, manifest_arena, type_prefixes, base);
            if found {
                add_unique_prefixed(out_arena, out_syms, pref, base);
            }
        }
        for ai in ty.args_off..ty.args_off + ty.args_len {
            let arg_id = pool.type_ids[ai];
            if !collect_user_types(
                pool, arg_id, manifest_arena, type_prefixes, aliases, out_arena, out_syms, err,
            ) {
                return false;
            }
        }
    }
    return true;
}

fn is_word_char(c: u8) -> bool {
    return ascii::is_alnum(c) || c == '_';
}

fn contains_word(text: const u8[:], word: const u8[:]) -> bool {
    if word.len == 0 || text.len < word.len { return false; }
    var pos: i64 = 0;
    while pos + word.len <= text.len {
        let rel = find(text[pos..], word);
        if rel < 0 { return false; }
        let at = pos + rel;
        let left_ok = at == 0 || !is_word_char(text[at - 1]);
        let after = at + word.len;
        let right_ok = after >= text.len || !is_word_char(text[after]);
        if left_ok && right_ok { return true; }
        pos = at + 1;
    }
    return false;
}

fn note_contract_symbols(usage: TypeUsage&, text: const u8[:]) {
    if find(text, "ℕ") >= 0 { usage.need_nat = true; }
    if find(text, "ℤ") >= 0 { usage.need_int = true; }
    if contains_word(text, "Bool") { usage.need_bool = true; }
    if contains_word(text, "List") { usage.need_list = true; }
    if contains_word(text, "Float") { usage.need_float = true; }

    if contains_word(text, "Double3") { usage.float_syms |= FL_DOUBLE3; }
    if contains_word(text, "Float3") { usage.float_syms |= FL_FLOAT3; }
    if contains_word(text, "F32x8") { usage.float_syms |= FL_F32X8; }
    if contains_word(text, "F32x16") { usage.float_syms |= FL_F32X16; }
    if contains_word(text, "F64x8") { usage.float_syms |= FL_F64X8; }

    if contains_word(text, "U8x16") { usage.vector_syms |= VL_U8X16; }
    if contains_word(text, "U8x64") { usage.vector_syms |= VL_U8X64; }
    if contains_word(text, "I16x16") { usage.vector_syms |= VL_I16X16; }
    if contains_word(text, "I16x32") { usage.vector_syms |= VL_I16X32; }
    if contains_word(text, "U32x16") { usage.vector_syms |= VL_U32X16; }
    if contains_word(text, "I32x16") { usage.vector_syms |= VL_I32X16; }
    if contains_word(text, "U64x8") { usage.vector_syms |= VL_U64X8; }
}

fn push_unique_sym(arena: const u8[:], out: Sym[>..]&, s: Sym) {
    let text = sym_str(arena, s);
    for i in 0..out.len {
        if sym_eq(arena, out[i], text) { return; }
    }
    out.push(s);
}

// Recursively collect direct callee identifiers from an expression (`is_stmt == false`)
// or statement (`is_stmt == true`).
recursive fn collect_callees(
    pool: const AstPool&,
    id: i64,
    is_stmt: bool,
    out: Sym[>..]&,
) {
    if id == NO_ID { return; }
    if is_stmt {
        if id < 0 || id >= pool.stmts.len { return; }
        let st = pool.stmts[id];
        if st.kind == ST_LET || st.kind == ST_EXPR {
            collect_callees(pool, st.a, false, out);
        } else if st.kind == ST_ASSIGN || st.kind == ST_WHILE {
            collect_callees(pool, st.a, false, out);
            collect_callees(pool, st.b, false, out);
        } else if st.kind == ST_FOR || st.kind == ST_SIMD_FOR {
            collect_callees(pool, st.a, false, out);
            collect_callees(pool, st.b, false, out);
            collect_callees(pool, st.c, false, out);
        } else if st.kind == ST_RETURN {
            for i in st.list_off..st.list_off + st.list_len {
                collect_callees(pool, pool.expr_ids[i], false, out);
            }
        }
        return;
    }

    if id < 0 || id >= pool.exprs.len { return; }
    let e = pool.exprs[id];
    if e.kind == EX_UNARY || e.kind == EX_CAST || e.kind == EX_FIELD {
        collect_callees(pool, e.a, false, out);
    } else if e.kind == EX_BINARY || e.kind == EX_INDEX {
        collect_callees(pool, e.a, false, out);
        collect_callees(pool, e.b, false, out);
    } else if e.kind == EX_SLICE || e.kind == EX_IF {
        collect_callees(pool, e.a, false, out);
        collect_callees(pool, e.b, false, out);
        collect_callees(pool, e.c, false, out);
    } else if e.kind == EX_CALL {
        if e.a >= 0 && e.a < pool.exprs.len && pool.exprs[e.a].kind == EX_IDENT {
            push_unique_sym(pool.arena, out, pool.exprs[e.a].sym);
        }
        collect_callees(pool, e.a, false, out);
        for i in e.list_off..e.list_off + e.list_len {
            collect_callees(pool, pool.expr_ids[i], false, out);
        }
    } else if e.kind == EX_STRUCT_LIT {
        for i in e.list_off..e.list_off + e.list_len {
            collect_callees(pool, pool.field_inits[i].expr, false, out);
        }
    } else if e.kind == EX_ARRAY_LIT {
        for i in e.list_off..e.list_off + e.list_len {
            collect_callees(pool, pool.expr_ids[i], false, out);
        }
        collect_callees(pool, e.c, false, out);
    } else if e.kind == EX_MATCH {
        collect_callees(pool, e.a, false, out);
        for i in e.list_off..e.list_off + e.list_len {
            collect_callees(pool, pool.match_arms[i].body, false, out);
        }
    } else if e.kind == EX_BLOCK {
        for i in e.a..e.a + e.b {
            collect_callees(pool, pool.stmt_ids[i], true, out);
        }
        collect_callees(pool, e.c, false, out);
    }
}

fn str_lt(a: const u8[:], b: const u8[:]) -> bool {
    let n = if a.len < b.len { a.len } else { b.len };
    for i in 0..n {
        if a[i] != b[i] { return a[i] < b[i]; }
    }
    return a.len < b.len;
}

fn sort_dep_indices(
    pool: const AstPool&,
    fn_ids: const i64[:],
    deps: i64[:],
) {
    var i: i64 = 1;
    while i < deps.len {
        let key = deps[i];
        let key_name = sym_str(pool.arena, pool.fns[fn_ids[key]].name);
        var j = i - 1;
        while j >= 0 && str_lt(key_name, sym_str(pool.arena, pool.fns[fn_ids[deps[j]]].name)) {
            deps[j + 1] = deps[j];
            j--;
        }
        deps[j + 1] = key;
        i++;
    }
}

recursive fn topo_visit(
    pool: const AstPool&,
    fn_ids: const i64[:],
    dep_ranges: const DepRange[:],
    dep_pool: const i64[:],
    idx: i64,
    state: i64[:],
    ordered: i64[>..]&,
    err: u8[>..]&,
) -> bool {
    if state[idx] == 2 { return true; }
    if state[idx] == 1 {
        let name = sym_str(pool.arena, pool.fns[fn_ids[idx]].name);
        format(err, "mutual recursion cycle involving '", name, "' is not supported in pure models");
        return false;
    }
    state[idx] = 1;
    let r = dep_ranges[idx];
    for k in r.off..r.off + r.len {
        if !topo_visit(pool, fn_ids, dep_ranges, dep_pool, dep_pool[k], state, ordered, err) {
            return false;
        }
    }
    state[idx] = 2;
    ordered.push(fn_ids[idx]);
    return true;
}

fn topo_sort_fns(
    pool: const AstPool&,
    fn_ids: const i64[:],
    ordered: i64[>..]&,
    err: u8[>..]&,
) -> bool {
    ordered.clear();
    let n = fn_ids.len;
    var dep_ranges: DepRange[>..] = [];
    var dep_pool: i64[>..] = [];
    var called: Sym[>..] = [];

    for i in 0..n {
        let fn_decl = pool.fns[fn_ids[i]];
        let fname = sym_str(pool.arena, fn_decl.name);
        called.clear();
        if fn_decl.body_expr != NO_ID {
            collect_callees(pool, fn_decl.body_expr, false, called);
        }
        for ci in 0..called.len {
            if sym_eq(pool.arena, called[ci], fname) {
                format(err, "recursive function '", fname, "' is not supported in pure models");
                return false;
            }
        }
        let off = dep_pool.len;
        for j in 0..n {
            let other_name = sym_str(pool.arena, pool.fns[fn_ids[j]].name);
            for ci in 0..called.len {
                if sym_eq(pool.arena, called[ci], other_name) {
                    dep_pool.push(j);
                    break;
                }
            }
        }
        let cnt = dep_pool.len - off;
        if cnt > 1 {
            sort_dep_indices(pool, fn_ids, dep_pool[off..off + cnt]);
        }
        dep_ranges.push(DepRange { off: off, len: cnt });
    }

    var state: i64[>..] = [];
    for _ in 0..n { state.push(0); }

    for i in 0..n {
        if !topo_visit(pool, fn_ids, dep_ranges, dep_pool, i, state, ordered, err) {
            return false;
        }
    }
    return true;
}

// Validate manifest contracts against parsed Goose functions and produce `ContractPlan`s.
fn build_plans(
    m: const ProjectManifest&,
    pool: const AstPool&,
    plan_arena: u8[>..]&,
    plans: ContractPlan[>..]&,
    err: u8[>..]&,
) -> bool {
    plans.clear();
    var seen_funcs: Sym[>..] = [];
    var seen_goals: Sym[>..] = [];
    var slug_buf: u8[>..] = [];
    var goal_buf: u8[>..] = [];
    var field_buf: u8[>..] = [];

    for ci in 0..m.contracts.len {
        let decl = m.contracts[ci];
        let func_name = sym_str(m.arena, decl.func);
        let file_filter = sym_str(m.arena, decl.file);
        let fn_idx, fok = find_fn(pool, func_name, file_filter, err);
        if !fok { return false; }
        if fn_idx == NO_ID {
            format(err, "contract function '", func_name, "' not found in parsed Goose sources");
            return false;
        }
        let fn_decl = pool.fns[fn_idx];
        if fn_decl.is_extern {
            format(err, "contract function '", func_name, "' is an extern FFI declaration and cannot be verified");
            return false;
        }
        let ens = trim(sym_str(m.arena, decl.ensures_antt));
        if ens.len == 0 || ens == "true" || ens == "⊤" {
            format(err, "contract function '", func_name, "' requires a non-tautological ensures-antt clause");
            return false;
        }

        slug_buf.clear();
        sanitize_goal(func_name, slug_buf);
        goal_buf.clear();
        format(goal_buf, slug_buf, "-goal");
        field_buf.clear();
        format(field_buf, slug_buf, "_ok");

        let resolved_name = sym_str(pool.arena, fn_decl.name);
        for si in 0..seen_funcs.len {
            if sym_eq(pool.arena, seen_funcs[si], resolved_name) {
                format(err, "duplicate contract target '", func_name, "' in manifest");
                return false;
            }
        }
        for gi in 0..seen_goals.len {
            if sym_eq(plan_arena, seen_goals[gi], goal_buf) {
                format(err, "duplicate contract target '", func_name, "' in manifest");
                return false;
            }
        }

        let goal_sym = sym_add(plan_arena, goal_buf);
        let field_sym = sym_add(plan_arena, field_buf);
        seen_funcs.push(fn_decl.name);
        seen_goals.push(goal_sym);
        plans.push(ContractPlan {
            contract_idx: ci,
            fn_idx: fn_idx,
            goal_name: goal_sym,
            field_name: field_sym,
        });
    }
    return true;
}

// Collect contract targets + explicit `model-fns`, and topologically sort them.
fn build_model_targets(
    m: const ProjectManifest&,
    pool: const AstPool&,
    plans: const ContractPlan[:],
    ordered_fn_ids: i64[>..]&,
    err: u8[>..]&,
) -> bool {
    var raw_ids: i64[>..] = [];
    for pi in 0..plans.len {
        let fid = plans[pi].fn_idx;
        let fname = sym_str(pool.arena, pool.fns[fid].name);
        var dup = false;
        for ri in 0..raw_ids.len {
            if sym_eq(pool.arena, pool.fns[raw_ids[ri]].name, fname) {
                raw_ids[ri] = fid;
                dup = true;
                break;
            }
        }
        if !dup { raw_ids.push(fid); }
    }

    for mi in 0..m.model_fns.len {
        let wanted = sym_str(m.arena, m.model_fns[mi]);
        let fid, fok = find_fn(pool, wanted, "", err);
        if !fok { return false; }
        if fid == NO_ID {
            format(err, "model function '", wanted, "' not found in parsed Goose sources");
            return false;
        }
        if pool.fns[fid].is_extern {
            format(err, "model function '", wanted, "' is an extern FFI declaration and cannot be lowered");
            return false;
        }
        let fname = sym_str(pool.arena, pool.fns[fid].name);
        var exists = false;
        for ri in 0..raw_ids.len {
            if sym_eq(pool.arena, pool.fns[raw_ids[ri]].name, fname) {
                exists = true;
                break;
            }
        }
        if !exists { raw_ids.push(fid); }
    }

    return topo_sort_fns(pool, raw_ids, ordered_fn_ids, err);
}

fn push_unique_import(arena: u8[>..]&, imports: Sym[>..]&, line: const u8[:]) {
    for i in 0..imports.len {
        if sym_eq(arena, imports[i], line) { return; }
    }
    imports.push(sym_add(arena, line));
}

// Emit AnTT `needs/src/Lib.antt` for all planned contracts.
fn emit_needs_module(
    m: const ProjectManifest&,
    pool: const AstPool&,
    plan_arena: const u8[:],
    plans: const ContractPlan[:],
    type_prefixes: const TypePrefixEntry[:],
    aliases: const TypeAliasEntry[:],
    out: u8[>..]&,
    usage: TypeUsage&,
    err: u8[>..]&,
) -> bool {
    out.clear();
    usage = TypeUsage { .. };

    var user_arena: u8[>..] = [];
    var user_types: Sym[>..] = [];
    var goals_buf: u8[>..] = [];
    var fields_buf: u8[>..] = [];
    var max_level: i64 = 0;

    for pi in 0..plans.len {
        let plan = plans[pi];
        let decl = m.contracts[plan.contract_idx];
        let fn_decl = pool.fns[plan.fn_idx];
        let goal_name = sym_str(plan_arena, plan.goal_name);
        let field_name = sym_str(plan_arena, plan.field_name);

        let req_raw = sym_str(m.arena, decl.requires_antt);
        let ens_raw = sym_str(m.arena, decl.ensures_antt);
        note_contract_symbols(usage, req_raw);
        note_contract_symbols(usage, ens_raw);

        format(goals_buf, "abbrev pub ", goal_name, " : Type ", decl.level, "\n");
        format(goals_buf, goal_name, " = ");

        var part_count: i64 = 0;
        for pai in fn_decl.params_off..fn_decl.params_off + fn_decl.params_len {
            let p = pool.params[pai];
            if !collect_user_types(
                pool, p.ty, m.arena, type_prefixes, aliases, user_arena, user_types, err,
            ) {
                return false;
            }
            if part_count > 0 { goals_buf.append(" → "); }
            format(goals_buf, "(", sym_str(pool.arena, p.name), " : ");
            if !type_to_antt(pool, p.ty, m.arena, type_prefixes, aliases, usage, goals_buf, err) {
                return false;
            }
            goals_buf.push(')');
            part_count++;
        }

        let req = trim(req_raw);
        let has_req = req.len > 0 && req != "true" && req != "⊤";
        if has_req {
            if part_count > 0 { goals_buf.append(" → "); }
            format(goals_buf, "(", req, ")");
            part_count++;
        }

        if part_count > 0 { goals_buf.append(" → "); }
        format(goals_buf, "let result = model.", sym_str(pool.arena, fn_decl.name));
        for pai in fn_decl.params_off..fn_decl.params_off + fn_decl.params_len {
            format(goals_buf, " ", sym_str(pool.arena, pool.params[pai].name));
        }
        format(goals_buf, " in ", trim(ens_raw), "\n\n");

        format(fields_buf, "  pub ", field_name, " : ", goal_name, "\n");
        if m.check_non_vacuity && has_req {
            var slug_nv: u8[>..] = [];
            sanitize_goal(sym_str(m.arena, decl.func), slug_nv);
            format(goals_buf, "abbrev pub ", slug_nv, "-inhabited : Type ", decl.level, "\n");
            format(goals_buf, slug_nv, "-inhabited = ");
            var nv_cnt: i64 = 0;
            for pai in fn_decl.params_off..fn_decl.params_off + fn_decl.params_len {
                let p = pool.params[pai];
                if nv_cnt > 0 { goals_buf.append(" × "); }
                format(goals_buf, "(", sym_str(pool.arena, p.name), " : ");
                if !type_to_antt(pool, p.ty, m.arena, type_prefixes, aliases, usage, goals_buf, err) {
                    return false;
                }
                goals_buf.push(')');
                nv_cnt++;
            }
            if nv_cnt > 0 { goals_buf.append(" × "); }
            format(goals_buf, "(", req, ")\n\n");
            format(fields_buf, "  pub ", slug_nv, "_inhabited : ", slug_nv, "-inhabited\n");
        }
        if decl.level > max_level { max_level = decl.level; }
    }

    var imp_arena: u8[>..] = [];
    var imports: Sym[>..] = [];
    push_unique_import(imp_arena, imports, "use model");
    push_unique_import(imp_arena, imports, "use types");
    if user_types.len > 0 {
        var ut_line: u8[>..] = [];
        ut_line.append("from types use ");
        for i in 0..user_types.len {
            if i > 0 { ut_line.append(", "); }
            ut_line.append(sym_str(user_arena, user_types[i]));
        }
        push_unique_import(imp_arena, imports, ut_line);
    }
    if usage.need_nat { push_unique_import(imp_arena, imports, "from Prim.Native.Nat use ℕ"); }
    if usage.need_int { push_unique_import(imp_arena, imports, "from RattleIntegers.Integer use ℤ"); }
    if usage.need_bool { push_unique_import(imp_arena, imports, "from std.Bool use Bool"); }
    if usage.need_list { push_unique_import(imp_arena, imports, "from std.List use List"); }
    if usage.need_float { push_unique_import(imp_arena, imports, "from RattleIeee.Float use Float"); }
    if usage.float_syms != 0 {
        var fl_line: u8[>..] = [];
        fl_line.append("from GooseLogic.Floats use ");
        append_float_logic_syms(usage.float_syms, fl_line);
        push_unique_import(imp_arena, imports, fl_line);
    }
    if usage.vector_syms != 0 {
        var vl_line: u8[>..] = [];
        vl_line.append("from GooseLogic.Vectors use ");
        append_vector_logic_syms(usage.vector_syms, vl_line);
        push_unique_import(imp_arena, imports, vl_line);
    }
    for si in 0..m.spec_imports.len {
        let clean = trim(sym_str(m.arena, m.spec_imports[si]));
        if clean.len > 0 {
            push_unique_import(imp_arena, imports, clean);
        }
    }

    out.append("-- generated by goose-antt needs\n");
    for i in 0..imports.len {
        out.append(sym_str(imp_arena, imports[i]));
        out.push('\n');
    }
    out.push('\n');
    out.append(goals_buf);
    format(out, "pub record AllVerified : Type ", max_level, " where\n");
    out.append(fields_buf);
    return true;
}

// Emit `verify/src/Lib.antt` defining `verify.seal : AllVerified`.
fn emit_verify_module(out: u8[>..]&) {
    out.clear();
    out.append("from needs use AllVerified\nfrom proofs use verified\n\npub seal : AllVerified\nseal = verified\n");
}

fn mount_set(
    arena: u8[>..]&,
    mounts: KvPair[>..]&,
    key: const u8[:],
    val: const u8[:],
) {
    let vs = sym_add(arena, val);
    for i in 0..mounts.len {
        if sym_eq(arena, mounts[i].key, key) {
            mounts[i].val = vs;
            return;
        }
    }
    let ks = sym_add(arena, key);
    mounts.push(KvPair { key: ks, val: vs });
}

fn mount_set_root_rel(
    arena: u8[>..]&,
    mounts: KvPair[>..]&,
    key: const u8[:],
    root: const u8[:],
    rel: const u8[:],
) {
    var tmp: u8[>..] = [];
    format(tmp, root, "/", rel);
    mount_set(arena, mounts, key, tmp);
}

fn text_uses_floats(text: const u8[:]) -> bool {
    return find(text, "Float") >= 0
        || find(text, "RattleIeee") >= 0
        || find(text, "RattleFloats") >= 0
        || find(text, "GooseLogic.Floats") >= 0
        || find(text, "Double3") >= 0
        || find(text, "Float3") >= 0
        || find(text, "F32x") >= 0
        || find(text, "F64x") >= 0;
}

fn text_uses_reals(text: const u8[:]) -> bool {
    return find(text, "reals.") >= 0
        || find(text, "from reals") >= 0
        || find(text, "use reals") >= 0;
}

fn add_float_mounts(
    arena: u8[>..]&,
    mounts: KvPair[>..]&,
    root: const u8[:],
    needed: bool,
    text: const u8[:],
) {
    if needed || text_uses_floats(text) {
        mount_set_root_rel(arena, mounts, "RattleIeee", root, "upstream/rattle/rattle/logic/semantics/ieee");
        mount_set_root_rel(arena, mounts, "RattleFloats", root, "upstream/rattle/rattle/logic/floats");
        mount_set_root_rel(arena, mounts, "reals", root, "upstream/rattle/antt/lib/reals");
    } else if text_uses_reals(text) {
        mount_set_root_rel(arena, mounts, "reals", root, "upstream/rattle/antt/lib/reals");
    }
}

fn add_base_mounts(
    arena: u8[>..]&,
    mounts: KvPair[>..]&,
    root: const u8[:],
    types_path: const u8[:],
    types_alias: const u8[:],
) {
    mount_set_root_rel(arena, mounts, "std", root, "upstream/rattle/antt/lib");
    mount_set_root_rel(arena, mounts, "native", root, "upstream/rattle/antt/lib/native");
    mount_set_root_rel(arena, mounts, "GooseLogic", root, "goose_logic");
    mount_set_root_rel(arena, mounts, "RattleIntegers", root, "upstream/rattle/rattle/logic/semantics/integers");
    mount_set(arena, mounts, "types", types_path);
    if types_alias.len > 0 && types_alias != "types" {
        mount_set(arena, mounts, types_alias, types_path);
    }
}

fn emit_project_json(
    name: const u8[:],
    src: const u8[:],
    mount_arena: const u8[:],
    mounts: const KvPair[:],
    ext_arena: const u8[:],
    exts: const Sym[:],
    out: u8[>..]&,
) {
    out.clear();
    var w = json::Writer { out: out, indent: 2, .. };
    json::write_object(w) {
        json::write_key(w, "name");
        json::write_string(w, name);
        if src.len > 0 {
            json::write_key(w, "src");
            json::write_string(w, src);
        }
        json::write_key(w, "mounts");
        json::write_object(w) {
            for i in 0..mounts.len {
                json::write_key(w, sym_str(mount_arena, mounts[i].key));
                json::write_string(w, sym_str(mount_arena, mounts[i].val));
            }
        };
        json::write_key(w, "native-extensions");
        json::write_array(w) {
            for i in 0..exts.len {
                json::write_string(w, sym_str(ext_arena, exts[i]));
            }
        };
    };
    out.push('\n');
}

fn emit_types_json(
    root: const u8[:],
    types_lib: const u8[:],
    usage: TypeUsage,
    ext_arena: const u8[:],
    exts: const Sym[:],
    out: u8[>..]&,
) {
    var ma: u8[>..] = [];
    var mounts: KvPair[>..] = [];
    mount_set_root_rel(ma, mounts, "std", root, "upstream/rattle/antt/lib");
    mount_set_root_rel(ma, mounts, "native", root, "upstream/rattle/antt/lib/native");
    if usage.need_int || usage.vector_syms != 0 || find(types_lib, "ℤ") >= 0 {
        mount_set_root_rel(ma, mounts, "RattleIntegers", root, "upstream/rattle/rattle/logic/semantics/integers");
    }
    if usage.float_syms != 0 || usage.vector_syms != 0 {
        mount_set_root_rel(ma, mounts, "GooseLogic", root, "goose_logic");
    }
    if usage.float_syms != 0 {
        add_float_mounts(ma, mounts, root, true, types_lib);
    } else if usage.need_float || find(types_lib, "Float") >= 0 {
        mount_set_root_rel(ma, mounts, "RattleIeee", root, "upstream/rattle/rattle/logic/semantics/ieee");
    }
    emit_project_json("types", "", ma, mounts, ext_arena, exts, out);
}

fn emit_model_json(
    root: const u8[:],
    types_alias: const u8[:],
    use_floats: bool,
    model_lib: const u8[:],
    ext_arena: const u8[:],
    exts: const Sym[:],
    out: u8[>..]&,
) {
    var ma: u8[>..] = [];
    var mounts: KvPair[>..] = [];
    add_base_mounts(ma, mounts, root, "../types", types_alias);
    add_float_mounts(ma, mounts, root, use_floats, model_lib);
    emit_project_json("model", "", ma, mounts, ext_arena, exts, out);
}

fn emit_needs_and_verify_json(
    root: const u8[:],
    types_alias: const u8[:],
    spec_arena: const u8[:],
    spec_resolved: const KvPair[:],
    proofs_dir: const u8[:],
    need_floats: bool,
    scan_text: const u8[:],
    ext_arena: const u8[:],
    exts: const Sym[:],
    needs_json: u8[>..]&,
    verify_json: u8[>..]&,
) {
    var ma: u8[>..] = [];
    var mounts: KvPair[>..] = [];
    add_base_mounts(ma, mounts, root, "../types", types_alias);
    mount_set(ma, mounts, "model", "../model");
    for i in 0..spec_resolved.len {
        mount_set(ma, mounts, sym_str(spec_arena, spec_resolved[i].key), sym_str(spec_arena, spec_resolved[i].val));
    }
    add_float_mounts(ma, mounts, root, need_floats, scan_text);
    emit_project_json("needs", "", ma, mounts, ext_arena, exts, needs_json);

    mount_set(ma, mounts, "needs", "../needs");
    mount_set(ma, mounts, "proofs", proofs_dir);
    emit_project_json("verify", "", ma, mounts, ext_arena, exts, verify_json);
}

fn emit_proofs_json(
    root: const u8[:],
    gen_root: const u8[:],
    types_alias: const u8[:],
    spec_arena: const u8[:],
    spec_resolved: const KvPair[:],
    proofs_dir: const u8[:],
    need_floats: bool,
    scan_text: const u8[:],
    ext_arena: const u8[:],
    exts: const Sym[:],
    out: u8[>..]&,
) {
    var ma: u8[>..] = [];
    var mounts: KvPair[>..] = [];
    var types_abs: u8[>..] = [];
    var model_abs: u8[>..] = [];
    var needs_abs: u8[>..] = [];
    format(types_abs, gen_root, "/types");
    format(model_abs, gen_root, "/model");
    format(needs_abs, gen_root, "/needs");

    add_base_mounts(ma, mounts, root, types_abs, types_alias);
    mount_set(ma, mounts, "model", model_abs);
    mount_set(ma, mounts, "needs", needs_abs);
    for i in 0..spec_resolved.len {
        mount_set(ma, mounts, sym_str(spec_arena, spec_resolved[i].key), sym_str(spec_arena, spec_resolved[i].val));
    }
    add_float_mounts(ma, mounts, root, need_floats, scan_text);

    let _, base = path::split(proofs_dir);
    let pname = if base.len > 0 { base } else { "proofs" };
    emit_project_json(pname, ".", ma, mounts, ext_arena, exts, out);
}

// Emit all four AnTT projects plus `proofs/antt-project.json` for a Goose package.
// `model_lib` is supplied by the caller (e.g. from `emit_model`).
fn emit_all_projects(
    m: const ProjectManifest&,
    pool: const AstPool&,
    pkg_dir: const u8[:],
    model_lib: const u8[:],
    out: EmittedFiles&,
    err: u8[>..]&,
) -> bool {
    if m.axioms.len > 0 {
        format(err, "manifest declares axioms; refusing to emit unproved axioms");
        return false;
    }
    let alias = sym_str(m.arena, m.types_mount);
    if alias.len > 0 && !valid_mount_name(alias) {
        format(err, "invalid types-mount name: '", alias, "'");
        return false;
    }

    var root: u8[>..] = [];
    antt_root(root);

    var type_prefixes: TypePrefixEntry[>..] = [];
    if !collect_type_prefixes(pool, m.arena, m.type_prefixes, type_prefixes, err) {
        return false;
    }
    var aliases: TypeAliasEntry[>..] = [];
    if !collect_type_aliases(pool, aliases, err) {
        return false;
    }
    var plan_arena: u8[>..] = [];
    var plans: ContractPlan[>..] = [];
    if !build_plans(m, pool, plan_arena, plans, err) {
        return false;
    }
    var targets: i64[>..] = [];
    if !build_model_targets(m, pool, plans, targets, err) {
        return false;
    }

    var types_usage = TypeUsage { .. };
    if !emit_types_module(pool, m.arena, m.type_prefixes, out.types_lib, types_usage, err) {
        return false;
    }

    out.model_lib.clear();
    out.model_lib.append(model_lib);

    var needs_usage = TypeUsage { .. };
    if !emit_needs_module(
        m, pool, plan_arena, plans, type_prefixes, aliases, out.needs_lib, needs_usage, err,
    ) {
        return false;
    }

    emit_verify_module(out.verify_lib);

    join_norm_path(pkg_dir, sym_str(m.arena, m.proofs_dir), out.proofs_dir);
    var gen_root: u8[>..] = [];
    join_norm_path(pkg_dir, ".goose-antt", gen_root);

    var spec_arena: u8[>..] = [];
    var spec_resolved: KvPair[>..] = [];
    var tmp_path: u8[>..] = [];
    for i in 0..m.spec_mounts.len {
        let kv = m.spec_mounts[i];
        join_norm_path(pkg_dir, sym_str(m.arena, kv.val), tmp_path);
        mount_set(spec_arena, spec_resolved, sym_str(m.arena, kv.key), tmp_path);
    }

    var scan_text: u8[>..] = [];
    scan_text.append(out.needs_lib);
    for i in 0..m.spec_imports.len {
        scan_text.push('\n');
        scan_text.append(sym_str(m.arena, m.spec_imports[i]));
    }
    let need_floats = m.use_floats || needs_usage.need_float || needs_usage.float_syms != 0;

    emit_types_json(root, out.types_lib, types_usage, m.arena, m.native_extensions, out.types_json);
    emit_model_json(root, alias, m.use_floats, out.model_lib, m.arena, m.native_extensions, out.model_json);
    emit_needs_and_verify_json(
        root,
        alias,
        spec_arena,
        spec_resolved,
        out.proofs_dir,
        need_floats,
        scan_text,
        m.arena,
        m.native_extensions,
        out.needs_json,
        out.verify_json,
    );
    emit_proofs_json(
        root,
        gen_root,
        alias,
        spec_arena,
        spec_resolved,
        out.proofs_dir,
        need_floats,
        scan_text,
        m.arena,
        m.native_extensions,
        out.proofs_json,
    );
    return true;
}
