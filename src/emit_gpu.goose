// AnTT-verified Goose-to-GLSL 450 GPU kernel emitter (`goose-antt emit-gpu`).
//
// Lowers pure scalar contracted functions from a verified package's `*_core.goose`
// files directly from the parsed Goose AST into GLSL 450 functions, providing a
// single formally verified source of truth shared between `antt-core`, CPU AVX-512,
// and Vulkan 1.4 SPIR-V compute shaders compiled by Goose's `embed_shader`.

import std;
import strbuf;
import ast;
import manifest;
import parser;
import runner;

fn glsl_scalar_type(pool: const AstPool&, ty_id: i64) -> const u8[:], bool {
    if ty_id == NO_ID || ty_id >= pool.types.len { return "", false; }
    let t = pool.types[ty_id];
    if t.kind != TY_NAMED { return "", false; }
    let name = sym_str(pool.arena, t.name);
    if name == "f32" { return "float", true; }
    if name == "i32" { return "int", true; }
    if name == "u32" { return "uint", true; }
    if name == "bool" { return "bool", true; }
    return "", false;
}

fn is_glsl_eligible_fn(pool: const AstPool&, fd: const FnDecl&) -> bool {
    if fd.body_expr == NO_ID { return false; }
    if fd.rets_len != 1 { return false; }
    let _, rok = glsl_scalar_type(pool, pool.params[fd.rets_off].ty);
    if !rok { return false; }
    for pi in 0..fd.params_len {
        let p = pool.params[fd.params_off + pi];
        let _, pok = glsl_scalar_type(pool, p.ty);
        if !pok { return false; }
    }
    return true;
}

recursive fn emit_glsl_expr(pool: const AstPool&, eid: i64, out: u8[>..]&, err: u8[>..]&) -> bool {
    if eid == NO_ID || eid >= pool.exprs.len {
        format(err, "emit-gpu: invalid expr id");
        return false;
    }
    let e = pool.exprs[eid];
    if e.kind == EX_INT {
        format(out, e.int_val);
        return true;
    }
    if e.kind == EX_FLOAT {
        format(out, sym_str(pool.arena, e.sym));
        return true;
    }
    if e.kind == EX_BOOL {
        format(out, if e.int_val != 0 { "true" } else { "false" });
        return true;
    }
    if e.kind == EX_IDENT {
        format(out, sym_str(pool.arena, e.sym));
        return true;
    }
    if e.kind == EX_UNARY {
        format(out, "(", sym_str(pool.arena, e.sym));
        if !emit_glsl_expr(pool, e.a, out, err) { return false; }
        format(out, ")");
        return true;
    }
    if e.kind == EX_BINARY {
        format(out, "(");
        if !emit_glsl_expr(pool, e.a, out, err) { return false; }
        format(out, " ", sym_str(pool.arena, e.sym), " ");
        if !emit_glsl_expr(pool, e.b, out, err) { return false; }
        format(out, ")");
        return true;
    }
    if e.kind == EX_CAST {
        let gt, ok = glsl_scalar_type(pool, e.b);
        if !ok {
            format(err, "emit-gpu: unsupported cast target");
            return false;
        }
        format(out, gt, "(");
        if !emit_glsl_expr(pool, e.a, out, err) { return false; }
        format(out, ")");
        return true;
    }
    if e.kind == EX_CALL {
        if e.a == NO_ID || pool.exprs[e.a].kind != EX_IDENT {
            format(err, "emit-gpu: unsupported non-identifier callee");
            return false;
        }
        let cname = sym_str(pool.arena, pool.exprs[e.a].sym);
        if (cname == "mul_add" || cname == "fma") && e.list_len == 3 {
            format(out, "((");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off], out, err) { return false; }
            format(out, " * ");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + 1], out, err) { return false; }
            format(out, ") + ");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + 2], out, err) { return false; }
            format(out, ")");
            return true;
        }
        format(out, cname, "(");
        for i in 0..e.list_len {
            if i > 0 { format(out, ", "); }
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + i], out, err) { return false; }
        }
        format(out, ")");
        return true;
    }
    if e.kind == EX_IF {
        // Pure expression-level if/else -> GLSL ternary ((c) ? (t) : (e))
        if e.b == NO_ID || e.b >= pool.exprs.len || e.c == NO_ID || e.c >= pool.exprs.len {
            format(err, "emit-gpu: if expression missing valid then/else branch");
            return false;
        }
        let then_e = pool.exprs[e.b];
        let then_val = if then_e.kind == EX_BLOCK && then_e.b == 0 && then_e.c != NO_ID { then_e.c } else { e.b };
        let else_e = pool.exprs[e.c];
        let else_val = if else_e.kind == EX_BLOCK && else_e.b == 0 && else_e.c != NO_ID { else_e.c } else { e.c };
        format(out, "((");
        if !emit_glsl_expr(pool, e.a, out, err) { return false; }
        format(out, ") ? (");
        if !emit_glsl_expr(pool, then_val, out, err) { return false; }
        format(out, ") : (");
        if !emit_glsl_expr(pool, else_val, out, err) { return false; }
        format(out, "))");
        return true;
    }
    format(err, "emit-gpu: unsupported expr kind ", e.kind, " at line ", e.line);
    return false;
}

fn emit_glsl_fn(pool: const AstPool&, fd: const FnDecl&, out: u8[>..]&, err: u8[>..]&) -> bool {
    let ret_ty, _ = glsl_scalar_type(pool, pool.params[fd.rets_off].ty);
    let fname = sym_str(pool.arena, fd.name);
    format(out, ret_ty, " ", fname, "(");
    for pi in 0..fd.params_len {
        if pi > 0 { format(out, ", "); }
        let p = pool.params[fd.params_off + pi];
        let pt, _ = glsl_scalar_type(pool, p.ty);
        format(out, pt, " ", sym_str(pool.arena, p.name));
    }
    format(out, ") {\n");

    let body = pool.exprs[fd.body_expr];
    if body.kind != EX_BLOCK {
        format(out, "    return ");
        if !emit_glsl_expr(pool, fd.body_expr, out, err) { return false; }
        format(out, ";\n}\n\n");
        return true;
    }

    for si in 0..body.b {
        let st_id = pool.stmt_ids[body.a + si];
        let st = pool.stmts[st_id];
        if st.kind == ST_LET {
            if st.list_len != 1 {
                format(err, "emit-gpu: multi-binding let not supported in ", fname);
                return false;
            }
            let vname = sym_str(pool.arena, pool.syms[st.list_off]);
            var vty: const u8[:] = "float";
            if st.ty != NO_ID {
                let gt, ok = glsl_scalar_type(pool, st.ty);
                if !ok {
                    format(err, "emit-gpu: unsupported local variable type in ", fname);
                    return false;
                }
                vty = gt;
            } else if st.a != NO_ID && st.a < pool.exprs.len && pool.exprs[st.a].kind == EX_BOOL {
                vty = "bool";
            }
            format(out, "    ", vty, " ", vname, " = ");
            if !emit_glsl_expr(pool, st.a, out, err) { return false; }
            format(out, ";\n");
        } else if st.kind == ST_RETURN {
            if st.list_len != 1 {
                format(err, "emit-gpu: multi-return not supported in ", fname);
                return false;
            }
            format(out, "    return ");
            if !emit_glsl_expr(pool, pool.expr_ids[st.list_off], out, err) { return false; }
            format(out, ";\n");
        } else {
            format(err, "emit-gpu: unsupported stmt kind ", st.kind, " in ", fname);
            return false;
        }
    }
    if body.c != NO_ID {
        format(out, "    return ");
        if !emit_glsl_expr(pool, body.c, out, err) { return false; }
        format(out, ";\n");
    }
    format(out, "}\n\n");
    return true;
}

fn emit_gpu_package(
    raw_pkg: const u8[:],
    out_path: const u8[:],
    report: u8[>..]&,
    err: u8[>..]&,
) -> bool {
    var pkg_dir: u8[>..] = [];
    if !resolve_abs_dir(raw_pkg, pkg_dir, err) { return false; }
    var m = ProjectManifest {};
    if !load_manifest_file(pkg_dir, m, err) { return false; }

    var pool = AstPool {};
    var parse_err: u8[>..] = [];
    for i in 0..m.sources.len {
        let rel = sym_str(m.arena, m.sources[i]);
        var abs_p: u8[>..] = [];
        join_norm_path(pkg_dir, rel, abs_p);
        var src: u8[>..] = [];
        if !read_file(abs_p, src) {
            format(err, "emit-gpu: could not read ", abs_p);
            return false;
        }
        if parse_goose(src, abs_p, rel, pool, parse_err) < 0 {
            format(err, "emit-gpu: parse failed: ", parse_err);
            return false;
        }
    }

    var glsl: u8[>..] = [];
    format(glsl, "// AUTO-GENERATED by `goose-antt emit-gpu` from Goose contracted kernels.\n");
    format(glsl, "// Package: ", sym_str(m.arena, m.name), " (verify with `goose-antt verify <pkg> --core`)\n\n");

    var emitted: i64 = 0;
    var skipped: i64 = 0;
    var emitted_ids: i64[>..] = [];
    for ci in 0..m.contracts.len {
        let c = m.contracts[ci];
        let fn_name = sym_str(m.arena, c.func);
        let file_rel = sym_str(m.arena, c.file);
        var ferr: u8[>..] = [];
        let fn_id, found = find_fn(pool, fn_name, file_rel, ferr);
        if !found {
            skipped += 1;
            continue;
        }
        var dup = false;
        for eid in emitted_ids {
            if eid == fn_id { dup = true; break; }
        }
        if dup { continue; }
        let fd = pool.fns[fn_id];
        if !is_glsl_eligible_fn(pool, fd) {
            skipped += 1;
            continue;
        }
        if !emit_glsl_fn(pool, fd, glsl, err) { return false; }
        emitted_ids.push(fn_id);
        emitted += 1;
    }

    var final_out: u8[>..] = [];
    if out_path.len >= 6 && out_path[out_path.len - 6 .. out_path.len] == ".goose" {
        format(final_out, "// AUTO-GENERATED by `goose-antt emit-gpu` from AnTT-verified Goose kernels.\n");
        format(final_out, "let VERIFIED_GLSL = \"\"\"\n");
        format(final_out, glsl);
        format(final_out, "\"\"\";\n");
    } else {
        format(final_out, glsl);
    }

    if !write_file_atomic(out_path, final_out) {
        format(err, "emit-gpu: failed to write ", out_path);
        return false;
    }
    format(report, "emit-gpu: wrote ", emitted, " verified GLSL 450 kernel(s) (", skipped, " SIMD/non-scalar skipped) to ", out_path, "\n");
    return true;
}
