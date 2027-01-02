// AnTT-verified Goose-to-GLSL 450 GPU compiler (`goose-antt emit-gpu` & `compile-gpu`).
//
// Two modes:
//   1. `emit-gpu <pkg-dir> <out.glsl|.goose>`:
//      Lowers pure scalar contracted functions from a verified package's `*_core.goose`
//      files directly from the parsed Goose AST into GLSL 450 helper functions.
//   2. `compile-gpu <kernels.goose> <out_shaders.goose> [verified-pkg]`:
//      Compiles idiomatic Goose GPU compute kernels (using `par for`, `const T[:]` /
//      `T[:]` slice bindings, `Vec4`, `gpu_lang` workgroup intrinsics, and shared
//      arrays) + optional AnTT-verified helper functions into a Goose module of
//      `let SHADER_<NAME> = embed_shader("comp", """...""");` Vulkan SPIR-V shaders.

import std;
import os;
import strbuf;
import gpu_check;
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
    if name == "Vec4" { return "vec4", true; }
    if name == "UVec4" { return "uvec4", true; }
    if name == "F16" { return "float16_t", true; }
    if name == "CoopMatA" { return "coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>", true; }
    if name == "CoopMatB" { return "coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>", true; }
    if name == "CoopMatC" { return "coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>", true; }
    if name == "CoopMat8A" { return "coopmat8_a", true; }
    if name == "CoopMat8C" { return "coopmat8_c", true; }
    return "", false;
}

fn is_glsl_eligible_fn(pool: const AstPool&, fd: const FnDecl&) -> bool {
    if fd.body_expr == NO_ID { return false; }
    if fd.rets_len != 1 { return false; }
    let _, rok = glsl_scalar_type(pool, pool.type_ids[fd.rets_off]);
    if !rok { return false; }
    for pi in 0..fd.params_len {
        let p = pool.params[fd.params_off + pi];
        let _, pok = glsl_scalar_type(pool, p.ty);
        if !pok { return false; }
    }
    return true;
}

fn is_gpu_kernel_fn(pool: const AstPool&, fd: const FnDecl&) -> bool {
    if fd.body_expr == NO_ID || fd.rets_len != 0 || fd.params_len == 0 { return false; }
    for pi in 0..fd.params_len {
        let p = pool.params[fd.params_off + pi];
        if p.ty == NO_ID || p.ty >= pool.types.len { return false; }
        let t = pool.types[p.ty];
        if t.kind != TY_SLICE { return false; }
        let _, ok = glsl_scalar_type(pool, t.inner);
        if !ok { return false; }
    }
    return true;
}

fn is_uint_name(uint_vars: const Sym[:], pool: const AstPool&, name: const u8[:]) -> bool {
    for s in uint_vars {
        if sym_str(pool.arena, s) == name { return true; }
    }
    return false;
}

fn is_vec4_name(vec4_vars: const Sym[:], pool: const AstPool&, name: const u8[:]) -> bool {
    for s in vec4_vars {
        if sym_str(pool.arena, s) == name { return true; }
    }
    return false;
}

recursive fn expr_is_uint(pool: const AstPool&, eid: i64, uint_vars: const Sym[:]) -> bool {
    if eid == NO_ID || eid >= pool.exprs.len { return false; }
    let e = pool.exprs[eid];
    if e.kind == EX_IDENT {
        return is_uint_name(uint_vars, pool, sym_str(pool.arena, e.sym));
    }
    if e.kind == EX_FIELD {
        return sym_str(pool.arena, e.sym) == "len";
    }
    if e.kind == EX_INDEX {
        return expr_is_uint(pool, e.a, uint_vars);
    }
    if e.kind == EX_CAST {
        let gt, ok = glsl_scalar_type(pool, e.b);
        return ok && gt == "uint";
    }
    if e.kind == EX_CALL && e.a != NO_ID && pool.exprs[e.a].kind == EX_IDENT {
        let cname = sym_str(pool.arena, pool.exprs[e.a].sym);
        return cname == "gpu_wg_x" || cname == "gpu_wg_y" || cname == "gpu_wg_z"
            || cname == "gpu_lx" || cname == "gpu_ly" || cname == "gpu_gid_x" || cname == "gpu_gid_y"
            || cname == "gpu_e2m1x2" || cname == "gpu_hfma2" || cname == "gpu_hmul2" || cname == "gpu_prmt" || cname == "gpu_pack_f16" || cname == "gpu_pack_bf16"
            || cname == "gpu_f32x2_to_e2m1x2" || cname == "gpu_f32_to_ue4m3"
            || cname == "gpu_sys_load_acq" || cname == "gpu_atomic_add_u32";
    }
    if e.kind == EX_BINARY {
        let op = sym_str(pool.arena, e.sym);
        if op == "==" || op == "!=" || op == "<" || op == "<=" || op == ">" || op == ">=" || op == "&&" || op == "||" {
            return false;
        }
        return expr_is_uint(pool, e.a, uint_vars) || expr_is_uint(pool, e.b, uint_vars);
    }
    if e.kind == EX_IF {
        let then_e = pool.exprs[e.b];
        let tv = if then_e.kind == EX_BLOCK && then_e.b == 0 && then_e.c != NO_ID { then_e.c } else { e.b };
        return expr_is_uint(pool, tv, uint_vars);
    }
    return false;
}

recursive fn expr_is_int(pool: const AstPool&, eid: i64, int_vars: const Sym[:]) -> bool {
    if eid == NO_ID || eid >= pool.exprs.len { return false; }
    let e = pool.exprs[eid];
    if e.kind == EX_INT { return true; }
    if e.kind == EX_IDENT {
        return is_uint_name(int_vars, pool, sym_str(pool.arena, e.sym));
    }
    if e.kind == EX_INDEX {
        return expr_is_int(pool, e.a, int_vars);
    }
    if e.kind == EX_CAST {
        let gt, ok = glsl_scalar_type(pool, e.b);
        return ok && gt == "int";
    }
    if e.kind == EX_CALL && e.a != NO_ID && pool.exprs[e.a].kind == EX_IDENT {
        return sym_str(pool.arena, pool.exprs[e.a].sym) == "gpu_dp4a";
    }
    if e.kind == EX_UNARY {
        return expr_is_int(pool, e.a, int_vars);
    }
    if e.kind == EX_BINARY {
        let op = sym_str(pool.arena, e.sym);
        if op == "==" || op == "!=" || op == "<" || op == "<=" || op == ">" || op == ">=" || op == "&&" || op == "||" {
            return false;
        }
        return expr_is_int(pool, e.a, int_vars) && expr_is_int(pool, e.b, int_vars);
    }
    if e.kind == EX_IF {
        let then_e = pool.exprs[e.b];
        let tv = if then_e.kind == EX_BLOCK && then_e.b == 0 && then_e.c != NO_ID { then_e.c } else { e.b };
        return expr_is_int(pool, tv, int_vars);
    }
    return false;
}

recursive fn expr_is_vec4(pool: const AstPool&, eid: i64, vec4_vars: const Sym[:]) -> bool {
    if eid == NO_ID || eid >= pool.exprs.len { return false; }
    let e = pool.exprs[eid];
    if e.kind == EX_IDENT {
        return is_vec4_name(vec4_vars, pool, sym_str(pool.arena, e.sym));
    }
    if e.kind == EX_INDEX {
        return expr_is_vec4(pool, e.a, vec4_vars);
    }
    if e.kind == EX_CALL && e.a != NO_ID && pool.exprs[e.a].kind == EX_IDENT {
        let cname = sym_str(pool.arena, pool.exprs[e.a].sym);
        return cname == "vec4" || cname == "vec4_splat" || cname == "vec4_add" || cname == "vec4_sub"
            || cname == "vec4_mul" || cname == "vec4_div" || cname == "vec4_scale" || cname == "vec4_fma"
            || cname == "vec4_abs" || cname == "vec4_sqrt" || cname == "gelu4" || cname == "gelu_bwd4";
    }
    return false;
}

recursive fn emit_glsl_expr(
    pool: const AstPool&,
    eid: i64,
    want_uint: bool,
    uint_vars: const Sym[:],
    out: u8[>..]&,
    err: u8[>..]&,
) -> bool {
    if eid == NO_ID || eid >= pool.exprs.len {
        format(err, "emit-gpu: invalid expr id");
        return false;
    }
    let e = pool.exprs[eid];
    if e.kind == EX_INT {
        if want_uint && e.int_val >= 0 {
            format(out, e.int_val, "u");
        } else {
            format(out, e.int_val);
        }
        return true;
    }
    if e.kind == EX_FLOAT {
        let fs = sym_str(pool.arena, e.sym);
        format(out, fs);
        if fs.len > 0 {
            let last = fs[fs.len - 1];
            if last != 102 && last != 70 { format(out, "f"); }
        }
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
    if e.kind == EX_FIELD {
        let fname = sym_str(pool.arena, e.sym);
        if fname == "len" {
            format(out, "uint(");
            if !emit_glsl_expr(pool, e.a, false, uint_vars, out, err) { return false; }
            format(out, ".length())");
            return true;
        }
        if !emit_glsl_expr(pool, e.a, false, uint_vars, out, err) { return false; }
        format(out, ".", fname);
        return true;
    }
    if e.kind == EX_INDEX {
        if !emit_glsl_expr(pool, e.a, false, uint_vars, out, err) { return false; }
        format(out, "[");
        if !emit_glsl_expr(pool, e.b, true, uint_vars, out, err) { return false; }
        format(out, "]");
        return true;
    }
    if e.kind == EX_UNARY {
        format(out, "(", sym_str(pool.arena, e.sym));
        if !emit_glsl_expr(pool, e.a, want_uint, uint_vars, out, err) { return false; }
        format(out, ")");
        return true;
    }
    if e.kind == EX_BINARY {
        let op = sym_str(pool.arena, e.sym);
        let side_u = want_uint || expr_is_uint(pool, e.a, uint_vars) || expr_is_uint(pool, e.b, uint_vars);
        format(out, "(");
        if !emit_glsl_expr(pool, e.a, side_u, uint_vars, out, err) { return false; }
        format(out, " ", op, " ");
        if !emit_glsl_expr(pool, e.b, side_u, uint_vars, out, err) { return false; }
        format(out, ")");
        return true;
    }
    if e.kind == EX_CAST {
        let gt, ok = glsl_scalar_type(pool, e.b);
        if !ok {
            format(err, "emit-gpu: unsupported cast target at line ", e.line);
            return false;
        }
        format(out, gt, "(");
        if !emit_glsl_expr(pool, e.a, gt == "uint", uint_vars, out, err) { return false; }
        format(out, ")");
        return true;
    }
    if e.kind == EX_CALL {
        if e.a == NO_ID || pool.exprs[e.a].kind != EX_IDENT {
            format(err, "emit-gpu: unsupported non-identifier callee at line ", e.line);
            return false;
        }
        let cname = sym_str(pool.arena, pool.exprs[e.a].sym);
        // Zero-arg GPU thread/workgroup intrinsics
        if cname == "gpu_wg_x" && e.list_len == 0 { format(out, "gl_WorkGroupID.x"); return true; }
        if cname == "gpu_wg_y" && e.list_len == 0 { format(out, "gl_WorkGroupID.y"); return true; }
        if cname == "gpu_wg_z" && e.list_len == 0 { format(out, "gl_WorkGroupID.z"); return true; }
        if cname == "gpu_lx" && e.list_len == 0 { format(out, "gl_LocalInvocationID.x"); return true; }
        if cname == "gpu_ly" && e.list_len == 0 { format(out, "gl_LocalInvocationID.y"); return true; }
        if cname == "gpu_gid_x" && e.list_len == 0 { format(out, "gl_GlobalInvocationID.x"); return true; }
        if cname == "gpu_gid_y" && e.list_len == 0 { format(out, "gl_GlobalInvocationID.y"); return true; }
        // Vec4 operators
        if (cname == "vec4_add" || cname == "vec4_sub" || cname == "vec4_mul" || cname == "vec4_div" || cname == "vec4_scale") && e.list_len == 2 {
            let op = if cname == "vec4_add" { " + " }
                else if cname == "vec4_sub" { " - " }
                else if cname == "vec4_div" { " / " }
                else { " * " };
            format(out, "(");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off], false, uint_vars, out, err) { return false; }
            format(out, op);
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + 1], false, uint_vars, out, err) { return false; }
            format(out, ")");
            return true;
        }
        if cname == "vec4_fma" && e.list_len == 3 {
            format(out, "(");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + 2], false, uint_vars, out, err) { return false; }
            format(out, " + (");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off], false, uint_vars, out, err) { return false; }
            format(out, " * ");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + 1], false, uint_vars, out, err) { return false; }
            format(out, "))");
            return true;
        }
        if cname == "vec4_splat" && e.list_len == 1 {
            format(out, "vec4(");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off], false, uint_vars, out, err) { return false; }
            format(out, ")");
            return true;
        }
        if cname == "vec4_dot" && e.list_len == 2 {
            format(out, "dot(");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off], false, uint_vars, out, err) { return false; }
            format(out, ", ");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + 1], false, uint_vars, out, err) { return false; }
            format(out, ")");
            return true;
        }
        if (cname == "vec4_abs" || cname == "gpu_abs") && e.list_len == 1 {
            format(out, "abs(");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off], false, uint_vars, out, err) { return false; }
            format(out, ")");
            return true;
        }
        if (cname == "vec4_sqrt" || cname == "gpu_sqrt") && e.list_len == 1 {
            format(out, "sqrt(");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off], false, uint_vars, out, err) { return false; }
            format(out, ")");
            return true;
        }
        if cname == "gpu_rsqrt" && e.list_len == 1 {
            format(out, "inversesqrt(");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off], false, uint_vars, out, err) { return false; }
            format(out, ")");
            return true;
        }
        if cname == "gpu_exp" && e.list_len == 1 {
            format(out, "exp(");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off], false, uint_vars, out, err) { return false; }
            format(out, ")");
            return true;
        }
        if cname == "gpu_exp2" && e.list_len == 1 {
            format(out, "exp2(");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off], false, uint_vars, out, err) { return false; }
            format(out, ")");
            return true;
        }
        if cname == "gpu_log" && e.list_len == 1 {
            format(out, "log(");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off], false, uint_vars, out, err) { return false; }
            format(out, ")");
            return true;
        }
        if (cname == "gpu_pow" || cname == "gpu_max" || cname == "gpu_min") && e.list_len == 2 {
            let fn_g = if cname == "gpu_pow" { "pow(" } else if cname == "gpu_max" { "max(" } else { "min(" };
            format(out, fn_g);
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off], false, uint_vars, out, err) { return false; }
            format(out, ", ");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + 1], false, uint_vars, out, err) { return false; }
            format(out, ")");
            return true;
        }
        if (cname == "mul_add" || cname == "fma") && e.list_len == 3 {
            format(out, "((");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off], false, uint_vars, out, err) { return false; }
            format(out, " * ");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + 1], false, uint_vars, out, err) { return false; }
            format(out, ") + ");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + 2], false, uint_vars, out, err) { return false; }
            format(out, ")");
            return true;
        }
        if cname == "f16_from_f32" && e.list_len == 1 {
            format(out, "float16_t(");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off], false, uint_vars, out, err) { return false; }
            format(out, ")");
            return true;
        }
        if cname == "f16_to_f32" && e.list_len == 1 {
            format(out, "float(");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off], false, uint_vars, out, err) { return false; }
            format(out, ")");
            return true;
        }
        if cname == "gpu_subgroup_add" && e.list_len == 1 {
            format(out, "subgroupAdd(");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off], false, uint_vars, out, err) { return false; }
            format(out, ")");
            return true;
        }
        if cname == "gpu_subgroup_max" && e.list_len == 1 {
            format(out, "subgroupMax(");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off], false, uint_vars, out, err) { return false; }
            format(out, ")");
            return true;
        }
        if cname == "gpu_dp4a" && e.list_len == 2 {
            format(out, "dotPacked4x8EXT(int(");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off], true, uint_vars, out, err) { return false; }
            format(out, "), int(");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + 1], true, uint_vars, out, err) { return false; }
            format(out, "))");
            return true;
        }
        if cname == "gpu_unpack_f16_lo" && e.list_len == 1 {
            format(out, "unpackHalf2x16(");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off], true, uint_vars, out, err) { return false; }
            format(out, ").x");
            return true;
        }
        if cname == "gpu_unpack_f16_hi" && e.list_len == 1 {
            format(out, "unpackHalf2x16(");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off], true, uint_vars, out, err) { return false; }
            format(out, ").y");
            return true;
        }
        if cname == "gpu_pack_f16" && e.list_len == 2 {
            format(out, "packHalf2x16(vec2(");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off], false, uint_vars, out, err) { return false; }
            format(out, ", ");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + 1], false, uint_vars, out, err) { return false; }
            format(out, "))");
            return true;
        }
        if cname == "gpu_pack_bf16" && e.list_len == 2 {
            format(out, "goose_pack_bf16(");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off], false, uint_vars, out, err) { return false; }
            format(out, ", ");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + 1], false, uint_vars, out, err) { return false; }
            format(out, ")");
            return true;
        }
        if cname == "gpu_unpack_bf16_lo" && e.list_len == 1 {
            format(out, "uintBitsToFloat((");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off], true, uint_vars, out, err) { return false; }
            format(out, ") << 16u)");
            return true;
        }
        if cname == "gpu_unpack_bf16_hi" && e.list_len == 1 {
            format(out, "uintBitsToFloat((");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off], true, uint_vars, out, err) { return false; }
            format(out, ") & 0xFFFF0000u)");
            return true;
        }
        if cname == "gpu_u32_to_f32" && e.list_len == 1 {
            format(out, "uintBitsToFloat(");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off], true, uint_vars, out, err) { return false; }
            format(out, ")");
            return true;
        }
        if cname == "gpu_f32_to_u32" && e.list_len == 1 {
            format(out, "floatBitsToUint(");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off], false, uint_vars, out, err) { return false; }
            format(out, ")");
            return true;
        }
        if cname == "gpu_e2m1x2" && e.list_len == 1 {
            format(out, "goose_e2m1x2(");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off], true, uint_vars, out, err) { return false; }
            format(out, ")");
            return true;
        }
        if cname == "gpu_f32x2_to_e2m1x2" && e.list_len == 2 {
            format(out, "goose_f32x2_to_e2m1x2(");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off], false, uint_vars, out, err) { return false; }
            format(out, ", ");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + 1], false, uint_vars, out, err) { return false; }
            format(out, ")");
            return true;
        }
        if cname == "gpu_f32_to_ue4m3" && e.list_len == 1 {
            format(out, "goose_f32_to_ue4m3(");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off], false, uint_vars, out, err) { return false; }
            format(out, ")");
            return true;
        }
        if cname == "gpu_ue4m3_to_f32" && e.list_len == 1 {
            format(out, "goose_ue4m3_to_f32(");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off], true, uint_vars, out, err) { return false; }
            format(out, ")");
            return true;
        }
        if cname == "gpu_mma_nvfp4_16x8x64" && e.list_len == 12 {
            format(out, "goose_mma_nvfp4_16x8x64(");
            for mi in 0..12 {
                if mi > 0 { format(out, ", "); }
                if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + mi], mi >= 4, uint_vars, out, err) { return false; }
            }
            format(out, ")");
            return true;
        }
        if cname == "gpu_mma_i8_16x8x32" && e.list_len == 10 {
            format(out, "goose_mma_i8_16x8x32(");
            for mi in 0..10 {
                if mi > 0 { format(out, ", "); }
                if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + mi], mi >= 4, uint_vars, out, err) { return false; }
            }
            format(out, ")");
            return true;
        }
        if cname == "gpu_mma_u8s8_16x8x32" && e.list_len == 10 {
            format(out, "goose_mma_u8s8_16x8x32(");
            for mi in 0..10 {
                if mi > 0 { format(out, ", "); }
                if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + mi], mi >= 4, uint_vars, out, err) { return false; }
            }
            format(out, ")");
            return true;
        }
        if cname == "gpu_mma_f16_16x8x16" && e.list_len == 10 {
            format(out, "goose_mma_f16_16x8x16(");
            for mi in 0..10 {
                if mi > 0 { format(out, ", "); }
                if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + mi], mi >= 4, uint_vars, out, err) { return false; }
            }
            format(out, ")");
            return true;
        }
        if cname == "gpu_mma_f16_16x8x16_f16" && e.list_len == 8 {
            format(out, "goose_mma_f16_16x8x16_f16(");
            for mi in 0..8 {
                if mi > 0 { format(out, ", "); }
                if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + mi], true, uint_vars, out, err) { return false; }
            }
            format(out, ")");
            return true;
        }
        if cname == "gpu_ldmatrix_x4" && e.list_len == 6 {
            format(out, "goose_ldmatrix_x4(");
            for mi in 0..6 {
                if mi > 0 { format(out, ", "); }
                if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + mi], mi != 4, uint_vars, out, err) { return false; }
            }
            format(out, ")");
            return true;
        }
        if cname == "gpu_ldmatrix_x2" && e.list_len == 4 {
            format(out, "goose_ldmatrix_x2(");
            for mi in 0..4 {
                if mi > 0 { format(out, ", "); }
                if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + mi], mi != 2, uint_vars, out, err) { return false; }
            }
            format(out, ")");
            return true;
        }
        if cname == "gpu_cp_async16" && e.list_len == 4 {
            format(out, "goose_cp_async16(");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off], false, uint_vars, out, err) { return false; }
            format(out, ", ");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + 1], true, uint_vars, out, err) { return false; }
            format(out, ", ");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + 2], false, uint_vars, out, err) { return false; }
            format(out, ", ");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + 3], true, uint_vars, out, err) { return false; }
            format(out, ")");
            return true;
        }
        if cname == "gpu_cp_async16_z" && e.list_len == 5 {
            format(out, "goose_cp_async16_z(");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off], false, uint_vars, out, err) { return false; }
            format(out, ", ");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + 1], true, uint_vars, out, err) { return false; }
            format(out, ", ");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + 2], false, uint_vars, out, err) { return false; }
            format(out, ", ");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + 3], true, uint_vars, out, err) { return false; }
            format(out, ", ");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + 4], true, uint_vars, out, err) { return false; }
            format(out, ")");
            return true;
        }
        if cname == "gpu_cp_async_commit" && e.list_len == 0 { format(out, "goose_cp_async_commit()"); return true; }
        if cname == "gpu_cp_async_wait0" && e.list_len == 0 { format(out, "goose_cp_async_wait0()"); return true; }
        if cname == "gpu_cp_async_wait1" && e.list_len == 0 { format(out, "goose_cp_async_wait1()"); return true; }
        if cname == "gpu_ldcs_uvec4" && e.list_len == 2 {
            format(out, "goose_ldcs_uvec4(");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off], false, uint_vars, out, err) { return false; }
            format(out, ", ");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + 1], true, uint_vars, out, err) { return false; }
            format(out, ")");
            return true;
        }
        if cname == "gpu_ldcs_vec4" && e.list_len == 2 {
            format(out, "goose_ldcs_vec4(");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off], false, uint_vars, out, err) { return false; }
            format(out, ", ");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + 1], true, uint_vars, out, err) { return false; }
            format(out, ")");
            return true;
        }
        if cname == "gpu_stcs_uvec4" && e.list_len == 3 {
            format(out, "goose_stcs_uvec4(");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off], false, uint_vars, out, err) { return false; }
            format(out, ", ");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + 1], true, uint_vars, out, err) { return false; }
            format(out, ", ");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + 2], false, uint_vars, out, err) { return false; }
            format(out, ")");
            return true;
        }
        if cname == "gpu_exp2" && e.list_len == 1 {
            format(out, "exp2f(");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off], false, uint_vars, out, err) { return false; }
            format(out, ")");
            return true;
        }
        if cname == "gpu_hmul2" && e.list_len == 2 {
            format(out, "goose_hmul2(");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off], true, uint_vars, out, err) { return false; }
            format(out, ", ");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + 1], true, uint_vars, out, err) { return false; }
            format(out, ")");
            return true;
        }
        if cname == "gpu_prmt" && e.list_len == 3 {
            format(out, "__byte_perm(");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off], true, uint_vars, out, err) { return false; }
            format(out, ", ");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + 1], true, uint_vars, out, err) { return false; }
            format(out, ", ");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + 2], true, uint_vars, out, err) { return false; }
            format(out, ")");
            return true;
        }
        if cname == "gpu_pack_u8x4_f32" && e.list_len == 5 {
            format(out, "goose_pack_u8x4_f32(");
            for pi in 0..5 {
                if pi > 0 { format(out, ", "); }
                if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + pi], false, uint_vars, out, err) { return false; }
            }
            format(out, ")");
            return true;
        }
        if cname == "gpu_sys_store_rel" && e.list_len == 3 {
            format(out, "goose_sys_store_rel(");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off], false, uint_vars, out, err) { return false; }
            format(out, ", ");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + 1], true, uint_vars, out, err) { return false; }
            format(out, ", ");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + 2], true, uint_vars, out, err) { return false; }
            format(out, ")");
            return true;
        }
        if cname == "gpu_sys_load_acq" && e.list_len == 2 {
            format(out, "goose_sys_load_acq(");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off], false, uint_vars, out, err) { return false; }
            format(out, ", ");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + 1], true, uint_vars, out, err) { return false; }
            format(out, ")");
            return true;
        }
        if cname == "gpu_sys_wait_eq" && e.list_len == 3 {
            format(out, "goose_sys_wait_eq(");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off], false, uint_vars, out, err) { return false; }
            format(out, ", ");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + 1], true, uint_vars, out, err) { return false; }
            format(out, ", ");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + 2], true, uint_vars, out, err) { return false; }
            format(out, ")");
            return true;
        }
        if cname == "gpu_atomic_add_u32" && e.list_len == 3 {
            format(out, "goose_atomic_add_u32(");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off], false, uint_vars, out, err) { return false; }
            format(out, ", ");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + 1], true, uint_vars, out, err) { return false; }
            format(out, ", ");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + 2], true, uint_vars, out, err) { return false; }
            format(out, ")");
            return true;
        }
        if cname == "gpu_atomic_add_f32" && e.list_len == 3 {
            format(out, "goose_atomic_add_f32(");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off], false, uint_vars, out, err) { return false; }
            format(out, ", ");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + 1], true, uint_vars, out, err) { return false; }
            format(out, ", ");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + 2], false, uint_vars, out, err) { return false; }
            format(out, ")");
            return true;
        }
        if cname == "gpu_red_add_v4_f32" && e.list_len == 6 {
            format(out, "goose_red_add_v4_f32(");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off], false, uint_vars, out, err) { return false; }
            format(out, ", ");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + 1], true, uint_vars, out, err) { return false; }
            format(out, ", ");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + 2], false, uint_vars, out, err) { return false; }
            format(out, ", ");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + 3], false, uint_vars, out, err) { return false; }
            format(out, ", ");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + 4], false, uint_vars, out, err) { return false; }
            format(out, ", ");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + 5], false, uint_vars, out, err) { return false; }
            format(out, ")");
            return true;
        }
        if cname == "gpu_red_add_v2_f32" && e.list_len == 4 {
            format(out, "goose_red_add_v2_f32(");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off], false, uint_vars, out, err) { return false; }
            format(out, ", ");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + 1], true, uint_vars, out, err) { return false; }
            format(out, ", ");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + 2], false, uint_vars, out, err) { return false; }
            format(out, ", ");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + 3], false, uint_vars, out, err) { return false; }
            format(out, ")");
            return true;
        }
        if cname == "gpu_shfl_xor" && e.list_len == 2 {
            format(out, "goose_shfl_xor(");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off], false, uint_vars, out, err) { return false; }
            format(out, ", ");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + 1], true, uint_vars, out, err) { return false; }
            format(out, ")");
            return true;
        }
        if cname == "gpu_shfl_idx" && e.list_len == 2 {
            format(out, "goose_shfl_idx(");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off], false, uint_vars, out, err) { return false; }
            format(out, ", ");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + 1], true, uint_vars, out, err) { return false; }
            format(out, ")");
            return true;
        }
        if cname == "gpu_pdl_wait" && e.list_len == 0 {
            format(out, "goose_pdl_wait()");
            return true;
        }
        if cname == "gpu_pdl_trigger" && e.list_len == 0 {
            format(out, "goose_pdl_trigger()");
            return true;
        }
        if cname == "gpu_hfma2" && e.list_len == 3 {
            format(out, "goose_hfma2(");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off], true, uint_vars, out, err) { return false; }
            format(out, ", ");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + 1], true, uint_vars, out, err) { return false; }
            format(out, ", ");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + 2], true, uint_vars, out, err) { return false; }
            format(out, ")");
            return true;
        }
        if cname == "gpu_h2sum" && e.list_len == 1 {
            format(out, "goose_h2sum(");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off], true, uint_vars, out, err) { return false; }
            format(out, ")");
            return true;
        }
        if cname == "coop_init_a" && e.list_len == 0 {
            format(out, "coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>(float16_t(0.0))");
            return true;
        }
        if cname == "coop_init_b" && e.list_len == 0 {
            format(out, "coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>(float16_t(0.0))");
            return true;
        }
        if cname == "coop_zero_c" && e.list_len == 0 {
            format(out, "coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0)");
            return true;
        }
        if cname == "coop8_init_a" && e.list_len == 0 {
            format(out, "coopmat8_a(float16_t(0.0))");
            return true;
        }
        if cname == "coop8_zero_c" && e.list_len == 0 {
            format(out, "coopmat8_c(0.0)");
            return true;
        }
        if cname == "coop_mma" && e.list_len == 3 {
            format(out, "coopMatMulAdd(");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off], false, uint_vars, out, err) { return false; }
            format(out, ", ");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + 1], false, uint_vars, out, err) { return false; }
            format(out, ", ");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + 2], false, uint_vars, out, err) { return false; }
            format(out, ")");
            return true;
        }
        if (cname == "coop_load_a_row" || cname == "coop_load_b_row" || cname == "coop_load_b_col" || cname == "coop_load_c_row") && e.list_len == 4 {
            let layout_s = if cname == "coop_load_b_col" {
                "gl_CooperativeMatrixLayoutColumnMajor"
            } else {
                "gl_CooperativeMatrixLayoutRowMajor"
            };
            format(out, "coopMatLoad(");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off], false, uint_vars, out, err) { return false; }
            format(out, ", ");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + 1], false, uint_vars, out, err) { return false; }
            format(out, ", ");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + 2], true, uint_vars, out, err) { return false; }
            format(out, ", ");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + 3], true, uint_vars, out, err) { return false; }
            format(out, ", ", layout_s, ")");
            return true;
        }
        if cname == "coop_store_c_row" && e.list_len == 4 {
            format(out, "coopMatStore(");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off], false, uint_vars, out, err) { return false; }
            format(out, ", ");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + 1], false, uint_vars, out, err) { return false; }
            format(out, ", ");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + 2], true, uint_vars, out, err) { return false; }
            format(out, ", ");
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + 3], true, uint_vars, out, err) { return false; }
            format(out, ", gl_CooperativeMatrixLayoutRowMajor)");
            return true;
        }
        format(out, cname, "(");
        for i in 0..e.list_len {
            if i > 0 { format(out, ", "); }
            if !emit_glsl_expr(pool, pool.expr_ids[e.list_off + i], false, uint_vars, out, err) { return false; }
        }
        format(out, ")");
        return true;
    }
    if e.kind == EX_IF {
        if e.b == NO_ID || e.b >= pool.exprs.len || e.c == NO_ID || e.c >= pool.exprs.len {
            format(err, "emit-gpu: if expression missing valid then/else branch at line ", e.line);
            return false;
        }
        let then_e = pool.exprs[e.b];
        let then_val = if then_e.kind == EX_BLOCK && then_e.b == 0 && then_e.c != NO_ID { then_e.c } else { e.b };
        let else_e = pool.exprs[e.c];
        let else_val = if else_e.kind == EX_BLOCK && else_e.b == 0 && else_e.c != NO_ID { else_e.c } else { e.c };
        format(out, "((");
        if !emit_glsl_expr(pool, e.a, false, uint_vars, out, err) { return false; }
        format(out, ") ? (");
        if !emit_glsl_expr(pool, then_val, want_uint, uint_vars, out, err) { return false; }
        format(out, ") : (");
        if !emit_glsl_expr(pool, else_val, want_uint, uint_vars, out, err) { return false; }
        format(out, "))");
        return true;
    }
    format(err, "emit-gpu: unsupported expr kind ", e.kind, " at line ", e.line);
    return false;
}

fn emit_indent(out: u8[>..]&, depth: i64) {
    for _ in 0..depth { format(out, "    "); }
}

recursive fn emit_glsl_if_stmt(
    pool: const AstPool&,
    if_eid: i64,
    depth: i64,
    is_kernel: bool,
    emit_return: bool,
    ret_is_uint: bool,
    fname: const u8[:],
    uint_vars: Sym[>..]&,
    int_vars: Sym[>..]&,
    vec4_vars: Sym[>..]&,
    out: u8[>..]&,
    err: u8[>..]&,
) -> bool {
    let ex = pool.exprs[if_eid];
    if ex.kind != EX_IF || ex.b == NO_ID || ex.b >= pool.exprs.len {
        format(err, "emit-gpu: invalid if statement in ", fname, " at line ", ex.line);
        return false;
    }
    format(out, "if (");
    if !emit_glsl_expr(pool, ex.a, false, uint_vars, out, err) { return false; }
    format(out, ") {\n");
    if !emit_glsl_block_stmts(pool, ex.b, depth + 1, is_kernel, emit_return, ret_is_uint, fname, uint_vars, int_vars, vec4_vars, out, err) { return false; }
    emit_indent(out, depth);
    if ex.c != NO_ID && ex.c < pool.exprs.len {
        let else_e = pool.exprs[ex.c];
        if else_e.kind == EX_BLOCK {
            format(out, "} else {\n");
            if !emit_glsl_block_stmts(pool, ex.c, depth + 1, is_kernel, emit_return, ret_is_uint, fname, uint_vars, int_vars, vec4_vars, out, err) { return false; }
            emit_indent(out, depth);
            format(out, "}\n");
        } else if else_e.kind == EX_IF {
            format(out, "} else ");
            return emit_glsl_if_stmt(pool, ex.c, depth, is_kernel, emit_return, ret_is_uint, fname, uint_vars, int_vars, vec4_vars, out, err);
        } else {
            format(out, "} else {\n");
            emit_indent(out, depth + 1);
            if emit_return { format(out, "return "); }
            if !emit_glsl_expr(pool, ex.c, emit_return && ret_is_uint, uint_vars, out, err) { return false; }
            format(out, ";\n");
            emit_indent(out, depth);
            format(out, "}\n");
        }
    } else {
        format(out, "}\n");
    }
    return true;
}

recursive fn emit_glsl_block_stmts(
    pool: const AstPool&,
    block_eid: i64,
    depth: i64,
    is_kernel: bool,
    is_fn_root: bool,
    ret_is_uint: bool,
    fname: const u8[:],
    uint_vars: Sym[>..]&,
    int_vars: Sym[>..]&,
    vec4_vars: Sym[>..]&,
    out: u8[>..]&,
    err: u8[>..]&,
) -> bool {
    let body = pool.exprs[block_eid];
    if body.kind != EX_BLOCK {
        format(err, "emit-gpu: expected block in ", fname);
        return false;
    }
    let u_mark = uint_vars.len;
    let i_mark = int_vars.len;
    let v_mark = vec4_vars.len;
    var ok_all = true;
    for si in 0..body.b {
        if !ok_all { break; }
        let st = pool.stmts[pool.stmt_ids[body.a + si]];
        if st.kind == ST_LET {
            if st.list_len != 1 {
                format(err, "emit-gpu: multi-binding let not supported in ", fname);
                ok_all = false;
                break;
            }
            let vsym = pool.syms[st.list_off];
            let vname = sym_str(pool.arena, vsym);
            if vname == "_" {
                if st.a != NO_ID {
                    emit_indent(out, depth);
                    if !emit_glsl_expr(pool, st.a, false, uint_vars, out, err) { ok_all = false; break; }
                    format(out, ";\n");
                }
                continue;
            }
            // Skip top-level hoisted shared arrays inside kernel body
            if is_kernel && depth == 1 && st.ty != NO_ID && pool.types[st.ty].kind == TY_FIXED_ARR {
                if vname.len > 0 && vname[0] == 's' {
                    let elem_ty, eok = glsl_scalar_type(pool, pool.types[st.ty].inner);
                    if eok && elem_ty == "uint" { uint_vars.push(vsym); }
                    if eok && elem_ty == "int" { int_vars.push(vsym); }
                    if eok && elem_ty == "vec4" { vec4_vars.push(vsym); }
                    continue;
                }
            }
            // Private (per-invocation) array `var x: T[N] = [init; N]`: declare it, then fill every element
            if st.ty != NO_ID && pool.types[st.ty].kind == TY_FIXED_ARR {
                let arr_t = pool.types[st.ty];
                let ety, eok = glsl_scalar_type(pool, arr_t.inner);
                let fill = pool.exprs[if st.a == NO_ID { 0 } else { st.a }];
                if !eok || st.a == NO_ID || fill.kind != EX_ARRAY_LIT || fill.list_len != 1 || fill.c == NO_ID {
                    format(err, "emit-gpu: private array needs a scalar element type and a `[value; N]` initializer in ", fname, " at line ", st.line);
                    ok_all = false;
                    break;
                }
                if ety == "uint" { uint_vars.push(vsym); }
                if ety == "int" { int_vars.push(vsym); }
                if ety == "vec4" { vec4_vars.push(vsym); }
                emit_indent(out, depth);
                format(out, ety, " ", vname, "[", arr_t.length, "]; for (int i_ = 0; i_ < ", arr_t.length, "; i_++) { ", vname, "[i_] = ");
                if !emit_glsl_expr(pool, pool.expr_ids[fill.list_off], ety == "uint", uint_vars, out, err) { ok_all = false; break; }
                format(out, "; }\n");
                continue;
            }
            var vty: const u8[:] = "float";
            if st.ty != NO_ID {
                let gt, ok = glsl_scalar_type(pool, st.ty);
                if !ok {
                    format(err, "emit-gpu: unsupported local variable type in ", fname, " at line ", st.line);
                    ok_all = false;
                    break;
                }
                vty = gt;
            } else if st.a != NO_ID && st.a < pool.exprs.len {
                let init_e = pool.exprs[st.a];
                if init_e.kind == EX_BOOL { vty = "bool"; }
                else if expr_is_uint(pool, st.a, uint_vars) { vty = "uint"; }
                else if expr_is_int(pool, st.a, int_vars) { vty = "int"; }
                else if expr_is_vec4(pool, st.a, vec4_vars) { vty = "vec4"; }
            }
            if vty == "uint" { uint_vars.push(vsym); }
            if vty == "int" { int_vars.push(vsym); }
            if vty == "vec4" { vec4_vars.push(vsym); }
            emit_indent(out, depth);
            format(out, vty, " ", vname, " = ");
            if !emit_glsl_expr(pool, st.a, vty == "uint", uint_vars, out, err) { ok_all = false; break; }
            format(out, ";\n");
        } else if st.kind == ST_ASSIGN {
            let op = sym_str(pool.arena, st.sym);
            let lhs_u = expr_is_uint(pool, st.b, uint_vars);
            emit_indent(out, depth);
            if !emit_glsl_expr(pool, st.b, lhs_u, uint_vars, out, err) { ok_all = false; break; }
            format(out, " ", op, " ");
            if !emit_glsl_expr(pool, st.a, lhs_u, uint_vars, out, err) { ok_all = false; break; }
            format(out, ";\n");
        } else if st.kind == ST_RETURN {
            emit_indent(out, depth);
            if st.list_len == 0 {
                format(out, "return;\n");
            } else if st.list_len == 1 {
                format(out, "return ");
                if !emit_glsl_expr(pool, pool.expr_ids[st.list_off], ret_is_uint, uint_vars, out, err) { ok_all = false; break; }
                format(out, ";\n");
            } else {
                format(err, "emit-gpu: multi-return not supported in ", fname);
                ok_all = false;
                break;
            }
        } else if st.kind == ST_FOR {
            if st.a == NO_ID {
                format(err, "emit-gpu: non-range for-loop not supported in ", fname, " at line ", st.line);
                ok_all = false;
                break;
            }
            let vname = sym_str(pool.arena, st.sym);
            let loop_u_mark = uint_vars.len;
            if st.flag1 && is_kernel {
                // Idiomatic `par for idx in lo..hi { ... }` -> GPU global thread dispatch
                uint_vars.push(st.sym);
                emit_indent(out, depth);
                let start_e = pool.exprs[st.a];
                if start_e.kind == EX_INT && start_e.int_val == 0 {
                    format(out, "uint ", vname, " = gl_GlobalInvocationID.x;\n");
                } else {
                    format(out, "uint ", vname, " = (");
                    if !emit_glsl_expr(pool, st.a, true, uint_vars, out, err) {
                        uint_vars.resize(loop_u_mark, SYM_EMPTY);
                        ok_all = false;
                        break;
                    }
                    format(out, ") + gl_GlobalInvocationID.x;\n");
                }
                emit_indent(out, depth);
                let guard_cmp = if st.flag2 { " > " } else { " >= " };
                format(out, "if (", vname, guard_cmp);
                if !emit_glsl_expr(pool, st.b, true, uint_vars, out, err) {
                    uint_vars.resize(loop_u_mark, SYM_EMPTY);
                    ok_all = false;
                    break;
                }
                format(out, ") return;\n");
                if !emit_glsl_block_stmts(pool, st.c, depth, is_kernel, false, ret_is_uint, fname, uint_vars, int_vars, vec4_vars, out, err) {
                    uint_vars.resize(loop_u_mark, SYM_EMPTY);
                    ok_all = false;
                    break;
                }
                uint_vars.resize(loop_u_mark, SYM_EMPTY);
            } else {
                let cmp = if st.flag2 { " <= " } else { " < " };
                emit_indent(out, depth);
                if vname == "_" {
                    format(out, "for (uint _i", st.line, " = ");
                    if !emit_glsl_expr(pool, st.a, true, uint_vars, out, err) { ok_all = false; break; }
                    format(out, "; _i", st.line, cmp);
                    if !emit_glsl_expr(pool, st.b, true, uint_vars, out, err) { ok_all = false; break; }
                    format(out, "; _i", st.line, "++) {\n");
                } else {
                    uint_vars.push(st.sym);
                    format(out, "for (uint ", vname, " = ");
                    if !emit_glsl_expr(pool, st.a, true, uint_vars, out, err) {
                        uint_vars.resize(loop_u_mark, SYM_EMPTY);
                        ok_all = false;
                        break;
                    }
                    format(out, "; ", vname, cmp);
                    if !emit_glsl_expr(pool, st.b, true, uint_vars, out, err) {
                        uint_vars.resize(loop_u_mark, SYM_EMPTY);
                        ok_all = false;
                        break;
                    }
                    format(out, "; ", vname, "++) {\n");
                }
                if !emit_glsl_block_stmts(pool, st.c, depth + 1, is_kernel, false, ret_is_uint, fname, uint_vars, int_vars, vec4_vars, out, err) {
                    uint_vars.resize(loop_u_mark, SYM_EMPTY);
                    ok_all = false;
                    break;
                }
                uint_vars.resize(loop_u_mark, SYM_EMPTY);
                emit_indent(out, depth);
                format(out, "}\n");
            }
        } else if st.kind == ST_WHILE {
            emit_indent(out, depth);
            if st.a == NO_ID {
                format(out, "while (true) {\n");
            } else {
                format(out, "while (");
                if !emit_glsl_expr(pool, st.a, false, uint_vars, out, err) { ok_all = false; break; }
                format(out, ") {\n");
            }
            if !emit_glsl_block_stmts(pool, st.b, depth + 1, is_kernel, false, ret_is_uint, fname, uint_vars, int_vars, vec4_vars, out, err) { ok_all = false; break; }
            emit_indent(out, depth);
            format(out, "}\n");
        } else if st.kind == ST_CONTROL {
            emit_indent(out, depth);
            format(out, sym_str(pool.arena, st.sym), ";\n");
        } else if st.kind == ST_EXPR {
            let ex = pool.exprs[st.a];
            if ex.kind == EX_CALL && ex.a != NO_ID && pool.exprs[ex.a].kind == EX_IDENT {
                let cname = sym_str(pool.arena, pool.exprs[ex.a].sym);
                if cname == "gpu_workgroup" { continue; }
                if cname == "gpu_barrier" {
                    emit_indent(out, depth);
                    format(out, "barrier();\n");
                    continue;
                }
                if cname == "gpu_mem_barrier" {
                    emit_indent(out, depth);
                    format(out, "memoryBarrierBuffer(); barrier();\n");
                    continue;
                }
                if cname == "gpu_subgroup_barrier" {
                    emit_indent(out, depth);
                    format(out, "subgroupBarrier();\n");
                    continue;
                }
            }
            if ex.kind == EX_IF {
                emit_indent(out, depth);
                if !emit_glsl_if_stmt(pool, st.a, depth, is_kernel, false, ret_is_uint, fname, uint_vars, int_vars, vec4_vars, out, err) { ok_all = false; break; }
                continue;
            }
            emit_indent(out, depth);
            if !emit_glsl_expr(pool, st.a, false, uint_vars, out, err) { ok_all = false; break; }
            format(out, ";\n");
        } else {
            format(err, "emit-gpu: unsupported stmt kind ", st.kind, " in ", fname, " at line ", st.line);
            ok_all = false;
            break;
        }
    }
    if ok_all && body.c != NO_ID {
        let tail = pool.exprs[body.c];
        if !is_kernel && is_fn_root {
            if tail.kind == EX_IF {
                emit_indent(out, depth);
                if !emit_glsl_if_stmt(pool, body.c, depth, is_kernel, true, ret_is_uint, fname, uint_vars, int_vars, vec4_vars, out, err) { ok_all = false; }
            } else {
                emit_indent(out, depth);
                format(out, "return ");
                if !emit_glsl_expr(pool, body.c, ret_is_uint, uint_vars, out, err) { ok_all = false; }
                else { format(out, ";\n"); }
            }
        } else {
            if tail.kind == EX_IF {
                emit_indent(out, depth);
                if !emit_glsl_if_stmt(pool, body.c, depth, is_kernel, false, ret_is_uint, fname, uint_vars, int_vars, vec4_vars, out, err) { ok_all = false; }
            } else {
                emit_indent(out, depth);
                if !emit_glsl_expr(pool, body.c, false, uint_vars, out, err) { ok_all = false; }
                else { format(out, ";\n"); }
            }
        }
    }
    uint_vars.resize(u_mark, SYM_EMPTY);
    int_vars.resize(i_mark, SYM_EMPTY);
    vec4_vars.resize(v_mark, SYM_EMPTY);
    return ok_all;
}

fn emit_glsl_fn(pool: const AstPool&, fd: const FnDecl&, out: u8[>..]&, err: u8[>..]&) -> bool {
    let ret_ty, _ = glsl_scalar_type(pool, pool.type_ids[fd.rets_off]);
    let fname = sym_str(pool.arena, fd.name);
    var uint_vars: Sym[>..] = [];
    var int_vars: Sym[>..] = [];
    var vec4_vars: Sym[>..] = [];
    format(out, ret_ty, " ", fname, "(");
    for pi in 0..fd.params_len {
        if pi > 0 { format(out, ", "); }
        let p = pool.params[fd.params_off + pi];
        let pt, _ = glsl_scalar_type(pool, p.ty);
        if pt == "uint" { uint_vars.push(p.name); }
        if pt == "int" { int_vars.push(p.name); }
        if pt == "vec4" { vec4_vars.push(p.name); }
        format(out, pt, " ", sym_str(pool.arena, p.name));
    }
    format(out, ") {\n");

    let body = pool.exprs[fd.body_expr];
    if body.kind != EX_BLOCK {
        format(out, "    return ");
        if !emit_glsl_expr(pool, fd.body_expr, ret_ty == "uint", uint_vars, out, err) { return false; }
        format(out, ";\n}\n\n");
        return true;
    }

    if !emit_glsl_block_stmts(pool, fd.body_expr, 1, false, true, ret_ty == "uint", fname, uint_vars, int_vars, vec4_vars, out, err) {
        return false;
    }
    format(out, "}\n\n");
    return true;
}

const GPU_TGT_VULKAN: i64 = 0;
const GPU_TGT_METAL:  i64 = 1;
const GPU_TGT_CUDA:   i64 = 2;
const GPU_TGT_HIP:    i64 = 3;

fn emit_cuda_helpers(helpers_glsl: const u8[:], out: u8[>..]&) {
    var i: i64 = 0;
    while i < helpers_glsl.len {
        var line_end = i;
        while line_end < helpers_glsl.len && helpers_glsl[line_end] != 10 { line_end += 1; }
        let ln = helpers_glsl[i..line_end];
        let is_fn_hdr = starts_with(ln, "float ") || starts_with(ln, "uint ") || starts_with(ln, "int ")
            || starts_with(ln, "bool ") || starts_with(ln, "vec4 ") || starts_with(ln, "uvec4 ")
            || starts_with(ln, "float16_t ");
        if is_fn_hdr { format(out, "__device__ static __forceinline__ "); }
        format(out, ln, "\n");
        i = if line_end < helpers_glsl.len { line_end + 1 } else { line_end };
    }
}

fn emit_gpu_kernel_shader(
    pool: const AstPool&,
    fd: const FnDecl&,
    helpers_glsl: const u8[:],
    target: i64,
    out: u8[>..]&,
    err: u8[>..]&,
) -> bool {
    let fname = sym_str(pool.arena, fd.name);
    let body = pool.exprs[fd.body_expr];
    if body.kind != EX_BLOCK {
        format(err, "compile-gpu: kernel ", fname, " must have a block body");
        return false;
    }

    // Scan top-level statements for gpu_workgroup(x, y, z) and shared arrays `var s...: T[N]`
    var wg_x: i64 = 256;
    var wg_y: i64 = 1;
    var wg_z: i64 = 1;
    var shared_decls: u8[>..] = [];
    for si in 0..body.b {
        let st = pool.stmts[pool.stmt_ids[body.a + si]];
        if st.kind == ST_EXPR {
            let ex = pool.exprs[st.a];
            if ex.kind == EX_CALL && ex.a != NO_ID && pool.exprs[ex.a].kind == EX_IDENT {
                if sym_str(pool.arena, pool.exprs[ex.a].sym) == "gpu_workgroup" {
                    if ex.list_len != 3 {
                        format(err, "compile-gpu: gpu_workgroup requires 3 positive integer literals in ", fname);
                        return false;
                    }
                    let ax = pool.exprs[pool.expr_ids[ex.list_off]];
                    let ay = pool.exprs[pool.expr_ids[ex.list_off + 1]];
                    let az = pool.exprs[pool.expr_ids[ex.list_off + 2]];
                    if ax.kind != EX_INT || ay.kind != EX_INT || az.kind != EX_INT
                        || ax.int_val <= 0 || ay.int_val <= 0 || az.int_val <= 0
                    {
                        format(err, "compile-gpu: gpu_workgroup dimensions must be positive integer literals in ", fname);
                        return false;
                    }
                    wg_x = ax.int_val;
                    wg_y = ay.int_val;
                    wg_z = az.int_val;
                }
            }
        } else if st.kind == ST_LET && st.list_len == 1 && st.ty != NO_ID && pool.types[st.ty].kind == TY_FIXED_ARR {
            let vname = sym_str(pool.arena, pool.syms[st.list_off]);
            if vname.len > 0 && vname[0] == 's' {
                let t = pool.types[st.ty];
                let ety, ok = glsl_scalar_type(pool, t.inner);
                if !ok {
                    format(err, "compile-gpu: unsupported shared array elem type in ", fname);
                    return false;
                }
                if target == GPU_TGT_METAL {
                    format(shared_decls, "    threadgroup ", ety, " ", vname, "[", t.length, "];\n");
                } else if target == GPU_TGT_CUDA || target == GPU_TGT_HIP {
                    format(shared_decls, "    __shared__ ", ety, " ", vname, "[", t.length, "];\n");
                } else {
                    format(shared_decls, "shared ", ety, " ", vname, "[", t.length, "];\n");
                }
            }
        }
    }

    // Uppercase shader constant name: SHADER_<FNAME>
    var upper: u8[>..] = [];
    for ch in fname {
        if ch >= 'a' && ch <= 'z' { upper.push(ch - 32); }
        else { upper.push(ch); }
    }

    var uint_vars: Sym[>..] = [];
    var int_vars: Sym[>..] = [];
    var vec4_vars: Sym[>..] = [];
    var param_has_f16 = false;
    for pi in 0..fd.params_len {
        let p = pool.params[fd.params_off + pi];
        let t = pool.types[p.ty];
        let ety, _ = glsl_scalar_type(pool, t.inner);
        if ety == "uint" { uint_vars.push(p.name); }
        if ety == "int" { int_vars.push(p.name); }
        if ety == "vec4" { vec4_vars.push(p.name); }
        if ety == "float16_t" { param_has_f16 = true; }
    }

    var body_glsl: u8[>..] = [];
    if !emit_glsl_block_stmts(pool, fd.body_expr, 1, true, true, false, fname, uint_vars, int_vars, vec4_vars, body_glsl, err) {
        return false;
    }

    let uses_dp4a = find(body_glsl, "dotPacked4x8EXT(") >= 0;
    let uses_coop_mat = param_has_f16 || uses_dp4a || find(shared_decls, "float16_t") >= 0 || find(body_glsl, "coopmat<") >= 0 || find(body_glsl, "coopmat8_") >= 0 || find(body_glsl, "float16_t") >= 0 || find(body_glsl, "subgroupBarrier(") >= 0 || find(body_glsl, "subgroupAdd(") >= 0 || find(body_glsl, "subgroupMax(") >= 0;

    if target == GPU_TGT_METAL {
        if find(body_glsl, ".length()") >= 0 {
            format(err, "compile-gpu: --target metal does not support slice `.len` on device buffers in ", fname, " (pass length in a cfg u32 buffer)");
            return false;
        }
        var msl_src: u8[>..] = [];
        format(msl_src, "// WG: ", wg_x, " ", wg_y, " ", wg_z, "\n");
        format(msl_src, "#include <metal_stdlib>\n");
        format(msl_src, "#include <metal_simdgroup_matrix>\n");
        format(msl_src, "using namespace metal;\n\n");
        format(msl_src, "using float16_t = half;\n");
        format(msl_src, "using vec2 = float2;\n");
        format(msl_src, "using vec4 = float4;\n");
        format(msl_src, "using uvec4 = uint4;\n");
        format(msl_src, "static inline float uintBitsToFloat(uint u) { return as_type<float>(u); }\n");
        format(msl_src, "static inline uint floatBitsToUint(float f) { return as_type<uint>(f); }\n");
        format(msl_src, "static inline float2 unpackHalf2x16(uint u) { return float2(as_type<half2>(u)); }\n");
        format(msl_src, "static inline uint packHalf2x16(float2 v) { return as_type<uint>(half2(v)); }\n");
        format(msl_src, "static inline float inversesqrt(float x) { return rsqrt(x); }\n");
        format(msl_src, "static inline int dotPacked4x8EXT(int a, int b) {\n");
        format(msl_src, "    return int(dot(float4(as_type<char4>(a)), float4(as_type<char4>(b))));\n");
        format(msl_src, "}\n");
        format(msl_src, "template<typename T> static inline T subgroupAdd(T x) { return simd_sum(x); }\n");
        format(msl_src, "template<typename T> static inline T subgroupMax(T x) { return simd_max(x); }\n");
        format(msl_src, "static inline void subgroupBarrier() { simdgroup_barrier(mem_flags::mem_threadgroup); }\n");
        format(msl_src, "static inline void barrier() { threadgroup_barrier(mem_flags::mem_threadgroup); }\n");
        format(msl_src, "static inline void memoryBarrierBuffer() { threadgroup_barrier(mem_flags::mem_device); }\n");
        format(msl_src, "constexpr constant int gl_ScopeSubgroup = 0;\n");
        format(msl_src, "constexpr constant int gl_MatrixUseA = 0;\n");
        format(msl_src, "constexpr constant int gl_MatrixUseB = 1;\n");
        format(msl_src, "constexpr constant int gl_MatrixUseAccumulator = 2;\n");
        format(msl_src, "constexpr constant int gl_CooperativeMatrixLayoutRowMajor = 0;\n");
        format(msl_src, "constexpr constant int gl_CooperativeMatrixLayoutColumnMajor = 1;\n");
        format(msl_src, "template<typename T, int Scope, int R, int C, int Use>\n");
        format(msl_src, "struct coopmat {\n");
        format(msl_src, "    simdgroup_matrix<T, 8, 8> m0, m1, m2, m3;\n");
        format(msl_src, "    coopmat() thread = default;\n");
        format(msl_src, "    explicit coopmat(T v) thread : m0(v), m1(v), m2(v), m3(v) {}\n");
        format(msl_src, "};\n");
        format(msl_src, "template<typename T, int Use>\n");
        format(msl_src, "static inline void coopMatLoad(thread coopmat<T, 0, 16, 16, Use>& a, threadgroup const T* ptr, uint off, uint stride, int layout) {\n");
        format(msl_src, "    if (layout == 0) {\n");
        format(msl_src, "        simdgroup_load(a.m0, ptr + off, stride, ulong2(0, 0), false);\n");
        format(msl_src, "        simdgroup_load(a.m1, ptr + off, stride, ulong2(8, 0), false);\n");
        format(msl_src, "        simdgroup_load(a.m2, ptr + off, stride, ulong2(0, 8), false);\n");
        format(msl_src, "        simdgroup_load(a.m3, ptr + off, stride, ulong2(8, 8), false);\n");
        format(msl_src, "    } else {\n");
        format(msl_src, "        simdgroup_load(a.m0, ptr + off + 0 * stride + 0, stride, ulong2(0, 0), true);\n");
        format(msl_src, "        simdgroup_load(a.m1, ptr + off + 8 * stride + 0, stride, ulong2(0, 0), true);\n");
        format(msl_src, "        simdgroup_load(a.m2, ptr + off + 0 * stride + 8, stride, ulong2(0, 0), true);\n");
        format(msl_src, "        simdgroup_load(a.m3, ptr + off + 8 * stride + 8, stride, ulong2(0, 0), true);\n");
        format(msl_src, "    }\n");
        format(msl_src, "}\n");
        format(msl_src, "template<typename T, int Use>\n");
        format(msl_src, "static inline void coopMatLoad(thread coopmat<T, 0, 16, 16, Use>& a, const device T* ptr, uint off, uint stride, int layout) {\n");
        format(msl_src, "    if (layout == 0) {\n");
        format(msl_src, "        simdgroup_load(a.m0, ptr + off, stride, ulong2(0, 0), false);\n");
        format(msl_src, "        simdgroup_load(a.m1, ptr + off, stride, ulong2(8, 0), false);\n");
        format(msl_src, "        simdgroup_load(a.m2, ptr + off, stride, ulong2(0, 8), false);\n");
        format(msl_src, "        simdgroup_load(a.m3, ptr + off, stride, ulong2(8, 8), false);\n");
        format(msl_src, "    } else {\n");
        format(msl_src, "        simdgroup_load(a.m0, ptr + off + 0 * stride + 0, stride, ulong2(0, 0), true);\n");
        format(msl_src, "        simdgroup_load(a.m1, ptr + off + 8 * stride + 0, stride, ulong2(0, 0), true);\n");
        format(msl_src, "        simdgroup_load(a.m2, ptr + off + 0 * stride + 8, stride, ulong2(0, 0), true);\n");
        format(msl_src, "        simdgroup_load(a.m3, ptr + off + 8 * stride + 8, stride, ulong2(0, 0), true);\n");
        format(msl_src, "    }\n");
        format(msl_src, "}\n");
        format(msl_src, "static inline coopmat<float, 0, 16, 16, 2> coopMatMulAdd(\n");
        format(msl_src, "    coopmat<half, 0, 16, 16, 0> a, coopmat<half, 0, 16, 16, 1> b, coopmat<float, 0, 16, 16, 2> c) {\n");
        format(msl_src, "    simdgroup_multiply_accumulate(c.m0, a.m0, b.m0, c.m0);\n");
        format(msl_src, "    simdgroup_multiply_accumulate(c.m0, a.m1, b.m2, c.m0);\n");
        format(msl_src, "    simdgroup_multiply_accumulate(c.m1, a.m0, b.m1, c.m1);\n");
        format(msl_src, "    simdgroup_multiply_accumulate(c.m1, a.m1, b.m3, c.m1);\n");
        format(msl_src, "    simdgroup_multiply_accumulate(c.m2, a.m2, b.m0, c.m2);\n");
        format(msl_src, "    simdgroup_multiply_accumulate(c.m2, a.m3, b.m2, c.m2);\n");
        format(msl_src, "    simdgroup_multiply_accumulate(c.m3, a.m2, b.m1, c.m3);\n");
        format(msl_src, "    simdgroup_multiply_accumulate(c.m3, a.m3, b.m3, c.m3);\n");
        format(msl_src, "    return c;\n");
        format(msl_src, "}\n");
        format(msl_src, "static inline void coopMatStore(coopmat<float, 0, 16, 16, 2> c, threadgroup float* ptr, uint off, uint stride, int layout) {\n");
        format(msl_src, "    (void)layout;\n");
        format(msl_src, "    simdgroup_store(c.m0, ptr + off, stride, ulong2(0, 0), false);\n");
        format(msl_src, "    simdgroup_store(c.m1, ptr + off, stride, ulong2(8, 0), false);\n");
        format(msl_src, "    simdgroup_store(c.m2, ptr + off, stride, ulong2(0, 8), false);\n");
        format(msl_src, "    simdgroup_store(c.m3, ptr + off, stride, ulong2(8, 8), false);\n");
        format(msl_src, "}\n");
        format(msl_src, "template<typename T, int Use>\n");
        format(msl_src, "struct coopmat8 {\n");
        format(msl_src, "    simdgroup_matrix<T, 8, 8> m0, m1;\n");
        format(msl_src, "    coopmat8() thread = default;\n");
        format(msl_src, "    explicit coopmat8(T v) thread : m0(v), m1(v) {}\n");
        format(msl_src, "};\n");
        format(msl_src, "using coopmat8_a = coopmat8<half, 0>;\n");
        format(msl_src, "using coopmat8_c = coopmat8<float, 2>;\n");
        format(msl_src, "template<typename T, int Use>\n");
        format(msl_src, "static inline void coopMatLoad(thread coopmat8<T, Use>& a, threadgroup const T* ptr, uint off, uint stride, int layout) {\n");
        format(msl_src, "    (void)layout;\n");
        format(msl_src, "    simdgroup_load(a.m0, ptr + off, stride, ulong2(0, 0), false);\n");
        format(msl_src, "    simdgroup_load(a.m1, ptr + off, stride, ulong2(8, 0), false);\n");
        format(msl_src, "}\n");
        format(msl_src, "template<typename T, int Use>\n");
        format(msl_src, "static inline void coopMatLoad(thread coopmat8<T, Use>& a, const device T* ptr, uint off, uint stride, int layout) {\n");
        format(msl_src, "    (void)layout;\n");
        format(msl_src, "    simdgroup_load(a.m0, ptr + off, stride, ulong2(0, 0), false);\n");
        format(msl_src, "    simdgroup_load(a.m1, ptr + off, stride, ulong2(8, 0), false);\n");
        format(msl_src, "}\n");
        format(msl_src, "static inline coopmat8_c coopMatMulAdd(coopmat8_a a, coopmat<half, 0, 16, 16, 1> b, coopmat8_c c) {\n");
        format(msl_src, "    simdgroup_multiply_accumulate(c.m0, a.m0, b.m0, c.m0);\n");
        format(msl_src, "    simdgroup_multiply_accumulate(c.m0, a.m1, b.m2, c.m0);\n");
        format(msl_src, "    simdgroup_multiply_accumulate(c.m1, a.m0, b.m1, c.m1);\n");
        format(msl_src, "    simdgroup_multiply_accumulate(c.m1, a.m1, b.m3, c.m1);\n");
        format(msl_src, "    return c;\n");
        format(msl_src, "}\n");
        format(msl_src, "static inline void coopMatStore(coopmat8_c c, threadgroup float* ptr, uint off, uint stride, int layout) {\n");
        format(msl_src, "    (void)layout;\n");
        format(msl_src, "    simdgroup_store(c.m0, ptr + off, stride, ulong2(0, 0), false);\n");
        format(msl_src, "    simdgroup_store(c.m1, ptr + off, stride, ulong2(8, 0), false);\n");
        format(msl_src, "}\n");
        format(msl_src, "static inline void coopMatStore(coopmat8_c c, device float* ptr, uint off, uint stride, int layout) {\n");
        format(msl_src, "    (void)layout;\n");
        format(msl_src, "    simdgroup_store(c.m0, ptr + off, stride, ulong2(0, 0), false);\n");
        format(msl_src, "    simdgroup_store(c.m1, ptr + off, stride, ulong2(8, 0), false);\n");
        format(msl_src, "}\n");
        format(msl_src, "static inline void coopMatStore(coopmat<float, 0, 16, 16, 2> c, device float* ptr, uint off, uint stride, int layout) {\n");
        format(msl_src, "    (void)layout;\n");
        format(msl_src, "    simdgroup_store(c.m0, ptr + off, stride, ulong2(0, 0), false);\n");
        format(msl_src, "    simdgroup_store(c.m1, ptr + off, stride, ulong2(8, 0), false);\n");
        format(msl_src, "    simdgroup_store(c.m2, ptr + off, stride, ulong2(0, 8), false);\n");
        format(msl_src, "    simdgroup_store(c.m3, ptr + off, stride, ulong2(8, 8), false);\n");
        format(msl_src, "}\n\n");
        if helpers_glsl.len > 0 {
            format(msl_src, helpers_glsl, "\n");
        }
        format(msl_src, "kernel void goose_main(\n");
        var n_ro_m: i64 = 0;
        for pi in 0..fd.params_len {
            let p = pool.params[fd.params_off + pi];
            if pool.types[p.ty].is_const { n_ro_m += 1; }
        }
        var ro_m: i64 = 0;
        var rw_m: i64 = 0;
        for pi in 0..fd.params_len {
            let p = pool.params[fd.params_off + pi];
            let pname = sym_str(pool.arena, p.name);
            let t = pool.types[p.ty];
            let ety, _ = glsl_scalar_type(pool, t.inner);
            if t.is_const {
                format(msl_src, "    const device ", ety, "* ", pname, " [[buffer(", ro_m, ")]],\n");
                ro_m += 1;
            } else {
                format(msl_src, "    device ", ety, "* ", pname, " [[buffer(", n_ro_m + rw_m, ")]],\n");
                rw_m += 1;
            }
        }
        format(msl_src, "    uint3 gl_WorkGroupID [[threadgroup_position_in_grid]],\n");
        format(msl_src, "    uint3 gl_LocalInvocationID [[thread_position_in_threadgroup]],\n");
        format(msl_src, "    uint3 gl_GlobalInvocationID [[thread_position_in_grid]]\n");
        format(msl_src, ") {\n");
        format(msl_src, "    (void)gl_WorkGroupID; (void)gl_LocalInvocationID; (void)gl_GlobalInvocationID;\n");
        if shared_decls.len > 0 {
            format(msl_src, shared_decls);
        }
        format(msl_src, body_glsl, "}\n");
        format(out, "let SHADER_", upper, ": const u8[:] = \"\"\"\n", msl_src, "\"\"\";\n\n");
        return true;
    }

    if target == GPU_TGT_HIP {
        if find(body_glsl, "coopmat<") >= 0 || find(body_glsl, "coopMatLoad(") >= 0 {
            format(out, "// Skipped Vulkan-only CoopMat kernel ", fname, " on ROCm/HIP\n");
            format(out, "const SHADER_", upper, "_HIP: u8[1] = [0];\n\n");
            return true;
        }
        if find(body_glsl, ".length()") >= 0 {
            format(err, "compile-gpu: --target hip does not support slice `.len` on device buffers in ", fname);
            return false;
        }
        var hip_src: u8[>..] = [];
        format(hip_src, "// WG: ", wg_x, " ", wg_y, " ", wg_z, "\n");
        format(hip_src, "using uint = unsigned int;\n");
        format(hip_src, "using float16_t = _Float16;\n");
        format(hip_src, "struct uvec4 { uint x, y, z, w; __device__ __forceinline__ uvec4() {} __device__ __forceinline__ uvec4(uint a, uint b, uint c, uint d) : x(a), y(b), z(c), w(d) {} };\n");
        format(hip_src, "struct vec2 { float x, y; __device__ __forceinline__ vec2() {} __device__ __forceinline__ vec2(float a, float b) : x(a), y(b) {} };\n");
        format(hip_src, "struct vec4 { float x, y, z, w; __device__ __forceinline__ vec4() {} __device__ __forceinline__ explicit vec4(float v) : x(v), y(v), z(v), w(v) {} __device__ __forceinline__ vec4(float a, float b, float c, float d) : x(a), y(b), z(c), w(d) {} __device__ __forceinline__ vec4 operator+(vec4 o) const { return vec4(x+o.x,y+o.y,z+o.z,w+o.w); } __device__ __forceinline__ vec4 operator-(vec4 o) const { return vec4(x-o.x,y-o.y,z-o.z,w-o.w); } __device__ __forceinline__ vec4 operator*(vec4 o) const { return vec4(x*o.x,y*o.y,z*o.z,w*o.w); } __device__ __forceinline__ vec4 operator/(vec4 o) const { return vec4(x/o.x,y/o.y,z/o.z,w/o.w); } __device__ __forceinline__ vec4 operator*(float s) const { return vec4(x*s,y*s,z*s,w*s); } };\n");
        format(hip_src, "__device__ static __forceinline__ float dot(vec4 a, vec4 b) { return a.x*b.x + a.y*b.y + a.z*b.z + a.w*b.w; }\n");
        format(hip_src, "__device__ static __forceinline__ vec4 fma(vec4 a, vec4 b, vec4 c) { return vec4(fmaf(a.x,b.x,c.x), fmaf(a.y,b.y,c.y), fmaf(a.z,b.z,c.z), fmaf(a.w,b.w,c.w)); }\n");
        format(hip_src, "__device__ static __forceinline__ float uintBitsToFloat(uint u) { float f; __builtin_memcpy(&f, &u, 4); return f; }\n");
        format(hip_src, "__device__ static __forceinline__ uint floatBitsToUint(float f) { uint u; __builtin_memcpy(&u, &f, 4); return u; }\n");
        format(hip_src, "__device__ static __forceinline__ vec2 unpackHalf2x16(uint u) { unsigned short l=(unsigned short)(u&0xffffu), h=(unsigned short)(u>>16); _Float16 a,b; __builtin_memcpy(&a,&l,2); __builtin_memcpy(&b,&h,2); return vec2((float)a,(float)b); }\n");
        format(hip_src, "__device__ static __forceinline__ uint packHalf2x16(vec2 v) { _Float16 a=(_Float16)v.x, b=(_Float16)v.y; unsigned short l,h; __builtin_memcpy(&l,&a,2); __builtin_memcpy(&h,&b,2); return (uint)l | ((uint)h << 16); }\n");
        format(hip_src, "__device__ static __forceinline__ float inversesqrt(float x) { return rsqrtf(x); }\n");
        format(hip_src, "__device__ static __forceinline__ int dotPacked4x8EXT(int a, int b) {\n");
        format(hip_src, "#if defined(__GFX9__) || defined(__GFX10__) || defined(__GFX11__) || defined(__GFX12__)\n");
        format(hip_src, "    return __builtin_amdgcn_sdot4(a, b, 0, false);\n");
        format(hip_src, "#else\n");
        format(hip_src, "    return (int)(signed char)(a)*(int)(signed char)(b) + (int)(signed char)(a>>8)*(int)(signed char)(b>>8) + (int)(signed char)(a>>16)*(int)(signed char)(b>>16) + (int)(signed char)(a>>24)*(int)(signed char)(b>>24);\n");
        format(hip_src, "#endif\n");
        format(hip_src, "}\n");
        format(hip_src, "__device__ static __forceinline__ float subgroupAdd(float x) { if (warpSize == 64) x += __shfl_xor(x, 32); x += __shfl_xor(x, 16); x += __shfl_xor(x, 8); x += __shfl_xor(x, 4); x += __shfl_xor(x, 2); x += __shfl_xor(x, 1); return x; }\n");
        format(hip_src, "__device__ static __forceinline__ float subgroupMax(float x) { if (warpSize == 64) x = fmaxf(x, __shfl_xor(x, 32)); x = fmaxf(x, __shfl_xor(x, 16)); x = fmaxf(x, __shfl_xor(x, 8)); x = fmaxf(x, __shfl_xor(x, 4)); x = fmaxf(x, __shfl_xor(x, 2)); x = fmaxf(x, __shfl_xor(x, 1)); return x; }\n");
        format(hip_src, "__device__ static __forceinline__ void subgroupBarrier() { __builtin_amdgcn_wave_barrier(); }\n");
        format(hip_src, "__device__ static __forceinline__ void barrier() { __syncthreads(); }\n");
        format(hip_src, "__device__ static __forceinline__ void memoryBarrierBuffer() { __threadfence(); }\n\n");
        if helpers_glsl.len > 0 {
            emit_cuda_helpers(helpers_glsl, hip_src);
            format(hip_src, "\n");
        }
        let wg_tot = wg_x * wg_y * wg_z;
        format(hip_src, "extern \"C\" __global__ void __launch_bounds__(", wg_tot, ") goose_main(\n");
        var p_emitted: i64 = 0;
        for pass_rw in 0..2 {
            for pi in 0..fd.params_len {
                let p = pool.params[fd.params_off + pi];
                let pname = sym_str(pool.arena, p.name);
                let t = pool.types[p.ty];
                if (pass_rw == 0 && !t.is_const) || (pass_rw == 1 && t.is_const) { continue; }
                let ety, _ = glsl_scalar_type(pool, t.inner);
                if p_emitted > 0 { format(hip_src, ",\n"); }
                if t.is_const {
                    format(hip_src, "    const ", ety, "* __restrict__ ", pname);
                } else {
                    format(hip_src, "    ", ety, "* __restrict__ ", pname);
                }
                p_emitted += 1;
            }
        }
        format(hip_src, "\n) {\n");
        format(hip_src, "    const struct { uint x, y, z; } gl_WorkGroupID = { blockIdx.x, blockIdx.y, blockIdx.z };\n");
        format(hip_src, "    const struct { uint x, y, z; } gl_LocalInvocationID = { threadIdx.x, threadIdx.y, threadIdx.z };\n");
        format(hip_src, "    const struct { uint x, y, z; } gl_GlobalInvocationID = { blockIdx.x * ", wg_x, "u + threadIdx.x, blockIdx.y * ", wg_y, "u + threadIdx.y, blockIdx.z * ", wg_z, "u + threadIdx.z };\n");
        format(hip_src, "    (void)gl_WorkGroupID; (void)gl_LocalInvocationID; (void)gl_GlobalInvocationID;\n");
        if shared_decls.len > 0 {
            format(hip_src, shared_decls);
        }
        format(hip_src, body_glsl, "}\n");
        hip_src.push(0);

        format(out, "// Compiled to zero-header ROCm/HIP C (", hip_src.len, " bytes, HIPRTC-ready)\n");
        format(out, "const SHADER_", upper, "_HIP: u8[", hip_src.len, "] = [\n");
        for bi in 0..hip_src.len {
            if bi % 16 == 0 { format(out, "    "); }
            format(out, hip_src[bi] as i64);
            if bi + 1 < hip_src.len { format(out, ","); }
            if bi % 16 == 15 || bi + 1 == hip_src.len { format(out, "\n"); }
            else { format(out, " "); }
        }
        format(out, "];\n\n");
        return true;
    }

    if target == GPU_TGT_CUDA {
        if find(body_glsl, ".length()") >= 0 {
            format(err, "compile-gpu: --target cuda does not support slice `.len` on device buffers in ", fname, " (pass length in a cfg u32 buffer)");
            return false;
        }
        let cu_uses_wmma = find(body_glsl, "coopmat<") >= 0 || find(body_glsl, "coopmat8_") >= 0 || find(body_glsl, "coopMatLoad(") >= 0;
        var cu_src: u8[>..] = [];
        format(cu_src, "#include <cuda_fp16.h>\n");
        if cu_uses_wmma {
            format(cu_src, "#include <mma.h>\n");
            format(cu_src, "constexpr int gl_ScopeSubgroup = 0;\n");
            format(cu_src, "constexpr int gl_MatrixUseA = 0;\n");
            format(cu_src, "constexpr int gl_MatrixUseB = 1;\n");
            format(cu_src, "constexpr int gl_MatrixUseAccumulator = 2;\n");
            format(cu_src, "constexpr int gl_CooperativeMatrixLayoutRowMajor = 0;\n");
            format(cu_src, "constexpr int gl_CooperativeMatrixLayoutColumnMajor = 1;\n");
            format(cu_src, "template<typename T, int Scope, int M, int N, int Use> struct coopmat;\n");
            format(cu_src, "template<> struct coopmat<__half, 0, 16, 16, 0> {\n");
            format(cu_src, "    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> f;\n");
            format(cu_src, "    __device__ __forceinline__ coopmat() {}\n");
            format(cu_src, "    __device__ __forceinline__ explicit coopmat(__half v) { nvcuda::wmma::fill_fragment(f, v); }\n");
            format(cu_src, "};\n");
            format(cu_src, "template<> struct coopmat<__half, 0, 16, 16, 1> {\n");
            format(cu_src, "    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::col_major> f_col;\n");
            format(cu_src, "    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::row_major> f_row;\n");
            format(cu_src, "    int is_col;\n");
            format(cu_src, "    __device__ __forceinline__ coopmat() : is_col(1) {}\n");
            format(cu_src, "    __device__ __forceinline__ explicit coopmat(__half v) : is_col(1) { nvcuda::wmma::fill_fragment(f_col, v); }\n");
            format(cu_src, "};\n");
            format(cu_src, "template<> struct coopmat<float, 0, 16, 16, 2> {\n");
            format(cu_src, "    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> f;\n");
            format(cu_src, "    __device__ __forceinline__ coopmat() {}\n");
            format(cu_src, "    __device__ __forceinline__ explicit coopmat(float v) { nvcuda::wmma::fill_fragment(f, v); }\n");
            format(cu_src, "};\n");
            format(cu_src, "using coopmat8_a = coopmat<__half, 0, 16, 16, 0>;\n");
            format(cu_src, "using coopmat8_c = coopmat<float, 0, 16, 16, 2>;\n");
            format(cu_src, "__device__ static __forceinline__ void coopMatLoad(coopmat<__half, 0, 16, 16, 0>& a, const __half* ptr, unsigned int off, unsigned int stride, int) { nvcuda::wmma::load_matrix_sync(a.f, ptr + off, stride); }\n");
            format(cu_src, "__device__ static __forceinline__ void coopMatLoad(coopmat<__half, 0, 16, 16, 1>& b, const __half* ptr, unsigned int off, unsigned int stride, int layout) { if (layout == 1) { b.is_col = 1; nvcuda::wmma::load_matrix_sync(b.f_col, ptr + off, stride); } else { b.is_col = 0; nvcuda::wmma::load_matrix_sync(b.f_row, ptr + off, stride); } }\n");
            format(cu_src, "__device__ static __forceinline__ void coopMatLoad(coopmat<float, 0, 16, 16, 2>& c, const float* ptr, unsigned int off, unsigned int stride, int) { nvcuda::wmma::load_matrix_sync(c.f, ptr + off, stride, nvcuda::wmma::mem_row_major); }\n");
            format(cu_src, "__device__ static __forceinline__ coopmat<float, 0, 16, 16, 2> coopMatMulAdd(const coopmat<__half, 0, 16, 16, 0>& a, const coopmat<__half, 0, 16, 16, 1>& b, coopmat<float, 0, 16, 16, 2> c) { if (b.is_col) nvcuda::wmma::mma_sync(c.f, a.f, b.f_col, c.f); else nvcuda::wmma::mma_sync(c.f, a.f, b.f_row, c.f); return c; }\n");
            format(cu_src, "__device__ static __forceinline__ void coopMatStore(const coopmat<float, 0, 16, 16, 2>& c, float* ptr, unsigned int off, unsigned int stride, int) { nvcuda::wmma::store_matrix_sync(ptr + off, c.f, stride, nvcuda::wmma::mem_row_major); }\n");
        }
        format(cu_src, "using uint = unsigned int;\n");
        format(cu_src, "using float16_t = __half;\n");
        format(cu_src, "using uvec4 = uint4;\n");
        format(cu_src, "__device__ static __forceinline__ uvec4 UVec4(uint a, uint b, uint c, uint d) { return make_uint4(a, b, c, d); }\n");
        format(cu_src, "struct vec2 {\n");
        format(cu_src, "    float x, y;\n");
        format(cu_src, "    __device__ __forceinline__ vec2() {}\n");
        format(cu_src, "    __device__ __forceinline__ vec2(float a, float b) : x(a), y(b) {}\n");
        format(cu_src, "    __device__ __forceinline__ vec2(float2 v) : x(v.x), y(v.y) {}\n");
        format(cu_src, "};\n");
        format(cu_src, "struct __align__(16) vec4 {\n");
        format(cu_src, "    float x, y, z, w;\n");
        format(cu_src, "    __device__ __forceinline__ vec4() {}\n");
        format(cu_src, "    __device__ __forceinline__ explicit vec4(float v) : x(v), y(v), z(v), w(v) {}\n");
        format(cu_src, "    __device__ __forceinline__ vec4(float a, float b, float c, float d) : x(a), y(b), z(c), w(d) {}\n");
        format(cu_src, "    __device__ __forceinline__ vec4(float4 v) : x(v.x), y(v.y), z(v.z), w(v.w) {}\n");
        format(cu_src, "    __device__ __forceinline__ vec4 operator+(vec4 o) const { return vec4(x+o.x, y+o.y, z+o.z, w+o.w); }\n");
        format(cu_src, "    __device__ __forceinline__ vec4 operator-(vec4 o) const { return vec4(x-o.x, y-o.y, z-o.z, w-o.w); }\n");
        format(cu_src, "    __device__ __forceinline__ vec4 operator*(vec4 o) const { return vec4(x*o.x, y*o.y, z*o.z, w*o.w); }\n");
        format(cu_src, "    __device__ __forceinline__ vec4 operator/(vec4 o) const { return vec4(x/o.x, y/o.y, z/o.z, w/o.w); }\n");
        format(cu_src, "    __device__ __forceinline__ vec4 operator*(float s) const { return vec4(x*s, y*s, z*s, w*s); }\n");
        format(cu_src, "};\n");
        format(cu_src, "__device__ static __forceinline__ float dot(vec4 a, vec4 b) { return a.x*b.x + a.y*b.y + a.z*b.z + a.w*b.w; }\n");
        format(cu_src, "__device__ static __forceinline__ vec4 fma(vec4 a, vec4 b, vec4 c) { return vec4(fmaf(a.x,b.x,c.x), fmaf(a.y,b.y,c.y), fmaf(a.z,b.z,c.z), fmaf(a.w,b.w,c.w)); }\n");
        format(cu_src, "__device__ static __forceinline__ float uintBitsToFloat(uint u) { return __uint_as_float(u); }\n");
        format(cu_src, "__device__ static __forceinline__ uint floatBitsToUint(float f) { return __float_as_uint(f); }\n");
        format(cu_src, "__device__ static __forceinline__ vec2 unpackHalf2x16(uint u) { return vec2(__half22float2(*reinterpret_cast<const __half2*>(&u))); }\n");
        format(cu_src, "__device__ static __forceinline__ uint packHalf2x16(vec2 v) { __half2 h = __floats2half2_rn(v.x, v.y); return *reinterpret_cast<const uint*>(&h); }\n");
        format(cu_src, "__device__ static __forceinline__ uint goose_pack_bf16(float lo, float hi) { uint r; asm(\"cvt.rn.bf16x2.f32 %0, %1, %2;\" : \"=r\"(r) : \"f\"(hi), \"f\"(lo)); return r; }\n");
        format(cu_src, "__device__ static __forceinline__ float inversesqrt(float x) { return rsqrtf(x); }\n");
        format(cu_src, "__device__ static __forceinline__ int dotPacked4x8EXT(int a, int b) { return __dp4a(a, b, 0); }\n");
        let uses_e2m1 = find(body_glsl, "goose_e2m1x2(") >= 0 || find(helpers_glsl, "goose_e2m1x2(") >= 0
            || find(body_glsl, "goose_mma_nvfp4_16x8x64(") >= 0 || find(helpers_glsl, "goose_mma_nvfp4_16x8x64(") >= 0
            || find(body_glsl, "goose_f32x2_to_e2m1x2(") >= 0 || find(helpers_glsl, "goose_f32x2_to_e2m1x2(") >= 0
            || find(body_glsl, "goose_f32_to_ue4m3(") >= 0 || find(helpers_glsl, "goose_f32_to_ue4m3(") >= 0
            || find(body_glsl, "goose_ue4m3_to_f32(") >= 0 || find(helpers_glsl, "goose_ue4m3_to_f32(") >= 0;
        if uses_e2m1 {
            format(cu_src, "__device__ static __forceinline__ uint goose_e2m1x2(uint b) { uint r; asm(\"{ .reg .b8 t0, t1; mov.b16 {t0, t1}, %1; cvt.rn.f16x2.e2m1x2 %0, t0; }\" : \"=r\"(r) : \"h\"((unsigned short)(b))); return r; }\n");
            format(cu_src, "__device__ static __forceinline__ uint goose_f32x2_to_e2m1x2(float hi, float lo) { uint r = 0u; asm(\"{ .reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b, %1, %2; cvt.u32.u8 %0, b; }\" : \"=r\"(r) : \"f\"(hi), \"f\"(lo)); return r; }\n");
            format(cu_src, "__device__ static __forceinline__ uint goose_f32_to_ue4m3(float x) { unsigned short r = 0; asm(\"cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\" : \"=h\"(r) : \"f\"(0.0f), \"f\"(x)); return (uint)(r & 0x7Fu); }\n");
            format(cu_src, "__device__ static __forceinline__ float goose_ue4m3_to_f32(uint u) { uint h2 = 0u; asm(\"cvt.rn.f16x2.e4m3x2 %0, %1;\" : \"=r\"(h2) : \"h\"((unsigned short)(u & 0xFFu))); return __half22float2(*reinterpret_cast<const __half2*>(&h2)).x; }\n");
            format(cu_src, "__device__ static __forceinline__ void goose_mma_nvfp4_16x8x64(float &d0, float &d1, float &d2, float &d3, uint a0, uint a1, uint a2, uint a3, uint b0, uint b1, uint sa, uint sb) {\n");
            format(cu_src, "    asm volatile(\"mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\" : \"+f\"(d0), \"+f\"(d1), \"+f\"(d2), \"+f\"(d3) : \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"r\"(b0), \"r\"(b1), \"r\"(sa), \"r\"(sb));\n");
            format(cu_src, "}\n");
        }
        // Two FP32 values to E4M3 codes (hi in bits 8-15, lo in bits 0-7), and back to FP16
        format(cu_src, "__device__ static __forceinline__ uint goose_hfma2(uint a, uint b, uint c) { __half2 r = __hfma2(*reinterpret_cast<const __half2*>(&a), *reinterpret_cast<const __half2*>(&b), *reinterpret_cast<const __half2*>(&c)); return *reinterpret_cast<const uint*>(&r); }\n");
        format(cu_src, "__device__ static __forceinline__ uint goose_hmul2(uint a, uint b) { __half2 r = __hmul2(*reinterpret_cast<const __half2*>(&a), *reinterpret_cast<const __half2*>(&b)); return *reinterpret_cast<const uint*>(&r); }\n");
        format(cu_src, "__device__ static __forceinline__ float goose_h2sum(uint a) { float2 f = __half22float2(*reinterpret_cast<const __half2*>(&a)); return f.x + f.y; }\n");
        format(cu_src, "__device__ static __forceinline__ float subgroupAdd(float x) {\n");
        format(cu_src, "    x += __shfl_xor_sync(0xffffffffu, x, 16);\n");
        format(cu_src, "    x += __shfl_xor_sync(0xffffffffu, x, 8);\n");
        format(cu_src, "    x += __shfl_xor_sync(0xffffffffu, x, 4);\n");
        format(cu_src, "    x += __shfl_xor_sync(0xffffffffu, x, 2);\n");
        format(cu_src, "    x += __shfl_xor_sync(0xffffffffu, x, 1);\n");
        format(cu_src, "    return x;\n");
        format(cu_src, "}\n");
        format(cu_src, "__device__ static __forceinline__ float subgroupMax(float x) {\n");
        format(cu_src, "    x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 16));\n");
        format(cu_src, "    x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 8));\n");
        format(cu_src, "    x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 4));\n");
        format(cu_src, "    x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 2));\n");
        format(cu_src, "    x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 1));\n");
        format(cu_src, "    return x;\n");
        format(cu_src, "}\n");
        format(cu_src, "__device__ static __forceinline__ void subgroupBarrier() { __syncwarp(); }\n");
        format(cu_src, "__device__ static __forceinline__ void barrier() { __syncthreads(); }\n");
        format(cu_src, "__device__ static __forceinline__ void memoryBarrierBuffer() { __threadfence(); }\n");
        format(cu_src, "__device__ static __forceinline__ float goose_shfl_xor(float v, uint m) { return __shfl_xor_sync(0xffffffffu, v, (int)m); }\n");
        format(cu_src, "__device__ static __forceinline__ uint goose_shfl_xor(uint v, uint m) { return __shfl_xor_sync(0xffffffffu, v, (int)m); }\n");
        format(cu_src, "__device__ static __forceinline__ float goose_shfl_idx(float v, uint l) { return __shfl_sync(0xffffffffu, v, (int)l); }\n");
        format(cu_src, "__device__ static __forceinline__ uint goose_shfl_idx(uint v, uint l) { return __shfl_sync(0xffffffffu, v, (int)l); }\n");
        format(cu_src, "__device__ static __forceinline__ void goose_sys_store_rel(uint* p, uint idx, uint val) { asm volatile(\"st.release.sys.global.u32 [%0], %1;\" :: \"l\"(p + idx), \"r\"(val) : \"memory\"); }\n");
        format(cu_src, "__device__ static __forceinline__ uint goose_sys_load_acq(const uint* p, uint idx) { uint r; asm volatile(\"ld.acquire.sys.global.u32 %0, [%1];\" : \"=r\"(r) : \"l\"(p + idx) : \"memory\"); return r; }\n");
        format(cu_src, "__device__ static __forceinline__ void goose_sys_wait_eq(const uint* p, uint idx, uint expected) {\n");
        format(cu_src, "    const uint* addr = p + idx;\n");
        format(cu_src, "    uint cur = 0u;\n");
        format(cu_src, "    for (;;) {\n");
        format(cu_src, "        asm volatile(\"ld.acquire.sys.global.u32 %0, [%1];\" : \"=r\"(cur) : \"l\"(addr) : \"memory\");\n");
        format(cu_src, "        if (cur == expected) break;\n");
        format(cu_src, "        asm volatile(\"nanosleep.u32 64;\");\n");
        format(cu_src, "    }\n");
        format(cu_src, "}\n");
        format(cu_src, "__device__ static __forceinline__ uint goose_atomic_add_u32(uint* p, uint idx, uint val) { return atomicAdd(p + idx, val); }\n");
        format(cu_src, "__device__ static __forceinline__ float goose_atomic_add_f32(float* p, uint idx, float val) { return atomicAdd(p + idx, val); }\n");
        format(cu_src, "__device__ static __forceinline__ void goose_red_add_v4_f32(float* p, uint idx4, float x, float y, float z, float w) { float4* q = reinterpret_cast<float4*>(p) + idx4; asm volatile(\"red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};\" :: \"l\"(q), \"f\"(x), \"f\"(y), \"f\"(z), \"f\"(w)); }\n");
        format(cu_src, "__device__ static __forceinline__ void goose_red_add_v2_f32(float* p, uint idx2, float x, float y) { float2* q = reinterpret_cast<float2*>(p) + idx2; asm volatile(\"red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};\" :: \"l\"(q), \"f\"(x), \"f\"(y)); }\n");
        format(cu_src, "__device__ static __forceinline__ void goose_mma_i8_16x8x32(int &d0, int &d1, int &d2, int &d3, uint a0, uint a1, uint a2, uint a3, uint b0, uint b1) {\n");
        format(cu_src, "    asm volatile(\"mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\" : \"+r\"(d0), \"+r\"(d1), \"+r\"(d2), \"+r\"(d3) : \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"r\"(b0), \"r\"(b1));\n");
        format(cu_src, "}\n");
        format(cu_src, "__device__ static __forceinline__ void goose_mma_u8s8_16x8x32(int &d0, int &d1, int &d2, int &d3, uint a0, uint a1, uint a2, uint a3, uint b0, uint b1) {\n");
        format(cu_src, "    asm volatile(\"mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\" : \"+r\"(d0), \"+r\"(d1), \"+r\"(d2), \"+r\"(d3) : \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"r\"(b0), \"r\"(b1));\n");
        format(cu_src, "}\n");
        format(cu_src, "__device__ static __forceinline__ uint goose_pack_u8x4_f32(float a, float b, float c, float d, float inv) {\n");
        format(cu_src, "    uint u0 = __float_as_uint(fmaf(a, inv, 12582912.0f)), u1 = __float_as_uint(fmaf(b, inv, 12582912.0f));\n");
        format(cu_src, "    uint u2 = __float_as_uint(fmaf(c, inv, 12582912.0f)), u3 = __float_as_uint(fmaf(d, inv, 12582912.0f));\n");
        format(cu_src, "    return __byte_perm(__byte_perm(u0, u1, 0x0040), __byte_perm(u2, u3, 0x0040), 0x5410);\n");
        format(cu_src, "}\n");
        format(cu_src, "__device__ static __forceinline__ void goose_mma_f16_16x8x16(float &d0, float &d1, float &d2, float &d3, uint a0, uint a1, uint a2, uint a3, uint b0, uint b1) {\n");
        format(cu_src, "    asm volatile(\"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\" : \"+f\"(d0), \"+f\"(d1), \"+f\"(d2), \"+f\"(d3) : \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"r\"(b0), \"r\"(b1));\n");
        format(cu_src, "}\n");
        format(cu_src, "__device__ static __forceinline__ void goose_mma_f16_16x8x16_f16(uint &d0, uint &d1, uint a0, uint a1, uint a2, uint a3, uint b0, uint b1) {\n");
        format(cu_src, "    asm volatile(\"mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\" : \"+r\"(d0), \"+r\"(d1) : \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"r\"(b0), \"r\"(b1));\n");
        format(cu_src, "}\n");
        format(cu_src, "__device__ static __forceinline__ void goose_ldmatrix_x4(uint &r0, uint &r1, uint &r2, uint &r3, const uint* p, uint idx) {\n");
        format(cu_src, "    uint addr = static_cast<uint>(__cvta_generic_to_shared(p + idx));\n");
        format(cu_src, "    asm volatile(\"ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\" : \"=r\"(r0), \"=r\"(r1), \"=r\"(r2), \"=r\"(r3) : \"r\"(addr));\n");
        format(cu_src, "}\n");
        format(cu_src, "__device__ static __forceinline__ void goose_ldmatrix_x2(uint &r0, uint &r1, const uint* p, uint idx) {\n");
        format(cu_src, "    uint addr = static_cast<uint>(__cvta_generic_to_shared(p + idx));\n");
        format(cu_src, "    asm volatile(\"ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\" : \"=r\"(r0), \"=r\"(r1) : \"r\"(addr));\n");
        format(cu_src, "}\n");
        format(cu_src, "template<typename T> __device__ static __forceinline__ void goose_cp_async16(uint* dst, uint dst_idx, const T* src, uint src_idx) {\n");
        format(cu_src, "    uint addr = static_cast<uint>(__cvta_generic_to_shared(dst + dst_idx));\n");
        format(cu_src, "    asm volatile(\"cp.async.cg.shared.global [%0], [%1], 16;\" :: \"r\"(addr), \"l\"(src + static_cast<size_t>(src_idx)));\n");
        format(cu_src, "}\n");
        format(cu_src, "template<typename T> __device__ static __forceinline__ void goose_cp_async16_z(uint* dst, uint dst_idx, const T* src, uint src_idx, uint src_bytes) {\n");
        format(cu_src, "    uint addr = static_cast<uint>(__cvta_generic_to_shared(dst + dst_idx));\n");
        format(cu_src, "    asm volatile(\"cp.async.cg.shared.global [%0], [%1], 16, %2;\" :: \"r\"(addr), \"l\"(src + static_cast<size_t>(src_idx)), \"r\"(src_bytes));\n");
        format(cu_src, "}\n");
        format(cu_src, "__device__ static __forceinline__ void goose_cp_async_commit() { asm volatile(\"cp.async.commit_group;\"); }\n");
        format(cu_src, "__device__ static __forceinline__ void goose_cp_async_wait0() { asm volatile(\"cp.async.wait_group 0;\"); }\n");
        format(cu_src, "__device__ static __forceinline__ void goose_cp_async_wait1() { asm volatile(\"cp.async.wait_group 1;\"); }\n");
        format(cu_src, "__device__ static __forceinline__ uvec4 goose_ldcs_uvec4(const uvec4* p, uint idx) { return __ldcs(p + static_cast<size_t>(idx)); }\n");
        format(cu_src, "__device__ static __forceinline__ vec4 goose_ldcs_vec4(const vec4* p, uint idx) { return vec4(__ldcs(reinterpret_cast<const float4*>(p + static_cast<size_t>(idx)))); }\n");
        format(cu_src, "__device__ static __forceinline__ void goose_stcs_uvec4(uvec4* p, uint idx, uvec4 v) { __stcs(p + static_cast<size_t>(idx), v); }\n");
        let uses_pdl = find(body_glsl, "goose_pdl_") >= 0 || find(helpers_glsl, "goose_pdl_") >= 0;
        if uses_pdl {
            format(cu_src, "__device__ static __forceinline__ void goose_pdl_wait() { asm volatile(\"griddepcontrol.wait;\"); }\n");
            format(cu_src, "__device__ static __forceinline__ void goose_pdl_trigger() { asm volatile(\"griddepcontrol.launch_dependents;\"); }\n");
        }
        format(cu_src, "\n");
        if helpers_glsl.len > 0 {
            emit_cuda_helpers(helpers_glsl, cu_src);
            format(cu_src, "\n");
        }
        let wg_tot = wg_x * wg_y * wg_z;
        format(cu_src, "extern \"C\" __global__ void __launch_bounds__(", wg_tot, ") goose_main(\n");
        var p_emitted: i64 = 0;
        for pass_rw in 0..2 {
            for pi in 0..fd.params_len {
                let p = pool.params[fd.params_off + pi];
                let pname = sym_str(pool.arena, p.name);
                let t = pool.types[p.ty];
                if (pass_rw == 0 && !t.is_const) || (pass_rw == 1 && t.is_const) { continue; }
                let ety, _ = glsl_scalar_type(pool, t.inner);
                if p_emitted > 0 { format(cu_src, ",\n"); }
                if t.is_const {
                    format(cu_src, "    const ", ety, "* __restrict__ ", pname);
                } else {
                    format(cu_src, "    ", ety, "* __restrict__ ", pname);
                }
                p_emitted += 1;
            }
        }
        format(cu_src, "\n) {\n");
        format(cu_src, "    const uint3 gl_WorkGroupID = make_uint3(blockIdx.x, blockIdx.y, blockIdx.z);\n");
        format(cu_src, "    const uint3 gl_LocalInvocationID = make_uint3(threadIdx.x, threadIdx.y, threadIdx.z);\n");
        format(cu_src, "    const uint3 gl_GlobalInvocationID = make_uint3(blockIdx.x * ", wg_x, "u + threadIdx.x, blockIdx.y * ", wg_y, "u + threadIdx.y, blockIdx.z * ", wg_z, "u + threadIdx.z);\n");
        format(cu_src, "    (void)gl_WorkGroupID; (void)gl_LocalInvocationID; (void)gl_GlobalInvocationID;\n");
        if shared_decls.len > 0 {
            format(cu_src, shared_decls);
        }
        format(cu_src, body_glsl, "}\n");

        let uniq_id = clock_ns();
        var tmp_cu: u8[>..] = [];
        var tmp_ptx: u8[>..] = [];
        format(tmp_cu, "/tmp/goose-antt/", fname, "_", uniq_id, ".cu");
        format(tmp_ptx, "/tmp/goose-antt/", fname, "_", uniq_id, ".ptx");
        var rm_cmd: u8[>..] = [];
        format(rm_cmd, "rm -f ", tmp_cu, " ", tmp_ptx);
        var mk_out: u8[>..] = [];
        let _ = run_shell_cmd("mkdir -p /tmp/goose-antt", mk_out);
        if !write_file_atomic(tmp_cu, cu_src) {
            format(err, "compile-gpu: failed writing ", tmp_cu);
            return false;
        }
        let cu_arch = if uses_e2m1 { "sm_120a" } else if uses_pdl { "sm_90" } else { "sm_89" };
        var cmd: u8[>..] = [];
        format(cmd, "NVCC=$(command -v nvcc || echo /opt/cuda/bin/nvcc); $NVCC --ptx -arch=", cu_arch, " -O3 --use_fast_math ", tmp_cu, " -o ", tmp_ptx, " 2>&1");
        var cmd_out: u8[>..] = [];
        let rc = run_shell_cmd(cmd, cmd_out);
        if rc != 0 {
            let _ = run_shell_cmd(rm_cmd, mk_out);
            format(err, "compile-gpu: nvcc --ptx failed for ", fname, ":\n", cmd_out);
            return false;
        }
        var ptx_raw: u8[>..] = [];
        if !read_file(tmp_ptx, ptx_raw) || ptx_raw.len == 0 {
            let _ = run_shell_cmd(rm_cmd, mk_out);
            format(err, "compile-gpu: failed reading PTX ", tmp_ptx);
            return false;
        }
        let _ = run_shell_cmd(rm_cmd, mk_out);

        var ptx: u8[>..] = [];
        format(ptx, "// WG: ", wg_x, " ", wg_y, " ", wg_z, "\n", ptx_raw);
        ptx.push(0); // NUL-terminated for direct cuModuleLoadData!

        format(out, "// Compiled to CUDA PTX (sm_89+, ", ptx.len, " bytes)\n");
        format(out, "const SHADER_", upper, "_PTX: u8[", ptx.len, "] = [\n");
        for bi in 0..ptx.len {
            if bi % 16 == 0 { format(out, "    "); }
            format(out, ptx[bi] as i64);
            if bi + 1 < ptx.len { format(out, ","); }
            if bi % 16 == 15 || bi + 1 == ptx.len { format(out, "\n"); }
            else { format(out, " "); }
        }
        format(out, "];\n\n");
        return true;
    }

    var ro_idx: i64 = 0;
    var rw_idx: i64 = 0;
    var buf_decls: u8[>..] = [];
    let layout_prefix: const u8[:] = if uses_coop_mat { "std430, " } else { "" };
    for pi in 0..fd.params_len {
        let p = pool.params[fd.params_off + pi];
        let pname = sym_str(pool.arena, p.name);
        let t = pool.types[p.ty];
        let ety, _ = glsl_scalar_type(pool, t.inner);
        if t.is_const {
            format(buf_decls, "layout(", layout_prefix, "set = 0, binding = ", ro_idx, ") readonly buffer ", pname, "_Buf { ", ety, " ", pname, "[]; };\n");
            ro_idx += 1;
        } else {
            format(buf_decls, "layout(", layout_prefix, "set = 1, binding = ", rw_idx, ") buffer ", pname, "_Buf { ", ety, " ", pname, "[]; };\n");
            rw_idx += 1;
        }
    }

    var glsl_src: u8[>..] = [];
    format(glsl_src, "#version 450\n");
    if uses_coop_mat {
        format(glsl_src, "#extension GL_KHR_memory_scope_semantics : enable\n");
        format(glsl_src, "#extension GL_KHR_cooperative_matrix : enable\n");
        format(glsl_src, "#define coopmat8_a coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>\n");
        format(glsl_src, "#define coopmat8_c coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>\n");
        format(glsl_src, "#extension GL_KHR_shader_subgroup_basic : enable\n");
        format(glsl_src, "#extension GL_KHR_shader_subgroup_arithmetic : enable\n");
        format(glsl_src, "#extension GL_EXT_shader_explicit_arithmetic_types_float16 : enable\n");
        if uses_dp4a {
            format(glsl_src, "#extension GL_EXT_integer_dot_product : enable\n");
        }
    }
    if wg_y == 1 && wg_z == 1 {
        format(glsl_src, "layout(local_size_x = ", wg_x, ") in;\n");
    } else if wg_z == 1 {
        format(glsl_src, "layout(local_size_x = ", wg_x, ", local_size_y = ", wg_y, ") in;\n");
    } else {
        format(glsl_src, "layout(local_size_x = ", wg_x, ", local_size_y = ", wg_y, ", local_size_z = ", wg_z, ") in;\n");
    }
    format(glsl_src, buf_decls);
    if helpers_glsl.len > 0 {
        format(glsl_src, "\n", helpers_glsl);
    }
    if shared_decls.len > 0 {
        format(glsl_src, shared_decls);
    }
    format(glsl_src, "void main() {\n", body_glsl, "}\n");

    if !uses_coop_mat {
        format(out, "let SHADER_", upper, " = embed_shader(\"comp\", \"\"\"\n", glsl_src, "\"\"\");\n\n");
        return true;
    }

    // Compile VK_KHR_cooperative_matrix / FP16 shader to raw Vulkan 1.3 SPIR-V via glslangValidator
    let uniq_id = clock_ns();
    var tmp_comp: u8[>..] = [];
    var tmp_spv: u8[>..] = [];
    var tmp_opt: u8[>..] = [];
    format(tmp_comp, "/tmp/goose-antt/", fname, "_", uniq_id, ".comp");
    format(tmp_spv, "/tmp/goose-antt/", fname, "_", uniq_id, ".raw.spv");
    format(tmp_opt, "/tmp/goose-antt/", fname, "_", uniq_id, ".spv");
    var rm_cmd: u8[>..] = [];
    format(rm_cmd, "rm -f ", tmp_comp, " ", tmp_spv, " ", tmp_opt);
    var mk_out: u8[>..] = [];
    let _ = run_shell_cmd("mkdir -p /tmp/goose-antt", mk_out);
    if !write_file_atomic(tmp_comp, glsl_src) {
        format(err, "compile-gpu: failed writing ", tmp_comp);
        return false;
    }
    var cmd: u8[>..] = [];
    format(cmd, "glslangValidator -V --target-env vulkan1.3 ", tmp_comp, " -o ", tmp_spv, " 2>&1 && (spirv-opt -O ", tmp_spv, " -o ", tmp_opt, " 2>/dev/null || cp ", tmp_spv, " ", tmp_opt, ")");
    var cmd_out: u8[>..] = [];
    let rc = run_shell_cmd(cmd, cmd_out);
    if rc != 0 {
        let _ = run_shell_cmd(rm_cmd, mk_out);
        format(err, "compile-gpu: glslangValidator failed for ", fname, ":\n", cmd_out);
        return false;
    }
    var spv: u8[>..] = [];
    if !read_file(tmp_opt, spv) || spv.len == 0 {
        let _ = run_shell_cmd(rm_cmd, mk_out);
        format(err, "compile-gpu: failed reading SPIR-V ", tmp_opt);
        return false;
    }
    let _ = run_shell_cmd(rm_cmd, mk_out);

    format(out, "// Compiled to Vulkan 1.3 SPIR-V (VK_KHR_cooperative_matrix Tensor Cores, ", spv.len, " bytes)\n");
    format(out, "const SHADER_", upper, ": u8[", spv.len, "] = [\n");
    for bi in 0..spv.len {
        if bi % 16 == 0 { format(out, "    "); }
        format(out, spv[bi] as i64);
        if bi + 1 < spv.len { format(out, ","); }
        if bi % 16 == 15 || bi + 1 == spv.len { format(out, "\n"); }
        else { format(out, " "); }
    }
    format(out, "];\n\n");
    return true;
}

fn collect_verified_pkg_glsl(raw_pkg: const u8[:], glsl: u8[>..]&, err: u8[>..]&) -> i64, i64, bool {
    var pkg_dir: u8[>..] = [];
    if !resolve_abs_dir(raw_pkg, pkg_dir, err) { return 0, 0, false; }
    var m = ProjectManifest {};
    if !load_manifest_file(pkg_dir, m, err) { return 0, 0, false; }

    var pool = AstPool {};
    var parse_err: u8[>..] = [];
    for i in 0..m.sources.len {
        let rel = sym_str(m.arena, m.sources[i]);
        var abs_p: u8[>..] = [];
        join_norm_path(pkg_dir, rel, abs_p);
        var src: u8[>..] = [];
        if !read_file(abs_p, src) {
            format(err, "emit-gpu: could not read ", abs_p);
            return 0, 0, false;
        }
        if parse_goose(src, abs_p, rel, pool, parse_err) < 0 {
            format(err, "emit-gpu: parse failed: ", parse_err);
            return 0, 0, false;
        }
    }

    format(glsl, "// AnTT-verified kernels from package ", sym_str(m.arena, m.name), "\n");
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
        if !emit_glsl_fn(pool, fd, glsl, err) { return 0, 0, false; }
        emitted_ids.push(fn_id);
        emitted += 1;
    }
    return emitted, skipped, true;
}

fn emit_gpu_package(
    raw_pkg: const u8[:],
    out_path: const u8[:],
    report: u8[>..]&,
    err: u8[>..]&,
) -> bool {
    var glsl: u8[>..] = [];
    let emitted, skipped, ok = collect_verified_pkg_glsl(raw_pkg, glsl, err);
    if !ok { return false; }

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

fn compile_gpu_kernels_target(
    src_path: const u8[:],
    out_path: const u8[:],
    opt_pkg: const u8[:],
    target: i64,
    report: u8[>..]&,
    err: u8[>..]&,
) -> bool {
    var helpers_glsl: u8[>..] = [];
    var n_verified: i64 = 0;
    if opt_pkg.len > 0 {
        let em, _, ok = collect_verified_pkg_glsl(opt_pkg, helpers_glsl, err);
        if !ok { return false; }
        n_verified = em;
    }

    var src: u8[>..] = [];
    if !read_file(src_path, src) {
        format(err, "compile-gpu: could not read ", src_path);
        return false;
    }
    var pool = AstPool {};
    var parse_err: u8[>..] = [];
    if parse_goose(src, src_path, src_path, pool, parse_err) < 0 {
        format(err, "compile-gpu: parse failed: ", parse_err);
        return false;
    }

    // First emit any local non-kernel helper functions in src_path (e.g. gelu4, gelu_bwd4)
    var n_helpers: i64 = 0;
    for fi in 0..pool.fns.len {
        let fd = pool.fns[fi];
        if is_glsl_eligible_fn(pool, fd) {
            if !emit_glsl_fn(pool, fd, helpers_glsl, err) { return false; }
            n_helpers += 1;
        }
    }

    var out: u8[>..] = [];
    format(out, "// AUTO-GENERATED by `goose-antt compile-gpu` from idiomatic Goose GPU kernels.\n");
    format(out, "// Source: ", src_path, "\n\n");

    var n_kernels: i64 = 0;
    var max_smem: i64 = 0;
    for fi in 0..pool.fns.len {
        let fd = pool.fns[fi];
        if is_gpu_kernel_fn(pool, fd) {
            let smem_b, gok = check_gpu_kernel_safety(pool, fd, err);
            if !gok { return false; }
            if target == GPU_TGT_METAL && smem_b > 32768 {
                format(err, "compile-gpu: kernel ", sym_str(pool.arena, fd.name), " uses ", smem_b, " B threadgroup memory (exceeds 32 KB Apple Silicon Metal limit)");
                return false;
            }
            if smem_b > max_smem { max_smem = smem_b; }
            if !emit_gpu_kernel_shader(pool, fd, helpers_glsl, target, out, err) { return false; }
            n_kernels += 1;
        }
    }

    if n_kernels == 0 {
        format(err, "compile-gpu: no GPU kernel functions (slice-taking void fns) found in ", src_path);
        return false;
    }
    if !write_file_atomic(out_path, out) {
        format(err, "compile-gpu: failed to write ", out_path);
        return false;
    }
    let tgt_name: const u8[:] = if target == GPU_TGT_METAL { "Metal MSL" } else if target == GPU_TGT_CUDA { "CUDA PTX" } else if target == GPU_TGT_HIP { "ROCm/HIP" } else { "Vulkan SPIR-V" };
    let smem_lim: const u8[:] = if target == GPU_TGT_METAL { "32 KB" } else { "48 KB" };
    format(report, "compile-gpu: compiled ", n_kernels, " Goose GPU kernel(s) [", tgt_name, "] (+", n_verified, " AnTT-verified, +", n_helpers, " local helpers; gpu-check: ok, max SMEM ", max_smem, " B <= ", smem_lim, ") -> ", out_path, "\n");
    return true;
}

fn compile_gpu_kernels(
    src_path: const u8[:],
    out_path: const u8[:],
    opt_pkg: const u8[:],
    report: u8[>..]&,
    err: u8[>..]&,
) -> bool {
    return compile_gpu_kernels_target(src_path, out_path, opt_pkg, GPU_TGT_VULKAN, report, err);
}
