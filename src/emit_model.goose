// Lower pure Goose functions (including 8/16/32/64-wide `simd for` loops,
// `for` folds, and `for`/`par for` slice builders) into an AnTT `model` module.

import std;
import strbuf;
import ast;
import manifest;
import emit_types;
import emit_loops;

struct NameTag {
    name: Sym,       // in AstPool.arena
    tag: Sym,        // in ModelCtx.arena
}

struct StructInfo {
    name: Sym,       // in AstPool.arena
    fields_off: i64,
    fields_len: i64,
}

struct EnumInfo {
    name: Sym,       // in AstPool.arena
    enum_idx: i64,
}

struct EnumVariantInfo {
    ename: Sym,      // in AstPool.arena
    vname: Sym,      // in AstPool.arena
    fields_off: i64,
    fields_len: i64,
}

struct ConstInfo {
    name: Sym,       // in AstPool.arena
    tag: Sym,        // in ModelCtx.arena (SYM_EMPTY if untyped)
    expr_id: i64,
}

struct FnRetInfo {
    name: Sym,       // in AstPool.arena
    tag: Sym,        // in ModelCtx.arena
}

struct FnParamsInfo {
    name: Sym,       // in AstPool.arena
    params_off: i64,
    params_len: i64,
}

struct ModSym {
    mod_idx: i64,
    sym: Sym,        // in ModelCtx.arena
}

struct LocalEntry {
    name: Sym,       // in ModelCtx.arena
    tag: Sym,        // in ModelCtx.arena
    removed: bool,
}

struct PayloadField {
    field_name: Sym, // in AstPool.arena
    var_name: Sym,   // in ModelCtx.arena
    tag: Sym,        // in ModelCtx.arena
}

struct PayloadBind {
    bind_name: Sym,  // in ModelCtx.arena
    fields_off: i64,
    fields_len: i64,
    removed: bool,
}

struct SimdArrEntry {
    arr_name: Sym,   // in ModelCtx.arena
    param_name: Sym, // in ModelCtx.arena
    elem_tag: Sym,   // in ModelCtx.arena
}

struct SimdDeclItem {
    name: Sym,       // in AstPool.arena
    tag: Sym,        // in ModelCtx.arena
}

root struct ModelCtx {
    arena: u8[>..] = [],
    tmp: u8[>..] = [],

    // Module-wide collected maps
    sfields: NameTag[>..] = [],
    structs: StructInfo[>..] = [],
    enums: EnumInfo[>..] = [],
    enum_variants: EnumVariantInfo[>..] = [],
    consts: ConstInfo[>..] = [],
    fn_returns: FnRetInfo[>..] = [],
    fn_param_tags: Sym[>..] = [],
    fn_params: FnParamsInfo[>..] = [],
    declared_fns: Sym[>..] = [],

    // Module-wide accumulated imports
    import_mods: Sym[>..] = [],
    import_entries: ModSym[>..] = [],
    type_imports: Sym[>..] = [],
    use_nat_qual: bool = false,

    // Per-function state
    func: Sym = SYM_EMPTY,          // in AstPool.arena
    locals: LocalEntry[>..] = [],
    payload_fields: PayloadField[>..] = [],
    payload_bindings: PayloadBind[>..] = [],
    block_vars: Sym[>..] = [],      // in ModelCtx.arena
    block_vars_base: i64 = 0,
    in_tail: bool = true,
    simd_var: Sym = SYM_EMPTY,      // in AstPool.arena
    simd_lanes: i64 = 0,
    simd_forbidden: Sym[>..] = [],  // in ModelCtx.arena
    simd_arrays: SimdArrEntry[>..] = [],
    simd_arrays_base: i64 = 0,
    taken_names: Sym[>..] = [],     // in ModelCtx.arena
    mut_stack: Sym[>..] = [],       // balanced stack of mutated vars in `for` folds
    simd_decls: SimdDeclItem[>..] = [], // balanced stack of multi-output `simd for` decls
    simd_rhs: i64[>..] = [],        // balanced stack of reordered `simd for` RHS expr ids
}

// ---- Low-level helpers

fn lower_err(err: u8[>..]&, func: const u8[:], msg: const u8[:]) -> bool {
    err.clear();
    format(err, "in ", func, ": ", msg);
    return false;
}

fn lower_err3(
    err: u8[>..]&,
    func: const u8[:],
    a: const u8[:],
    b: const u8[:],
    c: const u8[:],
) -> bool {
    err.clear();
    format(err, "in ", func, ": ", a, b, c);
    return false;
}

fn tmp_append_sym(buf: u8[>..]&, s: Sym) {
    if s.len <= 0 { return; }
    let off = s.off;
    let len = s.len;
    for i in 0..len {
        let b = buf[off + i];
        buf.push(b);
    }
}

fn tmp_wrap_needs_parens(buf: const u8[:], lo: i64, hi: i64) -> bool {
    if lo >= hi { return false; }
    if buf[lo] == '(' && buf[hi - 1] == ')' {
        var depth: i64 = 0;
        for i in lo..hi {
            let ch = buf[i];
            if ch == '(' {
                depth++;
            } else if ch == ')' {
                depth--;
                if depth == 0 && i + 1 < hi {
                    return true;
                }
            }
        }
        return false;
    }
    for i in lo..hi {
        let ch = buf[i];
        if ch == ' ' || ch == '\n' {
            return true;
        }
    }
    return false;
}

fn is_ascii_ws(c: u8) -> bool {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

fn tmp_append_wrapped(buf: u8[>..]&, s: Sym) {
    if s.len <= 0 { return; }
    var lo = s.off;
    var hi = s.off + s.len;
    while lo < hi && is_ascii_ws(buf[lo]) { lo++; }
    while hi > lo && is_ascii_ws(buf[hi - 1]) { hi--; }
    if lo >= hi { return; }
    let need_p = tmp_wrap_needs_parens(buf, lo, hi);
    if need_p { buf.push('('); }
    for i in lo..hi {
        let b = buf[i];
        buf.push(b);
    }
    if need_p { buf.push(')'); }
}

fn is_reserved_antt_name(name: const u8[:]) -> bool {
    return name == "result"
        || name == "model"
        || name == "types"
        || name == "cond"
        || name == "let"
        || name == "in"
        || name == "record"
        || name == "data"
        || name == "where"
        || name == "Nat"
        || name == "Bool"
        || name == "Float"
        || name == "List"
        || name == "Type"
        || name == "unfolding";
}

fn check_safe_name(func: const u8[:], name: const u8[:], err: u8[>..]&) -> bool {
    if is_reserved_antt_name(name) {
        return lower_err3(err, func, "identifier '", name, "' conflicts with reserved AnTT name");
    }
    return true;
}

fn is_taken_name(ctx: const ModelCtx&, name: const u8[:]) -> bool {
    if is_reserved_antt_name(name) { return true; }
    for i in 0..ctx.taken_names.len {
        if sym_eq(ctx.arena, ctx.taken_names[i], name) { return true; }
    }
    return false;
}

fn add_taken_name(ctx: ModelCtx&, name: const u8[:]) {
    for i in 0..ctx.taken_names.len {
        if sym_eq(ctx.arena, ctx.taken_names[i], name) { return; }
    }
    ctx.taken_names.push(sym_add(ctx.arena, name));
}

fn fresh_name(ctx: ModelCtx&, base: const u8[:]) -> Sym {
    var cand: u8[>..] = [];
    cand.append(base);
    var idx: i64 = 0;
    while is_taken_name(ctx, cand) {
        idx++;
        cand.clear();
        format(cand, base, "_", idx);
    }
    let s = sym_add(ctx.arena, cand);
    ctx.taken_names.push(s);
    return s;
}

fn fresh_name_2(ctx: ModelCtx&, a: const u8[:], b: const u8[:]) -> Sym {
    var base: u8[>..] = [];
    format(base, a, b);
    return fresh_name(ctx, base);
}

fn fresh_name_3(ctx: ModelCtx&, a: const u8[:], b: const u8[:], c: const u8[:]) -> Sym {
    var base: u8[>..] = [];
    format(base, a, b, c);
    return fresh_name(ctx, base);
}

fn fresh_name_idx(ctx: ModelCtx&, prefix: const u8[:], idx: i64) -> Sym {
    var base: u8[>..] = [];
    format(base, prefix, idx);
    return fresh_name(ctx, base);
}

// ---- Tag and SIMD metadata helpers

fn int_width(tag: const u8[:]) -> i64 {
    if tag == "u8" || tag == "i8" { return 8; }
    if tag == "u16" || tag == "i16" { return 16; }
    if tag == "u32" || tag == "i32" { return 32; }
    if tag == "u64" || tag == "i64" { return 64; }
    return 0;
}

fn is_lit_tag(tag: const u8[:]) -> bool {
    return tag == "int_lit" || tag == "neg_int_lit" || tag == "float_lit";
}

fn wider_int_tag(a: const u8[:], b: const u8[:], signed: bool) -> const u8[:] {
    let wa = if (if signed { is_signed_type(a) } else { is_unsigned_type(a) }) { int_width(a) } else { 0 };
    let wb = if (if signed { is_signed_type(b) } else { is_unsigned_type(b) }) { int_width(b) } else { 0 };
    if wa == 0 && wb == 0 {
        return if signed { "i64" } else { "u64" };
    }
    if wa >= wb { return a; }
    return b;
}

fn simd_tag_from_elem_len(elem: const u8[:], length: i64) -> const u8[:] {
    if elem == "f32" && length == 8 { return "f32x8"; }
    if elem == "f32" && length == 16 { return "f32x16"; }
    if elem == "f64" && length == 8 { return "f64x8"; }
    if elem == "u8" && length == 16 { return "u8x16"; }
    if elem == "u8" && length == 64 { return "u8x64"; }
    if elem == "i16" && length == 16 { return "i16x16"; }
    if elem == "i16" && length == 32 { return "i16x32"; }
    if elem == "u32" && length == 16 { return "u32x16"; }
    if elem == "i32" && length == 16 { return "i32x16"; }
    if elem == "u64" && length == 8 { return "u64x8"; }
    return "";
}

// Returns `(elem_tag, lanes, module_name, antt_sym, found)`.
fn simd_tag_info(tag: const u8[:]) -> const u8[:], i64, const u8[:], const u8[:], bool {
    if tag == "f32x8" { return "f32", 8, "GooseLogic.Floats", "F32x8", true; }
    if tag == "f32x16" { return "f32", 16, "GooseLogic.Floats", "F32x16", true; }
    if tag == "f64x8" { return "f64", 8, "GooseLogic.Floats", "F64x8", true; }
    if tag == "u8x16" { return "u8", 16, "GooseLogic.Vectors", "U8x16", true; }
    if tag == "u8x64" { return "u8", 64, "GooseLogic.Vectors", "U8x64", true; }
    if tag == "i16x16" { return "i16", 16, "GooseLogic.Vectors", "I16x16", true; }
    if tag == "i16x32" { return "i16", 32, "GooseLogic.Vectors", "I16x32", true; }
    if tag == "u32x16" { return "u32", 16, "GooseLogic.Vectors", "U32x16", true; }
    if tag == "i32x16" { return "i32", 16, "GooseLogic.Vectors", "I32x16", true; }
    if tag == "u64x8" { return "u64", 8, "GooseLogic.Vectors", "U64x8", true; }
    return "", 0, "", "", false;
}

fn is_simd_tag(tag: const u8[:]) -> bool {
    let _, _, _, _, ok = simd_tag_info(tag);
    return ok;
}

fn bit_op_name(op: const u8[:]) -> const u8[:] {
    if op == "&" { return "band"; }
    if op == "|" { return "bor"; }
    if op == "^" { return "bxor"; }
    return "";
}

// Returns `(arg_tag, ret_tag, fn_name, found)`.
fn bitcast_builtin_info(short: const u8[:]) -> const u8[:], const u8[:], const u8[:], bool {
    if short == "bits_of_f32" { return "f32", "u32", "bits_of_f32", true; }
    if short == "f32_of_bits" { return "u32", "f32", "f32_of_bits", true; }
    if short == "bits_of_f64" { return "f64", "u64", "bits_of_f64", true; }
    if short == "f64_of_bits" { return "u64", "f64", "f64_of_bits", true; }
    return "", "", "", false;
}

fn starts_with(s: const u8[:], pref: const u8[:]) -> bool {
    if s.len < pref.len { return false; }
    return s[..pref.len] == pref;
}

// ---- ModelCtx import and scope helpers

fn ctx_need(ctx: ModelCtx&, mod_name: const u8[:], sym_name: const u8[:]) {
    var mod_idx: i64 = -1;
    for i in 0..ctx.import_mods.len {
        if sym_eq(ctx.arena, ctx.import_mods[i], mod_name) {
            mod_idx = i;
            break;
        }
    }
    if mod_idx < 0 {
        mod_idx = ctx.import_mods.len;
        ctx.import_mods.push(sym_add(ctx.arena, mod_name));
    }
    for i in 0..ctx.import_entries.len {
        if ctx.import_entries[i].mod_idx == mod_idx && sym_eq(ctx.arena, ctx.import_entries[i].sym, sym_name) {
            return;
        }
    }
    ctx.import_entries.push(ModSym {
        mod_idx: mod_idx,
        sym: sym_add(ctx.arena, sym_name),
    });
}

fn ctx_need_type_sym(ctx: ModelCtx&, sym_name: const u8[:]) -> Sym {
    for i in 0..ctx.type_imports.len {
        if sym_eq(ctx.arena, ctx.type_imports[i], sym_name) {
            return ctx.type_imports[i];
        }
    }
    let s = sym_add(ctx.arena, sym_name);
    ctx.type_imports.push(s);
    return s;
}

fn ctx_need_prefixed_ctor(
    ctx: ModelCtx&,
    pool: const AstPool&,
    m: const ProjectManifest&,
    type_prefixes: const TypePrefixEntry[:],
    ename: const u8[:],
    vname: const u8[:],
) -> Sym {
    let pref, _ = lookup_type_prefix(pool.arena, m.arena, type_prefixes, ename);
    var ctor_buf: u8[>..] = [];
    format(ctor_buf, pref, vname);
    return ctx_need_type_sym(ctx, ctor_buf);
}

fn ctx_need_type(
    ctx: ModelCtx&,
    pool: const AstPool&,
    m: const ProjectManifest&,
    type_prefixes: const TypePrefixEntry[:],
    name: const u8[:],
) -> Sym {
    let pref, _ = lookup_type_prefix(pool.arena, m.arena, type_prefixes, name);
    var full: u8[>..] = [];
    format(full, pref, name);
    return ctx_need_type_sym(ctx, full);
}

fn local_lookup(ctx: const ModelCtx&, name: const u8[:]) -> Sym, bool {
    var i = ctx.locals.len - 1;
    while i >= 0 {
        if sym_eq(ctx.arena, ctx.locals[i].name, name) {
            if ctx.locals[i].removed { return SYM_EMPTY, false; }
            return ctx.locals[i].tag, true;
        }
        i--;
    }
    return SYM_EMPTY, false;
}

fn local_push(ctx: ModelCtx&, name: const u8[:], tag: Sym) {
    ctx.locals.push(LocalEntry {
        name: sym_add(ctx.arena, name),
        tag: tag,
        removed: false,
    });
}

fn local_remove(ctx: ModelCtx&, name: const u8[:]) {
    ctx.locals.push(LocalEntry {
        name: sym_add(ctx.arena, name),
        tag: SYM_EMPTY,
        removed: true,
    });
}

fn block_var_contains(ctx: const ModelCtx&, name: const u8[:]) -> bool {
    var i = ctx.block_vars.len - 1;
    while i >= ctx.block_vars_base {
        if sym_eq(ctx.arena, ctx.block_vars[i], name) { return true; }
        i--;
    }
    return false;
}

fn block_var_add(ctx: ModelCtx&, name: const u8[:]) {
    if !block_var_contains(ctx, name) {
        ctx.block_vars.push(sym_add(ctx.arena, name));
    }
}

fn payload_lookup(ctx: const ModelCtx&, bind_name: const u8[:]) -> i64, i64, bool {
    var i = ctx.payload_bindings.len - 1;
    while i >= 0 {
        if sym_eq(ctx.arena, ctx.payload_bindings[i].bind_name, bind_name) {
            if ctx.payload_bindings[i].removed { return 0, 0, false; }
            return ctx.payload_bindings[i].fields_off, ctx.payload_bindings[i].fields_len, true;
        }
        i--;
    }
    return 0, 0, false;
}

fn payload_remove(ctx: ModelCtx&, bind_name: const u8[:]) {
    ctx.payload_bindings.push(PayloadBind {
        bind_name: sym_add(ctx.arena, bind_name),
        fields_off: 0,
        fields_len: 0,
        removed: true,
    });
}

fn simd_forbidden_contains(ctx: const ModelCtx&, name: const u8[:]) -> bool {
    for i in 0..ctx.simd_forbidden.len {
        if sym_eq(ctx.arena, ctx.simd_forbidden[i], name) { return true; }
    }
    return false;
}

fn simd_array_lookup(ctx: const ModelCtx&, arr_name: const u8[:]) -> i64 {
    for i in ctx.simd_arrays_base..ctx.simd_arrays.len {
        if sym_eq(ctx.arena, ctx.simd_arrays[i].arr_name, arr_name) { return i; }
    }
    return -1;
}

fn simd_lane_param_contains(ctx: const ModelCtx&, param_name: const u8[:]) -> bool {
    for i in ctx.simd_arrays_base..ctx.simd_arrays.len {
        if sym_eq(ctx.arena, ctx.simd_arrays[i].param_name, param_name) { return true; }
    }
    return false;
}

// ---- Global map lookups

fn lookup_struct_info(ctx: const ModelCtx&, pool: const AstPool&, name: const u8[:]) -> i64 {
    var i = ctx.structs.len - 1;
    while i >= 0 {
        if sym_eq(pool.arena, ctx.structs[i].name, name) { return i; }
        i--;
    }
    return -1;
}

fn lookup_enum_info(ctx: const ModelCtx&, pool: const AstPool&, name: const u8[:]) -> i64 {
    var i = ctx.enums.len - 1;
    while i >= 0 {
        if sym_eq(pool.arena, ctx.enums[i].name, name) { return i; }
        i--;
    }
    return -1;
}

fn lookup_enum_variant(
    ctx: const ModelCtx&,
    pool: const AstPool&,
    ename: const u8[:],
    vname: const u8[:],
) -> i64 {
    var i = ctx.enum_variants.len - 1;
    while i >= 0 {
        if sym_eq(pool.arena, ctx.enum_variants[i].ename, ename)
            && sym_eq(pool.arena, ctx.enum_variants[i].vname, vname)
        {
            return i;
        }
        i--;
    }
    return -1;
}

fn lookup_const_info(ctx: const ModelCtx&, pool: const AstPool&, name: const u8[:]) -> i64 {
    var i = ctx.consts.len - 1;
    while i >= 0 {
        if sym_eq(pool.arena, ctx.consts[i].name, name) { return i; }
        i--;
    }
    return -1;
}

fn lookup_fn_return(ctx: const ModelCtx&, pool: const AstPool&, name: const u8[:]) -> Sym, bool {
    var i = ctx.fn_returns.len - 1;
    while i >= 0 {
        if sym_eq(pool.arena, ctx.fn_returns[i].name, name) {
            return ctx.fn_returns[i].tag, true;
        }
        i--;
    }
    return SYM_EMPTY, false;
}

fn lookup_fn_params(ctx: const ModelCtx&, pool: const AstPool&, name: const u8[:]) -> i64, i64, bool {
    var i = ctx.fn_params.len - 1;
    while i >= 0 {
        if sym_eq(pool.arena, ctx.fn_params[i].name, name) {
            return ctx.fn_params[i].params_off, ctx.fn_params[i].params_len, true;
        }
        i--;
    }
    return 0, 0, false;
}

fn is_declared_fn(ctx: const ModelCtx&, pool: const AstPool&, name: const u8[:]) -> bool {
    for i in 0..ctx.declared_fns.len {
        if sym_eq(pool.arena, ctx.declared_fns[i], name) { return true; }
    }
    return false;
}

// ---- Type tags and AnTT type conversion

recursive fn type_tag(
    ctx: ModelCtx&,
    pool: const AstPool&,
    ty_id: i64,
    aliases: const TypeAliasEntry[:],
    err: u8[>..]&,
) -> Sym, bool {
    if ty_id < 0 || ty_id >= pool.types.len {
        return sym_add(ctx.arena, "unknown"), true;
    }
    let resolved_id, ok = resolve_type_alias(pool, ty_id, aliases, err);
    if !ok { return SYM_EMPTY, false; }
    let ty = pool.types[resolved_id];

    if ty.kind == TY_REF {
        return type_tag(ctx, pool, ty.inner, aliases, err);
    }
    if ty.kind == TY_DYN_ARR || ty.kind == TY_SLICE {
        let inner, iok = type_tag(ctx, pool, ty.inner, aliases, err);
        if !iok { return SYM_EMPTY, false; }
        let off = ctx.arena.len;
        ctx.arena.append("list:");
        tmp_append_sym(ctx.arena, inner);
        return Sym { off: off, len: ctx.arena.len - off }, true;
    }
    if ty.kind == TY_FIXED_ARR {
        let elem_id, eok = resolve_type_alias(pool, ty.inner, aliases, err);
        if !eok { return SYM_EMPTY, false; }
        if elem_id >= 0 && elem_id < pool.types.len {
            let elem = pool.types[elem_id];
            if elem.kind == TY_NAMED {
                let stag = simd_tag_from_elem_len(sym_str(pool.arena, elem.name), ty.length);
                if stag.len > 0 {
                    return sym_add(ctx.arena, stag), true;
                }
            }
        }
        let inner, iok = type_tag(ctx, pool, elem_id, aliases, err);
        if !iok { return SYM_EMPTY, false; }
        let off = ctx.arena.len;
        ctx.arena.append("list:");
        tmp_append_sym(ctx.arena, inner);
        return Sym { off: off, len: ctx.arena.len - off }, true;
    }
    if ty.kind == TY_NAMED {
        let name = strip_namespace(sym_str(pool.arena, ty.name));
        if name == "vec3" && ty.args_len == 1 {
            let arg_id = pool.type_ids[ty.args_off];
            if arg_id >= 0 && arg_id < pool.types.len {
                let arg = pool.types[arg_id];
                if arg.kind == TY_NAMED {
                    if sym_eq(pool.arena, arg.name, "f64") {
                        return sym_add(ctx.arena, "double3"), true;
                    }
                    if sym_eq(pool.arena, arg.name, "f32") {
                        return sym_add(ctx.arena, "float3"), true;
                    }
                }
            }
        }
        return sym_add(ctx.arena, name), true;
    }
    return sym_add(ctx.arena, "unknown"), true;
}

recursive fn tag_tuple_parts_to_antt(
    ctx: ModelCtx&,
    pool: const AstPool&,
    m: const ProjectManifest&,
    type_prefixes: const TypePrefixEntry[:],
    pos: i64,
    end: i64,
) -> Sym {
    var sep = pos;
    while sep < end && ctx.arena[sep] != ',' { sep++; }
    let head = tag_to_antt_type(
        ctx, pool, m, type_prefixes, Sym { off: pos, len: sep - pos },
    );
    if sep >= end {
        return head;
    }
    let rest = tag_tuple_parts_to_antt(ctx, pool, m, type_prefixes, sep + 1, end);
    let off = ctx.tmp.len;
    tmp_append_sym(ctx.tmp, head);
    ctx.tmp.append(" × ");
    tmp_append_sym(ctx.tmp, rest);
    return Sym { off: off, len: ctx.tmp.len - off };
}

// Convert a tag `Sym` (in `ctx.arena`) to an AnTT type string stored in `ctx.tmp`.
recursive fn tag_to_antt_type(
    ctx: ModelCtx&,
    pool: const AstPool&,
    m: const ProjectManifest&,
    type_prefixes: const TypePrefixEntry[:],
    tag: Sym,
) -> Sym {
    if starts_with(sym_str(ctx.arena, tag), "tuple:") {
        let inner = tag_tuple_parts_to_antt(
            ctx, pool, m, type_prefixes, tag.off + 6, tag.off + tag.len,
        );
        let off = ctx.tmp.len;
        ctx.tmp.push('(');
        tmp_append_sym(ctx.tmp, inner);
        ctx.tmp.push(')');
        return Sym { off: off, len: ctx.tmp.len - off };
    }
    if starts_with(sym_str(ctx.arena, tag), "list:") {
        ctx_need(ctx, "std.List", "List");
        let inner = tag_to_antt_type(
            ctx, pool, m, type_prefixes, Sym { off: tag.off + 5, len: tag.len - 5 },
        );
        let off = ctx.tmp.len;
        ctx.tmp.append("List ");
        tmp_append_wrapped(ctx.tmp, inner);
        return Sym { off: off, len: ctx.tmp.len - off };
    }
    let ts = sym_str(ctx.arena, tag);
    if is_unsigned_type(ts) {
        ctx_need(ctx, "Prim.Native.Nat", "ℕ");
        return sym_add(ctx.tmp, "ℕ");
    }
    if is_signed_type(ts) {
        ctx_need(ctx, "RattleIntegers.Integer", "ℤ");
        return sym_add(ctx.tmp, "ℤ");
    }
    if is_float_type(ts) {
        ctx_need(ctx, "RattleIeee.Float", "Float");
        return sym_add(ctx.tmp, "Float");
    }
    if ts == "bool" {
        ctx_need(ctx, "std.Bool", "Bool");
        return sym_add(ctx.tmp, "Bool");
    }
    if ts == "double3" {
        ctx_need(ctx, "GooseLogic.Floats", "Double3");
        return sym_add(ctx.tmp, "Double3");
    }
    if ts == "float3" {
        ctx_need(ctx, "GooseLogic.Floats", "Float3");
        return sym_add(ctx.tmp, "Float3");
    }
    let _, _, mod_name, sym_name, is_simd = simd_tag_info(ts);
    if is_simd {
        ctx_need(ctx, mod_name, sym_name);
        return sym_add(ctx.tmp, sym_name);
    }
    // User type: copy tag name out before mutating ctx.arena via ctx_need_type.
    var name_buf: u8[>..] = [];
    name_buf.append(ts);
    let tsym = ctx_need_type(ctx, pool, m, type_prefixes, name_buf);
    return sym_add(ctx.tmp, sym_str(ctx.arena, tsym));
}

// ---- Tag inference

recursive fn infer_tag(
    ctx: ModelCtx&,
    pool: const AstPool&,
    expr_id: i64,
    aliases: const TypeAliasEntry[:],
    err: u8[>..]&,
) -> Sym, bool {
    if expr_id == NO_ID || expr_id < 0 || expr_id >= pool.exprs.len {
        return SYM_EMPTY, true;
    }
    let e = pool.exprs[expr_id];
    if e.kind == EX_INT { return sym_add(ctx.arena, "int_lit"), true; }
    if e.kind == EX_FLOAT { return sym_add(ctx.arena, "float_lit"), true; }
    if e.kind == EX_BOOL { return sym_add(ctx.arena, "bool"), true; }
    if e.kind == EX_IDENT {
        let name = sym_str(pool.arena, e.sym);
        let ltag, lok = local_lookup(ctx, name);
        if lok && !sym_is_empty(ltag) { return ltag, true; }
        let ci = lookup_const_info(ctx, pool, name);
        if ci >= 0 { return ctx.consts[ci].tag, true; }
        return SYM_EMPTY, true;
    }
    if e.kind == EX_CAST {
        return type_tag(ctx, pool, e.b, aliases, err);
    }
    if e.kind == EX_UNARY {
        if sym_eq(pool.arena, e.sym, "!") {
            return sym_add(ctx.arena, "bool"), true;
        }
        if sym_eq(pool.arena, e.sym, "-") && e.a != NO_ID && pool.exprs[e.a].kind == EX_INT {
            return sym_add(ctx.arena, "neg_int_lit"), true;
        }
        return infer_tag(ctx, pool, e.a, aliases, err);
    }
    if e.kind == EX_BINARY {
        let op = sym_str(pool.arena, e.sym);
        if op == "==" || op == "!=" || op == "<" || op == "<=" || op == ">" || op == ">=" || op == "&&" || op == "||" {
            return sym_add(ctx.arena, "bool"), true;
        }
        let lt_sym, lok = infer_tag(ctx, pool, e.a, aliases, err);
        if !lok { return SYM_EMPTY, false; }
        if op == "<<" || op == ">>" {
            let lts = sym_str(ctx.arena, lt_sym);
            if is_signed_type(lts) || is_unsigned_type(lts) { return lt_sym, true; }
            return SYM_EMPTY, true;
        }
        let rt_sym, rok = infer_tag(ctx, pool, e.b, aliases, err);
        if !rok { return SYM_EMPTY, false; }
        let lt = sym_str(ctx.arena, lt_sym);
        let rt = sym_str(ctx.arena, rt_sym);
        if lt == "double3" || lt == "float3" { return lt_sym, true; }
        if rt == "double3" || rt == "float3" { return rt_sym, true; }
        if lt == "f64" || rt == "f64" { return sym_add(ctx.arena, "f64"), true; }
        if lt == "f32" || rt == "f32" { return sym_add(ctx.arena, "f32"), true; }
        if lt == "float_lit" || rt == "float_lit" { return sym_add(ctx.arena, "float_lit"), true; }
        if is_signed_type(lt) || is_signed_type(rt) {
            return sym_add(ctx.arena, wider_int_tag(lt, rt, true)), true;
        }
        if is_unsigned_type(lt) || is_unsigned_type(rt) {
            return sym_add(ctx.arena, wider_int_tag(lt, rt, false)), true;
        }
        if !sym_is_empty(lt_sym) { return lt_sym, true; }
        return rt_sym, true;
    }
    if e.kind == EX_FIELD {
        let fname = sym_str(pool.arena, e.sym);
        if e.a != NO_ID && pool.exprs[e.a].kind == EX_IDENT {
            let bname = sym_str(pool.arena, pool.exprs[e.a].sym);
            let p_off, p_len, p_ok = payload_lookup(ctx, bname);
            if p_ok {
                for pi in p_off..p_off + p_len {
                    if sym_eq(pool.arena, ctx.payload_fields[pi].field_name, fname) {
                        return ctx.payload_fields[pi].tag, true;
                    }
                }
                return SYM_EMPTY, true;
            }
            let _, in_loc = local_lookup(ctx, bname);
            if !in_loc && lookup_enum_info(ctx, pool, bname) >= 0 {
                return sym_add(ctx.arena, bname), true;
            }
        }
        let bt_sym, bok = infer_tag(ctx, pool, e.a, aliases, err);
        if !bok { return SYM_EMPTY, false; }
        let bt = sym_str(ctx.arena, bt_sym);
        if starts_with(bt, "list:") && fname == "len" {
            return sym_add(ctx.arena, "i64"), true;
        }
        if bt == "double3" && (fname == "x" || fname == "y" || fname == "z") {
            return sym_add(ctx.arena, "f64"), true;
        }
        if bt == "float3" && (fname == "x" || fname == "y" || fname == "z") {
            return sym_add(ctx.arena, "f32"), true;
        }
        let si = lookup_struct_info(ctx, pool, bt);
        if si >= 0 {
            let sinfo = ctx.structs[si];
            for fi in sinfo.fields_off..sinfo.fields_off + sinfo.fields_len {
                if sym_eq(pool.arena, ctx.sfields[fi].name, fname) {
                    return ctx.sfields[fi].tag, true;
                }
            }
        }
        return SYM_EMPTY, true;
    }
    if e.kind == EX_INDEX {
        let bt_sym, bok = infer_tag(ctx, pool, e.a, aliases, err);
        if !bok { return SYM_EMPTY, false; }
        let bt = sym_str(ctx.arena, bt_sym);
        let elem_tag, _, _, _, is_simd = simd_tag_info(bt);
        if is_simd { return sym_add(ctx.arena, elem_tag), true; }
        if starts_with(bt, "list:") {
            return Sym { off: bt_sym.off + 5, len: bt_sym.len - 5 }, true;
        }
        return SYM_EMPTY, true;
    }
    if e.kind == EX_SLICE {
        return infer_tag(ctx, pool, e.a, aliases, err);
    }
    if e.kind == EX_ARRAY_LIT {
        if e.list_len == 0 { return SYM_EMPTY, true; }
        let et_sym, eok = infer_tag(ctx, pool, pool.expr_ids[e.list_off], aliases, err);
        if !eok { return SYM_EMPTY, false; }
        let off = ctx.arena.len;
        ctx.arena.append("list:");
        tmp_append_sym(ctx.arena, et_sym);
        return Sym { off: off, len: ctx.arena.len - off }, true;
    }
    if e.kind == EX_STRUCT_LIT {
        let tname = sym_str(pool.arena, e.sym);
        let dot = find(tname, ".");
        if dot >= 0 {
            return sym_add(ctx.arena, tname[..dot]), true;
        }
        return sym_add(ctx.arena, tname), true;
    }
    if e.kind == EX_CALL {
        if e.a == NO_ID || pool.exprs[e.a].kind != EX_IDENT {
            return SYM_EMPTY, true;
        }
        let name = sym_str(pool.arena, pool.exprs[e.a].sym);
        let rtag, rok = lookup_fn_return(ctx, pool, name);
        if rok { return rtag, true; }
        let short = strip_namespace(name);
        let _, b_ret, _, b_ok = bitcast_builtin_info(short);
        if b_ok { return sym_add(ctx.arena, b_ret), true; }
        if (name == "min" || name == "max") && e.list_len > 0 {
            return infer_tag(ctx, pool, pool.expr_ids[e.list_off], aliases, err);
        }
        if (name == "abs" || name == "sqrt") && e.list_len > 0 {
            let at_sym, aok = infer_tag(ctx, pool, pool.expr_ids[e.list_off], aliases, err);
            if !aok { return SYM_EMPTY, false; }
            if name == "sqrt" && !is_float_type(sym_str(ctx.arena, at_sym)) {
                return sym_add(ctx.arena, "f64"), true;
            }
            return at_sym, true;
        }
        if name == "dot" && e.list_len > 0 {
            let at_sym, aok = infer_tag(ctx, pool, pool.expr_ids[e.list_off], aliases, err);
            if !aok { return SYM_EMPTY, false; }
            if sym_eq(ctx.arena, at_sym, "double3") {
                return sym_add(ctx.arena, "f64"), true;
            }
            return sym_add(ctx.arena, "f32"), true;
        }
        return SYM_EMPTY, true;
    }
    if e.kind == EX_IF {
        let t_sym, tok = infer_tag(ctx, pool, e.b, aliases, err);
        if !tok { return SYM_EMPTY, false; }
        let ts = sym_str(ctx.arena, t_sym);
        if ts.len > 0 && !is_lit_tag(ts) { return t_sym, true; }
        if e.c != NO_ID {
            let e_sym, eok = infer_tag(ctx, pool, e.c, aliases, err);
            if !eok { return SYM_EMPTY, false; }
            let es = sym_str(ctx.arena, e_sym);
            if es.len > 0 && !is_lit_tag(es) { return e_sym, true; }
        }
        return t_sym, true;
    }
    if e.kind == EX_MATCH {
        var fallback = SYM_EMPTY;
        for ai in e.list_off..e.list_off + e.list_len {
            let arm = pool.match_arms[ai];
            let t_sym, tok = infer_tag(ctx, pool, arm.body, aliases, err);
            if !tok { return SYM_EMPTY, false; }
            let ts = sym_str(ctx.arena, t_sym);
            if ts.len > 0 && !is_lit_tag(ts) { return t_sym, true; }
            if ts.len > 0 && sym_is_empty(fallback) { fallback = t_sym; }
        }
        return fallback, true;
    }
    if e.kind == EX_BLOCK {
        if e.c != NO_ID {
            return infer_tag(ctx, pool, e.c, aliases, err);
        }
        if e.b > 0 {
            let last = pool.stmts[pool.stmt_ids[e.a + e.b - 1]];
            if last.kind == ST_RETURN && last.list_len == 1 {
                return infer_tag(ctx, pool, pool.expr_ids[last.list_off], aliases, err);
            }
        }
        return SYM_EMPTY, true;
    }
    return SYM_EMPTY, true;
}

// ---- Coercion and literal lowering

fn coerce_to_float(
    ctx: ModelCtx&,
    term: Sym,
    actual: const u8[:],
    target: const u8[:],
) -> Sym {
    if is_unsigned_type(actual) {
        var fn_buf: u8[>..] = [];
        format(fn_buf, target, "_of_nat");
        ctx_need(ctx, "GooseLogic.Floats", fn_buf);
        let off = ctx.tmp.len;
        format(ctx.tmp, fn_buf, " ");
        tmp_append_wrapped(ctx.tmp, term);
        return Sym { off: off, len: ctx.tmp.len - off };
    }
    if is_signed_type(actual) {
        var fn_buf: u8[>..] = [];
        format(fn_buf, target, "_of_int");
        ctx_need(ctx, "GooseLogic.Floats", fn_buf);
        let off = ctx.tmp.len;
        format(ctx.tmp, fn_buf, " ");
        tmp_append_wrapped(ctx.tmp, term);
        return Sym { off: off, len: ctx.tmp.len - off };
    }
    if actual == "f32" && target == "f64" {
        ctx_need(ctx, "GooseLogic.Floats", "f32_to_f64");
        let off = ctx.tmp.len;
        ctx.tmp.append("f32_to_f64 ");
        tmp_append_wrapped(ctx.tmp, term);
        return Sym { off: off, len: ctx.tmp.len - off };
    }
    if actual == "f64" && target == "f32" {
        ctx_need(ctx, "GooseLogic.Floats", "f64_to_f32");
        let off = ctx.tmp.len;
        ctx.tmp.append("f64_to_f32 ");
        tmp_append_wrapped(ctx.tmp, term);
        return Sym { off: off, len: ctx.tmp.len - off };
    }
    return term;
}

fn coerce_term(
    ctx: ModelCtx&,
    term: Sym,
    actual_sym: Sym,
    expected_sym: Sym,
) -> Sym {
    if sym_is_empty(expected_sym) || sym_is_empty(actual_sym) {
        return term;
    }
    let actual = sym_str(ctx.arena, actual_sym);
    let expected = sym_str(ctx.arena, expected_sym);
    if actual == expected || is_lit_tag(actual) {
        return term;
    }
    if expected == "f64" {
        var a_copy: u8[>..] = [];
        a_copy.append(actual);
        return coerce_to_float(ctx, term, a_copy, "f64");
    }
    if expected == "f32" {
        var a_copy: u8[>..] = [];
        a_copy.append(actual);
        return coerce_to_float(ctx, term, a_copy, "f32");
    }
    if is_signed_type(expected) && is_unsigned_type(actual) {
        ctx_need(ctx, "RattleIntegers.Integer", "pos");
        let off = ctx.tmp.len;
        ctx.tmp.append("pos ");
        tmp_append_wrapped(ctx.tmp, term);
        return Sym { off: off, len: ctx.tmp.len - off };
    }
    return term;
}

fn coerce_term_str(
    ctx: ModelCtx&,
    term: Sym,
    actual: const u8[:],
    expected_sym: Sym,
) -> Sym {
    if sym_is_empty(expected_sym) || actual.len == 0 || is_lit_tag(actual) {
        return term;
    }
    let expected = sym_str(ctx.arena, expected_sym);
    if actual == expected { return term; }
    if expected == "f64" { return coerce_to_float(ctx, term, actual, "f64"); }
    if expected == "f32" { return coerce_to_float(ctx, term, actual, "f32"); }
    if is_signed_type(expected) && is_unsigned_type(actual) {
        ctx_need(ctx, "RattleIntegers.Integer", "pos");
        let off = ctx.tmp.len;
        ctx.tmp.append("pos ");
        tmp_append_wrapped(ctx.tmp, term);
        return Sym { off: off, len: ctx.tmp.len - off };
    }
    return term;
}

fn u64_gcd(a_in: u64, b_in: u64) -> u64 {
    var a = a_in;
    var b = b_in;
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    return a;
}

// Parse a decimal or scientific-notation float literal into a reduced (num, den) ratio
// bounded by `limit`. Returns `(num, den, ok)`.
fn decimal_ratio_bounded(
    raw: const u8[:],
    limit: u64,
    kind: const u8[:],
    func: const u8[:],
    err: u8[>..]&,
) -> u64, u64, bool {
    // Strip underscores and split on 'e'/'E'.
    var clean: u8[>..] = [];
    for i in 0..raw.len {
        let c = raw[i];
        if c != '_' { clean.push(c); }
    }
    var e_pos: i64 = -1;
    for i in 0..clean.len {
        if clean[i] == 'e' || clean[i] == 'E' {
            e_pos = i;
            break;
        }
    }
    var exp: i64 = 0;
    var mant_end = clean.len;
    if e_pos >= 0 {
        mant_end = e_pos;
        var ei = e_pos + 1;
        if ei >= clean.len {
            lower_err3(err, func, "malformed float literal '", raw, "'");
            return 0, 1, false;
        }
        var exp_neg = false;
        if clean[ei] == '-' {
            exp_neg = true;
            ei++;
        } else if clean[ei] == '+' {
            ei++;
        }
        if ei >= clean.len {
            lower_err3(err, func, "malformed float literal '", raw, "'");
            return 0, 1, false;
        }
        while ei < clean.len {
            let c = clean[ei];
            if c < '0' || c > '9' {
                lower_err3(err, func, "malformed float literal '", raw, "'");
                return 0, 1, false;
            }
            if exp < 1000000 {
                exp = exp * 10 + (c - '0');
            }
            ei++;
        }
        if exp_neg { exp = -exp; }
    }

    var digits: u8[>..] = [];
    var seen_dot = false;
    var frac_len: i64 = 0;
    for i in 0..mant_end {
        let c = clean[i];
        if c == '.' && !seen_dot {
            seen_dot = true;
        } else if c >= '0' && c <= '9' {
            digits.push(c);
            if seen_dot { frac_len++; }
        } else {
            lower_err3(err, func, "malformed float literal '", raw, "'");
            return 0, 1, false;
        }
    }
    if digits.len == 0 {
        lower_err3(err, func, "malformed float literal '", raw, "'");
        return 0, 1, false;
    }
    exp -= frac_len;

    // Trim leading zeros.
    var d_lo: i64 = 0;
    while d_lo < digits.len && digits[d_lo] == '0' { d_lo++; }
    if d_lo == digits.len {
        return 0, 1, true;
    }
    // Trim trailing zeros and adjust exponent.
    var d_hi = digits.len;
    while d_hi > d_lo && digits[d_hi - 1] == '0' {
        d_hi--;
        exp++;
    }

    // Parse significant digits into u64 with overflow check.
    var num: u64 = 0;
    for i in d_lo..d_hi {
        let d = (digits[i] - '0') as u64;
        if num > (18446744073709551615 - d) / 10 {
            err.clear();
            format(err, "in ", func, ": float literal '", raw, "' exceeds exact ", kind, " significand precision");
            return 0, 1, false;
        }
        num = num * 10 + d;
    }

    var den: u64 = 1;
    if exp >= 0 {
        for _ in 0..exp {
            if num > limit / 10 {
                err.clear();
                format(err, "in ", func, ": float literal '", raw, "' exceeds exact ", kind, " significand precision");
                return 0, 1, false;
            }
            num *= 10;
        }
    } else {
        var neg_e = -exp;
        while neg_e > 0 {
            if num % 2 == 0 {
                num /= 2;
                if den > limit / 5 {
                    err.clear();
                    format(err, "in ", func, ": float literal '", raw, "' exceeds exact ", kind, " significand precision");
                    return 0, 1, false;
                }
                den *= 5;
            } else if num % 5 == 0 {
                num /= 5;
                if den > limit / 2 {
                    err.clear();
                    format(err, "in ", func, ": float literal '", raw, "' exceeds exact ", kind, " significand precision");
                    return 0, 1, false;
                }
                den *= 2;
            } else {
                if den > limit / 10 {
                    err.clear();
                    format(err, "in ", func, ": float literal '", raw, "' exceeds exact ", kind, " significand precision");
                    return 0, 1, false;
                }
                den *= 10;
            }
            neg_e--;
        }
    }

    let g = u64_gcd(num, den);
    num /= g;
    den /= g;
    if num > limit || den > limit {
        err.clear();
        format(err, "in ", func, ": float literal '", raw, "' exceeds exact ", kind, " significand precision");
        return 0, 1, false;
    }
    return num, den, true;
}

fn lower_float_lit(
    ctx: ModelCtx&,
    pool: const AstPool&,
    raw: const u8[:],
    expected_sym: Sym,
    err: u8[>..]&,
) -> Sym, bool {
    let use_f32 = sym_eq(ctx.arena, expected_sym, "f32");
    let limit: u64 = if use_f32 { 16777216 } else { 9007199254740992 };
    let prefix = if use_f32 { "f32" } else { "f64" };
    let num, den, ok = decimal_ratio_bounded(raw, limit, prefix, sym_str(pool.arena, ctx.func), err);
    if !ok { return SYM_EMPTY, false; }

    var of_nat: u8[>..] = [];
    format(of_nat, prefix, "_of_nat");
    ctx_need(ctx, "GooseLogic.Floats", of_nat);
    let off = ctx.tmp.len;
    if den == 1 {
        format(ctx.tmp, of_nat, " ", num);
        return Sym { off: off, len: ctx.tmp.len - off }, true;
    }
    var div_fn: u8[>..] = [];
    format(div_fn, prefix, "_div");
    ctx_need(ctx, "GooseLogic.Floats", div_fn);
    format(ctx.tmp, div_fn, " (", of_nat, " ", num, ") (", of_nat, " ", den, ")");
    return Sym { off: off, len: ctx.tmp.len - off }, true;
}

fn lower_int_lit(ctx: ModelCtx&, value: i64, expected_sym: Sym) -> Sym {
    let expected = sym_str(ctx.arena, expected_sym);
    if expected == "f64" {
        ctx_need(ctx, "GooseLogic.Floats", "f64_of_nat");
        let off = ctx.tmp.len;
        format(ctx.tmp, "f64_of_nat ", value);
        return Sym { off: off, len: ctx.tmp.len - off };
    }
    if expected == "f32" {
        ctx_need(ctx, "GooseLogic.Floats", "f32_of_nat");
        let off = ctx.tmp.len;
        format(ctx.tmp, "f32_of_nat ", value);
        return Sym { off: off, len: ctx.tmp.len - off };
    }
    if is_signed_type(expected) {
        ctx_need(ctx, "RattleIntegers.Integer", "pos");
        let off = ctx.tmp.len;
        format(ctx.tmp, "pos ", value);
        return Sym { off: off, len: ctx.tmp.len - off };
    }
    let off = ctx.tmp.len;
    format(ctx.tmp, value);
    return Sym { off: off, len: ctx.tmp.len - off };
}

fn lower_signed_lit_atom(ctx: ModelCtx&, val: i64) -> Sym {
    if val >= 0 {
        ctx_need(ctx, "RattleIntegers.Integer", "pos");
        let off = ctx.tmp.len;
        format(ctx.tmp, "(pos ", val, ")");
        return Sym { off: off, len: ctx.tmp.len - off };
    }
    ctx_need(ctx, "RattleIntegers.Integer", "negsuc");
    let off = ctx.tmp.len;
    format(ctx.tmp, "(negsuc ", -val - 1, ")");
    return Sym { off: off, len: ctx.tmp.len - off };
}

fn default_fill_atom(
    ctx: ModelCtx&,
    pool: const AstPool&,
    elem_tag: const u8[:],
    err: u8[>..]&,
) -> Sym, bool {
    if is_unsigned_type(elem_tag) {
        return sym_add(ctx.tmp, "0"), true;
    }
    if is_signed_type(elem_tag) {
        ctx_need(ctx, "RattleIntegers.Integer", "pos");
        return sym_add(ctx.tmp, "(pos 0)"), true;
    }
    if elem_tag == "bool" {
        ctx_need(ctx, "std.Bool", "false");
        return sym_add(ctx.tmp, "false"), true;
    }
    if elem_tag == "f32" || elem_tag == "f64" {
        var fn_buf: u8[>..] = [];
        format(fn_buf, elem_tag, "_of_nat");
        ctx_need(ctx, "GooseLogic.Floats", fn_buf);
        let off = ctx.tmp.len;
        format(ctx.tmp, "(", fn_buf, " 0)");
        return Sym { off: off, len: ctx.tmp.len - off }, true;
    }
    lower_err3(
        err,
        sym_str(pool.arena, ctx.func),
        "resize without fill value unsupported for element type '",
        elem_tag,
        "'",
    );
    return SYM_EMPTY, false;
}

// ---- Domain resolution for binary ops

fn resolve_shift_domain(ctx: ModelCtx&, lt_sym: Sym, expected_sym: Sym) -> Sym {
    let lt = sym_str(ctx.arena, lt_sym);
    if is_signed_type(lt) || is_unsigned_type(lt) { return lt_sym; }
    let ex = sym_str(ctx.arena, expected_sym);
    if lt == "neg_int_lit" {
        if is_signed_type(ex) { return expected_sym; }
        return sym_add(ctx.arena, "i64");
    }
    if is_signed_type(ex) || is_unsigned_type(ex) { return expected_sym; }
    return sym_add(ctx.arena, "u64");
}

fn resolve_int_fallback_domain(
    ctx: ModelCtx&,
    lt_sym: Sym,
    rt_sym: Sym,
    op: const u8[:],
    expected_sym: Sym,
) -> Sym {
    let ex = sym_str(ctx.arena, expected_sym);
    if is_float_type(ex) && (op == "+" || op == "-" || op == "*" || op == "/") {
        return expected_sym;
    }
    if sym_eq(ctx.arena, lt_sym, "neg_int_lit") || sym_eq(ctx.arena, rt_sym, "neg_int_lit") {
        if is_signed_type(ex) { return expected_sym; }
        return sym_add(ctx.arena, "i64");
    }
    if is_signed_type(ex) || is_unsigned_type(ex) { return expected_sym; }
    return sym_add(ctx.arena, "u64");
}

fn resolve_binary_domain_parts(
    ctx: ModelCtx&,
    pool: const AstPool&,
    aliases: const TypeAliasEntry[:],
    op: const u8[:],
    lhs_id: i64,
    rhs_id: i64,
    expected_sym: Sym,
    err: u8[>..]&,
) -> Sym, bool {
    let lt_sym, lok = infer_tag(ctx, pool, lhs_id, aliases, err);
    if !lok { return SYM_EMPTY, false; }
    let rt_sym, rok = infer_tag(ctx, pool, rhs_id, aliases, err);
    if !rok { return SYM_EMPTY, false; }
    if op == "<<" || op == ">>" {
        return resolve_shift_domain(ctx, lt_sym, expected_sym), true;
    }
    let lt = sym_str(ctx.arena, lt_sym);
    let rt = sym_str(ctx.arena, rt_sym);
    if lt == "double3" || rt == "double3" { return sym_add(ctx.arena, "double3"), true; }
    if lt == "float3" || rt == "float3" { return sym_add(ctx.arena, "float3"), true; }
    if lt == "f64" || rt == "f64" { return sym_add(ctx.arena, "f64"), true; }
    if lt == "f32" || rt == "f32" { return sym_add(ctx.arena, "f32"), true; }
    if lt == "bool" || rt == "bool" { return sym_add(ctx.arena, "bool"), true; }
    if lt == "float_lit" || rt == "float_lit" {
        if sym_eq(ctx.arena, expected_sym, "f32") { return sym_add(ctx.arena, "f32"), true; }
        return sym_add(ctx.arena, "f64"), true;
    }
    if is_signed_type(lt) || is_signed_type(rt) {
        return sym_add(ctx.arena, wider_int_tag(lt, rt, true)), true;
    }
    if is_unsigned_type(lt) || is_unsigned_type(rt) {
        return sym_add(ctx.arena, wider_int_tag(lt, rt, false)), true;
    }
    return resolve_int_fallback_domain(ctx, lt_sym, rt_sym, op, expected_sym), true;
}

// ---- Recursive expression and statement lowering

recursive fn lower_non_tail(
    ctx: ModelCtx&,
    pool: const AstPool&,
    m: const ProjectManifest&,
    type_prefixes: const TypePrefixEntry[:],
    aliases: const TypeAliasEntry[:],
    expr_id: i64,
    expected_sym: Sym,
    err: u8[>..]&,
) -> Sym, bool {
    let prev_tail = ctx.in_tail;
    ctx.in_tail = false;
    let res, ok = lower_expr(ctx, pool, m, type_prefixes, aliases, expr_id, expected_sym, err);
    ctx.in_tail = prev_tail;
    return res, ok;
}

recursive fn lower_nested_block(
    ctx: ModelCtx&,
    pool: const AstPool&,
    m: const ProjectManifest&,
    type_prefixes: const TypePrefixEntry[:],
    aliases: const TypeAliasEntry[:],
    block_id: i64,
    expected_sym: Sym,
    err: u8[>..]&,
) -> Sym, bool {
    let prev_base = ctx.block_vars_base;
    let prev_len = ctx.block_vars.len;
    ctx.block_vars_base = prev_len;
    let res, ok = lower_block(ctx, pool, m, type_prefixes, aliases, block_id, expected_sym, err);
    ctx.block_vars.resize(prev_len);
    ctx.block_vars_base = prev_base;
    return res, ok;
}

recursive fn lower_unary(
    ctx: ModelCtx&,
    pool: const AstPool&,
    m: const ProjectManifest&,
    type_prefixes: const TypePrefixEntry[:],
    aliases: const TypeAliasEntry[:],
    expr: ExprNode,
    expected_sym: Sym,
    err: u8[>..]&,
) -> Sym, bool {
    let op = sym_str(pool.arena, expr.sym);
    if op == "!" {
        ctx_need(ctx, "std.Bool", "not");
        let btag = sym_add(ctx.arena, "bool");
        let inner, ok = lower_expr(ctx, pool, m, type_prefixes, aliases, expr.a, btag, err);
        if !ok { return SYM_EMPTY, false; }
        let off = ctx.tmp.len;
        ctx.tmp.append("not ");
        tmp_append_wrapped(ctx.tmp, inner);
        return Sym { off: off, len: ctx.tmp.len - off }, true;
    }
    if op == "~" {
        let op_tag, tok = infer_tag(ctx, pool, expr.a, aliases, err);
        if !tok { return SYM_EMPTY, false; }
        let ot = sym_str(ctx.arena, op_tag);
        let ex = sym_str(ctx.arena, expected_sym);
        let dom = if is_signed_type(ot) || is_unsigned_type(ot) {
            op_tag
        } else if is_signed_type(ex) || is_unsigned_type(ex) {
            expected_sym
        } else {
            sym_add(ctx.arena, "u64")
        };
        let inner, iok = lower_expr(ctx, pool, m, type_prefixes, aliases, expr.a, dom, err);
        if !iok { return SYM_EMPTY, false; }
        var fn_buf: u8[>..] = [];
        format(fn_buf, "bnot_", sym_str(ctx.arena, dom));
        ctx_need(ctx, "GooseLogic.Words", fn_buf);
        let off = ctx.tmp.len;
        format(ctx.tmp, fn_buf, " ");
        tmp_append_wrapped(ctx.tmp, inner);
        let term = Sym { off: off, len: ctx.tmp.len - off };
        return coerce_term(ctx, term, dom, expected_sym), true;
    }
    if op != "-" {
        lower_err3(err, sym_str(pool.arena, ctx.func), "unsupported unary operator '", op, "'");
        return SYM_EMPTY, false;
    }
    let op_tag, tok = infer_tag(ctx, pool, expr.a, aliases, err);
    if !tok { return SYM_EMPTY, false; }
    if expr.a != NO_ID && pool.exprs[expr.a].kind == EX_INT && is_signed_type(sym_str(ctx.arena, expected_sym)) {
        let val = pool.exprs[expr.a].int_val;
        if val == 0 {
            ctx_need(ctx, "RattleIntegers.Integer", "pos");
            return sym_add(ctx.tmp, "pos 0"), true;
        }
        ctx_need(ctx, "RattleIntegers.Integer", "negsuc");
        let off = ctx.tmp.len;
        format(ctx.tmp, "negsuc ", val - 1);
        return Sym { off: off, len: ctx.tmp.len - off }, true;
    }
    let ot = sym_str(ctx.arena, op_tag);
    let ex = sym_str(ctx.arena, expected_sym);
    if is_float_type(ot) || ot == "float_lit" || (is_float_type(ex) && (ot.len == 0 || ot == "int_lit" || ot == "neg_int_lit")) {
        let ft = if is_float_type(ot) {
            op_tag
        } else if ex == "f32" {
            sym_add(ctx.arena, "f32")
        } else {
            sym_add(ctx.arena, "f64")
        };
        let inner, iok = lower_expr(ctx, pool, m, type_prefixes, aliases, expr.a, ft, err);
        if !iok { return SYM_EMPTY, false; }
        var fn_buf: u8[>..] = [];
        format(fn_buf, sym_str(ctx.arena, ft), "_neg");
        ctx_need(ctx, "GooseLogic.Floats", fn_buf);
        let off = ctx.tmp.len;
        format(ctx.tmp, fn_buf, " ");
        tmp_append_wrapped(ctx.tmp, inner);
        let term = Sym { off: off, len: ctx.tmp.len - off };
        return coerce_term(ctx, term, ft, expected_sym), true;
    }
    let dom = if is_signed_type(ot) {
        op_tag
    } else if is_signed_type(ex) {
        expected_sym
    } else {
        sym_add(ctx.arena, "i64")
    };
    let inner, iok = lower_expr(ctx, pool, m, type_prefixes, aliases, expr.a, dom, err);
    if !iok { return SYM_EMPTY, false; }
    var fn_buf: u8[>..] = [];
    format(fn_buf, "neg_", sym_str(ctx.arena, dom), "_wrap");
    ctx_need(ctx, "GooseLogic.Words", fn_buf);
    let off = ctx.tmp.len;
    format(ctx.tmp, fn_buf, " ");
    tmp_append_wrapped(ctx.tmp, inner);
    let term = Sym { off: off, len: ctx.tmp.len - off };
    return coerce_term(ctx, term, dom, expected_sym), true;
}

recursive fn lower_shift_count(
    ctx: ModelCtx&,
    pool: const AstPool&,
    m: const ProjectManifest&,
    type_prefixes: const TypePrefixEntry[:],
    aliases: const TypeAliasEntry[:],
    rhs_id: i64,
    err: u8[>..]&,
) -> Sym, bool {
    let rt_sym, rok = infer_tag(ctx, pool, rhs_id, aliases, err);
    if !rok { return SYM_EMPTY, false; }
    let rt = sym_str(ctx.arena, rt_sym);
    if is_signed_type(rt) || rt == "neg_int_lit" {
        let sdom = if is_signed_type(rt) { rt_sym } else { sym_add(ctx.arena, "i64") };
        let r_s, ok = lower_expr(ctx, pool, m, type_prefixes, aliases, rhs_id, sdom, err);
        if !ok { return SYM_EMPTY, false; }
        ctx_need(ctx, "GooseLogic.Words", "int_to_u64_wrap");
        let off = ctx.tmp.len;
        ctx.tmp.append("(int_to_u64_wrap ");
        tmp_append_wrapped(ctx.tmp, r_s);
        ctx.tmp.push(')');
        return Sym { off: off, len: ctx.tmp.len - off }, true;
    }
    let u64_tag = sym_add(ctx.arena, "u64");
    let r_s, ok = lower_expr(ctx, pool, m, type_prefixes, aliases, rhs_id, u64_tag, err);
    if !ok { return SYM_EMPTY, false; }
    let off = ctx.tmp.len;
    tmp_append_wrapped(ctx.tmp, r_s);
    return Sym { off: off, len: ctx.tmp.len - off }, true;
}

fn need_word_op3(ctx: ModelCtx&, a: const u8[:], b: const u8[:], c: const u8[:]) {
    var buf: u8[>..] = [];
    format(buf, a, b, c);
    ctx_need(ctx, "GooseLogic.Words", buf);
}

fn need_float_op4(ctx: ModelCtx&, a: const u8[:], b: const u8[:], c: const u8[:], d: const u8[:]) {
    var buf: u8[>..] = [];
    format(buf, a, b, c, d);
    ctx_need(ctx, "GooseLogic.Floats", buf);
}

recursive fn lower_int_bitop(
    ctx: ModelCtx&,
    pool: const AstPool&,
    m: const ProjectManifest&,
    type_prefixes: const TypePrefixEntry[:],
    aliases: const TypeAliasEntry[:],
    dom_sym: Sym,
    op: const u8[:],
    lhs_id: i64,
    rhs_id: i64,
    err: u8[>..]&,
) -> Sym, bool, bool {
    let bname = bit_op_name(op);
    if bname.len > 0 {
        need_word_op3(ctx, bname, "_", sym_str(ctx.arena, dom_sym));
        let l_s, lok = lower_expr(ctx, pool, m, type_prefixes, aliases, lhs_id, dom_sym, err);
        if !lok { return SYM_EMPTY, true, false; }
        let r_s, rok = lower_expr(ctx, pool, m, type_prefixes, aliases, rhs_id, dom_sym, err);
        if !rok { return SYM_EMPTY, true, false; }
        let off = ctx.tmp.len;
        format(ctx.tmp, bname, "_", sym_str(ctx.arena, dom_sym), " ");
        tmp_append_wrapped(ctx.tmp, l_s);
        ctx.tmp.push(' ');
        tmp_append_wrapped(ctx.tmp, r_s);
        return Sym { off: off, len: ctx.tmp.len - off }, true, true;
    }
    if op == "<<" || op == ">>" {
        let sh = if op == "<<" { "shl" } else { "shr" };
        need_word_op3(ctx, sh, "_", sym_str(ctx.arena, dom_sym));
        let l_s, lok = lower_expr(ctx, pool, m, type_prefixes, aliases, lhs_id, dom_sym, err);
        if !lok { return SYM_EMPTY, true, false; }
        let r_s, rok = lower_shift_count(ctx, pool, m, type_prefixes, aliases, rhs_id, err);
        if !rok { return SYM_EMPTY, true, false; }
        let off = ctx.tmp.len;
        format(ctx.tmp, sh, "_", sym_str(ctx.arena, dom_sym), " ");
        tmp_append_wrapped(ctx.tmp, l_s);
        ctx.tmp.push(' ');
        tmp_append_sym(ctx.tmp, r_s);
        return Sym { off: off, len: ctx.tmp.len - off }, true, true;
    }
    return SYM_EMPTY, false, true;
}

recursive fn lower_bool_binop(
    ctx: ModelCtx&,
    pool: const AstPool&,
    m: const ProjectManifest&,
    type_prefixes: const TypePrefixEntry[:],
    aliases: const TypeAliasEntry[:],
    op: const u8[:],
    lhs_id: i64,
    rhs_id: i64,
    err: u8[>..]&,
) -> Sym, bool {
    let btag = sym_add(ctx.arena, "bool");
    let l_s, lok = lower_expr(ctx, pool, m, type_prefixes, aliases, lhs_id, btag, err);
    if !lok { return SYM_EMPTY, false; }
    let r_s, rok = lower_expr(ctx, pool, m, type_prefixes, aliases, rhs_id, btag, err);
    if !rok { return SYM_EMPTY, false; }
    if op == "&&" || op == "||" {
        ctx_need(ctx, "std.Bool", if op == "&&" { "◌&&◌" } else { "◌||◌" });
        let off = ctx.tmp.len;
        tmp_append_wrapped(ctx.tmp, l_s);
        format(ctx.tmp, " ", op, " ");
        tmp_append_wrapped(ctx.tmp, r_s);
        return Sym { off: off, len: ctx.tmp.len - off }, true;
    }
    if op == "==" {
        ctx_need(ctx, "std.Bool", "cond");
        ctx_need(ctx, "std.Bool", "not");
        let off = ctx.tmp.len;
        ctx.tmp.append("cond ");
        tmp_append_wrapped(ctx.tmp, l_s);
        ctx.tmp.push(' ');
        tmp_append_wrapped(ctx.tmp, r_s);
        ctx.tmp.append(" (not ");
        tmp_append_wrapped(ctx.tmp, r_s);
        ctx.tmp.push(')');
        return Sym { off: off, len: ctx.tmp.len - off }, true;
    }
    if op == "!=" {
        ctx_need(ctx, "std.Bool", "cond");
        ctx_need(ctx, "std.Bool", "not");
        let off = ctx.tmp.len;
        ctx.tmp.append("cond ");
        tmp_append_wrapped(ctx.tmp, l_s);
        ctx.tmp.append(" (not ");
        tmp_append_wrapped(ctx.tmp, r_s);
        ctx.tmp.append(") ");
        tmp_append_wrapped(ctx.tmp, r_s);
        return Sym { off: off, len: ctx.tmp.len - off }, true;
    }
    lower_err3(err, sym_str(pool.arena, ctx.func), "unsupported boolean binary operator '", op, "'");
    return SYM_EMPTY, false;
}

recursive fn lower_float_binop(
    ctx: ModelCtx&,
    pool: const AstPool&,
    m: const ProjectManifest&,
    type_prefixes: const TypePrefixEntry[:],
    aliases: const TypeAliasEntry[:],
    dom_sym: Sym,
    op: const u8[:],
    lhs_id: i64,
    rhs_id: i64,
    err: u8[>..]&,
) -> Sym, bool {
    let l_s, lok = lower_expr(ctx, pool, m, type_prefixes, aliases, lhs_id, dom_sym, err);
    if !lok { return SYM_EMPTY, false; }
    let r_s, rok = lower_expr(ctx, pool, m, type_prefixes, aliases, rhs_id, dom_sym, err);
    if !rok { return SYM_EMPTY, false; }
    var dom_buf: u8[>..] = [];
    dom_buf.append(sym_str(ctx.arena, dom_sym));

    var arith_sfx: const u8[:] = "";
    if op == "+" { arith_sfx = "add"; }
    else if op == "-" { arith_sfx = "sub"; }
    else if op == "*" { arith_sfx = "mul"; }
    else if op == "/" { arith_sfx = "div"; }
    if arith_sfx.len > 0 {
        var fn_buf: u8[>..] = [];
        format(fn_buf, dom_buf, "_", arith_sfx);
        ctx_need(ctx, "GooseLogic.Floats", fn_buf);
        let off = ctx.tmp.len;
        format(ctx.tmp, fn_buf, " ");
        tmp_append_wrapped(ctx.tmp, l_s);
        ctx.tmp.push(' ');
        tmp_append_wrapped(ctx.tmp, r_s);
        return Sym { off: off, len: ctx.tmp.len - off }, true;
    }
    var cmp_sfx: const u8[:] = "";
    var swap = false;
    if op == "<" { cmp_sfx = "lt"; }
    else if op == "<=" { cmp_sfx = "le"; }
    else if op == ">" { cmp_sfx = "lt"; swap = true; }
    else if op == ">=" { cmp_sfx = "le"; swap = true; }
    else if op == "==" { cmp_sfx = "eq"; }
    if cmp_sfx.len > 0 {
        var fn_buf: u8[>..] = [];
        format(fn_buf, dom_buf, "_", cmp_sfx);
        ctx_need(ctx, "GooseLogic.Floats", fn_buf);
        let off = ctx.tmp.len;
        format(ctx.tmp, fn_buf, " ");
        tmp_append_wrapped(ctx.tmp, if swap { r_s } else { l_s });
        ctx.tmp.push(' ');
        tmp_append_wrapped(ctx.tmp, if swap { l_s } else { r_s });
        return Sym { off: off, len: ctx.tmp.len - off }, true;
    }
    if op == "!=" {
        var eq_buf: u8[>..] = [];
        format(eq_buf, dom_buf, "_eq");
        ctx_need(ctx, "std.Bool", "not");
        ctx_need(ctx, "GooseLogic.Floats", eq_buf);
        let off = ctx.tmp.len;
        format(ctx.tmp, "not (", eq_buf, " ");
        tmp_append_wrapped(ctx.tmp, l_s);
        ctx.tmp.push(' ');
        tmp_append_wrapped(ctx.tmp, r_s);
        ctx.tmp.push(')');
        return Sym { off: off, len: ctx.tmp.len - off }, true;
    }
    lower_err3(err, sym_str(pool.arena, ctx.func), "unsupported float binary operator '", op, "'");
    return SYM_EMPTY, false;
}

recursive fn lower_vec_binop(
    ctx: ModelCtx&,
    pool: const AstPool&,
    m: const ProjectManifest&,
    type_prefixes: const TypePrefixEntry[:],
    aliases: const TypeAliasEntry[:],
    dom_sym: Sym,
    op: const u8[:],
    lhs_id: i64,
    rhs_id: i64,
    err: u8[>..]&,
) -> Sym, bool {
    let lt_sym, lok = infer_tag(ctx, pool, lhs_id, aliases, err);
    if !lok { return SYM_EMPTY, false; }
    let rt_sym, rok = infer_tag(ctx, pool, rhs_id, aliases, err);
    if !rok { return SYM_EMPTY, false; }
    let is_d3 = sym_eq(ctx.arena, dom_sym, "double3");
    let lt_eq = sym_eq2(ctx.arena, lt_sym, dom_sym);
    let rt_eq = sym_eq2(ctx.arena, rt_sym, dom_sym);
    if op == "*" && (lt_eq != rt_eq) {
        let vec_id = if lt_eq { lhs_id } else { rhs_id };
        let sca_id = if lt_eq { rhs_id } else { lhs_id };
        let sca_tag = sym_add(ctx.arena, if is_d3 { "f64" } else { "f32" });
        let v_s, vok = lower_expr(ctx, pool, m, type_prefixes, aliases, vec_id, dom_sym, err);
        if !vok { return SYM_EMPTY, false; }
        let s_s, sok = lower_expr(ctx, pool, m, type_prefixes, aliases, sca_id, sca_tag, err);
        if !sok { return SYM_EMPTY, false; }
        let fn_name = if is_d3 { "double3_scale" } else { "float3_scale" };
        ctx_need(ctx, "GooseLogic.Floats", fn_name);
        let off = ctx.tmp.len;
        format(ctx.tmp, fn_name, " ");
        tmp_append_wrapped(ctx.tmp, v_s);
        ctx.tmp.push(' ');
        tmp_append_wrapped(ctx.tmp, s_s);
        return Sym { off: off, len: ctx.tmp.len - off }, true;
    }
    if op == "+" || op == "-" || op == "*" {
        let l_s, l2ok = lower_expr(ctx, pool, m, type_prefixes, aliases, lhs_id, dom_sym, err);
        if !l2ok { return SYM_EMPTY, false; }
        let r_s, r2ok = lower_expr(ctx, pool, m, type_prefixes, aliases, rhs_id, dom_sym, err);
        if !r2ok { return SYM_EMPTY, false; }
        let sfx = if op == "+" { "add" } else if op == "-" { "sub" } else { "mul" };
        var fn_buf: u8[>..] = [];
        format(fn_buf, if is_d3 { "double3" } else { "float3" }, "_", sfx);
        ctx_need(ctx, "GooseLogic.Floats", fn_buf);
        let off = ctx.tmp.len;
        format(ctx.tmp, fn_buf, " ");
        tmp_append_wrapped(ctx.tmp, l_s);
        ctx.tmp.push(' ');
        tmp_append_wrapped(ctx.tmp, r_s);
        return Sym { off: off, len: ctx.tmp.len - off }, true;
    }
    err.clear();
    format(err, "in ", sym_str(pool.arena, ctx.func), ": unsupported ", sym_str(ctx.arena, dom_sym), " binary operator '", op, "'");
    return SYM_EMPTY, false;
}

recursive fn lower_signed_binop(
    ctx: ModelCtx&,
    pool: const AstPool&,
    m: const ProjectManifest&,
    type_prefixes: const TypePrefixEntry[:],
    aliases: const TypeAliasEntry[:],
    dom_sym: Sym,
    op: const u8[:],
    lhs_id: i64,
    rhs_id: i64,
    err: u8[>..]&,
) -> Sym, bool {
    let bit_res, bit_matched, bit_ok = lower_int_bitop(
        ctx, pool, m, type_prefixes, aliases, dom_sym, op, lhs_id, rhs_id, err,
    );
    if bit_matched { return bit_res, bit_ok; }
    let l_s, lok = lower_expr(ctx, pool, m, type_prefixes, aliases, lhs_id, dom_sym, err);
    if !lok { return SYM_EMPTY, false; }
    let r_s, rok = lower_expr(ctx, pool, m, type_prefixes, aliases, rhs_id, dom_sym, err);
    if !rok { return SYM_EMPTY, false; }

    var wrap_op: const u8[:] = "";
    if op == "+" { wrap_op = "add"; }
    else if op == "-" { wrap_op = "sub"; }
    else if op == "*" { wrap_op = "mul"; }
    if wrap_op.len > 0 {
        var fn_buf: u8[>..] = [];
        format(fn_buf, wrap_op, "_", sym_str(ctx.arena, dom_sym), "_wrap");
        ctx_need(ctx, "GooseLogic.Words", fn_buf);
        let off = ctx.tmp.len;
        format(ctx.tmp, fn_buf, " ");
        tmp_append_wrapped(ctx.tmp, l_s);
        ctx.tmp.push(' ');
        tmp_append_wrapped(ctx.tmp, r_s);
        return Sym { off: off, len: ctx.tmp.len - off }, true;
    }
    if op == "/" {
        ctx_need(ctx, "RattleIntegers.Integer", "◌/ℤ◌");
        let off = ctx.tmp.len;
        tmp_append_wrapped(ctx.tmp, l_s);
        ctx.tmp.append(" /ℤ ");
        tmp_append_wrapped(ctx.tmp, r_s);
        return Sym { off: off, len: ctx.tmp.len - off }, true;
    }
    if op == "%" {
        ctx_need(ctx, "GooseLogic.Words", "int_mod_euclid");
        let off = ctx.tmp.len;
        ctx.tmp.append("int_mod_euclid ");
        tmp_append_wrapped(ctx.tmp, l_s);
        ctx.tmp.push(' ');
        tmp_append_wrapped(ctx.tmp, r_s);
        return Sym { off: off, len: ctx.tmp.len - off }, true;
    }
    var cmp_fn: const u8[:] = "";
    var swap = false;
    if op == "<" { cmp_fn = "ltb_ℤ"; }
    else if op == "<=" { cmp_fn = "leb_ℤ"; }
    else if op == ">" { cmp_fn = "ltb_ℤ"; swap = true; }
    else if op == ">=" { cmp_fn = "leb_ℤ"; swap = true; }
    else if op == "==" { cmp_fn = "eqb_ℤ"; }
    if cmp_fn.len > 0 {
        ctx_need(ctx, "RattleIntegers.Integer", cmp_fn);
        let off = ctx.tmp.len;
        format(ctx.tmp, cmp_fn, " ");
        tmp_append_wrapped(ctx.tmp, if swap { r_s } else { l_s });
        ctx.tmp.push(' ');
        tmp_append_wrapped(ctx.tmp, if swap { l_s } else { r_s });
        return Sym { off: off, len: ctx.tmp.len - off }, true;
    }
    if op == "!=" {
        ctx_need(ctx, "std.Bool", "not");
        ctx_need(ctx, "RattleIntegers.Integer", "eqb_ℤ");
        let off = ctx.tmp.len;
        ctx.tmp.append("not (eqb_ℤ ");
        tmp_append_wrapped(ctx.tmp, l_s);
        ctx.tmp.push(' ');
        tmp_append_wrapped(ctx.tmp, r_s);
        ctx.tmp.push(')');
        return Sym { off: off, len: ctx.tmp.len - off }, true;
    }
    lower_err3(err, sym_str(pool.arena, ctx.func), "unsupported signed binary operator '", op, "'");
    return SYM_EMPTY, false;
}

recursive fn lower_unsigned_binop(
    ctx: ModelCtx&,
    pool: const AstPool&,
    m: const ProjectManifest&,
    type_prefixes: const TypePrefixEntry[:],
    aliases: const TypeAliasEntry[:],
    dom_sym: Sym,
    op: const u8[:],
    lhs_id: i64,
    rhs_id: i64,
    err: u8[>..]&,
) -> Sym, bool {
    let bit_res, bit_matched, bit_ok = lower_int_bitop(
        ctx, pool, m, type_prefixes, aliases, dom_sym, op, lhs_id, rhs_id, err,
    );
    if bit_matched { return bit_res, bit_ok; }
    let l_s, lok = lower_expr(ctx, pool, m, type_prefixes, aliases, lhs_id, dom_sym, err);
    if !lok { return SYM_EMPTY, false; }
    let r_s, rok = lower_expr(ctx, pool, m, type_prefixes, aliases, rhs_id, dom_sym, err);
    if !rok { return SYM_EMPTY, false; }

    var wrap_op: const u8[:] = "";
    if op == "+" { wrap_op = "add"; }
    else if op == "-" { wrap_op = "sub"; }
    else if op == "*" { wrap_op = "mul"; }
    if wrap_op.len > 0 {
        var fn_buf: u8[>..] = [];
        format(fn_buf, wrap_op, "_", sym_str(ctx.arena, dom_sym), "_wrap");
        ctx_need(ctx, "GooseLogic.Words", fn_buf);
        let off = ctx.tmp.len;
        format(ctx.tmp, fn_buf, " ");
        tmp_append_wrapped(ctx.tmp, l_s);
        ctx.tmp.push(' ');
        tmp_append_wrapped(ctx.tmp, r_s);
        return Sym { off: off, len: ctx.tmp.len - off }, true;
    }
    if op == "/" || op == "%" {
        ctx.use_nat_qual = true;
        let off = ctx.tmp.len;
        format(ctx.tmp, "Nat.◌", op, "◌ ");
        tmp_append_wrapped(ctx.tmp, l_s);
        ctx.tmp.push(' ');
        tmp_append_wrapped(ctx.tmp, r_s);
        return Sym { off: off, len: ctx.tmp.len - off }, true;
    }
    var cmp_fn: const u8[:] = "";
    var swap = false;
    if op == "<" { cmp_fn = "ltb"; }
    else if op == "<=" { cmp_fn = "leb"; }
    else if op == ">" { cmp_fn = "ltb"; swap = true; }
    else if op == ">=" { cmp_fn = "leb"; swap = true; }
    else if op == "==" { cmp_fn = "eqb"; }
    if cmp_fn.len > 0 {
        ctx_need(ctx, "native.Bool", cmp_fn);
        let off = ctx.tmp.len;
        format(ctx.tmp, cmp_fn, " ");
        tmp_append_wrapped(ctx.tmp, if swap { r_s } else { l_s });
        ctx.tmp.push(' ');
        tmp_append_wrapped(ctx.tmp, if swap { l_s } else { r_s });
        return Sym { off: off, len: ctx.tmp.len - off }, true;
    }
    if op == "!=" {
        ctx_need(ctx, "std.Bool", "not");
        ctx_need(ctx, "native.Bool", "eqb");
        let off = ctx.tmp.len;
        ctx.tmp.append("not (eqb ");
        tmp_append_wrapped(ctx.tmp, l_s);
        ctx.tmp.push(' ');
        tmp_append_wrapped(ctx.tmp, r_s);
        ctx.tmp.push(')');
        return Sym { off: off, len: ctx.tmp.len - off }, true;
    }
    lower_err3(err, sym_str(pool.arena, ctx.func), "unsupported unsigned binary operator '", op, "'");
    return SYM_EMPTY, false;
}

recursive fn lower_binary_parts(
    ctx: ModelCtx&,
    pool: const AstPool&,
    m: const ProjectManifest&,
    type_prefixes: const TypePrefixEntry[:],
    aliases: const TypeAliasEntry[:],
    op: const u8[:],
    lhs_id: i64,
    rhs_id: i64,
    expected_sym: Sym,
    err: u8[>..]&,
) -> Sym, bool {
    if op == "&&" || op == "||" {
        return lower_bool_binop(ctx, pool, m, type_prefixes, aliases, op, lhs_id, rhs_id, err);
    }
    let dom_sym, dok = resolve_binary_domain_parts(ctx, pool, aliases, op, lhs_id, rhs_id, expected_sym, err);
    if !dok { return SYM_EMPTY, false; }
    let dom = sym_str(ctx.arena, dom_sym);
    if dom == "bool" {
        return lower_bool_binop(ctx, pool, m, type_prefixes, aliases, op, lhs_id, rhs_id, err);
    }
    if dom == "double3" || dom == "float3" {
        return lower_vec_binop(ctx, pool, m, type_prefixes, aliases, dom_sym, op, lhs_id, rhs_id, err);
    }
    var term = SYM_EMPTY;
    var ok = false;
    if dom == "f64" || dom == "f32" {
        term, ok = lower_float_binop(ctx, pool, m, type_prefixes, aliases, dom_sym, op, lhs_id, rhs_id, err);
    } else if is_signed_type(dom) {
        term, ok = lower_signed_binop(ctx, pool, m, type_prefixes, aliases, dom_sym, op, lhs_id, rhs_id, err);
    } else {
        term, ok = lower_unsigned_binop(ctx, pool, m, type_prefixes, aliases, dom_sym, op, lhs_id, rhs_id, err);
    }
    if !ok { return SYM_EMPTY, false; }
    let is_cmp = op == "==" || op == "!=" || op == "<" || op == "<=" || op == ">" || op == ">=";
    if is_cmp {
        return coerce_term_str(ctx, term, "bool", expected_sym), true;
    }
    return coerce_term(ctx, term, dom_sym, expected_sym), true;
}

// ---- Cast lowering

recursive fn lower_cast(
    ctx: ModelCtx&,
    pool: const AstPool&,
    m: const ProjectManifest&,
    type_prefixes: const TypePrefixEntry[:],
    aliases: const TypeAliasEntry[:],
    expr: ExprNode,
    err: u8[>..]&,
) -> Sym, Sym, bool {
    let target_sym, tok = type_tag(ctx, pool, expr.b, aliases, err);
    if !tok { return SYM_EMPTY, SYM_EMPTY, false; }
    var src_sym, sok = infer_tag(ctx, pool, expr.a, aliases, err);
    if !sok { return SYM_EMPTY, SYM_EMPTY, false; }
    if sym_eq(ctx.arena, src_sym, "float_lit") {
        src_sym = sym_add(ctx.arena, if sym_eq(ctx.arena, target_sym, "f32") { "f32" } else { "f64" });
    }
    let src = sym_str(ctx.arena, src_sym);
    let target = sym_str(ctx.arena, target_sym);

    if is_float_type(src) {
        if is_float_type(target) {
            let inner, iok = lower_expr(ctx, pool, m, type_prefixes, aliases, expr.a, src_sym, err);
            if !iok { return SYM_EMPTY, SYM_EMPTY, false; }
            return coerce_term(ctx, inner, src_sym, target_sym), target_sym, true;
        }
        if is_unsigned_type(target) {
            if !expr.flag {
                lower_err3(
                    err,
                    sym_str(pool.arena, ctx.func),
                    "checked float-to-",
                    target,
                    " cast 'as' is not supported in pure models; use 'as!'",
                );
                return SYM_EMPTY, SYM_EMPTY, false;
            }
            need_float_op4(ctx, sym_str(ctx.arena, src_sym), "_to_", sym_str(ctx.arena, target_sym), "_wrap");
            let inner, iok = lower_expr(ctx, pool, m, type_prefixes, aliases, expr.a, src_sym, err);
            if !iok { return SYM_EMPTY, SYM_EMPTY, false; }
            let off = ctx.tmp.len;
            format(ctx.tmp, sym_str(ctx.arena, src_sym), "_to_", sym_str(ctx.arena, target_sym), "_wrap ");
            tmp_append_wrapped(ctx.tmp, inner);
            return Sym { off: off, len: ctx.tmp.len - off }, target_sym, true;
        }
        err.clear();
        format(err, "in ", sym_str(pool.arena, ctx.func), ": unsupported float cast from '", src, "' to '", target, "'");
        return SYM_EMPTY, SYM_EMPTY, false;
    }

    if is_float_type(target) {
        let eff_src = if src == "int_lit" || src == "neg_int_lit" {
            sym_add(ctx.arena, "i64")
        } else {
            src_sym
        };
        let lower_t = if !sym_is_empty(eff_src) { eff_src } else { target_sym };
        let inner, iok = lower_expr(ctx, pool, m, type_prefixes, aliases, expr.a, lower_t, err);
        if !iok { return SYM_EMPTY, SYM_EMPTY, false; }
        return coerce_term(ctx, inner, eff_src, target_sym), target_sym, true;
    }

    if is_unsigned_type(target) {
        if is_signed_type(src) || src == "neg_int_lit" {
            let sdom = if is_signed_type(src) { src_sym } else { sym_add(ctx.arena, "i64") };
            let inner, iok = lower_expr(ctx, pool, m, type_prefixes, aliases, expr.a, sdom, err);
            if !iok { return SYM_EMPTY, SYM_EMPTY, false; }
            var fn_buf: u8[>..] = [];
            format(fn_buf, "int_to_", sym_str(ctx.arena, target_sym), "_wrap");
            ctx_need(ctx, "GooseLogic.Words", fn_buf);
            let off = ctx.tmp.len;
            format(ctx.tmp, fn_buf, " ");
            tmp_append_wrapped(ctx.tmp, inner);
            return Sym { off: off, len: ctx.tmp.len - off }, target_sym, true;
        }
        if is_unsigned_type(src) || src == "int_lit" {
            let lower_t = if is_unsigned_type(src) { src_sym } else { target_sym };
            let raw, rok = lower_expr(ctx, pool, m, type_prefixes, aliases, expr.a, lower_t, err);
            if !rok { return SYM_EMPTY, SYM_EMPTY, false; }
            let s2 = sym_str(ctx.arena, src_sym);
            let t2 = sym_str(ctx.arena, target_sym);
            let narrowing = is_unsigned_type(s2) && int_width(t2) < int_width(s2);
            if expr.flag || narrowing {
                var fn_buf: u8[>..] = [];
                format(fn_buf, "wrap_", t2);
                ctx_need(ctx, "GooseLogic.Words", fn_buf);
                let off = ctx.tmp.len;
                format(ctx.tmp, fn_buf, " ");
                tmp_append_wrapped(ctx.tmp, raw);
                return Sym { off: off, len: ctx.tmp.len - off }, target_sym, true;
            }
            return raw, target_sym, true;
        }
        err.clear();
        format(err, "in ", sym_str(pool.arena, ctx.func), ": unsupported cast from '", src, "' to '", target, "'");
        return SYM_EMPTY, SYM_EMPTY, false;
    }

    if is_signed_type(target) {
        if is_unsigned_type(src) {
            let inner, iok = lower_expr(ctx, pool, m, type_prefixes, aliases, expr.a, src_sym, err);
            if !iok { return SYM_EMPTY, SYM_EMPTY, false; }
            ctx_need(ctx, "RattleIntegers.Integer", "pos");
            let s2 = sym_str(ctx.arena, src_sym);
            let t2 = sym_str(ctx.arena, target_sym);
            if expr.flag || int_width(t2) <= int_width(s2) {
                var fn_buf: u8[>..] = [];
                format(fn_buf, "wrap_", t2);
                ctx_need(ctx, "GooseLogic.Words", fn_buf);
                let off = ctx.tmp.len;
                format(ctx.tmp, fn_buf, " (pos ");
                tmp_append_wrapped(ctx.tmp, inner);
                ctx.tmp.push(')');
                return Sym { off: off, len: ctx.tmp.len - off }, target_sym, true;
            }
            let off = ctx.tmp.len;
            ctx.tmp.append("pos ");
            tmp_append_wrapped(ctx.tmp, inner);
            return Sym { off: off, len: ctx.tmp.len - off }, target_sym, true;
        }
        if is_signed_type(src) || src == "int_lit" || src == "neg_int_lit" {
            let lower_t = if is_signed_type(src) { src_sym } else { target_sym };
            let raw, rok = lower_expr(ctx, pool, m, type_prefixes, aliases, expr.a, lower_t, err);
            if !rok { return SYM_EMPTY, SYM_EMPTY, false; }
            let s2 = sym_str(ctx.arena, src_sym);
            let t2 = sym_str(ctx.arena, target_sym);
            let narrowing = is_signed_type(s2) && int_width(t2) < int_width(s2);
            if expr.flag || narrowing {
                var fn_buf: u8[>..] = [];
                format(fn_buf, "wrap_", t2);
                ctx_need(ctx, "GooseLogic.Words", fn_buf);
                let off = ctx.tmp.len;
                format(ctx.tmp, fn_buf, " ");
                tmp_append_wrapped(ctx.tmp, raw);
                return Sym { off: off, len: ctx.tmp.len - off }, target_sym, true;
            }
            return raw, target_sym, true;
        }
        err.clear();
        format(err, "in ", sym_str(pool.arena, ctx.func), ": unsupported cast from '", src, "' to '", target, "'");
        return SYM_EMPTY, SYM_EMPTY, false;
    }

    err.clear();
    format(err, "in ", sym_str(pool.arena, ctx.func), ": unsupported cast from '", src, "' to '", target, "'");
    return SYM_EMPTY, SYM_EMPTY, false;
}

// ---- Call lowering

recursive fn lower_call(
    ctx: ModelCtx&,
    pool: const AstPool&,
    m: const ProjectManifest&,
    type_prefixes: const TypePrefixEntry[:],
    aliases: const TypeAliasEntry[:],
    expr: ExprNode,
    expected_sym: Sym,
    err: u8[>..]&,
) -> Sym, bool {
    if expr.a == NO_ID || pool.exprs[expr.a].kind != EX_IDENT {
        lower_err(err, sym_str(pool.arena, ctx.func), "only direct function calls are supported in pure models");
        return SYM_EMPTY, false;
    }
    let name_sym = pool.exprs[expr.a].sym;
    let name = sym_str(pool.arena, name_sym);
    if sym_eq2(pool.arena, name_sym, ctx.func) {
        lower_err3(err, sym_str(pool.arena, ctx.func), "recursive function '", name, "' is not supported in pure models");
        return SYM_EMPTY, false;
    }
    if is_declared_fn(ctx, pool, name) {
        let p_off, p_len, _ = lookup_fn_params(ctx, pool, name);
        let call_off = ctx.tmp.len;
        // Build into a fresh range in ctx.tmp: lower each arg first into tmp,
        // wait: we can lower args iteratively if we record their Syms?
        // Better: since we don't want a live Sym[>..] across recursive calls,
        // lower each arg and append directly! Wait: lowering arg[i] writes to ctx.tmp
        // at the end, so if we build the call string in ctx.tmp at the same time,
        // arg[i] would interleave with the call string!
        // Instead, use a balanced stack? Or lower into a local? No, we can push
        // arg Syms onto a scratch Sym[>..] field or use recursion!
        // Even simpler: a tiny recursive helper `lower_call_args`!
        let args_s, aok = lower_call_args(
            ctx, pool, m, type_prefixes, aliases,
            expr.list_off, expr.list_len, p_off, p_len, 0, err,
        );
        if !aok { return SYM_EMPTY, false; }
        let out_off = ctx.tmp.len;
        ctx.tmp.append(name);
        if args_s.len > 0 {
            ctx.tmp.push(' ');
            tmp_append_sym(ctx.tmp, args_s);
        }
        let call_term = Sym { off: out_off, len: ctx.tmp.len - out_off };
        let rtag, _ = lookup_fn_return(ctx, pool, name);
        return coerce_term(ctx, call_term, rtag, expected_sym), true;
    }

    // Builtins
    let short = strip_namespace(name);
    let b_arg, b_ret, b_fn, b_ok = bitcast_builtin_info(short);
    if b_ok && expr.list_len == 1 {
        ctx_need(ctx, "GooseLogic.Floats", b_fn);
        let arg_tag = sym_add(ctx.arena, b_arg);
        let a_s, aok = lower_expr(ctx, pool, m, type_prefixes, aliases, pool.expr_ids[expr.list_off], arg_tag, err);
        if !aok { return SYM_EMPTY, false; }
        let off = ctx.tmp.len;
        format(ctx.tmp, b_fn, " ");
        tmp_append_wrapped(ctx.tmp, a_s);
        let term = Sym { off: off, len: ctx.tmp.len - off };
        return coerce_term_str(ctx, term, b_ret, expected_sym), true;
    }
    if (name == "min" || name == "max") && expr.list_len == 2 {
        let a0 = pool.expr_ids[expr.list_off];
        let a1 = pool.expr_ids[expr.list_off + 1];
        let dom_sym, dok = resolve_binary_domain_parts(ctx, pool, aliases, "<", a0, a1, expected_sym, err);
        if !dok { return SYM_EMPTY, false; }
        let a_s, aok = lower_expr(ctx, pool, m, type_prefixes, aliases, a0, dom_sym, err);
        if !aok { return SYM_EMPTY, false; }
        let b_s, bok = lower_expr(ctx, pool, m, type_prefixes, aliases, a1, dom_sym, err);
        if !bok { return SYM_EMPTY, false; }
        let dom = sym_str(ctx.arena, dom_sym);
        var fn_buf: u8[>..] = [];
        if dom == "f64" || dom == "f32" {
            format(fn_buf, dom, "_", name);
            ctx_need(ctx, "GooseLogic.Floats", fn_buf);
        } else {
            format(fn_buf, if is_signed_type(dom) { "int_" } else { "nat_" }, name);
            ctx_need(ctx, "GooseLogic.Words", fn_buf);
        }
        let off = ctx.tmp.len;
        format(ctx.tmp, fn_buf, " ");
        tmp_append_wrapped(ctx.tmp, a_s);
        ctx.tmp.push(' ');
        tmp_append_wrapped(ctx.tmp, b_s);
        let term = Sym { off: off, len: ctx.tmp.len - off };
        return coerce_term(ctx, term, dom_sym, expected_sym), true;
    }
    if (name == "abs" || name == "sqrt") && expr.list_len == 1 {
        let arg_id = pool.expr_ids[expr.list_off];
        let at_sym, aok = infer_tag(ctx, pool, arg_id, aliases, err);
        if !aok { return SYM_EMPTY, false; }
        let at = sym_str(ctx.arena, at_sym);
        if at == "float_lit" || (name == "sqrt" && !is_float_type(at)) {
            let ft = sym_add(ctx.arena, if sym_eq(ctx.arena, expected_sym, "f32") { "f32" } else { "f64" });
            let a_s, ok2 = lower_expr(ctx, pool, m, type_prefixes, aliases, arg_id, ft, err);
            if !ok2 { return SYM_EMPTY, false; }
            var fn_buf: u8[>..] = [];
            format(fn_buf, sym_str(ctx.arena, ft), "_", name);
            ctx_need(ctx, "GooseLogic.Floats", fn_buf);
            let off = ctx.tmp.len;
            format(ctx.tmp, fn_buf, " ");
            tmp_append_wrapped(ctx.tmp, a_s);
            let term = Sym { off: off, len: ctx.tmp.len - off };
            return coerce_term(ctx, term, ft, expected_sym), true;
        }
        if is_float_type(at) {
            let a_s, ok2 = lower_expr(ctx, pool, m, type_prefixes, aliases, arg_id, at_sym, err);
            if !ok2 { return SYM_EMPTY, false; }
            var fn_buf: u8[>..] = [];
            format(fn_buf, sym_str(ctx.arena, at_sym), "_", name);
            ctx_need(ctx, "GooseLogic.Floats", fn_buf);
            let off = ctx.tmp.len;
            format(ctx.tmp, fn_buf, " ");
            tmp_append_wrapped(ctx.tmp, a_s);
            let term = Sym { off: off, len: ctx.tmp.len - off };
            return coerce_term(ctx, term, at_sym, expected_sym), true;
        }
        if name == "abs" && (is_signed_type(at) || at == "neg_int_lit") {
            let sdom = if is_signed_type(at) { at_sym } else { sym_add(ctx.arena, "i64") };
            let a_s, ok2 = lower_expr(ctx, pool, m, type_prefixes, aliases, arg_id, sdom, err);
            if !ok2 { return SYM_EMPTY, false; }
            ctx_need(ctx, "GooseLogic.Words", "int_abs");
            let off = ctx.tmp.len;
            ctx.tmp.append("int_abs ");
            tmp_append_wrapped(ctx.tmp, a_s);
            let term = Sym { off: off, len: ctx.tmp.len - off };
            return coerce_term(ctx, term, sdom, expected_sym), true;
        }
    }
    if name == "dot" && expr.list_len == 2 {
        let a0 = pool.expr_ids[expr.list_off];
        let a1 = pool.expr_ids[expr.list_off + 1];
        let at_sym, aok = infer_tag(ctx, pool, a0, aliases, err);
        if !aok { return SYM_EMPTY, false; }
        let at = sym_str(ctx.arena, at_sym);
        if at == "double3" || at == "float3" {
            let is_d3 = at == "double3";
            let a_s, ok0 = lower_expr(ctx, pool, m, type_prefixes, aliases, a0, at_sym, err);
            if !ok0 { return SYM_EMPTY, false; }
            let b_s, ok1 = lower_expr(ctx, pool, m, type_prefixes, aliases, a1, at_sym, err);
            if !ok1 { return SYM_EMPTY, false; }
            let fn_name = if is_d3 { "double3_dot" } else { "float3_dot" };
            ctx_need(ctx, "GooseLogic.Floats", fn_name);
            let off = ctx.tmp.len;
            format(ctx.tmp, fn_name, " ");
            tmp_append_wrapped(ctx.tmp, a_s);
            ctx.tmp.push(' ');
            tmp_append_wrapped(ctx.tmp, b_s);
            let term = Sym { off: off, len: ctx.tmp.len - off };
            return coerce_term_str(ctx, term, if is_d3 { "f64" } else { "f32" }, expected_sym), true;
        }
    }

    lower_err3(
        err,
        sym_str(pool.arena, ctx.func),
        "unsupported call to '",
        name,
        "' (add to model-fns if it is a pure helper)",
    );
    return SYM_EMPTY, false;
}

recursive fn lower_call_args(
    ctx: ModelCtx&,
    pool: const AstPool&,
    m: const ProjectManifest&,
    type_prefixes: const TypePrefixEntry[:],
    aliases: const TypeAliasEntry[:],
    args_off: i64,
    args_len: i64,
    p_off: i64,
    p_len: i64,
    idx: i64,
    err: u8[>..]&,
) -> Sym, bool {
    if idx >= args_len { return SYM_EMPTY, true; }
    let ptag = if idx < p_len { ctx.fn_param_tags[p_off + idx] } else { SYM_EMPTY };
    let head, ok = lower_expr(ctx, pool, m, type_prefixes, aliases, pool.expr_ids[args_off + idx], ptag, err);
    if !ok { return SYM_EMPTY, false; }
    let rest, rok = lower_call_args(ctx, pool, m, type_prefixes, aliases, args_off, args_len, p_off, p_len, idx + 1, err);
    if !rok { return SYM_EMPTY, false; }
    let off = ctx.tmp.len;
    tmp_append_wrapped(ctx.tmp, head);
    if rest.len > 0 {
        ctx.tmp.push(' ');
        tmp_append_sym(ctx.tmp, rest);
    }
    return Sym { off: off, len: ctx.tmp.len - off }, true;
}

// ---- Struct and enum variant literals

// Find the FieldInit expr matching field index `fidx` with name `fname` in `expr.list_off..`.
fn find_field_init_expr(
    pool: const AstPool&,
    expr: ExprNode,
    fidx: i64,
    fname: const u8[:],
) -> i64, bool {
    for i in 0..expr.list_len {
        let fi = pool.field_inits[expr.list_off + i];
        if sym_is_empty(fi.name) {
            if i == fidx { return fi.expr, true; }
        } else {
            if sym_eq(pool.arena, fi.name, fname) { return fi.expr, true; }
        }
    }
    return NO_ID, false;
}

fn validate_field_inits_count(
    pool: const AstPool&,
    func: const u8[:],
    type_name: const u8[:],
    expr: ExprNode,
    fcount: i64,
    err: u8[>..]&,
) -> bool {
    for i in 0..expr.list_len {
        let fi = pool.field_inits[expr.list_off + i];
        if sym_is_empty(fi.name) && i >= fcount {
            return lower_err3(err, func, "too many positional fields for '", type_name, "'");
        }
    }
    return true;
}

recursive fn lower_vec3_fields(
    ctx: ModelCtx&,
    pool: const AstPool&,
    m: const ProjectManifest&,
    type_prefixes: const TypePrefixEntry[:],
    aliases: const TypeAliasEntry[:],
    expr: ExprNode,
    scalar_tag: Sym,
    idx: i64,
    err: u8[>..]&,
) -> Sym, bool {
    if idx >= 3 { return SYM_EMPTY, true; }
    let fname = if idx == 0 { "x" } else if idx == 1 { "y" } else { "z" };
    let fexpr, found = find_field_init_expr(pool, expr, idx, fname);
    if !found {
        lower_err3(err, sym_str(pool.arena, ctx.func), "incomplete literal for '", sym_str(pool.arena, expr.sym), "'");
        return SYM_EMPTY, false;
    }
    let val_s, ok = lower_non_tail(ctx, pool, m, type_prefixes, aliases, fexpr, scalar_tag, err);
    if !ok { return SYM_EMPTY, false; }
    let rest, rok = lower_vec3_fields(ctx, pool, m, type_prefixes, aliases, expr, scalar_tag, idx + 1, err);
    if !rok { return SYM_EMPTY, false; }
    let off = ctx.tmp.len;
    format(ctx.tmp, fname, " = ");
    tmp_append_sym(ctx.tmp, val_s);
    if rest.len > 0 {
        ctx.tmp.append("; ");
        tmp_append_sym(ctx.tmp, rest);
    }
    return Sym { off: off, len: ctx.tmp.len - off }, true;
}

recursive fn lower_named_fields(
    ctx: ModelCtx&,
    pool: const AstPool&,
    m: const ProjectManifest&,
    type_prefixes: const TypePrefixEntry[:],
    aliases: const TypeAliasEntry[:],
    expr: ExprNode,
    f_off: i64,
    f_len: i64,
    idx: i64,
    as_record: bool,
    err: u8[>..]&,
) -> Sym, bool {
    if idx >= f_len { return SYM_EMPTY, true; }
    let fdef = ctx.sfields[f_off + idx];
    let fname = sym_str(pool.arena, fdef.name);
    let fexpr, found = find_field_init_expr(pool, expr, idx, fname);
    if !found {
        lower_err3(err, sym_str(pool.arena, ctx.func), "incomplete literal for '", sym_str(pool.arena, expr.sym), "'");
        return SYM_EMPTY, false;
    }
    let val_s, ok = lower_non_tail(ctx, pool, m, type_prefixes, aliases, fexpr, fdef.tag, err);
    if !ok { return SYM_EMPTY, false; }
    let rest, rok = lower_named_fields(
        ctx, pool, m, type_prefixes, aliases, expr, f_off, f_len, idx + 1, as_record, err,
    );
    if !rok { return SYM_EMPTY, false; }
    let off = ctx.tmp.len;
    if as_record {
        format(ctx.tmp, fname, " = ");
        tmp_append_sym(ctx.tmp, val_s);
        if rest.len > 0 {
            ctx.tmp.append("; ");
            tmp_append_sym(ctx.tmp, rest);
        }
    } else {
        tmp_append_wrapped(ctx.tmp, val_s);
        if rest.len > 0 {
            ctx.tmp.push(' ');
            tmp_append_sym(ctx.tmp, rest);
        }
    }
    return Sym { off: off, len: ctx.tmp.len - off }, true;
}

recursive fn lower_struct_lit(
    ctx: ModelCtx&,
    pool: const AstPool&,
    m: const ProjectManifest&,
    type_prefixes: const TypePrefixEntry[:],
    aliases: const TypeAliasEntry[:],
    expr: ExprNode,
    err: u8[>..]&,
) -> Sym, bool {
    let tname = sym_str(pool.arena, expr.sym);
    if expr.flag {
        lower_err3(
            err,
            sym_str(pool.arena, ctx.func),
            "partial default struct literal '",
            tname,
            " { .. }' is not supported in pure models",
        );
        return SYM_EMPTY, false;
    }
    let dot = find(tname, ".");
    if dot >= 0 {
        let ename = tname[..dot];
        let vname = tname[dot + 1..];
        let vi = lookup_enum_variant(ctx, pool, ename, vname);
        if vi < 0 {
            lower_err3(err, sym_str(pool.arena, ctx.func), "unknown enum variant '", tname, "'");
            return SYM_EMPTY, false;
        }
        let vinfo = ctx.enum_variants[vi];
        if !validate_field_inits_count(pool, sym_str(pool.arena, ctx.func), tname, expr, vinfo.fields_len, err) {
            return SYM_EMPTY, false;
        }
        let ctor_sym = ctx_need_prefixed_ctor(ctx, pool, m, type_prefixes, ename, vname);
        if vinfo.fields_len == 0 {
            if expr.list_len > 0 {
                lower_err3(err, sym_str(pool.arena, ctx.func), "too many positional fields for '", tname, "'");
                return SYM_EMPTY, false;
            }
            return sym_add(ctx.tmp, sym_str(ctx.arena, ctor_sym)), true;
        }
        let args_s, ok = lower_named_fields(
            ctx, pool, m, type_prefixes, aliases, expr, vinfo.fields_off, vinfo.fields_len, 0, false, err,
        );
        if !ok { return SYM_EMPTY, false; }
        let off = ctx.tmp.len;
        ctx.tmp.append(sym_str(ctx.arena, ctor_sym));
        ctx.tmp.push(' ');
        tmp_append_sym(ctx.tmp, args_s);
        return Sym { off: off, len: ctx.tmp.len - off }, true;
    }
    if tname == "double3" || tname == "float3" {
        if !validate_field_inits_count(pool, sym_str(pool.arena, ctx.func), tname, expr, 3, err) {
            return SYM_EMPTY, false;
        }
        let is_d3 = tname == "double3";
        ctx_need(ctx, "GooseLogic.Floats", if is_d3 { "Double3" } else { "Float3" });
        let stag = sym_add(ctx.arena, if is_d3 { "f64" } else { "f32" });
        let fields_s, ok = lower_vec3_fields(ctx, pool, m, type_prefixes, aliases, expr, stag, 0, err);
        if !ok { return SYM_EMPTY, false; }
        let off = ctx.tmp.len;
        ctx.tmp.append("record { ");
        tmp_append_sym(ctx.tmp, fields_s);
        ctx.tmp.append(" }");
        return Sym { off: off, len: ctx.tmp.len - off }, true;
    }
    let si = lookup_struct_info(ctx, pool, tname);
    if si < 0 || ctx.structs[si].fields_len == 0 {
        lower_err3(err, sym_str(pool.arena, ctx.func), "unknown struct literal type '", tname, "'");
        return SYM_EMPTY, false;
    }
    let sinfo = ctx.structs[si];
    if !validate_field_inits_count(pool, sym_str(pool.arena, ctx.func), tname, expr, sinfo.fields_len, err) {
        return SYM_EMPTY, false;
    }
    ctx_need_type(ctx, pool, m, type_prefixes, tname);
    let fields_s, ok = lower_named_fields(
        ctx, pool, m, type_prefixes, aliases, expr, sinfo.fields_off, sinfo.fields_len, 0, true, err,
    );
    if !ok { return SYM_EMPTY, false; }
    let off = ctx.tmp.len;
    ctx.tmp.append("record { ");
    tmp_append_sym(ctx.tmp, fields_s);
    ctx.tmp.append(" }");
    return Sym { off: off, len: ctx.tmp.len - off }, true;
}

// ---- Array, index, slice, field, ident lowering

recursive fn lower_simd_array_elems(
    ctx: ModelCtx&,
    pool: const AstPool&,
    m: const ProjectManifest&,
    type_prefixes: const TypePrefixEntry[:],
    aliases: const TypeAliasEntry[:],
    list_off: i64,
    list_len: i64,
    elem_tag: Sym,
    idx: i64,
    err: u8[>..]&,
) -> Sym, bool {
    if idx >= list_len { return SYM_EMPTY, true; }
    let val_s, ok = lower_non_tail(
        ctx, pool, m, type_prefixes, aliases, pool.expr_ids[list_off + idx], elem_tag, err,
    );
    if !ok { return SYM_EMPTY, false; }
    let rest, rok = lower_simd_array_elems(
        ctx, pool, m, type_prefixes, aliases, list_off, list_len, elem_tag, idx + 1, err,
    );
    if !rok { return SYM_EMPTY, false; }
    let off = ctx.tmp.len;
    format(ctx.tmp, "l", idx, " = ");
    tmp_append_sym(ctx.tmp, val_s);
    if rest.len > 0 {
        ctx.tmp.append("; ");
        tmp_append_sym(ctx.tmp, rest);
    }
    return Sym { off: off, len: ctx.tmp.len - off }, true;
}

recursive fn lower_list_elems(
    ctx: ModelCtx&,
    pool: const AstPool&,
    m: const ProjectManifest&,
    type_prefixes: const TypePrefixEntry[:],
    aliases: const TypeAliasEntry[:],
    list_off: i64,
    list_len: i64,
    elem_tag: Sym,
    idx: i64,
    err: u8[>..]&,
) -> Sym, bool {
    if idx >= list_len {
        return sym_add(ctx.tmp, "[]"), true;
    }
    let val_s, ok = lower_non_tail(
        ctx, pool, m, type_prefixes, aliases, pool.expr_ids[list_off + idx], elem_tag, err,
    );
    if !ok { return SYM_EMPTY, false; }
    let rest, rok = lower_list_elems(
        ctx, pool, m, type_prefixes, aliases, list_off, list_len, elem_tag, idx + 1, err,
    );
    if !rok { return SYM_EMPTY, false; }
    let off = ctx.tmp.len;
    tmp_append_wrapped(ctx.tmp, val_s);
    ctx.tmp.append(" ∷ ");
    tmp_append_sym(ctx.tmp, rest);
    return Sym { off: off, len: ctx.tmp.len - off }, true;
}

recursive fn lower_array_lit(
    ctx: ModelCtx&,
    pool: const AstPool&,
    m: const ProjectManifest&,
    type_prefixes: const TypePrefixEntry[:],
    aliases: const TypeAliasEntry[:],
    expr: ExprNode,
    expected_sym: Sym,
    err: u8[>..]&,
) -> Sym, bool {
    if expr.c != NO_ID {
        lower_err(err, sym_str(pool.arena, ctx.func), "repeat array literals are only supported as SIMD initializers");
        return SYM_EMPTY, false;
    }
    let ex = sym_str(ctx.arena, expected_sym);
    let elem_s, lanes, mod_name, sym_name, is_simd = simd_tag_info(ex);
    if is_simd {
        if expr.list_len != lanes {
            err.clear();
            format(
                err, "in ", sym_str(pool.arena, ctx.func),
                ": SIMD array literal for '", ex, "' expects ", lanes, " elements, got ", expr.list_len,
            );
            return SYM_EMPTY, false;
        }
        ctx_need(ctx, mod_name, sym_name);
        let etag = sym_add(ctx.arena, elem_s);
        let fields_s, ok = lower_simd_array_elems(
            ctx, pool, m, type_prefixes, aliases, expr.list_off, expr.list_len, etag, 0, err,
        );
        if !ok { return SYM_EMPTY, false; }
        let off = ctx.tmp.len;
        ctx.tmp.append("record { ");
        tmp_append_sym(ctx.tmp, fields_s);
        ctx.tmp.append(" }");
        return Sym { off: off, len: ctx.tmp.len - off }, true;
    }
    let elem_tag = if starts_with(ex, "list:") {
        Sym { off: expected_sym.off + 5, len: expected_sym.len - 5 }
    } else {
        SYM_EMPTY
    };
    ctx_need(ctx, "std.List", "[]");
    if expr.list_len == 0 {
        return sym_add(ctx.tmp, "[]"), true;
    }
    ctx_need(ctx, "std.List", "◌∷◌");
    return lower_list_elems(
        ctx, pool, m, type_prefixes, aliases, expr.list_off, expr.list_len, elem_tag, 0, err,
    );
}

recursive fn lower_ident(
    ctx: ModelCtx&,
    pool: const AstPool&,
    m: const ProjectManifest&,
    type_prefixes: const TypePrefixEntry[:],
    aliases: const TypeAliasEntry[:],
    expr: ExprNode,
    expected_sym: Sym,
    err: u8[>..]&,
) -> Sym, bool {
    let name = sym_str(pool.arena, expr.sym);
    if simd_forbidden_contains(ctx, name) {
        lower_err3(err, sym_str(pool.arena, ctx.func), "cannot read '", name, "' inside simd for body");
        return SYM_EMPTY, false;
    }
    let _, _, pb_ok = payload_lookup(ctx, name);
    if pb_ok {
        lower_err3(err, sym_str(pool.arena, ctx.func), "match payload binding '", name, "' must be accessed by field");
        return SYM_EMPTY, false;
    }
    let ltag, lok = local_lookup(ctx, name);
    if lok {
        let term = sym_add(ctx.tmp, name);
        return coerce_term(ctx, term, ltag, expected_sym), true;
    }
    let ci = lookup_const_info(ctx, pool, name);
    if ci >= 0 {
        let cinfo = ctx.consts[ci];
        let lower_t = if !sym_is_empty(cinfo.tag) { cinfo.tag } else { expected_sym };
        let raw, ok = lower_expr(ctx, pool, m, type_prefixes, aliases, cinfo.expr_id, lower_t, err);
        if !ok { return SYM_EMPTY, false; }
        if !sym_is_empty(cinfo.tag) {
            return coerce_term(ctx, raw, cinfo.tag, expected_sym), true;
        }
        return raw, true;
    }
    lower_err3(err, sym_str(pool.arena, ctx.func), "unbound identifier '", name, "'");
    return SYM_EMPTY, false;
}

recursive fn lower_index(
    ctx: ModelCtx&,
    pool: const AstPool&,
    m: const ProjectManifest&,
    type_prefixes: const TypePrefixEntry[:],
    aliases: const TypeAliasEntry[:],
    expr: ExprNode,
    expected_sym: Sym,
    err: u8[>..]&,
) -> Sym, bool {
    if expr.a != NO_ID && pool.exprs[expr.a].kind == EX_IDENT {
        let bname = sym_str(pool.arena, pool.exprs[expr.a].sym);
        if simd_forbidden_contains(ctx, bname) {
            lower_err3(err, sym_str(pool.arena, ctx.func), "cannot read '", bname, "[...]' inside simd for body");
            return SYM_EMPTY, false;
        }
        if !sym_is_empty(ctx.simd_var)
            && expr.b != NO_ID
            && pool.exprs[expr.b].kind == EX_IDENT
            && sym_eq2(pool.arena, pool.exprs[expr.b].sym, ctx.simd_var)
        {
            let arr_tag, aok = local_lookup(ctx, bname);
            if aok {
                let elem_s, arr_lanes, _, _, is_simd = simd_tag_info(sym_str(ctx.arena, arr_tag));
                if is_simd {
                    if arr_lanes != ctx.simd_lanes {
                        err.clear();
                        format(
                            err, "in ", sym_str(pool.arena, ctx.func),
                            ": simd lane array '", bname, "' has width ", arr_lanes,
                            ", expected ", ctx.simd_lanes,
                        );
                        return SYM_EMPTY, false;
                    }
                    var idx = simd_array_lookup(ctx, bname);
                    if idx < 0 {
                        let pname = fresh_name_2(ctx, bname, "__l");
                        let etag = sym_add(ctx.arena, elem_s);
                        idx = ctx.simd_arrays.len;
                        ctx.simd_arrays.push(SimdArrEntry {
                            arr_name: sym_add(ctx.arena, bname),
                            param_name: pname,
                            elem_tag: etag,
                        });
                    }
                    let entry = ctx.simd_arrays[idx];
                    let term = sym_add(ctx.tmp, sym_str(ctx.arena, entry.param_name));
                    return coerce_term(ctx, term, entry.elem_tag, expected_sym), true;
                }
            }
        }
    }

    let base_tag, bok = infer_tag(ctx, pool, expr.a, aliases, err);
    if !bok { return SYM_EMPTY, false; }
    let bt = sym_str(ctx.arena, base_tag);
    if expr.b != NO_ID && pool.exprs[expr.b].kind == EX_INT {
        let elem_s, width, _, _, is_simd = simd_tag_info(bt);
        let idx_val = pool.exprs[expr.b].int_val;
        if is_simd && idx_val >= 0 && idx_val < width {
            let base_s, ok2 = lower_expr(ctx, pool, m, type_prefixes, aliases, expr.a, base_tag, err);
            if !ok2 { return SYM_EMPTY, false; }
            let off = ctx.tmp.len;
            tmp_append_wrapped(ctx.tmp, base_s);
            format(ctx.tmp, ".l", idx_val);
            let term = Sym { off: off, len: ctx.tmp.len - off };
            return coerce_term_str(ctx, term, elem_s, expected_sym), true;
        }
    }
    if starts_with(bt, "list:") {
        let elem_sym = Sym { off: base_tag.off + 5, len: base_tag.len - 5 };
        let et = sym_str(ctx.arena, elem_sym);
        var helper_kind: i64 = -1;
        if is_unsigned_type(et) { helper_kind = 0; }
        else if is_signed_type(et) { helper_kind = 1; }
        else if et == "bool" { helper_kind = 2; }
        else {
            lower_err3(err, sym_str(pool.arena, ctx.func), "slice indexing for element type '", et, "' is not supported");
            return SYM_EMPTY, false;
        }
        let base_s, ok0 = lower_non_tail(ctx, pool, m, type_prefixes, aliases, expr.a, base_tag, err);
        if !ok0 { return SYM_EMPTY, false; }
        let i64_tag = sym_add(ctx.arena, "i64");
        let idx_s, ok1 = lower_non_tail(ctx, pool, m, type_prefixes, aliases, expr.b, i64_tag, err);
        if !ok1 { return SYM_EMPTY, false; }
        let helper = if helper_kind == 0 {
            "slice_get_u"
        } else if helper_kind == 1 {
            "slice_get_i"
        } else {
            "slice_get_b"
        };
        ctx_need(ctx, "GooseLogic.Slices", helper);
        let off = ctx.tmp.len;
        format(ctx.tmp, helper, " ");
        tmp_append_wrapped(ctx.tmp, base_s);
        ctx.tmp.push(' ');
        tmp_append_wrapped(ctx.tmp, idx_s);
        let term = Sym { off: off, len: ctx.tmp.len - off };
        return coerce_term(ctx, term, elem_sym, expected_sym), true;
    }

    lower_err(
        err,
        sym_str(pool.arena, ctx.func),
        "only lane-indexed SIMD, constant-indexed SIMD, or slice accesses are supported in pure models",
    );
    return SYM_EMPTY, false;
}

recursive fn lower_slice_expr(
    ctx: ModelCtx&,
    pool: const AstPool&,
    m: const ProjectManifest&,
    type_prefixes: const TypePrefixEntry[:],
    aliases: const TypeAliasEntry[:],
    expr: ExprNode,
    err: u8[>..]&,
) -> Sym, bool {
    let base_tag, bok = infer_tag(ctx, pool, expr.a, aliases, err);
    if !bok { return SYM_EMPTY, false; }
    if !starts_with(sym_str(ctx.arena, base_tag), "list:") {
        lower_err(err, sym_str(pool.arena, ctx.func), "slicing requires a slice or array operand");
        return SYM_EMPTY, false;
    }
    let base_s, ok0 = lower_non_tail(ctx, pool, m, type_prefixes, aliases, expr.a, base_tag, err);
    if !ok0 { return SYM_EMPTY, false; }
    let i64_tag = sym_add(ctx.arena, "i64");
    if expr.b != NO_ID && expr.c != NO_ID {
        ctx_need(ctx, "GooseLogic.Slices", "slice_sub");
        let lo_s, ok1 = lower_non_tail(ctx, pool, m, type_prefixes, aliases, expr.b, i64_tag, err);
        if !ok1 { return SYM_EMPTY, false; }
        let hi_s, ok2 = lower_non_tail(ctx, pool, m, type_prefixes, aliases, expr.c, i64_tag, err);
        if !ok2 { return SYM_EMPTY, false; }
        let off = ctx.tmp.len;
        ctx.tmp.append("slice_sub ");
        tmp_append_wrapped(ctx.tmp, base_s);
        ctx.tmp.push(' ');
        tmp_append_wrapped(ctx.tmp, lo_s);
        ctx.tmp.push(' ');
        tmp_append_wrapped(ctx.tmp, hi_s);
        return Sym { off: off, len: ctx.tmp.len - off }, true;
    }
    if expr.b != NO_ID {
        ctx_need(ctx, "GooseLogic.Slices", "slice_from");
        let lo_s, ok1 = lower_non_tail(ctx, pool, m, type_prefixes, aliases, expr.b, i64_tag, err);
        if !ok1 { return SYM_EMPTY, false; }
        let off = ctx.tmp.len;
        ctx.tmp.append("slice_from ");
        tmp_append_wrapped(ctx.tmp, base_s);
        ctx.tmp.push(' ');
        tmp_append_wrapped(ctx.tmp, lo_s);
        return Sym { off: off, len: ctx.tmp.len - off }, true;
    }
    if expr.c != NO_ID {
        ctx_need(ctx, "GooseLogic.Slices", "slice_to");
        let hi_s, ok1 = lower_non_tail(ctx, pool, m, type_prefixes, aliases, expr.c, i64_tag, err);
        if !ok1 { return SYM_EMPTY, false; }
        let off = ctx.tmp.len;
        ctx.tmp.append("slice_to ");
        tmp_append_wrapped(ctx.tmp, base_s);
        ctx.tmp.push(' ');
        tmp_append_wrapped(ctx.tmp, hi_s);
        return Sym { off: off, len: ctx.tmp.len - off }, true;
    }
    let off = ctx.tmp.len;
    tmp_append_wrapped(ctx.tmp, base_s);
    return Sym { off: off, len: ctx.tmp.len - off }, true;
}

recursive fn lower_field(
    ctx: ModelCtx&,
    pool: const AstPool&,
    m: const ProjectManifest&,
    type_prefixes: const TypePrefixEntry[:],
    aliases: const TypeAliasEntry[:],
    expr_id: i64,
    expr: ExprNode,
    expected_sym: Sym,
    err: u8[>..]&,
) -> Sym, bool {
    let fname = sym_str(pool.arena, expr.sym);
    if expr.a != NO_ID && pool.exprs[expr.a].kind == EX_IDENT {
        let bname = sym_str(pool.arena, pool.exprs[expr.a].sym);
        let p_off, p_len, p_ok = payload_lookup(ctx, bname);
        if p_ok {
            for pi in p_off..p_off + p_len {
                if sym_eq(pool.arena, ctx.payload_fields[pi].field_name, fname) {
                    let pf = ctx.payload_fields[pi];
                    let term = sym_add(ctx.tmp, sym_str(ctx.arena, pf.var_name));
                    return coerce_term(ctx, term, pf.tag, expected_sym), true;
                }
            }
            err.clear();
            format(err, "in ", sym_str(pool.arena, ctx.func), ": unknown payload field '", bname, ".", fname, "' in match arm");
            return SYM_EMPTY, false;
        }
        let _, in_loc = local_lookup(ctx, bname);
        if !in_loc && lookup_enum_info(ctx, pool, bname) >= 0 {
            let vi = lookup_enum_variant(ctx, pool, bname, fname);
            if vi < 0 || ctx.enum_variants[vi].fields_len > 0 {
                err.clear();
                format(err, "in ", sym_str(pool.arena, ctx.func), ": '", bname, ".", fname, "' is not a unit enum variant");
                return SYM_EMPTY, false;
            }
            let pref, _ = lookup_type_prefix(pool.arena, m.arena, type_prefixes, bname);
            var ctor_buf: u8[>..] = [];
            format(ctor_buf, pref, fname);
            let ctor_sym = ctx_need_type_sym(ctx, ctor_buf);
            return sym_add(ctx.tmp, sym_str(ctx.arena, ctor_sym)), true;
        }
    }
    let btag, bok = infer_tag(ctx, pool, expr.a, aliases, err);
    if !bok { return SYM_EMPTY, false; }
    if fname == "len" && starts_with(sym_str(ctx.arena, btag), "list:") {
        ctx_need(ctx, "GooseLogic.Slices", "slice_len");
        let base_s, ok2 = lower_non_tail(ctx, pool, m, type_prefixes, aliases, expr.a, SYM_EMPTY, err);
        if !ok2 { return SYM_EMPTY, false; }
        let off = ctx.tmp.len;
        ctx.tmp.append("slice_len ");
        tmp_append_wrapped(ctx.tmp, base_s);
        let term = Sym { off: off, len: ctx.tmp.len - off };
        return coerce_term_str(ctx, term, "i64", expected_sym), true;
    }
    let base_s, ok2 = lower_expr(ctx, pool, m, type_prefixes, aliases, expr.a, SYM_EMPTY, err);
    if !ok2 { return SYM_EMPTY, false; }
    let ftag, fok = infer_tag(ctx, pool, expr_id, aliases, err);
    if !fok { return SYM_EMPTY, false; }
    let off = ctx.tmp.len;
    tmp_append_wrapped(ctx.tmp, base_s);
    format(ctx.tmp, ".", fname);
    let term = Sym { off: off, len: ctx.tmp.len - off };
    return coerce_term(ctx, term, ftag, expected_sym), true;
}

// ---- If and Match lowering

recursive fn lower_if(
    ctx: ModelCtx&,
    pool: const AstPool&,
    m: const ProjectManifest&,
    type_prefixes: const TypePrefixEntry[:],
    aliases: const TypeAliasEntry[:],
    expr: ExprNode,
    expected_sym: Sym,
    err: u8[>..]&,
) -> Sym, bool {
    if expr.c == NO_ID {
        lower_err(err, sym_str(pool.arena, ctx.func), "pure expression 'if' requires an 'else' branch");
        return SYM_EMPTY, false;
    }
    ctx_need(ctx, "std.Bool", "cond");
    let btag = sym_add(ctx.arena, "bool");
    let c_s, cok = lower_non_tail(ctx, pool, m, type_prefixes, aliases, expr.a, btag, err);
    if !cok { return SYM_EMPTY, false; }
    let t_s, tok = lower_nested_block(ctx, pool, m, type_prefixes, aliases, expr.b, expected_sym, err);
    if !tok { return SYM_EMPTY, false; }
    let else_node = pool.exprs[expr.c];
    var e_s = SYM_EMPTY;
    var eok = false;
    if else_node.kind == EX_IF {
        e_s, eok = lower_if(ctx, pool, m, type_prefixes, aliases, else_node, expected_sym, err);
    } else {
        e_s, eok = lower_nested_block(ctx, pool, m, type_prefixes, aliases, expr.c, expected_sym, err);
    }
    if !eok { return SYM_EMPTY, false; }
    let off = ctx.tmp.len;
    ctx.tmp.append("cond ");
    tmp_append_wrapped(ctx.tmp, c_s);
    ctx.tmp.push(' ');
    tmp_append_wrapped(ctx.tmp, t_s);
    ctx.tmp.push(' ');
    tmp_append_wrapped(ctx.tmp, e_s);
    return Sym { off: off, len: ctx.tmp.len - off }, true;
}

fn is_wildcard_arm(pool: const AstPool&, arm: MatchArmNode) -> bool {
    return arm.items_len == 1 && sym_eq(pool.arena, pool.pat_items[arm.items_off].variant, "_");
}

recursive fn lower_arm_body(
    ctx: ModelCtx&,
    pool: const AstPool&,
    m: const ProjectManifest&,
    type_prefixes: const TypePrefixEntry[:],
    aliases: const TypeAliasEntry[:],
    body_id: i64,
    expected_sym: Sym,
    err: u8[>..]&,
) -> Sym, bool {
    if body_id != NO_ID && pool.exprs[body_id].kind == EX_BLOCK {
        return lower_nested_block(ctx, pool, m, type_prefixes, aliases, body_id, expected_sym, err);
    }
    let prev_base = ctx.block_vars_base;
    let prev_len = ctx.block_vars.len;
    ctx.block_vars_base = prev_len;
    let res, ok = lower_expr(ctx, pool, m, type_prefixes, aliases, body_id, expected_sym, err);
    ctx.block_vars.resize(prev_len);
    ctx.block_vars_base = prev_base;
    return res, ok;
}

fn lower_scalar_item_cond(
    ctx: ModelCtx&,
    pool: const AstPool&,
    scrut_var: Sym,
    tag_sym: Sym,
    item: MatchPatItem,
    err: u8[>..]&,
) -> Sym, bool {
    let tag = sym_str(ctx.arena, tag_sym);
    if tag == "bool" {
        let v = sym_str(pool.arena, item.variant);
        if v == "true" {
            return sym_add(ctx.tmp, sym_str(ctx.arena, scrut_var)), true;
        }
        if v == "false" {
            ctx_need(ctx, "std.Bool", "not");
            let off = ctx.tmp.len;
            format(ctx.tmp, "(not ", sym_str(ctx.arena, scrut_var), ")");
            return Sym { off: off, len: ctx.tmp.len - off }, true;
        }
        lower_err3(err, sym_str(pool.arena, ctx.func), "invalid bool match pattern '", v, "'");
        return SYM_EMPTY, false;
    }
    if !item.has_lo {
        lower_err3(
            err,
            sym_str(pool.arena, ctx.func),
            "expected integer pattern in scalar match, got '",
            sym_str(pool.arena, item.variant),
            "'",
        );
        return SYM_EMPTY, false;
    }
    if is_signed_type(tag) {
        let lo_s = lower_signed_lit_atom(ctx, item.lo);
        if !item.has_hi {
            ctx_need(ctx, "RattleIntegers.Integer", "eqb_ℤ");
            let off = ctx.tmp.len;
            format(ctx.tmp, "(eqb_ℤ ", sym_str(ctx.arena, scrut_var), " ");
            tmp_append_sym(ctx.tmp, lo_s);
            ctx.tmp.push(')');
            return Sym { off: off, len: ctx.tmp.len - off }, true;
        }
        let hi_s = lower_signed_lit_atom(ctx, item.hi);
        ctx_need(ctx, "RattleIntegers.Integer", "leb_ℤ");
        ctx_need(ctx, "RattleIntegers.Integer", "ltb_ℤ");
        ctx_need(ctx, "std.Bool", "◌&&◌");
        let off = ctx.tmp.len;
        ctx.tmp.append("((leb_ℤ ");
        tmp_append_sym(ctx.tmp, lo_s);
        format(ctx.tmp, " ", sym_str(ctx.arena, scrut_var), ") && (ltb_ℤ ", sym_str(ctx.arena, scrut_var), " ");
        tmp_append_sym(ctx.tmp, hi_s);
        ctx.tmp.append("))");
        return Sym { off: off, len: ctx.tmp.len - off }, true;
    }
    if item.lo < 0 || (item.has_hi && item.hi < 0) {
        lower_err(err, sym_str(pool.arena, ctx.func), "negative literal in unsigned match");
        return SYM_EMPTY, false;
    }
    if !item.has_hi {
        ctx_need(ctx, "native.Bool", "eqb");
        let off = ctx.tmp.len;
        format(ctx.tmp, "(eqb ", sym_str(ctx.arena, scrut_var), " ", item.lo, ")");
        return Sym { off: off, len: ctx.tmp.len - off }, true;
    }
    ctx_need(ctx, "native.Bool", "leb");
    ctx_need(ctx, "native.Bool", "ltb");
    ctx_need(ctx, "std.Bool", "◌&&◌");
    let off = ctx.tmp.len;
    format(
        ctx.tmp,
        "((leb ", item.lo, " ", sym_str(ctx.arena, scrut_var), ") && (ltb ",
        sym_str(ctx.arena, scrut_var), " ", item.hi, "))",
    );
    return Sym { off: off, len: ctx.tmp.len - off }, true;
}

recursive fn lower_scalar_match_arms(
    ctx: ModelCtx&,
    pool: const AstPool&,
    m: const ProjectManifest&,
    type_prefixes: const TypePrefixEntry[:],
    aliases: const TypeAliasEntry[:],
    arms_off: i64,
    arm_idx: i64,
    scrut_var: Sym,
    scrut_tag: Sym,
    expected_sym: Sym,
    acc: Sym,
    err: u8[>..]&,
) -> Sym, bool {
    if arm_idx < 0 { return acc, true; }
    let arm = pool.match_arms[arms_off + arm_idx];
    // Lower all item conditions for this arm.
    var cond_term = SYM_EMPTY;
    for ii in 0..arm.items_len {
        let it = pool.pat_items[arm.items_off + ii];
        let c_i, cok = lower_scalar_item_cond(ctx, pool, scrut_var, scrut_tag, it, err);
        if !cok { return SYM_EMPTY, false; }
        if ii == 0 {
            cond_term = c_i;
        } else {
            ctx_need(ctx, "std.Bool", "◌||◌");
            let off = ctx.tmp.len;
            tmp_append_sym(ctx.tmp, cond_term);
            ctx.tmp.append(" || ");
            tmp_append_sym(ctx.tmp, c_i);
            cond_term = Sym { off: off, len: ctx.tmp.len - off };
        }
    }
    let body_s, bok = lower_arm_body(ctx, pool, m, type_prefixes, aliases, arm.body, expected_sym, err);
    if !bok { return SYM_EMPTY, false; }
    let off = ctx.tmp.len;
    ctx.tmp.append("cond ");
    tmp_append_wrapped(ctx.tmp, cond_term);
    ctx.tmp.push(' ');
    tmp_append_wrapped(ctx.tmp, body_s);
    ctx.tmp.push(' ');
    tmp_append_wrapped(ctx.tmp, acc);
    let next_acc = Sym { off: off, len: ctx.tmp.len - off };
    return lower_scalar_match_arms(
        ctx, pool, m, type_prefixes, aliases,
        arms_off, arm_idx - 1, scrut_var, scrut_tag, expected_sym, next_acc, err,
    );
}

recursive fn lower_scalar_match(
    ctx: ModelCtx&,
    pool: const AstPool&,
    m: const ProjectManifest&,
    type_prefixes: const TypePrefixEntry[:],
    aliases: const TypeAliasEntry[:],
    expr: ExprNode,
    scrut_tag: Sym,
    expected_sym: Sym,
    err: u8[>..]&,
) -> Sym, bool {
    if expr.list_len == 0 {
        lower_err(err, sym_str(pool.arena, ctx.func), "empty match expression");
        return SYM_EMPTY, false;
    }
    let scrut_s, sok = lower_non_tail(ctx, pool, m, type_prefixes, aliases, expr.a, scrut_tag, err);
    if !sok { return SYM_EMPTY, false; }
    let mvar = fresh_name(ctx, "_match");
    ctx_need(ctx, "std.Bool", "cond");
    let last_arm = pool.match_arms[expr.list_off + expr.list_len - 1];
    if !(is_wildcard_arm(pool, last_arm) || (sym_eq(ctx.arena, scrut_tag, "bool") && expr.list_len == 2)) {
        lower_err(err, sym_str(pool.arena, ctx.func), "integer match expression requires a trailing '_' wildcard arm");
        return SYM_EMPTY, false;
    }
    let base_acc, bok = lower_arm_body(ctx, pool, m, type_prefixes, aliases, last_arm.body, expected_sym, err);
    if !bok { return SYM_EMPTY, false; }
    let body_s, aok = lower_scalar_match_arms(
        ctx, pool, m, type_prefixes, aliases,
        expr.list_off, expr.list_len - 2, mvar, scrut_tag, expected_sym, base_acc, err,
    );
    if !aok { return SYM_EMPTY, false; }
    let off = ctx.tmp.len;
    format(ctx.tmp, "let ", sym_str(ctx.arena, mvar), " = ");
    tmp_append_sym(ctx.tmp, scrut_s);
    ctx.tmp.append(" in\n  ");
    tmp_append_sym(ctx.tmp, body_s);
    return Sym { off: off, len: ctx.tmp.len - off }, true;
}

fn find_enum_arm_for_variant(
    pool: const AstPool&,
    enum_decl: EnumDecl,
    expr: ExprNode,
    vname: const u8[:],
) -> i64 {
    for ai in expr.list_off..expr.list_off + expr.list_len {
        let arm = pool.match_arms[ai];
        if is_wildcard_arm(pool, arm) {
            return ai;
        }
        for ii in arm.items_off..arm.items_off + arm.items_len {
            let short = strip_namespace(sym_str(pool.arena, pool.pat_items[ii].variant));
            if short == vname { return ai; }
        }
    }
    return -1;
}

fn validate_enum_match_arms(
    pool: const AstPool&,
    func: const u8[:],
    enum_decl: EnumDecl,
    expr: ExprNode,
    err: u8[>..]&,
) -> bool {
    let ename = sym_str(pool.arena, enum_decl.name);
    for vi in enum_decl.variants_off..enum_decl.variants_off + enum_decl.variants_len {
        if pool.variants[vi].kind == VK_TUPLE {
            lower_err3(err, func, "tuple enum variants in '", ename, "' are not supported in pure models");
            return false;
        }
    }
    for ai in expr.list_off..expr.list_off + expr.list_len {
        let arm = pool.match_arms[ai];
        if is_wildcard_arm(pool, arm) { continue; }
        for ii in arm.items_off..arm.items_off + arm.items_len {
            let raw_v = sym_str(pool.arena, pool.pat_items[ii].variant);
            let short = strip_namespace(raw_v);
            var known = false;
            for vi in enum_decl.variants_off..enum_decl.variants_off + enum_decl.variants_len {
                if sym_eq(pool.arena, pool.variants[vi].name, short) {
                    known = true;
                    break;
                }
            }
            if !known {
                err.clear();
                format(err, "in ", func, ": unknown variant '", raw_v, "' in match on enum '", ename, "'");
                return false;
            }
        }
    }
    var missing: u8[>..] = [];
    for vi in enum_decl.variants_off..enum_decl.variants_off + enum_decl.variants_len {
        let vn = sym_str(pool.arena, pool.variants[vi].name);
        if find_enum_arm_for_variant(pool, enum_decl, expr, vn) < 0 {
            if missing.len > 0 { missing.append(", "); }
            missing.append(vn);
        }
    }
    if missing.len > 0 {
        err.clear();
        format(err, "in ", func, ": non-exhaustive match on enum '", ename, "': missing ", missing);
        return false;
    }
    return true;
}

recursive fn lower_enum_branch(
    ctx: ModelCtx&,
    pool: const AstPool&,
    m: const ProjectManifest&,
    type_prefixes: const TypePrefixEntry[:],
    aliases: const TypeAliasEntry[:],
    ename: Sym,
    vname: Sym,
    arm_idx: i64,
    expected_sym: Sym,
    err: u8[>..]&,
) -> Sym, bool {
    let ename_s = sym_str(pool.arena, ename);
    let vname_s = sym_str(pool.arena, vname);
    let ctor_sym = ctx_need_prefixed_ctor(ctx, pool, m, type_prefixes, ename_s, vname_s);
    let arm = pool.match_arms[arm_idx];
    let vi = lookup_enum_variant(ctx, pool, ename_s, vname_s);
    let vf_off = if vi >= 0 { ctx.enum_variants[vi].fields_off } else { 0 };
    let vf_len = if vi >= 0 { ctx.enum_variants[vi].fields_len } else { 0 };

    if !sym_is_empty(arm.binding) && vf_len > 0 {
        let bind_s = sym_str(pool.arena, arm.binding);
        if !check_safe_name(sym_str(pool.arena, ctx.func), bind_s, err) {
            return SYM_EMPTY, false;
        }
        let saved_pb = ctx.payload_bindings.len;
        let saved_pf = ctx.payload_fields.len;
        let pf_off = ctx.payload_fields.len;
        for fi in vf_off..vf_off + vf_len {
            let fdef = ctx.sfields[fi];
            let pv = fresh_name_3(ctx, bind_s, "__", sym_str(pool.arena, fdef.name));
            ctx.payload_fields.push(PayloadField {
                field_name: fdef.name,
                var_name: pv,
                tag: fdef.tag,
            });
        }
        ctx.payload_bindings.push(PayloadBind {
            bind_name: sym_add(ctx.arena, bind_s),
            fields_off: pf_off,
            fields_len: vf_len,
            removed: false,
        });
        let body_s, bok = lower_arm_body(ctx, pool, m, type_prefixes, aliases, arm.body, expected_sym, err);
        let off = ctx.tmp.len;
        if bok {
            format(ctx.tmp, "| ", sym_str(ctx.arena, ctor_sym));
            for pi in pf_off..pf_off + vf_len {
                format(ctx.tmp, " ", sym_str(ctx.arena, ctx.payload_fields[pi].var_name));
            }
            ctx.tmp.append(" ↦ ");
            tmp_append_sym(ctx.tmp, body_s);
        }
        ctx.payload_bindings.resize(saved_pb);
        ctx.payload_fields.resize(saved_pf);
        if !bok { return SYM_EMPTY, false; }
        return Sym { off: off, len: ctx.tmp.len - off }, true;
    }

    let body_s, bok = lower_arm_body(ctx, pool, m, type_prefixes, aliases, arm.body, expected_sym, err);
    if !bok { return SYM_EMPTY, false; }
    let off = ctx.tmp.len;
    format(ctx.tmp, "| ", sym_str(ctx.arena, ctor_sym));
    for _ in 0..vf_len {
        ctx.tmp.append(" _");
    }
    ctx.tmp.append(" ↦ ");
    tmp_append_sym(ctx.tmp, body_s);
    return Sym { off: off, len: ctx.tmp.len - off }, true;
}

recursive fn lower_enum_branches(
    ctx: ModelCtx&,
    pool: const AstPool&,
    m: const ProjectManifest&,
    type_prefixes: const TypePrefixEntry[:],
    aliases: const TypeAliasEntry[:],
    enum_decl: EnumDecl,
    expr: ExprNode,
    v_idx: i64,
    expected_sym: Sym,
    err: u8[>..]&,
) -> Sym, bool {
    if v_idx >= enum_decl.variants_len { return SYM_EMPTY, true; }
    let v = pool.variants[enum_decl.variants_off + v_idx];
    let arm_idx = find_enum_arm_for_variant(pool, enum_decl, expr, sym_str(pool.arena, v.name));
    let head, ok = lower_enum_branch(
        ctx, pool, m, type_prefixes, aliases, enum_decl.name, v.name, arm_idx, expected_sym, err,
    );
    if !ok { return SYM_EMPTY, false; }
    let rest, rok = lower_enum_branches(
        ctx, pool, m, type_prefixes, aliases, enum_decl, expr, v_idx + 1, expected_sym, err,
    );
    if !rok { return SYM_EMPTY, false; }
    let off = ctx.tmp.len;
    tmp_append_sym(ctx.tmp, head);
    if rest.len > 0 {
        ctx.tmp.append("\n    ");
        tmp_append_sym(ctx.tmp, rest);
    }
    return Sym { off: off, len: ctx.tmp.len - off }, true;
}

recursive fn lower_match(
    ctx: ModelCtx&,
    pool: const AstPool&,
    m: const ProjectManifest&,
    type_prefixes: const TypePrefixEntry[:],
    aliases: const TypeAliasEntry[:],
    expr: ExprNode,
    expected_sym: Sym,
    err: u8[>..]&,
) -> Sym, bool {
    let scrut_tag, sok = infer_tag(ctx, pool, expr.a, aliases, err);
    if !sok { return SYM_EMPTY, false; }
    let st = sym_str(ctx.arena, scrut_tag);
    let ei = lookup_enum_info(ctx, pool, st);
    if ei >= 0 {
        let enum_decl = pool.enums[ctx.enums[ei].enum_idx];
        if !validate_enum_match_arms(pool, sym_str(pool.arena, ctx.func), enum_decl, expr, err) {
            return SYM_EMPTY, false;
        }
        let scrut_s, ok0 = lower_non_tail(ctx, pool, m, type_prefixes, aliases, expr.a, scrut_tag, err);
        if !ok0 { return SYM_EMPTY, false; }
        let branches, ok1 = lower_enum_branches(
            ctx, pool, m, type_prefixes, aliases, enum_decl, expr, 0, expected_sym, err,
        );
        if !ok1 { return SYM_EMPTY, false; }
        let off = ctx.tmp.len;
        ctx.tmp.append("elim ");
        tmp_append_wrapped(ctx.tmp, scrut_s);
        ctx.tmp.append(" [\n    ");
        tmp_append_sym(ctx.tmp, branches);
        ctx.tmp.append("\n  ]");
        return Sym { off: off, len: ctx.tmp.len - off }, true;
    }
    if is_unsigned_type(st) || is_signed_type(st) || st == "bool" {
        return lower_scalar_match(ctx, pool, m, type_prefixes, aliases, expr, scrut_tag, expected_sym, err);
    }
    let show = if st.len > 0 { st } else { "unknown" };
    lower_err3(
        err,
        sym_str(pool.arena, ctx.func),
        "unsupported match scrutinee type '",
        show,
        "' in pure models",
    );
    return SYM_EMPTY, false;
}

// ---- Main expression dispatch

recursive fn lower_expr(
    ctx: ModelCtx&,
    pool: const AstPool&,
    m: const ProjectManifest&,
    type_prefixes: const TypePrefixEntry[:],
    aliases: const TypeAliasEntry[:],
    expr_id: i64,
    expected_sym: Sym,
    err: u8[>..]&,
) -> Sym, bool {
    if expr_id == NO_ID || expr_id < 0 || expr_id >= pool.exprs.len {
        lower_err(err, sym_str(pool.arena, ctx.func), "invalid expression id");
        return SYM_EMPTY, false;
    }
    let e = pool.exprs[expr_id];
    if e.kind == EX_INT {
        return lower_int_lit(ctx, e.int_val, expected_sym), true;
    }
    if e.kind == EX_FLOAT {
        return lower_float_lit(ctx, pool, sym_str(pool.arena, e.sym), expected_sym, err);
    }
    if e.kind == EX_BOOL {
        let sym = if e.int_val != 0 { "true" } else { "false" };
        ctx_need(ctx, "std.Bool", sym);
        return sym_add(ctx.tmp, sym), true;
    }
    if e.kind == EX_IDENT {
        return lower_ident(ctx, pool, m, type_prefixes, aliases, e, expected_sym, err);
    }
    if e.kind == EX_FIELD {
        return lower_field(ctx, pool, m, type_prefixes, aliases, expr_id, e, expected_sym, err);
    }
    if e.kind == EX_INDEX {
        return lower_index(ctx, pool, m, type_prefixes, aliases, e, expected_sym, err);
    }
    if e.kind == EX_SLICE {
        return lower_slice_expr(ctx, pool, m, type_prefixes, aliases, e, err);
    }
    if e.kind == EX_ARRAY_LIT {
        return lower_array_lit(ctx, pool, m, type_prefixes, aliases, e, expected_sym, err);
    }
    if e.kind == EX_UNARY {
        return lower_unary(ctx, pool, m, type_prefixes, aliases, e, expected_sym, err);
    }
    if e.kind == EX_BINARY {
        return lower_binary_parts(
            ctx, pool, m, type_prefixes, aliases,
            sym_str(pool.arena, e.sym), e.a, e.b, expected_sym, err,
        );
    }
    if e.kind == EX_CAST {
        let term, ttag, cok = lower_cast(ctx, pool, m, type_prefixes, aliases, e, err);
        if !cok { return SYM_EMPTY, false; }
        return coerce_term(ctx, term, ttag, expected_sym), true;
    }
    if e.kind == EX_CALL {
        return lower_call(ctx, pool, m, type_prefixes, aliases, e, expected_sym, err);
    }
    if e.kind == EX_STRUCT_LIT {
        return lower_struct_lit(ctx, pool, m, type_prefixes, aliases, e, err);
    }
    if e.kind == EX_IF {
        return lower_if(ctx, pool, m, type_prefixes, aliases, e, expected_sym, err);
    }
    if e.kind == EX_MATCH {
        return lower_match(ctx, pool, m, type_prefixes, aliases, e, expected_sym, err);
    }
    if e.kind == EX_BLOCK {
        return lower_nested_block(ctx, pool, m, type_prefixes, aliases, expr_id, expected_sym, err);
    }
    lower_err3(err, sym_str(pool.arena, ctx.func), "unsupported expression ", expr_kind_name(e.kind), "");
    return SYM_EMPTY, false;
}

// ---- Loop fold and slice builder lowering

fn resolve_let_tag(
    ctx: ModelCtx&,
    pool: const AstPool&,
    head: StmtNode,
    aliases: const TypeAliasEntry[:],
    err: u8[>..]&,
) -> Sym, bool {
    if head.ty != NO_ID {
        return type_tag(ctx, pool, head.ty, aliases, err);
    }
    let inf, ok = infer_tag(ctx, pool, head.a, aliases, err);
    if !ok { return SYM_EMPTY, false; }
    let s = sym_str(ctx.arena, inf);
    if s == "float_lit" { return sym_add(ctx.arena, "f64"), true; }
    if s == "int_lit" || s == "neg_int_lit" { return sym_add(ctx.arena, "i64"), true; }
    return inf, true;
}

recursive fn lower_fold_if(
    ctx: ModelCtx&,
    pool: const AstPool&,
    m: const ProjectManifest&,
    type_prefixes: const TypePrefixEntry[:],
    aliases: const TypeAliasEntry[:],
    if_id: i64,
    mut_off: i64,
    mut_len: i64,
    err: u8[>..]&,
) -> Sym, bool {
    let expr = pool.exprs[if_id];
    ctx_need(ctx, "std.Bool", "cond");
    let btag = sym_add(ctx.arena, "bool");
    let cond_s, cok = lower_non_tail(ctx, pool, m, type_prefixes, aliases, expr.a, btag, err);
    if !cok { return SYM_EMPTY, false; }
    let t_off, t_len, t_tail, tok = validate_fold_block(pool, expr.b, sym_str(pool.arena, ctx.func), err);
    if !tok { return SYM_EMPTY, false; }
    let then_s, t2ok = lower_fold_stmts(
        ctx, pool, m, type_prefixes, aliases, t_off, t_len, t_tail, mut_off, mut_len, err,
    );
    if !t2ok { return SYM_EMPTY, false; }

    var else_s = SYM_EMPTY;
    if expr.c == NO_ID {
        let eoff = ctx.tmp.len;
        format_mut_tuple(pool.arena, ctx.mut_stack[mut_off..mut_off + mut_len], ctx.tmp);
        else_s = Sym { off: eoff, len: ctx.tmp.len - eoff };
    } else if pool.exprs[expr.c].kind == EX_IF {
        let es, eok = lower_fold_if(ctx, pool, m, type_prefixes, aliases, expr.c, mut_off, mut_len, err);
        if !eok { return SYM_EMPTY, false; }
        else_s = es;
    } else {
        let e_off, e_len, e_tail, eok = validate_fold_block(pool, expr.c, sym_str(pool.arena, ctx.func), err);
        if !eok { return SYM_EMPTY, false; }
        let es, e2ok = lower_fold_stmts(
            ctx, pool, m, type_prefixes, aliases, e_off, e_len, e_tail, mut_off, mut_len, err,
        );
        if !e2ok { return SYM_EMPTY, false; }
        else_s = es;
    }

    let off = ctx.tmp.len;
    ctx.tmp.append("cond ");
    tmp_append_wrapped(ctx.tmp, cond_s);
    ctx.tmp.push(' ');
    tmp_append_wrapped(ctx.tmp, then_s);
    ctx.tmp.push(' ');
    tmp_append_wrapped(ctx.tmp, else_s);
    return Sym { off: off, len: ctx.tmp.len - off }, true;
}

recursive fn lower_fold_stmts(
    ctx: ModelCtx&,
    pool: const AstPool&,
    m: const ProjectManifest&,
    type_prefixes: const TypePrefixEntry[:],
    aliases: const TypeAliasEntry[:],
    stmts_off: i64,
    stmts_len: i64,
    tail_if: i64,
    mut_off: i64,
    mut_len: i64,
    err: u8[>..]&,
) -> Sym, bool {
    if stmts_len == 0 {
        if tail_if != NO_ID {
            return lower_fold_if(ctx, pool, m, type_prefixes, aliases, tail_if, mut_off, mut_len, err);
        }
        let off = ctx.tmp.len;
        format_mut_tuple(pool.arena, ctx.mut_stack[mut_off..mut_off + mut_len], ctx.tmp);
        return Sym { off: off, len: ctx.tmp.len - off }, true;
    }
    let head = pool.stmts[pool.stmt_ids[stmts_off]];
    let rest_off = stmts_off + 1;
    let rest_len = stmts_len - 1;

    if head.kind == ST_LET {
        if head.list_len != 1 {
            lower_err(err, sym_str(pool.arena, ctx.func), "multi-binding let inside fold is not supported");
            return SYM_EMPTY, false;
        }
        let vname = sym_str(pool.arena, pool.syms[head.list_off]);
        let vtag, vok = resolve_let_tag(ctx, pool, head, aliases, err);
        if !vok { return SYM_EMPTY, false; }
        if vname == "_" {
            let ign = fresh_name(ctx, "_ign");
            let val_s, ok1 = lower_non_tail(ctx, pool, m, type_prefixes, aliases, head.a, vtag, err);
            if !ok1 { return SYM_EMPTY, false; }
            let cont, ok2 = lower_fold_stmts(
                ctx, pool, m, type_prefixes, aliases, rest_off, rest_len, tail_if, mut_off, mut_len, err,
            );
            if !ok2 { return SYM_EMPTY, false; }
            let off = ctx.tmp.len;
            format(ctx.tmp, "let ", sym_str(ctx.arena, ign), " = ");
            tmp_append_sym(ctx.tmp, val_s);
            ctx.tmp.append(" in\n  ");
            tmp_append_sym(ctx.tmp, cont);
            return Sym { off: off, len: ctx.tmp.len - off }, true;
        }
        if sym_list_contains_range(pool.arena, ctx.mut_stack, mut_off, mut_off + mut_len, vname) {
            lower_err3(err, sym_str(pool.arena, ctx.func), "cannot shadow mutated loop variable '", vname, "' inside for fold");
            return SYM_EMPTY, false;
        }
        if !check_safe_name(sym_str(pool.arena, ctx.func), vname, err) {
            return SYM_EMPTY, false;
        }
        let val_s, ok1 = lower_non_tail(ctx, pool, m, type_prefixes, aliases, head.a, vtag, err);
        if !ok1 { return SYM_EMPTY, false; }
        let saved_loc = ctx.locals.len;
        local_push(ctx, vname, vtag);
        add_taken_name(ctx, vname);
        let cont, ok2 = lower_fold_stmts(
            ctx, pool, m, type_prefixes, aliases, rest_off, rest_len, tail_if, mut_off, mut_len, err,
        );
        ctx.locals.resize(saved_loc);
        if !ok2 { return SYM_EMPTY, false; }
        let vt = sym_str(ctx.arena, vtag);
        if vt.len > 0 && vt != "unknown" && !is_lit_tag(vt) {
            let ann = tag_to_antt_type(ctx, pool, m, type_prefixes, vtag);
            let off = ctx.tmp.len;
            format(ctx.tmp, "let ", vname, " : ");
            tmp_append_sym(ctx.tmp, ann);
            ctx.tmp.append(" = ");
            tmp_append_sym(ctx.tmp, val_s);
            ctx.tmp.append(" in\n  ");
            tmp_append_sym(ctx.tmp, cont);
            return Sym { off: off, len: ctx.tmp.len - off }, true;
        }
        let off = ctx.tmp.len;
        format(ctx.tmp, "let ", vname, " = ");
        tmp_append_sym(ctx.tmp, val_s);
        ctx.tmp.append(" in\n  ");
        tmp_append_sym(ctx.tmp, cont);
        return Sym { off: off, len: ctx.tmp.len - off }, true;
    }

    if head.kind == ST_ASSIGN && head.b != NO_ID && pool.exprs[head.b].kind == EX_IDENT {
        let vname = sym_str(pool.arena, pool.exprs[head.b].sym);
        let op_s = sym_str(pool.arena, head.sym);
        let ltag, _ = local_lookup(ctx, vname);
        var val_s = SYM_EMPTY;
        var vok = false;
        if op_s == "=" {
            val_s, vok = lower_non_tail(ctx, pool, m, type_prefixes, aliases, head.a, ltag, err);
        } else {
            let bin_op = compound_assign_op(op_s);
            if bin_op.len == 0 {
                lower_err3(err, sym_str(pool.arena, ctx.func), "unsupported assignment '", op_s, "' in loop body");
                return SYM_EMPTY, false;
            }
            let prev_tail = ctx.in_tail;
            ctx.in_tail = false;
            val_s, vok = lower_binary_parts(
                ctx, pool, m, type_prefixes, aliases, bin_op, head.b, head.a, ltag, err,
            );
            ctx.in_tail = prev_tail;
        }
        if !vok { return SYM_EMPTY, false; }
        let cont, cok = lower_fold_stmts(
            ctx, pool, m, type_prefixes, aliases, rest_off, rest_len, tail_if, mut_off, mut_len, err,
        );
        if !cok { return SYM_EMPTY, false; }
        let off = ctx.tmp.len;
        format(ctx.tmp, "let ", vname, " = ");
        tmp_append_sym(ctx.tmp, val_s);
        ctx.tmp.append(" in\n  ");
        tmp_append_sym(ctx.tmp, cont);
        return Sym { off: off, len: ctx.tmp.len - off }, true;
    }

    if head.kind == ST_EXPR && head.a != NO_ID && pool.exprs[head.a].kind == EX_IF {
        let if_s, iok = lower_fold_if(ctx, pool, m, type_prefixes, aliases, head.a, mut_off, mut_len, err);
        if !iok { return SYM_EMPTY, false; }
        if rest_len == 0 && tail_if == NO_ID {
            return if_s, true;
        }
        if mut_len == 1 {
            let cont, cok = lower_fold_stmts(
                ctx, pool, m, type_prefixes, aliases, rest_off, rest_len, tail_if, mut_off, mut_len, err,
            );
            if !cok { return SYM_EMPTY, false; }
            let off = ctx.tmp.len;
            format(ctx.tmp, "let ", sym_str(pool.arena, ctx.mut_stack[mut_off]), " = ");
            tmp_append_sym(ctx.tmp, if_s);
            ctx.tmp.append(" in\n  ");
            tmp_append_sym(ctx.tmp, cont);
            return Sym { off: off, len: ctx.tmp.len - off }, true;
        }
        let tmp_v = fresh_name(ctx, "_ifm");
        let cont, cok = lower_fold_stmts(
            ctx, pool, m, type_prefixes, aliases, rest_off, rest_len, tail_if, mut_off, mut_len, err,
        );
        if !cok { return SYM_EMPTY, false; }
        let off = ctx.tmp.len;
        format(ctx.tmp, "let ", sym_str(ctx.arena, tmp_v), " = ");
        tmp_append_sym(ctx.tmp, if_s);
        ctx.tmp.append(" in\n  ");
        for mi in 0..mut_len {
            format(
                ctx.tmp, "let ", sym_str(pool.arena, ctx.mut_stack[mut_off + mi]), " = ",
                sym_str(ctx.arena, tmp_v), ".", mi, " in\n  ",
            );
        }
        tmp_append_sym(ctx.tmp, cont);
        return Sym { off: off, len: ctx.tmp.len - off }, true;
    }

    lower_err3(
        err,
        sym_str(pool.arena, ctx.func),
        "unsupported statement ",
        stmt_kind_name(head.kind),
        " in fold body",
    );
    return SYM_EMPTY, false;
}

fn format_fold_call(
    ctx: ModelCtx&,
    pool: const AstPool&,
    m: const ProjectManifest&,
    type_prefixes: const TypePrefixEntry[:],
    call_prefix: const u8[:],
    loop_var: const u8[:],
    mut_off: i64,
    mut_len: i64,
    body_s: Sym,
    suffix_args: Sym,
    cont_s: Sym,
) -> Sym {
    if mut_len == 1 {
        let v = sym_str(pool.arena, ctx.mut_stack[mut_off]);
        let off = ctx.tmp.len;
        format(ctx.tmp, "let ", v, " = ", call_prefix, " (λ ", v, " ", loop_var, ". ");
        tmp_append_sym(ctx.tmp, body_s);
        format(ctx.tmp, ") ", v, " ");
        tmp_append_sym(ctx.tmp, suffix_args);
        ctx.tmp.append(" in\n  ");
        tmp_append_sym(ctx.tmp, cont_s);
        return Sym { off: off, len: ctx.tmp.len - off };
    }
    let st_in = fresh_name(ctx, "_st");
    let st_out = fresh_name(ctx, "_fold");
    var st_ty_buf: u8[>..] = [];
    for mi in 0..mut_len {
        let v = sym_str(pool.arena, ctx.mut_stack[mut_off + mi]);
        let ltag, lok = local_lookup(ctx, v);
        let eff_tag = if lok && !sym_is_empty(ltag) { ltag } else { sym_add(ctx.arena, "u64") };
        let ty_s = tag_to_antt_type(ctx, pool, m, type_prefixes, eff_tag);
        if mi > 0 { st_ty_buf.append(" × "); }
        st_ty_buf.append(sym_str(ctx.tmp, ty_s));
    }

    let off = ctx.tmp.len;
    format(ctx.tmp, "let ", sym_str(ctx.arena, st_out), " = ", call_prefix, " (λ (", sym_str(ctx.arena, st_in), " : ");
    ctx.tmp.append(st_ty_buf);
    format(ctx.tmp, ") ", loop_var, ".\n    ");
    for mi in 0..mut_len {
        format(
            ctx.tmp, "let ", sym_str(pool.arena, ctx.mut_stack[mut_off + mi]), " = ",
            sym_str(ctx.arena, st_in), ".", mi, " in\n    ",
        );
    }
    tmp_append_sym(ctx.tmp, body_s);
    ctx.tmp.append(") ");
    format_mut_tuple(pool.arena, ctx.mut_stack[mut_off..mut_off + mut_len], ctx.tmp);
    ctx.tmp.push(' ');
    tmp_append_sym(ctx.tmp, suffix_args);
    ctx.tmp.append(" in\n  ");
    for mi in 0..mut_len {
        format(
            ctx.tmp, "let ", sym_str(pool.arena, ctx.mut_stack[mut_off + mi]), " = ",
            sym_str(ctx.arena, st_out), ".", mi, " in\n  ",
        );
    }
    tmp_append_sym(ctx.tmp, cont_s);
    return Sym { off: off, len: ctx.tmp.len - off };
}

fn collect_fold_mutated(
    ctx: ModelCtx&,
    pool: const AstPool&,
    loop_st: StmtNode,
    func_s: const u8[:],
    err: u8[>..]&,
) -> i64, i64, bool {
    let mut_off = ctx.mut_stack.len;
    var branch_locals: Sym[>..] = [];
    branch_locals.push(loop_st.sym);
    if !collect_mutated_block(
        pool, loop_st.c, ctx.arena, ctx.block_vars, ctx.block_vars_base,
        branch_locals, ctx.mut_stack, func_s, err,
    ) {
        ctx.mut_stack.resize(mut_off);
        return mut_off, 0, false;
    }
    let mut_len = ctx.mut_stack.len - mut_off;
    if mut_len == 0 {
        lower_err(err, func_s, "for loop must update at least one outer variable");
        return mut_off, 0, false;
    }
    return mut_off, mut_len, true;
}

recursive fn lower_for_fold(
    ctx: ModelCtx&,
    pool: const AstPool&,
    m: const ProjectManifest&,
    type_prefixes: const TypePrefixEntry[:],
    aliases: const TypeAliasEntry[:],
    loop_st: StmtNode,
    rest_off: i64,
    rest_len: i64,
    tail: i64,
    expected_sym: Sym,
    err: u8[>..]&,
) -> Sym, bool {
    let func_s = sym_str(pool.arena, ctx.func);
    if loop_st.flag1 {
        lower_err(err, func_s, "par for fold over shared mutable variables is not supported in pure models");
        return SYM_EMPTY, false;
    }
    let body_off, body_len, body_tail_if, bok = validate_fold_block(pool, loop_st.c, func_s, err);
    if !bok { return SYM_EMPTY, false; }
    let loop_var = sym_str(pool.arena, loop_st.sym);
    if !check_safe_name(func_s, loop_var, err) {
        return SYM_EMPTY, false;
    }
    let mut_off, mut_len, mok = collect_fold_mutated(ctx, pool, loop_st, func_s, err);
    if !mok { return SYM_EMPTY, false; }

    let end_tag, eok = infer_tag(ctx, pool, loop_st.b, aliases, err);
    if !eok {
        ctx.mut_stack.resize(mut_off);
        return SYM_EMPTY, false;
    }
    let is_slice = loop_st.a == NO_ID && starts_with(sym_str(ctx.arena, end_tag), "list:");
    var loop_var_tag = SYM_EMPTY;
    if is_slice {
        loop_var_tag = Sym { off: end_tag.off + 5, len: end_tag.len - 5 };
    } else {
        var start_tag = sym_add(ctx.arena, "int_lit");
        if loop_st.a != NO_ID {
            let st, sok = infer_tag(ctx, pool, loop_st.a, aliases, err);
            if !sok {
                ctx.mut_stack.resize(mut_off);
                return SYM_EMPTY, false;
            }
            start_tag = st;
        }
        let rtag_s, rok = resolve_range_tag_pair(
            func_s, sym_str(ctx.arena, start_tag), sym_str(ctx.arena, end_tag), err,
        );
        if !rok {
            ctx.mut_stack.resize(mut_off);
            return SYM_EMPTY, false;
        }
        loop_var_tag = sym_add(ctx.arena, rtag_s);
    }

    let saved_loc = ctx.locals.len;
    local_push(ctx, loop_var, loop_var_tag);
    add_taken_name(ctx, loop_var);
    let body_s, body_ok = lower_fold_stmts(
        ctx, pool, m, type_prefixes, aliases, body_off, body_len, body_tail_if, mut_off, mut_len, err,
    );
    ctx.locals.resize(saved_loc);
    if !body_ok {
        ctx.mut_stack.resize(mut_off);
        return SYM_EMPTY, false;
    }

    let cont_s, cok = lower_stmt_seq(
        ctx, pool, m, type_prefixes, aliases, rest_off, rest_len, tail, expected_sym, err,
    );
    if !cok {
        ctx.mut_stack.resize(mut_off);
        return SYM_EMPTY, false;
    }

    if is_slice {
        ctx_need(ctx, "std.List", "foldl");
        let slice_raw, sok = lower_non_tail(ctx, pool, m, type_prefixes, aliases, loop_st.b, end_tag, err);
        if !sok {
            ctx.mut_stack.resize(mut_off);
            return SYM_EMPTY, false;
        }
        let soff = ctx.tmp.len;
        tmp_append_wrapped(ctx.tmp, slice_raw);
        let suffix = Sym { off: soff, len: ctx.tmp.len - soff };
        let res = format_fold_call(
            ctx, pool, m, type_prefixes, "foldl", loop_var, mut_off, mut_len, body_s, suffix, cont_s,
        );
        ctx.mut_stack.resize(mut_off);
        return res, true;
    }

    let is_u = is_unsigned_type(sym_str(ctx.arena, loop_var_tag));
    let fn_name = if is_u {
        if loop_st.flag2 { "fold_range_u_incl" } else { "fold_range_u" }
    } else {
        if loop_st.flag2 { "fold_range_incl" } else { "fold_range" }
    };
    ctx_need(ctx, "GooseLogic.Slices", fn_name);
    var lo_s = SYM_EMPTY;
    if loop_st.a == NO_ID {
        if is_u {
            lo_s = sym_add(ctx.tmp, "0");
        } else {
            ctx_need(ctx, "RattleIntegers.Integer", "pos");
            lo_s = sym_add(ctx.tmp, "(pos 0)");
        }
    } else {
        let lo_raw, lok = lower_non_tail(ctx, pool, m, type_prefixes, aliases, loop_st.a, loop_var_tag, err);
        if !lok {
            ctx.mut_stack.resize(mut_off);
            return SYM_EMPTY, false;
        }
        let lo_off = ctx.tmp.len;
        tmp_append_wrapped(ctx.tmp, lo_raw);
        lo_s = Sym { off: lo_off, len: ctx.tmp.len - lo_off };
    }
    let hi_raw, hok = lower_non_tail(ctx, pool, m, type_prefixes, aliases, loop_st.b, loop_var_tag, err);
    if !hok {
        ctx.mut_stack.resize(mut_off);
        return SYM_EMPTY, false;
    }
    let suff_off = ctx.tmp.len;
    tmp_append_sym(ctx.tmp, lo_s);
    ctx.tmp.push(' ');
    tmp_append_wrapped(ctx.tmp, hi_raw);
    let suffix = Sym { off: suff_off, len: ctx.tmp.len - suff_off };
    let res = format_fold_call(
        ctx, pool, m, type_prefixes, fn_name, loop_var, mut_off, mut_len, body_s, suffix, cont_s,
    );
    ctx.mut_stack.resize(mut_off);
    return res, true;
}

recursive fn lower_tabulate_loop(
    ctx: ModelCtx&,
    pool: const AstPool&,
    m: const ProjectManifest&,
    type_prefixes: const TypePrefixEntry[:],
    aliases: const TypeAliasEntry[:],
    out_var: const u8[:],
    elem_tag: Sym,
    len_expr: i64,
    loop_st: StmtNode,
    err: u8[>..]&,
) -> Sym, bool {
    let func_s = sym_str(pool.arena, ctx.func);
    if !is_zero_based_for(pool, loop_st)
        || !(is_len_of(pool, loop_st.b, out_var) || same_expr(pool, loop_st.b, len_expr))
    {
        lower_err3(err, func_s, "tabulate loop bound must match '", out_var, ".len' or resize length");
        return SYM_EMPTY, false;
    }
    let loop_var = sym_str(pool.arena, loop_st.sym);
    let pref_off, pref_len, rhs_id, eok = extract_index_assign(pool, func_s, out_var, loop_var, loop_st.c, err);
    if !eok { return SYM_EMPTY, false; }
    if !check_safe_name(func_s, loop_var, err) { return SYM_EMPTY, false; }
    let i64_tag = sym_add(ctx.arena, "i64");
    let len_raw, lok = lower_non_tail(ctx, pool, m, type_prefixes, aliases, len_expr, i64_tag, err);
    if !lok { return SYM_EMPTY, false; }

    let saved_loc = ctx.locals.len;
    let saved_forb = ctx.simd_forbidden.len;
    let saved_bbase = ctx.block_vars_base;
    let saved_blen = ctx.block_vars.len;
    let saved_tail = ctx.in_tail;
    local_push(ctx, loop_var, i64_tag);
    ctx.simd_forbidden.push(sym_add(ctx.arena, out_var));
    ctx.block_vars_base = saved_blen;
    ctx.in_tail = false;
    add_taken_name(ctx, loop_var);

    let body_s, bok = lower_stmt_seq(
        ctx, pool, m, type_prefixes, aliases, pref_off, pref_len, rhs_id, elem_tag, err,
    );

    ctx.locals.resize(saved_loc);
    ctx.simd_forbidden.resize(saved_forb);
    ctx.block_vars.resize(saved_blen);
    ctx.block_vars_base = saved_bbase;
    ctx.in_tail = saved_tail;
    if !bok { return SYM_EMPTY, false; }

    ctx_need(ctx, "GooseLogic.Slices", "tabulate");
    ctx_need(ctx, "GooseLogic.Words", "int_to_u64_wrap");
    let off = ctx.tmp.len;
    ctx.tmp.append("tabulate (int_to_u64_wrap ");
    tmp_append_wrapped(ctx.tmp, len_raw);
    format(ctx.tmp, ") (λ ", loop_var, ". ");
    tmp_append_sym(ctx.tmp, body_s);
    ctx.tmp.push(')');
    return Sym { off: off, len: ctx.tmp.len - off }, true;
}

recursive fn lower_chunk_tabulate_loop(
    ctx: ModelCtx&,
    pool: const AstPool&,
    m: const ProjectManifest&,
    type_prefixes: const TypePrefixEntry[:],
    aliases: const TypeAliasEntry[:],
    out_var: const u8[:],
    elem_tag: Sym,
    len_expr: i64,
    fill_expr: i64,
    outer: StmtNode,
    row_var: const u8[:],
    inner: StmtNode,
    err: u8[>..]&,
) -> Sym, bool {
    let func_s = sym_str(pool.arena, ctx.func);
    if !is_zero_based_for(pool, outer) || !is_zero_based_for(pool, inner) {
        lower_err(err, func_s, "chunked par for loops must be 0-based exclusive");
        return SYM_EMPTY, false;
    }
    if !is_len_of(pool, inner.b, row_var) {
        lower_err3(err, func_s, "inner chunk loop bound must be '", row_var, ".len'");
        return SYM_EMPTY, false;
    }
    let outer_var = sym_str(pool.arena, outer.sym);
    let inner_var = sym_str(pool.arena, inner.sym);
    let pref_off, pref_len, rhs_id, eok = extract_index_assign(pool, func_s, row_var, inner_var, inner.c, err);
    if !eok { return SYM_EMPTY, false; }
    if !check_safe_name(func_s, outer_var, err) { return SYM_EMPTY, false; }
    if !check_safe_name(func_s, inner_var, err) { return SYM_EMPTY, false; }

    let i64_tag = sym_add(ctx.arena, "i64");
    let len_raw, lok = lower_non_tail(ctx, pool, m, type_prefixes, aliases, len_expr, i64_tag, err);
    if !lok { return SYM_EMPTY, false; }
    let rows_raw, rok = lower_non_tail(ctx, pool, m, type_prefixes, aliases, outer.b, i64_tag, err);
    if !rok { return SYM_EMPTY, false; }
    var fill_s = SYM_EMPTY;
    if fill_expr != NO_ID {
        let f_raw, fok = lower_non_tail(ctx, pool, m, type_prefixes, aliases, fill_expr, elem_tag, err);
        if !fok { return SYM_EMPTY, false; }
        let foff = ctx.tmp.len;
        tmp_append_wrapped(ctx.tmp, f_raw);
        fill_s = Sym { off: foff, len: ctx.tmp.len - foff };
    } else {
        let fs, fok = default_fill_atom(ctx, pool, sym_str(ctx.arena, elem_tag), err);
        if !fok { return SYM_EMPTY, false; }
        fill_s = fs;
    }

    let saved_loc = ctx.locals.len;
    let saved_forb = ctx.simd_forbidden.len;
    let saved_bbase = ctx.block_vars_base;
    let saved_blen = ctx.block_vars.len;
    let saved_tail = ctx.in_tail;
    local_push(ctx, outer_var, i64_tag);
    local_push(ctx, inner_var, i64_tag);
    ctx.simd_forbidden.push(sym_add(ctx.arena, out_var));
    ctx.simd_forbidden.push(sym_add(ctx.arena, row_var));
    ctx.block_vars_base = saved_blen;
    ctx.in_tail = false;
    add_taken_name(ctx, outer_var);
    add_taken_name(ctx, inner_var);

    let body_s, bok = lower_stmt_seq(
        ctx, pool, m, type_prefixes, aliases, pref_off, pref_len, rhs_id, elem_tag, err,
    );

    ctx.locals.resize(saved_loc);
    ctx.simd_forbidden.resize(saved_forb);
    ctx.block_vars.resize(saved_blen);
    ctx.block_vars_base = saved_bbase;
    ctx.in_tail = saved_tail;
    if !bok { return SYM_EMPTY, false; }

    ctx_need(ctx, "GooseLogic.Slices", "par_chunks_tabulate_checked");
    ctx_need(ctx, "GooseLogic.Words", "int_to_u64_wrap");
    let off = ctx.tmp.len;
    ctx.tmp.append("par_chunks_tabulate_checked (int_to_u64_wrap ");
    tmp_append_wrapped(ctx.tmp, len_raw);
    ctx.tmp.append(") ");
    tmp_append_wrapped(ctx.tmp, rows_raw);
    ctx.tmp.push(' ');
    tmp_append_sym(ctx.tmp, fill_s);
    format(ctx.tmp, " (λ ", outer_var, " ", inner_var, ". ");
    tmp_append_sym(ctx.tmp, body_s);
    ctx.tmp.push(')');
    return Sym { off: off, len: ctx.tmp.len - off }, true;
}

recursive fn try_lower_slice_build(
    ctx: ModelCtx&,
    pool: const AstPool&,
    m: const ProjectManifest&,
    type_prefixes: const TypePrefixEntry[:],
    aliases: const TypeAliasEntry[:],
    out_var: const u8[:],
    out_tag: Sym,
    init_val: i64,
    rest_off: i64,
    rest_len: i64,
    tail: i64,
    err: u8[>..]&,
) -> Sym, bool, bool {
    if !starts_with(sym_str(ctx.arena, out_tag), "list:") {
        return SYM_EMPTY, false, true;
    }
    if init_val == NO_ID { return SYM_EMPTY, false, true; }
    let iv = pool.exprs[init_val];
    if iv.kind != EX_ARRAY_LIT || iv.list_len != 0 || iv.c != NO_ID {
        return SYM_EMPTY, false, true;
    }
    if rest_len < 2 { return SYM_EMPTY, false, true; }
    let st1 = pool.stmts[pool.stmt_ids[rest_off + 1]];
    if st1.kind != ST_FOR { return SYM_EMPTY, false, true; }
    let r_ok, len_expr, fill_expr = match_resize_call(pool, pool.stmt_ids[rest_off], out_var);
    if !r_ok { return SYM_EMPTY, false, true; }
    if !returns_var(pool, out_var, rest_off + 2, rest_len - 2, tail) {
        lower_err3(
            err, sym_str(pool.arena, ctx.func),
            "slice builder loop must return '", out_var, "' after filling it",
        );
        return SYM_EMPTY, true, false;
    }
    let elem_tag = Sym { off: out_tag.off + 5, len: out_tag.len - 5 };
    let lbody = pool.exprs[st1.c];
    if lbody.c == NO_ID && lbody.b == 2 {
        let inner_st = pool.stmts[pool.stmt_ids[lbody.a + 1]];
        if inner_st.kind == ST_FOR {
            let row_sym, matched_chunk = match_chunk_let(
                pool, pool.stmt_ids[lbody.a], out_var, sym_str(pool.arena, st1.sym), st1.b,
            );
            if matched_chunk {
                let res, ok = lower_chunk_tabulate_loop(
                    ctx, pool, m, type_prefixes, aliases,
                    out_var, elem_tag, len_expr, fill_expr,
                    st1, sym_str(pool.arena, row_sym), inner_st, err,
                );
                return res, true, ok;
            }
        }
    }
    let res, ok = lower_tabulate_loop(
        ctx, pool, m, type_prefixes, aliases, out_var, elem_tag, len_expr, st1, err,
    );
    return res, true, ok;
}

// ---- SIMD for lowering (single-output and multi-output)

fn try_match_simd_for(
    ctx: ModelCtx&,
    pool: const AstPool&,
    aliases: const TypeAliasEntry[:],
    vname_sym: Sym,
    vtag: Sym,
    rest_off: i64,
    rest_len: i64,
    err: u8[>..]&,
) -> bool, i64, i64, i64, i64, bool {
    let _, lanes, _, _, _ = simd_tag_info(sym_str(ctx.arena, vtag));
    let decls_off = ctx.simd_decls.len;
    ctx.simd_decls.push(SimdDeclItem { name: vname_sym, tag: vtag });
    var idx: i64 = 0;
    while idx < rest_len {
        let st_id = pool.stmt_ids[rest_off + idx];
        let st = pool.stmts[st_id];
        if st.kind == ST_SIMD_FOR {
            let decls_len = ctx.simd_decls.len - decls_off;
            return true, decls_off, decls_len, st_id, idx + 1, true;
        }
        if st.kind != ST_LET || !st.flag1 || st.list_len != 1 {
            ctx.simd_decls.resize(decls_off);
            return false, 0, 0, NO_ID, 0, true;
        }
        let n_sym = pool.syms[st.list_off];
        let name = sym_str(pool.arena, n_sym);
        if name == "_" {
            ctx.simd_decls.resize(decls_off);
            return false, 0, 0, NO_ID, 0, true;
        }
        var dup = false;
        for di in decls_off..ctx.simd_decls.len {
            if sym_eq(pool.arena, ctx.simd_decls[di].name, name) {
                dup = true;
                break;
            }
        }
        if dup {
            ctx.simd_decls.resize(decls_off);
            return false, 0, 0, NO_ID, 0, true;
        }
        let tag, tok = resolve_let_tag(ctx, pool, st, aliases, err);
        if !tok {
            ctx.simd_decls.resize(decls_off);
            return false, 0, 0, NO_ID, 0, false;
        }
        let _, t_lanes, _, _, is_simd = simd_tag_info(sym_str(ctx.arena, tag));
        if !is_simd || t_lanes != lanes {
            ctx.simd_decls.resize(decls_off);
            return false, 0, 0, NO_ID, 0, true;
        }
        if !check_safe_name(sym_str(pool.arena, ctx.func), name, err) {
            ctx.simd_decls.resize(decls_off);
            return false, 0, 0, NO_ID, 0, false;
        }
        ctx.simd_decls.push(SimdDeclItem { name: n_sym, tag: tag });
        idx++;
    }
    ctx.simd_decls.resize(decls_off);
    return false, 0, 0, NO_ID, 0, true;
}

fn validate_simd_assign(
    pool: const AstPool&,
    func_s: const u8[:],
    out_var: const u8[:],
    loop_st: StmtNode,
    err: u8[>..]&,
) -> i64, bool {
    let body = pool.exprs[loop_st.b];
    if body.c != NO_ID {
        lower_err(err, func_s, "simd for body cannot have a trailing expression after assignment");
        return NO_ID, false;
    }
    let lvar = sym_str(pool.arena, loop_st.sym);
    if body.b <= 0 {
        err.clear();
        format(err, "in ", func_s, ": simd for body must end with '", out_var, "[", lvar, "] = expr;'");
        return NO_ID, false;
    }
    let last_id = pool.stmt_ids[body.a + body.b - 1];
    let last = pool.stmts[last_id];
    if last.kind != ST_ASSIGN {
        err.clear();
        format(err, "in ", func_s, ": simd for body must end with '", out_var, "[", lvar, "] = expr;'");
        return NO_ID, false;
    }
    var valid = false;
    if sym_eq(pool.arena, last.sym, "=") && last.b != NO_ID {
        let tgt = pool.exprs[last.b];
        if tgt.kind == EX_INDEX && tgt.a != NO_ID && tgt.b != NO_ID {
            let tb = pool.exprs[tgt.a];
            let ti = pool.exprs[tgt.b];
            valid = tb.kind == EX_IDENT && sym_eq(pool.arena, tb.sym, out_var)
                && ti.kind == EX_IDENT && sym_eq(pool.arena, ti.sym, lvar);
        }
    }
    if !valid {
        err.clear();
        format(err, "in ", func_s, ": simd for final assignment must target '", out_var, "[", lvar, "]'");
        return NO_ID, false;
    }
    return last.a, true;
}

fn validate_multi_simd_assigns(
    ctx: ModelCtx&,
    pool: const AstPool&,
    func_s: const u8[:],
    decls_off: i64,
    decls_len: i64,
    loop_st: StmtNode,
    err: u8[>..]&,
) -> i64, i64, i64, bool {
    let body = pool.exprs[loop_st.b];
    if body.c != NO_ID {
        lower_err(err, func_s, "simd for body cannot have a trailing expression after assignment");
        return 0, 0, 0, false;
    }
    if body.b < decls_len {
        err.clear();
        format(err, "in ", func_s, ": simd for body must end with ", decls_len, " lane assignments to declared outputs");
        return 0, 0, 0, false;
    }
    let rhs_off = ctx.simd_rhs.len;
    for _ in 0..decls_len {
        ctx.simd_rhs.push(NO_ID);
    }
    let lvar = sym_str(pool.arena, loop_st.sym);
    let tail_start = body.a + body.b - decls_len;
    for si in tail_start..body.a + body.b {
        let st = pool.stmts[pool.stmt_ids[si]];
        if st.kind != ST_ASSIGN || !sym_eq(pool.arena, st.sym, "=") {
            ctx.simd_rhs.resize(rhs_off);
            lower_err(err, func_s, "simd for trailing statements must be lane '=' assignments");
            return 0, 0, 0, false;
        }
        var decl_idx: i64 = -1;
        if st.b != NO_ID {
            let tgt = pool.exprs[st.b];
            if tgt.kind == EX_INDEX && tgt.a != NO_ID && tgt.b != NO_ID {
                let tb = pool.exprs[tgt.a];
                let ti = pool.exprs[tgt.b];
                if tb.kind == EX_IDENT && ti.kind == EX_IDENT && sym_eq(pool.arena, ti.sym, lvar) {
                    let tname = sym_str(pool.arena, tb.sym);
                    for di in 0..decls_len {
                        if sym_eq(pool.arena, ctx.simd_decls[decls_off + di].name, tname) {
                            decl_idx = di;
                            break;
                        }
                    }
                }
            }
        }
        if decl_idx < 0 {
            ctx.simd_rhs.resize(rhs_off);
            lower_err3(err, func_s, "simd for trailing assignment must target '<out>[", lvar, "]'");
            return 0, 0, 0, false;
        }
        if ctx.simd_rhs[rhs_off + decl_idx] != NO_ID {
            let dup_name = sym_str(pool.arena, ctx.simd_decls[decls_off + decl_idx].name);
            ctx.simd_rhs.resize(rhs_off);
            lower_err3(err, func_s, "duplicate simd for output assignment to '", dup_name, "'");
            return 0, 0, 0, false;
        }
        ctx.simd_rhs[rhs_off + decl_idx] = st.a;
    }
    return body.a, body.b - decls_len, rhs_off, true;
}

recursive fn lower_simd_rhs_parts(
    ctx: ModelCtx&,
    pool: const AstPool&,
    m: const ProjectManifest&,
    type_prefixes: const TypePrefixEntry[:],
    aliases: const TypeAliasEntry[:],
    decls_off: i64,
    decls_len: i64,
    rhs_off: i64,
    idx: i64,
    err: u8[>..]&,
) -> Sym, bool {
    let elem_s, _, _, _, _ = simd_tag_info(sym_str(ctx.arena, ctx.simd_decls[decls_off + idx].tag));
    let etag = sym_add(ctx.arena, elem_s);
    let head, ok = lower_non_tail(ctx, pool, m, type_prefixes, aliases, ctx.simd_rhs[rhs_off + idx], etag, err);
    if !ok { return SYM_EMPTY, false; }
    if idx + 1 >= decls_len {
        return head, true;
    }
    let rest, rok = lower_simd_rhs_parts(
        ctx, pool, m, type_prefixes, aliases, decls_off, decls_len, rhs_off, idx + 1, err,
    );
    if !rok { return SYM_EMPTY, false; }
    let off = ctx.tmp.len;
    tmp_append_sym(ctx.tmp, head);
    ctx.tmp.append(", ");
    tmp_append_sym(ctx.tmp, rest);
    return Sym { off: off, len: ctx.tmp.len - off }, true;
}

recursive fn lower_simd_lane_tuple(
    ctx: ModelCtx&,
    pool: const AstPool&,
    m: const ProjectManifest&,
    type_prefixes: const TypePrefixEntry[:],
    aliases: const TypeAliasEntry[:],
    stmts_off: i64,
    stmts_len: i64,
    decls_off: i64,
    decls_len: i64,
    rhs_off: i64,
    err: u8[>..]&,
) -> Sym, bool {
    if stmts_len == 0 {
        let parts, ok = lower_simd_rhs_parts(
            ctx, pool, m, type_prefixes, aliases, decls_off, decls_len, rhs_off, 0, err,
        );
        if !ok { return SYM_EMPTY, false; }
        if decls_len == 1 { return parts, true; }
        let off = ctx.tmp.len;
        ctx.tmp.push('(');
        tmp_append_sym(ctx.tmp, parts);
        ctx.tmp.push(')');
        return Sym { off: off, len: ctx.tmp.len - off }, true;
    }
    let head = pool.stmts[pool.stmt_ids[stmts_off]];
    let func_s = sym_str(pool.arena, ctx.func);
    if head.kind == ST_LET {
        if head.list_len != 1 || sym_eq(pool.arena, pool.syms[head.list_off], "_") {
            lower_err(err, func_s, "only single named bindings are supported before multi-output simd assigns");
            return SYM_EMPTY, false;
        }
        let vname = sym_str(pool.arena, pool.syms[head.list_off]);
        if !check_safe_name(func_s, vname, err) { return SYM_EMPTY, false; }
        if simd_lane_param_contains(ctx, vname) || simd_forbidden_contains(ctx, vname) {
            lower_err3(
                err, func_s,
                "local binding '", vname, "' shadows SIMD lane parameter or output in simd for",
            );
            return SYM_EMPTY, false;
        }
        let vtag, vok = resolve_let_tag(ctx, pool, head, aliases, err);
        if !vok { return SYM_EMPTY, false; }
        if is_simd_tag(sym_str(ctx.arena, vtag)) {
            lower_err3(err, func_s, "local SIMD array binding '", vname, "' inside simd for is not supported");
            return SYM_EMPTY, false;
        }
        let val_s, ok1 = lower_non_tail(ctx, pool, m, type_prefixes, aliases, head.a, vtag, err);
        if !ok1 { return SYM_EMPTY, false; }
        let saved_loc = ctx.locals.len;
        let saved_blen = ctx.block_vars.len;
        local_push(ctx, vname, vtag);
        block_var_add(ctx, vname);
        add_taken_name(ctx, vname);
        let cont, ok2 = lower_simd_lane_tuple(
            ctx, pool, m, type_prefixes, aliases,
            stmts_off + 1, stmts_len - 1, decls_off, decls_len, rhs_off, err,
        );
        ctx.locals.resize(saved_loc);
        ctx.block_vars.resize(saved_blen);
        if !ok2 { return SYM_EMPTY, false; }
        let vt = sym_str(ctx.arena, vtag);
        if vt.len > 0 && vt != "unknown" && !is_lit_tag(vt) {
            let ann = tag_to_antt_type(ctx, pool, m, type_prefixes, vtag);
            let off = ctx.tmp.len;
            format(ctx.tmp, "let ", vname, " : ");
            tmp_append_sym(ctx.tmp, ann);
            ctx.tmp.append(" = ");
            tmp_append_sym(ctx.tmp, val_s);
            ctx.tmp.append(" in\n  ");
            tmp_append_sym(ctx.tmp, cont);
            return Sym { off: off, len: ctx.tmp.len - off }, true;
        }
        let off = ctx.tmp.len;
        format(ctx.tmp, "let ", vname, " = ");
        tmp_append_sym(ctx.tmp, val_s);
        ctx.tmp.append(" in\n  ");
        tmp_append_sym(ctx.tmp, cont);
        return Sym { off: off, len: ctx.tmp.len - off }, true;
    }
    lower_err3(err, func_s, "unsupported statement ", stmt_kind_name(head.kind), " in multi-output simd for body");
    return SYM_EMPTY, false;
}

fn format_simd_record(
    ctx: ModelCtx&,
    pool: const AstPool&,
    m: const ProjectManifest&,
    type_prefixes: const TypePrefixEntry[:],
    lane_fn: Sym,
    lanes: i64,
    lane_body: Sym,
    out_elem_ty: Sym,
    arr_start: i64,
    arr_end: i64,
) -> Sym {
    var sig_buf: u8[>..] = [];
    if arr_start < arr_end {
        for ai in arr_start..arr_end {
            let aty = tag_to_antt_type(ctx, pool, m, type_prefixes, ctx.simd_arrays[ai].elem_tag);
            sig_buf.append(sym_str(ctx.tmp, aty));
            sig_buf.append(" → ");
        }
        sig_buf.append(sym_str(ctx.tmp, out_elem_ty));
    }

    let off = ctx.tmp.len;
    let lfn = sym_str(ctx.arena, lane_fn);
    if arr_start < arr_end {
        format(ctx.tmp, "let ", lfn, " : ", sig_buf, " = λ ");
        for ai in arr_start..arr_end {
            if ai > arr_start { ctx.tmp.push(' '); }
            ctx.tmp.append(sym_str(ctx.arena, ctx.simd_arrays[ai].param_name));
        }
        ctx.tmp.append(". ");
        tmp_append_sym(ctx.tmp, lane_body);
        ctx.tmp.append(" in\n  record {\n    ");
        for i in 0..lanes {
            if i > 0 { ctx.tmp.append(";\n    "); }
            format(ctx.tmp, "l", i, " = ", lfn);
            for ai in arr_start..arr_end {
                format(ctx.tmp, " ", sym_str(ctx.arena, ctx.simd_arrays[ai].arr_name), ".l", i);
            }
        }
        ctx.tmp.append("\n  }");
    } else {
        format(ctx.tmp, "let ", lfn, " : ");
        tmp_append_sym(ctx.tmp, out_elem_ty);
        ctx.tmp.append(" = ");
        tmp_append_sym(ctx.tmp, lane_body);
        ctx.tmp.append(" in\n  record {\n    ");
        for i in 0..lanes {
            if i > 0 { ctx.tmp.append(";\n    "); }
            format(ctx.tmp, "l", i, " = ", lfn);
        }
        ctx.tmp.append("\n  }");
    }
    return Sym { off: off, len: ctx.tmp.len - off };
}

fn format_multi_simd_bindings(
    ctx: ModelCtx&,
    pool: const AstPool&,
    m: const ProjectManifest&,
    type_prefixes: const TypePrefixEntry[:],
    decls_off: i64,
    decls_len: i64,
    lanes: i64,
    lane_body: Sym,
    arr_start: i64,
    arr_end: i64,
) -> Sym {
    var ret_ty_buf: u8[>..] = [];
    if decls_len > 1 { ret_ty_buf.push('('); }
    for di in 0..decls_len {
        let elem_s, _, _, _, _ = simd_tag_info(sym_str(ctx.arena, ctx.simd_decls[decls_off + di].tag));
        let etag = sym_add(ctx.arena, elem_s);
        let ety = tag_to_antt_type(ctx, pool, m, type_prefixes, etag);
        if di > 0 { ret_ty_buf.append(" × "); }
        ret_ty_buf.append(sym_str(ctx.tmp, ety));
    }
    if decls_len > 1 { ret_ty_buf.push(')'); }

    var sig_buf: u8[>..] = [];
    if arr_start < arr_end {
        for ai in arr_start..arr_end {
            let aty = tag_to_antt_type(ctx, pool, m, type_prefixes, ctx.simd_arrays[ai].elem_tag);
            sig_buf.append(sym_str(ctx.tmp, aty));
            sig_buf.append(" → ");
        }
    }
    sig_buf.append(ret_ty_buf);

    let lane_fn = fresh_name(ctx, "_lane_fn");
    let lfn = sym_str(ctx.arena, lane_fn);

    var lane_vars: Sym[>..] = [];
    if decls_len > 1 {
        for i in 0..lanes {
            lane_vars.push(fresh_name_idx(ctx, "_l", i));
        }
    }

    let off = ctx.tmp.len;
    if arr_start < arr_end {
        format(ctx.tmp, "let ", lfn, " : ", sig_buf, " = λ ");
        for ai in arr_start..arr_end {
            if ai > arr_start { ctx.tmp.push(' '); }
            ctx.tmp.append(sym_str(ctx.arena, ctx.simd_arrays[ai].param_name));
        }
        ctx.tmp.append(". ");
        tmp_append_sym(ctx.tmp, lane_body);
        ctx.tmp.append(" in");
    } else {
        format(ctx.tmp, "let ", lfn, " : ", ret_ty_buf, " = ");
        tmp_append_sym(ctx.tmp, lane_body);
        ctx.tmp.append(" in");
    }

    if decls_len == 1 {
        let d = ctx.simd_decls[decls_off];
        let _, _, mod_name, sym_name, _ = simd_tag_info(sym_str(ctx.arena, d.tag));
        ctx_need(ctx, mod_name, sym_name);
        format(ctx.tmp, "\n  let ", sym_str(pool.arena, d.name), " : ", sym_name, " = record { ");
        for i in 0..lanes {
            if i > 0 { ctx.tmp.append("; "); }
            format(ctx.tmp, "l", i, " = ", lfn);
            for ai in arr_start..arr_end {
                format(ctx.tmp, " ", sym_str(ctx.arena, ctx.simd_arrays[ai].arr_name), ".l", i);
            }
        }
        ctx.tmp.append(" } in");
        return Sym { off: off, len: ctx.tmp.len - off };
    }

    for i in 0..lanes {
        format(ctx.tmp, "\n  let ", sym_str(ctx.arena, lane_vars[i]), " = ", lfn);
        for ai in arr_start..arr_end {
            format(ctx.tmp, " ", sym_str(ctx.arena, ctx.simd_arrays[ai].arr_name), ".l", i);
        }
        ctx.tmp.append(" in");
    }
    for di in 0..decls_len {
        let d = ctx.simd_decls[decls_off + di];
        let _, _, mod_name, sym_name, _ = simd_tag_info(sym_str(ctx.arena, d.tag));
        ctx_need(ctx, mod_name, sym_name);
        format(ctx.tmp, "\n  let ", sym_str(pool.arena, d.name), " : ", sym_name, " = record { ");
        for i in 0..lanes {
            if i > 0 { ctx.tmp.append("; "); }
            format(ctx.tmp, "l", i, " = ", sym_str(ctx.arena, lane_vars[i]), ".", di);
        }
        ctx.tmp.append(" } in");
    }
    return Sym { off: off, len: ctx.tmp.len - off };
}

recursive fn lower_multi_simd_for(
    ctx: ModelCtx&,
    pool: const AstPool&,
    m: const ProjectManifest&,
    type_prefixes: const TypePrefixEntry[:],
    aliases: const TypeAliasEntry[:],
    decls_off: i64,
    decls_len: i64,
    loop_stmt_id: i64,
    rest_off: i64,
    rest_len: i64,
    tail: i64,
    expected_sym: Sym,
    err: u8[>..]&,
) -> Sym, bool {
    let func_s = sym_str(pool.arena, ctx.func);
    let _, lanes, _, _, _ = simd_tag_info(sym_str(ctx.arena, ctx.simd_decls[decls_off].tag));
    let loop_st = pool.stmts[loop_stmt_id];
    if loop_st.c != NO_ID || loop_st.flag2 || loop_st.a == NO_ID || pool.exprs[loop_st.a].kind != EX_INT || pool.exprs[loop_st.a].int_val != lanes {
        err.clear();
        format(err, "in ", func_s, ": simd for count must be a plain count matching array width ", lanes);
        return SYM_EMPTY, false;
    }
    let pref_off, pref_len, rhs_off, vok = validate_multi_simd_assigns(
        ctx, pool, func_s, decls_off, decls_len, loop_st, err,
    );
    if !vok { return SYM_EMPTY, false; }

    let prev_var = ctx.simd_var;
    let prev_lanes = ctx.simd_lanes;
    let prev_arr_base = ctx.simd_arrays_base;
    let prev_arr_len = ctx.simd_arrays.len;
    let prev_forb = ctx.simd_forbidden.len;
    let prev_loc = ctx.locals.len;
    let prev_tail = ctx.in_tail;
    let prev_bbase = ctx.block_vars_base;
    let prev_blen = ctx.block_vars.len;

    ctx.simd_var = loop_st.sym;
    ctx.simd_lanes = lanes;
    ctx.simd_arrays_base = prev_arr_len;
    ctx.simd_forbidden.push(sym_add(ctx.arena, sym_str(pool.arena, loop_st.sym)));
    for di in 0..decls_len {
        ctx.simd_forbidden.push(sym_add(ctx.arena, sym_str(pool.arena, ctx.simd_decls[decls_off + di].name)));
    }
    local_remove(ctx, sym_str(pool.arena, loop_st.sym));
    ctx.in_tail = false;
    ctx.block_vars_base = prev_blen;

    let lane_body, lb_ok = lower_simd_lane_tuple(
        ctx, pool, m, type_prefixes, aliases, pref_off, pref_len, decls_off, decls_len, rhs_off, err,
    );
    let arr_start = ctx.simd_arrays_base;
    let arr_end = ctx.simd_arrays.len;

    ctx.simd_var = prev_var;
    ctx.simd_lanes = prev_lanes;
    ctx.simd_arrays_base = prev_arr_base;
    ctx.simd_forbidden.resize(prev_forb);
    ctx.locals.resize(prev_loc);
    ctx.in_tail = prev_tail;
    ctx.block_vars.resize(prev_blen);
    ctx.block_vars_base = prev_bbase;
    ctx.simd_rhs.resize(rhs_off);

    if !lb_ok {
        ctx.simd_arrays.resize(prev_arr_len);
        return SYM_EMPTY, false;
    }

    // Pre-register output names in taken_names before allocating _lane_fn / _l* temps.
    for di in 0..decls_len {
        add_taken_name(ctx, sym_str(pool.arena, ctx.simd_decls[decls_off + di].name));
    }
    let lines_s = format_multi_simd_bindings(
        ctx, pool, m, type_prefixes, decls_off, decls_len, lanes, lane_body, arr_start, arr_end,
    );
    ctx.simd_arrays.resize(prev_arr_len);

    let saved_loc2 = ctx.locals.len;
    let saved_blen2 = ctx.block_vars.len;
    let saved_pb2 = ctx.payload_bindings.len;
    for di in 0..decls_len {
        let d = ctx.simd_decls[decls_off + di];
        let dname = sym_str(pool.arena, d.name);
        local_push(ctx, dname, d.tag);
        block_var_add(ctx, dname);
        add_taken_name(ctx, dname);
        payload_remove(ctx, dname);
    }
    let cont, cok = lower_stmt_seq(
        ctx, pool, m, type_prefixes, aliases, rest_off, rest_len, tail, expected_sym, err,
    );
    ctx.locals.resize(saved_loc2);
    ctx.block_vars.resize(saved_blen2);
    ctx.payload_bindings.resize(saved_pb2);
    if !cok { return SYM_EMPTY, false; }

    let off = ctx.tmp.len;
    tmp_append_sym(ctx.tmp, lines_s);
    ctx.tmp.append("\n  ");
    tmp_append_sym(ctx.tmp, cont);
    return Sym { off: off, len: ctx.tmp.len - off }, true;
}

recursive fn lower_simd_for_pattern(
    ctx: ModelCtx&,
    pool: const AstPool&,
    m: const ProjectManifest&,
    type_prefixes: const TypePrefixEntry[:],
    aliases: const TypeAliasEntry[:],
    out_var: const u8[:],
    out_tag: Sym,
    loop_stmt_id: i64,
    rest_off: i64,
    rest_len: i64,
    tail: i64,
    err: u8[>..]&,
) -> Sym, bool {
    let func_s = sym_str(pool.arena, ctx.func);
    let out_elem_s, lanes, out_mod, out_sym, _ = simd_tag_info(sym_str(ctx.arena, out_tag));
    let loop_st = pool.stmts[loop_stmt_id];
    if loop_st.c != NO_ID || loop_st.flag2 || loop_st.a == NO_ID || pool.exprs[loop_st.a].kind != EX_INT || pool.exprs[loop_st.a].int_val != lanes {
        err.clear();
        format(err, "in ", func_s, ": simd for count must be a plain count matching array width ", lanes);
        return SYM_EMPTY, false;
    }
    if !returns_var(pool, out_var, rest_off, rest_len, tail) {
        err.clear();
        format(
            err, "in ", func_s, ": simd for loop must assign to '", out_var, "[",
            sym_str(pool.arena, loop_st.sym), "]' and return '", out_var, "'",
        );
        return SYM_EMPTY, false;
    }
    let rhs_id, vok = validate_simd_assign(pool, func_s, out_var, loop_st, err);
    if !vok { return SYM_EMPTY, false; }

    let prev_var = ctx.simd_var;
    let prev_lanes = ctx.simd_lanes;
    let prev_arr_base = ctx.simd_arrays_base;
    let prev_arr_len = ctx.simd_arrays.len;
    let prev_forb = ctx.simd_forbidden.len;
    let prev_loc = ctx.locals.len;
    let prev_tail = ctx.in_tail;
    let prev_bbase = ctx.block_vars_base;
    let prev_blen = ctx.block_vars.len;

    ctx.simd_var = loop_st.sym;
    ctx.simd_lanes = lanes;
    ctx.simd_arrays_base = prev_arr_len;
    ctx.simd_forbidden.push(sym_add(ctx.arena, out_var));
    ctx.simd_forbidden.push(sym_add(ctx.arena, sym_str(pool.arena, loop_st.sym)));
    local_remove(ctx, sym_str(pool.arena, loop_st.sym));
    ctx.in_tail = false;
    ctx.block_vars_base = prev_blen;

    let lbody = pool.exprs[loop_st.b];
    let out_elem_tag = sym_add(ctx.arena, out_elem_s);
    let lane_body, lb_ok = lower_stmt_seq(
        ctx, pool, m, type_prefixes, aliases, lbody.a, lbody.b - 1, rhs_id, out_elem_tag, err,
    );
    let arr_start = ctx.simd_arrays_base;
    let arr_end = ctx.simd_arrays.len;

    ctx.simd_var = prev_var;
    ctx.simd_lanes = prev_lanes;
    ctx.simd_arrays_base = prev_arr_base;
    ctx.simd_forbidden.resize(prev_forb);
    ctx.locals.resize(prev_loc);
    ctx.in_tail = prev_tail;
    ctx.block_vars.resize(prev_blen);
    ctx.block_vars_base = prev_bbase;

    if !lb_ok {
        ctx.simd_arrays.resize(prev_arr_len);
        return SYM_EMPTY, false;
    }

    let out_elem_ty = tag_to_antt_type(ctx, pool, m, type_prefixes, out_elem_tag);
    ctx_need(ctx, out_mod, out_sym);
    let lane_fn = fresh_name(ctx, "_lane_fn");
    let res = format_simd_record(
        ctx, pool, m, type_prefixes, lane_fn, lanes, lane_body, out_elem_ty, arr_start, arr_end,
    );
    ctx.simd_arrays.resize(prev_arr_len);
    return res, true;
}

// ---- Statement sequence and block lowering

fn count_tuple_tag_elems(s: const u8[:]) -> i64 {
    if !starts_with(s, "tuple:") { return 0; }
    var count: i64 = 1;
    for i in 6..s.len {
        if s[i] == ',' { count++; }
    }
    return count;
}

fn nth_tuple_tag_elem(arena: const u8[:], tag: Sym, idx: i64) -> Sym {
    var pos = tag.off + 6;
    let end = tag.off + tag.len;
    var cur: i64 = 0;
    while pos <= end {
        var sep = pos;
        while sep < end && arena[sep] != ',' { sep++; }
        if cur == idx {
            return Sym { off: pos, len: sep - pos };
        }
        cur++;
        if sep >= end { break; }
        pos = sep + 1;
    }
    return SYM_EMPTY;
}

recursive fn lower_multi_let_stmt(
    ctx: ModelCtx&,
    pool: const AstPool&,
    m: const ProjectManifest&,
    type_prefixes: const TypePrefixEntry[:],
    aliases: const TypeAliasEntry[:],
    head: StmtNode,
    rest_off: i64,
    rest_len: i64,
    tail: i64,
    expected_sym: Sym,
    err: u8[>..]&,
) -> Sym, bool {
    let func_s = sym_str(pool.arena, ctx.func);
    let val_tag, vok = infer_tag(ctx, pool, head.a, aliases, err);
    if !vok { return SYM_EMPTY, false; }
    let vts = sym_str(ctx.arena, val_tag);
    if !starts_with(vts, "tuple:") {
        lower_err(err, func_s, "multi-binding let requires a multi-return function call in pure models");
        return SYM_EMPTY, false;
    }
    let elem_count = count_tuple_tag_elems(vts);
    if elem_count != head.list_len {
        err.clear();
        format(err, "in ", func_s, ": multi-binding let expects ", elem_count, " names, got ", head.list_len);
        return SYM_EMPTY, false;
    }
    let val_s, ok1 = lower_non_tail(ctx, pool, m, type_prefixes, aliases, head.a, val_tag, err);
    if !ok1 { return SYM_EMPTY, false; }
    let tup_var = fresh_name(ctx, "_tup");

    let saved_loc = ctx.locals.len;
    let saved_blen = ctx.block_vars.len;
    let saved_pb = ctx.payload_bindings.len;
    for i in 0..head.list_len {
        let name = sym_str(pool.arena, pool.syms[head.list_off + i]);
        if name == "_" { continue; }
        if !check_safe_name(func_s, name, err) {
            ctx.locals.resize(saved_loc);
            ctx.block_vars.resize(saved_blen);
            ctx.payload_bindings.resize(saved_pb);
            return SYM_EMPTY, false;
        }
        let etag = nth_tuple_tag_elem(ctx.arena, val_tag, i);
        local_push(ctx, name, etag);
        block_var_add(ctx, name);
        add_taken_name(ctx, name);
        payload_remove(ctx, name);
    }

    let cont, cok = lower_stmt_seq(
        ctx, pool, m, type_prefixes, aliases, rest_off, rest_len, tail, expected_sym, err,
    );
    ctx.locals.resize(saved_loc);
    ctx.block_vars.resize(saved_blen);
    ctx.payload_bindings.resize(saved_pb);
    if !cok { return SYM_EMPTY, false; }

    let off = ctx.tmp.len;
    let tvar = sym_str(ctx.arena, tup_var);
    format(ctx.tmp, "let ", tvar, " = ");
    tmp_append_sym(ctx.tmp, val_s);
    ctx.tmp.append(" in");
    for i in 0..head.list_len {
        let name = sym_str(pool.arena, pool.syms[head.list_off + i]);
        if name == "_" { continue; }
        format(ctx.tmp, "\n  let ", name, " = ", tvar, ".", i, " in");
    }
    ctx.tmp.append("\n  ");
    tmp_append_sym(ctx.tmp, cont);
    return Sym { off: off, len: ctx.tmp.len - off }, true;
}

recursive fn lower_let_stmt(
    ctx: ModelCtx&,
    pool: const AstPool&,
    m: const ProjectManifest&,
    type_prefixes: const TypePrefixEntry[:],
    aliases: const TypeAliasEntry[:],
    head: StmtNode,
    rest_off: i64,
    rest_len: i64,
    tail: i64,
    expected_sym: Sym,
    err: u8[>..]&,
) -> Sym, bool {
    if head.list_len != 1 {
        return lower_multi_let_stmt(
            ctx, pool, m, type_prefixes, aliases, head, rest_off, rest_len, tail, expected_sym, err,
        );
    }
    let func_s = sym_str(pool.arena, ctx.func);
    let vname_sym = pool.syms[head.list_off];
    let vname = sym_str(pool.arena, vname_sym);
    let vtag, vok = resolve_let_tag(ctx, pool, head, aliases, err);
    if !vok { return SYM_EMPTY, false; }
    if vname == "_" {
        let ign = fresh_name(ctx, "_ign");
        let val_s, ok1 = lower_non_tail(ctx, pool, m, type_prefixes, aliases, head.a, vtag, err);
        if !ok1 { return SYM_EMPTY, false; }
        let cont, ok2 = lower_stmt_seq(
            ctx, pool, m, type_prefixes, aliases, rest_off, rest_len, tail, expected_sym, err,
        );
        if !ok2 { return SYM_EMPTY, false; }
        let off = ctx.tmp.len;
        format(ctx.tmp, "let ", sym_str(ctx.arena, ign), " = ");
        tmp_append_sym(ctx.tmp, val_s);
        ctx.tmp.append(" in\n  ");
        tmp_append_sym(ctx.tmp, cont);
        return Sym { off: off, len: ctx.tmp.len - off }, true;
    }
    if !check_safe_name(func_s, vname, err) { return SYM_EMPTY, false; }
    let vtag_is_simd = is_simd_tag(sym_str(ctx.arena, vtag));
    if !sym_is_empty(ctx.simd_var) && vtag_is_simd {
        lower_err3(err, func_s, "local SIMD array binding '", vname, "' inside simd for is not supported");
        return SYM_EMPTY, false;
    }
    if head.flag1 && vtag_is_simd {
        let matched, d_off, d_len, loop_id, after_idx, mok = try_match_simd_for(
            ctx, pool, aliases, vname_sym, vtag, rest_off, rest_len, err,
        );
        if !mok { return SYM_EMPTY, false; }
        if matched {
            let after_off = rest_off + after_idx;
            let after_len = rest_len - after_idx;
            var res = SYM_EMPTY;
            var sok = false;
            if d_len == 1 && returns_var(pool, vname, after_off, after_len, tail) {
                res, sok = lower_simd_for_pattern(
                    ctx, pool, m, type_prefixes, aliases, vname, vtag, loop_id, after_off, after_len, tail, err,
                );
            } else {
                res, sok = lower_multi_simd_for(
                    ctx, pool, m, type_prefixes, aliases,
                    d_off, d_len, loop_id, after_off, after_len, tail, expected_sym, err,
                );
            }
            ctx.simd_decls.resize(d_off);
            return res, sok;
        }
    }

    let built, b_matched, b_ok = try_lower_slice_build(
        ctx, pool, m, type_prefixes, aliases, vname, vtag, head.a, rest_off, rest_len, tail, err,
    );
    if b_matched { return built, b_ok; }

    let val_s, ok1 = lower_non_tail(ctx, pool, m, type_prefixes, aliases, head.a, vtag, err);
    if !ok1 { return SYM_EMPTY, false; }
    let saved_loc = ctx.locals.len;
    let saved_blen = ctx.block_vars.len;
    let saved_pb = ctx.payload_bindings.len;
    local_push(ctx, vname, vtag);
    block_var_add(ctx, vname);
    add_taken_name(ctx, vname);
    payload_remove(ctx, vname);
    let cont, ok2 = lower_stmt_seq(
        ctx, pool, m, type_prefixes, aliases, rest_off, rest_len, tail, expected_sym, err,
    );
    ctx.locals.resize(saved_loc);
    ctx.block_vars.resize(saved_blen);
    ctx.payload_bindings.resize(saved_pb);
    if !ok2 { return SYM_EMPTY, false; }

    let vt = sym_str(ctx.arena, vtag);
    if vt.len > 0 && vt != "unknown" && !is_lit_tag(vt) {
        let ann = tag_to_antt_type(ctx, pool, m, type_prefixes, vtag);
        let off = ctx.tmp.len;
        format(ctx.tmp, "let ", vname, " : ");
        tmp_append_sym(ctx.tmp, ann);
        ctx.tmp.append(" = ");
        tmp_append_sym(ctx.tmp, val_s);
        ctx.tmp.append(" in\n  ");
        tmp_append_sym(ctx.tmp, cont);
        return Sym { off: off, len: ctx.tmp.len - off }, true;
    }
    let off = ctx.tmp.len;
    format(ctx.tmp, "let ", vname, " = ");
    tmp_append_sym(ctx.tmp, val_s);
    ctx.tmp.append(" in\n  ");
    tmp_append_sym(ctx.tmp, cont);
    return Sym { off: off, len: ctx.tmp.len - off }, true;
}

recursive fn lower_assign_stmt(
    ctx: ModelCtx&,
    pool: const AstPool&,
    m: const ProjectManifest&,
    type_prefixes: const TypePrefixEntry[:],
    aliases: const TypeAliasEntry[:],
    head: StmtNode,
    rest_off: i64,
    rest_len: i64,
    tail: i64,
    expected_sym: Sym,
    err: u8[>..]&,
) -> Sym, bool {
    let func_s = sym_str(pool.arena, ctx.func);
    let op_s = sym_str(pool.arena, head.sym);
    let bin_op = compound_assign_op(op_s);
    if head.b == NO_ID || pool.exprs[head.b].kind != EX_IDENT || (op_s != "=" && bin_op.len == 0) {
        lower_err3(err, func_s, "unsupported assignment '", op_s, "' in pure model");
        return SYM_EMPTY, false;
    }
    let vname = sym_str(pool.arena, pool.exprs[head.b].sym);
    if !block_var_contains(ctx, vname) {
        lower_err3(
            err, func_s,
            "assignment to outer-scope variable '", vname,
            "' inside nested block is not supported in pure models",
        );
        return SYM_EMPTY, false;
    }
    let ltag, _ = local_lookup(ctx, vname);
    var val_s = SYM_EMPTY;
    var vok = false;
    if op_s == "=" {
        val_s, vok = lower_non_tail(ctx, pool, m, type_prefixes, aliases, head.a, ltag, err);
    } else {
        let prev_tail = ctx.in_tail;
        ctx.in_tail = false;
        val_s, vok = lower_binary_parts(
            ctx, pool, m, type_prefixes, aliases, bin_op, head.b, head.a, ltag, err,
        );
        ctx.in_tail = prev_tail;
    }
    if !vok { return SYM_EMPTY, false; }
    let cont, cok = lower_stmt_seq(
        ctx, pool, m, type_prefixes, aliases, rest_off, rest_len, tail, expected_sym, err,
    );
    if !cok { return SYM_EMPTY, false; }
    let off = ctx.tmp.len;
    format(ctx.tmp, "let ", vname, " = ");
    tmp_append_sym(ctx.tmp, val_s);
    ctx.tmp.append(" in\n  ");
    tmp_append_sym(ctx.tmp, cont);
    return Sym { off: off, len: ctx.tmp.len - off }, true;
}

recursive fn lower_return_tuple_vals(
    ctx: ModelCtx&,
    pool: const AstPool&,
    m: const ProjectManifest&,
    type_prefixes: const TypePrefixEntry[:],
    aliases: const TypeAliasEntry[:],
    list_off: i64,
    list_len: i64,
    expected_sym: Sym,
    idx: i64,
    err: u8[>..]&,
) -> Sym, bool {
    let etag = nth_tuple_tag_elem(ctx.arena, expected_sym, idx);
    let head, ok = lower_non_tail(
        ctx, pool, m, type_prefixes, aliases, pool.expr_ids[list_off + idx], etag, err,
    );
    if !ok { return SYM_EMPTY, false; }
    if idx + 1 >= list_len { return head, true; }
    let rest, rok = lower_return_tuple_vals(
        ctx, pool, m, type_prefixes, aliases, list_off, list_len, expected_sym, idx + 1, err,
    );
    if !rok { return SYM_EMPTY, false; }
    let off = ctx.tmp.len;
    tmp_append_sym(ctx.tmp, head);
    ctx.tmp.append(", ");
    tmp_append_sym(ctx.tmp, rest);
    return Sym { off: off, len: ctx.tmp.len - off }, true;
}

recursive fn lower_return_stmt(
    ctx: ModelCtx&,
    pool: const AstPool&,
    m: const ProjectManifest&,
    type_prefixes: const TypePrefixEntry[:],
    aliases: const TypeAliasEntry[:],
    head: StmtNode,
    rest_len: i64,
    tail: i64,
    expected_sym: Sym,
    err: u8[>..]&,
) -> Sym, bool {
    let func_s = sym_str(pool.arena, ctx.func);
    if !ctx.in_tail || rest_len > 0 || tail != NO_ID {
        lower_err(err, func_s, "non-tail early return is not supported in pure models");
        return SYM_EMPTY, false;
    }
    if head.list_len == 1 {
        return lower_expr(
            ctx, pool, m, type_prefixes, aliases, pool.expr_ids[head.list_off], expected_sym, err,
        );
    }
    let ex_s = sym_str(ctx.arena, expected_sym);
    if head.list_len > 1 && starts_with(ex_s, "tuple:") && count_tuple_tag_elems(ex_s) == head.list_len {
        let parts, ok = lower_return_tuple_vals(
            ctx, pool, m, type_prefixes, aliases, head.list_off, head.list_len, expected_sym, 0, err,
        );
        if !ok { return SYM_EMPTY, false; }
        let off = ctx.tmp.len;
        ctx.tmp.push('(');
        tmp_append_sym(ctx.tmp, parts);
        ctx.tmp.push(')');
        return Sym { off: off, len: ctx.tmp.len - off }, true;
    }
    err.clear();
    format(err, "in ", func_s, ": return value count (", head.list_len, ") does not match function signature");
    return SYM_EMPTY, false;
}

recursive fn lower_stmt_seq(
    ctx: ModelCtx&,
    pool: const AstPool&,
    m: const ProjectManifest&,
    type_prefixes: const TypePrefixEntry[:],
    aliases: const TypeAliasEntry[:],
    stmts_off: i64,
    stmts_len: i64,
    tail: i64,
    expected_sym: Sym,
    err: u8[>..]&,
) -> Sym, bool {
    if stmts_len == 0 {
        if tail == NO_ID {
            lower_err(err, sym_str(pool.arena, ctx.func), "missing return expression in pure function");
            return SYM_EMPTY, false;
        }
        return lower_expr(ctx, pool, m, type_prefixes, aliases, tail, expected_sym, err);
    }
    let head = pool.stmts[pool.stmt_ids[stmts_off]];
    let rest_off = stmts_off + 1;
    let rest_len = stmts_len - 1;
    if head.kind == ST_LET {
        return lower_let_stmt(
            ctx, pool, m, type_prefixes, aliases, head, rest_off, rest_len, tail, expected_sym, err,
        );
    }
    if head.kind == ST_ASSIGN {
        return lower_assign_stmt(
            ctx, pool, m, type_prefixes, aliases, head, rest_off, rest_len, tail, expected_sym, err,
        );
    }
    if head.kind == ST_FOR {
        return lower_for_fold(
            ctx, pool, m, type_prefixes, aliases, head, rest_off, rest_len, tail, expected_sym, err,
        );
    }
    if head.kind == ST_RETURN {
        return lower_return_stmt(
            ctx, pool, m, type_prefixes, aliases, head, rest_len, tail, expected_sym, err,
        );
    }
    if head.kind == ST_EXPR && rest_len == 0 && tail == NO_ID {
        return lower_expr(ctx, pool, m, type_prefixes, aliases, head.a, expected_sym, err);
    }
    lower_err3(
        err, sym_str(pool.arena, ctx.func),
        "unsupported statement ", stmt_kind_name(head.kind), " in pure model",
    );
    return SYM_EMPTY, false;
}

recursive fn lower_block(
    ctx: ModelCtx&,
    pool: const AstPool&,
    m: const ProjectManifest&,
    type_prefixes: const TypePrefixEntry[:],
    aliases: const TypeAliasEntry[:],
    block_id: i64,
    expected_sym: Sym,
    err: u8[>..]&,
) -> Sym, bool {
    let blk = pool.exprs[block_id];
    return lower_stmt_seq(ctx, pool, m, type_prefixes, aliases, blk.a, blk.b, blk.c, expected_sym, err);
}

// ---- Context map collection & top-level module emission

fn fn_return_tag(
    ctx: ModelCtx&,
    pool: const AstPool&,
    fn_decl: FnDecl,
    aliases: const TypeAliasEntry[:],
    err: u8[>..]&,
) -> Sym, bool, bool {
    if fn_decl.rets_len == 0 {
        return SYM_EMPTY, false, true;
    }
    if fn_decl.rets_len == 1 {
        let t, ok = type_tag(ctx, pool, pool.type_ids[fn_decl.rets_off], aliases, err);
        return t, true, ok;
    }
    var buf: u8[>..] = [];
    buf.append("tuple:");
    for i in 0..fn_decl.rets_len {
        let t, ok = type_tag(ctx, pool, pool.type_ids[fn_decl.rets_off + i], aliases, err);
        if !ok { return SYM_EMPTY, false, false; }
        if i > 0 { buf.push(','); }
        buf.append(sym_str(ctx.arena, t));
    }
    return sym_add(ctx.arena, buf), true, true;
}

fn collect_context_maps(
    ctx: ModelCtx&,
    pool: const AstPool&,
    aliases: const TypeAliasEntry[:],
    err: u8[>..]&,
) -> bool {
    for fi in 0..pool.files.len {
        let f = pool.files[fi];
        for si in f.structs_off..f.structs_off + f.structs_len {
            let st = pool.structs[si];
            if st.tparams_len == 0 {
                let f_off = ctx.sfields.len;
                for fld_i in st.fields_off..st.fields_off + st.fields_len {
                    let fld = pool.fields[fld_i];
                    let ftag, ok = type_tag(ctx, pool, fld.ty, aliases, err);
                    if !ok { return false; }
                    ctx.sfields.push(NameTag { name: fld.name, tag: ftag });
                }
                ctx.structs.push(StructInfo {
                    name: st.name,
                    fields_off: f_off,
                    fields_len: st.fields_len,
                });
            }
        }
        for ei in f.enums_off..f.enums_off + f.enums_len {
            let en = pool.enums[ei];
            ctx.enums.push(EnumInfo { name: en.name, enum_idx: ei });
            for vi in en.variants_off..en.variants_off + en.variants_len {
                let v = pool.variants[vi];
                if v.kind == VK_TUPLE { continue; }
                let vf_off = ctx.sfields.len;
                for fld_i in v.fields_off..v.fields_off + v.fields_len {
                    let fld = pool.fields[fld_i];
                    let ftag, ok = type_tag(ctx, pool, fld.ty, aliases, err);
                    if !ok { return false; }
                    ctx.sfields.push(NameTag { name: fld.name, tag: ftag });
                }
                ctx.enum_variants.push(EnumVariantInfo {
                    ename: en.name,
                    vname: v.name,
                    fields_off: vf_off,
                    fields_len: v.fields_len,
                });
            }
        }
        for ci in f.consts_off..f.consts_off + f.consts_len {
            let c = pool.consts[ci];
            if c.is_const {
                var ctag = SYM_EMPTY;
                if c.ty != NO_ID {
                    let t, ok = type_tag(ctx, pool, c.ty, aliases, err);
                    if !ok { return false; }
                    ctag = t;
                }
                ctx.consts.push(ConstInfo {
                    name: c.name,
                    tag: ctag,
                    expr_id: c.value,
                });
            }
        }
        for fni in f.fns_off..f.fns_off + f.fns_len {
            let fn_decl = pool.fns[fni];
            let rtag, has_ret, rok = fn_return_tag(ctx, pool, fn_decl, aliases, err);
            if !rok { return false; }
            if has_ret {
                ctx.fn_returns.push(FnRetInfo { name: fn_decl.name, tag: rtag });
            }
            let p_off = ctx.fn_param_tags.len;
            for pi in fn_decl.params_off..fn_decl.params_off + fn_decl.params_len {
                let p = pool.params[pi];
                let ptag, pok = type_tag(ctx, pool, p.ty, aliases, err);
                if !pok { return false; }
                ctx.fn_param_tags.push(ptag);
            }
            ctx.fn_params.push(FnParamsInfo {
                name: fn_decl.name,
                params_off: p_off,
                params_len: fn_decl.params_len,
            });
        }
    }
    return true;
}

fn lower_single_fn(
    ctx: ModelCtx&,
    pool: const AstPool&,
    m: const ProjectManifest&,
    fn_id: i64,
    type_prefixes: const TypePrefixEntry[:],
    aliases: const TypeAliasEntry[:],
    out_def: u8[>..]&,
    err: u8[>..]&,
) -> bool {
    let fn_decl = pool.fns[fn_id];
    let fn_name = sym_str(pool.arena, fn_decl.name);
    if fn_decl.is_extern || fn_decl.body_expr == NO_ID {
        return lower_err(err, fn_name, "cannot lower extern FFI function as a proved model");
    }
    if fn_decl.tparams_len > 0 {
        return lower_err(err, fn_name, "generic functions are not supported in pure models");
    }
    if fn_decl.rets_len == 0 {
        return lower_err(err, fn_name, "pure model functions must return at least one value");
    }

    // Reset per-function state.
    ctx.tmp.clear();
    ctx.func = fn_decl.name;
    ctx.locals.clear();
    ctx.payload_fields.clear();
    ctx.payload_bindings.clear();
    ctx.block_vars.clear();
    ctx.block_vars_base = 0;
    ctx.in_tail = true;
    ctx.simd_var = SYM_EMPTY;
    ctx.simd_lanes = 0;
    ctx.simd_forbidden.clear();
    ctx.simd_arrays.clear();
    ctx.simd_arrays_base = 0;
    ctx.taken_names.clear();
    ctx.mut_stack.clear();
    ctx.simd_decls.clear();
    ctx.simd_rhs.clear();

    for i in 0..ctx.declared_fns.len {
        add_taken_name(ctx, sym_str(pool.arena, ctx.declared_fns[i]));
    }

    var sig_buf: u8[>..] = [];
    var lhs_buf: u8[>..] = [];
    lhs_buf.append(fn_name);

    for pi in fn_decl.params_off..fn_decl.params_off + fn_decl.params_len {
        let p = pool.params[pi];
        let pname = sym_str(pool.arena, p.name);
        if !check_safe_name(fn_name, pname, err) { return false; }
        if p.ty >= 0 && p.ty < pool.types.len {
            let pty = pool.types[p.ty];
            if pty.kind == TY_REF && !pty.is_const {
                return lower_err3(
                    err, fn_name,
                    "mutable reference parameter '", pname, "' is not supported in pure models",
                );
            }
        }
        let ptag, pok = type_tag(ctx, pool, p.ty, aliases, err);
        if !pok { return false; }
        local_push(ctx, pname, ptag);
        add_taken_name(ctx, pname);
        let p_antt = tag_to_antt_type(ctx, pool, m, type_prefixes, ptag);
        sig_buf.append(sym_str(ctx.tmp, p_antt));
        sig_buf.append(" → ");
        format(lhs_buf, " ", pname);
    }

    var ret_tag = SYM_EMPTY;
    if fn_decl.rets_len == 1 {
        let rt, rok = type_tag(ctx, pool, pool.type_ids[fn_decl.rets_off], aliases, err);
        if !rok { return false; }
        ret_tag = rt;
        let r_antt = tag_to_antt_type(ctx, pool, m, type_prefixes, rt);
        sig_buf.append(sym_str(ctx.tmp, r_antt));
    } else {
        var tup_buf: u8[>..] = [];
        tup_buf.append("tuple:");
        for i in 0..fn_decl.rets_len {
            let rt, rok = type_tag(ctx, pool, pool.type_ids[fn_decl.rets_off + i], aliases, err);
            if !rok { return false; }
            if i > 0 {
                tup_buf.push(',');
                sig_buf.append(" × ");
            }
            tup_buf.append(sym_str(ctx.arena, rt));
            let r_antt = tag_to_antt_type(ctx, pool, m, type_prefixes, rt);
            sig_buf.append(sym_str(ctx.tmp, r_antt));
        }
        ret_tag = sym_add(ctx.arena, tup_buf);
    }

    let body_s, bok = lower_block(ctx, pool, m, type_prefixes, aliases, fn_decl.body_expr, ret_tag, err);
    if !bok { return false; }

    format(out_def, "unfoldable pub ", fn_name, " : ", sig_buf, "\n", lhs_buf, " =\n  ", sym_str(ctx.tmp, body_s), "\n");
    return true;
}

// Emit AnTT `model/src/Lib.antt` for all selected pure Goose functions.
fn emit_model_module(
    m: const ProjectManifest&,
    pool: const AstPool&,
    ordered_fn_ids: const i64[:],
    type_prefixes: const TypePrefixEntry[:],
    aliases: const TypeAliasEntry[:],
    out: u8[>..]&,
    err: u8[>..]&,
) -> bool {
    out.clear();
    var ctx = ModelCtx { .. };
    if !collect_context_maps(ctx, pool, aliases, err) {
        return false;
    }
    for i in 0..ordered_fn_ids.len {
        ctx.declared_fns.push(pool.fns[ordered_fn_ids[i]].name);
    }

    var defs_buf: u8[>..] = [];
    for i in 0..ordered_fn_ids.len {
        if i > 0 { defs_buf.push('\n'); }
        if !lower_single_fn(ctx, pool, m, ordered_fn_ids[i], type_prefixes, aliases, defs_buf, err) {
            return false;
        }
    }

    out.append("-- generated by goose-antt model\n");
    if ctx.use_nat_qual {
        out.append("use Prim.Native.Nat as Nat\n");
    }
    if ctx.type_imports.len > 0 {
        out.append("from types use ");
        for i in 0..ctx.type_imports.len {
            if i > 0 { out.append(", "); }
            out.append(sym_str(ctx.arena, ctx.type_imports[i]));
        }
        out.push('\n');
    }
    for mi in 0..ctx.import_mods.len {
        format(out, "from ", sym_str(ctx.arena, ctx.import_mods[mi]), " use ");
        var first = true;
        for ei in 0..ctx.import_entries.len {
            if ctx.import_entries[ei].mod_idx == mi {
                if !first { out.append(", "); }
                out.append(sym_str(ctx.arena, ctx.import_entries[ei].sym));
                first = false;
            }
        }
        out.push('\n');
    }
    out.push('\n');
    if ordered_fn_ids.len == 0 {
        out.append("-- no model functions selected\n");
    } else {
        // Trim trailing whitespace and ensure a single trailing newline.
        var end = defs_buf.len;
        while end > 0 && is_ascii_ws(defs_buf[end - 1]) { end--; }
        out.append(defs_buf[..end]);
        out.push('\n');
    }
    return true;
}

