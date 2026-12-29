// Lower Goose structs, enums, type aliases, and constant tables into an AnTT `types` module.

import std;
import path;
import strbuf;
import ast;
import manifest;

// Bitflags for GooseLogic.Floats symbols (canonical emission order).
const FL_DOUBLE3: u32 = 1;
const FL_FLOAT3: u32 = 2;
const FL_F32X8: u32 = 4;
const FL_F32X16: u32 = 8;
const FL_F64X8: u32 = 16;

// Bitflags for GooseLogic.Vectors symbols (canonical emission order).
const VL_U8X16: u32 = 1;
const VL_U8X64: u32 = 2;
const VL_I16X16: u32 = 4;
const VL_I16X32: u32 = 8;
const VL_U32X16: u32 = 16;
const VL_I32X16: u32 = 32;
const VL_U64X8: u32 = 64;

struct TypeUsage {
    need_nat: bool = false,
    need_int: bool = false,
    need_float: bool = false,
    need_bool: bool = false,
    need_list: bool = false,
    float_syms: u32 = 0,
    vector_syms: u32 = 0,
}

struct TypeAliasEntry {
    name: Sym,       // in AstPool.arena
    target: i64,     // TypeId in AstPool.types
}

struct TypePrefixEntry {
    name: Sym,       // bare decl name in AstPool.arena
    prefix: Sym,     // prefix in ProjectManifest.arena (SYM_EMPTY if none)
}

struct TypeDeclItem {
    line: i64,
    kind: i64,       // 0 = struct, 1 = enum, 2 = const
    idx: i64,
}

const TD_STRUCT: i64 = 0;
const TD_ENUM: i64 = 1;
const TD_CONST: i64 = 2;

fn is_unsigned_type(name: const u8[:]) -> bool {
    return name == "u8" || name == "u16" || name == "u32" || name == "u64";
}

fn is_signed_type(name: const u8[:]) -> bool {
    return name == "i8" || name == "i16" || name == "i32" || name == "i64";
}

fn is_float_type(name: const u8[:]) -> bool {
    return name == "f32" || name == "f64";
}

fn is_vec_name(name: const u8[:]) -> bool {
    return name == "double3" || name == "float3";
}

// Look up a SIMD fixed-array `(elem_name, length)` pair.
// Returns `(antt_sym, is_float_module, bitflag)`. `bitflag == 0` means not a SIMD vector.
fn simd_vector_lookup(elem_name: const u8[:], length: i64) -> const u8[:], bool, u32 {
    if elem_name == "f32" && length == 8 { return "F32x8", true, FL_F32X8; }
    if elem_name == "f32" && length == 16 { return "F32x16", true, FL_F32X16; }
    if elem_name == "f64" && length == 8 { return "F64x8", true, FL_F64X8; }
    if elem_name == "u8" && length == 16 { return "U8x16", false, VL_U8X16; }
    if elem_name == "u8" && length == 64 { return "U8x64", false, VL_U8X64; }
    if elem_name == "i16" && length == 16 { return "I16x16", false, VL_I16X16; }
    if elem_name == "i16" && length == 32 { return "I16x32", false, VL_I16X32; }
    if elem_name == "u32" && length == 16 { return "U32x16", false, VL_U32X16; }
    if elem_name == "i32" && length == 16 { return "I32x16", false, VL_I32X16; }
    if elem_name == "u64" && length == 8 { return "U64x8", false, VL_U64X8; }
    return "", false, 0;
}

fn is_path_sep(c: u8) -> bool {
    return c == '/' || c == '\\';
}

// Step backwards by one non-empty, non-`.` path component in `p[..end]`.
fn prev_path_part(p: const u8[:], end: i64) -> const u8[:], i64 {
    var e = end;
    while e > 0 {
        while e > 0 && is_path_sep(p[e - 1]) { e--; }
        if e == 0 { return "", 0; }
        var s = e;
        while s > 0 && !is_path_sep(p[s - 1]) { s--; }
        let part = p[s..e];
        if part == "." {
            e = s;
            continue;
        }
        return part, s;
    }
    return "", 0;
}

// Portably check whether `source_rel` matches a manifest file filter (suffix of path components).
fn file_matches(source_rel: const u8[:], wanted: const u8[:]) -> bool {
    let w = trim(wanted);
    if w.len == 0 { return true; }
    var si = source_rel.len;
    var wi = w.len;
    while true {
        let wp, wnext = prev_path_part(w, wi);
        if wp.len == 0 { return true; }
        let sp, snext = prev_path_part(source_rel, si);
        if sp.len == 0 || sp != wp { return false; }
        wi = wnext;
        si = snext;
    }
    return true;
}

fn kv_lookup_sym(arena: const u8[:], pairs: const KvPair[:], key: const u8[:]) -> Sym, bool {
    var i = pairs.len - 1;
    while i >= 0 {
        if sym_eq(arena, pairs[i].key, key) {
            return pairs[i].val, true;
        }
        i--;
    }
    return SYM_EMPTY, false;
}

fn file_prefix_sym(
    rel_path: const u8[:],
    manifest_arena: const u8[:],
    prefixes: const KvPair[:],
) -> Sym {
    let v0, ok0 = kv_lookup_sym(manifest_arena, prefixes, rel_path);
    if ok0 { return v0; }
    let _, base = path::split(rel_path);
    let v1, ok1 = kv_lookup_sym(manifest_arena, prefixes, base);
    if ok1 { return v1; }
    let ext = path::ext(rel_path);
    let stem = base[..base.len - ext.len];
    let v2, ok2 = kv_lookup_sym(manifest_arena, prefixes, stem);
    if ok2 { return v2; }
    return SYM_EMPTY;
}

fn file_prefix(
    rel_path: const u8[:],
    manifest_arena: const u8[:],
    prefixes: const KvPair[:],
) -> const u8[:] {
    let sym = file_prefix_sym(rel_path, manifest_arena, prefixes);
    return sym_str(manifest_arena, sym);
}

fn strip_namespace(name: const u8[:]) -> const u8[:] {
    var pos: i64 = 0;
    var last: i64 = -1;
    while pos + 1 < name.len {
        if name[pos] == ':' && name[pos + 1] == ':' {
            last = pos + 2;
            pos += 2;
        } else {
            pos++;
        }
    }
    if last >= 0 { return name[last..]; }
    return name;
}

fn collect_type_aliases(
    pool: const AstPool&,
    aliases: TypeAliasEntry[>..]&,
    err: u8[>..]&,
) -> bool {
    aliases.clear();
    for fi in 0..pool.files.len {
        let f = pool.files[fi];
        for ai in f.aliases_off..f.aliases_off + f.aliases_len {
            let al = pool.aliases[ai];
            let al_name = sym_str(pool.arena, al.name);
            for k in 0..aliases.len {
                if sym_eq(pool.arena, aliases[k].name, al_name) {
                    format(err, "duplicate type alias '", al_name, "' across sources");
                    return false;
                }
            }
            aliases.push(TypeAliasEntry { name: al.name, target: al.target });
        }
    }
    return true;
}

fn find_alias_idx(
    pool: const AstPool&,
    aliases: const TypeAliasEntry[:],
    name: const u8[:],
) -> i64 {
    for i in 0..aliases.len {
        if sym_eq(pool.arena, aliases[i].name, name) { return i; }
    }
    return -1;
}

fn resolve_type_alias(
    pool: const AstPool&,
    ty_id: i64,
    aliases: const TypeAliasEntry[:],
    err: u8[>..]&,
) -> i64, bool {
    var cur = ty_id;
    var seen: i64[>..] = [];
    while cur >= 0 && cur < pool.types.len {
        let ty = pool.types[cur];
        if ty.kind == TY_NAMED && ty.args_len == 0 {
            let tname = sym_str(pool.arena, ty.name);
            let idx = find_alias_idx(pool, aliases, tname);
            if idx >= 0 {
                for s in seen {
                    if s == idx {
                        format(err, "cyclic type alias '", tname, "'");
                        return NO_ID, false;
                    }
                }
                seen.push(idx);
                cur = aliases[idx].target;
                continue;
            }
        }
        return cur, true;
    }
    return cur, true;
}

fn find_type_prefix_idx(
    pool_arena: const u8[:],
    table: const TypePrefixEntry[:],
    bare_name: const u8[:],
) -> i64 {
    for i in 0..table.len {
        if sym_eq(pool_arena, table[i].name, bare_name) { return i; }
    }
    return -1;
}

fn lookup_type_prefix(
    pool_arena: const u8[:],
    manifest_arena: const u8[:],
    table: const TypePrefixEntry[:],
    bare_name: const u8[:],
) -> const u8[:], bool {
    let idx = find_type_prefix_idx(pool_arena, table, bare_name);
    if idx < 0 { return "", false; }
    return sym_str(manifest_arena, table[idx].prefix), true;
}

fn register_prefixed_type(
    pool_arena: const u8[:],
    manifest_arena: const u8[:],
    decl_name: Sym,
    pref_sym: Sym,
    emitted_arena: u8[>..]&,
    emitted_names: Sym[>..]&,
    table: TypePrefixEntry[>..]&,
    err: u8[>..]&,
) -> bool {
    let bare = sym_str(pool_arena, decl_name);
    let pref = sym_str(manifest_arena, pref_sym);
    var pname_buf: u8[>..] = [];
    format(pname_buf, pref, bare);
    for i in 0..emitted_names.len {
        if sym_eq(emitted_arena, emitted_names[i], pname_buf) {
            format(err, "duplicate type name '", pname_buf, "' across parsed Goose sources");
            return false;
        }
    }
    let existing = find_type_prefix_idx(pool_arena, table, bare);
    if existing >= 0 && sym_str(manifest_arena, table[existing].prefix) != pref {
        format(err, "ambiguous bare type name '", bare, "' across files with different prefixes");
        return false;
    }
    emitted_names.push(sym_add(emitted_arena, pname_buf));
    if existing < 0 {
        table.push(TypePrefixEntry { name: decl_name, prefix: pref_sym });
    }
    return true;
}

fn collect_type_prefixes(
    pool: const AstPool&,
    manifest_arena: const u8[:],
    prefixes: const KvPair[:],
    table: TypePrefixEntry[>..]&,
    err: u8[>..]&,
) -> bool {
    table.clear();
    var emitted_arena: u8[>..] = [];
    var emitted_names: Sym[>..] = [];
    for fi in 0..pool.files.len {
        let f = pool.files[fi];
        let pref_sym = file_prefix_sym(sym_str(pool.arena, f.rel_path), manifest_arena, prefixes);
        for si in f.structs_off..f.structs_off + f.structs_len {
            let st = pool.structs[si];
            if st.tparams_len == 0 {
                if !register_prefixed_type(
                    pool.arena,
                    manifest_arena,
                    st.name,
                    pref_sym,
                    emitted_arena,
                    emitted_names,
                    table,
                    err,
                ) {
                    return false;
                }
            }
        }
        for ei in f.enums_off..f.enums_off + f.enums_len {
            let en = pool.enums[ei];
            if !register_prefixed_type(
                pool.arena,
                manifest_arena,
                en.name,
                pref_sym,
                emitted_arena,
                emitted_names,
                table,
                err,
            ) {
                return false;
            }
        }
    }
    return true;
}

fn needs_wrap(s: const u8[:]) -> bool {
    return find(s, " ") >= 0 || find(s, "→") >= 0 || find(s, "×") >= 0;
}

fn wrap_slice_in_place(out: u8[>..]&, start: i64) {
    if !needs_wrap(out[start..]) { return; }
    out.push(')');
    var i = out.len - 1;
    while i > start {
        out[i] = out[i - 1];
        i--;
    }
    out[start] = '(';
    out.push(')');
}

// Recursively lower a Goose `TypeNode` into an AnTT type string, appending to `out`.
recursive fn type_to_antt(
    pool: const AstPool&,
    ty_id: i64,
    manifest_arena: const u8[:],
    type_prefixes: const TypePrefixEntry[:],
    aliases: const TypeAliasEntry[:],
    usage: TypeUsage&,
    out: u8[>..]&,
    err: u8[>..]&,
) -> bool {
    if ty_id < 0 || ty_id >= pool.types.len {
        format(err, "invalid Goose type id: ", ty_id);
        return false;
    }
    let resolved_id, rok = resolve_type_alias(pool, ty_id, aliases, err);
    if !rok { return false; }
    let ty = pool.types[resolved_id];

    if ty.kind == TY_REF {
        return type_to_antt(pool, ty.inner, manifest_arena, type_prefixes, aliases, usage, out, err);
    }
    if ty.kind == TY_DYN_ARR || ty.kind == TY_SLICE {
        usage.need_list = true;
        out.append("List ");
        let start = out.len;
        if !type_to_antt(pool, ty.inner, manifest_arena, type_prefixes, aliases, usage, out, err) {
            return false;
        }
        wrap_slice_in_place(out, start);
        return true;
    }
    if ty.kind == TY_FIXED_ARR {
        let elem_id, eok = resolve_type_alias(pool, ty.inner, aliases, err);
        if !eok { return false; }
        if elem_id >= 0 && elem_id < pool.types.len {
            let elem = pool.types[elem_id];
            if elem.kind == TY_NAMED {
                let sym, is_flt, bit = simd_vector_lookup(sym_str(pool.arena, elem.name), ty.length);
                if bit != 0 {
                    if is_flt {
                        usage.float_syms |= bit;
                    } else {
                        usage.vector_syms |= bit;
                    }
                    out.append(sym);
                    return true;
                }
            }
        }
        usage.need_list = true;
        out.append("List ");
        let start = out.len;
        if !type_to_antt(pool, elem_id, manifest_arena, type_prefixes, aliases, usage, out, err) {
            return false;
        }
        wrap_slice_in_place(out, start);
        return true;
    }
    if ty.kind == TY_NAMED {
        let name = strip_namespace(sym_str(pool.arena, ty.name));
        if is_unsigned_type(name) {
            usage.need_nat = true;
            out.append("ℕ");
            return true;
        }
        if is_signed_type(name) {
            usage.need_int = true;
            out.append("ℤ");
            return true;
        }
        if is_float_type(name) {
            usage.need_float = true;
            out.append("Float");
            return true;
        }
        if name == "bool" {
            usage.need_bool = true;
            out.append("Bool");
            return true;
        }
        if name == "double3" {
            usage.float_syms |= FL_DOUBLE3;
            out.append("Double3");
            return true;
        }
        if name == "float3" {
            usage.float_syms |= FL_FLOAT3;
            out.append("Float3");
            return true;
        }
        if name == "vec3" && ty.args_len == 1 {
            let arg_id = pool.type_ids[ty.args_off];
            if arg_id >= 0 && arg_id < pool.types.len {
                let arg = pool.types[arg_id];
                if arg.kind == TY_NAMED {
                    if sym_eq(pool.arena, arg.name, "f64") {
                        usage.float_syms |= FL_DOUBLE3;
                        out.append("Double3");
                        return true;
                    }
                    if sym_eq(pool.arena, arg.name, "f32") {
                        usage.float_syms |= FL_FLOAT3;
                        out.append("Float3");
                        return true;
                    }
                }
            }
        }
        let pref, _ = lookup_type_prefix(pool.arena, manifest_arena, type_prefixes, name);
        out.append(pref);
        out.append(name);
        return true;
    }
    format(err, "unsupported Goose type expression kind: ", ty.kind);
    return false;
}

fn emit_struct_decl(
    pool: const AstPool&,
    decl: StructDecl,
    pref: const u8[:],
    manifest_arena: const u8[:],
    type_prefixes: const TypePrefixEntry[:],
    aliases: const TypeAliasEntry[:],
    usage: TypeUsage&,
    out: u8[>..]&,
    err: u8[>..]&,
) -> bool {
    let sname = sym_str(pool.arena, decl.name);
    format(out, "pub record ", pref, sname, " : Type 0 where\n");
    for fi in decl.fields_off..decl.fields_off + decl.fields_len {
        let fld = pool.fields[fi];
        format(out, "  pub ", sym_str(pool.arena, fld.name), " : ");
        if !type_to_antt(pool, fld.ty, manifest_arena, type_prefixes, aliases, usage, out, err) {
            return false;
        }
        out.push('\n');
    }
    return true;
}

fn emit_enum_decl(
    pool: const AstPool&,
    decl: EnumDecl,
    pref: const u8[:],
    manifest_arena: const u8[:],
    type_prefixes: const TypePrefixEntry[:],
    aliases: const TypeAliasEntry[:],
    usage: TypeUsage&,
    out: u8[>..]&,
    err: u8[>..]&,
) -> bool {
    let ename = sym_str(pool.arena, decl.name);
    format(out, "pub data ", pref, ename, " : Type 0 where\n");
    for vi in decl.variants_off..decl.variants_off + decl.variants_len {
        let v = pool.variants[vi];
        format(out, "  ", pref, sym_str(pool.arena, v.name), " : ");
        if v.kind == VK_TUPLE {
            for ti in v.tuple_off..v.tuple_off + v.tuple_len {
                let tid = pool.type_ids[ti];
                if !type_to_antt(pool, tid, manifest_arena, type_prefixes, aliases, usage, out, err) {
                    return false;
                }
                out.append(" → ");
            }
        } else if v.kind == VK_NAMED {
            for fi in v.fields_off..v.fields_off + v.fields_len {
                let fld = pool.fields[fi];
                format(out, "(", sym_str(pool.arena, fld.name), " : ");
                if !type_to_antt(pool, fld.ty, manifest_arena, type_prefixes, aliases, usage, out, err) {
                    return false;
                }
                out.append(") → ");
            }
        }
        format(out, pref, ename, "\n");
    }
    return true;
}

// Emit a constant fixed-array table (either a SIMD vector record or `List ℕ`).
// Returns `(emitted, ok)`.
fn emit_const_list(
    pool: const AstPool&,
    decl: ConstDecl,
    pref: const u8[:],
    aliases: const TypeAliasEntry[:],
    usage: TypeUsage&,
    out: u8[>..]&,
    err: u8[>..]&,
) -> bool, bool {
    if !decl.is_const || decl.ty == NO_ID || decl.value == NO_ID {
        return false, true;
    }
    let val = pool.exprs[decl.value];
    if val.kind != EX_ARRAY_LIT || val.c != NO_ID {
        return false, true;
    }
    let ty_id, tok = resolve_type_alias(pool, decl.ty, aliases, err);
    if !tok { return false, false; }
    if ty_id < 0 || ty_id >= pool.types.len { return false, true; }
    let ty = pool.types[ty_id];
    if ty.kind != TY_FIXED_ARR { return false, true; }

    let elem_id, eok = resolve_type_alias(pool, ty.inner, aliases, err);
    if !eok { return false, false; }
    if elem_id < 0 || elem_id >= pool.types.len { return false, true; }
    let elem = pool.types[elem_id];
    if elem.kind != TY_NAMED || !is_unsigned_type(sym_str(pool.arena, elem.name)) {
        return false, true;
    }

    for i in val.list_off..val.list_off + val.list_len {
        let eid = pool.expr_ids[i];
        if eid < 0 || eid >= pool.exprs.len || pool.exprs[eid].kind != EX_INT {
            return false, true;
        }
    }

    let cname = sym_str(pool.arena, decl.name);
    let sym, is_flt, bit = simd_vector_lookup(sym_str(pool.arena, elem.name), ty.length);
    if bit != 0 {
        if val.list_len != ty.length { return false, true; }
        if is_flt {
            usage.float_syms |= bit;
        } else {
            usage.vector_syms |= bit;
        }
        format(out, "abbrev pub ", pref, cname, " : ", sym, "\n");
        format(out, pref, cname, " = record { ");
        for k in 0..val.list_len {
            if k > 0 { out.append("; "); }
            let eid = pool.expr_ids[val.list_off + k];
            format(out, "l", k, " = ", pool.exprs[eid].int_val);
        }
        out.append(" }\n");
        return true, true;
    }

    usage.need_nat = true;
    usage.need_list = true;
    format(out, "abbrev pub ", pref, cname, " : List ℕ\n");
    format(out, pref, cname, " = [ ");
    for k in 0..val.list_len {
        if k > 0 { out.append(", "); }
        let eid = pool.expr_ids[val.list_off + k];
        format(out, pool.exprs[eid].int_val);
    }
    out.append(" ]\n");
    return true, true;
}

fn append_float_logic_syms(mask: u32, out: u8[>..]&) {
    var first = true;
    if (mask & FL_DOUBLE3) != 0 { if !first { out.append(", "); } out.append("Double3"); first = false; }
    if (mask & FL_FLOAT3) != 0 { if !first { out.append(", "); } out.append("Float3"); first = false; }
    if (mask & FL_F32X8) != 0 { if !first { out.append(", "); } out.append("F32x8"); first = false; }
    if (mask & FL_F32X16) != 0 { if !first { out.append(", "); } out.append("F32x16"); first = false; }
    if (mask & FL_F64X8) != 0 { if !first { out.append(", "); } out.append("F64x8"); first = false; }
}

fn append_vector_logic_syms(mask: u32, out: u8[>..]&) {
    var first = true;
    if (mask & VL_U8X16) != 0 { if !first { out.append(", "); } out.append("U8x16"); first = false; }
    if (mask & VL_U8X64) != 0 { if !first { out.append(", "); } out.append("U8x64"); first = false; }
    if (mask & VL_I16X16) != 0 { if !first { out.append(", "); } out.append("I16x16"); first = false; }
    if (mask & VL_I16X32) != 0 { if !first { out.append(", "); } out.append("I16x32"); first = false; }
    if (mask & VL_U32X16) != 0 { if !first { out.append(", "); } out.append("U32x16"); first = false; }
    if (mask & VL_I32X16) != 0 { if !first { out.append(", "); } out.append("I32x16"); first = false; }
    if (mask & VL_U64X8) != 0 { if !first { out.append(", "); } out.append("U64x8"); first = false; }
}

fn append_types_usage_imports(usage: TypeUsage, out: u8[>..]&) -> bool {
    var any_imp = false;
    if usage.need_nat {
        out.append("from Prim.Native.Nat use ℕ\n");
        any_imp = true;
    }
    if usage.need_int {
        out.append("from RattleIntegers.Integer use ℤ\n");
        any_imp = true;
    }
    if usage.need_float {
        out.append("from RattleIeee.Float use Float\n");
        any_imp = true;
    }
    if usage.need_bool {
        out.append("from std.Bool use Bool\n");
        any_imp = true;
    }
    if usage.need_list {
        out.append("from std.List use List, [], ◌∷◌\n");
        any_imp = true;
    }
    if usage.float_syms != 0 {
        out.append("from GooseLogic.Floats use ");
        append_float_logic_syms(usage.float_syms, out);
        out.push('\n');
        any_imp = true;
    }
    if usage.vector_syms != 0 {
        out.append("from GooseLogic.Vectors use ");
        append_vector_logic_syms(usage.vector_syms, out);
        out.push('\n');
        any_imp = true;
    }
    return any_imp;
}

fn sort_decl_items(items: TypeDeclItem[:]) {
    var i: i64 = 1;
    while i < items.len {
        let key = items[i];
        var j = i - 1;
        while j >= 0 && items[j].line > key.line {
            items[j + 1] = items[j];
            j--;
        }
        items[j + 1] = key;
        i++;
    }
}

// Emit AnTT `types/src/Lib.antt` for all structs, enums, and constant tables.
fn emit_types_module(
    pool: const AstPool&,
    manifest_arena: const u8[:],
    prefixes: const KvPair[:],
    out: u8[>..]&,
    usage: TypeUsage&,
    err: u8[>..]&,
) -> bool {
    out.clear();
    usage = TypeUsage { .. };

    var type_prefixes: TypePrefixEntry[>..] = [];
    if !collect_type_prefixes(pool, manifest_arena, prefixes, type_prefixes, err) {
        return false;
    }
    var aliases: TypeAliasEntry[>..] = [];
    if !collect_type_aliases(pool, aliases, err) {
        return false;
    }

    var body: u8[>..] = [];
    var block_count: i64 = 0;
    var decls: TypeDeclItem[>..] = [];
    var tmp_block: u8[>..] = [];

    for fi in 0..pool.files.len {
        let f = pool.files[fi];
        let pref = file_prefix(sym_str(pool.arena, f.rel_path), manifest_arena, prefixes);
        decls.clear();
        for si in f.structs_off..f.structs_off + f.structs_len {
            if pool.structs[si].tparams_len == 0 {
                decls.push(TypeDeclItem { line: pool.structs[si].line, kind: TD_STRUCT, idx: si });
            }
        }
        for ei in f.enums_off..f.enums_off + f.enums_len {
            decls.push(TypeDeclItem { line: pool.enums[ei].line, kind: TD_ENUM, idx: ei });
        }
        for ci in f.consts_off..f.consts_off + f.consts_len {
            decls.push(TypeDeclItem { line: pool.consts[ci].line, kind: TD_CONST, idx: ci });
        }
        sort_decl_items(decls);

        for di in 0..decls.len {
            let item = decls[di];
            tmp_block.clear();
            var emitted = false;
            if item.kind == TD_CONST {
                let did_emit, ok = emit_const_list(
                    pool, pool.consts[item.idx], pref, aliases, usage, tmp_block, err,
                );
                if !ok { return false; }
                emitted = did_emit;
            } else if item.kind == TD_STRUCT {
                if !emit_struct_decl(
                    pool, pool.structs[item.idx], pref, manifest_arena, type_prefixes, aliases, usage, tmp_block, err,
                ) {
                    return false;
                }
                emitted = true;
            } else {
                if !emit_enum_decl(
                    pool, pool.enums[item.idx], pref, manifest_arena, type_prefixes, aliases, usage, tmp_block, err,
                ) {
                    return false;
                }
                emitted = true;
            }
            if emitted {
                if block_count > 0 { body.push('\n'); }
                body.append(tmp_block);
                block_count++;
            }
        }
    }

    out.append("-- generated by goose-antt types\n");
    if append_types_usage_imports(usage, out) {
        out.push('\n');
    }
    if block_count == 0 {
        out.append("-- no types declared\n");
    } else {
        out.append(body);
    }
    return true;
}
