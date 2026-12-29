// Lowering analysis and pattern helpers for Goose `for` folds, `for`/`par for`
// slice tabulation, and `.chunk()` maps.

import std;
import strbuf;
import ast;
import emit_types;

fn compound_assign_op(op: const u8[:]) -> const u8[:] {
    if op == "+=" { return "+"; }
    if op == "-=" { return "-"; }
    if op == "*=" { return "*"; }
    if op == "/=" { return "/"; }
    if op == "%=" { return "%"; }
    if op == "&=" { return "&"; }
    if op == "|=" { return "|"; }
    if op == "^=" { return "^"; }
    if op == "<<=" { return "<<"; }
    if op == ">>=" { return ">>"; }
    return "";
}

fn stmt_kind_name(kind: i64) -> const u8[:] {
    if kind == ST_LET { return "LetStmt"; }
    if kind == ST_ASSIGN { return "AssignStmt"; }
    if kind == ST_RETURN { return "ReturnStmt"; }
    if kind == ST_SIMD_FOR { return "SimdForStmt"; }
    if kind == ST_FOR { return "ForStmt"; }
    if kind == ST_WHILE { return "WhileStmt"; }
    if kind == ST_CONTROL { return "ControlStmt"; }
    if kind == ST_EXPR { return "ExprStmt"; }
    return "Stmt";
}

fn expr_kind_name(kind: i64) -> const u8[:] {
    if kind == EX_INT { return "IntLit"; }
    if kind == EX_FLOAT { return "FloatLit"; }
    if kind == EX_BOOL { return "BoolLit"; }
    if kind == EX_STR { return "StrLit"; }
    if kind == EX_IDENT { return "Ident"; }
    if kind == EX_UNARY { return "UnaryOp"; }
    if kind == EX_BINARY { return "BinaryOp"; }
    if kind == EX_CAST { return "CastExpr"; }
    if kind == EX_FIELD { return "FieldAccess"; }
    if kind == EX_INDEX { return "IndexExpr"; }
    if kind == EX_SLICE { return "SliceExpr"; }
    if kind == EX_CALL { return "CallExpr"; }
    if kind == EX_STRUCT_LIT { return "StructLit"; }
    if kind == EX_ARRAY_LIT { return "ArrayLit"; }
    if kind == EX_IF { return "IfExpr"; }
    if kind == EX_MATCH { return "MatchExpr"; }
    if kind == EX_BLOCK { return "Block"; }
    return "Expr";
}

fn sym_list_contains(arena: const u8[:], list: const Sym[:], name: const u8[:]) -> bool {
    for i in 0..list.len {
        if sym_eq(arena, list[i], name) { return true; }
    }
    return false;
}

fn sym_list_contains_range(
    arena: const u8[:],
    list: const Sym[:],
    lo: i64,
    hi: i64,
    name: const u8[:],
) -> bool {
    for i in lo..hi {
        if sym_eq(arena, list[i], name) { return true; }
    }
    return false;
}

fn validate_fold_block(
    pool: const AstPool&,
    block_id: i64,
    func: const u8[:],
    err: u8[>..]&,
) -> i64, i64, i64, bool {
    if block_id == NO_ID || block_id < 0 || block_id >= pool.exprs.len {
        err.clear();
        format(err, "in ", func, ": invalid fold block");
        return 0, 0, NO_ID, false;
    }
    let blk = pool.exprs[block_id];
    if blk.c != NO_ID {
        if blk.c < 0 || blk.c >= pool.exprs.len || pool.exprs[blk.c].kind != EX_IF {
            err.clear();
            format(err, "in ", func, ": for loop body cannot have a trailing value expression");
            return 0, 0, NO_ID, false;
        }
    }
    return blk.a, blk.b, blk.c, true;
}

fn record_fold_assign(
    pool: const AstPool&,
    st: StmtNode,
    outer_arena: const u8[:],
    outer_vars: const Sym[:],
    outer_base: i64,
    branch_locals: const Sym[:],
    block_decl_start: i64,
    out: Sym[>..]&,
    func: const u8[:],
    err: u8[>..]&,
) -> bool {
    if st.b == NO_ID || pool.exprs[st.b].kind != EX_IDENT {
        err.clear();
        format(err, "in ", func, ": indexed assignment inside fold loop is not supported");
        return false;
    }
    let tgt = pool.exprs[st.b];
    let vname = sym_str(pool.arena, tgt.sym);
    if sym_list_contains_range(pool.arena, branch_locals, block_decl_start, branch_locals.len, vname) {
        return true;
    }
    if sym_list_contains_range(pool.arena, branch_locals, 0, block_decl_start, vname) {
        err.clear();
        format(err, "in ", func, ": mutating loop-local variable '", vname, "' inside an if branch is not supported");
        return false;
    }
    if !sym_list_contains_range(outer_arena, outer_vars, outer_base, outer_vars.len, vname) {
        err.clear();
        format(err, "in ", func, ": loop assignment to outer-scope variable '", vname, "' is not supported");
        return false;
    }
    if !sym_list_contains(pool.arena, out, vname) {
        out.push(tgt.sym);
    }
    return true;
}

recursive fn collect_mutated_if(
    pool: const AstPool&,
    if_id: i64,
    outer_arena: const u8[:],
    outer_vars: const Sym[:],
    outer_base: i64,
    branch_locals: Sym[>..]&,
    out: Sym[>..]&,
    func: const u8[:],
    err: u8[>..]&,
) -> bool {
    let expr = pool.exprs[if_id];
    if !collect_mutated_block(
        pool, expr.b, outer_arena, outer_vars, outer_base, branch_locals, out, func, err,
    ) {
        return false;
    }
    if expr.c != NO_ID {
        let else_node = pool.exprs[expr.c];
        if else_node.kind == EX_IF {
            return collect_mutated_if(
                pool, expr.c, outer_arena, outer_vars, outer_base, branch_locals, out, func, err,
            );
        }
        if else_node.kind == EX_BLOCK {
            return collect_mutated_block(
                pool, expr.c, outer_arena, outer_vars, outer_base, branch_locals, out, func, err,
            );
        }
    }
    return true;
}

recursive fn collect_mutated_block(
    pool: const AstPool&,
    block_id: i64,
    outer_arena: const u8[:],
    outer_vars: const Sym[:],
    outer_base: i64,
    branch_locals: Sym[>..]&,
    out: Sym[>..]&,
    func: const u8[:],
    err: u8[>..]&,
) -> bool {
    let stmts_off, stmts_len, tail_if, ok = validate_fold_block(pool, block_id, func, err);
    if !ok { return false; }

    let block_decl_start = branch_locals.len;
    for si in stmts_off..stmts_off + stmts_len {
        let st = pool.stmts[pool.stmt_ids[si]];
        if st.kind == ST_LET {
            for ni in st.list_off..st.list_off + st.list_len {
                let ns = pool.syms[ni];
                if !sym_eq(pool.arena, ns, "_") {
                    branch_locals.push(ns);
                }
            }
        } else if st.kind == ST_ASSIGN {
            if !record_fold_assign(
                pool, st, outer_arena, outer_vars, outer_base,
                branch_locals, block_decl_start, out, func, err,
            ) {
                branch_locals.resize(block_decl_start);
                return false;
            }
        } else if st.kind == ST_EXPR && st.a != NO_ID && pool.exprs[st.a].kind == EX_IF {
            if !collect_mutated_if(
                pool, st.a, outer_arena, outer_vars, outer_base, branch_locals, out, func, err,
            ) {
                branch_locals.resize(block_decl_start);
                return false;
            }
        } else {
            branch_locals.resize(block_decl_start);
            err.clear();
            format(err, "in ", func, ": unsupported statement ", stmt_kind_name(st.kind), " inside pure fold loop");
            return false;
        }
    }
    if tail_if != NO_ID {
        if !collect_mutated_if(
            pool, tail_if, outer_arena, outer_vars, outer_base, branch_locals, out, func, err,
        ) {
            branch_locals.resize(block_decl_start);
            return false;
        }
    }
    branch_locals.resize(block_decl_start);
    return true;
}

fn format_mut_tuple(arena: const u8[:], mut_vars: const Sym[:], out: u8[>..]&) {
    if mut_vars.len == 1 {
        out.append(sym_str(arena, mut_vars[0]));
        return;
    }
    out.push('(');
    for i in 0..mut_vars.len {
        if i > 0 { out.append(", "); }
        out.append(sym_str(arena, mut_vars[i]));
    }
    out.push(')');
}

fn resolve_range_tag_pair(
    func: const u8[:],
    start_t: const u8[:],
    end_t: const u8[:],
    err: u8[>..]&,
) -> const u8[:], bool {
    let has_signed = is_signed_type(start_t) || start_t == "neg_int_lit"
        || is_signed_type(end_t) || end_t == "neg_int_lit";
    let has_unsigned = is_unsigned_type(start_t) || is_unsigned_type(end_t);
    if has_signed && has_unsigned {
        err.clear();
        format(err, "in ", func, ": mixed signed and unsigned for-range bounds");
        return "", false;
    }
    if has_unsigned {
        if start_t == "u64" || end_t == "u64" { return "u64", true; }
        if start_t == "u32" || end_t == "u32" { return "u32", true; }
        if start_t == "u16" || end_t == "u16" { return "u16", true; }
        if start_t == "u8" || end_t == "u8" { return "u8", true; }
    }
    if start_t == "i64" || end_t == "i64" { return "i64", true; }
    if start_t == "i32" || end_t == "i32" { return "i32", true; }
    if start_t == "i16" || end_t == "i16" { return "i16", true; }
    if start_t == "i8" || end_t == "i8" { return "i8", true; }
    return "i64", true;
}

// Match `out_var.resize(len_expr)` or `out_var.resize(len_expr, fill_expr)`.
// Returns `(matched, len_expr_id, fill_expr_id)`.
fn match_resize_call(
    pool: const AstPool&,
    stmt_id: i64,
    out_var: const u8[:],
) -> bool, i64, i64 {
    let st = pool.stmts[stmt_id];
    if st.kind != ST_EXPR || st.a == NO_ID { return false, NO_ID, NO_ID; }
    let call = pool.exprs[st.a];
    if call.kind != EX_CALL || call.a == NO_ID { return false, NO_ID, NO_ID; }
    if call.list_len != 1 && call.list_len != 2 { return false, NO_ID, NO_ID; }
    let callee = pool.exprs[call.a];
    if callee.kind != EX_FIELD || callee.a == NO_ID { return false, NO_ID, NO_ID; }
    if !sym_eq(pool.arena, callee.sym, "resize") { return false, NO_ID, NO_ID; }
    let base = pool.exprs[callee.a];
    if base.kind != EX_IDENT || !sym_eq(pool.arena, base.sym, out_var) {
        return false, NO_ID, NO_ID;
    }
    let len_id = pool.expr_ids[call.list_off];
    let fill_id = if call.list_len == 2 { pool.expr_ids[call.list_off + 1] } else { NO_ID };
    return true, len_id, fill_id;
}

fn is_zero_based_for(pool: const AstPool&, loop_stmt: StmtNode) -> bool {
    if loop_stmt.flag2 { return false; }
    if loop_stmt.a == NO_ID { return true; }
    let s = pool.exprs[loop_stmt.a];
    return s.kind == EX_INT && s.int_val == 0;
}

fn is_len_of(pool: const AstPool&, expr_id: i64, var_name: const u8[:]) -> bool {
    if expr_id == NO_ID { return false; }
    let e = pool.exprs[expr_id];
    if e.kind != EX_FIELD || e.a == NO_ID { return false; }
    if !sym_eq(pool.arena, e.sym, "len") { return false; }
    let b = pool.exprs[e.a];
    return b.kind == EX_IDENT && sym_eq(pool.arena, b.sym, var_name);
}

// Validate a tabulate loop body ending in `arr_var[idx_var] = rhs;`.
// Returns `(stmts_off, prefix_len, rhs_expr_id, ok)`.
fn extract_index_assign(
    pool: const AstPool&,
    func: const u8[:],
    arr_var: const u8[:],
    idx_var: const u8[:],
    body_id: i64,
    err: u8[>..]&,
) -> i64, i64, i64, bool {
    let body = pool.exprs[body_id];
    if body.c != NO_ID || body.b <= 0 {
        err.clear();
        format(err, "in ", func, ": loop body must end with '", arr_var, "[", idx_var, "] = expr;'");
        return 0, 0, NO_ID, false;
    }
    let last_id = pool.stmt_ids[body.a + body.b - 1];
    let last = pool.stmts[last_id];
    if last.kind != ST_ASSIGN || !sym_eq(pool.arena, last.sym, "=") {
        err.clear();
        format(err, "in ", func, ": loop body must end with '", arr_var, "[", idx_var, "] = expr;'");
        return 0, 0, NO_ID, false;
    }
    var ok = false;
    if last.b != NO_ID {
        let tgt = pool.exprs[last.b];
        if tgt.kind == EX_INDEX && tgt.a != NO_ID && tgt.b != NO_ID {
            let tb = pool.exprs[tgt.a];
            let ti = pool.exprs[tgt.b];
            ok = tb.kind == EX_IDENT && sym_eq(pool.arena, tb.sym, arr_var)
                && ti.kind == EX_IDENT && sym_eq(pool.arena, ti.sym, idx_var);
        }
    }
    if !ok {
        err.clear();
        format(err, "in ", func, ": loop assignment must target '", arr_var, "[", idx_var, "]'");
        return 0, 0, NO_ID, false;
    }
    return body.a, body.b - 1, last.a, true;
}

recursive fn same_expr(pool: const AstPool&, a_id: i64, b_id: i64) -> bool {
    if a_id == NO_ID || b_id == NO_ID { return a_id == b_id; }
    let a = pool.exprs[a_id];
    let b = pool.exprs[b_id];
    if a.kind != b.kind { return false; }
    if a.kind == EX_IDENT {
        return sym_eq2(pool.arena, a.sym, b.sym);
    }
    if a.kind == EX_INT {
        return a.int_val == b.int_val;
    }
    if a.kind == EX_FIELD {
        return sym_eq2(pool.arena, a.sym, b.sym) && same_expr(pool, a.a, b.a);
    }
    if a.kind == EX_BINARY {
        return sym_eq2(pool.arena, a.sym, b.sym)
            && same_expr(pool, a.a, b.a)
            && same_expr(pool, a.b, b.b);
    }
    return false;
}

// Match `let row = out_var.chunk(outer_var, rows_expr);`.
fn match_chunk_let(
    pool: const AstPool&,
    stmt_id: i64,
    out_var: const u8[:],
    outer_var: const u8[:],
    rows_expr_id: i64,
) -> Sym, bool {
    let st = pool.stmts[stmt_id];
    if st.kind != ST_LET || st.list_len != 1 || st.a == NO_ID {
        return SYM_EMPTY, false;
    }
    let call = pool.exprs[st.a];
    if call.kind != EX_CALL || call.a == NO_ID || call.list_len != 2 {
        return SYM_EMPTY, false;
    }
    let callee = pool.exprs[call.a];
    if callee.kind != EX_FIELD || callee.a == NO_ID {
        return SYM_EMPTY, false;
    }
    if !sym_eq(pool.arena, callee.sym, "chunk") {
        return SYM_EMPTY, false;
    }
    let base = pool.exprs[callee.a];
    if base.kind != EX_IDENT || !sym_eq(pool.arena, base.sym, out_var) {
        return SYM_EMPTY, false;
    }
    let arg0 = pool.exprs[pool.expr_ids[call.list_off]];
    if arg0.kind != EX_IDENT || !sym_eq(pool.arena, arg0.sym, outer_var) {
        return SYM_EMPTY, false;
    }
    let arg1_id = pool.expr_ids[call.list_off + 1];
    if !same_expr(pool, arg1_id, rows_expr_id) {
        return SYM_EMPTY, false;
    }
    return pool.syms[st.list_off], true;
}

fn returns_var(
    pool: const AstPool&,
    out_var: const u8[:],
    stmts_off: i64,
    stmts_len: i64,
    tail: i64,
) -> bool {
    if stmts_len == 0 && tail != NO_ID {
        let t = pool.exprs[tail];
        return t.kind == EX_IDENT && sym_eq(pool.arena, t.sym, out_var);
    }
    if stmts_len == 1 {
        let st = pool.stmts[pool.stmt_ids[stmts_off]];
        if st.kind == ST_RETURN && st.list_len == 1 {
            let val = pool.exprs[pool.expr_ids[st.list_off]];
            return val.kind == EX_IDENT && sym_eq(pool.arena, val.sym, out_var);
        }
    }
    return false;
}
