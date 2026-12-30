// Recursive-descent parser for Goose source files.
//
// Populates an arena-allocated `AstPool` and appends a `SourceFile` entry.

import std;
import strbuf;
import lexer;
import ast;

root struct Parser {
    tokens: Token[>..] = [],
    pos: i64 = 0,
    allow_struct: bool = true,
    has_err: bool = false,
    filename: Sym = SYM_EMPTY,
    // Balanced scratch stacks for recursive list construction without live
    // non-fixed locals across recursive calls.
    tmp_type_ids: i64[>..<] = [],
    tmp_expr_ids: i64[>..<] = [],
    tmp_stmt_ids: i64[>..<] = [],
    tmp_syms: Sym[>..<] = [],
    tmp_field_inits: FieldInit[>..<] = [],
    tmp_pat_items: MatchPatItem[>..<] = [],
    tmp_match_arms: MatchArmNode[>..<] = [],
    tmp_fields: FieldDef[>..<] = [],
    tmp_variants: VariantDef[>..<] = [],
    tmp_params: ParamDef[>..<] = [],
    tmp_u8: u8[>..<] = [],
}

// ---- Character / operator / keyword helpers

fn is_fn_modifier(w: const u8[:]) -> bool {
    if w == "inline" || w == "checkfree" || w == "simd" || w == "recursive" || w == "pure" {
        return true;
    }
    if w == "extern" || w == "export" || w == "trusted" || w == "deprecated" || w == "coro" {
        return true;
    }
    return false;
}

fn is_assign_op(op: const u8[:]) -> bool {
    if op == "=" || op == "+=" || op == "-=" || op == "*=" || op == "/=" || op == "%=" {
        return true;
    }
    if op == "&=" || op == "|=" || op == "^=" || op == "<<=" || op == ">>=" {
        return true;
    }
    return false;
}

fn bin_precedence(op: const u8[:]) -> i64 {
    if op == "||" { return 1; }
    if op == "&&" { return 2; }
    if op == "==" || op == "!=" { return 3; }
    if op == "<" || op == "<=" || op == ">" || op == ">=" { return 4; }
    if op == "|" { return 5; }
    if op == "^" { return 6; }
    if op == "&" { return 7; }
    if op == "<<" || op == ">>" { return 8; }
    if op == "+" || op == "-" { return 9; }
    if op == "*" || op == "/" || op == "%" { return 10; }
    return 0;
}

fn parse_int_literal(raw: const u8[:]) -> i64 {
    var acc: u64 = 0;
    var base: u64 = 10;
    var i: i64 = 0;
    if raw.len >= 2 && raw[0] == '0' {
        if raw[1] == 'x' || raw[1] == 'X' {
            base = 16;
            i = 2;
        } else if raw[1] == 'b' || raw[1] == 'B' {
            base = 2;
            i = 2;
        }
    }
    while i < raw.len {
        let ch = raw[i];
        i += 1;
        if ch == '_' { continue; }
        var d: u64 = 0;
        if ch >= '0' && ch <= '9' {
            d = ch - '0';
        } else if ch >= 'a' && ch <= 'f' {
            d = ch - 'a' + 10;
        } else if ch >= 'A' && ch <= 'F' {
            d = ch - 'A' + 10;
        }
        acc = acc * base + d;
    }
    return acc as! i64;
}

fn push_bytes(buf: u8[>..<]&, s: const u8[:]) {
    for i in 0..s.len {
        buf.push(s[i]);
    }
}

fn join_sym2(p: Parser&, pool: AstPool&, a: Sym, sep: const u8[:], b: Sym) -> Sym {
    let mark = p.tmp_u8.len;
    push_bytes(p.tmp_u8, sym_str(pool.arena, a));
    push_bytes(p.tmp_u8, sep);
    push_bytes(p.tmp_u8, sym_str(pool.arena, b));
    let out = sym_add(pool.arena, p.tmp_u8[mark..p.tmp_u8.len]);
    p.tmp_u8.resize(mark);
    return out;
}

// ---- Token cursor & error reporting

fn tok_kind_name(kind: i64) -> const u8[:] {
    if kind == TK_IDENT { return "IDENT"; }
    if kind == TK_KW { return "KW"; }
    if kind == TK_INT { return "INT"; }
    if kind == TK_FLOAT { return "FLOAT"; }
    if kind == TK_STR { return "STR"; }
    if kind == TK_OP { return "OP"; }
    return "EOF";
}

fn set_error(p: Parser&, pool: AstPool&, err: u8[>..]&, line: i64, msg: const u8[:]) {
    if p.has_err { return; }
    p.has_err = true;
    let fname = sym_str(pool.arena, p.filename);
    if fname.len > 0 {
        format(err, fname, ":", line, ": ", msg);
    } else {
        format(err, "line ", line, ": ", msg);
    }
}

fn set_error_found(
    p: Parser&,
    pool: AstPool&,
    err: u8[>..]&,
    line: i64,
    prefix: const u8[:],
    tok: Token,
    suffix: const u8[:],
) {
    if p.has_err { return; }
    p.has_err = true;
    let fname = sym_str(pool.arena, p.filename);
    let found = if tok.text.len > 0 { sym_str(pool.arena, tok.text) } else { tok_kind_name(tok.kind) };
    if fname.len > 0 {
        format(err, fname, ":", line, ": ", prefix, "'", found, "'", suffix);
    } else {
        format(err, "line ", line, ": ", prefix, "'", found, "'", suffix);
    }
}

fn cur(p: Parser&, offset: i64) -> Token {
    let idx = p.pos + offset;
    if idx < p.tokens.len {
        return p.tokens[idx];
    }
    return p.tokens[p.tokens.len - 1];
}

fn advance(p: Parser&) -> Token {
    let tok = cur(p, 0);
    if p.pos + 1 < p.tokens.len {
        p.pos += 1;
    }
    return tok;
}

fn at_kw(p: Parser&, pool: AstPool&, word: const u8[:], offset: i64) -> bool {
    let t = cur(p, offset);
    return t.kind == TK_KW && sym_eq(pool.arena, t.text, word);
}

fn at_op(p: Parser&, pool: AstPool&, op: const u8[:], offset: i64) -> bool {
    let t = cur(p, offset);
    return t.kind == TK_OP && sym_eq(pool.arena, t.text, op);
}

fn eat_kw(p: Parser&, pool: AstPool&, word: const u8[:]) -> bool {
    if at_kw(p, pool, word, 0) {
        advance(p);
        return true;
    }
    return false;
}

fn eat_op(p: Parser&, pool: AstPool&, op: const u8[:]) -> bool {
    if at_op(p, pool, op, 0) {
        advance(p);
        return true;
    }
    return false;
}

fn expect_op(p: Parser&, pool: AstPool&, err: u8[>..]&, op: const u8[:]) -> Token {
    let tok = cur(p, 0);
    if tok.kind == TK_OP && sym_eq(pool.arena, tok.text, op) {
        return advance(p);
    }
    if !p.has_err {
        let mark = p.tmp_u8.len;
        push_bytes(p.tmp_u8, "expected '");
        push_bytes(p.tmp_u8, op);
        push_bytes(p.tmp_u8, "', found ");
        set_error_found(p, pool, err, tok.line, p.tmp_u8[mark..p.tmp_u8.len], tok, "");
        p.tmp_u8.resize(mark);
    }
    return tok;
}

fn expect_kw(p: Parser&, pool: AstPool&, err: u8[>..]&, word: const u8[:]) -> Token {
    let tok = cur(p, 0);
    if tok.kind == TK_KW && sym_eq(pool.arena, tok.text, word) {
        return advance(p);
    }
    if !p.has_err {
        let mark = p.tmp_u8.len;
        push_bytes(p.tmp_u8, "expected keyword '");
        push_bytes(p.tmp_u8, word);
        push_bytes(p.tmp_u8, "', found ");
        set_error_found(p, pool, err, tok.line, p.tmp_u8[mark..p.tmp_u8.len], tok, "");
        p.tmp_u8.resize(mark);
    }
    return tok;
}

fn expect_ident(p: Parser&, pool: AstPool&, err: u8[>..]&) -> Token {
    let tok = cur(p, 0);
    if tok.kind == TK_IDENT {
        return advance(p);
    }
    set_error_found(p, pool, err, tok.line, "expected identifier, found ", tok, "");
    return tok;
}

fn expect_name(p: Parser&, pool: AstPool&, err: u8[>..]&) -> Token {
    let tok = cur(p, 0);
    if tok.kind == TK_IDENT || tok.kind == TK_KW {
        return advance(p);
    }
    set_error_found(p, pool, err, tok.line, "expected name, found ", tok, "");
    return tok;
}

fn expect_gt(p: Parser&, pool: AstPool&, err: u8[>..]&) {
    if eat_op(p, pool, ">") {
        return;
    }
    if at_op(p, pool, ">>", 0) {
        let tok = cur(p, 0);
        p.tokens[p.pos] = Token { kind: TK_OP, text: sym_add(pool.arena, ">"), line: tok.line };
        return;
    }
    let tok = cur(p, 0);
    set_error_found(p, pool, err, tok.line, "expected '>', found ", tok, "");
}

// ---- AST node constructors

fn make_expr(kind: i64, line: i64) -> ExprNode {
    return ExprNode {
        kind: kind,
        line: line,
        sym: SYM_EMPTY,
        int_val: 0,
        a: NO_ID,
        b: NO_ID,
        c: NO_ID,
        list_off: 0,
        list_len: 0,
        flag: false,
    };
}

fn make_stmt(kind: i64, line: i64) -> StmtNode {
    return StmtNode {
        kind: kind,
        line: line,
        sym: SYM_EMPTY,
        ty: NO_ID,
        a: NO_ID,
        b: NO_ID,
        c: NO_ID,
        list_off: 0,
        list_len: 0,
        flag1: false,
        flag2: false,
    };
}

// ---- Type expressions

fn parse_type_suffixes(
    p: Parser&,
    pool: AstPool&,
    err: u8[>..]&,
    base: i64,
    is_const: bool,
) -> i64 {
    var ty = base;
    while eat_op(p, pool, "[") && !p.has_err {
        if eat_op(p, pool, ":") {
            expect_op(p, pool, err, "]");
            ty = ast_add_type(pool, TypeNode {
                kind: TY_SLICE,
                name: SYM_EMPTY,
                inner: ty,
                length: 0,
                args_off: 0,
                args_len: 0,
                is_const: is_const,
                is_distinct: false,
            });
        } else if eat_op(p, pool, ">..") {
            expect_op(p, pool, err, "]");
            ty = ast_add_type(pool, TypeNode {
                kind: TY_DYN_ARR,
                name: SYM_EMPTY,
                inner: ty,
                length: 0,
                args_off: 0,
                args_len: 0,
                is_const: false,
                is_distinct: false,
            });
        } else {
            let num_tok = cur(p, 0);
            if num_tok.kind != TK_INT {
                set_error(p, pool, err, num_tok.line, "expected array length, ':', or '>..'");
                return NO_ID;
            }
            advance(p);
            expect_op(p, pool, err, "]");
            let length = parse_int_literal(sym_str(pool.arena, num_tok.text));
            ty = ast_add_type(pool, TypeNode {
                kind: TY_FIXED_ARR,
                name: SYM_EMPTY,
                inner: ty,
                length: length,
                args_off: 0,
                args_len: 0,
                is_const: false,
                is_distinct: false,
            });
        }
    }
    return ty;
}

recursive fn parse_type(p: Parser&, pool: AstPool&, err: u8[>..]&) -> i64 {
    if p.has_err { return NO_ID; }
    var is_distinct = false;
    var is_const = false;
    while at_kw(p, pool, "distinct", 0) || at_kw(p, pool, "const", 0) {
        if eat_kw(p, pool, "distinct") {
            is_distinct = true;
        } else if eat_kw(p, pool, "const") {
            is_const = true;
        }
    }
    var name = expect_ident(p, pool, err).text;
    while eat_op(p, pool, "::") && !p.has_err {
        let seg = expect_name(p, pool, err).text;
        name = join_sym2(p, pool, name, "::", seg);
    }
    var args_off: i64 = 0;
    var args_len: i64 = 0;
    if eat_op(p, pool, "<") {
        let mark = p.tmp_type_ids.len;
        while !(at_op(p, pool, ">", 0) || at_op(p, pool, ">>", 0)) && !p.has_err {
            let arg = parse_type(p, pool, err);
            p.tmp_type_ids.push(arg);
            if !eat_op(p, pool, ",") { break; }
        }
        expect_gt(p, pool, err);
        args_off = pool.type_ids.len;
        args_len = p.tmp_type_ids.len - mark;
        for i in mark..p.tmp_type_ids.len {
            pool.type_ids.push(p.tmp_type_ids[i]);
        }
        p.tmp_type_ids.resize(mark);
    }
    if p.has_err { return NO_ID; }
    var ty = ast_add_type(pool, TypeNode {
        kind: TY_NAMED,
        name: name,
        inner: NO_ID,
        length: 0,
        args_off: args_off,
        args_len: args_len,
        is_const: false,
        is_distinct: false,
    });
    ty = parse_type_suffixes(p, pool, err, ty, is_const);
    if eat_op(p, pool, "&") {
        ty = ast_add_type(pool, TypeNode {
            kind: TY_REF,
            name: SYM_EMPTY,
            inner: ty,
            length: 0,
            args_off: 0,
            args_len: 0,
            is_const: is_const,
            is_distinct: is_distinct,
        });
    }
    return ty;
}

// ---- Expressions (mutually recursive with blocks and statements)

recursive fn parse_expr_no_struct(p: Parser&, pool: AstPool&, err: u8[>..]&) -> i64 {
    let prev = p.allow_struct;
    p.allow_struct = false;
    let res = parse_expr(p, pool, err);
    p.allow_struct = prev;
    return res;
}

recursive fn parse_expr(p: Parser&, pool: AstPool&, err: u8[>..]&) -> i64 {
    return parse_binary(p, pool, err, 1);
}

recursive fn parse_binary(p: Parser&, pool: AstPool&, err: u8[>..]&, min_prec: i64) -> i64 {
    var lhs = parse_cast(p, pool, err);
    while !p.has_err && cur(p, 0).kind == TK_OP {
        let tok = cur(p, 0);
        let prec = bin_precedence(sym_str(pool.arena, tok.text));
        if prec == 0 || prec < min_prec {
            break;
        }
        advance(p);
        let rhs = parse_binary(p, pool, err, prec + 1);
        var node = make_expr(EX_BINARY, tok.line);
        node.sym = tok.text;
        node.a = lhs;
        node.b = rhs;
        lhs = ast_add_expr(pool, node);
    }
    return lhs;
}

recursive fn parse_cast(p: Parser&, pool: AstPool&, err: u8[>..]&) -> i64 {
    var expr = parse_unary(p, pool, err);
    while !p.has_err && (at_kw(p, pool, "as", 0) || at_kw(p, pool, "as!", 0)) {
        let tok = advance(p);
        let target = parse_type(p, pool, err);
        var node = make_expr(EX_CAST, tok.line);
        node.a = expr;
        node.b = target;
        node.flag = sym_eq(pool.arena, tok.text, "as!");
        expr = ast_add_expr(pool, node);
    }
    return expr;
}

recursive fn parse_unary(p: Parser&, pool: AstPool&, err: u8[>..]&) -> i64 {
    if p.has_err { return NO_ID; }
    let tok = cur(p, 0);
    if tok.kind == TK_OP && (
        sym_eq(pool.arena, tok.text, "-")
        || sym_eq(pool.arena, tok.text, "!")
        || sym_eq(pool.arena, tok.text, "~")
    ) {
        advance(p);
        let operand = parse_unary(p, pool, err);
        var node = make_expr(EX_UNARY, tok.line);
        node.sym = tok.text;
        node.a = operand;
        return ast_add_expr(pool, node);
    }
    return parse_postfix(p, pool, err);
}

recursive fn parse_arg_list(p: Parser&, pool: AstPool&, err: u8[>..]&) -> i64, i64 {
    let mark = p.tmp_expr_ids.len;
    let prev = p.allow_struct;
    p.allow_struct = true;
    while !at_op(p, pool, ")", 0) && !p.has_err {
        let arg = parse_expr(p, pool, err);
        p.tmp_expr_ids.push(arg);
        if !eat_op(p, pool, ",") { break; }
    }
    expect_op(p, pool, err, ")");
    p.allow_struct = prev;
    let off = pool.expr_ids.len;
    let count = p.tmp_expr_ids.len - mark;
    for i in mark..p.tmp_expr_ids.len {
        pool.expr_ids.push(p.tmp_expr_ids[i]);
    }
    p.tmp_expr_ids.resize(mark);
    return off, count;
}

recursive fn parse_index_or_slice(p: Parser&, pool: AstPool&, err: u8[>..]&, base: i64) -> i64 {
    let line = cur(p, 0).line;
    let prev = p.allow_struct;
    p.allow_struct = true;
    var res = NO_ID;
    if eat_op(p, pool, "..") {
        let end_expr = if at_op(p, pool, "]", 0) { NO_ID } else { parse_expr(p, pool, err) };
        expect_op(p, pool, err, "]");
        var node = make_expr(EX_SLICE, line);
        node.a = base;
        node.b = NO_ID;
        node.c = end_expr;
        res = ast_add_expr(pool, node);
    } else {
        let first = parse_expr(p, pool, err);
        if eat_op(p, pool, "..") {
            let end_expr = if at_op(p, pool, "]", 0) { NO_ID } else { parse_expr(p, pool, err) };
            expect_op(p, pool, err, "]");
            var node = make_expr(EX_SLICE, line);
            node.a = base;
            node.b = first;
            node.c = end_expr;
            res = ast_add_expr(pool, node);
        } else {
            expect_op(p, pool, err, "]");
            var node = make_expr(EX_INDEX, line);
            node.a = base;
            node.b = first;
            res = ast_add_expr(pool, node);
        }
    }
    p.allow_struct = prev;
    return res;
}

recursive fn parse_struct_lit(
    p: Parser&,
    pool: AstPool&,
    err: u8[>..]&,
    type_name: Sym,
    line: i64,
) -> i64 {
    expect_op(p, pool, err, "{");
    let mark = p.tmp_field_inits.len;
    var has_rest = false;
    let prev = p.allow_struct;
    p.allow_struct = true;
    while !at_op(p, pool, "}", 0) && !p.has_err {
        if eat_op(p, pool, "..") {
            has_rest = true;
            eat_op(p, pool, ",");
            break;
        }
        let t0 = cur(p, 0);
        if (t0.kind == TK_IDENT || t0.kind == TK_KW) && at_op(p, pool, ":", 1) {
            let fname = advance(p).text;
            expect_op(p, pool, err, ":");
            let val = parse_expr(p, pool, err);
            p.tmp_field_inits.push(FieldInit { name: fname, expr: val });
        } else {
            let val = parse_expr(p, pool, err);
            p.tmp_field_inits.push(FieldInit { name: SYM_EMPTY, expr: val });
        }
        if !eat_op(p, pool, ",") { break; }
    }
    expect_op(p, pool, err, "}");
    p.allow_struct = prev;
    let off = pool.field_inits.len;
    let count = p.tmp_field_inits.len - mark;
    for i in mark..p.tmp_field_inits.len {
        pool.field_inits.push(p.tmp_field_inits[i]);
    }
    p.tmp_field_inits.resize(mark);
    var node = make_expr(EX_STRUCT_LIT, line);
    node.sym = type_name;
    node.list_off = off;
    node.list_len = count;
    node.flag = has_rest;
    return ast_add_expr(pool, node);
}

recursive fn parse_postfix(p: Parser&, pool: AstPool&, err: u8[>..]&) -> i64 {
    var expr = parse_primary(p, pool, err);
    while !p.has_err {
        if eat_op(p, pool, "(") {
            let args_off, args_len = parse_arg_list(p, pool, err);
            var node = make_expr(EX_CALL, cur(p, 0).line);
            node.a = expr;
            node.list_off = args_off;
            node.list_len = args_len;
            expr = ast_add_expr(pool, node);
        } else if eat_op(p, pool, ".") {
            let fname = expect_name(p, pool, err);
            let base_expr = expr;
            var node = make_expr(EX_FIELD, fname.line);
            node.a = base_expr;
            node.sym = fname.text;
            expr = ast_add_expr(pool, node);
            if p.allow_struct && at_op(p, pool, "{", 0) && base_expr != NO_ID && pool.exprs[base_expr].kind == EX_IDENT {
                let qual = join_sym2(p, pool, pool.exprs[base_expr].sym, ".", fname.text);
                expr = parse_struct_lit(p, pool, err, qual, fname.line);
            }
        } else if eat_op(p, pool, "[") {
            expr = parse_index_or_slice(p, pool, err, expr);
        } else {
            break;
        }
    }
    return expr;
}

recursive fn parse_paren_expr(p: Parser&, pool: AstPool&, err: u8[>..]&) -> i64 {
    let prev = p.allow_struct;
    p.allow_struct = true;
    let inner = parse_expr(p, pool, err);
    expect_op(p, pool, err, ")");
    p.allow_struct = prev;
    return inner;
}

recursive fn parse_ident_or_struct_lit(p: Parser&, pool: AstPool&, err: u8[>..]&) -> i64 {
    let tok = advance(p);
    var name = tok.text;
    while eat_op(p, pool, "::") && !p.has_err {
        let seg = expect_name(p, pool, err).text;
        name = join_sym2(p, pool, name, "::", seg);
    }
    if p.allow_struct && at_op(p, pool, "{", 0) {
        return parse_struct_lit(p, pool, err, name, tok.line);
    }
    var node = make_expr(EX_IDENT, tok.line);
    node.sym = name;
    return ast_add_expr(pool, node);
}

recursive fn parse_array_lit(p: Parser&, pool: AstPool&, err: u8[>..]&) -> i64 {
    let line = expect_op(p, pool, err, "[").line;
    let prev = p.allow_struct;
    p.allow_struct = true;
    if eat_op(p, pool, "]") {
        p.allow_struct = prev;
        return ast_add_expr(pool, make_expr(EX_ARRAY_LIT, line));
    }
    let first = parse_expr(p, pool, err);
    if eat_op(p, pool, ";") {
        let count_expr = parse_expr(p, pool, err);
        expect_op(p, pool, err, "]");
        p.allow_struct = prev;
        let off = pool.expr_ids.len;
        pool.expr_ids.push(first);
        var node = make_expr(EX_ARRAY_LIT, line);
        node.list_off = off;
        node.list_len = 1;
        node.c = count_expr;
        return ast_add_expr(pool, node);
    }
    let mark = p.tmp_expr_ids.len;
    p.tmp_expr_ids.push(first);
    while eat_op(p, pool, ",") && !p.has_err {
        if at_op(p, pool, "]", 0) { break; }
        let elem = parse_expr(p, pool, err);
        p.tmp_expr_ids.push(elem);
    }
    expect_op(p, pool, err, "]");
    p.allow_struct = prev;
    let off = pool.expr_ids.len;
    let count = p.tmp_expr_ids.len - mark;
    for i in mark..p.tmp_expr_ids.len {
        pool.expr_ids.push(p.tmp_expr_ids[i]);
    }
    p.tmp_expr_ids.resize(mark);
    var node = make_expr(EX_ARRAY_LIT, line);
    node.list_off = off;
    node.list_len = count;
    return ast_add_expr(pool, node);
}

recursive fn parse_if_expr(p: Parser&, pool: AstPool&, err: u8[>..]&) -> i64 {
    let line = expect_kw(p, pool, err, "if").line;
    let cond = parse_expr_no_struct(p, pool, err);
    let then_block = parse_block(p, pool, err);
    var else_branch = NO_ID;
    if eat_kw(p, pool, "else") {
        else_branch = if at_kw(p, pool, "if", 0) {
            parse_if_expr(p, pool, err)
        } else {
            parse_block(p, pool, err)
        };
    }
    var node = make_expr(EX_IF, line);
    node.a = cond;
    node.b = then_block;
    node.c = else_branch;
    return ast_add_expr(pool, node);
}

fn parse_match_int(p: Parser&, pool: AstPool&, err: u8[>..]&) -> i64 {
    let neg = eat_op(p, pool, "-");
    let tok = cur(p, 0);
    if tok.kind != TK_INT {
        set_error_found(p, pool, err, tok.line, "expected integer literal in match pattern, found ", tok, "");
        return 0;
    }
    advance(p);
    let val = parse_int_literal(sym_str(pool.arena, tok.text));
    return if neg { -val } else { val };
}

fn parse_match_item(p: Parser&, pool: AstPool&, err: u8[>..]&) -> MatchPatItem {
    if cur(p, 0).kind == TK_INT || at_op(p, pool, "-", 0) {
        let lo = parse_match_int(p, pool, err);
        var has_hi = false;
        var hi: i64 = 0;
        if eat_op(p, pool, "..") {
            has_hi = true;
            hi = parse_match_int(p, pool, err);
        }
        return MatchPatItem {
            variant: SYM_EMPTY,
            has_lo: true,
            lo: lo,
            has_hi: has_hi,
            hi: hi,
        };
    }
    var variant = expect_name(p, pool, err).text;
    while (eat_op(p, pool, "::") || eat_op(p, pool, ".")) && !p.has_err {
        let seg = expect_name(p, pool, err).text;
        variant = join_sym2(p, pool, variant, "::", seg);
    }
    return MatchPatItem {
        variant: variant,
        has_lo: false,
        lo: 0,
        has_hi: false,
        hi: 0,
    };
}

recursive fn parse_match_expr(p: Parser&, pool: AstPool&, err: u8[>..]&) -> i64 {
    let line = expect_kw(p, pool, err, "match").line;
    let scrutinee = parse_expr_no_struct(p, pool, err);
    expect_op(p, pool, err, "{");
    let arms_mark = p.tmp_match_arms.len;
    while !at_op(p, pool, "}", 0) && !p.has_err {
        let arm_line = cur(p, 0).line;
        let items_mark = p.tmp_pat_items.len;
        p.tmp_pat_items.push(parse_match_item(p, pool, err));
        while eat_op(p, pool, ",") && !p.has_err {
            p.tmp_pat_items.push(parse_match_item(p, pool, err));
        }
        let items_off = pool.pat_items.len;
        let items_len = p.tmp_pat_items.len - items_mark;
        for i in items_mark..p.tmp_pat_items.len {
            pool.pat_items.push(p.tmp_pat_items[i]);
        }
        p.tmp_pat_items.resize(items_mark);

        var binding = SYM_EMPTY;
        if items_len == 1 {
            let v = pool.pat_items[items_off].variant;
            if !sym_is_empty(v) && !sym_eq(pool.arena, v, "_") {
                if eat_op(p, pool, "&") || cur(p, 0).kind == TK_IDENT {
                    binding = expect_name(p, pool, err).text;
                }
            }
        }
        expect_op(p, pool, err, "=>");
        let body = parse_expr(p, pool, err);
        p.tmp_match_arms.push(MatchArmNode {
            items_off: items_off,
            items_len: items_len,
            binding: binding,
            body: body,
            line: arm_line,
        });
        eat_op(p, pool, ",");
    }
    expect_op(p, pool, err, "}");
    let arms_off = pool.match_arms.len;
    let arms_len = p.tmp_match_arms.len - arms_mark;
    for i in arms_mark..p.tmp_match_arms.len {
        pool.match_arms.push(p.tmp_match_arms[i]);
    }
    p.tmp_match_arms.resize(arms_mark);
    var node = make_expr(EX_MATCH, line);
    node.a = scrutinee;
    node.list_off = arms_off;
    node.list_len = arms_len;
    return ast_add_expr(pool, node);
}

recursive fn parse_primary(p: Parser&, pool: AstPool&, err: u8[>..]&) -> i64 {
    if p.has_err { return NO_ID; }
    let tok = cur(p, 0);
    if tok.kind == TK_INT {
        advance(p);
        var node = make_expr(EX_INT, tok.line);
        node.sym = tok.text;
        node.int_val = parse_int_literal(sym_str(pool.arena, tok.text));
        return ast_add_expr(pool, node);
    }
    if tok.kind == TK_FLOAT {
        advance(p);
        var node = make_expr(EX_FLOAT, tok.line);
        node.sym = tok.text;
        return ast_add_expr(pool, node);
    }
    if tok.kind == TK_STR {
        advance(p);
        var node = make_expr(EX_STR, tok.line);
        node.sym = tok.text;
        return ast_add_expr(pool, node);
    }
    if eat_kw(p, pool, "true") {
        var node = make_expr(EX_BOOL, tok.line);
        node.int_val = 1;
        return ast_add_expr(pool, node);
    }
    if eat_kw(p, pool, "false") {
        var node = make_expr(EX_BOOL, tok.line);
        node.int_val = 0;
        return ast_add_expr(pool, node);
    }
    if at_kw(p, pool, "if", 0) {
        return parse_if_expr(p, pool, err);
    }
    if at_kw(p, pool, "match", 0) {
        return parse_match_expr(p, pool, err);
    }
    if eat_op(p, pool, "(") {
        return parse_paren_expr(p, pool, err);
    }
    if at_op(p, pool, "[", 0) {
        return parse_array_lit(p, pool, err);
    }
    if at_op(p, pool, "{", 0) {
        return parse_block(p, pool, err);
    }
    if tok.kind == TK_IDENT {
        return parse_ident_or_struct_lit(p, pool, err);
    }
    set_error_found(p, pool, err, tok.line, "unexpected token ", tok, " in expression");
    return NO_ID;
}

// ---- Blocks and statements

recursive fn parse_let_stmt(p: Parser&, pool: AstPool&, err: u8[>..]&) -> i64 {
    let kw = advance(p);
    let mark = p.tmp_syms.len;
    p.tmp_syms.push(expect_name(p, pool, err).text);
    while eat_op(p, pool, ",") && !p.has_err {
        p.tmp_syms.push(expect_name(p, pool, err).text);
    }
    let names_off = pool.syms.len;
    let names_len = p.tmp_syms.len - mark;
    for i in mark..p.tmp_syms.len {
        pool.syms.push(p.tmp_syms[i]);
    }
    p.tmp_syms.resize(mark);

    let ty = if eat_op(p, pool, ":") { parse_type(p, pool, err) } else { NO_ID };
    expect_op(p, pool, err, "=");
    let val = parse_expr(p, pool, err);
    expect_op(p, pool, err, ";");
    var node = make_stmt(ST_LET, kw.line);
    node.ty = ty;
    node.a = val;
    node.list_off = names_off;
    node.list_len = names_len;
    node.flag1 = sym_eq(pool.arena, kw.text, "var");
    return ast_add_stmt(pool, node);
}

recursive fn parse_return_stmt(p: Parser&, pool: AstPool&, err: u8[>..]&) -> i64 {
    let line = expect_kw(p, pool, err, "return").line;
    if eat_op(p, pool, ";") {
        return ast_add_stmt(pool, make_stmt(ST_RETURN, line));
    }
    let mark = p.tmp_expr_ids.len;
    p.tmp_expr_ids.push(parse_expr(p, pool, err));
    while eat_op(p, pool, ",") && !p.has_err {
        p.tmp_expr_ids.push(parse_expr(p, pool, err));
    }
    expect_op(p, pool, err, ";");
    let off = pool.expr_ids.len;
    let count = p.tmp_expr_ids.len - mark;
    for i in mark..p.tmp_expr_ids.len {
        pool.expr_ids.push(p.tmp_expr_ids[i]);
    }
    p.tmp_expr_ids.resize(mark);
    var node = make_stmt(ST_RETURN, line);
    node.list_off = off;
    node.list_len = count;
    return ast_add_stmt(pool, node);
}

recursive fn parse_for_stmt(p: Parser&, pool: AstPool&, err: u8[>..]&) -> i64 {
    let line = cur(p, 0).line;
    let is_par = eat_kw(p, pool, "par");
    let is_simd = eat_kw(p, pool, "simd");
    expect_kw(p, pool, err, "for");
    let var_name = expect_name(p, pool, err).text;
    if eat_op(p, pool, ":") {
        parse_type(p, pool, err);
    }
    while eat_op(p, pool, ",") && !p.has_err {
        expect_name(p, pool, err);
        if eat_op(p, pool, ":") {
            parse_type(p, pool, err);
        }
    }
    expect_kw(p, pool, err, "in");
    let first = parse_expr_no_struct(p, pool, err);
    var start_expr = NO_ID;
    var end_expr = first;
    var inclusive = false;
    if eat_op(p, pool, "..") {
        start_expr = first;
        end_expr = parse_expr_no_struct(p, pool, err);
    } else if eat_op(p, pool, "..=") {
        start_expr = first;
        end_expr = parse_expr_no_struct(p, pool, err);
        inclusive = true;
    }
    let body = parse_block(p, pool, err);
    if is_simd {
        var node = make_stmt(ST_SIMD_FOR, line);
        node.sym = var_name;
        node.a = end_expr;
        node.b = body;
        node.c = start_expr;
        node.flag1 = is_par;
        node.flag2 = inclusive;
        return ast_add_stmt(pool, node);
    }
    var node = make_stmt(ST_FOR, line);
    node.sym = var_name;
    node.a = start_expr;
    node.b = end_expr;
    node.c = body;
    node.flag1 = is_par;
    node.flag2 = inclusive;
    return ast_add_stmt(pool, node);
}

recursive fn parse_guard_stmt(p: Parser&, pool: AstPool&, err: u8[>..]&) -> i64 {
    let line = expect_kw(p, pool, err, "guard").line;
    let cond = parse_expr_no_struct(p, pool, err);
    expect_kw(p, pool, err, "else");
    let else_block = parse_block(p, pool, err);
    var neg = make_expr(EX_UNARY, line);
    neg.sym = sym_add(pool.arena, "!");
    neg.a = cond;
    let neg_id = ast_add_expr(pool, neg);
    var if_node = make_expr(EX_IF, line);
    if_node.a = neg_id;
    if_node.b = else_block;
    let if_id = ast_add_expr(pool, if_node);
    var st = make_stmt(ST_EXPR, line);
    st.a = if_id;
    return ast_add_stmt(pool, st);
}

recursive fn parse_while_stmt(p: Parser&, pool: AstPool&, err: u8[>..]&) -> i64 {
    if at_kw(p, pool, "loop", 0) {
        let line = advance(p).line;
        let body = parse_block(p, pool, err);
        var node = make_stmt(ST_WHILE, line);
        node.a = NO_ID;
        node.b = body;
        return ast_add_stmt(pool, node);
    }
    let line = expect_kw(p, pool, err, "while").line;
    let cond = parse_expr_no_struct(p, pool, err);
    let body = parse_block(p, pool, err);
    var node = make_stmt(ST_WHILE, line);
    node.a = cond;
    node.b = body;
    return ast_add_stmt(pool, node);
}

recursive fn parse_kw_stmt(p: Parser&, pool: AstPool&, err: u8[>..]&) -> i64 {
    let tok = cur(p, 0);
    if tok.kind != TK_KW {
        return NO_ID;
    }
    if sym_eq(pool.arena, tok.text, "let")
        || sym_eq(pool.arena, tok.text, "var")
        || sym_eq(pool.arena, tok.text, "const")
    {
        return parse_let_stmt(p, pool, err);
    }
    if sym_eq(pool.arena, tok.text, "return") {
        return parse_return_stmt(p, pool, err);
    }
    if sym_eq(pool.arena, tok.text, "break") || sym_eq(pool.arena, tok.text, "continue") {
        advance(p);
        expect_op(p, pool, err, ";");
        var node = make_stmt(ST_CONTROL, tok.line);
        node.sym = tok.text;
        return ast_add_stmt(pool, node);
    }
    if sym_eq(pool.arena, tok.text, "par")
        || sym_eq(pool.arena, tok.text, "simd")
        || sym_eq(pool.arena, tok.text, "for")
    {
        return parse_for_stmt(p, pool, err);
    }
    if sym_eq(pool.arena, tok.text, "guard") {
        return parse_guard_stmt(p, pool, err);
    }
    if sym_eq(pool.arena, tok.text, "while") || sym_eq(pool.arena, tok.text, "loop") {
        return parse_while_stmt(p, pool, err);
    }
    return NO_ID;
}

recursive fn parse_stmt_or_tail(p: Parser&, pool: AstPool&, err: u8[>..]&) -> i64, i64 {
    let kw_stmt = parse_kw_stmt(p, pool, err);
    if kw_stmt != NO_ID || p.has_err {
        return kw_stmt, NO_ID;
    }
    if at_op(p, pool, "{", 0) {
        let blk = parse_block(p, pool, err);
        if at_op(p, pool, "}", 0) {
            return NO_ID, blk;
        }
        let line = if blk != NO_ID { pool.exprs[blk].line } else { cur(p, 0).line };
        var st = make_stmt(ST_EXPR, line);
        st.a = blk;
        return ast_add_stmt(pool, st), NO_ID;
    }
    let expr_line = cur(p, 0).line;
    let expr = parse_expr(p, pool, err);
    if p.has_err {
        return NO_ID, NO_ID;
    }
    let tok = cur(p, 0);
    if tok.kind == TK_OP && is_assign_op(sym_str(pool.arena, tok.text)) {
        advance(p);
        let rhs = parse_expr(p, pool, err);
        expect_op(p, pool, err, ";");
        var st = make_stmt(ST_ASSIGN, tok.line);
        st.sym = tok.text;
        st.a = rhs;
        st.b = expr;
        return ast_add_stmt(pool, st), NO_ID;
    }
    if eat_op(p, pool, ";") {
        var st = make_stmt(ST_EXPR, expr_line);
        st.a = expr;
        return ast_add_stmt(pool, st), NO_ID;
    }
    if at_op(p, pool, "}", 0) {
        return NO_ID, expr;
    }
    if expr != NO_ID && (pool.exprs[expr].kind == EX_IF || pool.exprs[expr].kind == EX_MATCH) {
        var st = make_stmt(ST_EXPR, pool.exprs[expr].line);
        st.a = expr;
        return ast_add_stmt(pool, st), NO_ID;
    }
    set_error_found(p, pool, err, tok.line, "expected ';' or '}' after expression, found ", tok, "");
    return NO_ID, NO_ID;
}

recursive fn parse_block(p: Parser&, pool: AstPool&, err: u8[>..]&) -> i64 {
    let line = expect_op(p, pool, err, "{").line;
    let mark = p.tmp_stmt_ids.len;
    var tail = NO_ID;
    while !at_op(p, pool, "}", 0) && !p.has_err {
        if cur(p, 0).kind == TK_EOF {
            set_error(p, pool, err, line, "unterminated block");
            break;
        }
        let stmt_id, maybe_tail = parse_stmt_or_tail(p, pool, err);
        if maybe_tail != NO_ID {
            tail = maybe_tail;
            break;
        }
        if stmt_id != NO_ID {
            p.tmp_stmt_ids.push(stmt_id);
        }
    }
    expect_op(p, pool, err, "}");
    let off = pool.stmt_ids.len;
    let count = p.tmp_stmt_ids.len - mark;
    for i in mark..p.tmp_stmt_ids.len {
        pool.stmt_ids.push(p.tmp_stmt_ids[i]);
    }
    p.tmp_stmt_ids.resize(mark);
    var node = make_expr(EX_BLOCK, line);
    node.a = off;
    node.b = count;
    node.c = tail;
    return ast_add_expr(pool, node);
}

// ---- Top-level declarations

fn is_fn_start(p: Parser&, pool: AstPool&) -> bool {
    let tok = cur(p, 0);
    if tok.kind != TK_KW { return false; }
    let w = sym_str(pool.arena, tok.text);
    return w == "fn" || w == "thread_fn" || is_fn_modifier(w);
}

fn parse_import(p: Parser&, pool: AstPool&, err: u8[>..]&) -> Sym {
    expect_kw(p, pool, err, "import");
    var path = expect_name(p, pool, err).text;
    while (eat_op(p, pool, "::") || eat_op(p, pool, ".")) && !p.has_err {
        let seg = expect_name(p, pool, err).text;
        path = join_sym2(p, pool, path, "::", seg);
    }
    if cur(p, 0).kind == TK_IDENT && sym_str(pool.arena, cur(p, 0).text) == "from" {
        advance(p);
        if cur(p, 0).kind == TK_STR {
            advance(p);
        } else {
            set_error_found(p, pool, err, cur(p, 0).line, "expected package path string after 'from', found ", cur(p, 0), "");
        }
    }
    expect_op(p, pool, err, ";");
    return path;
}

fn parse_type_alias(p: Parser&, pool: AstPool&, err: u8[>..]&) {
    let line = expect_kw(p, pool, err, "type").line;
    let name = expect_ident(p, pool, err).text;
    expect_op(p, pool, err, "=");
    let target = parse_type(p, pool, err);
    expect_op(p, pool, err, ";");
    if !p.has_err {
        pool.aliases.push(TypeAliasDecl { name: name, target: target, line: line });
    }
}

fn parse_const_or_global(p: Parser&, pool: AstPool&, err: u8[>..]&) {
    let kw = advance(p);
    let name = expect_ident(p, pool, err).text;
    let ty = if eat_op(p, pool, ":") { parse_type(p, pool, err) } else { NO_ID };
    expect_op(p, pool, err, "=");
    let val = parse_expr(p, pool, err);
    expect_op(p, pool, err, ";");
    if !p.has_err {
        pool.consts.push(ConstDecl {
            name: name,
            ty: ty,
            value: val,
            is_const: !sym_eq(pool.arena, kw.text, "var"),
            line: kw.line,
        });
    }
}

fn parse_type_params(p: Parser&, pool: AstPool&, err: u8[>..]&) -> i64, i64 {
    if !eat_op(p, pool, "<") {
        return 0, 0;
    }
    let mark = p.tmp_syms.len;
    while !(at_op(p, pool, ">", 0) || at_op(p, pool, ">>", 0)) && !p.has_err {
        p.tmp_syms.push(expect_ident(p, pool, err).text);
        if !eat_op(p, pool, ",") { break; }
    }
    expect_gt(p, pool, err);
    let off = pool.syms.len;
    let count = p.tmp_syms.len - mark;
    for i in mark..p.tmp_syms.len {
        pool.syms.push(p.tmp_syms[i]);
    }
    p.tmp_syms.resize(mark);
    return off, count;
}

fn parse_struct(p: Parser&, pool: AstPool&, err: u8[>..]&) {
    let is_root = eat_kw(p, pool, "root");
    let line = expect_kw(p, pool, err, "struct").line;
    let name = expect_ident(p, pool, err).text;
    let tparams_off, tparams_len = parse_type_params(p, pool, err);
    expect_op(p, pool, err, "{");
    let mark = p.tmp_fields.len;
    while !at_op(p, pool, "}", 0) && !p.has_err {
        let fline = cur(p, 0).line;
        let fname = expect_name(p, pool, err).text;
        expect_op(p, pool, err, ":");
        let fty = parse_type(p, pool, err);
        let def_expr = if eat_op(p, pool, "=") { parse_expr(p, pool, err) } else { NO_ID };
        p.tmp_fields.push(FieldDef {
            name: fname,
            ty: fty,
            default_expr: def_expr,
            line: fline,
        });
        if !eat_op(p, pool, ",") { break; }
    }
    expect_op(p, pool, err, "}");
    let fields_off = pool.fields.len;
    let fields_len = p.tmp_fields.len - mark;
    for i in mark..p.tmp_fields.len {
        pool.fields.push(p.tmp_fields[i]);
    }
    p.tmp_fields.resize(mark);
    if !p.has_err {
        pool.structs.push(StructDecl {
            name: name,
            fields_off: fields_off,
            fields_len: fields_len,
            tparams_off: tparams_off,
            tparams_len: tparams_len,
            is_root: is_root,
            line: line,
        });
    }
}

fn parse_variant(p: Parser&, pool: AstPool&, err: u8[>..]&) -> VariantDef {
    let vtok = expect_ident(p, pool, err);
    if eat_op(p, pool, "{") {
        let mark = p.tmp_fields.len;
        while !at_op(p, pool, "}", 0) && !p.has_err {
            let fline = cur(p, 0).line;
            let fname = expect_name(p, pool, err).text;
            expect_op(p, pool, err, ":");
            let fty = parse_type(p, pool, err);
            p.tmp_fields.push(FieldDef {
                name: fname,
                ty: fty,
                default_expr: NO_ID,
                line: fline,
            });
            if !eat_op(p, pool, ",") { break; }
        }
        expect_op(p, pool, err, "}");
        let off = pool.fields.len;
        let count = p.tmp_fields.len - mark;
        for i in mark..p.tmp_fields.len {
            pool.fields.push(p.tmp_fields[i]);
        }
        p.tmp_fields.resize(mark);
        return VariantDef {
            name: vtok.text,
            kind: VK_NAMED,
            tuple_off: 0,
            tuple_len: 0,
            fields_off: off,
            fields_len: count,
            line: vtok.line,
        };
    }
    if eat_op(p, pool, "(") {
        let mark = p.tmp_type_ids.len;
        while !at_op(p, pool, ")", 0) && !p.has_err {
            p.tmp_type_ids.push(parse_type(p, pool, err));
            if !eat_op(p, pool, ",") { break; }
        }
        expect_op(p, pool, err, ")");
        let off = pool.type_ids.len;
        let count = p.tmp_type_ids.len - mark;
        for i in mark..p.tmp_type_ids.len {
            pool.type_ids.push(p.tmp_type_ids[i]);
        }
        p.tmp_type_ids.resize(mark);
        return VariantDef {
            name: vtok.text,
            kind: VK_TUPLE,
            tuple_off: off,
            tuple_len: count,
            fields_off: 0,
            fields_len: 0,
            line: vtok.line,
        };
    }
    return VariantDef {
        name: vtok.text,
        kind: VK_UNIT,
        tuple_off: 0,
        tuple_len: 0,
        fields_off: 0,
        fields_len: 0,
        line: vtok.line,
    };
}

fn parse_enum(p: Parser&, pool: AstPool&, err: u8[>..]&) {
    let line = expect_kw(p, pool, err, "enum").line;
    let name = expect_ident(p, pool, err).text;
    expect_op(p, pool, err, "{");
    let mark = p.tmp_variants.len;
    while !at_op(p, pool, "}", 0) && !p.has_err {
        p.tmp_variants.push(parse_variant(p, pool, err));
        if !eat_op(p, pool, ",") { break; }
    }
    expect_op(p, pool, err, "}");
    let off = pool.variants.len;
    let count = p.tmp_variants.len - mark;
    for i in mark..p.tmp_variants.len {
        pool.variants.push(p.tmp_variants[i]);
    }
    p.tmp_variants.resize(mark);
    if !p.has_err {
        pool.enums.push(EnumDecl {
            name: name,
            variants_off: off,
            variants_len: count,
            line: line,
        });
    }
}

fn parse_params(p: Parser&, pool: AstPool&, err: u8[>..]&) -> i64, i64 {
    expect_op(p, pool, err, "(");
    let mark = p.tmp_params.len;
    while !at_op(p, pool, ")", 0) && !p.has_err {
        let pline = cur(p, 0).line;
        let pname = expect_name(p, pool, err).text;
        expect_op(p, pool, err, ":");
        let pty = parse_type(p, pool, err);
        p.tmp_params.push(ParamDef { name: pname, ty: pty, line: pline });
        if !eat_op(p, pool, ",") { break; }
    }
    expect_op(p, pool, err, ")");
    let off = pool.params.len;
    let count = p.tmp_params.len - mark;
    for i in mark..p.tmp_params.len {
        pool.params.push(p.tmp_params[i]);
    }
    p.tmp_params.resize(mark);
    return off, count;
}

fn parse_return_types(p: Parser&, pool: AstPool&, err: u8[>..]&) -> i64, i64 {
    let mark = p.tmp_type_ids.len;
    while !p.has_err {
        if cur(p, 0).kind == TK_IDENT && at_op(p, pool, ":", 1) {
            advance(p);
            advance(p);
        }
        p.tmp_type_ids.push(parse_type(p, pool, err));
        if !eat_op(p, pool, ",") { break; }
    }
    let off = pool.type_ids.len;
    let count = p.tmp_type_ids.len - mark;
    for i in mark..p.tmp_type_ids.len {
        pool.type_ids.push(p.tmp_type_ids[i]);
    }
    p.tmp_type_ids.resize(mark);
    return off, count;
}

fn parse_contracts(p: Parser&, pool: AstPool&, err: u8[>..]&) -> i64, i64 {
    var req_expr = NO_ID;
    var ens_expr = NO_ID;
    while (at_kw(p, pool, "requires", 0) || at_kw(p, pool, "ensures", 0)) && !p.has_err {
        if eat_kw(p, pool, "requires") {
            req_expr = parse_expr_no_struct(p, pool, err);
        } else if eat_kw(p, pool, "ensures") {
            ens_expr = parse_expr_no_struct(p, pool, err);
        }
    }
    return req_expr, ens_expr;
}

fn syms_contains(arena: const u8[:], syms: const Sym[:], target: Sym) -> bool {
    for i in 0..syms.len {
        if sym_eq2(arena, syms[i], target) {
            return true;
        }
    }
    return false;
}

fn parse_fn(p: Parser&, pool: AstPool&, err: u8[>..]&, in_extern_block: bool) {
    let line = cur(p, 0).line;
    let mods_mark = p.tmp_syms.len;
    var has_extern_mod = false;
    if in_extern_block {
        p.tmp_syms.push(sym_add(pool.arena, "extern"));
        has_extern_mod = true;
    }
    while cur(p, 0).kind == TK_KW && is_fn_modifier(sym_str(pool.arena, cur(p, 0).text)) {
        let m = advance(p).text;
        if sym_eq(pool.arena, m, "extern") {
            has_extern_mod = true;
        }
        if !syms_contains(pool.arena, p.tmp_syms[mods_mark..p.tmp_syms.len], m) {
            p.tmp_syms.push(m);
        }
    }
    if eat_kw(p, pool, "thread_fn") {
        p.tmp_syms.push(sym_add(pool.arena, "thread_fn"));
        eat_kw(p, pool, "fn");
    } else {
        expect_kw(p, pool, err, "fn");
    }
    let mods_off = pool.syms.len;
    let mods_len = p.tmp_syms.len - mods_mark;
    for i in mods_mark..p.tmp_syms.len {
        pool.syms.push(p.tmp_syms[i]);
    }
    p.tmp_syms.resize(mods_mark);

    let name = expect_ident(p, pool, err).text;
    let tparams_off, tparams_len = parse_type_params(p, pool, err);
    let params_off, params_len = parse_params(p, pool, err);
    var rets_off: i64 = 0;
    var rets_len: i64 = 0;
    if eat_op(p, pool, "->") {
        rets_off, rets_len = parse_return_types(p, pool, err);
    }
    let req_expr, ens_expr = parse_contracts(p, pool, err);
    if p.has_err { return; }

    if eat_op(p, pool, "=") {
        let sym_tok = cur(p, 0);
        if sym_tok.kind != TK_STR {
            set_error(p, pool, err, sym_tok.line, "expected string literal for extern symbol");
            return;
        }
        advance(p);
        expect_op(p, pool, err, ";");
        if !p.has_err {
            pool.fns.push(FnDecl {
                name: name,
                params_off: params_off,
                params_len: params_len,
                rets_off: rets_off,
                rets_len: rets_len,
                mods_off: mods_off,
                mods_len: mods_len,
                tparams_off: tparams_off,
                tparams_len: tparams_len,
                requires_expr: req_expr,
                ensures_expr: ens_expr,
                body_expr: NO_ID,
                extern_sym: sym_tok.text,
                is_extern: true,
                line: line,
            });
        }
        return;
    }
    if eat_op(p, pool, ";") {
        if !p.has_err {
            pool.fns.push(FnDecl {
                name: name,
                params_off: params_off,
                params_len: params_len,
                rets_off: rets_off,
                rets_len: rets_len,
                mods_off: mods_off,
                mods_len: mods_len,
                tparams_off: tparams_off,
                tparams_len: tparams_len,
                requires_expr: req_expr,
                ensures_expr: ens_expr,
                body_expr: NO_ID,
                extern_sym: SYM_EMPTY,
                is_extern: has_extern_mod,
                line: line,
            });
        }
        return;
    }
    let body = parse_block(p, pool, err);
    if !p.has_err {
        pool.fns.push(FnDecl {
            name: name,
            params_off: params_off,
            params_len: params_len,
            rets_off: rets_off,
            rets_len: rets_len,
            mods_off: mods_off,
            mods_len: mods_len,
            tparams_off: tparams_off,
            tparams_len: tparams_len,
            requires_expr: req_expr,
            ensures_expr: ens_expr,
            body_expr: body,
            extern_sym: SYM_EMPTY,
            is_extern: has_extern_mod,
            line: line,
        });
    }
}

fn parse_extern_block(p: Parser&, pool: AstPool&, err: u8[>..]&) {
    expect_kw(p, pool, err, "extern");
    advance(p); // library name string
    expect_op(p, pool, err, "{");
    while !at_op(p, pool, "}", 0) && !p.has_err {
        if cur(p, 0).kind == TK_EOF {
            set_error(p, pool, err, cur(p, 0).line, "unterminated extern block");
            return;
        }
        parse_fn(p, pool, err, true);
    }
    expect_op(p, pool, err, "}");
}

// ---- Public entry point

fn parse_goose(
    src: const u8[:],
    filename: const u8[:],
    rel_path: const u8[:],
    pool: AstPool&,
    err: u8[>..]&,
) -> i64 {
    err.clear();
    var p = Parser {};
    p.filename = sym_add(pool.arena, filename);
    if !lex_goose(src, filename, pool.arena, p.tokens, err) {
        return NO_ID;
    }

    var imports: Sym[>..] = [];
    let structs_off = pool.structs.len;
    let enums_off = pool.enums.len;
    let aliases_off = pool.aliases.len;
    let consts_off = pool.consts.len;
    let fns_off = pool.fns.len;

    while cur(p, 0).kind != TK_EOF && !p.has_err {
        if at_kw(p, pool, "import", 0) {
            imports.push(parse_import(p, pool, err));
        } else if at_kw(p, pool, "root", 0) || at_kw(p, pool, "struct", 0) {
            parse_struct(p, pool, err);
        } else if at_kw(p, pool, "enum", 0) {
            parse_enum(p, pool, err);
        } else if at_kw(p, pool, "type", 0) {
            parse_type_alias(p, pool, err);
        } else if at_kw(p, pool, "const", 0) || at_kw(p, pool, "let", 0) || at_kw(p, pool, "var", 0) {
            parse_const_or_global(p, pool, err);
        } else if at_kw(p, pool, "extern", 0) && cur(p, 1).kind == TK_STR {
            parse_extern_block(p, pool, err);
        } else if is_fn_start(p, pool) {
            parse_fn(p, pool, err, false);
        } else {
            let tok = cur(p, 0);
            set_error_found(p, pool, err, tok.line, "unexpected top-level token ", tok, "");
        }
    }

    if p.has_err {
        return NO_ID;
    }

    let imports_off = pool.syms.len;
    for i in 0..imports.len {
        pool.syms.push(imports[i]);
    }
    let file_id = pool.files.len;
    pool.files.push(SourceFile {
        path: p.filename,
        rel_path: sym_add(pool.arena, rel_path),
        imports_off: imports_off,
        imports_len: imports.len,
        structs_off: structs_off,
        structs_len: pool.structs.len - structs_off,
        enums_off: enums_off,
        enums_len: pool.enums.len - enums_off,
        aliases_off: aliases_off,
        aliases_len: pool.aliases.len - aliases_off,
        consts_off: consts_off,
        consts_len: pool.consts.len - consts_off,
        fns_off: fns_off,
        fns_len: pool.fns.len - fns_off,
    });
    return file_id;
}
