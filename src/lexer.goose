// Tokenizer for Goose source files.

import std;
import strbuf;

const TK_IDENT: i64 = 0;
const TK_KW: i64 = 1;
const TK_INT: i64 = 2;
const TK_FLOAT: i64 = 3;
const TK_STR: i64 = 4;
const TK_OP: i64 = 5;
const TK_EOF: i64 = 6;

struct Token {
    kind: i64,
    text: Sym,
    line: i64,
}

fn is_keyword(w: const u8[:]) -> bool {
    if w == "as" || w == "break" || w == "checkfree" || w == "const" || w == "continue" { return true; }
    if w == "coro" || w == "deprecated" || w == "distinct" || w == "else" || w == "ensures" { return true; }
    if w == "enum" || w == "export" || w == "extern" || w == "false" || w == "fn" { return true; }
    if w == "for" || w == "guard" || w == "if" || w == "import" || w == "in" { return true; }
    if w == "inline" || w == "let" || w == "loop" || w == "match" || w == "par" { return true; }
    if w == "pure" || w == "recursive" || w == "requires" || w == "return" || w == "root" { return true; }
    if w == "simd" || w == "struct" || w == "thread_fn" || w == "true" || w == "trusted" { return true; }
    if w == "type" || w == "var" || w == "while" { return true; }
    return false;
}

fn is_three_char_op(s: const u8[:]) -> bool {
    return s == ">.." || s == "..=" || s == "<<=" || s == ">>=";
}

fn is_two_char_op(s: const u8[:]) -> bool {
    if s == "->" || s == "=>" || s == "::" || s == ".." || s == "==" { return true; }
    if s == "!=" || s == "<=" || s == ">=" || s == "&&" || s == "||" { return true; }
    if s == "<<" || s == ">>" || s == "+=" || s == "-=" || s == "*=" { return true; }
    if s == "/=" || s == "%=" || s == "&=" || s == "|=" || s == "^=" { return true; }
    return false;
}

fn is_one_char_op(ch: u8) -> bool {
    return ch == '+' || ch == '-' || ch == '*' || ch == '/' || ch == '%'
        || ch == '&' || ch == '|' || ch == '^' || ch == '~' || ch == '!'
        || ch == '=' || ch == '<' || ch == '>' || ch == '(' || ch == ')'
        || ch == '{' || ch == '}' || ch == '[' || ch == ']' || ch == ','
        || ch == '.' || ch == ';' || ch == ':' || ch == '@' || ch == '?';
}

fn is_hex_digit(ch: u8) -> bool {
    return (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f') || (ch >= 'A' && ch <= 'F');
}

fn lex_error(err: u8[>..]&, filename: const u8[:], line: i64, msg: const u8[:]) -> bool {
    if filename.len > 0 {
        format(err, filename, ":", line, ": ", msg);
    } else {
        format(err, "line ", line, ": ", msg);
    }
    return false;
}

fn lex_goose(
    src: const u8[:],
    filename: const u8[:],
    arena: u8[>..]&,
    tokens: Token[>..]&,
    err: u8[>..]&,
) -> bool {
    tokens.clear();
    let n = src.len;
    var pos: i64 = 0;
    var line: i64 = 1;

    while true {
        // Skip whitespace and comments
        while pos < n {
            let ch = src[pos];
            if ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n' {
                if ch == '\n' { line += 1; }
                pos += 1;
            } else if pos + 1 < n && ch == '/' && src[pos + 1] == '/' {
                pos += 2;
                while pos < n && src[pos] != '\n' { pos += 1; }
            } else if pos + 1 < n && ch == '/' && src[pos + 1] == '*' {
                let start_line = line;
                pos += 2;
                var depth: i64 = 1;
                while pos < n && depth > 0 {
                    if pos + 1 < n && src[pos] == '/' && src[pos + 1] == '*' {
                        depth += 1;
                        pos += 2;
                    } else if pos + 1 < n && src[pos] == '*' && src[pos + 1] == '/' {
                        depth -= 1;
                        pos += 2;
                    } else {
                        if src[pos] == '\n' { line += 1; }
                        pos += 1;
                    }
                }
                if depth != 0 {
                    return lex_error(err, filename, start_line, "unterminated block comment");
                }
            } else {
                break;
            }
        }

        if pos >= n {
            tokens.push(Token { kind: TK_EOF, text: SYM_EMPTY, line: line });
            return true;
        }

        let ch = src[pos];
        if ch == '"' || ch == '\'' {
            let start_line = line;
            let quote = ch;
            pos += 1;
            var buf: u8[>..] = [];
            while pos < n && src[pos] != quote {
                let c = src[pos];
                if c == '\\' && pos + 1 < n {
                    let nx = src[pos + 1];
                    if nx == 'n' { buf.push('\n'); }
                    else if nx == 't' { buf.push('\t'); }
                    else if nx == 'r' { buf.push('\r'); }
                    else if nx == '\\' { buf.push('\\'); }
                    else if nx == '"' { buf.push('"'); }
                    else if nx == '\'' { buf.push('\''); }
                    else if nx == '0' { buf.push(0); }
                    else { buf.push(nx); }
                    pos += 2;
                    continue;
                }
                if c == '\n' { line += 1; }
                buf.push(c);
                pos += 1;
            }
            if pos >= n {
                return lex_error(err, filename, start_line, "unterminated string literal");
            }
            pos += 1;
            tokens.push(Token { kind: TK_STR, text: sym_add(arena, buf), line: start_line });
        } else if ascii::is_digit(ch) {
            let start = pos;
            let start_line = line;
            if pos + 1 < n && src[pos] == '0' && (src[pos + 1] == 'x' || src[pos + 1] == 'X') {
                pos += 2;
                var cnt: i64 = 0;
                while pos < n {
                    if src[pos] == '_' { pos += 1; continue; }
                    if is_hex_digit(src[pos]) { cnt += 1; pos += 1; } else { break; }
                }
                if cnt == 0 || (pos < n && ascii::is_alnum(src[pos])) {
                    return lex_error(err, filename, start_line, "invalid hex integer literal");
                }
                tokens.push(Token { kind: TK_INT, text: sym_add(arena, src[start..pos]), line: start_line });
            } else if pos + 1 < n && src[pos] == '0' && (src[pos + 1] == 'b' || src[pos + 1] == 'B') {
                pos += 2;
                var cnt: i64 = 0;
                while pos < n {
                    if src[pos] == '_' { pos += 1; continue; }
                    if src[pos] == '0' || src[pos] == '1' { cnt += 1; pos += 1; } else { break; }
                }
                if cnt == 0 || (pos < n && ascii::is_alnum(src[pos])) {
                    return lex_error(err, filename, start_line, "invalid binary integer literal");
                }
                tokens.push(Token { kind: TK_INT, text: sym_add(arena, src[start..pos]), line: start_line });
            } else {
                while pos < n && (ascii::is_digit(src[pos]) || src[pos] == '_') { pos += 1; }
                var is_float = false;
                if pos + 1 < n && src[pos] == '.' && ascii::is_digit(src[pos + 1]) {
                    is_float = true;
                    pos += 1;
                    while pos < n && (ascii::is_digit(src[pos]) || src[pos] == '_') { pos += 1; }
                }
                if pos < n && (src[pos] == 'e' || src[pos] == 'E') {
                    is_float = true;
                    pos += 1;
                    if pos < n && (src[pos] == '+' || src[pos] == '-') { pos += 1; }
                    if pos >= n || !ascii::is_digit(src[pos]) {
                        return lex_error(err, filename, start_line, "malformed exponent in float literal");
                    }
                    while pos < n && (ascii::is_digit(src[pos]) || src[pos] == '_') { pos += 1; }
                }
                let kind = if is_float { TK_FLOAT } else { TK_INT };
                tokens.push(Token { kind: kind, text: sym_add(arena, src[start..pos]), line: start_line });
            }
        } else if ascii::is_alpha(ch) || ch == '_' {
            let start = pos;
            let start_line = line;
            while pos < n && (ascii::is_alnum(src[pos]) || src[pos] == '_') { pos += 1; }
            let word = src[start..pos];
            if word == "as" && pos < n && src[pos] == '!' {
                pos += 1;
                tokens.push(Token { kind: TK_KW, text: sym_add(arena, "as!"), line: start_line });
            } else {
                let kind = if is_keyword(word) { TK_KW } else { TK_IDENT };
                tokens.push(Token { kind: kind, text: sym_add(arena, word), line: start_line });
            }
        } else {
            let start_line = line;
            if pos + 3 <= n && is_three_char_op(src[pos..pos + 3]) {
                tokens.push(Token { kind: TK_OP, text: sym_add(arena, src[pos..pos + 3]), line: start_line });
                pos += 3;
            } else if pos + 2 <= n && is_two_char_op(src[pos..pos + 2]) {
                tokens.push(Token { kind: TK_OP, text: sym_add(arena, src[pos..pos + 2]), line: start_line });
                pos += 2;
            } else if is_one_char_op(ch) {
                tokens.push(Token { kind: TK_OP, text: sym_add(arena, src[pos..pos + 1]), line: start_line });
                pos += 1;
            } else {
                var msg: u8[>..] = [];
                format(msg, "unexpected character '", src[pos..pos + 1], "'");
                return lex_error(err, filename, start_line, msg);
            }
        }
    }
    return true;
}
