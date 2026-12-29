// Command-line interface for goose-antt (100% pure Goose implementation).

import std;
import os;
import runner;

const USAGE = "usage:\n  goose-antt emit <pkg-dir>\n  goose-antt verify <pkg-dir> [--no-cache] [--core|--no-core]\n  goose-antt audit <pkg-dir>\n  goose-antt --help\n";

fn main() {
    let av = args();
    if av.len < 2 {
        write_stdout(USAGE);
        exit(2);
    }
    let cmd = av[1];
    if cmd == "--help" || cmd == "-h" || cmd == "help" {
        write_stdout(USAGE);
        return;
    }

    var report: u8[>..] = [];
    var err: u8[>..] = [];

    if cmd == "emit" || cmd == "audit" {
        if av.len == 3 && (av[2] == "--help" || av[2] == "-h") {
            write_stdout(USAGE);
            return;
        }
        if av.len != 3 || starts_with(av[2], "-") {
            var msg: u8[>..] = [];
            format(msg, "goose-antt: ", cmd, " expects exactly one package directory\n");
            write_stderr(msg);
            exit(2);
        }
        let ok = if cmd == "emit" {
            emit_package(av[2], report, err)
        } else {
            audit_package(av[2], report, err)
        };
        if !ok {
            var msg: u8[>..] = [];
            format(msg, "goose-antt: ", err, "\n");
            write_stderr(msg);
            exit(1);
        }
        write_stdout(report);
        return;
    }

    if cmd == "verify" {
        var pkg: u8[>..] = [];
        var no_cache = false;
        var use_core = true;
        for i in 2..av.len {
            let a = av[i];
            if a == "--no-cache" {
                no_cache = true;
            } else if a == "--core" {
                use_core = true;
            } else if a == "--no-core" {
                use_core = false;
            } else if a == "--help" || a == "-h" {
                write_stdout(USAGE);
                return;
            } else if starts_with(a, "-") {
                var msg: u8[>..] = [];
                format(msg, "goose-antt: unknown option '", a, "'\n");
                write_stderr(msg);
                exit(2);
            } else if pkg.len == 0 {
                format(pkg, a);
            } else {
                write_stderr("goose-antt: verify expects one package directory\n");
                exit(2);
            }
        }
        if pkg.len == 0 {
            write_stderr("goose-antt: verify expects a package directory\n");
            exit(2);
        }
        let opts = VerifyOptions { no_cache: no_cache, use_core: use_core };
        if !verify_package(pkg, opts, report, err) {
            var msg: u8[>..] = [];
            format(msg, "goose-antt: ", err, "\n");
            write_stderr(msg);
            exit(1);
        }
        write_stdout(report);
        return;
    }

    var msg: u8[>..] = [];
    format(msg, "goose-antt: unknown command '", cmd, "'\n", USAGE);
    write_stderr(msg);
    exit(2);
}
