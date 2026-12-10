"""Static inventory of what the th123_ai Lua scripts need from the engine.

Tokenises every Lua source under third_party/th123ai/script (comments and strings removed) and reports, per
documented engine function / global (document.txt), how often it is used and by how many main scripts; plus the
names that are used but defined nowhere (typos, missing libraries, undocumented engine extras). Libraries are
counted under every main script that requires them (directly or indirectly).

  python scripts/scan_th123ai_api.py [--json out.json] [--script-dir DIR]
"""
import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = ROOT / "third_party" / "th123ai" / "script"

KEYWORDS = set("and break do else elseif end false for function if in local nil not or repeat return then true "
               "until while".split())
STDLIB = set("assert collectgarbage dofile error getfenv getmetatable ipairs load loadfile loadstring module next "
             "pairs pcall print rawequal rawget rawset select setfenv setmetatable tonumber tostring type unpack "
             "xpcall _G _VERSION string table math io os debug coroutine package newproxy gcinfo".split())
KEY_CONSTANTS = ("ACT_UP ACT_DOWN ACT_LEFT ACT_RIGHT ACT_A ACT_B ACT_C ACT_D ACT_AB ACT_BC ACT_DLEFT ACT_DRIGHT "
                 "ACT_ULEFT ACT_URIGHT TAG_MY TAG_ENEMY").split()

TOKEN = re.compile(r"""
    (?P<lcomment>--\[(?P<leq>=*)\[.*?\](?P=leq)\])
  | (?P<comment>--[^\n]*)
  | (?P<lstring>\[(?P<seq>=*)\[.*?\](?P=seq)\])
  | (?P<string>"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*')
  | (?P<number>0[xX][0-9a-fA-F]+|\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?)
  | (?P<name>[A-Za-z_][A-Za-z0-9_]*)
  | (?P<op>\.\.\.|\.\.|==|~=|<=|>=|[-+*/%^\#<>=(){}\[\];:,.])
  | (?P<ws>\s+)
  | (?P<bad>.)
""", re.S | re.X)


def read_source(path):
    """Scripts are Shift-JIS; bytes are mapped 1:1 (latin-1) so ASCII tokens are exact."""
    return path.read_bytes().decode("latin-1")


def tokens(text):
    out = []
    for m in TOKEN.finditer(text):
        if m.group("lcomment") or m.group("comment") or m.group("ws") or m.group("bad"):
            continue
        if m.group("lstring") or m.group("string"):
            out.append(("string", m.group(0)))
        elif m.group("number"):
            out.append(("number", m.group(0)))
        elif m.group("name"):
            out.append(("name", m.group(0)))
        else:
            out.append(("op", m.group(0)))
    return out


def is_lua(path):
    """A .txt counts as source only if it is one of the libraries the scripts require."""
    return path.suffix in (".ai", ".lua") or path.name in ("th105_ai_lib.txt", "function_command.txt")


def requires(toks):
    out = []
    for i, (k, v) in enumerate(toks):
        if k == "name" and v == "require":
            j = i + 2 if i + 1 < len(toks) and toks[i + 1][1] == "(" else i + 1
            if j < len(toks) and toks[j][0] == "string":
                out.append(toks[j][1][1:-1])
    return out


def _name_list(toks, i):
    """Names of `a, b, c` starting at token i."""
    out = []
    while i < len(toks) and toks[i][0] == "name" and toks[i][1] not in KEYWORDS:
        out.append(toks[i][1])
        if i + 1 < len(toks) and toks[i + 1][1] == ",":
            i += 2
        else:
            break
    return out


def _is_assignment_list(toks, i):
    """NAME , NAME , ... = (a multiple assignment)."""
    j = i
    while j + 1 < len(toks) and toks[j][0] == "name" and toks[j + 1][1] == ",":
        j += 2
    return j + 1 < len(toks) and toks[j][0] == "name" and toks[j + 1][1] == "="


def analyse(toks):
    """-> (names defined/assigned, Counter of reads, Counter of calls, {name: Counter of argument texts})."""
    defined, reads, calls = set(), Counter(), Counter()
    call_args = defaultdict(Counter)
    n = len(toks)
    for i, (k, v) in enumerate(toks):
        prev = toks[i - 1][1] if i else ""
        nxt = toks[i + 1] if i + 1 < n else ("", "")
        if v == "function":                                   # parameters of any function form
            j = i + 1
            while j < n and toks[j][1] != "(":
                j += 1
            j += 1
            while j < n and toks[j][1] != ")":
                if toks[j][0] == "name":
                    defined.add(toks[j][1])
                j += 1
            continue
        if k != "name" or v in KEYWORDS or prev in (".", ":"):
            continue
        if prev == "function":
            defined.add(v)
        elif prev in ("local", "for"):
            defined.update(_name_list(toks, i))
        elif nxt[1] == "=" or (nxt[1] == "," and _is_assignment_list(toks, i)):
            defined.add(v)
        else:
            reads[v] += 1
            if nxt[1] == "(" or nxt[0] == "string":
                calls[v] += 1
                if nxt[1] == "(":
                    args, j, depth = [], i + 2, 0
                    while j < n:
                        t = toks[j][1]
                        if t in ("(", "[", "{"):
                            depth += 1
                        elif t in (")", "]", "}"):
                            if depth == 0:
                                break
                            depth -= 1
                        args.append(t)
                        j += 1
                    call_args[v]["".join(args)] += 1
    return defined, reads, calls, call_args


def documented(path):
    """Function and global names from document.txt (sections API and environment variables)."""
    text = path.read_text(encoding="utf-8-sig")
    api = text[text.index("・API"):text.index("・環境変数")]
    env = text[text.index("環境変数一覧"):]
    funcs = set(re.findall(r"^([a-z_0-9]+)\(", api, re.M))
    globs = set(re.findall(r"^([A-Za-z_0-9]+):", env, re.M))
    globs |= {"my_fflags", "enemy_fflags", "my_aflags", "enemy_aflags"} | set(KEY_CONSTANTS)
    return funcs, globs


def scan(script_dir):
    files = sorted(p for p in script_dir.iterdir() if p.is_file() and is_lua(p) and p.stat().st_size)
    per = {}
    for p in files:
        toks = tokens(read_source(p))
        d, r, c, ca = analyse(toks)
        per[p.name] = dict(defined=d, reads=r, calls=c, call_args=ca, requires=requires(toks))
    all_defined = set().union(*(v["defined"] for v in per.values()))
    by_bytes = {}
    for p in files:                                     # require("...") carries the Shift-JIS bytes of the name
        for enc in ("cp932", "gbk", "utf8"):
            try:
                by_bytes[p.name.encode(enc).decode("latin-1")] = p.name
            except UnicodeError:
                pass

    def closure(name, seen=None):
        seen = seen if seen is not None else []
        if name in seen:
            return seen
        seen.append(name)
        for r in per[name]["requires"]:
            target = by_bytes.get(r)
            if target:
                closure(target, seen)
        return seen

    doc_funcs, doc_globals = documented(script_dir.parent / "document.txt")
    mains = [n for n in per if re.match(r"\d\d_.*\.ai$", n)] + ["test.ai"]
    uses = defaultdict(Counter)
    arg_values = defaultdict(lambda: defaultdict(Counter))
    assigned = defaultdict(set)
    for m in mains:
        for f in closure(m):
            for name in per[f]["defined"]:
                if name in doc_funcs or name in doc_globals:
                    assigned[name].add(f)
            for name, cnt in per[f]["reads"].items():
                if name in STDLIB or name in KEYWORDS:
                    continue
                if not (name in doc_funcs or name in doc_globals or name not in all_defined):
                    continue
                uses[name][m] += cnt
                for arg, c in per[f]["call_args"].get(name, {}).items():
                    arg_values[name][m][arg] += c
    return dict(files=[p.name for p in files], mains={m: closure(m) for m in mains}, doc_funcs=doc_funcs,
                doc_globals=doc_globals, uses=uses, assigned=assigned, args=arg_values)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--script-dir", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf8")
    r = scan(a.script_dir)
    uses, assigned = r["uses"], r["assigned"]

    def table(title, names):
        print(f"\n## {title}: total uses, number of main scripts using it")
        for name in sorted(names, key=lambda k: (-sum(uses[k].values()), k)):
            note = f"   (also assigned in {len(assigned[name])} files)" if assigned.get(name) else ""
            print(f"{name:24s} {sum(uses[name].values()):6d}  in {len(uses[name]):2d} mains{note}")

    print(f"# {len(r['files'])} Lua sources, {len(r['mains'])} main scripts")
    table("documented engine functions", r["doc_funcs"])
    table("documented engine globals", r["doc_globals"])
    table("names used but defined nowhere (typos / missing libraries / engine extras)",
          [k for k in uses if k not in r["doc_funcs"] and k not in r["doc_globals"]])
    if a.json:
        a.json.write_text(json.dumps(dict(
            mains=r["mains"], doc_funcs=sorted(r["doc_funcs"]), doc_globals=sorted(r["doc_globals"]),
            uses={k: dict(v) for k, v in uses.items()},
            assigned={k: sorted(v) for k, v in assigned.items()},
            args={k: {m: dict(c) for m, c in v.items()} for k, v in r["args"].items()},
        ), ensure_ascii=False, indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
