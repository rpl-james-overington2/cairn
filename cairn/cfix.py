#!/usr/bin/env python3
"""Repair code-review-graph's C and C++ nodes in place.

code-review-graph parses C and C++ syntactically, and on firmware code that
leaves the node table wrong in ways that break lookup by name:

  phantom types    every `struct netif* netif` in a signature becomes a Class
                   node, so a file that defines one struct shows thirty classes
  macro functions  `THD_FUNCTION(lwip_thread, p) {...}` is recorded under the
                   macro's name, so `lwip_thread` cannot be found
  macro loops      `NETIF_FOREACH(netif) {...}` inside a body becomes a Function
  declarations     a forward declaration and its definition become two nodes
  missing state    file-scope variables, and the prototypes a header declares
                   (including inside `extern "C"`), get no node at all

This pass repairs each of those against the source. It runs per file and only
when the file's hash or this pass's version changed, so it is cheap to call
before every query. Added nodes carry `"cairn_cfix"` in `extra`; the kinds it
adds are `Variable` and `Type` alongside code-review-graph's own.

    python -m cairn.cfix DB_OR_REPO [--force]
"""
from __future__ import annotations

import json
import re
import sqlite3
import sys
import time
from pathlib import Path
from typing import Optional

VERSION = "1"
C_LANGS = ("c", "cpp")

# Macros that define a function: the first argument is the function's name.
DEF_MACROS = {
    "THD_FUNCTION": r"void \1(void *\2)",
    "CH_IRQ_HANDLER": r"void \1(void)",
    "OSAL_IRQ_HANDLER": r"void \1(void)",
    "CH_FAST_IRQ_HANDLER": r"void \1(void)",
}
# Macros that define a variable: the first argument is the variable's name.
VAR_MACROS = ("THD_WORKING_AREA", "THD_WORKING_AREA_STATIC", "MEMORYPOOL_DECL",
              "MAILBOX_DECL", "SEMAPHORE_DECL", "MUTEX_DECL", "EVENTSOURCE_DECL",
              "_EVENTSOURCE_DATA", "BSEMAPHORE_DECL", "CONDVAR_DECL", "GUARDEDMEMORYPOOL_DECL")

_KEYWORDS = {"if", "for", "while", "switch", "return", "sizeof", "alignof", "decltype",
             "static_assert", "alignas", "__attribute__", "__asm__", "asm", "operator",
             "struct", "class", "union", "enum", "const", "static", "extern", "volatile",
             "inline", "constexpr", "unsigned", "signed", "int", "char", "void", "long",
             "short", "float", "double", "bool", "auto", "register", "typename", "noexcept"}
_CAPS = re.compile(r"[A-Z][A-Z0-9_]*$")
_IDENT = re.compile(r"[A-Za-z_]\w*")


# --- source scanning -------------------------------------------------------

def _strip(text: str) -> str:
    """Blank out comments, string and char literals and preprocessor lines,
    keeping every newline so line numbers survive."""
    out = []
    i, n = 0, len(text)
    at_line_start = True
    while i < n:
        c = text[i]
        if at_line_start and c in " \t":
            out.append(c); i += 1; continue
        if at_line_start and c == "#":
            # preprocessor directive, with backslash continuations
            while i < n:
                if text[i] == "\\" and i + 1 < n and text[i + 1] == "\n":
                    out.append("  \n"[1:]); out[-1] = " \n"; i += 2; continue
                if text[i] == "\n":
                    break
                out.append(" "); i += 1
            continue
        at_line_start = False
        if c == "\n":
            out.append(c); i += 1; at_line_start = True; continue
        if text.startswith("//", i):
            while i < n and text[i] != "\n":
                out.append(" "); i += 1
            continue
        if text.startswith("/*", i):
            j = text.find("*/", i + 2)
            j = n if j < 0 else j + 2
            out.append("".join(ch if ch == "\n" else " " for ch in text[i:j])); i = j; continue
        if c in "\"'":
            j = i + 1
            while j < n and text[j] != c and text[j] != "\n":
                j += 2 if text[j] == "\\" else 1
            out.append(c + " " * max(0, min(j, n) - i - 1) + (c if j < n else "")); i = j + 1; continue
        out.append(c); i += 1
    return "".join(out)


def _expand_macros(text: str) -> str:
    """Rewrite known definition macros as the plain C they expand to, on the
    same line, so the scanner sees an ordinary function or variable."""
    for name, repl in DEF_MACROS.items():
        if repl.count("\\") == 2:
            text = re.sub(rf"\b{name}\s*\(\s*(\w+)\s*,\s*(\w+)\s*\)", repl, text)
        else:
            text = re.sub(rf"\b{name}\s*\(\s*(\w+)\s*\)", repl, text)
    for name in VAR_MACROS:
        text = re.sub(rf"\b{name}\s*\(\s*(\w+)\s*(?:,[^;()]*(?:\([^()]*\)[^;()]*)*)?\)", r"char \1[1]", text)
    return text


def scan_declarations(source: str):
    """File-scope declarations: [(kind, name, line_start, line_end, text, modifiers)].
    kind is 'Function' for a prototype or 'Variable'. Blocks (function bodies,
    type definitions) are skipped; extern "C" and namespace bodies are entered."""
    text = _expand_macros(_strip(source))
    decls = []
    stmt: list[str] = []
    stmt_line = None
    line = 1
    containers = 0          # open extern "C" / namespace braces
    i, n = 0, len(text)

    def flush(end_line):
        nonlocal stmt, stmt_line
        s = " ".join("".join(stmt).split())
        if s:
            decls.extend(_classify(s, stmt_line, end_line))
        stmt, stmt_line = [], None

    while i < n:
        c = text[i]
        if c == "\n":
            line += 1
            stmt.append(" ")
            i += 1
            continue
        if stmt_line is None and not c.isspace():
            stmt_line = line
        if c == ";":
            flush(line)
            i += 1
            continue
        if c == "{":
            head = " ".join("".join(stmt).split())
            if re.match(r'^(extern\s*"\s*C\s*"|namespace\b[\w:\s]*|inline\s+namespace\b[\w\s]*)$', head) \
                    or re.match(r'^extern\s*"\s*"$', head):
                containers += 1
                stmt, stmt_line = [], None
                i += 1
                continue
            # skip the block to its matching brace, counting lines
            depth, j = 0, i
            while j < n:
                if text[j] == "{":
                    depth += 1
                elif text[j] == "}":
                    depth -= 1
                    if depth == 0:
                        break
                elif text[j] == "\n":
                    line += 1
                j += 1
            i = j + 1
            if "=" in head and not head.rstrip().endswith(")"):
                stmt.append(" {} ")          # initializer: the statement goes on to ';'
                continue
            if head.rstrip().endswith(")") or re.search(r"\)\s*(const|noexcept|override|final)?\s*$", head):
                stmt, stmt_line = [], None   # function definition ends at its brace
                continue
            # type definition: the statement continues to ';' (declared names are crg's job)
            stmt = ["__typedef_block__ "]
            continue
        if c == "}":
            if containers:
                containers -= 1
            stmt, stmt_line = [], None
            i += 1
            continue
        stmt.append(c)
        i += 1
    return decls


def _split_top(s: str, sep: str = ",") -> list[str]:
    parts, depth, cur = [], 0, []
    for ch in s:
        if ch in "(<[{":
            depth += 1
        elif ch in ")>]}":
            depth -= 1
        if ch == sep and depth == 0:
            parts.append("".join(cur)); cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    return parts


def _classify(s: str, ls: int, le: int):
    if s.startswith(("__typedef_block__", "typedef", "using ", "template", "static_assert",
                     "friend", "return", "goto", "case ", "default")):
        return []
    if re.match(r"^(struct|class|union|enum)\s+[\w:]+\s*$", s):
        return []                       # forward declaration of a type
    mods = [m for m in ("static", "extern", "const", "constexpr", "volatile") if re.search(rf"\b{m}\b", s)]
    head = s.split("=", 1)[0]
    # function pointer variable:  void (*cb)(int)
    fp = re.search(r"\(\s*\*\s*(?:const\s+)?([A-Za-z_]\w*)\s*\)\s*\(", head)
    if fp and fp.start() == head.find("("):     # not a pointer parameter inside a prototype
        return [("Variable", fp.group(1), ls, le, s, mods)]
    m = re.search(r"([A-Za-z_][\w:~]*)\s*\(", head)
    if m and "(" in head:
        name = m.group(1).split("::")[-1]
        if name in _KEYWORDS or _CAPS.match(name):
            return []
        start = m.end() - 1
        depth, j = 0, start
        while j < len(head):
            if head[j] == "(":
                depth += 1
            elif head[j] == ")":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        before = head[:m.start()].strip()
        if not before or before.endswith(("=", ",")):
            return []                   # a bare call or expression, not a declaration
        return [("Function", name, ls, le, s, mods, head[start:j + 1])]
    out = []
    for part in _split_top(s):
        part = part.split("=", 1)[0]
        part = re.sub(r"\[[^\]]*\]", "", part)
        idents = [t for t in _IDENT.findall(part) if t not in _KEYWORDS]
        if not idents:
            continue
        name = idents[-1]
        if _CAPS.match(name) or len(_IDENT.findall(part)) < (2 if not out else 1):
            continue                    # a lone word is a type or macro, not a declaration
        out.append(("Variable", name, ls, le, s, mods))
    return out


# --- graph repair ----------------------------------------------------------

def _connect(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), timeout=10)
    conn.execute("PRAGMA busy_timeout=10000")
    conn.execute("CREATE TABLE IF NOT EXISTS cairn_cfix (file_path TEXT PRIMARY KEY, "
                 "file_hash TEXT, version TEXT, fixed_at REAL)")
    return conn


def _repoint(conn, old: str, new: str) -> None:
    conn.execute("UPDATE edges SET source_qualified = ? WHERE source_qualified = ?", (new, old))
    conn.execute("UPDATE edges SET target_qualified = ? WHERE target_qualified = ?", (new, old))


def _drop(conn, nid: int, qn: str) -> None:
    conn.execute("DELETE FROM nodes WHERE id = ?", (nid,))
    conn.execute("DELETE FROM edges WHERE source_qualified = ? OR target_qualified = ?", (qn, qn))


def _unique_qn(conn, qn: str) -> str:
    cand, k = qn, 1
    while conn.execute("SELECT 1 FROM nodes WHERE qualified_name = ?", (cand,)).fetchone():
        k += 1
        cand = f"{qn}:cfix{k}"
    return cand


def fix_file(conn, file_path: str, file_hash: Optional[str], language: str) -> dict:
    stats = dict(phantom=0, typed=0, loops=0, renamed=0, decls=0, added=0)
    try:
        source = Path(file_path).read_text(errors="replace")
    except OSError:
        return stats
    lines = source.splitlines()
    now = time.time()

    def line_at(k):
        return lines[k - 1] if 0 < k <= len(lines) else ""

    conn.execute("DELETE FROM nodes WHERE file_path = ? AND extra LIKE '%cairn_cfix%' AND kind IN ('Variable')",
                 (file_path,))
    conn.execute("DELETE FROM nodes WHERE file_path = ? AND extra LIKE '%\"cairn_cfix\": \"decl\"%'", (file_path,))

    rows = conn.execute("SELECT id, kind, name, qualified_name, line_start, line_end, params FROM nodes "
                        "WHERE file_path = ? AND kind != 'File'", (file_path,)).fetchall()
    funcs = [r for r in rows if r[1] in ("Function", "Test") and (r[5] or 0) > (r[4] or 0)]

    # 1. Class nodes that are not definitions
    for nid, kind, name, qn, ls, le, _ in rows:
        if kind != "Class" or (le or 0) > (ls or 0):
            continue
        near = line_at(ls) + " " + line_at(ls + 1)
        if re.search(rf"\b(struct|class|union|enum)\s+{re.escape(name)}\b[^;()]*\{{", near):
            continue
        if re.search(rf"\btypedef\b[^;]*\b{re.escape(name)}\s*(\[[^\]]*\])?\s*;", near) or \
                re.search(rf"\busing\s+{re.escape(name)}\s*=", near):
            conn.execute("UPDATE nodes SET kind = 'Type', signature = ? WHERE id = ?",
                         (" ".join(line_at(ls).split())[:160], nid))
            stats["typed"] += 1
            continue
        _drop(conn, nid, qn)
        stats["phantom"] += 1

    # 2. ALL-CAPS "functions" nested in a function body are macro statements
    for nid, kind, name, qn, ls, le, _ in rows:
        if kind != "Function" or not _CAPS.match(name):
            continue
        encl = [f for f in funcs if f[0] != nid and f[4] < ls and (le or ls) <= f[5]]
        if encl:
            outer = min(encl, key=lambda f: f[5] - f[4])
            conn.execute("UPDATE edges SET source_qualified = ? WHERE source_qualified = ?", (outer[3], qn))
            _drop(conn, nid, qn)
            stats["loops"] += 1

    # 3. functions recorded under a definition macro's name
    for nid, kind, name, qn, ls, le, params in rows:
        if kind != "Function" or name not in DEF_MACROS:
            continue
        args = [a.strip() for a in (params or "").strip("() ").split(",") if a.strip()]
        if not args or not _IDENT.fullmatch(args[0]):
            continue
        new_name = args[0]
        new_qn = _unique_qn(conn, f"{file_path}::{new_name}")
        conn.execute("UPDATE nodes SET name = ?, qualified_name = ?, signature = ?, symbol = ?, extra = ? "
                     "WHERE id = ?", (new_name, new_qn, " ".join(line_at(ls).split())[:160], new_name,
                                       json.dumps({"cairn_cfix": "macro", "macro": name}), nid))
        _repoint(conn, qn, new_qn)
        stats["renamed"] += 1

    # 4. forward declarations alongside a definition of the same name
    rows = conn.execute("SELECT id, kind, name, qualified_name, line_start, line_end FROM nodes "
                        "WHERE file_path = ? AND kind = 'Function'", (file_path,)).fetchall()
    by_name: dict[str, list] = {}
    for r in rows:
        by_name.setdefault(r[2], []).append(r)
    for name, group in by_name.items():
        defs = [r for r in group if (r[5] or 0) > (r[4] or 0)]
        decls = [r for r in group if (r[5] or 0) <= (r[4] or 0) and line_at(r[4]).rstrip().endswith(";")]
        if not defs:
            continue
        for d in decls:
            _repoint(conn, d[3], defs[0][3])
            conn.execute("DELETE FROM nodes WHERE id = ?", (d[0],))
            stats["decls"] += 1

    # 5. file-scope variables and prototypes with no node
    have = {(r[0], r[1]) for r in conn.execute(
        "SELECT kind, name FROM nodes WHERE file_path = ?", (file_path,))}
    have_names = {n for _, n in have}
    for d in scan_declarations(source):
        kind, name, ls, le, text, mods = d[:6]
        if kind == "Function" and name in have_names:
            continue
        if kind == "Variable" and ("Variable", name) in have:
            continue
        qn = _unique_qn(conn, f"{file_path}::{name}" + (d[6] if kind == "Function" else ""))
        extra = {"cairn_cfix": "decl" if kind == "Function" else "var"}
        conn.execute(
            "INSERT INTO nodes (kind, name, qualified_name, file_path, line_start, line_end, language, "
            "params, modifiers, file_hash, extra, updated_at, signature, symbol) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (kind, name, qn, file_path, ls, le, language, d[6] if kind == "Function" else None,
             " ".join(mods) or None, file_hash, json.dumps(extra), now, text[:160], name))
        conn.execute("INSERT INTO edges (kind, source_qualified, target_qualified, file_path, line, "
                     "extra, updated_at) VALUES ('CONTAINS', ?, ?, ?, ?, ?, ?)",
                     (file_path, qn, file_path, ls, json.dumps({"cairn_cfix": True}), now))
        have.add((kind, name)); have_names.add(name)
        stats["added"] += 1
    return stats


def ensure(db_path, force: bool = False, quiet: bool = True) -> dict:
    """Repair every C/C++ file whose hash or this pass's version changed since
    the last repair. Fail-soft: a locked or read-only graph is left as is."""
    db_path = Path(db_path)
    if db_path.is_dir():
        db_path = db_path / ".code-review-graph" / "graph.db"
    total = dict(files=0, phantom=0, typed=0, loops=0, renamed=0, decls=0, added=0)
    try:
        conn = _connect(db_path)
    except sqlite3.Error:
        return total
    try:
        files = conn.execute(
            "SELECT n.file_path, n.file_hash, n.language, c.file_hash, c.version FROM nodes n "
            "LEFT JOIN cairn_cfix c ON c.file_path = n.file_path "
            f"WHERE n.kind = 'File' AND n.language IN ({','.join('?' * len(C_LANGS))})", C_LANGS).fetchall()
        for fp, fh, lang, done_hash, done_ver in files:
            if not force and done_hash == fh and done_ver == VERSION:
                continue
            st = fix_file(conn, fp, fh, lang)
            conn.execute("INSERT OR REPLACE INTO cairn_cfix VALUES (?, ?, ?, ?)", (fp, fh, VERSION, time.time()))
            total["files"] += 1
            for k, v in st.items():
                total[k] += v
        conn.commit()
    except sqlite3.Error as e:
        conn.rollback()
        if not quiet:
            print(f"cfix: {db_path}: {e}", file=sys.stderr)
    finally:
        conn.close()
    return total


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("target", help="graph.db or a repo/worktree root")
    ap.add_argument("--force", action="store_true", help="repair every C/C++ file, not only changed ones")
    a = ap.parse_args(argv)
    st = ensure(a.target, force=a.force, quiet=False)
    print(" ".join(f"{k}={v}" for k, v in st.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
