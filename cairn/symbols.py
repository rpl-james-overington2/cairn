#!/usr/bin/env python3
"""Stable identity for a code symbol, and the links that attach knowledge to it.

A symbol key is (repo, file, symbol) plus the body hash and commit it was read
at. The repo is the origin name, not a path, so the key survives worktrees,
clones on other machines and graph rebuilds (node ids do not). The body hash
is what makes a link checkable: when the body changes, a linked memory is
marked "changed since" rather than silently trusted.

Two writers use it:
  memories   a [cm] entry may carry "sym" (refs), "sk" (fact kind) and "ev"
             (evidence); the Stop hook links the stored memory to each ref
  findings   ticket-review's findings.py resolves a finding's file:line

    python -m cairn.symbols resolve REF [--cwd DIR]     JSON key for one ref
    python -m cairn.symbols links SYMBOL [--repo NAME]  linked memories, with status

Ref forms:  repo:path/to/file.cpp::name   path/to/file.cpp::name   path/to/file.cpp:LINE
            (a path is taken relative to --cwd, or the current directory)
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import Optional

FACT_KINDS = ("exec", "ownership", "sync", "lifetime", "contract", "name")
EVIDENCE = ("read", "ran", "named", "inferred")

SCHEMA = """
CREATE TABLE IF NOT EXISTS symbol_links (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    memory_id   INTEGER NOT NULL,
    repo        TEXT,
    file        TEXT,
    symbol      TEXT NOT NULL,
    kind        TEXT,
    line_start  INTEGER,
    line_end    INTEGER,
    body_hash   TEXT,
    commit_sha  TEXT,
    fact_kind   TEXT,
    evidence    TEXT,
    qualified   TEXT,
    created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (memory_id, repo, file, symbol)
);
CREATE INDEX IF NOT EXISTS idx_symbol_links_symbol ON symbol_links(symbol);
CREATE INDEX IF NOT EXISTS idx_symbol_links_file ON symbol_links(repo, file);
"""


def ensure_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    cols = {r[1] for r in conn.execute("PRAGMA table_info(symbol_links)")}
    if "qualified" not in cols:
        conn.execute("ALTER TABLE symbol_links ADD COLUMN qualified TEXT")
    if "deps" not in cols:
        conn.execute("ALTER TABLE symbol_links ADD COLUMN deps TEXT")


# --- configuration a fact depends on ------------------------------------------

_CONFIG_NAMES = re.compile(r"(opts?|conf(ig)?|board|settings)[\w-]*\.h$|^opt\.h$", re.I)
_SKIP_DIRS = {".git", ".worktrees", "build", "install", "log", ".code-review-graph", "node_modules", "test",
              "tests", "unittesting", "demos", "testhal", "doc", "docs"}


def config_root(path: str) -> Optional[str]:
    """The outermost checkout containing path: a consumer's own config headers
    shadow a library's, so a library fact is judged in the superproject."""
    root = repo_root(path)
    while root:
        sup = _git(root, "rev-parse", "--show-superproject-working-tree")
        if not sup:
            return root
        root = sup
    return None


@lru_cache(maxsize=64)
def _config_defs(root: str) -> dict:
    """{MACRO: [(path, value, guarded)]} from config-like headers under root.
    guarded: the define sits inside #ifndef MACRO (a default a project may
    override). A definition scan, not a compile: it can miss values built by
    include order or -D flags, and says so through 'unresolved'."""
    defs: dict = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS]
        for fn in filenames:
            if not _CONFIG_NAMES.search(fn):
                continue
            fp = os.path.join(dirpath, fn)
            try:
                text = Path(fp).read_text(errors="replace")
            except OSError:
                continue
            guard = []
            for line in text.splitlines():
                t = line.strip()
                m = re.match(r"#\s*if(n?)def\s+(\w+)", t)
                if m:
                    guard.append(m.group(2) if m.group(1) else None)
                    continue
                m = re.match(r"#\s*if\s+!\s*defined\s*\(?\s*(\w+)", t)   # lwIP opt.h style default
                if m:
                    guard.append(m.group(1))
                    continue
                if re.match(r"#\s*if\b", t):
                    guard.append(None)
                    continue
                if re.match(r"#\s*endif\b", t) and guard:
                    guard.pop()
                    continue
                m = re.match(r"#\s*define\s+(\w+)\s+(.*?)\s*(//.*|/\*.*)?$", t)
                if m:
                    defs.setdefault(m.group(1), []).append((fp, m.group(2).strip(), m.group(1) in guard))
    # A project's config header shadows a library's of the same name (the
    # project config dir comes first on the include path), so for each
    # basename keep only the shallowest copies. A convention, not a compile.
    depth = {}
    for found in defs.values():
        for fp, _v, _g in found:
            b = os.path.basename(fp)
            depth[b] = min(depth.get(b, 99), fp[len(root):].count(os.sep))
    return {k: [f for f in v if f[0][len(root):].count(os.sep) == depth[os.path.basename(f[0])]]
            for k, v in defs.items()}


def check_deps(deps, path: str) -> list[tuple]:
    """[(dep, status, detail)] for 'MACRO=value' dependencies, judged in the
    configuration around path. status: holds, DIFFERS, default (only a guarded
    default matches), unresolved."""
    root = config_root(path)
    out = []
    if not root:
        return [(d, "unresolved", "no checkout") for d in deps]
    defs = _config_defs(root)
    for d in deps:
        name, _, want = d.partition("=")
        name, want = name.strip(), want.strip()
        found = defs.get(name, [])
        hard = [f for f in found if not f[2]]
        soft = [f for f in found if f[2]]
        norm = lambda v: re.sub(r"\s+", "", v).strip("()")
        if hard:
            vals = {norm(f[1]) for f in hard}
            where = "; ".join(f"{os.path.relpath(f[0], root)} = {f[1]}" for f in hard[:3])
            if len(vals) > 1:
                out.append((d, "AMBIGUOUS", f"set differently in several headers, depends on include order: {where}"))
            elif norm(want) in vals:
                out.append((d, "holds", where))
            else:
                out.append((d, "DIFFERS", where))
        elif soft:
            vals = {norm(f[1]) for f in soft}
            out.append((d, "default" if norm(want) in vals else "DIFFERS",
                        f"only a default: {os.path.relpath(soft[0][0], root)} = {soft[0][1]}"))
        else:
            out.append((d, "unresolved", f"no #define {name} under {root}"))
    return out


def _qual(qn: Optional[str]) -> Optional[str]:
    """The overload-specific part of a graph qualified name: everything after
    the file path, signature included, disambiguator and whitespace removed
    (`Vector.at(size_type) const`). None for a span found by scanning."""
    if not qn:
        return None
    tail = qn.split("::", 1)[1] if "::" in qn else qn
    tail = re.sub(r":S[0-9a-f]+(:\d+)?$|:cfix\d+$", "", tail)
    return re.sub(r"\s+", "", tail)


# --- repo identity -----------------------------------------------------------

def _git(d, *args) -> str:
    try:
        r = subprocess.run(["git", "-C", str(d), *args], capture_output=True, text=True, timeout=20)
        return r.stdout.strip() if r.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


@lru_cache(maxsize=256)
def repo_root(path: str) -> Optional[str]:
    """Innermost git checkout containing path: a submodule, not its parent."""
    d = Path(path)
    d = d if d.is_dir() else d.parent
    top = _git(d, "rev-parse", "--show-toplevel")
    return top or None


@lru_cache(maxsize=256)
def repo_name(root: str) -> str:
    url = _git(root, "remote", "get-url", "origin")
    if url:
        return re.sub(r"\.git$", "", url.rstrip("/").rsplit("/", 1)[-1].rsplit(":", 1)[-1])
    return Path(root).name


def head_commit(root: str) -> Optional[str]:
    return _git(root, "rev-parse", "HEAD") or None


@lru_cache(maxsize=128)
def find_repo(name: str, cwd: Optional[str] = None) -> Optional[str]:
    """Local checkout of a repo by origin name: the current checkout first,
    then the usual clone roots."""
    if cwd:
        top = repo_root(cwd)
        if top and repo_name(top) == name:
            return top
    for base in (Path.home() / "Projects", Path("/mnt/ssd/Projects"),
                 Path.home() / ".cache" / "cairn" / "repos" / "robotics-plus"):
        cand = base / name
        if (cand / ".git").exists():
            return str(cand)
    try:
        from cairn.graph_fleet import discover_repos
        for r in discover_repos():
            if Path(r).name == name or repo_name(r) == name:
                return r
    except Exception:
        pass
    return None


# --- symbol spans ------------------------------------------------------------

def body_hash(path: str, ls: int, le: int) -> Optional[str]:
    """Hash of a span with whitespace normalised, so reformatting alone does
    not mark knowledge stale."""
    try:
        lines = Path(path).read_text(errors="replace").splitlines()
    except OSError:
        return None
    body = "\n".join(" ".join(l.split()) for l in lines[max(ls, 1) - 1:le] if l.strip())
    return hashlib.sha1(body.encode()).hexdigest()[:12] if body else None


def _graph_nodes(abs_path: str):
    """Nodes for one file from the nearest graph above it, or []."""
    try:
        from cairn import graph
        db = graph._find_graph_db(str(Path(abs_path).parent))
    except Exception:
        return []
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        stored = graph._graph_file_path(conn, abs_path, repo_root(abs_path) or str(Path(abs_path).parent))
        if not stored:
            return []
        return conn.execute(
            "SELECT name, kind, line_start, line_end, qualified_name FROM nodes "
            "WHERE file_path = ? AND kind != 'File'", (stored,)).fetchall()
    finally:
        conn.close()


def _scan_span(abs_path: str, name: str):
    """Span of a C-like definition by brace matching, for files with no graph."""
    try:
        from cairn.cfix import _strip
        text = _strip(Path(abs_path).read_text(errors="replace"))
    except OSError:
        return None
    lines = text.splitlines()
    pat = re.compile(rf"(^|[\s*&])({re.escape(name)})\s*\(")
    for i, l in enumerate(lines):
        if not pat.search(l) or l[:1].isspace():
            continue
        depth, started = 0, False
        for j in range(i, min(len(lines), i + 4000)):
            for ch in lines[j]:
                if ch == ";" and not started and depth == 0:
                    break
                if ch == "{":
                    depth += 1; started = True
                elif ch == "}":
                    depth -= 1
            else:
                if started and depth == 0:
                    first = i
                    # K&R / lwIP style puts the return type on the line above
                    # (err_t, then tcpip_input(...)); the graph span includes it.
                    if l.lstrip().startswith(name) and i > 0 and lines[i - 1].strip() \
                            and not lines[i - 1].rstrip().endswith((";", "}", "{", ")")):
                        first = i - 1
                    return ("Function", first + 1, j + 1)
                continue
            break
    return None


def resolve(ref: str, cwd: Optional[str] = None, qual: Optional[str] = None) -> Optional[dict]:
    """Key for a ref (see module doc). None when the file or symbol is not found.
    qual (a key's "qualified") picks one overload when several share the name."""
    cwd = cwd or os.getcwd()
    repo = None
    m = re.match(r"^([\w.\-]+):(?!:)(.+)$", ref)
    if m and "/" not in m.group(1) and not Path(cwd, m.group(1)).exists():
        repo, ref = m.group(1), m.group(2)
    name = line = None
    if "::" in ref:
        ref, name = ref.split("::", 1)
        name = name.split("(")[0].strip()
    else:
        mm = re.match(r"^(.*):(\d+)$", ref)
        if mm:
            ref, line = mm.group(1), int(mm.group(2))
    if repo:
        root = find_repo(repo, cwd)
        if not root:
            return None
        abs_path = str(Path(root, ref))
        if not Path(abs_path).is_file():
            # The main checkout may be on a branch without the file: take the
            # most recently changed worktree of the same repo that has it.
            wts = [l[9:] for l in _git(root, "worktree", "list", "--porcelain").splitlines()
                   if l.startswith("worktree ")]
            hits = [Path(w, ref) for w in wts if Path(w, ref).is_file()]
            if hits:
                abs_path = str(max(hits, key=lambda p: p.stat().st_mtime))
    else:
        abs_path = str(Path(cwd, ref)) if not os.path.isabs(ref) else ref
    if not Path(abs_path).is_file():
        return None
    root = repo_root(abs_path) or str(Path(abs_path).parent)
    rel = os.path.relpath(os.path.realpath(abs_path), os.path.realpath(root))

    nodes = _graph_nodes(abs_path)
    hit = None
    if name:
        cands = [n for n in nodes if n[0] == name or n[0].split("::")[-1] == name]
        if qual and cands:
            exact = [n for n in cands if _qual(n[4]) == qual]
            if not exact:
                return None                 # that overload is gone
            cands = exact
        if cands:
            hit = max(cands, key=lambda n: ((n[3] or 0) - (n[2] or 0), n[1] != "Class"))
        else:
            span = _scan_span(abs_path, name)
            if span:
                hit = (name, span[0], span[1], span[2], None)
    elif line:
        cands = [n for n in nodes if (n[2] or 0) <= line <= (n[3] or n[2] or 0)]
        if cands:
            hit = min(cands, key=lambda n: (n[3] or 0) - (n[2] or 0))
    if not hit:
        return None
    nm, kind, ls, le = hit[0], hit[1], hit[2] or 1, hit[3] or hit[2] or 1
    return dict(repo=repo_name(root), file=rel, symbol=nm, kind=kind, line_start=ls,
                line_end=le, body_hash=body_hash(abs_path, ls, le), commit=head_commit(root),
                path=abs_path, qualified=_qual(hit[4]))


# --- links -------------------------------------------------------------------

def link_memory(conn: sqlite3.Connection, memory_id: int, refs, fact_kind: Optional[str] = None,
                evidence: Optional[str] = None, cwd: Optional[str] = None,
                read_spans=None, deps=None) -> int:
    """Attach a stored memory to each ref it names. Unresolvable refs are
    skipped. Evidence defaults to 'read' when read_spans (path, ls, le) cover
    the symbol, else 'named'."""
    ensure_schema(conn)
    if isinstance(refs, str):
        refs = [refs]
    fk = fact_kind if fact_kind in FACT_KINDS else None
    n = 0
    for ref in refs or []:
        key = resolve(str(ref), cwd)
        if not key:
            continue
        ev = evidence if evidence in EVIDENCE else None
        if not ev:
            ev = "named"
            for p, a, b in read_spans or []:
                if os.path.realpath(p) == os.path.realpath(key["path"]) and a <= key["line_end"] and b >= key["line_start"]:
                    ev = "read"
                    break
        conn.execute(
            "INSERT OR REPLACE INTO symbol_links (memory_id, repo, file, symbol, kind, line_start, "
            "line_end, body_hash, commit_sha, fact_kind, evidence, qualified, deps) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (memory_id, key["repo"], key["file"], key["symbol"], key["kind"], key["line_start"],
             key["line_end"], key["body_hash"], key["commit"], fk, ev, key.get("qualified"),
             json.dumps(list(deps)) if deps else None))
        n += 1
    return n


def links_for(conn: sqlite3.Connection, symbol: str, repo: Optional[str] = None,
              current: Optional[dict] = None) -> list[dict]:
    """Linked memories for a symbol, newest first, each with a status:
    'current' (body hash matches `current`), 'changed' (it does not), or
    'unchecked' (no current key to compare)."""
    ensure_schema(conn)
    sql = ("SELECT l.memory_id, l.repo, l.file, l.symbol, l.body_hash, l.commit_sha, l.fact_kind, "
           "l.evidence, l.created_at, m.type, m.topic, m.content, m.archived_reason, l.qualified, l.deps "
           "FROM symbol_links l JOIN memories m ON m.id = l.memory_id "
           "WHERE l.symbol = ? AND m.deleted_at IS NULL")
    args = [symbol]
    if repo:
        sql += " AND l.repo = ?"
        args.append(repo)
    out = []
    for r in conn.execute(sql + " ORDER BY l.created_at DESC", args).fetchall():
        d = dict(zip(("memory_id", "repo", "file", "symbol", "body_hash", "commit", "fact_kind",
                      "evidence", "created_at", "type", "topic", "content", "archived", "qualified",
                      "deps"), r))
        d["deps"] = json.loads(d["deps"]) if d["deps"] else []
        if current and current.get("file") == d["file"] and current.get("repo") == d["repo"]:
            d["status"] = "current" if current.get("body_hash") == d["body_hash"] else "changed"
        else:
            d["status"] = "unchecked"
        out.append(d)
    return out


def _cairn_db() -> str:
    home = os.environ.get("CAIRN_HOME", "/mnt/ssd/Projects/cairn")
    return os.path.join(home, "cairn", "cairn.db")


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Symbol keys and symbol-linked knowledge")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("resolve"); r.add_argument("ref"); r.add_argument("--cwd")
    r.add_argument("--qual", help="a key's 'qualified' value, to pick one overload")
    l = sub.add_parser("links"); l.add_argument("symbol"); l.add_argument("--repo")
    c = sub.add_parser("config", help="check MACRO=value dependencies in the configuration around a path")
    c.add_argument("path"); c.add_argument("deps", nargs="+")
    a = ap.parse_args(argv)
    if a.cmd == "resolve":
        key = resolve(a.ref, a.cwd, a.qual)
        if not key:
            print(json.dumps({"error": f"not resolved: {a.ref}"}))
            return 1
        print(json.dumps(key))
        return 0
    if a.cmd == "config":
        for dep, status, detail in check_deps(a.deps, a.path):
            print(f"{status:10} {dep:40} {detail}")
        return 0
    conn = sqlite3.connect(_cairn_db())
    for d in links_for(conn, a.symbol, a.repo):
        print(json.dumps(d))
    return 0


if __name__ == "__main__":
    sys.exit(main())
