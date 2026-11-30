#!/usr/bin/env python3
"""Cross-repo links between the per-worktree code graphs of one review.

code-review-graph builds one graph per repo and records no edge that leaves
it. A review checks out several repos at known commits, so the links between
them can be worked out once and stored beside the review:

    packages   ROS packages (package.xml), include roots and Python packages
    messages   .msg/.srv/.action/.proto types and their fields
    bindings   topics, services, actions and parameters bound by a string
    xedges     links that cross a repo boundary:
                 INCLUDES / IMPORTS  a file uses another repo's header or module
                 USES_MSG / USES_FIELD  a file uses another repo's message, field
                 CALLS      a call resolved to another repo's function
                 INHERITS   a class derives from another repo's class
                 HOOK       a base class in one repo calls a method its
                            derived class defines in another (CRTP, virtual)
                 TOPIC / SERVICE / ACTION  two repos bind the same name

Every CALLS link carries how it was resolved (`via`): `typed` when the
receiver's declared type names a class, `inherited`, `import` for a Python name
imported from the provider, `include` when the only definition reachable
through the caller file's includes is in one repo. Calls that stay ambiguous
are counted, never linked.

    python -m cairn.workspace build MANIFEST [--out DB]
    python -m cairn.workspace impact DB [--manifest MANIFEST]
    python -m cairn.workspace callers DB SYMBOL
    python -m cairn.workspace uses DB NAME
    python -m cairn.workspace summary DB
"""
from __future__ import annotations

try:
    import pysqlite3 as sqlite3  # type: ignore[import-untyped]
except ImportError as _pysqlite_err:  # pragma: no cover
    import os as _os
    if _os.environ.get("CAIRN_ALLOW_STDLIB_SQLITE") == "1":
        import sqlite3  # opt-in; stdlib may corrupt WAL DBs under concurrent multi-version access
    else:
        raise ImportError(
            "cairn requires pysqlite3 (stdlib sqlite3 can corrupt WAL DBs under concurrent"
            " multi-version access). Install pysqlite3-binary, or set CAIRN_ALLOW_STDLIB_SQLITE=1."
        ) from _pysqlite_err

import json
import os
import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

SCHEMA = """
CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE repos(repo TEXT PRIMARY KEY, role TEXT, sha TEXT, wt TEXT,
                   base_sha TEXT, base_wt TEXT);
CREATE TABLE packages(name TEXT, repo TEXT, kind TEXT, path TEXT);
CREATE TABLE messages(pkg TEXT, name TEXT, kind TEXT, repo TEXT, path TEXT);
CREATE TABLE fields(pkg TEXT, msg TEXT, section TEXT, type TEXT, name TEXT,
                    repo TEXT, path TEXT, line INTEGER);
CREATE TABLE bindings(repo TEXT, kind TEXT, name TEXT, type TEXT, path TEXT,
                      line INTEGER, symbol TEXT);
CREATE TABLE xedges(kind TEXT, via TEXT, src_repo TEXT, src_path TEXT, src_line INTEGER,
                    src_symbol TEXT, dst_repo TEXT, dst_path TEXT, dst_line INTEGER,
                    dst_symbol TEXT, name TEXT, dst_class TEXT);
CREATE TABLE stats(repo TEXT, key TEXT, value INTEGER);
CREATE TABLE changed(repo TEXT, qn TEXT, path TEXT, line INTEGER);
CREATE INDEX idx_x_dst ON xedges(dst_repo, dst_symbol);
CREATE INDEX idx_x_name ON xedges(name);
"""

CPP_EXTS = {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx"}
PY_EXTS = {".py"}
SKIP_PARTS = {"build", "install", "log", ".worktrees", ".code-review-graph", "node_modules"}
# Names too common to link on name alone; a typed or imported call still links.
GENERIC = {"get", "set", "run", "start", "stop", "init", "reset", "update", "size", "begin", "end",
           "empty", "clear", "push_back", "data", "value", "load", "store", "close", "open", "read",
           "write", "find", "insert", "erase", "front", "back", "count", "at", "c_str", "str",
           "append", "join", "wait", "next", "main", "setup", "spin", "publish", "shutdown",
           "lock", "unlock", "signal", "notify", "create", "destroy", "process", "handle"}
TEST_PATH = re.compile(r"(^|/)(unit)?tests?(/|_)|(^|/)(mock|stub|fake)s?(/|_)|unittesting/")
NOT_TYPES = {"return", "else", "case", "new", "delete", "throw", "auto", "const", "static",
             "using", "typedef", "goto", "sizeof", "co_return", "co_await", "in", "and", "or", "not"}
WRAPPERS = ("unique_ptr", "shared_ptr", "weak_ptr", "optional", "reference_wrapper", "atomic",
            "Ptr", "SharedPtr", "UniquePtr")


def snake(name):
    s = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", name)
    return re.sub(r"(?<=[a-z0-9])([A-Z])", r"_\1", s).lower()


def last(name):
    """Last component of a namespaced class name (UGV.Config.Node -> Node)."""
    return re.split(r"::|\.", name or "")[-1]


def sym_key(qn):
    """Symbol without path or signature: one key for a declaration and its
    definition, for overloads, and for the same file vendored in two repos."""
    return qn.split("::", 1)[-1].split("(", 1)[0]


def one_symbol(hits):
    """One (repo, node) per repo when every hit names the same symbol, else []."""
    if len({(n["parent"] or "", n["name"].split("(", 1)[0]) for _r, n in hits}) != 1:
        return []
    per = {}
    for rp, n in hits:
        per.setdefault(rp, (rp, n))
    return list(per.values())


def field_access(field):
    """A message field read or written: msg.f, msg->f, protobuf set_f()/has_f(),
    a Python keyword f=, or a nanopb tag Msg_f_tag."""
    f = re.escape(field)
    return re.compile(r"(?:\.|->)(?:set_|mutable_|has_|clear_|add_)?" + f + r"\b|\b" + f
                      + r"\s*=(?!=)|_" + f + r"_tag\b")


def bare(target):
    """Bare function name from a graph target or qualified name."""
    t = target.split("::", 1)[-1] if "/" in target.split("::", 1)[0] else target
    t = t.split("(", 1)[0]
    t = re.sub(r"<.*$", "", t)
    return re.split(r"::|\.|->", t)[-1].strip()


# ---------------------------------------------------------------- one repo

class Repo:
    def __init__(self, repo, role, wt, sha, base_sha=None, base_wt=None):
        self.repo, self.role, self.sha = repo, role, sha
        self.wt = Path(wt)
        self.base_sha, self.base_wt = base_sha, base_wt
        self.roots = sorted({str(self.wt), os.path.realpath(self.wt)}, key=len, reverse=True)
        self._text = {}
        self.files = self._ls_files()
        self._load_graph()

    def rel(self, path):
        for r in self.roots:
            if path.startswith(r + "/"):
                return path[len(r) + 1:]
        return path

    def relq(self, qn):
        path, _, sym = qn.partition("::")
        return f"{self.rel(path)}::{sym}" if sym else self.rel(path)

    def _ls_files(self):
        r = subprocess.run(["git", "-C", str(self.wt), "ls-files"], capture_output=True, text=True)
        out = r.stdout.splitlines() if r.returncode == 0 else [
            str(p.relative_to(self.wt)) for p in self.wt.rglob("*") if p.is_file()]
        return [f for f in out if not (set(Path(f).parts) & SKIP_PARTS)]

    def text(self, rel):
        if rel not in self._text:
            try:
                self._text[rel] = (self.wt / rel).read_text(errors="ignore")
            except OSError:
                self._text[rel] = ""
        return self._text[rel]

    def _load_graph(self):
        db = self.wt / ".code-review-graph" / "graph.db"
        self.nodes, self.edges = [], []
        self.by_qn, self.qns = {}, set()
        self.funcs, self.classes, self.by_file = defaultdict(list), defaultdict(list), defaultdict(list)
        if not db.exists():
            return
        try:                                    # C/C++ node repair, incremental
            from cairn import cfix
            cfix.ensure(db)
        except Exception:
            pass
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        for qn, name, kind, fp, ls, le, parent, params in con.execute(
                "SELECT qualified_name, name, kind, file_path, line_start, line_end, parent_name,"
                " params FROM nodes WHERE kind IN ('Class','Function','Type','Test')"):
            self.nodes.append(dict(qn=self.relq(qn), name=name, kind=kind, path=self.rel(fp),
                                   ls=ls or 0, le=le or ls or 0, parent=last(parent) or None,
                                   params=params or ""))
        for kind, src, tgt, fp, line, extra, tier in con.execute(
                "SELECT kind, source_qualified, target_qualified, file_path, line, extra,"
                " confidence_tier FROM edges WHERE kind IN ('CALLS','IMPORTS_FROM','INHERITS')"):
            try:
                ex = json.loads(extra or "{}")
            except ValueError:
                ex = {}
            self.edges.append(dict(kind=kind, src=self.relq(src), tgt=tgt, path=self.rel(fp),
                                   line=line or 0, extra=ex, tier=tier))
        con.close()
        self.by_qn = {n["qn"]: n for n in self.nodes}
        self.qns = set(self.by_qn)
        self.funcs = defaultdict(list)     # bare name -> nodes
        self.classes = defaultdict(list)   # class name -> nodes
        for n in self.nodes:
            if n["kind"] in ("Function", "Test"):
                self.funcs[n["name"].split("(", 1)[0]].append(n)
            elif n["kind"] in ("Class", "Type"):
                self.classes[n["name"]].append(n)
        self.by_file = defaultdict(list)
        for n in self.nodes:
            self.by_file[n["path"]].append(n)

    def enclosing(self, path, line):
        best = None
        for n in self.by_file.get(path, ()):
            if n["ls"] <= line <= n["le"] and (best is None or n["le"] - n["ls"] < best["le"] - best["ls"]):
                best = n
        return best

    def code_files(self, exts):
        return [f for f in self.files if Path(f).suffix.lower() in exts]


# ---------------------------------------------------------------- interface facts

FIELD = re.compile(r"^\s*([A-Za-z][\w/]*(?:\[[^\]]*\])?(?:<=\d+)?)\s+([A-Za-z_]\w*)\s*(=\s*\S.*?)?\s*(?:#.*)?$")
PROTO_MSG = re.compile(r"^\s*message\s+(\w+)\s*\{")
PROTO_FIELD = re.compile(r"^\s*(?:repeated\s+|optional\s+)?([\w.]+)\s+(\w+)\s*=\s*\d+")
BIND = re.compile(
    r"\b(create_publisher|create_subscription|create_service|create_client|create_server|"
    r"ActionServer|ActionClient|declare_parameter|get_parameter)\b\s*(?:<\s*([^;(){}]+?)\s*>)?"
    r"\s*\(\s*((?:[^\"'();]+?,\s*){0,2})[\"']([^\"'\n]+)[\"']")
BIND_KIND = {"create_publisher": "pub", "create_subscription": "sub", "create_service": "srv",
             "create_client": "client", "create_server": "action_server",
             "ActionServer": "action_server", "ActionClient": "action_client",
             "declare_parameter": "param", "get_parameter": "param"}
PAIRS = {("pub", "sub"): "TOPIC", ("srv", "client"): "SERVICE",
         ("action_server", "action_client"): "ACTION", ("action_server", "client"): "ACTION"}


def packages_of(r):
    out = []
    for f in r.files:
        p = Path(f)
        if p.name == "package.xml":
            m = re.search(r"<name>\s*([^<\s]+)", r.text(f))
            if m:
                out.append((m.group(1), "ros", str(p.parent)))
        elif p.name == "__init__.py" and len(p.parts) >= 2:
            parent = p.parent
            if not (r.wt / parent.parent / "__init__.py").exists():
                out.append((parent.name, "python", str(parent)))
        elif len(p.parts) >= 3 and p.parts[-3] == "include" and p.suffix in CPP_EXTS:
            out.append((p.parts[-2], "include", str(Path(*p.parts[:-1]))))
    return sorted(set(out))


def ros_pkg_for(r, rel, pkgs):
    best = None
    for name, kind, path in pkgs:
        if kind == "ros" and (path == "." or rel.startswith(path + "/")):
            if best is None or len(path) > len(best[1]):
                best = (name, path)
    return best[0] if best else None


def messages_of(r, pkgs):
    msgs, fields = [], []
    for f in r.files:
        ext = Path(f).suffix
        if ext in (".msg", ".srv", ".action"):
            pkg = ros_pkg_for(r, f, pkgs) or r.repo
            name = Path(f).stem
            msgs.append((pkg, name, ext[1:], f))
            sections = {".msg": ["msg"], ".srv": ["request", "response"],
                        ".action": ["goal", "result", "feedback"]}[ext]
            sec = 0
            for i, line in enumerate(r.text(f).splitlines(), 1):
                if line.strip().startswith("---"):
                    sec = min(sec + 1, len(sections) - 1)
                    continue
                m = FIELD.match(line)
                if m and not line.lstrip().startswith("#"):
                    fields.append((pkg, name, sections[sec], m.group(1), m.group(2), f, i))
        elif ext == ".proto":
            text = r.text(f)
            pm = re.search(r"^\s*package\s+([\w.]+)\s*;", text, re.M)
            pkg = pm.group(1) if pm else r.repo
            stack, depth = [], 0
            for i, line in enumerate(text.splitlines(), 1):
                m = PROTO_MSG.match(line)
                if m:
                    stack.append((m.group(1), depth))
                    msgs.append((pkg, m.group(1), "proto", f))
                elif stack:
                    fm = PROTO_FIELD.match(line)
                    if fm and fm.group(1) not in ("message", "enum", "oneof", "option", "reserved"):
                        fields.append((pkg, stack[-1][0], "proto", fm.group(1), fm.group(2), f, i))
                depth += line.count("{") - line.count("}")
                while stack and depth <= stack[-1][1]:
                    stack.pop()
    return msgs, fields


def bindings_of(r):
    out = []
    for f in r.code_files(CPP_EXTS | PY_EXTS):
        text = r.text(f)
        if not any(k in text for k in BIND_KIND):
            continue
        for m in BIND.finditer(text):
            name = m.group(4)
            if len(name.strip("/")) < 2:
                continue
            typ = m.group(2) or ""
            if not typ and m.group(3) and Path(f).suffix == ".py":
                args = [a.strip() for a in m.group(3).split(",") if a.strip()]
                typ = next((a for a in reversed(args) if re.match(r"^[A-Z][\w.]*$", a.split(".")[-1])), "")
            typ = re.split(r"::|\.", typ.strip())[-1] if typ else ""
            line = text.count("\n", 0, m.start()) + 1
            enc = r.enclosing(f, line)
            out.append((BIND_KIND[m.group(1)], name, typ, f, line, enc["qn"] if enc else ""))
    return out


CLASS_DECL = re.compile(r"^\s*(?:template\s*<[^;{]*>\s*)?(?:class|struct)\s+(?:\w+\s+)*?(\w+)"
                        r"\s*(?:final\s*)?:\s*([^{;]+)\{", re.M)
PY_CLASS = re.compile(r"^\s*class\s+(\w+)\s*\(([^)]*)\)\s*:", re.M)


def _split_top(text):
    parts, depth, cur = [], 0, ""
    for ch in text:
        depth += ch == "<"
        depth -= ch == ">"
        if ch == "," and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    return parts + [cur]


def inheritance_text(r):
    """INHERITS rows from class heads, for the bases the extractor leaves out
    (qualified and templated ones such as rpl::ros2::Handler<Derived, P>)."""
    out = []
    for f in r.code_files(CPP_EXTS | PY_EXTS):
        text = r.text(f)
        pat = PY_CLASS if f.endswith(".py") else CLASS_DECL
        for m in pat.finditer(text):
            line = text.count("\n", 0, m.start()) + 1
            for b in _split_top(m.group(2)):
                b = re.sub(r"\b(public|protected|private|virtual)\b", "", b).strip()
                b = re.sub(r"<.*$", "", b, flags=re.S).strip()
                if b and re.match(r"^[\w:.]+$", b) and b not in ("object",):
                    out.append(dict(kind="INHERITS", src=f"{f}::{m.group(1)}", tgt=b, path=f,
                                    line=line, extra={}, tier=None))
    return out


# ---------------------------------------------------------------- linking

class Workspace:
    def __init__(self, repos):
        self.repos = {r.repo: r for r in repos}
        self.pkgs = {r.repo: packages_of(r) for r in repos}
        self.provider = defaultdict(set)          # package name -> repos
        for repo, ps in self.pkgs.items():
            for name, _kind, _path in ps:
                self.provider[name].add(repo)
        self.msgs, self.fields = {}, {}
        for r in repos:
            self.msgs[r.repo], self.fields[r.repo] = messages_of(r, self.pkgs[r.repo])
        self.msg_index = defaultdict(list)        # (pkg, Name) and Name -> (repo, path, kind)
        self.msg_by_stem = {}                     # (pkg, snake stem) -> Name
        for repo, ms in self.msgs.items():
            for pkg, name, kind, path in ms:
                self.msg_index[(pkg, name)].append((repo, path, kind))
                self.msg_index[name].append((repo, path, kind, pkg))
                self.msg_by_stem[(pkg, snake(name))] = name
                self.msg_by_stem[(pkg, name)] = name
        self.headers = defaultdict(set)           # path suffix (2+ parts) -> (repo, path)
        self.basenames = defaultdict(set)
        for r in repos:
            for f in r.code_files(CPP_EXTS):
                parts = Path(f).parts
                self.basenames[parts[-1]].add((r.repo, f))
                for k in range(2, min(len(parts), 4) + 1):
                    self.headers["/".join(parts[-k:])].add((r.repo, f))
        self.x = []
        self.dst_class = {}   # (repo, qn) -> class of a linked member, for matching a definition
        for r in repos:
            for n in r.nodes:
                if n["parent"]:
                    self.dst_class[(r.repo, n["qn"])] = n["parent"]
        self.stats = defaultdict(lambda: defaultdict(int))

    def add(self, kind, via, src_repo, src_path, src_line, src_symbol, dst_repo, dst_path,
            dst_line, dst_symbol, name):
        self.x.append((kind, via, src_repo, src_path, src_line, src_symbol or "", dst_repo,
                       dst_path, dst_line, dst_symbol or "", name))

    # -- includes and imports

    def resolve_include(self, repo, target):
        """(repo, path) of another repo's header named by an include target."""
        if "/" in target:
            hits = {h for h in self.headers.get(target, ()) if h[0] != repo}
            own = {h for h in self.headers.get(target, ()) if h[0] == repo}
        else:
            hits = {h for h in self.basenames.get(target, ()) if h[0] != repo}
            own = {h for h in self.basenames.get(target, ()) if h[0] == repo}
        if own or not hits or len({h[1] for h in hits}) != 1:
            return []
        return sorted(hits)   # one repo, or the same path vendored in several

    def link_includes(self):
        """INCLUDES/IMPORTS/USES_MSG from import edges; returns reachable map."""
        reach = {}
        for repo, r in self.repos.items():
            own_inc = defaultdict(set)
            files_reach = defaultdict(set)
            for e in r.edges:
                if e["kind"] != "IMPORTS_FROM":
                    continue
                t, f = e["tgt"], e["path"]
                mod = e["extra"].get("python_module")
                if mod or Path(f).suffix == ".py":
                    self._link_python_import(r, e, mod or t)
                    continue
                m = re.match(r"^(\w+)/(msg|srv|action)/(?:detail/)?(\w+?)(?:__\w+)?\.hp?p?$", t)
                if m and repo not in self.provider.get(m.group(1), {repo}):
                    self._link_msg(r, f, e["line"], m.group(1), m.group(3), "include")
                    continue
                if t.endswith(".pb.h"):
                    proto = Path(t).name[:-5] + ".proto"
                    hits = {(rp, p) for rp, p in self._files_named(proto) if rp != repo}
                    if len({h[0] for h in hits}) == 1:
                        rp, p = sorted(hits)[0]
                        self.add("INCLUDES", "proto", repo, f, e["line"], e["src"], rp, p, 0, "", proto)
                        files_reach[f].add(rp)
                    continue
                hits = self.resolve_include(repo, t)
                if hits:
                    for hit in hits:
                        self.add("INCLUDES", "path" if "/" in t else "basename", repo, f, e["line"],
                                 e["src"], hit[0], hit[1], 0, "", t)
                        files_reach[f].add(hit[0])
                else:
                    own = self.headers.get(t) if "/" in t else self.basenames.get(t)
                    for rp, p in own or ():
                        if rp == repo:
                            own_inc[f].add(p)
            # one level of the repo's own headers, and the file's own header
            for f in list(files_reach) + list(own_inc):
                for h in own_inc.get(f, ()):
                    files_reach[f] |= files_reach.get(h, set())
            for f in r.code_files(CPP_EXTS):
                stem = str(Path(f).with_suffix(""))
                for ext in (".h", ".hpp", ".hh"):
                    hdr = Path(stem + ext).name
                    for rp, p in self.basenames.get(hdr, ()):
                        if rp == repo:
                            files_reach[f] |= files_reach.get(p, set())
            reach[repo] = files_reach
        return reach

    def _files_named(self, name):
        return [(repo, f) for repo, r in self.repos.items() for f in r.files if Path(f).name == name]

    def _link_msg(self, r, path, line, pkg, stem, via):
        name = self.msg_by_stem.get((pkg, stem))
        if not name:
            return
        for rp, mp, _kind in self.msg_index[(pkg, name)]:
            if rp != r.repo:
                enc = r.enclosing(path, line)
                self.add("USES_MSG", via, r.repo, path, line, enc["qn"] if enc else "",
                         rp, mp, 0, f"{pkg}/{name}", name)

    def _python_names(self, r, path, line):
        lines = r.text(path).splitlines()
        if not 0 < line <= len(lines):
            return None, []
        chunk = lines[line - 1]
        k = line
        while "(" in chunk and ")" not in chunk and k < len(lines):
            chunk += " " + lines[k]
            k += 1
        m = re.match(r"\s*from\s+([\w.]+)\s+import\s+\(?([^)#]*)", chunk)
        if m:
            names = [n.strip().split(" as ")[0].strip() for n in m.group(2).split(",")]
            return m.group(1), [n for n in names if re.match(r"^\w+$", n)]
        m = re.match(r"\s*import\s+([\w.]+)", chunk)
        return (m.group(1), []) if m else (None, [])

    def _link_python_import(self, r, e, module):
        mod, names = self._python_names(r, e["path"], e["line"])
        mod = mod or module
        top = mod.split(".")[0]
        providers = self.provider.get(top, set()) - {r.repo}
        if not providers or r.repo in self.provider.get(top, set()):
            return
        r.py_imports = getattr(r, "py_imports", defaultdict(dict))
        parts = mod.split(".")
        if len(parts) >= 2 and parts[1] in ("msg", "srv", "action"):
            for n in names:
                self._link_msg(r, e["path"], e["line"], top, n, "import")
            return
        for rp in providers:
            pr = self.repos[rp]
            cand = [f for f in pr.files if f.endswith("/".join(parts) + ".py")
                    or f.endswith("/".join(parts) + "/__init__.py")]
            dst = cand[0] if cand else ""
            self.add("IMPORTS", "package", r.repo, e["path"], e["line"], e["src"], rp, dst, 0, "", mod)
            for n in names:
                r.py_imports[e["path"]][n] = (rp, parts)

    # -- calls

    def type_of(self, r, path, receiver, src_qn):
        recv = re.split(r"\.|->", receiver)[-1].strip()
        if not re.match(r"^[A-Za-z_]\w*$", recv) or recv in ("this", "self"):
            return None
        texts = []
        enc = r.by_qn.get(src_qn)
        if enc:
            body = r.text(path).splitlines()[max(enc["ls"] - 1, 0):enc["le"]]
            texts.append(enc["params"] + "\n" + "\n".join(body))
            cls = enc.get("parent")
            for c in r.classes.get(cls or "", ()):
                texts.append("\n".join(r.text(c["path"]).splitlines()[max(c["ls"] - 1, 0):c["le"]]))
        stem = str(Path(path).with_suffix(""))
        for ext in (".h", ".hpp", ".hh"):
            for _rp, p in self.basenames.get(Path(stem + ext).name, ()):
                if _rp == r.repo:
                    texts.append(r.text(p))
        texts.append(r.text(path))
        pat = re.compile(
            r"([A-Za-z_][\w:]*(?:\s*<[^;{}()]*?>)?)\s*(?:const\s*)?[&*]*\s*(?:const\s+)?\b"
            + re.escape(recv) + r"\b\s*(?:[;=({\[,)]|$)", re.M)
        for t in texts:
            for m in pat.finditer(t):
                typ = m.group(1).strip()
                head = re.split(r"\s*<", typ, 1)[0].split("::")[-1]
                if head in NOT_TYPES or head == recv:
                    continue
                inner = re.search(r"<\s*([\w:]+)", typ)
                if head in WRAPPERS and inner:
                    return inner.group(1).split("::")[-1]
                return head
        return None

    def link_calls(self, reach):
        methods = defaultdict(list)   # name -> [(repo, node)]
        frees = defaultdict(list)
        for repo, r in self.repos.items():
            for name, ns in r.funcs.items():
                for n in ns:
                    (methods if n["parent"] else frees)[name].append((repo, n))
        bases = self.link_inherits(reach)
        for repo, r in self.repos.items():
            st = self.stats[repo]
            py_imports = getattr(r, "py_imports", {})
            for e in r.edges:
                if e["kind"] != "CALLS" or e["tgt"] in r.qns or e["tier"] == "EXTRACTED":
                    continue
                st["calls_unresolved"] += 1
                name = bare(e["tgt"])
                if not name or re.match(r"^[A-Z][A-Z0-9_]+$", name):
                    continue   # empty, or an all-caps macro the extractor read as a call
                cands = [(rp, n) for rp, n in methods.get(name, []) + frees.get(name, []) if rp != repo]
                if not TEST_PATH.search(e["path"]):
                    cands = [c for c in cands if not TEST_PATH.search(c[1]["path"])] or cands
                if not cands:
                    st["calls_external"] += 1
                    continue
                recv = (e["extra"] or {}).get("receiver") or ""
                if recv in ("this", "self", "(*this)"):
                    recv = ""   # a member call on the object itself: its own or a base class
                link, via = [], None
                if Path(e["path"]).suffix == ".py":
                    imp = py_imports.get(e["path"], {})
                    key = recv.split(".")[0] if recv else name
                    if key in imp:
                        rp = imp[key][0]
                        hits = [(p, n) for p, n in cands if p == rp]
                        link, via = one_symbol(hits), "import"
                else:
                    typ = self.type_of(r, e["path"], recv, e["src"]) if recv else None
                    if typ:
                        if r.classes.get(typ):
                            st["calls_local_type"] += 1
                            continue
                        hits = [(p, n) for p, n in cands if n["parent"] == typ]
                        link, via = one_symbol(hits), "typed"
                    elif not recv:
                        enc = r.by_qn.get(e["src"])
                        for base_repo, base_cls in bases.get((repo, enc["parent"] if enc else None), ()):
                            hits = [(p, n) for p, n in cands if p == base_repo and n["parent"] == base_cls]
                            link, via = one_symbol(hits), "inherited"
                            if link:
                                break
                    if not link and not r.funcs.get(name) and name not in GENERIC:
                        reachable = reach.get(repo, {}).get(e["path"], set())
                        hits = [(p, n) for p, n in cands if p in reachable]
                        if recv:
                            text = r.text(e["path"])
                            hits = [(p, n) for p, n in hits if n["parent"]
                                    and re.search(r"\b" + re.escape(n["parent"]) + r"\b", text)]
                        link, via = one_symbol(hits), "include"
                if not link:
                    st["calls_local" if r.funcs.get(name) else "calls_ambiguous"] += 1
                    continue
                st[f"calls_linked_{via}"] += 1
                for rp, n in link:
                    self.add("CALLS", via, repo, e["path"], e["line"], e["src"], rp, n["path"],
                             n["ls"], n["qn"], name)

    def link_inherits(self, reach):
        """Cross-repo INHERITS, then the HOOK calls a base makes into its derived class."""
        bases = defaultdict(list)     # (repo, derived class) -> [(repo, base class)]
        for repo, r in self.repos.items():
            seen = set()
            for e in r.edges + inheritance_text(r):
                if e["kind"] != "INHERITS":
                    continue
                base = re.split(r"::|\.", re.sub(r"<.*$", "", e["tgt"].split("::")[-1]))[-1]
                key = (e["src"].split("::")[-1], base)
                if not base or r.classes.get(base) or key in seen:
                    continue
                seen.add(key)
                prov = [(rp, c) for rp, other in self.repos.items() if rp != repo
                        for c in other.classes.get(base, ())]
                reachable = reach.get(repo, {}).get(e["path"], set())
                py = e["path"].endswith(".py")
                prov = [(rp, c) for rp, c in prov if c["path"].endswith(".py") == py]
                if py:   # a Python base must be imported from the provider
                    imp = getattr(r, "py_imports", {}).get(e["path"], {})
                    near = [p for p in prov if base in imp and p[0] == imp[base][0]]
                else:
                    near = [p for p in prov if p[0] in reachable]
                picked = one_symbol(near)
                derived = last(e["src"].split("::")[-1])
                for rp, c in picked:
                    bases[(repo, derived)].append((rp, base))
                    self.add("INHERITS", "import" if py else "include", repo, e["path"],
                             e["line"], e["src"], rp, c["path"], c["ls"], c["qn"], base)
        for (drepo, derived), bl in bases.items():
            dr = self.repos[drepo]
            mine = {n["name"].split("(", 1)[0]: n for n in dr.nodes if n["parent"] == derived}
            for brepo, base in bl:
                br = self.repos[brepo]
                for e in br.edges:
                    if e["kind"] != "CALLS" or e["tgt"] in br.qns:
                        continue
                    enc = br.by_qn.get(e["src"])
                    if not enc or enc["parent"] != base:
                        continue
                    n = mine.get(bare(e["tgt"]))
                    if n:
                        self.add("HOOK", "derived", brepo, e["path"], e["line"], e["src"], drepo,
                                 n["path"], n["ls"], n["qn"], n["name"].split("(", 1)[0])
        return bases

    # -- messages, fields, bindings

    def link_message_text(self):
        """Message types named in code (pkg::msg::Name, pkg.msg.Name) and their fields."""
        for repo, r in self.repos.items():
            used = defaultdict(set)   # path -> {(pkg, Name)}
            used_proto = defaultdict(set)
            for kind, via, s_repo, s_path, _l, _s, d_repo, _dp, _dl, d_sym, _n in self.x:
                if kind == "USES_MSG" and s_repo == repo:
                    used[s_path].add(tuple(d_sym.split("/", 1)))
            for f in r.code_files(CPP_EXTS | PY_EXTS):
                text = r.text(f)
                for m in re.finditer(r"\b(\w+)(?:::|\.)(msg|srv|action)(?:::|\.)([A-Z]\w*)", text):
                    pkg, name = m.group(1), m.group(3)
                    if (pkg, name) in used[f] or repo in self.provider.get(pkg, {repo}):
                        continue
                    if any(rp != repo for rp, *_ in self.msg_index.get((pkg, name), ())):
                        used[f].add((pkg, name))
                        line = text.count("\n", 0, m.start()) + 1
                        for rp, mp, _k in self.msg_index[(pkg, name)]:
                            enc = r.enclosing(f, line)
                            self.add("USES_MSG", "type-name", repo, f, line, enc["qn"] if enc else "",
                                     rp, mp, 0, f"{pkg}/{name}", name)
                for m in re.finditer(r"\b(\w+)_pb2\b|#include\s*[<\"]([\w/]+)\.pb\.h", text):
                    stem = Path(m.group(1) or m.group(2)).name
                    for rp, p in self._files_named(stem + ".proto"):
                        if rp != repo and (rp, p) not in used_proto[f]:
                            used_proto[f].add((rp, p))
                            line = text.count("\n", 0, m.start()) + 1
                            enc = r.enclosing(f, line)
                            self.add("USES_MSG", "proto", repo, f, line, enc["qn"] if enc else "",
                                     rp, p, 0, f"{rp}/{Path(p).name}", Path(p).stem)
                            for pkg, name, kind, path in self.msgs[rp]:
                                if path == p:
                                    used[f].add((pkg, name))
            for f, ms in used.items():
                text = r.text(f)
                lines = text.splitlines()
                for pkg, name in ms:
                    for fpkg, msg, _sec, typ, fname, frepo, fpath, fline in self._fields_of(pkg, name, repo):
                        acc = field_access(fname)
                        for i, line in enumerate(lines, 1):
                            if acc.search(line):
                                enc = r.enclosing(f, i)
                                self.add("USES_FIELD", "field-name", repo, f, i,
                                         enc["qn"] if enc else "", frepo, fpath, fline,
                                         f"{fpkg}/{msg}.{fname}", fname)

    def _fields_of(self, pkg, name, not_repo):
        for repo, fs in self.fields.items():
            if repo == not_repo:
                continue
            for fpkg, msg, sec, typ, fname, fpath, fline in fs:
                if fpkg == pkg and msg == name:
                    yield fpkg, msg, sec, typ, fname, repo, fpath, fline

    def link_bindings(self, binds):
        by_name = defaultdict(list)
        for repo, rows in binds.items():
            for kind, name, typ, path, line, sym in rows:
                if name.startswith("~"):
                    continue
                by_name[name.strip("/")].append((repo, kind, typ, path, line, sym))
        for name, rows in by_name.items():
            for a in rows:
                for b in rows:
                    if a[0] == b[0]:
                        continue
                    if a[1] == "param" and b[1] == "param":
                        if a[0] < b[0]:
                            self.add("PARAM", "name", a[0], a[3], a[4], a[5], b[0], b[3], b[4], b[5], name)
                        continue
                    kind = PAIRS.get((a[1], b[1]))
                    if not kind:
                        continue
                    known = a[2] in self.msg_index and b[2] in self.msg_index
                    via = "type-mismatch" if known and a[2] != b[2] else "name"
                    self.add(kind, via, a[0], a[3], a[4], a[5], b[0], b[3], b[4], b[5],
                             f"{name} [{a[2] or '?'} -> {b[2] or '?'}]")


def changed_nodes(r):
    """Graph symbols whose lines the range base..sha diff touches, for repos
    the manifest gives no symbol list (a bumped pin has no base graph)."""
    if not r.base_sha or r.base_sha == r.sha:
        return []
    d = subprocess.run(["git", "-C", str(r.wt), "diff", "-U0", r.base_sha, r.sha],
                       capture_output=True, text=True)
    ranges, cur = defaultdict(list), None
    for line in d.stdout.splitlines():
        if line.startswith("+++ "):
            cur = line[6:] if line.startswith("+++ b/") else None
        elif line.startswith("@@") and cur:
            m = re.search(r"\+(\d+)(?:,(\d+))?", line)
            a, n = int(m.group(1)), int(m.group(2) or 1)
            ranges[cur].append((a, a + max(n, 1) - 1))
    out = []
    for f, rs in ranges.items():
        for n in r.by_file.get(f, ()):
            if n["kind"] in ("Function", "Class") and any(a <= n["le"] and n["ls"] <= b for a, b in rs):
                out.append((r.repo, n["qn"], f, n["ls"]))
    return out


def build(manifest, out=None):
    m = json.loads(Path(manifest).read_text())
    t0 = time.time()
    repos, seen = [], set()
    for e in m["entries"]:
        if e["repo"] in seen or not Path(e["wt"]).exists():
            continue
        seen.add(e["repo"])
        repos.append(Repo(e["repo"], e["role"], e["wt"], e["sha"],
                          e.get("base_sha") or e.get("range_base"), e.get("base_wt")))
    ws = Workspace(repos)
    reach = ws.link_includes()
    ws.link_calls(reach)
    ws.link_message_text()
    binds = {r.repo: bindings_of(r) for r in repos}
    ws.link_bindings(binds)
    out = Path(out or str(manifest).replace(".json", "-workspace.db"))
    tmp = out.with_suffix(".tmp")
    if tmp.exists():
        tmp.unlink()
    con = sqlite3.connect(tmp)
    con.executescript(SCHEMA)
    con.executemany("INSERT INTO meta VALUES (?,?)", [
        ("manifest", str(manifest)), ("built_at", time.strftime("%Y-%m-%d %H:%M:%S")),
        ("seconds", f"{time.time() - t0:.1f}")])
    con.executemany("INSERT INTO repos VALUES (?,?,?,?,?,?)",
                    [(r.repo, r.role, r.sha, str(r.wt), r.base_sha, r.base_wt) for r in repos])
    con.executemany("INSERT INTO packages VALUES (?,?,?,?)",
                    [(n, repo, k, p) for repo, ps in ws.pkgs.items() for n, k, p in ps])
    con.executemany("INSERT INTO messages VALUES (?,?,?,?,?)",
                    [(pkg, n, k, repo, p) for repo, ms in ws.msgs.items() for pkg, n, k, p in ms])
    con.executemany("INSERT INTO fields VALUES (?,?,?,?,?,?,?,?)",
                    [(pkg, msg, sec, t, n, repo, p, ln) for repo, fs in ws.fields.items()
                     for pkg, msg, sec, t, n, p, ln in fs])
    con.executemany("INSERT INTO bindings VALUES (?,?,?,?,?,?,?)",
                    [(repo, *b) for repo, rows in binds.items() for b in rows])
    con.executemany("INSERT INTO xedges VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    [x + (ws.dst_class.get((x[6], x[9]), ""),) for x in sorted(set(ws.x))])
    con.executemany("INSERT INTO changed VALUES (?,?,?,?)",
                    [row for r in repos for row in changed_nodes(r)])
    con.executemany("INSERT INTO stats VALUES (?,?,?)",
                    [(repo, k, v) for repo, st in ws.stats.items() for k, v in st.items()])
    con.commit()
    con.close()
    os.replace(tmp, out)
    return out


# ---------------------------------------------------------------- queries

def _open(db):
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


def _fmt(row):
    tail = f"  [{row['kind']} via {row['via']}]"
    src = f"{row['src_repo']}:{row['src_path']}:{row['src_line']}"
    dst = f"{row['dst_repo']}:{row['dst_path']}" + (f":{row['dst_line']}" if row["dst_line"] else "")
    return f"{src}  ->  {dst}  {row['name']}{tail}"


def summary(db):
    con = _open(db)
    out = ["# cross-repo links by kind and repo pair"]
    for r in con.execute("SELECT kind, src_repo, dst_repo, count(*) n FROM xedges "
                         "GROUP BY 1,2,3 ORDER BY 1, n DESC"):
        out.append(f"{r['kind']:10} {r['src_repo']} -> {r['dst_repo']}  {r['n']}")
    dup = con.execute("SELECT name, group_concat(DISTINCT repo) FROM packages WHERE kind='ros'"
                      " GROUP BY name HAVING count(DISTINCT repo) > 1").fetchall()
    if dup:
        out.append("# ROS packages defined in more than one repo (links go to each)")
        out += [f"{n}: {rs}" for n, rs in dup]
    out.append("# call resolution per repo")
    for repo in [r[0] for r in con.execute("SELECT repo FROM repos")]:
        st = dict(con.execute("SELECT key, value FROM stats WHERE repo=?", (repo,)).fetchall())
        if st:
            out.append(f"{repo}: " + ", ".join(f"{k[6:]}={v}" for k, v in sorted(st.items())))
    return "\n".join(out)


def callers(db, symbol):
    con = _open(db)
    rows = con.execute(
        "SELECT * FROM xedges WHERE dst_symbol = ? OR dst_symbol LIKE ? OR dst_symbol LIKE ?"
        " OR (name = ? AND kind IN ('CALLS','HOOK','INHERITS')) ORDER BY kind, src_repo, src_path",
        (symbol, f"%::{symbol}", f"%.{symbol}(%", bare(symbol))).fetchall()
    return "\n".join(_fmt(r) for r in rows) or f"No cross-repo link reaches {symbol}"


def uses(db, name):
    con = _open(db)
    key = name.strip("/")
    rows = con.execute(
        "SELECT * FROM xedges WHERE name = ? OR name LIKE ? OR dst_symbol LIKE ? OR dst_symbol LIKE ?"
        " ORDER BY kind, src_repo, src_path, src_line",
        (key, key + " [%", f"%/{key}", f"%/{key}.%")).fetchall()
    out = [_fmt(r) for r in rows]
    for b in con.execute("SELECT * FROM bindings WHERE trim(name,'/') = ?", (key,)):
        out.append(f"{b['repo']}:{b['path']}:{b['line']}  {b['kind']} {b['name']} {b['type']}")
    return "\n".join(out) or f"No cross-repo use of {name}"


def same_symbol(con, repo, q):
    """Links into repo that name the symbol q. A link can point at the header
    declaration while the diff lists the definition, and the two carry
    different namespaces, so match on name plus the member's class."""
    parts = re.split(r"\.|::", q.split("::", 1)[-1].split("(", 1)[0])
    rows = con.execute("SELECT * FROM xedges WHERE dst_repo = ? AND (name = ? OR dst_symbol = ?)"
                       " ORDER BY kind, src_repo", (repo, parts[-1], q)).fetchall()
    return [r for r in rows if r["dst_symbol"] == q or not r["dst_class"] or r["dst_class"] in parts[:-1]]


def _msg_fields_at(wt, sha, path):
    r = subprocess.run(["git", "-C", wt, "show", f"{sha}:{path}"], capture_output=True, text=True)
    if r.returncode:
        return None
    out = {}
    for line in r.stdout.splitlines():
        m = FIELD.match(line) if not path.endswith(".proto") else PROTO_FIELD.match(line)
        if m and not line.lstrip().startswith("#"):
            out[m.group(2)] = m.group(1)
    return out


def impact(db, manifest=None, cap=12):
    """Cross-repo links that reach what the review's diff changed."""
    con = _open(db)
    manifest = manifest or con.execute("SELECT value FROM meta WHERE key='manifest'").fetchone()[0]
    m = manifest if isinstance(manifest, dict) else json.loads(Path(manifest).read_text())
    repos = {r["repo"]: r for r in con.execute("SELECT * FROM repos")}
    out, summary_lines = [], []
    for repo, t in (m.get("touches") or {}).items():
        syms = t.get("symbols") or {
            "changed": [q for (q,) in con.execute("SELECT qn FROM changed WHERE repo=?", (repo,))]}
        hit, shown = 0, set()
        for state in ("removed", "changed"):
            for q in syms.get(state, []):
                key = q.split("::", 1)[-1]
                if key in shown:   # the declaration and the definition are one symbol
                    continue
                shown.add(key)
                rows = same_symbol(con, repo, q)
                if not rows:
                    continue
                hit += 1
                out.append(f"== {state} {q} ({repo}) reached from {len({r['src_repo'] for r in rows})} repo(s)")
                out += [_fmt(r) for r in rows[:cap]]
                if len(rows) > cap:
                    out.append(f"# +{len(rows) - cap} more: cairn-graph --workspace {db} --callers '{q}'")
                out.append("")
        # interface files the diff touched: field changes against the range base
        rinfo = repos.get(repo)
        base = rinfo["base_sha"] if rinfo else None
        for path in t.get("interface_files") or t.get("files_list") or []:
            if not path.endswith((".msg", ".srv", ".action", ".proto")) or not rinfo:
                continue
            old = _msg_fields_at(rinfo["wt"], base, path) if base else None
            new = _msg_fields_at(rinfo["wt"], rinfo["sha"], path) or {}
            if old is None:
                gone, retyped = [], []
                out.append(f"== message {path} ({repo}): no range base to compare fields against")
            else:
                gone = sorted(set(old) - set(new))
                retyped = sorted(f for f in set(old) & set(new) if old[f] != new[f])
                added = sorted(set(new) - set(old))
                out.append(f"== message {path} ({repo}): removed {gone or '-'}, retyped"
                           f" {retyped or '-'}, added {added or '-'}")
            # A removed field has no link at the head commit: search the files
            # that use this message for its accessors instead.
            user_files = con.execute(
                "SELECT DISTINCT src_repo, src_path FROM xedges WHERE kind IN"
                " ('USES_MSG','USES_FIELD','INCLUDES') AND dst_repo=? AND dst_path=?",
                (repo, path)).fetchall()
            for f in gone + retyped:
                acc = field_access(f)
                for urepo, upath in user_files:
                    wt = repos[urepo]["wt"] if urepo in repos else None
                    try:
                        lines = (Path(wt) / upath).read_text(errors="ignore").splitlines() if wt else []
                    except OSError:
                        lines = []
                    for i, line in enumerate(lines, 1):
                        if acc.search(line):
                            state = "removed" if f in gone else "retyped"
                            out.append(f"{urepo}:{upath}:{i}  uses {state} field {f}: "
                                       f"{line.strip()[:100]}  BREAKS")
            users = con.execute("SELECT src_repo, count(DISTINCT src_path) FROM xedges WHERE kind IN"
                                " ('USES_MSG','USES_FIELD','INCLUDES') AND dst_repo=? AND dst_path=?"
                                " GROUP BY 1", (repo, path)).fetchall()
            out.append("# used by: " + (", ".join(f"{u[0]} ({u[1]} files)" for u in users)
                                         or "no checked-out repo"))
            out.append("")
            hit += 1
        # names bound in changed files: who binds the same topic, service or action
        changed_files = set(t.get("code_files") or [])
        named = con.execute(
            "SELECT * FROM xedges WHERE kind IN ('TOPIC','SERVICE','ACTION') AND "
            "((src_repo = ? AND src_path IN (SELECT value FROM json_each(?))) OR "
            " (dst_repo = ? AND dst_path IN (SELECT value FROM json_each(?))))",
            (repo, json.dumps(sorted(changed_files)), repo, json.dumps(sorted(changed_files)))).fetchall()
        if named:
            out.append(f"== names bound in changed files of {repo}, also bound in another repo")
            out += [_fmt(r) for r in named[:cap * 2]] + [""]
            hit += 1
        summary_lines.append(f"{repo}: {hit} changed symbol(s), message(s) or name group(s) reached across repos")
    mism = con.execute("SELECT * FROM xedges WHERE via='type-mismatch'").fetchall()
    if mism:
        out.append("== topics, services or actions bound with different types")
        out += [_fmt(r) for r in mism] + [""]
        summary_lines.append(f"{len(mism)} name binding(s) with mismatched types")
    return "\n".join(out), summary_lines


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) < 2:
        print(__doc__.strip())
        return 1
    cmd, target = argv[0], argv[1]
    if cmd == "build":
        out = argv[argv.index("--out") + 1] if "--out" in argv else None
        print(build(target, out))
    elif cmd == "summary":
        print(summary(target))
    elif cmd == "callers" and len(argv) > 2:
        print(callers(target, " ".join(argv[2:])))
    elif cmd == "uses" and len(argv) > 2:
        print(uses(target, " ".join(argv[2:])))
    elif cmd == "impact":
        man = argv[argv.index("--manifest") + 1] if "--manifest" in argv else None
        text, lines = impact(target, man)
        print("\n".join(lines))
        if "--out" in argv:
            Path(argv[argv.index("--out") + 1]).write_text(text + "\n")
        else:
            print(text)
    else:
        print(__doc__.strip())
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
