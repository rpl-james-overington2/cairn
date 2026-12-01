#!/usr/bin/env python3
"""Execution contexts for C and C++ functions in a code-review-graph DB.

A syntactic call graph says who calls whom, but on embedded firmware the
interesting question is which execution context a function can run in: an
RTOS thread, an interrupt handler, or the lwIP tcpip thread. Those contexts
start at entry points that no CALLS edge reaches, because they are handed to
the RTOS or the stack as function pointers. This pass finds them in the source
text of the graph's files and propagates each context forward over CALLS.

Entry points (context label in brackets):

  thread:<name>   chThdCreateStatic / chThdCreateFromMemoryPool (4th argument),
                  chThdCreateFromHeap (5th), `.funcp = f` in a thread
                  descriptor, THD_FUNCTION(name, arg) definitions, main() of a
                  chibios_rt::BaseStaticThread / BaseThread subclass, and a
                  free main() (the main thread)
  isr:<name>      CH_IRQ_HANDLER / OSAL_IRQ_HANDLER / CH_FAST_IRQ_HANDLER
                  definitions and functions named in a vector table
  isr:vt          chVTSet* callbacks, which run from the system tick handler
  tcpip           tcpip_callback*, tcpip_try_callback, sys_timeout callbacks,
                  netif link/status/remove/ext callbacks, functions stored in
                  netif->linkoutput / ->output, and LWIP_HOOK_* targets defined
                  in any lwipopts.h (origin "hook ...")

tcpip_api_call and netifapi_* run their function in the tcpip thread unless
LWIP_TCPIP_CORE_LOCKING is on (lwIP's default, overridden in lwipopts.h). With
core locking they run in the calling thread under the core lock, so they are
modelled as a call from the caller. netif_add calls its init function
directly. The input function given to netif_add / netifapi_netif_add, and any
other function pointer stored in a variable or field, is treated as called
wherever that slot is called; such edges are "inferred".

CALLS targets that are bare names are matched by name. A member call is
narrowed to the class in the receiver's declaration in the same file and a
`Scope::f(` call to that scope; a call on a type the graph has no class for
is dropped. A range-for adds its container's begin() and end(). A name left
with several candidate classes reaches all of them as "inferred", and one with
more than AMBIGUOUS_CAP is dropped. A THD_FUNCTION or IRQ handler body that
code-review-graph gave no node gets a stand-in (cairn_exec_ctx_virtual).

Results go to cairn_exec_ctx(qualified_name, name, context, via, confidence)
in the same graph.db, with the entry points in cairn_exec_ctx_entry. They are
recomputed only when the stamp (the File nodes' file_hash values and this
pass's version) changes.

    python -m cairn.execctx build REPO_OR_DB [--force]
    python -m cairn.execctx show REPO_OR_DB SYMBOL
    python -m cairn.execctx shared REPO_OR_DB [--tests] [--extracted]
"""
from __future__ import annotations

import argparse
import bisect
import hashlib
import re
import sqlite3
import sys
from collections import defaultdict, deque
from pathlib import Path

VERSION = "1"
MAX_DEPTH = 24          # longest call chain followed from an entry point
AMBIGUOUS_CAP = 4       # a bare name with more candidates than this is dropped
EXTRACTED, INFERRED = "extracted", "inferred"
STRICT = "\0strict"     # in a receiver hint: no fallback to other classes
C_EXT = {".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".hh", ".hxx", ".inc", ".ipp"}
FUNC_KINDS = ("Function", "Test")

# API name -> index of the function argument (negative counts from the end).
THREAD_CREATE = {"chThdCreateStatic": 3, "chThdCreateFromHeap": 4, "chThdCreateFromMemoryPool": 3}
TCPIP_CALLBACK = {"tcpip_callback": 0, "tcpip_callback_with_block": 0, "tcpip_try_callback": 0,
                  "tcpip_callbackmsg_new": 0, "sys_timeout": 1, "netif_set_link_callback": 1,
                  "netif_set_status_callback": 1, "netif_set_remove_callback": 1,
                  "netif_add_ext_callback": 1}
VT_CALLBACK = {"chVTSet": 2, "chVTSetI": 2, "chVTDoSetI": 2, "chVTSetContinuous": 2,
               "chVTSetContinuousI": 2, "chVTDoSetContinuousI": 2}
CORE_LOCK = {"tcpip_api_call": (0,), "netifapi_netif_common": (1, 2), "netifapi_netif_add": (-2,)}
DIRECT_CALL = {"netif_add": (-2,)}              # init is called before netif_add returns
INPUT_SLOT = {"netif_add": -1, "netifapi_netif_add": -1}  # becomes netif->input
KNOWN_API = set(THREAD_CREATE) | set(TCPIP_CALLBACK) | set(VT_CALLBACK) | set(CORE_LOCK) | set(DIRECT_CALL)
TCPIP_FIELDS = {"linkoutput", "link_callback", "status_callback", "remove_callback",
                "igmp_mac_filter", "mld_mac_filter"}
TCPIP_NETIF_FIELDS = {"output", "output_ip6"}   # only when the target looks like a netif
IRQ_MACROS = ("CH_IRQ_HANDLER", "OSAL_IRQ_HANDLER", "CH_FAST_IRQ_HANDLER")
THREAD_BASES = {"BaseStaticThread", "BaseThread"}
DECL_NOISE = {"return", "delete", "sizeof", "case", "goto", "else", "new", "throw", "typedef", "const",
              "static", "volatile", "auto", "struct", "class", "union", "enum", "extern", "mutable"}
KEYWORDS = {"if", "while", "for", "switch", "return", "sizeof", "alignof", "decltype", "defined",
            "catch", "static_assert", "case", "do", "else", "new", "delete", "throw", "typeof",
            "__attribute__", "alignas", "noexcept", "operator", "__typeof__", "_Static_assert",
            "__asm__", "asm", "volatile", "static_cast", "reinterpret_cast", "const_cast",
            "dynamic_cast", "THD_FUNCTION", "THD_WORKING_AREA"} | set(IRQ_MACROS)

_NOISE = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'', re.S)
_CALL = re.compile(r'\b([A-Za-z_]\w*)\s*\(')
_ASSIGN = re.compile(r'\b([A-Za-z_]\w*(?:\s*(?:->|\.)\s*[A-Za-z_]\w*|\s*\[[^\]\n]*\])*)\s*=(?!=)'
                     r'\s*([^;,{}\n]+?)\s*(?=[;,}])')
_THD_DEF = re.compile(r'\bTHD_FUNCTION\s*\(\s*(\w+)\s*,[^)]*\)\s*\{')
_IRQ_DEF = re.compile(r'\b(?:%s)\s*\(\s*(\w+)\s*\)\s*\{' % "|".join(IRQ_MACROS))
_CLASS = re.compile(r'\b(?:class|struct)\s+(\w+)\s*(?:final\s*)?:([^{;()]*)\{')
_VECTORS = re.compile(r'\b(\w*[vV]ectors?\w*)\s*(?:\[[^\]]*\])?\s*=\s*\{')
_HOOK = re.compile(r'^[ \t]*#[ \t]*define[ \t]+(LWIP_HOOK_\w+)[ \t]*\(([^)]*)\)((?:\\\n|[^\n])*)', re.M)
_CORE_LOCKING = re.compile(r'^[ \t]*#[ \t]*define[ \t]+LWIP_TCPIP_CORE_LOCKING[ \t]+(\w+)', re.M)
_CAST = re.compile(r'^\(\s*(?:const\s+|struct\s+|enum\s+)*[A-Za-z_][\w:<>,\s]*\**\s*\)\s*(?=[&A-Za-z_(])')
_CXX_CAST = re.compile(r'^\w+_cast\s*<[^>]*>\s*\((.*)\)$', re.S)
_IDENT = re.compile(r'^[A-Za-z_]\w*$')
_RANGE_FOR = re.compile(r"\bfor\s*\(")
_DECL_TYPE = re.compile(r"\b([A-Za-z_]\w*)\s*(?:<[^;{}()<>]*(?:<[^;{}()<>]*>[^;{}()<>]*)*>)?\s*[*&]*\s*$")


def _strip(src: str) -> str:
    """Blank comments and literals, keeping offsets and line numbers."""
    def sub(m):
        s = m.group(0)
        if s[0] == '"':
            return '""' + " " * (len(s) - 2)
        if s[0] == "'":
            return "0" + " " * (len(s) - 1)
        return re.sub(r"[^\n]", " ", s)
    return _NOISE.sub(sub, src)


def _close(text: str, open_pos: int, limit: int = 20000):
    """Index of the bracket closing the one at open_pos, or None."""
    pairs = {"(": ")", "{": "}", "[": "]"}
    want = [pairs[text[open_pos]]]
    for i in range(open_pos + 1, min(len(text), open_pos + limit)):
        c = text[i]
        if c in pairs:
            want.append(pairs[c])
        elif c in ")}]":
            if c != want[-1]:
                return None
            want.pop()
            if not want:
                return i
    return None


def _split(args: str) -> list[str]:
    out, depth, cur = [], 0, []
    for c in args:
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        if c == "," and depth == 0:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(c)
    if "".join(cur).strip():
        out.append("".join(cur))
    return [a.strip() for a in out]


def _norm(arg: str) -> str | None:
    """The function name an argument or right-hand side names, if it is just one."""
    a = arg.strip()
    for _ in range(6):
        a = a.strip()
        m = _CXX_CAST.match(a)
        if m:
            a = m.group(1)
            continue
        m = _CAST.match(a)
        if m and len(a) > m.end():
            a = a[m.end():]
            continue
        if a.startswith("(") and _close(a, 0) == len(a) - 1:
            a = a[1:-1]
            continue
        if a.startswith("&"):
            a = a[1:]
            continue
        break
    a = re.sub(r"\s+", "", a).split("::")[-1]
    return a if _IDENT.match(a) and a not in ("NULL", "nullptr", "true", "false") else None


_SUFFIX = re.compile(r":S[0-9a-f]+(?::\d+)?$")   # code-review-graph's overload/duplicate suffix


def _bare(target: str) -> str:
    t = _SUFFIX.sub("", target.split("(")[0].split("::")[-1])
    return t.split(".")[-1]


def _owner(qn: str) -> str:
    t = _SUFFIX.sub("", qn.split("::", 1)[-1].split("(")[0])
    return t.rsplit(".", 1)[0] if "." in t else ""


def _base_names(bases: str) -> set[str]:
    out = set()
    for part in _split(re.sub(r"<[^<>]*>", "", re.sub(r"<[^<>]*>", "", bases))):
        words = re.sub(r"\b(public|private|protected|virtual)\b", "", part).strip()
        if words:
            out.add(words.split("::")[-1].strip())
    return out


def _is_test_path(rel: str) -> bool:
    return bool(re.search(r"(^|/)(unit)?tests?", rel, re.I))


def db_path(arg: str) -> Path:
    p = Path(arg).expanduser().resolve()
    return p if p.is_file() else p / ".code-review-graph" / "graph.db"


class Fn:
    __slots__ = ("qn", "name", "file", "ls", "le", "params")

    def __init__(self, qn, name, file, ls, le, params):
        self.qn, self.name, self.file, self.ls, self.le, self.params = qn, name, file, ls or 0, le or 0, params or ""

    @property
    def is_def(self):
        return self.le > self.ls


class Index:
    """Function nodes by qualified name, bare name and file."""

    def __init__(self, con: sqlite3.Connection):
        self.funcs: dict[str, Fn] = {}
        self.by_name: dict[str, list[Fn]] = defaultdict(list)
        self.by_file: dict[str, list[Fn]] = defaultdict(list)
        self.virtual: list[Fn] = []
        self.files = {r[0] for r in con.execute("SELECT qualified_name FROM nodes WHERE kind = 'File'")}
        q = "SELECT qualified_name, name, file_path, line_start, line_end, params FROM nodes WHERE kind IN (?, ?)"
        for row in con.execute(q, FUNC_KINDS):
            f = Fn(*row)
            self.funcs[f.qn] = f
            self.by_name[_bare(f.qn)].append(f)
            if f.name and f.name != _bare(f.qn):
                self.by_name[f.name].append(f)
            self.by_file[f.file].append(f)
        self.owners = {_owner(q).split(".")[-1] for q in self.funcs} - {""}

    def resolve(self, target: str, src_file: str | None = None, owners=()) -> tuple[list[str], bool]:
        """Candidate qualified names for a call target, and whether the match is
        a guess. `owners` names the classes the receiver may have."""
        if target in self.funcs:
            return [target], False
        cands = self.by_name.get(_bare(target), [])
        # A one-line node is a declaration only when its own class (or file
        # scope) also has a body for it; an inline one-liner is a definition.
        has_def = {_owner(f.qn) for f in cands if f.is_def}
        cands = [f for f in cands if f.is_def or _owner(f.qn) not in has_def]
        if owners:
            narrowed = [f for f in cands if _owner(f.qn).split(".")[-1] in owners]
            cands = narrowed if narrowed or STRICT in owners else cands
        if not cands:
            return [], False
        classes = {_owner(f.qn) for f in cands}
        if len(cands) == 1 or (owners and len(classes) == 1 and classes != {""}):
            return [f.qn for f in cands], False        # one function, or overloads of one class
        same = [f for f in cands if f.file == src_file]
        if len(same) == 1:
            return [same[0].qn], False
        if len(classes) > AMBIGUOUS_CAP:
            return [], False
        return [f.qn for f in cands], True

    def enclosing(self, file: str, line: int) -> Fn | None:
        best = None
        for f in self.by_file.get(file, ()):
            if f.ls <= line <= f.le and (best is None or f.le - f.ls < best.le - best.ls):
                best = f
        return best

    def add_virtual(self, file: str, name: str, ls: int, le: int) -> Fn:
        f = Fn(f"{file}::{name}", name, file, ls, le, "")
        self.funcs[f.qn] = f
        self.by_name[name].append(f)
        self.by_file[file].append(f)
        self.virtual.append(f)
        return f

    def defined_at(self, file: str, line: int, name: str) -> Fn | None:
        """The node a macro-defined function (THD_FUNCTION, CH_IRQ_HANDLER) became."""
        here = [f for f in self.by_file.get(file, ()) if f.name == name or _bare(f.qn) == name]
        for f in here:
            if f.ls <= line <= max(f.le, f.ls):
                return f
        defs = [f for f in here if f.is_def]
        if len(defs) == 1:
            return defs[0]
        starts = [f for f in self.by_file.get(file, ()) if f.ls in (line, line + 1)]
        return starts[0] if len(starts) == 1 else self.enclosing(file, line + 1)


class Scan:
    """Everything the source text says about entry points and function pointers."""

    def __init__(self, idx: Index):
        self.idx = idx
        self.entries: list[tuple] = []   # (context, qn, origin, confidence, file, line)
        self.edges: dict[str, list[tuple]] = defaultdict(list)   # src -> (dst, inferred, note)
        self.calls: list[tuple] = []     # (file, line, enc, name, member, args)
        self.assigns: list[tuple] = []   # (file, line, enc, lhs, slot, func, designated)
        self.classes: dict[str, set[str]] = {}
        self.core_locking = True
        self.hooks: list[tuple] = []     # (hook, func, file, line)
        self.texts: dict[str, str] = {}  # path -> source with comments and literals blanked
        self.lines: dict[str, list[str]] = {}
        self.var_types: dict[tuple, set[str]] = {}
        self.range_fors: list[tuple] = []  # (file, line, enc, container variable)

    def receiver(self, caller: Fn, line: int, method: str) -> set[str]:
        """Classes the object in `obj.method(` / `obj->method(` on this line may
        have: the caller's own class for `this`, else the type in the
        variable's declaration in the same file."""
        t = self.texts.get(caller.file)
        if t and caller.file not in self.lines:
            self.lines[caller.file] = t.split("\n")
        lines = self.lines.get(caller.file, [])
        if not method or not 0 < line <= len(lines):
            return set()
        q = re.search(rf"(\w+)\s*(?:<[^;()]*>)?\s*::\s*{re.escape(method)}\s*\(", lines[line - 1])
        if q:                  # Class::f( or ns::f(: only that scope will do
            return {q.group(1), STRICT}
        m = re.search(rf"(\w+)\s*(?:\.|->)\s*{re.escape(method)}\s*\(", lines[line - 1])
        if not m:
            own = _owner(caller.qn).split(".")[-1]
            return {own} if own and re.search(rf"(?<![\w.>]){re.escape(method)}\s*\(", lines[line - 1]) else set()
        var = m.group(1)
        if var == "this":
            return {_owner(caller.qn).split(".")[-1]} - {""}
        return self.var_type(caller.file, var)

    def var_type(self, file: str, var: str) -> set[str]:
        """The class in `var`'s first declaration in `file`, plus STRICT when the
        graph does not know that class."""
        t = self.texts.get(file, "")
        key = (file, var)
        if key not in self.var_types:
            self.var_types[key] = set()
            for v in re.finditer(rf"\b{re.escape(var)}\b(?=\s*[;=\[{{(,)])", t):
                d = _DECL_TYPE.search(t[max(0, v.start() - 160):v.start()])
                if d and d.group(1) not in DECL_NOISE:
                    # A type the graph has no class for (std::array, a HAL
                    # struct) has none of the graph's methods either.
                    known = d.group(1) in self.classes or d.group(1) in self.idx.owners
                    self.var_types[key] = {d.group(1)} | (set() if known else {STRICT})
                    break
        return self.var_types[key]

    def entry(self, ctx, qn, origin, conf, file, line):
        self.entries.append((ctx, qn, origin, conf, file, line))

    def edge(self, src, dst, inferred, note=""):
        if src != dst:
            self.edges[src].append((dst, inferred, note))

    def file(self, path: str, src: str):
        t = self.texts[path] = _strip(src)
        nl = [i for i, c in enumerate(t) if c == "\n"]
        line = lambda pos: bisect.bisect_left(nl, pos) + 1  # noqa: E731
        rel = Path(path).name
        idx = self.idx

        if Path(path).name == "lwipopts.h":
            m = _CORE_LOCKING.search(t)
            if m and m.group(1) in ("0", "FALSE", "false"):
                self.core_locking = False
            for m in _HOOK.finditer(t):
                body = m.group(3).replace("\\\n", " ")
                for c in _CALL.finditer(body):
                    if c.group(1) not in KEYWORDS:
                        self.hooks.append((m.group(1), c.group(1), path, line(m.start())))
                        break

        for rx, label, what in ((_THD_DEF, "thread", "THD_FUNCTION"), (_IRQ_DEF, "isr", "IRQ_HANDLER")):
            for m in rx.finditer(t):
                ln, name = line(m.start()), m.group(1)
                f = idx.defined_at(path, ln, name)
                end = _close(t, m.end() - 1)
                if f is None and end is not None:
                    # code-review-graph gave the macro body no node (seen for
                    # `static THD_FUNCTION` in C), so stand one in for it.
                    f = idx.add_virtual(path, name, ln, line(end))
                if f:
                    self.entry(f"{label}:{name}", f.qn, f"{what}@{rel}:{ln}", EXTRACTED, path, ln)
        for m in _CLASS.finditer(t):
            self.classes.setdefault(m.group(1), set()).update(_base_names(m.group(2)))
        for m in _VECTORS.finditer(t):
            end = _close(t, m.end() - 1)
            if end is None:
                continue
            for a in _split(t[m.end():end]):
                name = _norm(a)
                qns, _ = idx.resolve(name, path) if name else ([], False)
                for qn in qns:
                    self.entry(f"isr:{name}", qn, f"vector table {m.group(1)}@{rel}:{line(m.start())}",
                               EXTRACTED, path, line(m.start()))

        for m in _RANGE_FOR.finditer(t):
            end = _close(t, m.end() - 1)
            inner = t[m.end():end] if end else ""
            parts = re.split(r"(?<!:):(?!:)", inner)
            if ";" not in inner and len(parts) == 2 and _norm(parts[1]):
                ln = line(m.start())
                self.range_fors.append((path, ln, idx.enclosing(path, ln), _norm(parts[1])))

        for m in _CALL.finditer(t):
            name = m.group(1)
            if name in KEYWORDS:
                continue
            end = _close(t, m.end() - 1)
            if end is None:
                continue
            ln = line(m.start())
            enc = idx.enclosing(path, ln)
            if enc and enc.ls == ln and _bare(enc.qn) == name:
                continue                                  # the definition's own head
            member = bool(re.search(r"(->|\.)\s*$", t[max(0, m.start() - 4):m.start()]))
            self.calls.append((path, ln, enc, name, member, _split(t[m.end():end])))

        for m in _ASSIGN.finditer(t):
            func = _norm(m.group(2))
            if not func or not idx.resolve(func, path)[0]:
                continue
            lhs = re.sub(r"\s+", "", m.group(1))
            slot = re.findall(r"[A-Za-z_]\w*", re.sub(r"\[[^\]]*\]", "", lhs))[-1]
            designated = t[:m.start()].rstrip().endswith(".")
            ln = line(m.start())
            self.assigns.append((path, ln, idx.enclosing(path, ln), lhs, slot, func, designated))

    def finish(self):
        idx = self.idx
        # Function-pointer slots: variables and fields that hold a known function.
        slots: dict[str, list[tuple]] = defaultdict(list)   # slot -> (qn, file, plain)
        for path, ln, enc, lhs, slot, func, designated in self.assigns:
            rel = f"{Path(path).name}:{ln}"
            for qn in idx.resolve(func, path)[0]:
                if designated and slot == "funcp":
                    self.entry(f"thread:{func}", qn, f".funcp@{rel}", EXTRACTED, path, ln)
                elif (slot in TCPIP_FIELDS and ("->" in lhs or "." in lhs or designated)) or (
                        slot in TCPIP_NETIF_FIELDS and re.search(r"netif|interface", lhs, re.I)):
                    self.entry("tcpip", qn, f"->{slot}@{rel}", EXTRACTED, path, ln)
                else:
                    plain = not designated and "->" not in lhs and "." not in lhs
                    slots[slot].append((qn, path, plain))

        def slot_targets(name, path):
            return [qn for qn, f, plain in slots.get(name, ()) if not plain or f == path]

        def fn_args(name, args, i, path):
            """(qn, confidence) for the function an API argument names."""
            if not (-len(args) <= i < len(args)):
                return []
            a = _norm(args[i])
            if not a:
                return []
            qns, amb = idx.resolve(a, path)
            if qns:
                return [(q, INFERRED if amb else EXTRACTED, "") for q in qns]
            return [(q, INFERRED, f" (via {a})") for q in slot_targets(a, path)]

        for path, ln, enc, name, member, args in self.calls:
            origin = f"{name}@{Path(path).name}:{ln}"
            if name in THREAD_CREATE:
                for qn, conf, via in fn_args(name, args, THREAD_CREATE[name], path):
                    self.entry(f"thread:{_bare(qn)}", qn, origin + via, conf, path, ln)
            elif name in TCPIP_CALLBACK:
                for qn, conf, via in fn_args(name, args, TCPIP_CALLBACK[name], path):
                    self.entry("tcpip", qn, origin + via, conf, path, ln)
            elif name in VT_CALLBACK:
                for qn, conf, via in fn_args(name, args, VT_CALLBACK[name], path):
                    self.entry("isr:vt", qn, origin + via, conf, path, ln)
            elif name in CORE_LOCK or name in DIRECT_CALL:
                direct = name in DIRECT_CALL or self.core_locking
                for i in CORE_LOCK.get(name) or DIRECT_CALL[name]:
                    for qn, conf, via in fn_args(name, args, i, path):
                        if direct and enc:
                            note = name + (" (core lock)" if name in CORE_LOCK else "") + via
                            self.edge(enc.qn, qn, conf == INFERRED, note)
                        elif not direct:
                            self.entry("tcpip", qn, origin + via, conf, path, ln)
                if name in INPUT_SLOT:
                    for qn, _, _ in fn_args(name, args, INPUT_SLOT[name], path):
                        slots["input"].append((qn, path, False))
            elif enc:
                # A function named as an argument may be called by the callee
                # (or registered and called later): best effort, so inferred.
                for a in args:
                    a = _norm(a)
                    if not a or a == name or re.search(rf"\b{a}\b", enc.params):
                        continue
                    qns, _ = idx.resolve(a, path)
                    callee, _ = idx.resolve(name, path)
                    for qn in qns:
                        for src in (callee if callee and not member else [enc.qn]):
                            self.edge(src, qn, True, f"arg of {name}")
        # Calls through a slot holding a known function.
        for path, ln, enc, name, member, args in self.calls:
            if enc and name in slots and (member or not idx.resolve(name, path)[0]):
                for qn in slot_targets(name, path):
                    self.edge(enc.qn, qn, True, f"via {name}")

        for hook, func, path, ln in self.hooks:
            qns, amb = idx.resolve(func)
            for qn in qns:
                self.entry("tcpip", qn, f"hook {hook}@{Path(path).name}:{ln}",
                           INFERRED if amb else EXTRACTED, path, ln)

        # C++ thread classes, through any depth of subclassing.
        threads = set()
        changed = True
        while changed:
            changed = False
            for cls, bases in self.classes.items():
                if cls not in threads and bases & (THREAD_BASES | threads):
                    threads.add(cls)
                    changed = True
        for f in idx.funcs.values():
            if _bare(f.qn) != "main" or not f.is_def:
                continue
            owner = _owner(f.qn).split(".")[-1]
            if owner in threads:
                # Same-named thread classes in different scopes are different threads.
                twins = [g for g in idx.funcs.values() if g.is_def and _bare(g.qn) == "main"
                         and _owner(g.qn).split(".")[-1] == owner and g.qn != f.qn]
                label = f"thread:{owner}.main" + (f"@{Path(f.file).name}:{f.ls}" if twins else "")
                self.entry(label, f.qn, f"{owner} thread class", EXTRACTED, f.file, f.ls)
            elif not owner:
                self.entry("thread:main", f.qn, "main()", EXTRACTED, f.file, f.ls)


def stamp(con: sqlite3.Connection) -> str:
    h = hashlib.sha256(VERSION.encode())
    for fp, fh in con.execute("SELECT file_path, file_hash FROM nodes WHERE kind = 'File' ORDER BY file_path"):
        h.update(f"{fp}\0{fh}\n".encode())
    return h.hexdigest()


def _schema(con):
    con.executescript("""
        CREATE TABLE IF NOT EXISTS cairn_exec_ctx (qualified_name TEXT, name TEXT, context TEXT,
            via TEXT, confidence TEXT, PRIMARY KEY (qualified_name, context));
        CREATE INDEX IF NOT EXISTS cairn_exec_ctx_name ON cairn_exec_ctx (name);
        CREATE TABLE IF NOT EXISTS cairn_exec_ctx_entry (context TEXT, qualified_name TEXT,
            origin TEXT, confidence TEXT, file_path TEXT, line INT);
        CREATE TABLE IF NOT EXISTS cairn_exec_ctx_meta (key TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE IF NOT EXISTS cairn_exec_ctx_virtual (qualified_name TEXT PRIMARY KEY, name TEXT,
            file_path TEXT, line_start INT, line_end INT);
    """)


def analyse(con: sqlite3.Connection) -> tuple[Scan, dict]:
    """Scan the graph's C/C++ files and propagate contexts. Returns the scan and
    {(qn, context): (via, confidence)}."""
    idx = Index(con)
    scan = Scan(idx)
    files = [r[0] for r in con.execute("SELECT file_path FROM nodes WHERE kind = 'File'")]
    files = [f for f in files if Path(f).suffix.lower() in C_EXT]
    # lwipopts.h first: core locking decides how netifapi calls are read.
    for f in sorted(files, key=lambda p: Path(p).name != "lwipopts.h"):
        try:
            scan.file(f, Path(f).read_text(errors="replace"))
        except OSError:
            continue
    scan.finish()
    for src, tgt, fp, ln in con.execute("SELECT source_qualified, target_qualified, file_path, line "
                                         "FROM edges WHERE kind = 'CALLS'"):
        if src in idx.files and idx.virtual:      # a call code-review-graph put at file level
            enc = idx.enclosing(src, ln or 0)
            src = enc.qn if enc else src
        if src in idx.funcs:
            caller = idx.funcs[src]
            owners = () if tgt in idx.funcs else scan.receiver(caller, ln or 0, _bare(tgt))
            qns, amb = idx.resolve(tgt, caller.file, owners)
            for q in qns:
                scan.edge(src, q, amb)
    # `for (x : c)` calls c.begin() and c.end() without naming them.
    for path, ln, enc, var in scan.range_fors:
        owners = scan.var_type(path, var)
        if enc and owners and STRICT not in owners:
            for method in ("begin", "end"):
                qns, amb = idx.resolve(method, path, owners)
                for q in qns:
                    scan.edge(enc.qn, q, amb, "range-for")
    return scan, propagate(scan.entries, scan.edges)


def propagate(entries, edges, max_depth: int = MAX_DEPTH) -> dict:
    """Breadth-first from each context's entries: resolved edges first, so a
    function keeps "extracted" whenever a fully resolved path reaches it."""
    out = {}
    by_ctx = defaultdict(list)
    for ctx, qn, origin, conf, *_ in entries:
        by_ctx[ctx].append((qn, origin, conf == INFERRED))
    name = lambda qn: _bare(qn)  # noqa: E731
    for ctx, ents in by_ctx.items():
        seen: dict[str, tuple] = {}   # qn -> (parent, note, depth, origin, inferred)
        for allow in (False, True):
            q = deque(qn for qn in seen)
            for qn, origin, inf in ents:
                if qn not in seen and (allow or not inf):
                    seen[qn] = (None, "", 0, origin, allow)
                    q.append(qn)
            while q:
                cur = q.popleft()
                _, _, depth, origin, _ = seen[cur]
                if depth >= max_depth:
                    continue
                for dst, inf, note in edges.get(cur, ()):
                    if dst in seen or (inf and not allow):
                        continue
                    seen[dst] = (cur, note, depth + 1, origin, allow)
                    q.append(dst)
        for qn, (parent, note, depth, origin, inf) in seen.items():
            chain, cur = [], qn
            while cur is not None:
                p, n, *_ = seen[cur]
                chain.append(name(cur))
                if n:
                    chain.append(f"[{n}]")
                cur = p
            out[(qn, ctx)] = (f"{origin}: " + " -> ".join(reversed(chain)).replace("-> [", "-[")
                              .replace("] ->", "]->"), INFERRED if inf else EXTRACTED)
    return out


def ensure(db, force: bool = False) -> dict | None:
    """Recompute the contexts if the graph changed. Returns stats, or None if current."""
    con = sqlite3.connect(str(db), timeout=60)
    try:
        _schema(con)
        st = stamp(con)
        row = con.execute("SELECT value FROM cairn_exec_ctx_meta WHERE key = 'stamp'").fetchone()
        if row and row[0] == st and not force:
            return None
        scan, ctx = analyse(con)
        with con:
            con.execute("DELETE FROM cairn_exec_ctx")
            con.execute("DELETE FROM cairn_exec_ctx_entry")
            con.execute("DELETE FROM cairn_exec_ctx_virtual")
            con.executemany("INSERT OR REPLACE INTO cairn_exec_ctx_virtual VALUES (?, ?, ?, ?, ?)",
                            [(f.qn, f.name, f.file, f.ls, f.le) for f in scan.idx.virtual])
            con.executemany("INSERT OR REPLACE INTO cairn_exec_ctx VALUES (?, ?, ?, ?, ?)",
                            [(qn, scan.idx.funcs[qn].name, c, via, conf) for (qn, c), (via, conf) in ctx.items()])
            con.executemany("INSERT INTO cairn_exec_ctx_entry VALUES (?, ?, ?, ?, ?, ?)", scan.entries)
            con.execute("INSERT OR REPLACE INTO cairn_exec_ctx_meta VALUES ('stamp', ?)", (st,))
            con.execute("INSERT OR REPLACE INTO cairn_exec_ctx_meta VALUES ('core_locking', ?)",
                        (str(int(scan.core_locking)),))
        contexts = {c for _, c in ctx}
        return dict(entries=len(scan.entries), contexts=len(contexts), rows=len(ctx),
                    functions=len({q for q, _ in ctx}), core_locking=scan.core_locking)
    finally:
        con.close()


def _root(db: Path) -> Path:
    return db.parent.parent if db.parent.name == ".code-review-graph" else db.parent


def _rel(path: str, root: Path) -> str:
    try:
        return str(Path(path).relative_to(root))
    except ValueError:
        return path


_LOC = ("(SELECT qualified_name, file_path, line_start FROM nodes UNION ALL "
        "SELECT qualified_name, file_path, line_start FROM cairn_exec_ctx_virtual)")


def show(db, symbol: str) -> list[tuple]:
    """(qualified_name, file, line, context, via, confidence) rows for a symbol."""
    con = sqlite3.connect(str(db), timeout=60)
    try:
        rows = con.execute(
            "SELECT c.qualified_name, n.file_path, n.line_start, c.context, c.via, c.confidence "
            "FROM cairn_exec_ctx c JOIN " + _LOC + " n ON n.qualified_name = c.qualified_name "
            "WHERE c.name = ? OR c.qualified_name = ? ORDER BY n.file_path, n.line_start, c.context",
            (symbol, symbol)).fetchall()
        if not rows:
            like = f"%{symbol}%"
            rows = con.execute(
                "SELECT c.qualified_name, n.file_path, n.line_start, c.context, c.via, c.confidence "
                "FROM cairn_exec_ctx c JOIN " + _LOC + " n ON n.qualified_name = c.qualified_name "
                "WHERE c.qualified_name LIKE ? ORDER BY n.file_path, n.line_start, c.context",
                (like,)).fetchall()
        return rows
    finally:
        con.close()


def shared(db, tests: bool = False, extracted: bool = False) -> list[tuple]:
    """(qualified_name, name, file, line, [(context, confidence)]) for functions
    reachable from two or more contexts."""
    root = _root(Path(db))
    con = sqlite3.connect(str(db), timeout=60)
    try:
        test_ctx = {c for c, fp in con.execute("SELECT context, file_path FROM cairn_exec_ctx_entry")
                    if _is_test_path(_rel(fp, root))}
        if not tests:   # a context counts as a test one only if all its entries are in tests
            test_ctx -= {c for c, fp in con.execute("SELECT context, file_path FROM cairn_exec_ctx_entry")
                         if not _is_test_path(_rel(fp, root))}
        by_fn = defaultdict(list)
        for qn, name, ctx, conf, fp, ls in con.execute(
                "SELECT c.qualified_name, c.name, c.context, c.confidence, n.file_path, n.line_start "
                "FROM cairn_exec_ctx c JOIN " + _LOC + " n ON n.qualified_name = c.qualified_name"):
            if not tests and (ctx in test_ctx or _is_test_path(_rel(fp, root))):
                continue
            if extracted and conf != EXTRACTED:
                continue
            by_fn[(qn, name, fp, ls)].append((ctx, conf))
        out = [(qn, name, fp, ls, sorted(cs)) for (qn, name, fp, ls), cs in by_fn.items() if len(cs) >= 2]
        return sorted(out, key=lambda r: (-len(r[4]), r[2], r[3]))
    finally:
        con.close()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m cairn.execctx", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="compute execution contexts")
    b.add_argument("repo")
    b.add_argument("--force", action="store_true")
    s = sub.add_parser("show", help="contexts that can reach SYMBOL, with a path")
    s.add_argument("repo")
    s.add_argument("symbol")
    h = sub.add_parser("shared", help="functions reachable from two or more contexts")
    h.add_argument("repo")
    h.add_argument("--tests", action="store_true", help="include test code and test-only contexts")
    h.add_argument("--extracted", action="store_true", help="count only fully resolved paths")
    a = ap.parse_args(argv)
    db = db_path(a.repo)
    if not db.exists():
        print(f"no graph at {db}", file=sys.stderr)
        return 1
    root = _root(db)
    if a.cmd == "build":
        r = ensure(db, force=a.force)
        print("up to date" if r is None else " ".join(f"{k}={v}" for k, v in r.items()))
        return 0
    ensure(db)
    if a.cmd == "show":
        rows = show(db, a.symbol)
        if not rows:
            print(f"{a.symbol}: no execution context found (not reachable from a detected entry point)")
            return 1
        last = None
        for qn, fp, ls, ctx, via, conf in rows:
            if qn != last:
                print(f"{_bare(qn)}  {_rel(fp, root)}:{ls}")
                last = qn
            print(f"  {ctx:<28} {conf:<9} {via}")
        return 0
    for qn, name, fp, ls, cs in shared(db, tests=a.tests, extracted=a.extracted):
        ctxs = ", ".join(c + ("?" if conf == INFERRED else "") for c, conf in cs)
        print(f"{name}  {_rel(fp, root)}:{ls}  [{len(cs)}] {ctxs}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
