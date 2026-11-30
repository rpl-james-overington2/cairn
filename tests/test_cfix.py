"""Tests for cairn.cfix: the C/C++ repair pass over code-review-graph nodes."""
import shutil
import sqlite3
import subprocess
from pathlib import Path

import pytest

from cairn import cfix

SOURCE = '''#include "hal.h"
// Verifies the scanner keeps file-scope state and drops macro noise.
extern "C" {
    void api_init(const struct opts* o);
    err_t api_add(struct netif* netif);
}
struct netif;
typedef uint16_t vid_t;
static Vector<netif*, 5> interfaces;
static ip4_addr_t ip, gateway, netmask;
static const char* names[] = { "a", "b" };
void set_cb(void(*callback)(void*), void* context);
static void (*hook)(int);
static THD_WORKING_AREA(wa_worker, 672);
static err_t route(struct pbuf *p);

static err_t route(struct pbuf *p)
{
    struct netif* n;
    NETIF_FOREACH(n) {
        use(n);
    }
    return ERR_OK;
}

static THD_FUNCTION(worker, arg)
{
    while (true) { route(NULL); }
}

struct config
{
    int a;
};
'''


# Verifies: file-scope variables, prototypes inside extern "C", function-pointer
# variables and working areas are found; parameters, types and calls are not.
def test_scan_declarations_finds_file_scope_symbols():
    found = {(d[0], d[1]) for d in cfix.scan_declarations(SOURCE)}
    assert {("Function", "api_init"), ("Function", "api_add"), ("Function", "set_cb"),
            ("Function", "route"), ("Variable", "interfaces"), ("Variable", "ip"),
            ("Variable", "gateway"), ("Variable", "netmask"), ("Variable", "names"),
            ("Variable", "hook"), ("Variable", "wa_worker")} <= found
    names = {n for _, n in found}
    assert "callback" not in names          # a parameter, not a variable
    assert "netif" not in names and "vid_t" not in names and "n" not in names
    assert not any(n.isupper() for n in names)


# Verifies: line numbers survive comment stripping and macro expansion.
def test_scan_declarations_line_numbers():
    lines = {d[1]: d[2] for d in cfix.scan_declarations(SOURCE)}
    assert lines["interfaces"] == SOURCE.splitlines().index("static Vector<netif*, 5> interfaces;") + 1
    assert lines["wa_worker"] == 14


@pytest.fixture
def graph(tmp_path):
    crg = shutil.which("code-review-graph") or str(Path(__file__).parents[1] / ".venv/bin/code-review-graph")
    if not Path(crg).exists():
        pytest.skip("code-review-graph not installed")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "binding.cpp").write_text(SOURCE)
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    r = subprocess.run([crg, "build", "--repo", str(tmp_path)], capture_output=True, text=True, timeout=300)
    db = tmp_path / ".code-review-graph" / "graph.db"
    if r.returncode != 0 or not db.exists():
        pytest.skip(f"code-review-graph build failed: {r.stderr[-200:]}")
    return db


def _nodes(db):
    con = sqlite3.connect(db)
    rows = con.execute("SELECT kind, name FROM nodes WHERE kind != 'File'").fetchall()
    con.close()
    return rows


# Verifies: against a real code-review-graph build, the pass removes phantom
# classes, the macro loop and the duplicate declaration, renames the
# THD_FUNCTION node, keeps the real struct, and adds the missing state.
def test_ensure_repairs_real_graph(graph):
    cfix.ensure(graph)
    rows = _nodes(graph)
    names = [n for _, n in rows]
    assert ("Function", "worker") in rows and "THD_FUNCTION" not in names
    assert "NETIF_FOREACH" not in names
    assert names.count("route") == 1
    assert ("Class", "config") in rows
    assert not [r for r in rows if r == ("Class", "netif") or r == ("Class", "pbuf")]
    assert ("Variable", "interfaces") in rows and ("Function", "api_init") in rows


# Verifies: a second run with an unchanged file changes nothing, and a changed
# version forces the file again.
def test_ensure_is_incremental(graph, monkeypatch):
    first = cfix.ensure(graph)
    assert first["files"] == 1
    assert cfix.ensure(graph)["files"] == 0
    before = sorted(_nodes(graph))
    monkeypatch.setattr(cfix, "VERSION", "test-bump")
    assert cfix.ensure(graph)["files"] == 1
    assert sorted(_nodes(graph)) == before


# Verifies: every removal is archived with its reason and source line, and a
# restored node comes back with its edges and survives later repairs.
def test_removals_archived_and_restorable(graph):
    cfix.ensure(graph)
    rows = cfix.audit(graph, sample=500)
    reasons = {r[1].split(":")[0].split(" ")[0] for r in rows}
    assert {"phantom", "macro"} <= reasons
    assert all(r[6].strip() for r in rows)          # each carries its source line
    loop = next(r for r in rows if r[5] == "NETIF_FOREACH")
    assert "restored" in cfix.restore(graph, loop[0])
    names = [n for _, n in _nodes(graph)]
    assert "NETIF_FOREACH" in names
    cfix.ensure(graph, force=True)
    assert "NETIF_FOREACH" in [n for _, n in _nodes(graph)]


# Verifies: a namespace alias is not a variable.
def test_namespace_alias_not_a_variable():
    names = {d[1] for d in cfix.scan_declarations("namespace net = boost::asio;\nint real_one;\n")}
    assert names == {"real_one"}


# Verifies: in C++ a declaration is merged only into a definition with the same
# parameter types, so an overload's declaration survives; in C a name suffices.
def test_sig_distinguishes_overloads():
    a = "/r/x.hpp::ns.S.serialize(const A&,int)"
    b = "/r/x.hpp::ns.S.serialize(const B&):S1a2b3c4d"
    assert cfix._sig(a) == "(constA&,int)" and cfix._sig(a) != cfix._sig(b)
    assert cfix._sig("/r/x.hpp::ns.S.serialize(const A&, int):S99:2") == cfix._sig(a)
    assert cfix._sig("/r/x.hpp::MockNode") is None


def _mini_graph(tmp_path, src, nodes, language="cpp"):
    f = tmp_path / ("x.hpp" if language == "cpp" else "x.c")
    f.write_text(src)
    db = tmp_path / "graph.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE nodes (id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT, name TEXT, "
                "qualified_name TEXT UNIQUE, file_path TEXT, line_start INT, line_end INT, language TEXT, "
                "parent_name TEXT, params TEXT, return_type TEXT, modifiers TEXT, is_test INT DEFAULT 0, "
                "file_hash TEXT, extra TEXT DEFAULT '{}', updated_at REAL, signature TEXT, symbol TEXT)")
    con.execute("CREATE TABLE edges (id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT, source_qualified TEXT, "
                "target_qualified TEXT, file_path TEXT, line INT, extra TEXT DEFAULT '{}', "
                "confidence REAL DEFAULT 1.0, updated_at REAL)")
    con.execute("INSERT INTO nodes (kind, name, qualified_name, file_path, line_start, line_end, language, "
                "file_hash, updated_at) VALUES ('File', ?, ?, ?, 1, 99, ?, 'h1', 0)", (str(f), str(f), str(f), language))
    for kind, name, sig, ls, le in nodes:
        con.execute("INSERT INTO nodes (kind, name, qualified_name, file_path, line_start, line_end, language, "
                    "file_hash, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, 'h1', 0)",
                    (kind, name, f"{f}::S.{name}{sig}" + (":S1" if le > ls else ""), str(f), ls, le, language))
    con.commit(); con.close()
    return db


# Verifies: a C++ declaration is merged (and archived) only into the definition
# with the same parameter types; the other overload's declaration is kept.
def test_cpp_declaration_merge_respects_overloads(tmp_path):
    src = ("struct S {\n    int f(int a);\n    int f(double a);\n};\n"
           "int S::f(int a)\n{\n    return a;\n}\n")
    db = _mini_graph(tmp_path, src, [("Function", "f", "(int)", 2, 2), ("Function", "f", "(double)", 3, 3),
                                     ("Function", "f", "(int)", 5, 8)])
    cfix.ensure(db)
    con = sqlite3.connect(db)
    kept = sorted(r[0] for r in con.execute("SELECT line_start FROM nodes WHERE name = 'f'"))
    archived = [r[0] for r in con.execute("SELECT reason FROM cairn_cfix_removed")]
    assert kept == [3, 5] and len(archived) == 1 and archived[0].startswith("declaration")


# Verifies: in C (no overloading) a declaration merges by name alone.
def test_c_declaration_merge_by_name(tmp_path):
    src = "static int g(int a);\n\nstatic int g(int b)\n{\n    return b;\n}\n"
    db = _mini_graph(tmp_path, src, [("Function", "g", "", 1, 1), ("Function", "g", "", 3, 6)], language="c")
    cfix.ensure(db)
    con = sqlite3.connect(db)
    assert [r[0] for r in con.execute("SELECT line_start FROM nodes WHERE name = 'g'")] == [3]
