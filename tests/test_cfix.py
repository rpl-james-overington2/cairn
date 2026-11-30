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
