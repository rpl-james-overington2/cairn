"""Tests for cairn.execctx: execution contexts of C/C++ functions in a graph."""
import shutil
import sqlite3
import subprocess
from pathlib import Path

import pytest

from cairn import execctx

THREAD_C = """#include "ch.h"
static THD_WORKING_AREA(wa, 256);
static void helper(void)
{
    shared_put();
}
static THD_FUNCTION(worker, arg)
{
    (void)arg;
    while (true) { helper(); }
}
void start(void)
{
    chThdCreateStatic(wa, sizeof(wa), NORMALPRIO, worker, NULL);
    chThdCreateFromHeap(NULL, 256, "h", NORMALPRIO, heap_worker, NULL);
}
CH_IRQ_HANDLER(VectorE0)
{
    CH_IRQ_PROLOGUE();
    shared_put();
    CH_IRQ_EPILOGUE();
}
static void heap_worker(void *p)
{
    (void)p;
}
void shared_put(void)
{
}
"""
THREAD_FUNCS = [("thread.c", "helper", 3, 6), ("thread.c", "worker", 7, 11), ("thread.c", "start", 12, 16),
                ("thread.c", "CH_IRQ_HANDLER", 17, 22), ("thread.c", "heap_worker", 23, 26),
                ("thread.c", "shared_put", 27, 29)]
THREAD_CALLS = [("worker", "helper", 10), ("helper", "shared_put", 5), ("CH_IRQ_HANDLER", "shared_put", 20)]

NET_C = """#include "lwip/netifapi.h"
static err_t out_fn(struct netif *n, struct pbuf *p)
{
    return ERR_OK;
}
static void removed(struct netif *n)
{
}
static void up_cb(void *p)
{
}
static void reconf(void *p)
{
}
err_t my_init(struct netif *netif)
{
    netif->linkoutput = out_fn;
    netif_set_remove_callback(netif, &removed);
    return ERR_OK;
}
static THD_FUNCTION(net_thread, arg)
{
    tcpip_callback_fn cb = NULL;
    if (!cb)
        cb = up_cb;
    netifapi_netif_add(&nif, NULL, NULL, NULL, NULL, my_init, tcpip_input);
    tcpip_callback_with_block(cb, &nif, 0);
    tcpip_callback((tcpip_callback_fn)reconf, NULL);
}
s32_t vlan_hook(const struct netif *n)
{
    return 5;
}
"""
NET_FUNCS = [("net.c", "out_fn", 2, 5), ("net.c", "removed", 6, 8), ("net.c", "up_cb", 9, 11),
             ("net.c", "reconf", 12, 14), ("net.c", "my_init", 15, 20), ("net.c", "net_thread", 21, 29),
             ("net.c", "vlan_hook", 30, 33)]
LWIPOPTS = "#define LWIP_HOOK_VLAN_SET(netif, p, src, dst, eth_type) vlan_hook(netif)\n"


def _graph(tmp_path, files, funcs, calls=()):
    """A graph.db with code-review-graph's tables: File nodes for `files`,
    Function nodes (file, name, line_start, line_end) and CALLS edges
    (source name, raw target, line)."""
    db = tmp_path / ".code-review-graph" / "graph.db"
    db.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE nodes (id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT, name TEXT, "
                "qualified_name TEXT UNIQUE, file_path TEXT, line_start INT, line_end INT, language TEXT, "
                "parent_name TEXT, params TEXT, return_type TEXT, modifiers TEXT, is_test INT DEFAULT 0, "
                "file_hash TEXT, extra TEXT DEFAULT '{}', updated_at REAL, signature TEXT, symbol TEXT)")
    con.execute("CREATE TABLE edges (id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT, source_qualified TEXT, "
                "target_qualified TEXT, file_path TEXT, line INT, extra TEXT DEFAULT '{}', "
                "confidence REAL DEFAULT 1.0, updated_at REAL)")
    for name, src in files.items():
        f = tmp_path / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(src)
        con.execute("INSERT INTO nodes (kind, name, qualified_name, file_path, line_start, line_end, language, "
                    "file_hash) VALUES ('File', ?, ?, ?, 1, 999, 'c', 'h1')", (str(f), str(f), str(f)))
    qn = {}
    for fname, name, ls, le in funcs:
        f = str(tmp_path / fname)
        q = f"{f}::{name}()"
        qn[name] = q
        con.execute("INSERT INTO nodes (kind, name, qualified_name, file_path, line_start, line_end, language, "
                    "file_hash) VALUES ('Function', ?, ?, ?, ?, ?, 'c', 'h1')", (name.split(".")[-1], q, f, ls, le))
    for src, tgt, line in calls:
        con.execute("INSERT INTO edges (kind, source_qualified, target_qualified, file_path, line) "
                    "VALUES ('CALLS', ?, ?, ?, ?)", (qn[src], tgt, qn[src].split("::")[0], line))
    con.commit()
    con.close()
    return db


def _ctx(db, name):
    con = sqlite3.connect(db)
    rows = con.execute("SELECT context, via, confidence FROM cairn_exec_ctx WHERE name = ?", (name,)).fetchall()
    con.close()
    return {c: (via, conf) for c, via, conf in rows}


# Verifies: THD_FUNCTION, chThdCreateStatic (4th arg), chThdCreateFromHeap (5th
# arg) and CH_IRQ_HANDLER entries are found, the handler is found even though
# its node still carries the macro's name, and contexts follow CALLS with a path.
def test_threads_and_isrs(tmp_path):
    db = _graph(tmp_path, {"thread.c": THREAD_C}, THREAD_FUNCS, THREAD_CALLS)
    execctx.ensure(db)
    put = _ctx(db, "shared_put")
    assert set(put) == {"thread:worker", "isr:VectorE0"}
    assert put["thread:worker"][0].endswith("worker -> helper -> shared_put")
    assert put["thread:worker"][1] == "extracted"
    assert set(_ctx(db, "heap_worker")) == {"thread:heap_worker"}
    assert _ctx(db, "start") == {}
    rows = execctx.shared(db)
    assert [r[1] for r in rows] == ["shared_put"]


# Verifies: tcpip contexts come from netif fields, netif callbacks, casts, a
# function pointer held in a local (inferred) and an lwipopts.h hook; with core
# locking on, the netifapi init function runs in the calling thread.
def test_tcpip_callbacks_and_core_locking(tmp_path):
    db = _graph(tmp_path, {"net.c": NET_C, "inc/lwipopts.h": LWIPOPTS}, NET_FUNCS)
    execctx.ensure(db)
    assert _ctx(db, "out_fn")["tcpip"][1] == "extracted"
    assert _ctx(db, "removed")["tcpip"][1] == "extracted"
    assert _ctx(db, "reconf")["tcpip"][1] == "extracted"
    up = _ctx(db, "up_cb")["tcpip"]
    assert up[1] == "inferred" and "via cb" in up[0]
    assert "hook LWIP_HOOK_VLAN_SET" in _ctx(db, "vlan_hook")["tcpip"][0]
    init = _ctx(db, "my_init")
    assert set(init) == {"thread:net_thread"} and "netifapi_netif_add" in init["thread:net_thread"][0]
    assert "thread:net_thread" not in _ctx(db, "out_fn")    # registration is not a call


# Verifies: with LWIP_TCPIP_CORE_LOCKING 0 the netifapi init function runs in tcpip.
def test_no_core_locking_moves_netifapi_to_tcpip(tmp_path):
    opts = LWIPOPTS + "#define LWIP_TCPIP_CORE_LOCKING 0\n"
    db = _graph(tmp_path, {"net.c": NET_C, "lwipopts.h": opts}, NET_FUNCS)
    assert execctx.ensure(db)["core_locking"] is False
    assert set(_ctx(db, "my_init")) == {"tcpip"}


# Verifies: a bare call name with several definitions reaches all of them as
# "inferred", while the same-file candidate wins outright.
def test_bare_name_ambiguity(tmp_path):
    a = "static void util(void)\n{\n}\n"
    caller = "static THD_FUNCTION(t1, arg)\n{\n    util();\n}\nstatic void util(void)\n{\n}\n"
    funcs = [("a.c", "util", 1, 3), ("b.c", "util", 1, 3), ("c.c", "t1", 1, 4), ("c.c", "util", 5, 7)]
    db = _graph(tmp_path, {"a.c": a, "b.c": a, "c.c": caller}, funcs, [("t1", "util", 3)])
    execctx.ensure(db)
    con = sqlite3.connect(db)
    rows = con.execute("SELECT qualified_name, confidence FROM cairn_exec_ctx WHERE name = 'util'").fetchall()
    assert rows == [(str(tmp_path / "c.c") + "::util()", "extracted")]
    con.execute("DELETE FROM nodes WHERE qualified_name LIKE ?", ("%c.c::util()",))
    con.commit()
    con.close()
    execctx.ensure(db, force=True)
    con = sqlite3.connect(db)
    rows = con.execute("SELECT confidence FROM cairn_exec_ctx WHERE name = 'util'").fetchall()
    assert rows == [("inferred",), ("inferred",)]


# Verifies: a member call is narrowed to the class of the receiver's declared
# type, so a same-named method of another class is not reached.
def test_member_call_uses_receiver_type(tmp_path):
    hdr = ("template <typename T, int N> class Vec {\n    bool contains(T v) const { return true; }\n};\n"
           "class Map {\n    bool contains(int k) const { return false; }\n};\n")
    src = "static Vec<int*, 3> items;\nstatic THD_FUNCTION(t3, arg)\n{\n    items.contains(0);\n}\n"
    funcs = [("c.hpp", "Vec.contains", 2, 2), ("c.hpp", "Map.contains", 5, 5), ("u.cpp", "t3", 2, 5)]
    db = _graph(tmp_path, {"c.hpp": hdr, "u.cpp": src}, funcs, [("t3", "contains", 4)])
    execctx.ensure(db)
    con = sqlite3.connect(db)
    rows = con.execute("SELECT qualified_name, confidence FROM cairn_exec_ctx WHERE name = 'contains'").fetchall()
    assert rows == [(str(tmp_path / "c.hpp") + "::Vec.contains()", "extracted")]


# Verifies: a range-for over a container reaches its class's begin() and end().
def test_range_for_calls_begin_end(tmp_path):
    hdr = ("template <typename T> class Vec {\n    T* begin()\n    {\n        return 0;\n    }\n"
           "    T* end()\n    {\n        return 0;\n    }\n};\n")
    src = "static Vec<int> items;\nstatic THD_FUNCTION(t5, arg)\n{\n    for (auto i : items) {\n    }\n}\n"
    funcs = [("v.hpp", "Vec.begin", 2, 5), ("v.hpp", "Vec.end", 6, 9), ("u.cpp", "t5", 2, 6)]
    db = _graph(tmp_path, {"v.hpp": hdr, "u.cpp": src}, funcs)
    execctx.ensure(db)
    assert "range-for" in _ctx(db, "begin")["thread:t5"][0]
    assert _ctx(db, "end")["thread:t5"][1] == "extracted"
# Verifies: `std::find(` does not resolve to a project class's find(), and
# neither does a member call on an object of a type outside the graph.
def test_namespace_qualified_call_is_not_a_member(tmp_path):
    hdr = "class Map {\n    int find(int k)\n    {\n        return k;\n    }\n};\n"
    src = "static THD_FUNCTION(t4, arg)\n{\n    std::find(a, b, 0);\n}\n"
    funcs = [("m.hpp", "Map.find", 2, 5), ("u.cpp", "t4", 1, 4)]
    db = _graph(tmp_path, {"m.hpp": hdr, "u.cpp": src}, funcs, [("t4", "find", 3)])
    execctx.ensure(db)
    assert _ctx(db, "find") == {}
    # Nor does a member call on an object whose type the graph does not know.
    src = "static std::array<int, 4> arr;\nstatic THD_FUNCTION(t4, arg)\n{\n    arr.find(0);\n}\n"
    db = _graph(tmp_path / "b", {"m.hpp": hdr, "u.cpp": src}, funcs, [("t4", "find", 4)])
    execctx.ensure(db)
    assert _ctx(db, "find") == {}


# Verifies: propagation terminates on cycles, stops at the depth cap, and
# prefers a fully resolved path over a shorter inferred one.
def test_propagate_cycles_depth_and_confidence():
    entries = [("thread:t", "t", "o", "extracted")]
    edges = {"t": [("a", False, ""), ("c", True, "")], "a": [("b", False, ""), ("t", False, "")],
             "b": [("a", False, ""), ("c", False, "")]}
    out = execctx.propagate(entries, edges)
    assert out[("c", "thread:t")] == ("o: t -> a -> b -> c", "extracted")
    chain = {f"n{i}": [(f"n{i + 1}", False, "")] for i in range(50)}
    out = execctx.propagate([("x", "n0", "o", "extracted")], chain, max_depth=5)
    assert ("n5", "x") in out and ("n6", "x") not in out


# Verifies: a function pointer stored in a variable and called through it is
# reached (inferred) from the caller's context.
def test_slot_call_is_inferred(tmp_path):
    src = ("static void (*s_cb)(int);\nstatic void handler(int v)\n{\n}\n"
           "static THD_FUNCTION(t2, arg)\n{\n    s_cb = handler;\n    s_cb(1);\n}\n")
    db = _graph(tmp_path, {"s.c": src}, [("s.c", "handler", 2, 4), ("s.c", "t2", 5, 9)])
    execctx.ensure(db)
    h = _ctx(db, "handler")["thread:t2"]
    assert h[1] == "inferred" and "via s_cb" in h[0]


# Verifies: main() of a BaseStaticThread subclass, through an intermediate
# class, is a thread entry.
def test_cpp_thread_class(tmp_path):
    src = ("class Base : public chibios_rt::BaseStaticThread<256> {\n};\n"
           "class Worker : public Base {\n    void main(void) override\n    {\n        tick();\n    }\n"
           "    void tick()\n    {\n    }\n};\n")
    db = _graph(tmp_path, {"w.cpp": src}, [("w.cpp", "Worker.main", 4, 7), ("w.cpp", "Worker.tick", 8, 10)],
                [("Worker.main", "tick", 6)])
    execctx.ensure(db)
    assert set(_ctx(db, "tick")) == {"thread:Worker.main"}


# Verifies: an unchanged graph is not recomputed, and a changed file hash is.
def test_stamp(tmp_path):
    db = _graph(tmp_path, {"thread.c": THREAD_C}, THREAD_FUNCS, THREAD_CALLS)
    assert execctx.ensure(db) is not None
    assert execctx.ensure(db) is None
    con = sqlite3.connect(db)
    con.execute("UPDATE nodes SET file_hash = 'h2' WHERE kind = 'File'")
    con.commit()
    con.close()
    assert execctx.ensure(db) is not None


# Verifies: the CLI takes a repo directory and prints contexts and shared functions.
def test_cli(tmp_path, capsys):
    _graph(tmp_path, {"thread.c": THREAD_C}, THREAD_FUNCS, THREAD_CALLS)
    assert execctx.main(["show", str(tmp_path), "shared_put"]) == 0
    out = capsys.readouterr().out
    assert "thread.c:27" in out and "isr:VectorE0" in out
    assert execctx.main(["shared", str(tmp_path)]) == 0
    assert "shared_put  thread.c:27  [2]" in capsys.readouterr().out


# Verifies: against a real code-review-graph build (which gives a C
# `static THD_FUNCTION` body no node, so a stand-in is used), threads, the ISR and the
# tcpip callbacks are found and shared_put is reachable from both contexts.
def test_real_graph(tmp_path):
    crg = shutil.which("code-review-graph") or str(Path(__file__).parents[1] / ".venv/bin/code-review-graph")
    if not Path(crg).exists():
        pytest.skip("code-review-graph not installed")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "thread.c").write_text(THREAD_C)
    (tmp_path / "src" / "net.c").write_text(NET_C)
    (tmp_path / "src" / "lwipopts.h").write_text(LWIPOPTS)
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    r = subprocess.run([crg, "build", "--repo", str(tmp_path)], capture_output=True, text=True, timeout=300)
    db = tmp_path / ".code-review-graph" / "graph.db"
    if r.returncode != 0 or not db.exists():
        pytest.skip(f"code-review-graph build failed: {r.stderr[-200:]}")
    execctx.ensure(db)
    assert {"thread:worker", "isr:VectorE0"} <= set(_ctx(db, "shared_put"))
    assert "thread:heap_worker" in _ctx(db, "heap_worker")
    assert "tcpip" in _ctx(db, "out_fn") and "tcpip" in _ctx(db, "removed")
    assert "thread:net_thread" in _ctx(db, "my_init")
