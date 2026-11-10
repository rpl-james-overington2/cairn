"""Graph neighbour-file corrections (spec R3)."""

import json
import os
import sqlite3 as std_sqlite3  # graph.db is a code-review-graph file, opened read-only by graph.py
import sys
import time

try:
    import pysqlite3 as sqlite3  # type: ignore[import-untyped]
except ImportError:
    import sqlite3

import pytest
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import cairn.config as cfg  # noqa: E402
import hooks.pretool_hook as pretool_hook  # noqa: E402
from cairn.graph import neighbour_files  # noqa: E402


def _graph(root, edges, nodes_at=None):
    """Build a minimal .code-review-graph/graph.db under root."""
    gdir = root / ".code-review-graph"
    gdir.mkdir()
    c = sqlite3.connect(str(gdir / "graph.db"))
    c.execute("CREATE TABLE nodes (file_path TEXT, updated_at REAL, qualified_name TEXT)")
    c.execute("CREATE TABLE edges (kind TEXT, source_qualified TEXT, target_qualified TEXT, file_path TEXT)")
    files = {e[1] for e in edges} | {e[2].split('::')[0] for e in edges if e[2].startswith('/')}
    for f in files:
        c.execute("INSERT INTO nodes VALUES (?, ?, ?)", (f, nodes_at or time.time() + 60, f + "::x"))
    for kind, src_file, target in edges:
        c.execute("INSERT INTO edges VALUES (?, ?, ?, ?)", (kind, src_file + "::caller", target, src_file))
    c.commit()
    c.close()


@pytest.fixture
def repo(tmp_path):
    for name in ("a.py", "b.py", "c.py", "__init__.py", "d.py"):
        (tmp_path / name).write_text("x = 1\n")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_a.py").write_text("x = 1\n")
    return tmp_path


def test_neighbours_ordered_by_edge_count_both_directions(repo):
    a, b, c, d = (str(repo / n) for n in ("a.py", "b.py", "c.py", "d.py"))
    _graph(repo, [
        ("CALLS", a, b + "::f"), ("CALLS", a, b + "::g"),         # a -> b twice
        ("CALLS", c, a + "::h"),                                    # c -> a (incoming)
        ("IMPORTS_FROM", a, str(repo / "__init__.py")),             # generic: excluded
        ("CALLS", str(repo / "tests" / "test_a.py"), a + "::h"),    # test: excluded
        ("CALLS", a, "json.dumps"),                                 # unresolved: ignored
        ("CALLS", d, b + "::f"),                                    # unrelated
    ])
    assert neighbour_files(a) == [b, c]
    assert neighbour_files(a, limit=1) == [b]


def test_no_graph_or_unknown_file_fails_open(repo):
    assert neighbour_files(str(repo / "a.py")) == []
    _graph(repo, [("CALLS", str(repo / "b.py"), str(repo / "c.py") + "::f")])
    assert neighbour_files(str(repo / "a.py")) == []


def test_stale_file_returns_nothing(repo):
    a, b = str(repo / "a.py"), str(repo / "b.py")
    _graph(repo, [("CALLS", a, b + "::f")], nodes_at=time.time() - 3600)
    assert neighbour_files(a) == []


def _mem_db(tmp_path):
    path = str(tmp_path / "mem.db")
    c = sqlite3.connect(path)
    c.execute("""CREATE TABLE memories (id INTEGER PRIMARY KEY, type TEXT, topic TEXT, content TEXT,
        associated_files TEXT, session_id TEXT, project TEXT, updated_at TEXT,
        archived_reason TEXT, deleted_at TEXT)""")
    c.commit()
    return path, c


def test_neighbour_sections_exact_path_same_project_capped(repo, tmp_path, monkeypatch):
    a, b, c_ = (str(repo / n) for n in ("a.py", "b.py", "c.py"))
    path, conn = _mem_db(tmp_path)
    rows = [
        (1, "correction", "b gotcha", "b breaks if X", json.dumps([b]), "s0", "proj", "2026-10-02"),
        (2, "correction", "b older", "b older note", json.dumps([b]), "s0", "proj", "2026-10-01"),
        (3, "correction", "c gotcha", "c needs Y", json.dumps([c_]), "s0", "proj", "2026-10-01"),
        (4, "correction", "other project", "nope", json.dumps([b]), "s0", "other", "2026-10-03"),
        (5, "correction", "basename only", "nope", json.dumps(["/elsewhere/b.py"]), "s0", "proj", "2026-10-04"),
        (6, "fact", "not a correction", "nope", json.dumps([b]), "s0", "proj", "2026-10-05"),
        (7, "correction", "same session", "nope", json.dumps([c_]), "sNOW", "proj", "2026-10-06"),
    ]
    conn.executemany("INSERT INTO memories (id, type, topic, content, associated_files, session_id, project, updated_at) "
                     "VALUES (?,?,?,?,?,?,?,?)", rows)
    conn.commit()
    monkeypatch.setattr(pretool_hook, "get_conn", lambda: sqlite3.connect(path))
    monkeypatch.setattr(pretool_hook, "record_metric", lambda *a, **k: None)
    logged = []
    monkeypatch.setattr(pretool_hook, "_log_file_deliveries",
                        lambda items, sid, fp, layer, proj: logged.append((layer, [m["id"] for m in items])))
    monkeypatch.setattr(cfg, "GRAPH_NEIGHBOUR_MAX_MEMORIES", 2)
    with patch("cairn.graph.neighbour_files", return_value=[b, c_]):
        served = set()
        sections, ids = pretool_hook.neighbour_sections(a, "sNOW", served, "proj", set())
    assert ids == [1, 3]                       # newest per neighbour, in neighbour order
    assert served == {1, 3}
    assert "(b.py) [b gotcha]" in sections[0] and "(c.py) [c gotcha]" in sections[0]
    assert logged == [("file-neighbour", [1, 3])]

    # Already-served ids are not backfilled from the same neighbour.
    with patch("cairn.graph.neighbour_files", return_value=[b, c_]):
        assert pretool_hook.neighbour_sections(a, "sNOW", {1, 3}, "proj", set()) == ([], [])
    # A dampened entry is retired, so the next correction takes its slot.
    with patch("cairn.graph.neighbour_files", return_value=[b]):
        assert pretool_hook.neighbour_sections(a, "sNOW", set(), "proj", {1})[1] == [2]

