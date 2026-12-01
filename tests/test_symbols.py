"""Tests for symbol keys (cairn.symbols), the read log reader (cairn.readlog),
the [cm] sym fields and the keyed --knowledge join."""
import json
import shutil
import sqlite3
import subprocess
import time
from pathlib import Path

import pytest

from cairn import graph, readlog, symbols

SRC = """#include "x.h"
static int counter;

static int bump(int by)
{
    counter += by;
    return counter;
}

int api(void)
{
    return bump(1);
}
"""


@pytest.fixture
def repo(tmp_path):
    crg = shutil.which("code-review-graph") or str(Path(__file__).parents[1] / ".venv/bin/code-review-graph")
    if not Path(crg).exists():
        pytest.skip("code-review-graph not installed")
    r = tmp_path / "demo-repo"
    (r / "src").mkdir(parents=True)
    (r / "src" / "a.c").write_text(SRC)
    subprocess.run(["git", "init", "-q", str(r)], check=True)
    subprocess.run(["git", "-C", str(r), "remote", "add", "origin", "git@example.com:org/demo-repo.git"], check=True)
    subprocess.run(["git", "-C", str(r), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(r), "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "x"], check=True)
    out = subprocess.run([crg, "build", "--repo", str(r)], capture_output=True, text=True, timeout=300)
    if out.returncode or not (r / ".code-review-graph" / "graph.db").exists():
        pytest.skip("code-review-graph build failed")
    symbols.repo_root.cache_clear(); symbols.repo_name.cache_clear(); symbols.find_repo.cache_clear()
    return r


@pytest.fixture
def cairn_db(tmp_path, monkeypatch):
    db = tmp_path / "cairn.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE memories (id INTEGER PRIMARY KEY, type TEXT, topic TEXT, content TEXT, "
                "updated_at TEXT, associated_files TEXT, deleted_at TEXT, archived_reason TEXT)")
    con.commit(); con.close()
    monkeypatch.setattr(graph, "_cairn_db_path", lambda: str(db))
    return db


def _add_memory(db, mid, content, topic="t"):
    con = sqlite3.connect(db)
    con.execute("INSERT INTO memories (id, type, topic, content, updated_at) VALUES (?, 'fact', ?, ?, '2026-12-01')",
                (mid, topic, content))
    con.commit()
    return con


# Verifies: a name ref resolves to the graph span, the repo by origin name and
# a body hash; a line ref resolves to the smallest enclosing symbol; a
# file-scope variable (added by cfix) resolves.
def test_resolve_forms(repo):
    k = symbols.resolve("src/a.c::bump", cwd=str(repo))
    assert (k["repo"], k["file"], k["symbol"], k["line_start"], k["line_end"]) == ("demo-repo", "src/a.c", "bump", 4, 8)
    assert k["body_hash"] and k["commit"]
    assert symbols.resolve("src/a.c:12", cwd=str(repo))["symbol"] == "api"
    assert symbols.resolve("src/a.c::counter", cwd=str(repo))["kind"] == "Variable"
    assert symbols.resolve("demo-repo:src/a.c::api", cwd=str(repo))["line_start"] == 10
    assert symbols.resolve("src/a.c::nope", cwd=str(repo)) is None


# Verifies: whitespace-only changes keep the hash; a body change alters it.
def test_body_hash_ignores_formatting(tmp_path):
    p = tmp_path / "f.c"
    p.write_text("int f(void)\n{\n    return 1;\n}\n")
    h = symbols.body_hash(str(p), 1, 4)
    p.write_text("int  f(void)\n{\n\n        return 1;\n}\n")
    assert symbols.body_hash(str(p), 1, 5) == h
    p.write_text("int f(void)\n{\n    return 2;\n}\n")
    assert symbols.body_hash(str(p), 1, 4) != h


# Verifies: evidence is "read" when a logged read overlaps the symbol and
# "named" otherwise; an explicit evidence value wins; links report "changed"
# once the body differs from the linked hash.
def test_link_evidence_and_staleness(repo, cairn_db):
    con = _add_memory(cairn_db, 1, "bump mutates counter without a lock")
    path = str(repo / "src" / "a.c")
    assert symbols.link_memory(con, 1, ["src/a.c::bump"], "sync", cwd=str(repo), read_spans=[(path, 5, 6)]) == 1
    con.execute("INSERT INTO memories (id, type, topic, content, updated_at) "
                "VALUES (2, 'fact', 't', 'api returns bump(1)', '2026-12-01')")
    symbols.link_memory(con, 2, "src/a.c::api", cwd=str(repo))
    symbols.link_memory(con, 2, "src/a.c::counter", evidence="ran", cwd=str(repo))
    con.commit()
    ev = {(r[0], r[1]): r[2] for r in con.execute("SELECT memory_id, symbol, evidence FROM symbol_links")}
    assert ev == {(1, "bump"): "read", (2, "api"): "named", (2, "counter"): "ran"}

    cur = symbols.resolve("src/a.c::bump", cwd=str(repo))
    assert symbols.links_for(con, "bump", current=cur)[0]["status"] == "current"
    (repo / "src" / "a.c").write_text(SRC.replace("counter += by;", "counter += 2 * by;"))
    cur = symbols.resolve("src/a.c::bump", cwd=str(repo))
    assert symbols.links_for(con, "bump", current=cur)[0]["status"] == "changed"


# Verifies: --knowledge lists keyed facts with their kind and status ahead of
# name-only mentions, and labels mentions as unkeyed.
def test_knowledge_keyed_before_mentions(repo, cairn_db):
    con = _add_memory(cairn_db, 1, "bump mutates counter without a lock")
    symbols.link_memory(con, 1, ["src/a.c::bump"], "sync", cwd=str(repo))
    con.commit(); con.close()
    out = graph.knowledge("bump", str(repo))
    assert out.splitlines()[0] == "facts:"
    assert "[1] [sync] fact/t" in out and "CHANGED" not in out


# Verifies: the read log reader returns spans for a session within the window.
def test_readlog_spans(tmp_path, monkeypatch):
    monkeypatch.setattr(readlog, "LOG_DIR", tmp_path)
    now = time.time()
    (tmp_path / time.strftime("%Y-%m-%d.jsonl", time.localtime(now))).write_text(
        json.dumps({"ts": now, "session": "s1", "path": "/a.c", "ls": 1, "le": 9}) + "\n" +
        json.dumps({"ts": now, "session": "s2", "path": "/b.c", "ls": 3, "le": 4}) + "\n")
    assert readlog.spans(session_id="s1") == [("/a.c", 1, 9)]
    assert len(readlog.spans()) == 2


# Verifies: the [cm] parser carries sym, sk and ev through to the entry.
def test_parser_sym_fields():
    import sys
    sys.path.insert(0, str(Path(__file__).parents[1]))
    from hooks.parser import parse_memory_block
    text = ("answer\n\n[cm]: # '" + json.dumps({"e": [{"t": "fact", "to": "x", "c": "y",
            "sym": ["src/a.c::bump"], "sk": "sync", "ev": "read"}], "ok": True, "ctx": "s", "kw": ["k"]}) + "'")
    e = parse_memory_block(text).entries[0]
    assert (e["symbols"], e["fact_kind"], e["evidence"]) == (["src/a.c::bump"], "sync", "read")


# Verifies: under CAIRN_ISOLATED=1 (review verifiers) --context-pack carries no
# memories, so keyed findings and facts cannot anchor an independent check.
def test_context_pack_isolated_has_no_memories(repo, cairn_db, monkeypatch):
    con = _add_memory(cairn_db, 1, "bump mutates counter without a lock")
    symbols.link_memory(con, 1, ["src/a.c::bump"], "sync", cwd=str(repo))
    con.commit(); con.close()
    assert "Memories:" in graph.context_pack("bump", str(repo))
    monkeypatch.setenv("CAIRN_ISOLATED", "1")
    assert "Memories:" not in graph.context_pack("bump", str(repo))


# Verifies: a repo-qualified ref whose file exists only on a branch checked out
# in a worktree (not in the main checkout) still resolves, through the worktree.
def test_repo_ref_falls_back_to_worktree(repo, tmp_path, monkeypatch):
    monkeypatch.setattr(symbols, "find_repo", lambda name, cwd=None: str(repo) if name == "demo-repo" else None)
    wt = tmp_path / "wt"
    subprocess.run(["git", "-C", str(repo), "worktree", "add", "-q", "-b", "feature", str(wt)], check=True)
    (wt / "src" / "new.c").write_text("int fresh(void)\n{\n    return 3;\n}\n")
    k = symbols.resolve("demo-repo:src/new.c::fresh", cwd="/")
    assert k and k["symbol"] == "fresh" and k["path"].startswith(str(wt))


# Verifies: a key carries the overload's signature, and resolving with it picks
# that overload rather than whichever one shares the name.
def test_overload_resolved_by_qualified(tmp_path):
    crg = shutil.which("code-review-graph") or str(Path(__file__).parents[1] / ".venv/bin/code-review-graph")
    if not Path(crg).exists():
        pytest.skip("code-review-graph not installed")
    r = tmp_path / "ov"
    (r / "src").mkdir(parents=True)
    (r / "src" / "v.hpp").write_text(
        "struct V\n{\n    int& at(int i)\n    {\n        return d[i];\n    }\n"
        "    const int& at(int i) const\n    {\n        return d[i + 0];\n    }\n    int d[4];\n};\n")
    subprocess.run(["git", "init", "-q", str(r)], check=True)
    subprocess.run([crg, "build", "--repo", str(r)], capture_output=True, timeout=300)
    symbols.repo_root.cache_clear()
    const = symbols.resolve("src/v.hpp:9", cwd=str(r))
    assert const and "const" in const["qualified"] and const["line_start"] == 7
    again = symbols.resolve("src/v.hpp::at", cwd=str(r), qual=const["qualified"])
    assert again["line_start"] == 7 and again["body_hash"] == const["body_hash"]
    assert symbols.resolve("src/v.hpp::at", cwd=str(r), qual="V.at(long)") is None


# Verifies: a fact's MACRO=value dependency is judged in the outermost
# checkout: a project's own config header shadows the library's of the same
# name, an opt.h-style guarded default only counts when nothing overrides it,
# and conflicting hard definitions are reported as ambiguous.
def test_check_deps_shadowing_and_defaults(tmp_path):
    root = tmp_path / "app"
    (root / "include").mkdir(parents=True)
    (root / "lib" / "include").mkdir(parents=True)
    (root / "lib" / "lwip").mkdir(parents=True)
    (root / "lib" / "lwip" / "opt.h").write_text(
        "#if !defined REMOVE_CB || defined __DOXYGEN__\n#define REMOVE_CB 0\n#endif\n"
        "#ifndef CORE_LOCK_INPUT\n#define CORE_LOCK_INPUT 0\n#endif\n")
    (root / "lib" / "include" / "lwipopts.h").write_text("#define REMOVE_CB 1\n#define PRIO (LOWPRIO + 2)\n")
    (root / "include" / "lwipopts.h").write_text("#define PRIO 3\n")
    (root / "include" / "board.h").write_text("#define TWICE 1\n")
    (root / "lib" / "include" / "board_extra_conf.h").write_text("#define TWICE 2\n")
    (root / "lib" / "src.c").write_text("int x;\n")
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    symbols._config_defs.cache_clear(); symbols.repo_root.cache_clear()
    got = {d.split("=")[0]: (st, det) for d, st, det in symbols.check_deps(
        ["REMOVE_CB=1", "CORE_LOCK_INPUT=0", "PRIO=LOWPRIO+2", "TWICE=1", "MISSING=1"], str(root / "lib" / "src.c"))}
    assert got["REMOVE_CB"][0] == "DIFFERS" and "only a default" in got["REMOVE_CB"][1]   # library header shadowed
    assert got["CORE_LOCK_INPUT"][0] == "default"
    assert got["PRIO"][0] == "DIFFERS" and "include/lwipopts.h = 3" in got["PRIO"][1]
    assert got["TWICE"][0] == "AMBIGUOUS"
    assert got["MISSING"][0] == "unresolved"


# Verifies: the [cm] parser carries a fact's dependencies through.
def test_parser_dep_field():
    import sys
    sys.path.insert(0, str(Path(__file__).parents[1]))
    from hooks.parser import parse_memory_block
    text = ("x\n\n[cm]: # '" + json.dumps({"e": [{"t": "fact", "to": "x", "c": "y", "sym": ["a.c::f"], "sk": "sync",
            "dep": ["LWIP_TCPIP_CORE_LOCKING_INPUT=0"]}], "ok": True, "ctx": "s", "kw": ["k"]}) + "'")
    assert parse_memory_block(text).entries[0]["deps"] == ["LWIP_TCPIP_CORE_LOCKING_INPUT=0"]
