"""Tests for cairn/backfill_sessions.py and the session_extract filters it uses."""

import hashlib
import json
import os
import sys
from unittest.mock import patch

import numpy as np
import pytest

try:
    import pysqlite3 as sqlite3  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover
    import sqlite3

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from cairn import backfill_sessions as bf  # noqa: E402
from cairn import config, init_db, session_extract  # noqa: E402


class FakeEmb:
    """Bag-of-words vectors: identical text scores 1.0, unrelated text near 0."""

    DIM = 256

    def embed(self, text, allow_slow=True):
        v = np.zeros(self.DIM, dtype=np.float32)
        for word in text.lower().split():
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.DIM] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def cosine_similarity(self, a, b):
        return float(np.dot(a, b))

    def to_blob(self, v):
        return np.asarray(v, dtype=np.float32).tobytes()

    def from_blob(self, b):
        return np.frombuffer(b, dtype=np.float32)

    def find_nearest(self, conn, text, limit=1):
        q = self.embed(text)
        rows = conn.execute(
            "SELECT id, embedding FROM memories WHERE embedding IS NOT NULL").fetchall()
        scored = sorted(({"id": i, "similarity": self.cosine_similarity(q, self.from_blob(b))}
                         for i, b in rows), key=lambda r: -r["similarity"])
        return scored[:limit]

    def upsert_vec_index(self, conn, memory_id, blob):
        return True


class NoEmb(FakeEmb):
    def embed(self, text, allow_slow=True):
        return None


@pytest.fixture
def conn(tmp_path, monkeypatch):
    monkeypatch.setenv("CAIRN_STATE_DIR", str(tmp_path / "state"))
    db = str(tmp_path / "cairn.db")
    with patch.object(init_db, "DB_PATH", db):
        init_db.init()
    c = sqlite3.connect(db)
    yield c
    c.close()


def _rec(kind, text, ts, **extra):
    return {"type": kind, "timestamp": ts, "sessionId": "s1", "cwd": "/work/proj-x",
            "entrypoint": "cli", "message": {"role": kind, "content": text}, **extra}


def _write(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n")
    return path


def _turn(i, role, text, ts="2026-11-02T03:00:00Z"):
    return {"idx": i, "role": role, "text": text, "timestamp": ts,
            "has_tools": False, "tool_summary": ""}


# ------------------------------------------------------------ reading

def test_load_turns_skips_sidechain_meta_and_optional_summary(tmp_path):
    path = _write(tmp_path / "t.jsonl", [
        _rec("user", "continued summary", "2026-11-02T03:00:00Z", isCompactSummary=True),
        _rec("user", "harness note", "2026-11-02T03:00:01Z", isMeta=True),
        _rec("assistant", "subagent work", "2026-11-02T03:00:02Z", isSidechain=True),
        _rec("user", "real question", "2026-11-02T03:00:03Z"),
        _rec("assistant", "real answer [cairn-note]: # '{\"type\":\"fact\"}'", "2026-11-02T03:00:04Z"),
    ])
    texts = [t["text"] for t in session_extract.load_turns(str(path))]
    assert texts == ["continued summary", "real question", "real answer"]
    texts = [t["text"] for t in session_extract.load_turns(str(path), skip_compact_summary=True)]
    assert texts == ["real question", "real answer"]


def test_read_session_metadata_and_skip_reasons(tmp_path):
    body = "detail " * 100
    path = _write(tmp_path / "proj" / "abc-123.jsonl", [
        _rec("user", body, "2026-11-02T03:00:00Z"),
        _rec("assistant", body, "2026-11-02T03:01:00Z"),
        _rec("user", body, "2026-11-02T03:02:00Z"),
        _rec("assistant", body, "2026-11-02T03:03:00Z"),
    ])
    meta = bf.read_session(path)
    assert meta["session_id"] == "abc-123"
    assert meta["cwd"] == "/work/proj-x"
    assert meta["first_ts"] == "2026-11-02T03:00:00Z"
    assert meta["last_ts"] == "2026-11-02T03:03:00Z"
    assert bf.skip_reason(meta) is None
    assert bf.skip_reason({**meta, "entrypoint": "sdk-cli"}) == "headless run"
    assert bf.skip_reason({**meta, "entrypoint": "sdk-cli"}, include_headless=True) is None
    assert bf.skip_reason({**meta, "turns": meta["turns"][:1]}) == "too few user turns"


def test_find_transcripts_ignores_subagent_files(tmp_path):
    _write(tmp_path / "proj" / "main.jsonl", [])
    _write(tmp_path / "proj" / "main" / "subagents" / "agent-1.jsonl", [])
    assert [p.name for p in bf.find_transcripts(str(tmp_path))] == ["main.jsonl"]


# ------------------------------------------------------------ slicing

def test_chunk_turns_fits_in_one_slice():
    turns = [_turn(i, "user", "x" * 100) for i in range(5)]
    assert bf.chunk_turns(turns, 10_000, 2) == [turns]


def test_chunk_turns_splits_on_boundaries_with_overlap():
    turns = [_turn(i, "user", "x" * 940) for i in range(10)]  # 1000 chars each with header
    chunks = bf.chunk_turns(turns, 3000, 1)
    assert [[t["idx"] for t in c] for c in chunks] == [
        [0, 1, 2], [2, 3, 4], [4, 5, 6], [6, 7, 8], [8, 9]]


def test_chunk_turns_drops_overlap_that_leaves_no_room():
    turns = [_turn(0, "user", "x" * 2000), _turn(1, "user", "y" * 2000)]
    chunks = bf.chunk_turns(turns, 3000, 1)
    assert [[t["idx"] for t in c] for c in chunks] == [[0], [1]]


def test_render_chunk_clips_an_oversized_turn():
    out = bf.render_chunk([_turn(0, "user", "a" * 50 + "b" * 50)], 20)
    assert "a" * 10 + "\n[...]\n" + "b" * 10 in out


# ------------------------------------------------------------ distilling

def test_parse_entries_keeps_valid_objects_only():
    reply = 'Here:\n```json\n[{"type":"Fact","topic":" t ","content":"c  d","keywords":"k1, k2"},' \
            '"stray string", {"type":"opinion","topic":"t","content":"c"}, {"type":"fact","topic":"","content":"c"}]\n```'
    entries = bf.parse_entries(reply)
    assert entries == [{"type": "fact", "topic": "t", "content": "c d",
                        "keywords": ["k1, k2"], "facts": []}]


def test_parse_entries_rejects_reply_without_array():
    with pytest.raises(ValueError):
        bf.parse_entries("I could not find anything.")


def test_distill_retries_then_gives_up():
    calls = []

    def bad_llm(prompt, timeout, model):
        calls.append(model)
        return "not json"

    assert bf.distill("text", "p", "2026-11-02", "s 1/1", model="m", timeout=1,
                      retries=1, call_llm=bad_llm) is None
    assert calls == ["m", "m"]


def test_build_prompt_keeps_literal_braces():
    prompt = bf.build_prompt("TRANSCRIPT BODY {x}", "proj", "2026-11-02", "s 1/1")
    assert '{"type": "...",' in prompt
    assert prompt.rstrip().endswith("TRANSCRIPT BODY {x}")


@pytest.mark.parametrize("text,flagged", [
    ("password=hunter2x", True),
    ("api_key: abcd1234efgh", True),
    ("token ghp_" + "A" * 36, True),
    ("AKIA" + "B" * 16, True),
    ("-----BEGIN OPENSSH PRIVATE KEY-----", True),
    ("skill-transcript-ingest-backfill-tool", False),
    ("max_tokens=4096 in config", False),
    ("credentials live in ~/.config/confluence_sync.env", False),
])
def test_secret_filter(text, flagged):
    assert bool(bf._SECRET_RE.search(text)) is flagged


# ------------------------------------------------------------ storing

def _entry(t, topic, content, **kw):
    return {"type": t, "topic": topic, "content": content,
            "keywords": kw.get("keywords", []), "facts": kw.get("facts", [])}


def _existing(conn, emb, t, topic, content, project="proj"):
    text = f"{project} {t} {topic} {content}"
    conn.execute("INSERT INTO memories (type, topic, content, embedding, session_id, project) "
                 "VALUES (?, ?, ?, ?, 'live-1', ?)",
                 (t, topic, content, emb.to_blob(emb.embed(text)), project))
    return conn.execute("SELECT last_insert_rowid()").fetchone()[0]


def test_store_is_add_only(conn):
    emb = FakeEmb()
    old_id = _existing(conn, emb, "fact", "build flags", "the build uses flag A and flag B today")
    ids, skipped = bf.store_entries(
        conn, [_entry("fact", "build flags", "the build uses flag A and flag B")],
        session_id="s1", project="proj", created_at="2026-11-02 03:00:00", emb=emb, accepted=[])
    assert ids == [] and skipped == {"same topic stored": 1}
    row = conn.execute("SELECT content, archived_reason FROM memories WHERE id = ?",
                       (old_id,)).fetchone()
    assert row == ("the build uses flag A and flag B today", None)


def test_store_inserts_with_session_time_and_provenance(conn):
    emb = FakeEmb()
    ids, skipped = bf.store_entries(
        conn, [_entry("decision", "queue choice", "chose a ring buffer over a linked list",
                      keywords=["why a ring buffer"], facts=["file:src/q.c"])],
        session_id="s1", project="proj", created_at="2026-11-02 03:00:00", emb=emb, accepted=[])
    assert len(ids) == 1 and skipped == {}
    row = conn.execute("SELECT session_id, project, source_ref, created_at, updated_at, "
                       "keywords, facts, topic_embedding IS NOT NULL FROM memories WHERE id = ?",
                       (ids[0],)).fetchone()
    assert row == ("s1", "proj", config.SESSION_BACKFILL_VERSION, "2026-11-02 03:00:00",
                   "2026-11-02 03:00:00", "why a ring buffer", "file:src/q.c", 1)


def test_store_skips_stored_duplicate_and_repeat_within_session(conn):
    emb = FakeEmb()
    long = "the daemon listens on port 47390 for container shims " * 4
    _existing(conn, emb, "fact", "old topic", long)
    accepted = []
    entries = [_entry("fact", "old topic x", long),
               _entry("skill", "restart", "restart the proxy with cairn-proxy restart"),
               _entry("skill", "restart", "restart it with cairn-proxy restart please")]
    ids, skipped = bf.store_entries(conn, entries, session_id="s1", project="proj",
                                    created_at=None, emb=emb, accepted=accepted)
    assert len(ids) == 1
    assert skipped == {"duplicate stored": 1, "repeat within session": 1}


def test_store_drops_secrets(conn):
    ids, skipped = bf.store_entries(
        conn, [_entry("fact", "bench login", "bench login is admin", facts=["password=hunter22"])],
        session_id="s1", project="proj", created_at=None, emb=FakeEmb(), accepted=[])
    assert ids == [] and skipped == {"secret": 1}


def test_store_refuses_without_embedder(conn):
    with pytest.raises(RuntimeError):
        bf.store_entries(conn, [_entry("fact", "t", "c")], session_id="s1", project="p",
                         created_at=None, emb=NoEmb(), accepted=[])


# ------------------------------------------------------------ known sessions, retract

def test_session_known_and_retract_allows_rerun(conn):
    assert not bf.session_known(conn, "s1")
    conn.execute("INSERT INTO sessions (session_id, project) VALUES ('live', 'p')")
    assert bf.session_known(conn, "live")
    conn.execute("INSERT INTO sessions (session_id, project) VALUES ('backfill-old', 'p')")
    assert bf.session_known(conn, "old")

    meta = {"session_id": "s1", "path": "/x/s1.jsonl", "first_ts": "2026-11-02T03:00:00Z"}
    bf.register_session(conn, meta, "p")
    bf.store_entries(conn, [_entry("fact", "t", "some content here")], session_id="s1",
                     project="p", created_at=None, emb=FakeEmb(), accepted=[])
    assert bf.session_known(conn, "s1")
    assert conn.execute("SELECT started_at FROM sessions WHERE session_id = 's1'"
                        ).fetchone()[0] == "2026-11-02 03:00:00"

    assert bf.retract(conn, "other") == 0
    assert bf.retract(conn) == 1
    assert not bf.session_known(conn, "s1")


# ------------------------------------------------------------ one session end to end

def _meta(tmp_path, n_turns=4):
    body = "we decided to use a ring buffer " * 10
    recs = []
    for i in range(n_turns):
        role = "user" if i % 2 == 0 else "assistant"
        recs.append(_rec(role, f"{body} {i}", f"2026-11-02T03:0{i}:00Z"))
    return bf.read_session(_write(tmp_path / "proj" / "s1.jsonl", recs))


def test_backfill_session_stores_and_registers(conn, tmp_path):
    reply = json.dumps([{"type": "decision", "topic": "queue", "content": "chose a ring buffer"}])
    s = bf.backfill_session(conn, _meta(tmp_path), "proj", emb=FakeEmb(), model="m",
                            dry_run=False, call_llm=lambda p, timeout, model: reply)
    assert (s["slices"], s["entries"], s["stored"], s["failed_slices"]) == (1, 1, 1, 0)
    assert bf.session_known(conn, "s1")
    assert conn.execute("SELECT created_at FROM memories WHERE session_id = 's1'"
                        ).fetchone()[0] == "2026-11-02 03:03:00"


def test_backfill_session_failed_calls_leave_session_unknown(conn, tmp_path):
    s = bf.backfill_session(conn, _meta(tmp_path), "proj", emb=FakeEmb(), model="m",
                            dry_run=False, call_llm=lambda p, timeout, model: "nope")
    assert s["failed_slices"] == 1 and s["stored"] == 0
    assert not bf.session_known(conn, "s1")


def test_backfill_session_dry_run_writes_nothing(conn, tmp_path, capsys):
    reply = json.dumps([{"type": "fact", "topic": "t", "content": "c"}])
    bf.backfill_session(conn, _meta(tmp_path), "proj", emb=None, model="m",
                        dry_run=True, call_llm=lambda p, timeout, model: reply)
    assert "[fact] t: c" in capsys.readouterr().out
    assert conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 0
    assert not bf.session_known(conn, "s1")
