"""Tests for transcript ingestion: Claude Code JSONL parsing, distill retry,
and per-source archival in insert_memories."""
import json
import sqlite3

import pytest

import cairn.ingest as ingest
import cairn.ingest_transcript as it


def _write_jsonl(path, records):
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n")
    return path


# --- Parsing ---

CLAUDE_CODE_RECORDS = [
    {"type": "permission-mode", "mode": "default"},
    {"type": "user", "message": {"role": "user", "content":
        "<system-reminder>\nCLAUDE.md contents\n</system-reminder>\nWhy does the install hang?"}},
    {"type": "assistant", "message": {"role": "assistant", "content": [
        {"type": "thinking", "thinking": "private reasoning"},
        {"type": "text", "text": "rtk init is waiting on stdin.\n\n[cm]: # '{\"ok\":true}'"},
        {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "ps -ef"}},
    ]}},
    {"type": "user", "message": {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "t1", "content": "PID 72155 rtk init"},
    ]}},
    {"type": "user", "isSidechain": True, "message": {"role": "user", "content": "subagent prompt"}},
    {"type": "user", "isMeta": True, "message": {"role": "user", "content": "meta caveat"}},
    {"type": "user", "message": {"role": "user", "content":
        "<cairn_context layer=\"per-prompt\">old memory</cairn_context>Thanks"}},
    {"type": "attachment", "attachment": {"type": "file"}},
    {"type": "queue-operation", "operation": "enqueue",
     "content": "<task-notification>queued notification</task-notification>"},
    {"type": "system", "subtype": "away_summary", "content": "harness recap text"},
]


def test_read_transcript_parses_claude_code_nested_records(tmp_path):
    path = _write_jsonl(tmp_path / "s.jsonl", CLAUDE_CODE_RECORDS)
    text = it.read_transcript(str(path))
    assert "USER: Why does the install hang?" in text
    assert "ASSISTANT: rtk init is waiting on stdin." in text
    assert '[tool: Bash({"command": "ps -ef"})]' in text
    assert "[result: PID 72155 rtk init]" in text
    assert "USER: Thanks" in text
    assert "UNKNOWN" not in text


def test_read_transcript_drops_injected_and_non_conversation_records(tmp_path):
    path = _write_jsonl(tmp_path / "s.jsonl", CLAUDE_CODE_RECORDS)
    text = it.read_transcript(str(path))
    for absent in ("CLAUDE.md contents", "[cm]:", "old memory", "subagent prompt",
                   "meta caveat", "private reasoning", "permission-mode",
                   "queued notification", "harness recap text"):
        assert absent not in text


def test_parse_jsonl_string_matches_file_reader(tmp_path):
    path = _write_jsonl(tmp_path / "s.jsonl", CLAUDE_CODE_RECORDS)
    assert it._parse_jsonl(path.read_text()) == it.read_transcript(str(path))


def test_parse_jsonl_still_reads_legacy_flat_records():
    raw = "\n".join(json.dumps(r) for r in [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": [{"type": "text", "text": "hi there"}]},
        "not a dict",
    ])
    assert it._parse_jsonl(raw) == "USER: hello\n\nASSISTANT: hi there"


# --- Distillation ---

def test_distill_chunk_retries_a_failed_attempt(monkeypatch):
    replies = [None, [{"type": "fact", "topic": "t", "content": "x" * 30}]]
    calls = []

    def fake_once(*args, **kwargs):
        calls.append(args)
        return replies[len(calls) - 1]

    monkeypatch.setattr(it, "TRANSCRIPT_DISTILL_RETRIES", 1)
    monkeypatch.setattr(it, "_distill_chunk_once", fake_once)
    assert it.distill_chunk("text", "1/1", "proj", "s.jsonl") == replies[1]
    assert len(calls) == 2


def test_distill_chunk_gives_up_after_retries(monkeypatch):
    monkeypatch.setattr(it, "TRANSCRIPT_DISTILL_RETRIES", 1)
    monkeypatch.setattr(it, "_distill_chunk_once", lambda *a, **k: None)
    assert it.distill_chunk("text", "1/1", "proj", "s.jsonl") is None


def test_distill_chunk_drops_non_object_items(monkeypatch):
    good = {"type": "fact", "topic": "t", "content": "x" * 30}
    monkeypatch.setattr(it, "_distill_chunk_once",
                        lambda *a, **k: ["a paragraph echoed as a bare string", good, 3])
    assert it.distill_chunk("text", "1/1", "proj", "s.jsonl") == [good]


# --- insert_memories archival ---

@pytest.fixture
def db(tmp_path, monkeypatch):
    path = str(tmp_path / "cairn.db")
    monkeypatch.setattr(ingest, "DB_PATH", path)
    import cairn.embeddings as emb
    monkeypatch.setattr(emb, "embed", lambda *a, **k: None)
    conn = sqlite3.connect(path)
    conn.execute("""
        CREATE TABLE memories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            type TEXT, topic TEXT, content TEXT, embedding BLOB,
            session_id TEXT, project TEXT, confidence REAL DEFAULT 0.7,
            origin_id TEXT, source_ref TEXT, keywords TEXT, depth INTEGER,
            associated_files TEXT, archived_reason TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            topic_embedding BLOB)
    """)
    conn.execute("""
        CREATE TABLE sessions (
            session_id TEXT PRIMARY KEY, parent_session_id TEXT, project TEXT,
            transcript_path TEXT, started_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)
    """)
    conn.commit()
    conn.close()
    return path


def _entry(n):
    return {"type": "fact", "topic": f"t{n}", "content": f"memory number {n} with enough text"}


def _ingest_transcript(path, session, n):
    return ingest.insert_memories([_entry(n)], "proj", {"type": "transcript", "path": path},
                                  session_id=session, archive_scope="source")


def _live(db_path):
    conn = sqlite3.connect(db_path)
    rows = conn.execute(
        "SELECT topic FROM memories WHERE archived_reason IS NULL OR archived_reason = '' "
        "ORDER BY id").fetchall()
    conn.close()
    return [r[0] for r in rows]


def test_transcripts_of_one_project_do_not_archive_each_other(db):
    _ingest_transcript("/t/a.jsonl", "ingest-transcript-proj-1", 1)
    _ingest_transcript("/t/b.jsonl", "ingest-transcript-proj-2", 2)
    assert _live(db) == ["t1", "t2"]


def test_reingesting_a_transcript_replaces_only_its_own_memories(db):
    _ingest_transcript("/t/a.jsonl", "ingest-transcript-proj-1", 1)
    _ingest_transcript("/t/b.jsonl", "ingest-transcript-proj-2", 2)
    _ingest_transcript("/t/a.jsonl", "ingest-transcript-proj-3", 3)
    assert _live(db) == ["t2", "t3"]


def test_repo_ingest_does_not_archive_transcript_ingests(db):
    _ingest_transcript("/t/a.jsonl", "ingest-transcript-proj-1", 1)
    ingest.insert_memories([_entry(2)], "proj", {"path": "/repo"}, session_id="ingest-proj-old")
    ingest.insert_memories([_entry(3)], "proj", {"path": "/repo"}, session_id="ingest-proj-new")
    assert _live(db) == ["t1", "t3"]


def test_archive_scope_none_archives_nothing(db):
    ingest.insert_memories([_entry(1)], "proj", {"path": "/repo"}, session_id="ingest-proj-old")
    ingest.insert_memories([_entry(2)], "proj", {"path": "/repo"}, session_id="ingest-proj-new",
                           archive_scope="none")
    assert _live(db) == ["t1", "t2"]


def test_insert_memories_rejects_unknown_scope(db):
    with pytest.raises(ValueError):
        ingest.insert_memories([_entry(1)], "proj", {"path": "/repo"}, archive_scope="all")


@pytest.mark.parametrize("dry_run", [True, False])
def test_insert_memories_skips_non_dict_entries(db, dry_run):
    inserted = ingest.insert_memories(["bare string", _entry(1)], "proj", {"path": "/t/a.jsonl"},
                                      session_id="ingest-transcript-proj-1", dry_run=dry_run,
                                      archive_scope="source")
    assert len(inserted) == (0 if dry_run else 1)
