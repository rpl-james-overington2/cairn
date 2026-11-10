"""Schema self-check and stored-verdict supersession (spec R0)."""

import os
import sys

try:
    import pysqlite3 as sqlite3  # type: ignore[import-untyped]
except ImportError:
    import sqlite3

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from cairn import init_db, consolidate  # noqa: E402


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setenv("CAIRN_STATE_DIR", str(tmp_path / "state"))
    path = str(tmp_path / "cairn.db")
    init_db.init(path)
    return path


def _cols(path):
    c = sqlite3.connect(path)
    try:
        return {r[1] for r in c.execute("PRAGMA table_info(memories)")}
    finally:
        c.close()


def _add(conn, content, archived=None):
    cur = conn.execute(
        "INSERT INTO memories (type, topic, content, archived_reason) VALUES ('fact', 't', ?, ?)",
        (content, archived))
    return cur.lastrowid


def test_fresh_init_is_current_and_supersession_runs(db):
    assert "superseded_by" in _cols(db)
    assert init_db.schema_version_of(db) == init_db.SCHEMA_VERSION_EXPECTED
    conn = sqlite3.connect(db)
    a, b = _add(conn, "old claim"), _add(conn, "new claim")
    n = consolidate.execute_supersession(conn, [{"older": {"id": a}, "newer": {"id": b}, "reason": "r"}], quiet=True)
    assert n == 1
    assert conn.execute("SELECT superseded_by FROM memories WHERE id=?", (a,)).fetchone()[0] == b
    # Re-archiving an archived memory is a no-op.
    assert consolidate.execute_supersession(conn, [{"older": {"id": a}, "newer": {"id": b}}], quiet=True) == 0
    conn.close()


def test_ensure_schema_migrates_database_behind_code(db):
    conn = sqlite3.connect(db)
    conn.execute("DROP INDEX idx_memories_superseded_by")
    conn.execute("ALTER TABLE memories DROP COLUMN superseded_by")
    conn.execute("DELETE FROM schema_version WHERE version >= 17")
    conn.commit()
    conn.close()
    assert "superseded_by" not in _cols(db)

    before, after = init_db.ensure_schema(db)
    assert before == 16
    assert after == init_db.SCHEMA_VERSION_EXPECTED
    assert "superseded_by" in _cols(db)


def test_ensure_schema_is_noop_when_current(db):
    v = init_db.schema_version_of(db)
    assert init_db.ensure_schema(db) == (v, v)


def _verdict(conn, a, b, verdict, assessed_at="2026-10-01 00:00:00"):
    conn.execute(
        "INSERT INTO pair_assessments (memory_id_a, memory_id_b, mode, verdict, reason, assessed_at) "
        "VALUES (?, ?, 'contradiction', ?, 'because', ?)", (a, b, verdict, assessed_at))


def test_stored_supersessions_apply_with_guards(db, monkeypatch):
    conn = sqlite3.connect(db)
    old1, new1 = _add(conn, "o1"), _add(conn, "n1")            # applicable
    old2, new2 = _add(conn, "o2"), _add(conn, "n2", "gone")    # newer archived
    old3, new3 = _add(conn, "o3", "gone"), _add(conn, "n3")    # older archived
    old4, new4 = _add(conn, "o4"), _add(conn, "n4")            # older edited since
    old5, new5a = _add(conn, "o5"), _add(conn, "n5a")          # two pairs, one older
    new5b = _add(conn, "n5b")
    old6, new6 = _add(conn, "o6"), _add(conn, "n6")            # complementary: ignored
    old7, new7 = _add(conn, "o7"), _add(conn, "n7")            # executed: held back
    old8 = conn.execute("INSERT INTO memories (type, topic, content) VALUES ('reference', 't', 'o8')").lastrowid
    new8 = _add(conn, "n8")                                     # reference older: excluded
    for a, b, v in [(old1, new1, "superseded"), (old2, new2, "superseded"),
                    (old3, new3, "superseded"), (old4, new4, "superseded"),
                    (old5, new5a, "superseded"), (old5, new5b, "superseded"),
                    (old6, new6, "complementary"), (old7, new7, "executed"),
                    (old8, new8, "superseded")]:
        _verdict(conn, a, b, v)
    conn.execute("INSERT INTO memory_history (memory_id, content, changed_at) "
                 "VALUES (?, 'o4-prev', '2026-10-02 00:00:00')", (old4,))
    conn.commit()

    pairs, skips = consolidate.find_stored_supersessions(conn)
    conn.close()
    got = {p["older"]["id"]: p["newer"]["id"] for p in pairs}
    assert got == {old1: new1, old5: new5b}
    assert skips == {"older_not_live": 1, "newer_not_live": 1,
                     "older_edited_since": 1, "duplicate_older": 1,
                     "executed_not_archived": 1, "type_excluded": 1}

    monkeypatch.setattr(consolidate, "DB_PATH", db)
    dry = consolidate.apply_stored_supersessions(execute=False)
    assert dry["archived"] == 0
    res = consolidate.apply_stored_supersessions(execute=True)
    assert res["archived"] == 2

    conn = sqlite3.connect(db)
    rows = conn.execute("SELECT id, superseded_by, archived_reason FROM memories "
                        "WHERE archived_reason LIKE ?", (f"%{consolidate.STORED_APPLY_MARKER}%",)).fetchall()
    conn.close()
    assert {r[0]: r[1] for r in rows} == {old1: new1, old5: new5b}
    # Second run finds nothing left to apply.
    assert consolidate.apply_stored_supersessions(execute=True)["archived"] == 0


def test_archive_policy_executed_flag(monkeypatch):
    from cairn import config
    monkeypatch.setattr(config, "CONTRADICTION_ARCHIVE_EXECUTED", False)
    assert consolidate.archive_policy_skip("executed", "fact") == "executed_not_archived"
    assert consolidate.archive_policy_skip("superseded", "fact") is None
    assert consolidate.archive_policy_skip("superseded", "reference") == "type_excluded"
    monkeypatch.setattr(config, "CONTRADICTION_ARCHIVE_EXECUTED", True)
    assert consolidate.archive_policy_skip("executed", "fact") is None


def test_ensure_schema_restores_column_missing_at_current_version(db):
    """A column added to the migration lists without a version row is still caught."""
    conn = sqlite3.connect(db)
    conn.execute("DROP INDEX idx_memories_superseded_by")
    conn.execute("ALTER TABLE memories DROP COLUMN superseded_by")
    conn.commit()
    conn.close()
    assert init_db.schema_version_of(db) == init_db.SCHEMA_VERSION_EXPECTED
    assert init_db.missing_memory_columns(db) == ["superseded_by"]

    init_db.ensure_schema(db)
    assert init_db.missing_memory_columns(db) == []
    assert "superseded_by" in _cols(db)


def test_stored_verdict_reason_has_one_prefix(db, monkeypatch):
    conn = sqlite3.connect(db)
    old, new = _add(conn, "o"), _add(conn, "n")
    _verdict(conn, old, new, "superseded")
    conn.commit()
    conn.close()
    monkeypatch.setattr(consolidate, "DB_PATH", db)
    assert consolidate.apply_stored_supersessions(execute=True)["archived"] == 1
    conn = sqlite3.connect(db)
    reason = conn.execute("SELECT archived_reason FROM memories WHERE id = ?", (old,)).fetchone()[0]
    conn.close()
    assert reason == f"superseded: because {consolidate.STORED_APPLY_MARKER} (by #{new})"
