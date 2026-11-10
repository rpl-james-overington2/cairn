"""Per-question supplement flag and winning-source provenance (spec R2)."""

import os
import sys

import numpy as np
import pytest

try:
    import pysqlite3 as sqlite3  # type: ignore[import-untyped]
except ImportError:
    import sqlite3

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from cairn import embeddings as emb, init_db  # noqa: E402
import cairn.config as cfg  # noqa: E402
from cairn.relevance import _score_components  # noqa: E402

DIM = 384


def _unit(i):
    v = np.zeros(DIM, dtype=np.float32)
    v[i] = 1.0
    return v


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setenv("CAIRN_STATE_DIR", str(tmp_path / "state"))
    path = str(tmp_path / "cairn.db")
    init_db.init(path)
    conn = sqlite3.connect(path)
    # Content points one way; its question keyword points at the query.
    conn.execute("INSERT INTO memories (id, type, topic, content, embedding) "
                 "VALUES (1, 'fact', 'nightly job', 'the contradiction job archives rows', ?)",
                 (_unit(1).tobytes(),))
    conn.execute("INSERT INTO memory_qf_embeddings (memory_id, qf_index, qf_text, embedding) "
                 "VALUES (1, 0, 'why does the nightly job archive nothing', ?)", (_unit(0).tobytes(),))
    conn.commit()
    monkeypatch.setattr(emb, "_record_embed_metric", lambda *a, **k: None)
    monkeypatch.setattr(emb, "embed_batch", lambda texts, allow_slow=True: [_unit(0) for _ in texts])
    yield conn
    conn.close()


def test_question_vector_wins_and_is_recorded(db, monkeypatch):
    monkeypatch.setattr(cfg, "MEMORY_QF_RETRIEVAL_ENABLED", True)
    res = emb.find_similar(db, "why does the nightly job archive nothing", rerank=False)
    assert [r["id"] for r in res] == [1]
    assert res[0]["sim_source"] == "question"
    assert res[0]["similarity"] == pytest.approx(1.0)
    assert '"src":"question"' in _score_components(res[0])


def test_flag_off_removes_question_supplement(db, monkeypatch):
    monkeypatch.setattr(cfg, "MEMORY_QF_RETRIEVAL_ENABLED", False)
    assert emb.find_similar(db, "why does the nightly job archive nothing", rerank=False) == []

