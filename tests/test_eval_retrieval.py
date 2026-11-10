"""Offline retrieval evaluation harness (spec R1): scoring and query building."""

import os
import sys

try:
    import pysqlite3 as sqlite3  # type: ignore[import-untyped]
except ImportError:
    import sqlite3

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from cairn import eval_retrieval as ev  # noqa: E402


def _q(qid, grades, judge=False, query="q"):
    return {"qid": qid, "qhash": ev.qhash(query + qid), "agent_grades": {str(k): v for k, v in grades.items()},
            "judge": judge}


def test_per_query_metrics_agent_stratum():
    q = _q("s:1", {10: 3, 11: 3, 12: 0})
    m = ev.per_query_metrics(q, [10, 12, 99], {})
    assert m["agent_g3_recall"] == 0.5
    assert m["agent_g0_returned"] == 1.0
    assert "judge_precision" not in m


def test_per_query_metrics_judge_stratum_counts_unjudged():
    q = _q("s:2", {}, judge=True)
    cache = {(q["qhash"], 1): {"grade": 3}, (q["qhash"], 2): {"grade": 1}}
    m = ev.per_query_metrics(q, [1, 2, 3], cache)
    assert m["judge_precision"] == 0.5
    assert m["judge_hit3"] == 1.0
    assert m["judge_unjudged"] == 1.0
    assert m["agent_g3_recall"] is None


def test_paired_bootstrap_detects_consistent_gain():
    a = [0.0] * 50
    b = [1.0] * 50
    r = ev.paired_bootstrap(a, b)
    assert r["mean_diff"] == 1.0 and r["lo"] == 1.0 and r["hi"] == 1.0
    assert ev.paired_bootstrap([], []) is None


def test_build_report_compares_paired_queries():
    qs = [_q(f"s:{i}", {i: 3}) for i in range(10)]
    runs = {"baseline": {q["qid"]: [] for q in qs},
            "other": {q["qid"]: [int(q["qid"].split(":")[1])] for q in qs}}
    rep = ev.build_report(["baseline", "other"], qs, runs, {})
    assert rep["configs"]["baseline"]["agent_g3_recall"]["mean"] == 0.0
    assert rep["configs"]["other"]["agent_g3_recall"]["mean"] == 1.0
    assert rep["vs_baseline"]["other"]["agent_g3_recall"]["mean_diff"] == 1.0


def test_report_agreement_gate(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "EVAL_DIR", str(tmp_path))
    qs = [_q(f"s:{i}", {}) for i in range(10)]
    pairs = [(qs[i], i, 3 if i < 5 else 0) for i in range(10)]
    good = {(qs[i]["qhash"], i): {"grade": 3 if i < 5 else 0} for i in range(10)}
    assert ev.report_agreement(pairs, good)["judge_stratum_valid"] is True
    bad = {(qs[i]["qhash"], i): {"grade": 1} for i in range(10)}
    res = ev.report_agreement(pairs, bad)
    assert res["clear_agreement"] == 0.5 and res["judge_stratum_valid"] is False


def test_build_queries_groups_by_turn(tmp_path):
    eph, dur = str(tmp_path / "e.db"), str(tmp_path / "d.db")
    e = sqlite3.connect(eph)
    e.execute("CREATE TABLE memory_deliveries (id INTEGER PRIMARY KEY, session_id TEXT, turn_index INT, "
              "memory_id INT, grade INT, context_text TEXT, delivered_at TEXT)")
    ctx = "[user] how do I run the nightly job\n[prev user] earlier"
    e.executemany("INSERT INTO memory_deliveries (session_id, turn_index, memory_id, grade, context_text, delivered_at) "
                  "VALUES (?,?,?,?,?,?)",
                  [("s1", 1, 5, 3, ctx, "2026-10-01 00:00:02"), ("s1", 1, 6, 0, ctx, "2026-10-01 00:00:01"),
                   ("s1", 1, 7, None, ctx, "2026-10-01 00:00:01"), ("s2", 4, 5, None, ctx, "2026-10-01")])
    e.commit(); e.close()
    d = sqlite3.connect(dur)
    d.execute("CREATE TABLE sessions (session_id TEXT, project TEXT)")
    d.execute("INSERT INTO sessions VALUES ('s1', 'cairn')")
    d.commit(); d.close()
    rows = ev.build_queries(eph, dur)
    assert len(rows) == 1
    r = rows[0]
    assert r["agent_grades"] == {"5": 3, "6": 0}
    assert r["n_deliveries"] == 3
    assert r["query"] == "how do I run the nightly job"
    assert r["delivered_at"] == "2026-10-01 00:00:01"
    assert r["project"] == "cairn" and r["judge"] is True


def test_applied_config_restores(monkeypatch):
    import cairn.config as cfg
    monkeypatch.setitem(ev.CONFIGS, "t", {"_X_EVAL_TEST": 1, "_rerank": False})
    monkeypatch.setitem(ev.CONFIGS, "t2", {"X_EVAL_TEST_ATTR": 5})
    with ev.applied_config("t2"):
        assert cfg.X_EVAL_TEST_ATTR == 5
    assert not hasattr(cfg, "X_EVAL_TEST_ATTR")


def test_judge_cache_is_per_model(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "EVAL_DIR", str(tmp_path))
    ev._append_cache([{"qhash": "a", "memory_id": 1, "grade": 3, "model": "m1"},
                      {"qhash": "a", "memory_id": 1, "grade": 0, "model": "m2"}])
    assert ev._judge_cache("m1")[("a", 1)]["grade"] == 3
    assert ev._judge_cache("m2")[("a", 1)]["grade"] == 0
    assert ev._judge_cache("m3") == {}


def test_rank_configs_disable_thresholds_and_name_known_models():
    from cairn import eval_embedders as ee
    for name in ("rank-incumbent", "rank-bge-small", "rank-arctic-s"):
        c = ev.CONFIGS[name]
        assert c["_mode"] == "rank"
        assert c["MIN_INJECTION_SIMILARITY"] < 0 and c["RELATIVE_FILTER_RATIO"] == 0.0
        if "_embedder" in c:
            assert c["_embedder"] in ee.QUERY_PREFIX


def test_document_text_matches_storage_format():
    from cairn.eval_embedders import document_text
    assert document_text("fact", "t", "c", "proj") == "proj fact t c"
    assert document_text("fact", "t", "c", None) == "fact t c"


def test_retrieve_rank_excludes_same_session(monkeypatch):
    from cairn import embeddings as emb
    monkeypatch.setattr(emb, "find_similar",
                        lambda conn, text, **kw: [{"id": 1}, {"id": 2}, {"id": 3}])
    q = {"query": "x", "project": None, "session_id": "s1"}
    assert ev.retrieve_rank(None, q, {1: "s1", 2: "s2", 3: None}) == [2, 3]


def test_agreement_orders_pairs_within_a_turn_only(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "EVAL_DIR", str(tmp_path))
    a, b = _q("s:1", {}), _q("s:2", {})
    # Turn a: agent 3 v 0, judge agrees. Turn b: agent 3 v 0, judge ties.
    pairs = [(a, 1, 3), (a, 2, 0), (b, 3, 3), (b, 4, 0)]
    cache = {(a["qhash"], 1): {"grade": 3}, (a["qhash"], 2): {"grade": 1},
             (b["qhash"], 3): {"grade": 2}, (b["qhash"], 4): {"grade": 2}}
    res = ev.report_agreement(pairs, cache)
    # Four cross-turn combinations exist; only the two same-turn pairs count.
    assert res["gap2_pairs"] == 2
    assert res["gap2_ordered"] == 0.5 and res["gap2_ties"] == 1 and res["gap2_reversed"] == 0


def test_context_judge_is_a_separate_stratum(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "EVAL_DIR", str(tmp_path))
    assert ev.judge_variant("opus", False) == "opus"
    assert ev.judge_variant("opus", True) == "opus+ctx"
    q = {"query": "current prompt", "context_text": "[user] current prompt\n[prev user] earlier"}
    assert ev.judge_query(q, False) == "current prompt"
    assert ev.judge_query(q, True).endswith("earlier")
    assert ev.judge_query({"query": "only"}, True) == "only"
    ev._append_cache([{"qhash": "a", "memory_id": 1, "grade": 3, "model": "opus+ctx"}])
    assert ev._judge_cache("opus") == {}
    assert ev._judge_cache("opus+ctx")[("a", 1)]["grade"] == 3
