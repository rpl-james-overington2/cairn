#!/usr/bin/env python3
"""Offline retrieval evaluation on real graded turns (spec R1).

Replays graded turns from memory_deliveries through the production retrieval
call (hooks.retrieval.hybrid_search, Layer 1 parameters) against a pinned
snapshot of cairn.db, then scores each configuration two ways:

  agent stratum  agent rg grades only. Exists only for memories the live
                 retriever delivered, so it can show losses, not gains.
  judge stratum  an LLM judge grades the pooled candidates of ~100 turns.
                 Reported separately; never merged into agent grades and never
                 written to memory_deliveries. Gated on an agreement check.

Nothing here writes to cairn.db or cairn-ephemeral.db. Artifacts live under
training_data/retrieval_eval/ (gitignored, per machine).

  python -m cairn.eval_retrieval snapshot            # pin cairn.db
  python -m cairn.eval_retrieval build               # graded turns -> queries.jsonl
  python -m cairn.eval_retrieval run --config baseline
  python -m cairn.eval_retrieval agreement --n 200   # judge vs agent check
  python -m cairn.eval_retrieval agreement --n 200 --context   # judge sees the context window
  python -m cairn.eval_retrieval judge --configs baseline,no-qf
  python -m cairn.eval_retrieval report --configs baseline,no-qf
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from contextlib import contextmanager
from typing import Any, Iterable, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import pysqlite3 as sqlite3  # type: ignore[import-untyped]
except ImportError as _pysqlite_err:  # pragma: no cover
    if os.environ.get("CAIRN_ALLOW_STDLIB_SQLITE") == "1":
        import sqlite3
    else:
        raise ImportError("cairn requires pysqlite3; set CAIRN_ALLOW_STDLIB_SQLITE=1 to override") from _pysqlite_err

HERE = os.path.dirname(os.path.abspath(__file__))
EVAL_DIR = os.environ.get("CAIRN_EVAL_DIR", os.path.join(HERE, "training_data", "retrieval_eval"))
LIVE_DB = os.path.join(HERE, "cairn.db")
SPLIT_SEED = 13
JUDGE_TURNS = 100
K = 7  # config.L1_MAX_RESULTS at time of writing; fixed so runs stay comparable

# Each configuration is a set of cairn.config overrides plus harness options.
# Keys starting with "_" are harness options, not config attributes.
# Rank mode (spec R4): find_similar alone, no reranker, every similarity
# threshold disabled, so embedders with different cosine scales compare by rank.
_RANK = {"_mode": "rank", "MIN_INJECTION_SIMILARITY": -1.0, "RELATIVE_FILTER_RATIO": 0.0,
         "BORDERLINE_SIM_CEILING": -1.0}

CONFIGS: dict[str, dict[str, Any]] = {
    "baseline": {},
    "no-qf": {"MEMORY_QF_RETRIEVAL_ENABLED": False},
    "no-rerank": {"_rerank": False},
    "rank-incumbent": dict(_RANK),
    "rank-bge-small": dict(_RANK, _embedder="BAAI/bge-small-en-v1.5"),
    "rank-arctic-s": dict(_RANK, _embedder="Snowflake/snowflake-arctic-embed-s"),
}


def _p(*parts: str) -> str:
    return os.path.join(EVAL_DIR, *parts)


def snapshot_path() -> str:
    return os.environ.get("CAIRN_EVAL_SNAPSHOT", _p("cairn-snapshot.db"))


def qhash(q: str) -> str:
    return hashlib.sha1(q.encode("utf-8", "ignore")).hexdigest()[:12]


def _read_jsonl(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_jsonl(path: str, rows: Iterable[dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    os.replace(tmp, path)


# ---------------------------------------------------------------- snapshot

def cmd_snapshot(force: bool = False) -> str:
    dst = snapshot_path()
    if os.path.exists(dst) and not force:
        print(f"snapshot exists: {dst} (use --force to replace)")
        return dst
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    src = sqlite3.connect(f"file:{LIVE_DB}?mode=ro", uri=True)
    out = sqlite3.connect(dst + ".tmp")
    src.backup(out)
    out.close()
    src.close()
    os.replace(dst + ".tmp", dst)
    print(f"snapshot written: {dst}")
    return dst


# ---------------------------------------------------------------- build

def build_queries(eph_path: str, snap_path: str) -> list[dict]:
    from cairn.label_relevance import current_prompt
    e = sqlite3.connect(f"file:{eph_path}?mode=ro", uri=True)
    d = sqlite3.connect(f"file:{snap_path}?mode=ro", uri=True)
    try:
        graded = e.execute(
            "SELECT session_id, turn_index, memory_id, grade, context_text, delivered_at "
            "FROM memory_deliveries WHERE grade IS NOT NULL AND context_text IS NOT NULL "
            "AND length(context_text) > 30 ORDER BY id").fetchall()
        counts = dict(((s, t), n) for s, t, n in e.execute(
            "SELECT session_id, turn_index, COUNT(*) FROM memory_deliveries "
            "GROUP BY session_id, turn_index HAVING SUM(grade IS NOT NULL) > 0").fetchall())
    finally:
        e.close()
    turns: dict[tuple, dict] = {}
    for sid, tix, mid, grade, ctx, at in graded:
        key = (sid, tix)
        t = turns.get(key)
        if t is None:
            t = turns[key] = {"qid": f"{sid}:{tix}", "session_id": sid, "turn_index": tix,
                              "context_text": ctx, "query": current_prompt(ctx),
                              "delivered_at": at, "agent_grades": {}}
        t["agent_grades"][str(mid)] = int(grade)
        t["delivered_at"] = min(t["delivered_at"], at)
    projects = dict(d.execute("SELECT session_id, project FROM sessions").fetchall())
    d.close()
    rows = []
    for (sid, tix), t in turns.items():
        t["project"] = projects.get(sid)
        t["n_deliveries"] = counts.get((sid, tix), len(t["agent_grades"]))
        t["qhash"] = qhash(t["query"])
        h = int(hashlib.sha1(f"{SPLIT_SEED}:{t['qid']}".encode()).hexdigest(), 16)
        t["split"] = "heldout" if h % 5 == 0 else "train"
        t["_tie"] = h
        rows.append(t)
    rows.sort(key=lambda r: (-r["n_deliveries"], r["_tie"]))
    for i, r in enumerate(rows):
        r["judge"] = i < JUDGE_TURNS
        del r["_tie"]
    rows.sort(key=lambda r: r["qid"])
    return rows


def cmd_build() -> None:
    from cairn.config import EPHEMERAL_DB_PATH
    rows = build_queries(EPHEMERAL_DB_PATH, snapshot_path())
    _write_jsonl(_p("queries.jsonl"), rows)
    print(f"{len(rows)} graded turns, {sum(r['judge'] for r in rows)} selected for judging, "
          f"{sum(len(r['agent_grades']) for r in rows)} agent grades -> {_p('queries.jsonl')}")


# ---------------------------------------------------------------- run

@contextmanager
def applied_config(name: str):
    """Apply a named configuration's cairn.config overrides; restore after."""
    import cairn.config as cfg
    overrides = {k: v for k, v in CONFIGS[name].items() if not k.startswith("_")}
    saved = {k: getattr(cfg, k, _MISSING) for k in overrides}
    for k, v in overrides.items():
        setattr(cfg, k, v)
    try:
        yield CONFIGS[name]
    finally:
        for k, v in saved.items():
            if v is _MISSING:
                delattr(cfg, k)
            else:
                setattr(cfg, k, v)


_MISSING = object()


def _silence_side_effects() -> None:
    """The retrieval path records metrics; the harness must not write them."""
    from cairn import embeddings as emb
    emb._record_embed_metric = lambda *a, **k: None  # type: ignore[assignment]
    import hooks.retrieval as hr
    if hasattr(hr, "record_metric"):
        hr.record_metric = lambda *a, **k: None  # type: ignore[assignment]


def _swap_embedder(model: str) -> None:
    """Route find_similar's query embedding through a candidate model."""
    from cairn import embeddings as emb
    from cairn.eval_embedders import QUERY_PREFIX, load
    st = load(model)
    prefix = QUERY_PREFIX.get(model, "")

    def _batch(texts, allow_slow=True):
        return list(st.encode([prefix + x for x in texts], normalize_embeddings=True,
                              show_progress_bar=False))
    emb.embed_batch = _batch  # type: ignore[assignment]
    emb.embed = lambda text, allow_slow=True: _batch([text])[0]  # type: ignore[assignment]


def retrieve_rank(conn, q: dict, sessions: dict[int, Optional[str]]) -> list[int]:
    from cairn import embeddings as emb
    res = emb.find_similar(conn, q["query"], threshold=-1.0, limit=K * 3,
                           current_project=q.get("project"), rerank=False)
    # Same-session exclusion, as hybrid_search applies in production.
    return [r["id"] for r in res if sessions.get(r["id"]) != q["session_id"]]


def retrieve(conn, q: dict, opts: dict) -> list[int]:
    from hooks.retrieval import hybrid_search
    from cairn.config import L1_SIM_THRESHOLD
    proj, glob, _ = hybrid_search(
        q["query"], conn, project=q.get("project"), session_id=q["session_id"],
        threshold=L1_SIM_THRESHOLD, limit=K, use_adaptive=False,
        rerank=opts.get("_rerank", True), rerank_query=q["context_text"], allow_slow=True)
    seen: set[int] = set()
    out = []
    for r in proj + glob:
        if r["id"] not in seen:
            seen.add(r["id"])
            out.append(r["id"])
    return out


def cmd_run(config: str, limit: Optional[int] = None) -> str:
    if config not in CONFIGS:
        sys.exit(f"unknown config {config!r}; known: {sorted(CONFIGS)}")
    _silence_side_effects()
    queries = _read_jsonl(_p("queries.jsonl"))[:limit] if limit else _read_jsonl(_p("queries.jsonl"))
    if not queries:
        sys.exit("no queries; run `build` first")
    from cairn.embeddings import connect_db
    opts = CONFIGS[config]
    db = snapshot_path()
    if opts.get("_embedder"):
        from cairn.eval_embedders import candidate_db
        db = candidate_db(opts["_embedder"])
        if not os.path.exists(db):
            sys.exit(f"missing {db}; run `python -m cairn.eval_embedders embed --model {opts['_embedder']}`")
        _swap_embedder(opts["_embedder"])
    conn = connect_db(db)
    created = dict(conn.execute("SELECT id, created_at FROM memories").fetchall())
    sessions = dict(conn.execute("SELECT id, session_id FROM memories").fetchall())
    out = []
    with applied_config(config) as opts:
        for i, q in enumerate(queries):
            if opts.get("_mode") == "rank":
                ids = retrieve_rank(conn, q, sessions)
            else:
                ids = retrieve(conn, q, opts)
            # Drop memories written after the turn: they did not exist yet.
            ids = [m for m in ids if (created.get(m) or "") <= q["delivered_at"]][:K]
            out.append({"qid": q["qid"], "ids": ids})
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(queries)}", flush=True)
    conn.close()
    path = _p("runs", f"{config}.jsonl")
    _write_jsonl(path, out)
    print(f"{config}: {len(out)} queries -> {path}")
    return path


# ---------------------------------------------------------------- judge

def _judge_cache(model: str) -> dict[tuple[str, int], dict]:
    """Verdicts from one judge model. Models are never mixed in a stratum."""
    return {(r["qhash"], int(r["memory_id"])): r for r in _read_jsonl(_p("judge_cache.jsonl"))
            if r.get("model") == model}


def _append_cache(rows: list[dict]) -> None:
    os.makedirs(EVAL_DIR, exist_ok=True)
    with open(_p("judge_cache.jsonl"), "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")


CONTEXT_SUFFIX = "+ctx"
CONTEXT_CAP = 3000


def judge_variant(model: str, context: bool) -> str:
    """Cache and report key for a judge. Verdicts made with the context window
    are a separate stratum from verdicts made on the current prompt alone."""
    return model + CONTEXT_SUFFIX if context else model


def judge_query(q: dict, context: bool) -> str:
    """What the judge is shown as the query: the current prompt, or the recent
    context window the reranker and the session agent saw."""
    return (q.get("context_text") or q["query"])[:CONTEXT_CAP] if context else q["query"]


def _judge_items(items: list[dict], model: str, purpose: str, batch_size: int,
                 max_calls: Optional[int], variant: Optional[str] = None) -> int:
    """Judge items in batches, appending verdicts to the cache. Returns calls made."""
    from cairn.label_relevance import judge_batch
    variant = variant or model
    calls = 0
    failures = 0
    for i in range(0, len(items), batch_size):
        if max_calls is not None and calls >= max_calls:
            print(f"  stopping at --max-calls {max_calls}")
            break
        batch = items[i:i + batch_size]
        grades, ok, err = judge_batch(batch, model, 0)
        calls += 1
        if not ok:
            failures += 1
            print(f"  batch {calls} failed: {err}")
            if failures >= 3:
                print("  three failed calls; stopping (quota or CLI problem)")
                break
            continue
        failures = 0
        rows = []
        for j, it in enumerate(batch):
            g = grades.get(j + 1)
            if g is not None:
                rows.append({"qhash": it["qhash"], "memory_id": it["memory_id"], "grade": g,
                             "model": variant, "purpose": purpose})
        _append_cache(rows)
        print(f"  batch {calls}: {len(rows)}/{len(batch)} graded", flush=True)
    return calls


def _memtexts(ids: Iterable[int]) -> dict[int, str]:
    from cairn.passage import render_passage
    d = sqlite3.connect(f"file:{snapshot_path()}?mode=ro", uri=True)
    out = {}
    for mid in set(ids):
        r = d.execute("SELECT type, topic, content, keywords, facts FROM memories WHERE id = ?",
                      (mid,)).fetchone()
        if r:
            out[mid] = render_passage(r[0], r[1], r[2], r[3], r[4], enrich=False)
    d.close()
    return out


def cmd_agreement(n: int, model: str, batch_size: int, max_calls: Optional[int],
                  context: bool = False) -> None:
    variant = judge_variant(model, context)
    queries = _read_jsonl(_p("queries.jsonl"))
    pairs = [(q, int(m), g) for q in queries for m, g in q["agent_grades"].items()]
    rng = random.Random(SPLIT_SEED)
    rng.shuffle(pairs)
    pairs = pairs[:n]
    pairs.sort(key=lambda p: p[0]["qid"])  # a turn's items sit together
    cache = _judge_cache(variant)
    texts = _memtexts(m for _, m, _ in pairs)
    todo = [{"qhash": q["qhash"], "memory_id": m, "query": judge_query(q, context), "mem": texts[m]}
            for q, m, _ in pairs if (q["qhash"], m) not in cache and m in texts]
    print(f"agreement sample {len(pairs)}, to judge {len(todo)}")
    if todo:
        _judge_items(todo, model, "agreement", batch_size, max_calls, variant)
    res = report_agreement(pairs, _judge_cache(variant))
    res["model"] = variant
    _write_jsonl(_p(f"agreement-{variant}.jsonl"), [res])


def report_agreement(pairs: list[tuple[dict, int, int]], cache: dict) -> dict:
    """Judge against agent grades on the items both have graded.

    The validity gate is `clear_agreement`: of the items the agent graded 0 or
    3, the share the judge puts on the same side of the relevant line (grade 2
    or above). Ordering is reported beside it for pairs of items from the SAME
    turn whose agent grades differ by two or more. Grades given for different
    turns are not comparable, so cross-turn pairs are not counted.
    """
    both = [(q["qid"], a, cache[(q["qhash"], m)]["grade"]) for q, m, a in pairs
            if (q["qhash"], m) in cache]
    clear = [(a, j) for _, a, j in both if a in (0, 3)]
    clear_ok = sum((j >= 2) == (a == 3) for a, j in clear)
    by_turn: dict[str, list[tuple[int, int]]] = {}
    for qid, a, j in both:
        by_turn.setdefault(qid, []).append((a, j))
    ordered = tie = disagree = 0
    for items in by_turn.values():
        for x in range(len(items)):
            for y in range(x + 1, len(items)):
                (a1, j1), (a2, j2) = items[x], items[y]
                if abs(a1 - a2) < 2:
                    continue
                if j1 == j2:
                    tie += 1
                elif (j1 > j2) == (a1 > a2):
                    ordered += 1
                else:
                    disagree += 1
    exact = sum(a == j for _, a, j in both)
    n_pairs = ordered + tie + disagree
    res = {
        "judged": len(both),
        "exact": exact / len(both) if both else None,
        "clear_items": len(clear),
        "clear_agreement": clear_ok / len(clear) if clear else None,
        "gap2_pairs": n_pairs,
        "gap2_ordered": ordered / n_pairs if n_pairs else None,
        "gap2_ties": tie,
        "gap2_reversed": disagree,
    }
    res["judge_stratum_valid"] = bool(res["clear_agreement"] is not None and res["clear_agreement"] >= 0.80)
    print(json.dumps(res, indent=2))
    return res


def cmd_judge(configs: list[str], model: str, batch_size: int, max_calls: Optional[int],
              context: bool = False) -> None:
    variant = judge_variant(model, context)
    queries = {q["qid"]: q for q in _read_jsonl(_p("queries.jsonl"))}
    pooled: dict[str, set[int]] = {}
    for c in configs:
        for r in _read_jsonl(_p("runs", f"{c}.jsonl")):
            if queries.get(r["qid"], {}).get("judge"):
                pooled.setdefault(r["qid"], set()).update(r["ids"])
    cache = _judge_cache(variant)
    want = [(queries[qid], m) for qid in sorted(pooled) for m in sorted(pooled[qid])
            if (queries[qid]["qhash"], m) not in cache]
    texts = _memtexts(m for _, m in want)
    todo = [{"qhash": q["qhash"], "memory_id": m, "query": judge_query(q, context), "mem": texts[m]}
            for q, m in want if m in texts]
    print(f"pooled candidates on {len(pooled)} judge turns: {sum(map(len, pooled.values()))}, "
          f"to judge {len(todo)}")
    if todo:
        _judge_items(todo, model, "pooled", batch_size, max_calls, variant)


# ---------------------------------------------------------------- report

def per_query_metrics(q: dict, ids: list[int], cache: dict) -> dict:
    ag = {int(k): v for k, v in q["agent_grades"].items()}
    g3 = [m for m, g in ag.items() if g == 3]
    g0 = [m for m, g in ag.items() if g == 0]
    out: dict[str, Optional[float]] = {
        "agent_g3_recall": (sum(m in ids for m in g3) / len(g3)) if g3 else None,
        "agent_g0_returned": (sum(m in ids for m in g0) / len(g0)) if g0 else None,
        "n_returned": float(len(ids)),
    }
    if q.get("judge"):
        jg = [cache[(q["qhash"], m)]["grade"] for m in ids if (q["qhash"], m) in cache]
        out["judge_unjudged"] = float(len(ids) - len(jg))
        out["judge_precision"] = (sum(g >= 2 for g in jg) / len(jg)) if jg else None
        out["judge_hit3"] = float(any(g == 3 for g in jg)) if ids else 0.0
    return out


def paired_bootstrap(a: list[float], b: list[float], reps: int = 2000, seed: int = 7):
    """Mean of (b - a) over paired queries with a 95% percentile interval."""
    diffs = [y - x for x, y in zip(a, b)]
    if not diffs:
        return None
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return {"n": n, "mean_diff": sum(diffs) / n,
            "lo": means[int(0.025 * reps)], "hi": means[int(0.975 * reps) - 1]}


def build_report(configs: list[str], queries: list[dict], runs: dict[str, dict[str, list[int]]],
                 cache: dict, subset: Optional[set[str]] = None) -> dict:
    qs = [q for q in queries if subset is None or q["qid"] in subset]
    per = {c: {q["qid"]: per_query_metrics(q, runs[c].get(q["qid"], []), cache) for q in qs}
           for c in configs}
    metrics = ["agent_g3_recall", "agent_g0_returned", "n_returned",
               "judge_precision", "judge_hit3", "judge_unjudged"]
    report: dict[str, Any] = {"queries": len(qs), "judge_turns": sum(bool(q.get("judge")) for q in qs),
                              "configs": {}, "vs_baseline": {}}
    for c in configs:
        report["configs"][c] = {}
        for mname in metrics:
            vals = [v[mname] for v in per[c].values() if v.get(mname) is not None]
            report["configs"][c][mname] = {"n": len(vals), "mean": (sum(vals) / len(vals)) if vals else None}
    base = configs[0]
    for c in configs[1:]:
        report["vs_baseline"][c] = {}
        for mname in metrics:
            common = [qid for qid in per[base]
                      if per[base][qid].get(mname) is not None and per[c][qid].get(mname) is not None]
            report["vs_baseline"][c][mname] = paired_bootstrap(
                [per[base][qid][mname] for qid in common], [per[c][qid][mname] for qid in common])
    return report


def cmd_report(configs: list[str], model: str, subset_file: Optional[str] = None) -> dict:
    queries = _read_jsonl(_p("queries.jsonl"))
    runs = {c: {r["qid"]: r["ids"] for r in _read_jsonl(_p("runs", f"{c}.jsonl"))} for c in configs}
    subset = None
    if subset_file:
        subset = {line.strip() for line in open(subset_file, encoding="utf-8") if line.strip()}
    agreement = _read_jsonl(_p(f"agreement-{model}.jsonl"))
    rep = build_report(configs, queries, runs, _judge_cache(model), subset)
    rep["judge_model"] = model
    rep["judge_stratum_valid"] = bool(agreement and agreement[-1].get("judge_stratum_valid"))
    if not rep["judge_stratum_valid"]:
        rep["note"] = "judge stratum unvalidated: use agent-stratum metrics only"
    print(json.dumps(rep, indent=2, sort_keys=True))
    return rep


def main(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("snapshot"); s.add_argument("--force", action="store_true")
    sub.add_parser("build")
    r = sub.add_parser("run"); r.add_argument("--config", required=True); r.add_argument("--limit", type=int)
    for name in ("agreement", "judge"):
        j = sub.add_parser(name)
        j.add_argument("--model", default="sonnet")
        j.add_argument("--batch-size", type=int, default=20)
        j.add_argument("--max-calls", type=int)
        j.add_argument("--context", action="store_true",
                       help="show the judge the recent context window, not only the current prompt")
        if name == "agreement":
            j.add_argument("--n", type=int, default=200)
        else:
            j.add_argument("--configs", required=True)
    rp = sub.add_parser("report"); rp.add_argument("--configs", required=True); rp.add_argument("--subset")
    rp.add_argument("--model", default="sonnet",
                    help="judge whose verdicts to report; append +ctx for the context-window judge")
    a = ap.parse_args(argv)
    if a.cmd == "snapshot":
        cmd_snapshot(a.force)
    elif a.cmd == "build":
        cmd_build()
    elif a.cmd == "run":
        cmd_run(a.config, a.limit)
    elif a.cmd == "agreement":
        cmd_agreement(a.n, a.model, a.batch_size, a.max_calls, a.context)
    elif a.cmd == "judge":
        cmd_judge(a.configs.split(","), a.model, a.batch_size, a.max_calls, a.context)
    elif a.cmd == "report":
        cmd_report(a.configs.split(","), a.model, a.subset)


if __name__ == "__main__":
    main()
