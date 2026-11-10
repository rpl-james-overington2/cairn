#!/usr/bin/env python3
"""Embedding-model evaluation support (spec R4). Evaluation only, no migration.

Builds a copy of the pinned eval snapshot with every memory, topic and
question vector re-embedded by a candidate model, so eval_retrieval can run a
rank-mode comparison against it. Never touches cairn.db.

  python -m cairn.eval_embedders embed --model BAAI/bge-small-en-v1.5
  python -m cairn.eval_embedders latency --model BAAI/bge-small-en-v1.5
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import pysqlite3 as sqlite3  # type: ignore[import-untyped]
except ImportError as _e:  # pragma: no cover
    if os.environ.get("CAIRN_ALLOW_STDLIB_SQLITE") == "1":
        import sqlite3
    else:
        raise ImportError("cairn requires pysqlite3") from _e

from cairn import eval_retrieval as ev

INCUMBENT = "sentence-transformers/all-MiniLM-L6-v2"
# Query-side instruction per model card. Documents are embedded without a prefix.
QUERY_PREFIX = {
    INCUMBENT: "",
    "BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: ",
    "Snowflake/snowflake-arctic-embed-s": "Represent this sentence for searching relevant passages: ",
}


def slug(model: str) -> str:
    return model.split("/")[-1]


def candidate_db(model: str) -> str:
    return ev._p(f"emb-{slug(model)}.db")


def load(model: str, device: Optional[str] = None):
    from sentence_transformers import SentenceTransformer
    if device is None:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return SentenceTransformer(model, device=device)


def document_text(mem_type: str, topic: str, content: str, project: Optional[str]) -> str:
    """The text storage embeds for a memory (hooks/storage.py backfill format)."""
    return f"{project + ' ' if project else ''}{mem_type} {topic} {content}"


def _encode(st, texts: list[str], batch: int = 256) -> list[bytes]:
    import numpy as np
    vecs = st.encode(texts, batch_size=batch, normalize_embeddings=True, show_progress_bar=False)
    return [np.asarray(v, dtype=np.float32).tobytes() for v in vecs]


def cmd_embed(model: str, force: bool = False) -> str:
    dst = candidate_db(model)
    if os.path.exists(dst) and not force:
        print(f"exists: {dst} (use --force)")
        return dst
    src = sqlite3.connect(f"file:{ev.snapshot_path()}?mode=ro", uri=True)
    out = sqlite3.connect(dst + ".tmp")
    src.backup(out)
    src.close()
    st = load(model)
    t0 = time.time()
    rows = out.execute("SELECT id, type, topic, content, project, topic_embedding IS NOT NULL "
                       "FROM memories WHERE embedding IS NOT NULL").fetchall()
    for i in range(0, len(rows), 4096):
        chunk = rows[i:i + 4096]
        content = _encode(st, [document_text(r[1], r[2], r[3], r[4]) for r in chunk])
        out.executemany("UPDATE memories SET embedding = ?, embedding_model_version = ? WHERE id = ?",
                        [(b, model, r[0]) for b, r in zip(content, chunk)])
        tchunk = [r for r in chunk if r[5]]
        if tchunk:
            topics = _encode(st, [r[2] for r in tchunk])
            out.executemany("UPDATE memories SET topic_embedding = ? WHERE id = ?",
                            [(b, r[0]) for b, r in zip(topics, tchunk)])
        print(f"  memories {min(i + 4096, len(rows))}/{len(rows)}", flush=True)
    qf = out.execute("SELECT memory_id, qf_index, qf_text FROM memory_qf_embeddings").fetchall()
    # Question keywords are query-shaped, so they take the query instruction.
    prefix = QUERY_PREFIX.get(model, "")
    for i in range(0, len(qf), 4096):
        chunk = qf[i:i + 4096]
        vecs = _encode(st, [prefix + r[2] for r in chunk])
        out.executemany("UPDATE memory_qf_embeddings SET embedding = ? WHERE memory_id = ? AND qf_index = ?",
                        [(b, r[0], r[1]) for b, r in zip(vecs, chunk)])
    out.commit()
    out.close()
    os.replace(dst + ".tmp", dst)
    print(f"{model}: {len(rows)} memories, {len(qf)} question vectors in {time.time() - t0:.0f}s -> {dst}")
    return dst


def cmd_latency(model: str, n: int = 200) -> dict:
    import torch
    from cairn.label_relevance import current_prompt  # noqa: F401  (import cost parity)
    queries = [q["query"] for q in ev._read_jsonl(ev._p("queries.jsonl"))][:n]
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    st = load(model)
    prefix = QUERY_PREFIX.get(model, "")
    st.encode([prefix + "warm up"], normalize_embeddings=True)
    ts = []
    for q in queries:
        t = time.perf_counter()
        st.encode([prefix + q], normalize_embeddings=True, show_progress_bar=False)
        ts.append((time.perf_counter() - t) * 1000)
    ts.sort()
    res = {"model": model, "n": len(ts), "p50_ms": round(ts[len(ts) // 2], 2),
           "p95_ms": round(ts[int(len(ts) * 0.95) - 1], 2),
           "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 2**20) if torch.cuda.is_available() else None}
    print(res)
    return res


def main(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("embed"); e.add_argument("--model", required=True); e.add_argument("--force", action="store_true")
    lt = sub.add_parser("latency"); lt.add_argument("--model", required=True); lt.add_argument("--n", type=int, default=200)
    a = ap.parse_args(argv)
    if a.cmd == "embed":
        cmd_embed(a.model, a.force)
    else:
        cmd_latency(a.model, a.n)


if __name__ == "__main__":
    main()
