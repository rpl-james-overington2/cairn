#!/usr/bin/env python3
"""Backfill Cairn memories from past Claude Code session transcripts.

The Stop hook captures live sessions turn by turn. This covers sessions that
ran before Cairn was installed or while it was off. For each transcript under
~/.claude/projects/<dir>/<session>.jsonl it:

1. Skips the session when Cairn already knows it (the Stop hook captured it
   live, or an earlier backfill stored it), when it was a headless `claude -p`
   run, or when it holds too little conversation to distil.
2. Cleans it with session_extract: no tool output, injected context, memory
   blocks, subagent or harness records, or continuation summary.
3. Distils it in one call, or in turn-aligned slices that repeat the last few
   turns of the slice before when the session is long.
4. Stores the entries add-only, under the session's own id, project and
   timestamps.

Add-only matters. The Stop hook's write path assumes its writer is newer than
the corpus, so on a match it updates, supersedes or archives the stored memory.
A backfilled session is older than what is stored, so this path never changes
an existing row: an entry that repeats one already stored is dropped instead.

Every row carries source_ref SESSION_BACKFILL_VERSION, and --retract archives
them in bulk.

Usage:
    cairn-backfill-sessions --list                  # what would be distilled
    cairn-backfill-sessions --dry-run --limit 2     # distil, print, store nothing
    cairn-backfill-sessions                         # every unknown session
    cairn-backfill-sessions PATH.jsonl --force      # one session, even if known
    cairn-backfill-sessions --retract [--session ID]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import uuid
from datetime import timezone
from pathlib import Path

try:
    import pysqlite3 as sqlite3  # type: ignore[import-untyped]  # noqa: F401
except ImportError as _pysqlite_err:  # pragma: no cover
    if os.environ.get("CAIRN_ALLOW_STDLIB_SQLITE") == "1":
        import sqlite3  # noqa: F401  # explicit opt-in; stdlib SQLite may corrupt WAL DBs
    else:
        raise ImportError(
            "cairn requires pysqlite3 (set CAIRN_ALLOW_STDLIB_SQLITE=1 to override)"
        ) from _pysqlite_err

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(SCRIPT_DIR))

from cairn import config, session_extract  # noqa: E402

ALLOWED_TYPES = ("correction", "decision", "fact", "preference", "skill",
                 "workflow", "project", "person")
HEADLESS_ENTRYPOINTS = ("sdk-cli",)
DEFAULT_ROOT = "~/.claude/projects"
MIN_USER_TURNS = 2
MIN_CLEANED_CHARS = 500

# Values that look like a credential. An entry carrying one is dropped: the
# prompt asks for none, and this is the mechanical backstop.
_SECRET_RE = re.compile(
    r"(?i:passw(?:or)?d|passphrase|secret|token|api[_-]?key)\s*[:=]\s*\S{4,}"
    r"|\b(?:gh[pousr]_|github_pat_|xox[abprs]-|sk-)[A-Za-z0-9_-]{16,}"
    r"|\bAKIA[0-9A-Z]{16}\b"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----",
)

PROMPT = """\
Turn part of a past working session between a user and a coding assistant into
memory entries for a knowledge base. A later session reads each entry with no
other context.

Project: <<PROJECT>>
Session date: <<DATE>>
Segment: <<LABEL>>

Extract what is worth knowing later:
- correction: the assistant got something wrong and the user corrected it, or an
  approach failed. Say what was wrong, the fix, and how to avoid it. These are
  the most valuable entries.
- decision: a choice between alternatives. Say what was chosen, what was
  rejected and why.
- fact: verified information about systems, tools, files and configuration.
- preference: how the user wants work done, and why.
- skill or workflow: a command or procedure that worked, written so it can be
  repeated.
- project: the state of ongoing work, its goals and blockers, as of the session
  date.
- person: someone's role and responsibilities.

Rules:
- One line per entry, dense: what, why and the concrete anchor (file, command,
  value, error).
- Where there is a reusable lesson, state it, anchored by the specific case.
- Only what the transcript shows. Skip greetings, tool noise and talk about the
  conversation itself.
- Where the segment later revises something, record the final position only.
- Never record a secret (password, token, key). Say where a credential lives,
  never its value.
- Quality over quantity. Return [] when nothing is worth keeping.
- Lines of the form "## turn N · role · time" mark turns; they are not content.
  If the segment starts with turns already seen in the previous segment, they
  are there for context.

Each entry is an object:
{"type": "...", "topic": "short topic", "content": "one dense line",
 "keywords": ["terms", "plus 2-3 questions a later session would ask to find it"],
 "facts": ["optional key=value strings for exact paths, flags and versions"]}

Reply with only the JSON array.

=== TRANSCRIPT ===
<<TEXT>>
"""


def _log(msg: str) -> None:
    print(msg, file=sys.stderr)


def _sql_ts(iso: str) -> str | None:
    """Claude Code's ISO timestamp as the UTC form SQLite's CURRENT_TIMESTAMP uses."""
    dt = session_extract._parse_ts(iso)
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


# ---------------------------------------------------------------- reading

def find_transcripts(root: str) -> list[Path]:
    """Top-level session transcripts. Subagent transcripts sit one level
    deeper (<session>/subagents/) and are not separate conversations."""
    return sorted(Path(os.path.expanduser(root)).glob("*/*.jsonl"))


def read_session(path: Path) -> dict:
    """Session metadata plus its cleaned turns."""
    meta = {"path": str(path), "session_id": path.stem, "cwd": "",
            "entrypoint": "", "first_ts": "", "last_ts": ""}
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if not isinstance(rec, dict) or rec.get("isSidechain"):
                continue
            for key, field in (("cwd", "cwd"), ("entrypoint", "entrypoint")):
                if not meta[key] and isinstance(rec.get(field), str):
                    meta[key] = rec[field]
            ts = rec.get("timestamp")
            if isinstance(ts, str) and ts:
                meta["first_ts"] = meta["first_ts"] or ts
                meta["last_ts"] = ts
    turns = session_extract.load_turns(str(path), skip_compact_summary=True)
    meta["turns"] = session_extract.filter_turns(turns)
    return meta


def skip_reason(meta: dict, include_headless: bool = False) -> str | None:
    if not include_headless and meta["entrypoint"] in HEADLESS_ENTRYPOINTS:
        return "headless run"
    turns = meta["turns"]
    if sum(1 for t in turns if t["role"] == "user") < MIN_USER_TURNS:
        return "too few user turns"
    if sum(len(t["text"]) for t in turns) < MIN_CLEANED_CHARS:
        return "too little text"
    return None


def session_known(conn, session_id: str) -> bool:
    """True when Cairn already holds this session: captured live, by an
    earlier backfill, or by a backfill-<id> loader. A session whose only rows
    are retracted backfill rows is not known, so it can be backfilled again."""
    ids = (session_id, f"backfill-{session_id}")
    row = conn.execute(
        "SELECT 1 FROM sessions WHERE session_id IN (?, ?) LIMIT 1", ids).fetchone()
    if row is None:
        row = conn.execute(
            "SELECT 1 FROM memories WHERE session_id IN (?, ?) LIMIT 1", ids).fetchone()
        return row is not None
    live = conn.execute(
        "SELECT COUNT(*) FROM memories WHERE session_id IN (?, ?) AND NOT "
        "(source_ref = ? AND archived_reason LIKE 'retracted:%')",
        ids + (config.SESSION_BACKFILL_VERSION,)).fetchone()[0]
    retracted = conn.execute(
        "SELECT COUNT(*) FROM memories WHERE session_id IN (?, ?) AND "
        "source_ref = ? AND archived_reason LIKE 'retracted:%'",
        ids + (config.SESSION_BACKFILL_VERSION,)).fetchone()[0]
    return not (live == 0 and retracted > 0)


# ---------------------------------------------------------------- slicing

def _turn_size(turn: dict) -> int:
    return len(turn["text"]) + 60  # the "## turn" header


def chunk_turns(turns: list[dict], max_chars: int, overlap: int) -> list[list[dict]]:
    """Split turns into slices of at most max_chars, on turn boundaries. Each
    slice after the first starts with the last `overlap` turns of the one
    before it, unless those alone would leave no room."""
    chunks: list[list[dict]] = []
    cur: list[dict] = []
    cur_len = 0
    fresh = 0  # turns in cur not already sent in the previous slice
    for turn in turns:
        size = _turn_size(turn)
        if fresh and cur_len + size > max_chars:
            chunks.append(cur)
            cur = cur[-overlap:] if overlap else []
            cur_len = sum(_turn_size(t) for t in cur)
            if cur_len + size > max_chars:
                cur, cur_len = [], 0
            fresh = 0
        cur.append(turn)
        cur_len += size
        fresh += 1
    if fresh:
        chunks.append(cur)
    return chunks


def render_chunk(turns: list[dict], max_chars: int) -> str:
    """Render a slice, clipping a single turn too long to fit on its own."""
    clipped = []
    for t in turns:
        if len(t["text"]) > max_chars:
            half = max_chars // 2
            t = {**t, "text": t["text"][:half] + "\n[...]\n" + t["text"][-half:]}
        clipped.append(t)
    return session_extract.render(clipped)


# ---------------------------------------------------------------- distilling

def normalise_entry(entry) -> dict | None:
    if not isinstance(entry, dict):
        return None
    mem_type = str(entry.get("type", "")).strip().lower()
    topic = " ".join(str(entry.get("topic", "")).split())
    content = " ".join(str(entry.get("content", "")).split())
    if mem_type not in ALLOWED_TYPES or not topic or not content:
        return None

    def _strings(value) -> list[str]:
        if isinstance(value, str):
            value = [value]
        if not isinstance(value, list):
            return []
        return [" ".join(str(v).split()) for v in value if str(v).strip()]

    return {"type": mem_type, "topic": topic, "content": content,
            "keywords": _strings(entry.get("keywords")),
            "facts": _strings(entry.get("facts"))}


def parse_entries(text: str) -> list[dict]:
    """The JSON array in a distil reply, as normalised entries. Raises
    ValueError when the reply holds no array."""
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end < start:
        raise ValueError("no JSON array in reply")
    items = json.loads(text[start:end + 1])
    if not isinstance(items, list):
        raise ValueError("reply is not a JSON array")
    return [e for e in (normalise_entry(i) for i in items) if e is not None]


def build_prompt(text: str, project: str, date: str, label: str) -> str:
    # Plain replacement: the prompt holds literal JSON braces.
    return (PROMPT.replace("<<PROJECT>>", project or "unknown")
            .replace("<<DATE>>", date or "unknown")
            .replace("<<LABEL>>", label)
            .replace("<<TEXT>>", text))


def distill(text: str, project: str, date: str, label: str, *, model: str,
            timeout: int, retries: int, call_llm=None) -> list[dict] | None:
    """Distil one slice. A failed call or an unparseable reply is retried;
    None means every attempt failed."""
    if call_llm is None:
        from cairn.analyser import call_llm  # read-only, no injection
    prompt = build_prompt(text, project, date, label)
    for attempt in range(1 + retries):
        if attempt:
            _log(f"  {label}: retry {attempt}/{retries}")
        try:
            return parse_entries(call_llm(prompt, timeout=timeout, model=model))
        except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired) as e:
            _log(f"  {label}: {type(e).__name__}: {str(e)[:200]}")
    return None


# ---------------------------------------------------------------- storing

def _memory_columns(conn) -> set[str]:
    return {r[1] for r in conn.execute("PRAGMA table_info(memories)").fetchall()}


def _sync_fields(conn, cols: set[str]) -> dict:
    """Sync provenance, as hooks/storage.py stamps it, when the DB has it."""
    tables = {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    if not ("lamport" in cols and "created_by_node" in cols and "node_state" in tables):
        return {}
    from cairn.sync.identity import (bump_lamport, ensure_node_id,
                                     get_embedding_model_version, get_user_id)
    node, user = ensure_node_id(), get_user_id()
    return {"created_by_node": node, "updated_by_node": node, "user_id": user,
            "updated_by": user, "lamport": bump_lamport(conn), "visibility": "team",
            "embedding_model_version": get_embedding_model_version()}


def register_session(conn, meta: dict, project: str | None) -> None:
    conn.execute(
        "INSERT OR IGNORE INTO sessions (session_id, project, transcript_path, started_at) "
        "VALUES (?, ?, ?, COALESCE(?, CURRENT_TIMESTAMP))",
        (meta["session_id"], project, meta["path"], _sql_ts(meta["first_ts"])))


def store_entries(conn, entries: list[dict], *, session_id: str, project: str | None,
                  created_at: str | None, emb, accepted: list) -> tuple[list[int], dict]:
    """Insert entries add-only. Returns (inserted ids, skip counts by reason).

    `accepted` carries (type, topic, vector) for entries already stored in this
    session, so overlapping slices do not store the same point twice. Raises
    RuntimeError when the embedder is unavailable: without vectors there is no
    dedup, and an un-deduplicated backfill is worse than none.
    """
    cols = _memory_columns(conn)
    inserted: list[int] = []
    skipped: dict[str, int] = {}

    def _skip(reason: str) -> None:
        skipped[reason] = skipped.get(reason, 0) + 1

    for e in entries:
        text = " ".join([e["content"], *e["facts"]])
        if _SECRET_RE.search(text):
            _skip("secret")
            continue
        search_text = f"{project + ' ' if project else ''}{e['type']} {e['topic']} {e['content']}"
        vec = emb.embed(search_text)
        if vec is None:
            raise RuntimeError("embedder unavailable; nothing stored for this slice")

        if any((t == e["type"] and tp == e["topic"])
               or emb.cosine_similarity(v, vec) >= config.DEDUP_THRESHOLD
               for t, tp, v in accepted):
            _skip("repeat within session")
            continue

        same = conn.execute(
            "SELECT embedding FROM memories WHERE type = ? AND topic = ? AND deleted_at IS NULL "
            "AND (archived_reason IS NULL OR archived_reason = '') AND embedding IS NOT NULL",
            (e["type"], e["topic"])).fetchall()
        if any(emb.cosine_similarity(emb.from_blob(b), vec) >= config.DISTINCT_VARIANT_SIM_THRESHOLD
               for (b,) in same):
            _skip("same topic stored")
            continue

        nearest = emb.find_nearest(conn, search_text, limit=1)
        if nearest and nearest[0]["similarity"] >= config.DEDUP_THRESHOLD:
            _skip("duplicate stored")
            continue

        blob = emb.to_blob(vec)
        topic_vec = emb.embed(e["topic"])
        fields = {
            "type": e["type"], "topic": e["topic"], "content": e["content"],
            "embedding": blob,
            "topic_embedding": emb.to_blob(topic_vec) if topic_vec is not None else None,
            "session_id": session_id, "project": project,
            "keywords": ",".join(e["keywords"]) or None,
            "facts": "\n".join(e["facts"]) or None,
            "origin_id": str(uuid.uuid4()),
            "source_ref": config.SESSION_BACKFILL_VERSION,
        }
        if created_at:
            fields["created_at"] = fields["updated_at"] = created_at
        fields.update(_sync_fields(conn, cols))
        fields = {k: v for k, v in fields.items() if k in cols}
        conn.execute(
            f"INSERT INTO memories ({', '.join(fields)}) VALUES ({', '.join('?' * len(fields))})",
            list(fields.values()))
        new_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
        emb.upsert_vec_index(conn, new_id, blob)
        inserted.append(new_id)
        accepted.append((e["type"], e["topic"], vec))
    return inserted, skipped


def retract(conn, session_id: str | None = None) -> int:
    """Archive backfilled rows, all of them or one session's."""
    sql = ("UPDATE memories SET archived_reason = ?, confidence = 0, "
           "updated_at = CURRENT_TIMESTAMP WHERE source_ref = ? "
           "AND (archived_reason IS NULL OR archived_reason = '')")
    params: list = [f"retracted:{config.SESSION_BACKFILL_VERSION}",
                    config.SESSION_BACKFILL_VERSION]
    if session_id:
        sql += " AND session_id = ?"
        params.append(session_id)
    cur = conn.execute(sql, params)
    conn.commit()
    return cur.rowcount


# ---------------------------------------------------------------- driver

def resolve_project(meta: dict, override: str | None) -> str | None:
    if override:
        return override
    from hooks.hook_helpers import resolve_project as _resolve
    name = _resolve(meta["cwd"], meta["path"])
    return None if name in ("", ".", "/", "home") else name


def backfill_session(conn, meta: dict, project: str | None, *, emb, model: str,
                     dry_run: bool, call_llm=None) -> dict:
    """Distil and store one session. Returns a summary dict."""
    max_chars = config.SESSION_BACKFILL_MAX_CHARS
    chunks = chunk_turns(meta["turns"], max_chars, config.SESSION_BACKFILL_OVERLAP_TURNS)
    date = (_sql_ts(meta["first_ts"]) or "")[:10]
    summary = {"session_id": meta["session_id"], "project": project, "slices": len(chunks),
               "failed_slices": 0, "entries": 0, "stored": 0, "skipped": {}}
    accepted: list = []
    registered = False
    for i, chunk in enumerate(chunks, 1):
        label = f"{meta['session_id'][:8]} {i}/{len(chunks)}"
        entries = distill(render_chunk(chunk, max_chars), project or "", date, label,
                          model=model, timeout=config.SESSION_BACKFILL_TIMEOUT_S,
                          retries=config.SESSION_BACKFILL_RETRIES, call_llm=call_llm)
        if entries is None:
            summary["failed_slices"] += 1
            continue
        summary["entries"] += len(entries)
        if dry_run:
            for e in entries:
                print(f"  [{e['type']}] {e['topic']}: {e['content']}")
            continue
        # Registered only once a slice distils, so a session whose every call
        # failed is not marked known and is tried again on the next run.
        if not registered:
            register_session(conn, meta, project)
            registered = True
        created_at = _sql_ts(chunk[-1].get("timestamp", "")) or _sql_ts(meta["last_ts"])
        ids, skipped = store_entries(conn, entries, session_id=meta["session_id"],
                                     project=project, created_at=created_at,
                                     emb=emb, accepted=accepted)
        conn.commit()
        summary["stored"] += len(ids)
        for k, v in skipped.items():
            summary["skipped"][k] = summary["skipped"].get(k, 0) + v
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Backfill Cairn memories from past Claude Code session transcripts")
    ap.add_argument("paths", nargs="*", help="transcripts to process (default: all under --root)")
    ap.add_argument("--root", default=DEFAULT_ROOT, help=f"transcript root (default {DEFAULT_ROOT})")
    ap.add_argument("--since", help="only sessions active on or after this date (YYYY-MM-DD)")
    ap.add_argument("--limit", type=int, help="process at most N sessions")
    ap.add_argument("--project", help="project label for every session (default: from its cwd)")
    ap.add_argument("--model", default=os.environ.get("CAIRN_BACKFILL_MODEL",
                                                      config.SESSION_BACKFILL_MODEL))
    ap.add_argument("--include-headless", action="store_true",
                    help="also distil headless `claude -p` runs")
    ap.add_argument("--force", action="store_true",
                    help="process sessions Cairn already knows; only entries not already stored are added")
    ap.add_argument("--list", action="store_true", help="list what would be distilled; no model calls")
    ap.add_argument("--dry-run", action="store_true", help="distil and print; store nothing")
    ap.add_argument("--retract", action="store_true",
                    help=f"archive rows written by {config.SESSION_BACKFILL_VERSION}")
    ap.add_argument("--session", help="with --retract, only this session id")
    args = ap.parse_args(argv)

    from hooks.hook_helpers import get_conn, get_embedder
    conn = get_conn()

    if args.retract:
        n = retract(conn, args.session)
        _log(f"Retracted {n} memories written by {config.SESSION_BACKFILL_VERSION}")
        return 0

    paths = [Path(p) for p in args.paths] or find_transcripts(args.root)
    candidates = []
    for path in paths:
        meta = read_session(path)
        if args.since and (meta["last_ts"] or "")[:10] < args.since:
            continue
        reason = skip_reason(meta, args.include_headless)
        if reason is None and not args.force and session_known(conn, meta["session_id"]):
            reason = "already in Cairn"
        if reason:
            if args.paths or args.list:
                _log(f"skip {meta['session_id']}: {reason}")
            continue
        candidates.append(meta)
    candidates.sort(key=lambda m: m["first_ts"])
    if args.limit is not None:
        candidates = candidates[:args.limit]

    if args.list:
        for m in candidates:
            chars = sum(len(t["text"]) for t in m["turns"])
            print(f"{m['first_ts'][:10]}  {m['session_id']}  "
                  f"{resolve_project(m, args.project) or '-':20}  {len(m['turns']):4} turns  {chars:8} chars")
        _log(f"{len(candidates)} session(s) to distil")
        return 0

    emb = None if args.dry_run else get_embedder()
    if not args.dry_run and emb is None:
        _log("Embedder unavailable: start the Cairn daemon and retry.")
        return 1

    totals = {"sessions": 0, "stored": 0, "failed_slices": 0}
    for meta in candidates:
        project = resolve_project(meta, args.project)
        _log(f"{meta['session_id']} ({project or '-'}, {meta['first_ts'][:10]})")
        try:
            s = backfill_session(conn, meta, project, emb=emb, model=args.model,
                                 dry_run=args.dry_run)
        except RuntimeError as e:
            _log(f"  stopped: {e}")
            return 1
        _log(f"  {s['slices']} slice(s), {s['entries']} entries, {s['stored']} stored"
             + (f", skipped {s['skipped']}" if s["skipped"] else "")
             + (f", {s['failed_slices']} slice(s) failed" if s["failed_slices"] else ""))
        totals["sessions"] += 1
        totals["stored"] += s["stored"]
        totals["failed_slices"] += s["failed_slices"]
    _log(f"Done: {totals['sessions']} session(s), {totals['stored']} memories stored"
         + (f", {totals['failed_slices']} slice(s) failed" if totals["failed_slices"] else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
