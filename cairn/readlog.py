#!/usr/bin/env python3
"""Read side of the source read log written by the cache wrapper
(claude-context-hooks hooks/lib/readlog.py).

    spans(...)                 [(path, ls, le)] for a session or a time window
    python -m cairn.readlog coverage MANIFEST [--since EPOCH]

`coverage` answers the review question "which changed symbols did nobody
read": for every working worktree in a ticket-review manifest it maps the
range's added and changed symbols to graph spans and reports, per symbol,
whether any read since the manifest was written overlapped it. Reads from
subagents count, because every Bash read passes through the wrapper.
"""
from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

LOG_DIR = Path(os.environ.get("CAIRN_READLOG_DIR", str(Path.home() / ".cache" / "cairn" / "readlog")))


def events(since: Optional[float] = None, session_id: Optional[str] = None, days: int = 2):
    since = since if since is not None else time.time() - days * 86400
    day = time.localtime(since)
    start = time.mktime((day.tm_year, day.tm_mon, day.tm_mday, 0, 0, 0, 0, 0, -1))
    t = start
    while t <= time.time() + 86400:
        f = LOG_DIR / time.strftime("%Y-%m-%d.jsonl", time.localtime(t))
        if f.exists():
            with open(f) as fh:
                for line in fh:
                    try:
                        e = json.loads(line)
                    except ValueError:
                        continue
                    if e.get("ts", 0) < since:
                        continue
                    if session_id and e.get("session") != session_id:
                        continue
                    yield e
        t += 86400


def spans(session_id: Optional[str] = None, since: Optional[float] = None, prefixes=None):
    out = []
    for e in events(since=since, session_id=session_id):
        p = e.get("path", "")
        if prefixes and not any(p.startswith(x) for x in prefixes):
            continue
        out.append((p, int(e.get("ls", 0)), int(e.get("le", 0))))
    return out


def _changed_symbols(wt: str, base: str, head: str):
    """(rel, name, kind, ls, le) for graph symbols in the head worktree whose
    span overlaps a changed hunk of base..head."""
    r = subprocess.run(["git", "-C", wt, "diff", "-U0", f"{base}..{head}"], capture_output=True, text=True)
    hunks: dict[str, list] = {}
    cur = None
    for line in r.stdout.splitlines():
        if line.startswith("+++ "):
            cur = line[6:] if line.startswith("+++ b/") else None
        elif line.startswith("@@") and cur:
            part = line.split("+", 1)[1].split(" ", 1)[0]
            a, _, n = part.partition(",")
            a, n = int(a), int(n or 1)
            if n:
                hunks.setdefault(cur, []).append((a, a + n - 1))
    db = Path(wt) / ".code-review-graph" / "graph.db"
    if not db.exists():
        return []
    try:
        from cairn import cfix
        cfix.ensure(db)
    except Exception:
        pass
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    out = []
    for rel, rs in hunks.items():
        for name, kind, ls, le in con.execute(
                "SELECT name, kind, line_start, line_end FROM nodes WHERE kind NOT IN ('File') "
                "AND (file_path = ? OR file_path LIKE '%/' || ?)", (str(Path(wt) / rel), rel)):
            if ls and any(a <= (le or ls) and ls <= b for a, b in rs):
                out.append((rel, name, kind, ls, le or ls))
    con.close()
    return out


def coverage(manifest_path: str, since: Optional[float] = None) -> list[dict]:
    m = json.loads(Path(manifest_path).read_text())
    since = since if since is not None else Path(manifest_path).stat().st_mtime - 600
    rows = []
    for e in m.get("entries", []):
        if e.get("role") != "working" or not e.get("wt"):
            continue
        wt = os.path.realpath(e["wt"])
        base = e.get("base_sha") or m.get("base_sha")
        if not base:
            continue
        reads = [s for s in spans(since=since, prefixes=[wt])]
        for rel, name, kind, ls, le in _changed_symbols(wt, base, e.get("sha") or "HEAD"):
            path = os.path.join(wt, rel)
            hits = [r for r in reads if r[0] == path and r[1] <= le and r[2] >= ls]
            covered = set()
            for _, a, b in hits:
                covered.update(range(max(a, ls), min(b, le) + 1))
            rows.append(dict(repo=e["repo"], file=rel, symbol=name, kind=kind, line_start=ls, line_end=le,
                             reads=len(hits), covered=round(len(covered) / max(1, le - ls + 1), 2)))
    return rows


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Source read log: spans and review coverage")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("coverage", help="changed symbols in a review and whether anyone read them")
    c.add_argument("manifest")
    c.add_argument("--since", type=float, help="epoch; default: 10 min before the manifest was written")
    c.add_argument("--json", action="store_true")
    s = sub.add_parser("spans")
    s.add_argument("--session")
    a = ap.parse_args(argv)
    if a.cmd == "spans":
        for p, ls, le in spans(session_id=a.session):
            print(f"{p}:{ls}-{le}")
        return 0
    rows = coverage(a.manifest, a.since)
    if a.json:
        print(json.dumps(rows))
        return 0
    unread = [r for r in rows if not r["reads"]]
    partial = [r for r in rows if r["reads"] and r["covered"] < 0.9]
    print(f"coverage: {len(rows)} changed symbol(s), {len(rows) - len(unread)} read, "
          f"{len(unread)} unread, {len(partial)} read in part")
    for r in sorted(rows, key=lambda r: (r["reads"] > 0, r["covered"], r["file"], r["line_start"])):
        mark = "UNREAD" if not r["reads"] else ("part" if r["covered"] < 0.9 else "read")
        print(f"  {mark:6} {r['repo']}:{r['file']}:{r['line_start']}-{r['line_end']}  {r['kind']} {r['symbol']}"
              + (f"  ({r['reads']} read(s), {int(r['covered'] * 100)}%)" if r["reads"] else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
