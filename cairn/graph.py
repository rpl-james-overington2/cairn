#!/usr/bin/env python3
"""Query layer over .code-review-graph/graph.db — joins code graph with cairn memories."""

try:
    import pysqlite3 as sqlite3  # type: ignore[import-untyped]
except ImportError as _pysqlite_err:  # pragma: no cover
    import os as _os
    if _os.environ.get("CAIRN_ALLOW_STDLIB_SQLITE") == "1":
        import sqlite3  # opt-in; stdlib may corrupt WAL DBs under concurrent multi-version access
    else:
        raise ImportError(
            "cairn requires pysqlite3 (stdlib sqlite3 can corrupt WAL DBs under "
            "concurrent multi-version access). graph.py reads the WAL cairn.db. "
            "Install pysqlite3-binary, or set CAIRN_ALLOW_STDLIB_SQLITE=1 to override."
        ) from _pysqlite_err
import sys
import os
import json
import time
from pathlib import Path

USAGE = """Usage: cairn-graph [--repo PATH] <command> [symbol]

--repo PATH queries the graph at or above PATH instead of the current directory.

Commands:
  --location SYMBOL      Show file:line for symbol
  --callers SYMBOL       Show what calls this symbol, then code mentions no edge explains
  --callees SYMBOL       Show what this symbol calls
  --tests SYMBOL         Show tests for this symbol
  --summary              Repo-level overview
  --knowledge SYMBOL     Join graph data with cairn memories
  --context-pack SYMBOL  All-in-one context for a symbol
  --impact SYMBOL        One-line blast-radius summary
  --orientation          Tier-1 repo orientation block (modules/flows/hubs)
  --file-context FILE    Tier-2 structural context for a file's symbols
  --interfaces [NAME]    ROS topics, services, actions and parameters bound by a
                         string literal; with NAME, every use of that name
                         (message fields, launch and config included)

--workspace DB queries a review's linked workspace (cross-repo links):
  --summary              Links by kind and repo pair, call resolution per repo
  --callers SYMBOL       Cross-repo calls, hooks and subclasses reaching SYMBOL
  --uses NAME            Cross-repo uses of a message, field, topic or package
  --impact               Cross-repo links that reach the review's diff
"""


def _isolated():
    return os.environ.get("CAIRN_ISOLATED") == "1"


_repaired = set()


def _repair(db_path):
    """Run the C/C++ repair pass once per graph per process. Incremental and
    fail-soft: a graph the watch daemon has just updated is repaired here."""
    if db_path in _repaired or os.environ.get("CAIRN_CFIX") == "0":
        return
    _repaired.add(db_path)
    try:
        from cairn import cfix
        cfix.ensure(db_path)
    except Exception as e:                      # never block a query on the repair
        print(f"# warning: cfix skipped for {db_path}: {e}", file=sys.stderr)


def _find_graph_db(repo_root=None):
    """Walk up from cwd to find .code-review-graph/graph.db."""
    start = Path(repo_root) if repo_root else Path.cwd()
    d = start.resolve()
    while True:
        candidate = d / ".code-review-graph" / "graph.db"
        if candidate.exists():
            _repair(candidate)
            return candidate
        parent = d.parent
        if parent == d:
            break
        d = parent
    raise FileNotFoundError(f"No .code-review-graph/graph.db found above {start}")


def _resolve_symbol(conn, name):
    """Find nodes matching name. Returns list of (qualified_name, kind, file_path, line_start, line_end)."""
    rows = conn.execute(
        "SELECT qualified_name, kind, file_path, line_start, line_end FROM nodes WHERE name = ?",
        (name,)
    ).fetchall()
    if not rows:
        rows = conn.execute(
            "SELECT qualified_name, kind, file_path, line_start, line_end FROM nodes WHERE qualified_name LIKE '%' || ?",
            (name,)
        ).fetchall()
    return rows


def _check_freshness(conn, file_path, repo_root):
    """Compare node's updated_at with file mtime. Returns True if fresh."""
    row = conn.execute(
        "SELECT updated_at FROM nodes WHERE file_path = ? LIMIT 1", (file_path,)
    ).fetchone()
    if not row:
        return True
    graph_time = row[0]
    full_path = Path(repo_root) / file_path if repo_root else Path(file_path)
    try:
        file_mtime = full_path.stat().st_mtime
    except OSError:
        return True  # file gone, can't check
    if file_mtime > graph_time + 1:
        print(f"# warning: {file_path} modified after last graph build", file=sys.stderr)
        return False
    return True


def location(symbol, repo_root=None):
    """Resolve symbol, print path:start-end for each match."""
    db_path = _find_graph_db(repo_root)
    rr = str(db_path.parent.parent)
    conn = sqlite3.connect(str(db_path)); conn.execute("PRAGMA busy_timeout=3000")
    matches = _resolve_symbol(conn, symbol)
    conn.close()
    if not matches:
        return f"Symbol not found: {symbol}"
    if len(matches) == 1:
        qn, kind, fp, ls, le = matches[0]
        _check_freshness(sqlite3.connect(str(db_path)), fp, rr)
        return f"{fp}:{ls}-{le}"
    lines = []
    for qn, kind, fp, ls, le in matches:
        lines.append(f"{fp}:{ls}-{le}  [{kind}] {qn}")
    return "\n".join(lines)


def _target_forms(qn):
    """Match forms for a call target: exact qualified, bare name, Class.name.

    Cross-file calls are stored with unresolved bare/dotted targets in several
    languages (e.g. Kotlin), so qualified-only matching loses real callers.
    """
    bare = qn.rsplit("::", 1)[-1].rsplit(".", 1)[-1]
    return (
        "(target_qualified = ? OR target_qualified = ? OR target_qualified LIKE ?)",
        (qn, bare, f"%.{bare}"),
    )


def _rel(path, rr):
    """Path relative to the repo root where it sits inside it, else unchanged."""
    if path and os.path.isabs(path) and rr and path.startswith(rr.rstrip("/") + "/"):
        return path[len(rr.rstrip("/")) + 1:]
    return path


_TEXT_GLOBS = ("py", "c", "cc", "cpp", "cxx", "h", "hh", "hpp", "hxx", "sh", "bash",
               "js", "ts", "tsx", "java", "kt", "rs", "go")
_TEXT_SHOWN = 15
_TEXT_TOO_COMMON = 200
_COMMENT_PREFIXES = ("#", "//", "/*", "*", '"""', "'''")
_HEADER_EXTS = (".h", ".hh", ".hpp", ".hxx")


def _text_mentions(bare, rr, covered, def_lines):
    """Code lines that name `bare` and that no graph edge accounts for.

    The extractor records calls. A callback passed by reference, a member call
    through a pointer it could not type, and a header declaration are all
    absent from the edges, so a clean callers list is not proof of absence.
    Returns None when the search could not run, else (total, lines).
    """
    import shutil
    import subprocess
    rg = shutil.which("rg")
    if not rg or len(bare) < 4:
        return None
    cmd = [rg, "-n", "--no-heading", "-w", "-F", bare,
           "--glob", "!.code-review-graph", "--glob", "!.worktrees"]
    for ext in _TEXT_GLOBS:
        cmd += ["--glob", f"*.{ext}"]
    try:
        out = subprocess.run(cmd + ["."], cwd=rr, capture_output=True, text=True, timeout=20).stdout
    except (subprocess.SubprocessError, OSError):
        return None
    hits = []
    for raw in out.splitlines():
        parts = raw.split(":", 2)
        if len(parts) != 3 or not parts[1].isdigit():
            continue
        path, line, text = parts[0][2:] if parts[0].startswith("./") else parts[0], int(parts[1]), parts[2].strip()
        if (path, line) in covered or (path, line) in def_lines:
            continue
        if text.startswith(_COMMENT_PREFIXES):
            continue
        label = "decl" if path.endswith(_HEADER_EXTS) and text.endswith(";") and "=" not in text else "ref"
        hits.append(f"{path}:{line}  [{label}] {text[:90]}")
    return len(hits), hits


def callers(symbol, repo_root=None, text=True):
    """Edges whose target matches the symbol, then code mentions no edge explains.

    A caller matched only by bare name is labelled, with the number of symbols
    sharing that name when there is more than one: the edge may belong to any
    of them.
    """
    db_path = _find_graph_db(repo_root)
    rr = str(db_path.parent.parent)
    conn = sqlite3.connect(str(db_path)); conn.execute("PRAGMA busy_timeout=3000")
    matches = _resolve_symbol(conn, symbol)
    if not matches:
        # Defined in another repo: this graph can still hold calls to it by name.
        bare = symbol.rsplit("::", 1)[-1].rsplit(".", 1)[-1]
        rows = conn.execute(
            "SELECT DISTINCT file_path, line, source_qualified FROM edges WHERE kind = 'CALLS' AND "
            "(target_qualified = ? OR target_qualified LIKE ? OR target_qualified LIKE ?)",
            (bare, f"%.{bare}", f"%::{bare}")
        ).fetchall()
        conn.close()
        results = [f"{_rel(fp, rr)}:{line}  {_rel(src, rr)}  [name-only, defined outside this repo]"
                   for fp, line, src in rows]
        found = _text_mentions(bare, rr, {(_rel(fp, rr), line) for fp, line, _s in rows}, set()) if text else None
        if found and found[0] and found[0] <= _TEXT_TOO_COMMON:
            results.append(f"# code mentions of '{bare}' with no graph edge ({found[0]}):")
            results.extend(found[1][:_TEXT_SHOWN])
            if found[0] > _TEXT_SHOWN:
                results.append(f"# +{found[0] - _TEXT_SHOWN} more: rg -nw '{bare}'")
        if not results:
            return f"Symbol not found: {symbol}"
        return "\n".join([f"# '{symbol}' is not defined in this repo; paths relative to {rr}"] + results)
    results = []
    seen = set()
    covered = set()
    relative = False
    def_lines = {(_rel(fp, rr), ls) for _qn, _kind, fp, ls, _le in matches}
    bare = matches[0][0].rsplit("::", 1)[-1].rsplit(".", 1)[-1]
    for qn, _kind, _fp, _ls, _le in matches:
        clause, params = _target_forms(qn)
        rows = conn.execute(
            f"SELECT file_path, line, source_qualified, target_qualified FROM edges WHERE {clause}",
            params
        ).fetchall()
        for fp, line, src, tgt in rows:
            if (fp, line, src) in seen:
                continue
            seen.add((fp, line, src))
            relative = relative or _rel(fp, rr) != fp
            covered.add((_rel(fp, rr), line))
            note = ""
            if tgt != qn:
                same = conn.execute("SELECT count(*) FROM nodes WHERE name = ?", (bare,)).fetchone()[0]
                note = f"  [name-only, {same} candidates]" if same > 1 else "  [name-only]"
            results.append(f"{_rel(fp, rr)}:{line}  {_rel(src, rr)}{note}")
    conn.close()
    found = _text_mentions(bare, rr, covered, def_lines) if text else None
    if found and found[0]:
        total, hits = found
        if total > _TEXT_TOO_COMMON:
            results.append(f"# {total} code mentions of '{bare}' outside the graph: too common to list")
        else:
            results.append(f"# code mentions of '{bare}' with no graph edge ({total}): callbacks passed by "
                           "reference, declarations, calls the extractor missed")
            results.extend(hits[:_TEXT_SHOWN])
            if total > _TEXT_SHOWN:
                results.append(f"# +{total - _TEXT_SHOWN} more: rg -nw '{bare}'")
    if not results:
        return f"No callers found for {symbol}"
    if relative:
        results.insert(0, f"# paths relative to {rr}")
    return "\n".join(results)


def callees(symbol, repo_root=None):
    """Get edges where source_qualified matches the symbol."""
    db_path = _find_graph_db(repo_root)
    rr = str(db_path.parent.parent)
    conn = sqlite3.connect(str(db_path)); conn.execute("PRAGMA busy_timeout=3000")
    matches = _resolve_symbol(conn, symbol)
    if not matches:
        conn.close()
        return f"Symbol not found: {symbol}"
    qnames = [m[0] for m in matches]
    results = []
    for qn in qnames:
        rows = conn.execute(
            "SELECT file_path, line, target_qualified, kind FROM edges WHERE source_qualified = ?",
            (qn,)
        ).fetchall()
        for fp, line, tgt, kind in rows:
            results.append(f"{_rel(fp, rr)}:{line}  {_rel(tgt, rr)}")
    conn.close()
    if not results:
        return f"No callees found for {symbol}"
    return "\n".join(results)


def tests(symbol, repo_root=None):
    """Get TESTED_BY edges for the symbol."""
    db_path = _find_graph_db(repo_root)
    conn = sqlite3.connect(str(db_path)); conn.execute("PRAGMA busy_timeout=3000")
    matches = _resolve_symbol(conn, symbol)
    if not matches:
        conn.close()
        return f"Symbol not found: {symbol}"
    qnames = [m[0] for m in matches]
    results = []
    for qn in qnames:
        rows = conn.execute(
            "SELECT target_qualified FROM edges WHERE source_qualified = ? AND kind = 'TESTED_BY'",
            (qn,)
        ).fetchall()
        for (tgt,) in rows:
            # Resolve test location
            loc = conn.execute(
                "SELECT file_path, line_start, line_end FROM nodes WHERE qualified_name = ?",
                (tgt,)
            ).fetchone()
            if loc:
                results.append(f"{loc[0]}:{loc[1]}-{loc[2]}  {tgt}")
            else:
                results.append(f"???  {tgt}")
    conn.close()
    if not results:
        return f"No tests found for {symbol}"
    return "\n".join(results)


def summary(repo_root=None):
    """Repo-level overview."""
    db_path = _find_graph_db(repo_root)
    conn = sqlite3.connect(str(db_path)); conn.execute("PRAGMA busy_timeout=3000")
    node_count = conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
    edge_count = conn.execute("SELECT COUNT(*) FROM edges").fetchone()[0]

    # Entry points: functions with 0 callers, non-test, non-private
    entry_points = conn.execute("""
        SELECT n.qualified_name, n.file_path, n.line_start
        FROM nodes n
        WHERE n.kind IN ('Function', 'method')
          AND n.is_test = 0
          AND n.name NOT LIKE '\\_%' ESCAPE '\\'
          AND n.qualified_name NOT IN (
            SELECT DISTINCT target_qualified FROM edges WHERE kind = 'CALLS'
          )
        ORDER BY n.file_path, n.line_start
        LIMIT 15
    """).fetchall()

    # Top 10 by fan-in
    top_fanin = conn.execute("""
        SELECT target_qualified, COUNT(*) as cnt
        FROM edges WHERE kind = 'CALLS'
        GROUP BY target_qualified
        ORDER BY cnt DESC
        LIMIT 10
    """).fetchall()

    # Untested public functions
    untested = conn.execute("""
        SELECT n.qualified_name, n.file_path
        FROM nodes n
        WHERE n.kind IN ('Function', 'method')
          AND n.is_test = 0
          AND n.name NOT LIKE '\\_%' ESCAPE '\\'
          AND n.qualified_name NOT IN (
            SELECT source_qualified FROM edges WHERE kind = 'TESTED_BY'
          )
        ORDER BY n.file_path
        LIMIT 15
    """).fetchall()

    lines = [f"Nodes: {node_count}  Edges: {edge_count}", ""]

    if entry_points:
        lines.append(f"Entry points ({len(entry_points)}):")
        for qn, fp, ls in entry_points:
            lines.append(f"  {fp}:{ls}  {qn}")
        lines.append("")

    if top_fanin:
        lines.append("Top fan-in:")
        for qn, cnt in top_fanin:
            lines.append(f"  {cnt:3d}x  {qn}")
        lines.append("")

    if untested:
        lines.append(f"Untested public ({len(untested)}):")
        for qn, fp in untested:
            lines.append(f"  {fp}  {qn}")

    conn.close()
    return "\n".join(lines)


def _cairn_db_path():
    """Resolve cairn DB path."""
    cairn_home = os.environ.get("CAIRN_HOME", os.path.expanduser("~/Projects/cairn"))
    return os.path.join(cairn_home, "cairn", "cairn.db")


def knowledge(symbol, repo_root=None):
    """Join graph data with cairn memories.

    Keyed links first (cairn.symbols: memories written with a "sym" ref, typed
    facts grouped by kind), each marked current or changed against the
    symbol's body now. Then memories that only mention the name or its file,
    labelled as such: a mention is a lead, not knowledge about this symbol."""
    db_path = _find_graph_db(repo_root)
    conn = sqlite3.connect(str(db_path)); conn.execute("PRAGMA busy_timeout=3000")
    matches = _resolve_symbol(conn, symbol)
    conn.close()
    if not matches:
        return f"Symbol not found: {symbol}"

    file_paths = list(set(m[2] for m in matches))
    cairn_path = _cairn_db_path()
    if not os.path.exists(cairn_path):
        return f"Cairn DB not found at {cairn_path}"

    cconn = sqlite3.connect(cairn_path); cconn.execute("PRAGMA busy_timeout=3000")
    seen_ids = set()
    lines = []

    # Keyed: compare each link's body hash with the symbol's body now.
    try:
        from cairn import symbols as _sym
        bare = symbol.split("::")[-1].split("(")[0]
        current = {}
        for qn, kind, fp, ls, le in matches:
            key = _sym.resolve(f"{fp}::{bare}")
            if key:
                current[(key["repo"], key["file"])] = key
        links = _sym.links_for(cconn, bare)
        for d in links:
            cur = current.get((d["repo"], d["file"]))
            if cur and d.get("qualified") and cur.get("qualified") != d["qualified"]:
                # another overload of the same name: resolve the linked one
                cur = _sym.resolve(f"{cur['path']}::{bare}", qual=d["qualified"])
                d["status"] = "changed" if not cur else None
            if cur:
                d["status"] = "current" if cur["body_hash"] == d["body_hash"] else "changed"
        facts = [d for d in links if d["fact_kind"]]
        notes = [d for d in links if not d["fact_kind"]]
        for title, group in (("facts", facts), ("linked", notes)):
            if not group:
                continue
            lines.append(f"{title}:")
            for d in group:
                if d["memory_id"] in seen_ids:
                    continue
                seen_ids.add(d["memory_id"])
                tag = f"[{d['fact_kind']}] " if d["fact_kind"] else ""
                stale = "" if d["status"] == "current" else (
                    "  (CHANGED since: body differs, re-check)" if d["status"] == "changed" else "  (unchecked)")
                if d.get("deps") and file_paths:
                    checks = _sym.check_deps(d["deps"], file_paths[0])
                    bad = [c for c in checks if c[1] in ("DIFFERS", "unresolved")]
                    stale += ("  (CONFIG " + "; ".join(f"{c[0]} {c[1]}: {c[2]}" for c in bad) + ")") if bad \
                        else "  (config holds: " + ", ".join(c[0] for c in checks) + ")"
                arch = "  (archived)" if d["archived"] else ""
                lines.append(f"  [{d['memory_id']}] {tag}{d['type']}/{d['topic']} "
                             f"({str(d['created_at'])[:10]}, {d['evidence']}){stale}{arch}: "
                             f"{_preview(d['content'])}")
    except Exception as e:                      # keyed links are additive; never block
        lines.append(f"# keyed links unavailable: {e}")

    mentions = []
    # Search by associated_files containing file paths
    for fp in file_paths:
        rows = cconn.execute(
            "SELECT id, type, topic, content, updated_at FROM memories "
            "WHERE associated_files LIKE '%' || ? || '%' AND deleted_at IS NULL "
            "ORDER BY updated_at DESC LIMIT 10",
            (fp,)
        ).fetchall()
        for r in rows:
            if r[0] not in seen_ids:
                seen_ids.add(r[0])
                mentions.append(r)

    # FTS search on symbol name
    try:
        _fts_sql = ("SELECT m.id, m.type, m.topic, m.content, m.updated_at "
                    "FROM memories_fts f JOIN memories m ON f.rowid = m.id "
                    "WHERE memories_fts MATCH ? AND m.deleted_at IS NULL "
                    "ORDER BY rank LIMIT 5")
        try:
            fts_rows = cconn.execute(_fts_sql, (symbol,)).fetchall()
        except Exception:
            # Hyphenated or dotted symbols parse as FTS5 syntax. The enclosing
            # try would swallow that into a silent empty result, so the symbol
            # would appear to have no attached knowledge at all.
            from cairn import ftsquery
            fts_rows = cconn.execute(_fts_sql, (ftsquery.sanitize(symbol),)).fetchall()
        for r in fts_rows:
            if r[0] not in seen_ids:
                seen_ids.add(r[0])
                mentions.append(r)
    except sqlite3.OperationalError:
        pass  # FTS table may not exist

    cconn.close()
    if mentions:
        lines.append("mentions (name or file only, not keyed to this symbol):")
        for mid, mtype, topic, content, updated in mentions:
            date = updated[:10] if updated and len(updated) >= 10 else str(updated)
            lines.append(f"  [{mid}] {mtype}/{topic} ({date}): {_preview(content)}")
    if not lines:
        return f"No cairn memories found for {symbol}"
    return "\n".join(lines)


def _preview(content, n=120):
    return content[:n] + "..." if len(content) > n else content


def context_pack(symbol, repo_root=None):
    """All-in-one context for a symbol."""
    db_path = _find_graph_db(repo_root)
    rr = str(db_path.parent.parent)
    conn = sqlite3.connect(str(db_path)); conn.execute("PRAGMA busy_timeout=3000")
    matches = _resolve_symbol(conn, symbol)
    if not matches:
        conn.close()
        return f"Symbol not found: {symbol}"

    # Use first match
    qn, kind, fp, ls, le = matches[0]
    _check_freshness(conn, fp, rr)

    parts = [f"## {qn} [{kind}]", f"## {fp}:{ls}-{le}", ""]

    # Read function body
    full_path = Path(rr) / fp
    if full_path.exists() and ls and le:
        try:
            file_lines = full_path.read_text().splitlines()
            body = file_lines[max(0, ls - 1):le]
            # Trim to keep output compact
            if len(body) > 40:
                body = body[:35] + [f"  ... ({len(body) - 35} more lines)"]
            parts.append("```")
            parts.extend(body)
            parts.append("```")
            parts.append("")
        except (OSError, UnicodeDecodeError):
            parts.append(f"(could not read {fp})")
            parts.append("")

    # Callers (compact)
    _clause, _params = _target_forms(qn)
    caller_rows = conn.execute(
        f"SELECT DISTINCT source_qualified FROM edges WHERE {_clause} AND kind = 'CALLS'",
        _params
    ).fetchall()
    if caller_rows:
        parts.append(f"Callers ({len(caller_rows)}):")
        for (src,) in caller_rows[:10]:
            parts.append(f"  {src}")
        if len(caller_rows) > 10:
            parts.append(f"  ... +{len(caller_rows) - 10} more")
        parts.append("")

    # Tests (compact)
    test_rows = conn.execute(
        "SELECT target_qualified FROM edges WHERE source_qualified = ? AND kind = 'TESTED_BY'",
        (qn,)
    ).fetchall()
    if test_rows:
        parts.append(f"Tests ({len(test_rows)}):")
        for (tgt,) in test_rows:
            parts.append(f"  {tgt}")
        parts.append("")

    conn.close()

    # Cairn memories. Left out under CAIRN_ISOLATED=1: a review verifier must
    # judge a finding from the code, not from earlier findings and facts keyed
    # to the same symbol.
    km = None if _isolated() else knowledge(symbol, repo_root)
    if km and not km.startswith("No cairn") and not km.startswith("Cairn DB"):
        parts.append("Memories:")
        parts.append(km)

    result = "\n".join(parts)
    # Truncate if over 2KB
    if len(result) > 2048:
        result = result[:2000] + "\n... (truncated)"
    return result


_IFACE_CALL = None
_IFACE_KINDS = {
    "create_publisher": "pub", "create_subscription": "sub", "create_service": "srv",
    "create_client": "client", "create_server": "action", "declare_parameter": "param",
    "get_parameter": "param", "ActionServer": "action", "ActionClient": "action",
}
_IFACE_FILE_GLOBS = ("py", "c", "cc", "cpp", "cxx", "h", "hh", "hpp", "hxx")
_IFACE_CONFIG_GLOBS = ("yaml", "yml", "xml", "launch", "json", "py", "cpp", "hpp", "h", "cc")


def _interface_scan(rr):
    """ROS names bound by a string literal: [(kind, name, relpath, line)].

    Topics, services, actions and parameters couple by string, which the call
    graph cannot see. A name held in a variable or constant is not found here.
    """
    import re
    import shutil
    import subprocess
    global _IFACE_CALL
    if _IFACE_CALL is None:
        _IFACE_CALL = re.compile(
            r"\b(" + "|".join(_IFACE_KINDS) + r")\b\s*(?:<[^;(){}]*?>)?\s*\(\s*"
            r"(?:[^\"'(),]+,\s*){0,2}[\"']([^\"'\n]+)[\"']")
    rg = shutil.which("rg")
    if not rg:
        return None
    cmd = [rg, "-l", "|".join(_IFACE_KINDS), "--glob", "!.code-review-graph", "--glob", "!.worktrees"]
    for ext in _IFACE_FILE_GLOBS:
        cmd += ["--glob", f"*.{ext}"]
    try:
        files = subprocess.run(cmd + ["."], cwd=rr, capture_output=True, text=True, timeout=30).stdout.split("\n")
    except (subprocess.SubprocessError, OSError):
        return None
    found = []
    for f in filter(None, files):
        f = f[2:] if f.startswith("./") else f
        try:
            body = (Path(rr) / f).read_text(errors="ignore")
        except OSError:
            continue
        for m in _IFACE_CALL.finditer(body):
            if len(m.group(2).strip("/")) < 2:
                continue  # "/" + name: the literal is a separator, not the interface
            found.append((_IFACE_KINDS[m.group(1)], m.group(2), f, body.count("\n", 0, m.start()) + 1))
    return sorted(found, key=lambda t: (t[1], t[2], t[3]))


def _message_fields(rr, name=None):
    """Fields of .msg/.srv/.action files: [(field, type, relpath, line)]."""
    import re
    found = []
    field = re.compile(r"^\s*([\w/\[\]<=]+)\s+([a-z]\w*)\s*(?:#.*)?$")
    for ext in ("msg", "srv", "action"):
        for p in Path(rr).rglob(f"*.{ext}"):
            rel = str(p.relative_to(rr))
            if rel.startswith((".worktrees", ".code-review-graph", "build/", "install/")):
                continue
            try:
                lines = p.read_text(errors="ignore").splitlines()
            except OSError:
                continue
            for i, line in enumerate(lines, 1):
                m = field.match(line)
                if m and (name is None or name in (m.group(2), p.stem)):
                    found.append((m.group(2), m.group(1), rel, i))
    return found


def interfaces(name=None, repo_root=None):
    """String-coupled ROS interfaces in the repo, or every use of one name."""
    import shutil
    import subprocess
    rr = str(_find_graph_db(repo_root).parent.parent)
    scan = _interface_scan(rr)
    if scan is None:
        return "Interface scan needs rg on PATH"
    if not name:
        if not scan:
            return "No string-bound ROS interfaces found"
        return "\n".join([f"# paths relative to {rr}"] + [f"{k:6} {n}  {f}:{ln}" for k, n, f, ln in scan])
    key = name.strip("/")
    out = [f"{k:6} {n}  {f}:{ln}" for k, n, f, ln in scan if n.strip("/") == key or n.strip("/").endswith("/" + key)]
    covered = {tuple(r.rsplit("  ", 1)[-1].rsplit(":", 1)) for r in out}
    out += [f"field  {t} {fld}  {f}:{ln}" for fld, t, f, ln in _message_fields(rr, name)]
    rg = shutil.which("rg")
    other = []
    if rg:
        cmd = [rg, "-n", "--no-heading", "-F", key, "--glob", "!.code-review-graph", "--glob", "!.worktrees"]
        for ext in _IFACE_CONFIG_GLOBS:
            cmd += ["--glob", f"*.{ext}"]
        try:
            raw = subprocess.run(cmd + ["."], cwd=rr, capture_output=True, text=True, timeout=20).stdout
        except (subprocess.SubprocessError, OSError):
            raw = ""
        for line in raw.splitlines():
            parts = line.split(":", 2)
            if len(parts) != 3:
                continue
            path = parts[0][2:] if parts[0].startswith("./") else parts[0]
            if (path, parts[1]) in covered:
                continue
            other.append(f"{path}:{parts[1]}  {parts[2].strip()[:90]}")
    if other:
        out.append(f"# other mentions of '{key}' in code, launch and config ({len(other)}):")
        out.extend(other[:20])
        if len(other) > 20:
            out.append(f"# +{len(other) - 20} more: rg -nF '{key}'")
    if not out:
        return f"No interface or mention found for {name}"
    return "\n".join([f"# paths relative to {rr}"] + out)


def impact(symbol, repo_root=None):
    """One-line blast-radius: callers:N tests:M files:F."""
    db_path = _find_graph_db(repo_root)
    conn = sqlite3.connect(str(db_path)); conn.execute("PRAGMA busy_timeout=3000")
    matches = _resolve_symbol(conn, symbol)
    if not matches:
        conn.close()
        return f"Symbol not found: {symbol}"

    qnames = [m[0] for m in matches]
    caller_files = set()
    caller_count = 0
    test_count = 0
    for qn in qnames:
        _clause, _params = _target_forms(qn)
        crows = conn.execute(
            f"SELECT file_path FROM edges WHERE {_clause} AND kind = 'CALLS'",
            _params
        ).fetchall()
        caller_count += len(crows)
        caller_files.update(r[0] for r in crows)
        trows = conn.execute(
            "SELECT COUNT(*) FROM edges WHERE source_qualified = ? AND kind = 'TESTED_BY'",
            (qn,)
        ).fetchone()
        test_count += trows[0]
    conn.close()
    return f"callers:{caller_count} tests:{test_count} files:{len(caller_files)}"


# Generic/builtin call targets that dominate fan-in counts but carry no
# architectural signal — excluded from hub surfacing.
_GENERIC_HUBS = {
    "execute", "get", "set", "len", "close", "print", "append", "join", "format",
    "split", "strip", "fetchone", "fetchall", "fetchmany", "str", "int", "float",
    "dict", "list", "set", "tuple", "open", "write", "read", "items", "keys",
    "values", "encode", "decode", "commit", "sort", "sorted", "range", "enumerate",
    "isinstance", "getattr", "setattr", "hasattr", "super", "log", "add", "pop",
}


def orientation_block(repo_root=None):
    """Tier 1: deterministic ~200-token repo orientation from the code graph.

    Modules (communities, test-dominated ones excluded), top flows by criticality,
    and real project hubs (builtins/stdlib and test helpers filtered out). Pure
    SQL, no LLM. Returns None if no graph.db is present or nothing useful is found.
    """
    try:
        db_path = _find_graph_db(repo_root)
    except FileNotFoundError:
        return None
    conn = sqlite3.connect(str(db_path)); conn.execute("PRAGMA busy_timeout=3000")
    try:
        parts = []

        # Header stamp: coverage + freshness so the model can assess trust at
        # a glance — a stale or vendor-polluted graph gets rationally skipped,
        # a fresh covering one gets used (cairn 2336462281793).
        try:
            n_nodes = conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
            n_files = conn.execute(
                "SELECT COUNT(DISTINCT file_path) FROM nodes").fetchone()[0]
            age_s = max(0.0, time.time() - os.path.getmtime(str(db_path)))
            if age_s < 3600:
                age = f"{int(age_s // 60)}m"
            elif age_s < 86400:
                age = f"{age_s / 3600:.1f}h"
            else:
                age = f"{age_s / 86400:.1f}d"
            parts.append(
                f"Graph: {n_nodes} nodes · {n_files} files · refreshed {age} ago")
            parts.append("")
        except (sqlite3.OperationalError, OSError):
            pass

        # Modules — architectural communities. Drop the test-dominated ones.
        try:
            comms = conn.execute(
                "SELECT name, key_symbols, size FROM community_summaries "
                "WHERE name NOT LIKE 'tests-%' AND name NOT LIKE 'test-%' "
                "ORDER BY size DESC LIMIT 5"
            ).fetchall()
        except sqlite3.OperationalError:
            comms = []
        if comms:
            mod_lines = []
            for name, key_symbols, size in comms:
                try:
                    arr = json.loads(key_symbols) if key_symbols else []
                except (json.JSONDecodeError, TypeError):
                    arr = []
                # Skip test-dominated communities — they aren't architecture.
                if arr and sum(s.startswith("test") for s in arr) > len(arr) / 2:
                    continue
                arr = [s for s in dict.fromkeys(arr) if s not in _GENERIC_HUBS][:4]
                syms = ", ".join(arr)
                mod_lines.append(f"  {name} ({size}): {syms}" if syms else f"  {name} ({size})")
            if mod_lines:
                parts.append("Modules:")
                parts.extend(mod_lines)
                parts.append("")

        # Key flows by criticality — entry-point function + its file.
        try:
            flows = conn.execute(
                "SELECT name, entry_point, criticality FROM flow_snapshots "
                "ORDER BY criticality DESC LIMIT 5"
            ).fetchall()
        except sqlite3.OperationalError:
            flows = []
        if flows:
            parts.append("Key flows (by criticality):")
            for name, entry, crit in flows:
                ep = entry.split("::")[-1] if entry and "::" in entry else (name or "?")
                fp = os.path.basename(entry.split("::")[0]) if entry and "::" in entry else ""
                crit_s = f" {crit:.2f}" if isinstance(crit, (int, float)) else ""
                parts.append(f"  {ep} ({fp}){crit_s}" if fp else f"  {ep}{crit_s}")
            parts.append("")

        # Hubs — top fan-in. Join to nodes drops stdlib/external (no node row) and
        # is_test=1 helpers; _GENERIC_HUBS drops project-defined generic names.
        try:
            hub_rows = conn.execute(
                "SELECT e.target_qualified, COUNT(*) c FROM edges e "
                "JOIN nodes n ON n.qualified_name = e.target_qualified "
                "WHERE e.kind='CALLS' AND n.is_test=0 "
                "GROUP BY e.target_qualified ORDER BY c DESC LIMIT 40"
            ).fetchall()
        except sqlite3.OperationalError:
            hub_rows = []
        hubs = []
        for tgt, c in hub_rows:
            short = tgt.split("::")[-1]
            if short in _GENERIC_HUBS:
                continue
            fp = os.path.basename(tgt.split("::")[0])
            hubs.append(f"{short} ({fp}) {c}x")
            if len(hubs) >= 6:
                break
        if hubs:
            parts.append("Hubs (high fan-in — edits ripple widely):")
            parts.append("  " + "; ".join(hubs))

        block = "\n".join(parts).strip()
        return block or None
    finally:
        conn.close()


def _graph_file_path(conn, file_path, rr):
    """Map a (possibly symlinked) absolute path to the file_path stored in the graph.

    The graph bakes in whatever absolute path the build used (e.g. /mnt/ssd/...),
    while a hook may report /home/jameo/... for the same bind-mounted checkout.
    Match by realpath, then by repo-relative tail, then basename.
    """
    for cand in (os.path.realpath(file_path), os.path.abspath(file_path)):
        if conn.execute("SELECT 1 FROM nodes WHERE file_path = ? LIMIT 1", (cand,)).fetchone():
            return cand
    try:
        rel = os.path.relpath(os.path.realpath(file_path), os.path.realpath(rr))
        if not rel.startswith(".."):
            row = conn.execute(
                "SELECT file_path FROM nodes WHERE file_path LIKE '%/' || ? LIMIT 1", (rel,)
            ).fetchone()
            if row:
                return row[0]
    except ValueError:
        pass
    row = conn.execute(
        "SELECT file_path FROM nodes WHERE file_path LIKE '%/' || ? LIMIT 1",
        (os.path.basename(file_path),)
    ).fetchone()
    return row[0] if row else None


_NEIGHBOUR_EDGE_KINDS = ("CALLS", "IMPORTS_FROM")


def _is_test_path(path):
    base = os.path.basename(path)
    return ("/tests/" in path or "/test/" in path or base.startswith("test_")
            or base.endswith("_test.py") or base == "conftest.py")


def neighbour_files(file_path, repo_root=None, limit=3):
    """Files joined to file_path by call or import edges, in either direction.

    Ordered by edge count (then path), excluding the file itself, test files and
    generic basenames (README.md, __init__.py, ...). Returns graph-stored absolute
    paths. Fails open: [] when there is no graph, the file is unknown to it, or
    the file changed after the last graph build.
    """
    try:
        from cairn.config import GENERIC_BASENAMES
    except Exception:
        GENERIC_BASENAMES = frozenset()
    try:
        db_path = _find_graph_db(repo_root or os.path.dirname(os.path.abspath(file_path)))
    except FileNotFoundError:
        return []
    rr = str(db_path.parent.parent)
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        conn.execute("PRAGMA busy_timeout=1000")
        gp = _graph_file_path(conn, file_path, rr)
        if not gp or os.path.basename(gp) != os.path.basename(file_path):
            return []
        row = conn.execute("SELECT MAX(updated_at) FROM nodes WHERE file_path = ?", (gp,)).fetchone()
        try:
            if row and row[0] is not None and os.stat(gp).st_mtime > float(row[0]) + 1:
                return []  # stale: edges may no longer hold
        except (OSError, TypeError, ValueError):
            pass
        kinds = ",".join("?" * len(_NEIGHBOUR_EDGE_KINDS))
        counts = {}
        for (tq,) in conn.execute(
                f"SELECT target_qualified FROM edges WHERE file_path = ? AND kind IN ({kinds}) "
                "AND target_qualified LIKE '/%'", (gp, *_NEIGHBOUR_EDGE_KINDS)):
            f = tq.split("::", 1)[0]
            counts[f] = counts.get(f, 0) + 1
        for (src_file,) in conn.execute(
                f"SELECT file_path FROM edges WHERE kind IN ({kinds}) "
                "AND (target_qualified = ? OR target_qualified LIKE ? || '::%')",
                (*_NEIGHBOUR_EDGE_KINDS, gp, gp)):
            counts[src_file] = counts.get(src_file, 0) + 1
    except sqlite3.Error:
        return []
    finally:
        conn.close()
    out = [f for f in counts
           if f != gp and not _is_test_path(f) and os.path.basename(f) not in GENERIC_BASENAMES]
    out.sort(key=lambda f: (-counts[f], f))
    return out[:limit]


def file_context_block(file_path, repo_root=None, max_symbols=12, risk_threshold=0.55):
    """Tier 2: structural context for one file's symbols, so the model can reason
    about it without reading it. Per-symbol signature + fan-in/out, plus a risk-tail
    callout for security-relevant / high-risk symbols. Pure SQL, no LLM. Returns
    None if no graph.db, the file isn't in the graph, or it has no symbols.
    """
    # Resolve the graph from the FILE's own location when no repo_root is given.
    # A common session runs with cwd at a parent dir (e.g. ~/Projects) while
    # editing a file in a subrepo; walking up from cwd would miss the subrepo's
    # already-built graph, so start the search from the file's directory instead.
    if repo_root:
        search_start = repo_root
    else:
        _fp = Path(file_path)
        if not _fp.is_absolute():
            _fp = Path.cwd() / _fp
        search_start = str(_fp.parent)
    try:
        db_path = _find_graph_db(search_start)
    except FileNotFoundError:
        return None
    rr = repo_root or str(db_path.parent.parent)
    conn = sqlite3.connect(str(db_path)); conn.execute("PRAGMA busy_timeout=3000")
    try:
        stored = _graph_file_path(conn, file_path, rr)
        if not stored:
            return None
        nodes = conn.execute(
            "SELECT qualified_name, name, kind, line_start, line_end, params, return_type "
            "FROM nodes WHERE file_path = ? AND kind IN ('Function','Class','method','Variable','Type') "
            "AND is_test=0 ORDER BY line_start", (stored,)
        ).fetchall()
        if not nodes:
            return None

        # Per-symbol fan-in/out (CALLS) in one pass each.
        def _count(col, qn):
            return conn.execute(
                f"SELECT COUNT(*) FROM edges WHERE {col} = ? AND kind='CALLS'", (qn,)
            ).fetchone()[0]

        # Risk tail — security_relevant or high risk_score.
        risk_by_qn = {}
        try:
            for qn, rs, sec, cov in conn.execute(
                "SELECT qualified_name, risk_score, security_relevant, test_coverage FROM risk_index"
            ).fetchall():
                risk_by_qn[qn] = (rs or 0.0, sec or 0, cov or "")
        except sqlite3.OperationalError:
            pass

        try:
            rel = os.path.relpath(stored, os.path.realpath(rr))
        except ValueError:
            rel = os.path.basename(stored)

        highlights, lines = [], []
        for qn, name, kind, ls, le, params, ret in nodes[:max_symbols]:
            params = " ".join((params or "").split())  # collapse multi-line signatures
            sig = f"{name}{params}" if params else name
            if ret:
                sig += f" -> {ret}"
            cin, cout = _count("target_qualified", qn), _count("source_qualified", qn)
            fan = f"callers:{cin}" + (f" callees:{cout}" if cout else "")
            # Emit the file:line RANGE (start-end) per symbol so the agent can Read
            # exactly the symbol's span instead of over-selecting, and jump to it
            # directly — no follow-up `cairn-graph --location` tool call + turn.
            if ls and le and le > ls:
                loc = f"{rel}:{ls}-{le}"
            elif ls:
                loc = f"{rel}:{ls}"
            else:
                loc = rel
            lines.append(f"  {sig}  {loc}  [{fan}]")
            rs, sec, cov = risk_by_qn.get(qn, (0.0, 0, ""))
            if sec or rs >= risk_threshold:
                flags = []
                if sec:
                    flags.append("security-relevant")
                if rs >= risk_threshold:
                    flags.append(f"risk {rs:.2f}")
                if cov == "untested":
                    flags.append("untested")
                highlights.append(f"  ⚠ {name} {loc} ({', '.join(flags)})")

        head = f"{rel} — {len(nodes)} symbol(s)"
        if len(nodes) > max_symbols:
            head += f" (showing {max_symbols})"
        out = [head]
        if highlights:
            out.append("High-risk:")
            out.extend(highlights)
        out.extend(lines)
        return "\n".join(out)
    finally:
        conn.close()


def main():
    """CLI entry point."""
    argv = sys.argv[1:]
    if "--workspace" in argv:
        # Cross-repo queries against a review's linked workspace (cairn.workspace).
        i = argv.index("--workspace")
        if i + 1 >= len(argv):
            print(USAGE.strip())
            sys.exit(1)
        db, rest = argv[i + 1], argv[:i] + argv[i + 2:]
        from cairn import workspace
        cmd = {"--callers": "callers", "--uses": "uses", "--summary": "summary",
               "--impact": "impact"}.get(rest[0] if rest else "--summary")
        if not cmd:
            print(USAGE.strip())
            sys.exit(1)
        sys.exit(workspace.main([cmd, db] + rest[1:]))
    repo = None
    if "--repo" in argv:
        i = argv.index("--repo")
        if i + 1 >= len(argv):
            print(USAGE.strip())
            sys.exit(1)
        repo = argv[i + 1]
        del argv[i:i + 2]
    if not argv:
        print(USAGE.strip())
        sys.exit(1)

    cmd = argv[0]
    symbol = " ".join(argv[1:]) if len(argv) > 1 else None

    try:
        if cmd == "--location" and symbol:
            print(location(symbol, repo))
        elif cmd == "--callers" and symbol:
            print(callers(symbol, repo))
        elif cmd == "--callees" and symbol:
            print(callees(symbol, repo))
        elif cmd == "--tests" and symbol:
            print(tests(symbol, repo))
        elif cmd == "--summary":
            print(summary(repo))
        elif cmd == "--knowledge" and symbol:
            if _isolated():
                print("--knowledge is disabled under CAIRN_ISOLATED=1 (independent verification): judge from the code")
                sys.exit(2)
            print(knowledge(symbol, repo))
        elif cmd == "--context-pack" and symbol:
            print(context_pack(symbol, repo))
        elif cmd == "--impact" and symbol:
            print(impact(symbol, repo))
        elif cmd == "--interfaces":
            print(interfaces(symbol, repo))
        elif cmd == "--orientation":
            block = orientation_block(repo)
            print(block if block else "No graph.db found — run: code-review-graph build")
        elif cmd == "--file-context" and symbol:
            block = file_context_block(symbol, repo)
            print(block if block else f"No graph data for file: {symbol}")
        else:
            print(USAGE.strip())
            sys.exit(1)
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    _venv_python = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".venv", "bin", "python3")
    if os.path.exists(_venv_python) and sys.prefix == sys.base_prefix:
        os.execv(_venv_python, [_venv_python] + sys.argv)
    main()
