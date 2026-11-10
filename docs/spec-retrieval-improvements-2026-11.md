# Cairn retrieval improvements - specification

State as of 11 November 2026. Branch at time of writing: `reconcile/local-work`.

This specification covers one defect, an evaluation harness and three retrieval items. Each item is
self-contained and names the files it touches. Line numbers are correct for
commit `aa4d94e` and should be re-resolved with `cairn-graph --location SYMBOL`
before editing.

Read `docs/spec-remediation-2026-07.md` first. Its write-path gate applies here:
any item that writes to `cairn.db` must be attributable and retractable in bulk.
Each item below states how it meets that gate.

## Ground rules

- Work on a `feature/<name>` branch per item. Do not commit to `main`.
- Use `.venv/bin/python`. Open cairn databases with `pysqlite3` only.
- Every behaviour change sits behind a config flag in `cairn/config.py` that
  defaults to off, with an environment override.
- `cairn/config.py` has uncommitted changes written by `ab_selfmod`. Leave those
  hunks as they are and do not include them in item commits.
- Acceptance for every item includes `.venv/bin/python -m pytest tests/` passing.
- Stored timestamps are UTC. Compare with `datetime('now', ...)`.

## Order of work

| Order | Item | Type | Depends on |
|---|---|---|---|
| 1 | R0 Nightly supersession failure | Defect | - |
| 2 | R1 Offline retrieval evaluation | Tooling, read-only | - |
| 3 | R2 Measure the per-question supplement | Evaluation, read-side flag | R1 |
| 4 | R3 Neighbour-file memories from the code graph | Retrieval | - |
| 5 | R4 Embedding model evaluation | Evaluation only | R1 |

## R0 - Nightly supersession failure

### Current state

The nightly contradiction job (`cairn/consolidate.py --contradictions --execute`,
cron at 03:30) fails in phase 4. `execute_supersession`
(`cairn/consolidate.py:738`) writes `memories.superseded_by`, and the live
`memories` table has no such column. `logs/contradiction.log` holds 21
occurrences of `OperationalError: no such column: superseded_by`. The last run
classified 126 pairs as superseded and archived none.

### Cause

Commit `aed7c81` (20 September 2026) added the column to the migration loop at
`cairn/init_db.py:50` and the write at `consolidate.py:745`. The migration runs
only from `install.sh:105`, and `init_db.init` has not been run against the live
database since that commit. Run against a copy of the live database,
`init_db.init` completes, adds the column and creates
`idx_memories_superseded_by`.

The same class of failure affects any installation that pulls code without
re-running `install.sh`.

### Work

1. Run `.venv/bin/python cairn/init_db.py` against the live database with the
   daemon stopped, as `install.sh:101` describes.
2. Make the schema self-checking. Record the highest schema version the code
   expects as a constant in `cairn/init_db.py`. On daemon start, compare it with
   `MAX(version)` in `schema_version` and run `init_db.init` when the database
   is behind. The column loop at `init_db.py:50` has no version row, so give it
   one. Also run `init_db.init` when a `memories` column in the migration lists
   (`MEMORY_MIGRATION_COLUMNS`, `MEMORY_SYNC_COLUMNS`) is absent, because a
   column added without a version row passes the version comparison.
3. Add the same comparison to `query.py --check` as a failing check, not a
   warning.
4. Apply the stored verdicts. `_record_assessments` (`consolidate.py:419`)
   commits before the failing statement, and assessed pairs are skipped on
   later runs, so a failed phase 4 strands its verdicts. `pair_assessments` in
   `cairn.db` holds about 3,000 contradiction pairs with verdict `superseded`
   and 5,400 with verdict `executed`; `executed` is a Haiku verdict (older
   memory was a plan, newer confirms it was built), not an applied state.
   `consolidate.py --apply-stored-supersessions [--execute]` applies them with
   no LLM call. It skips a pair when either memory is no longer live or the
   older memory was edited after the verdict, keeps the newest superseding
   memory when one older memory has several, and appends
   `[applied-from-stored-verdict]` to `archived_reason`.
5. Archive policy, for the nightly job and the stored path alike. A sample of
   stored `executed` verdicts archived durable facts and reusable skills
   because a later memory used them, and archived Confluence chunks because
   another chunk of the same page existed. Phase 4 therefore archives
   `superseded` verdicts only, unless `CAIRN_CONTRADICTION_ARCHIVE_EXECUTED=1`,
   and never archives `reference` memories
   (`CONTRADICTION_ARCHIVE_SKIP_TYPES`). Verdicts are still recorded.
6. Add a test that builds a database through `init_db.init` and runs
   `execute_supersession` against it.

### Write-path gate

The migration adds a nullable column and an index. `init_db.init` also runs
its earlier steps, and the multi-node sync step fills the sync provenance
columns, `embedding_model_version` among them, on rows that lack a value. It
changes no memory content.
Supersession archives rows. Each archive carries `archived_reason` beginning
`superseded:` and the superseding id, and the stored-verdict path adds a fixed
marker, so each set is selectable and reversible by clearing `archived_reason`
and `superseded_by`.

### Acceptance

- `query.py --check` reports no missing indexes and a matching schema version.
- A manual run of the contradiction job with `--execute` completes phase 4.
- A daemon started against a database one version behind migrates it, covered
  by a test.
- No contradiction pair remains with verdict `superseded`, a live older memory
  and a live newer memory, other than those the archive policy excludes.
- Revert path for the stored-verdict archive:
  `UPDATE memories SET archived_reason = NULL, superseded_by = NULL WHERE
  archived_reason LIKE '%[applied-from-stored-verdict]%'`.

## R1 - Offline retrieval evaluation

### Purpose

R2 and R4 compare retrieval configurations. We need a repeatable measurement
on real prompts to judge them. The existing benchmarks
(`tests/test_retrieval_benchmark.py`, `tests/test_retrieval_quality_hard.py`)
use synthetic fixtures and do not measure the live corpus.

### Available labels

- `memory_deliveries` (ephemeral database) holds 1,036 agent-graded deliveries
  across 660 distinct turns. `context_text` is the query and `grade` is 0 to 3.
- `delivery_fit_pairs` (durable database) holds relative best and worst labels.
- `cairn/label_relevance.py` already samples query and memory pairs and has a
  judge step (`judge_batch`, line 126).

### Label policy

Labels exist only for memories the current retriever delivered. A configuration
that surfaces a memory never delivered before has no label for it, so the
harness must judge the unlabelled candidates each configuration returns.

Agent grades and judge grades stay separate:

- Agent grades are the reference set. Headline results are computed on them
  alone, as the reranker deploy gate is (`cairn/train_reranker.py`).
- Judge grades are tagged with their source and reported as a second stratum.
  They are never merged into the agent-graded set or written to
  `memory_deliveries`.
- Before any judge grade is used, judge 200 query and memory pairs that
  already carry an agent grade. The gate is agreement on clear items: of the
  items the agent graded 0 or 3, the share the judge places on the same side
  of grade 2. If that is below 80%, report agent-graded results only and list
  the judge stratum as unvalidated.
- Ordering agreement is reported beside the gate and does not decide it. It
  counts pairs of items from the same turn whose agent grades differ by two or
  more. Grades given for different turns are not comparable, and a random
  sample of 200 holds too few same-turn pairs to gate on.
- The judge gives an absolute grade from 0 to 3 through
  `label_relevance.judge_batch`, the judge the reranker labels already use. A
  relative question matching the `fit` labels needs a second judge prompt and
  is not built.
- The judge sees the current prompt by default. `--context` shows it the recent
  context window instead, and those verdicts form their own stratum
  (`<model>+ctx`) with their own agreement check.
- Judge whole turns. Select about 100 turns with six or more deliveries and
  label every candidate in each, instead of sampling pairs across many turns.

### Work

Add `cairn/eval_retrieval.py`:

1. Build a fixed query set from graded turns, split by query with a fixed seed
   as `train_reranker.split_by_query` does. Write it to
   `training_data/retrieval_eval/queries.jsonl`.
2. For a named configuration, run `find_similar` for each query against a
   read-only copy of `cairn.db` and record the top `L1_MAX_RESULTS` ids.
3. Pool the ids returned by all configurations under comparison. Send unlabelled
   candidates to the judge under the label policy above and cache verdicts by
   query hash and memory id.
4. Report, per configuration and per label stratum: the share of returned memories graded 2 or above,
   the share of queries with at least one grade-3 result, and a paired bootstrap
   interval for the difference against the baseline configuration.
5. Exclude memories created after the query's `delivered_at`, so a query is not
   answered by knowledge written later.

The harness never writes to `cairn.db` or `cairn-ephemeral.db`.

### Acceptance

- Two consecutive runs of the baseline configuration produce identical output.
- The report states the number of queries, the number of judged pairs and the
  number still unjudged.

## R2 - Measure the per-question supplement

### Current state

Per-question vectors for memories are in place. `memory_qf_embeddings` (schema
version 14, `cairn/init_db.py:604`) holds 21,452 vectors for 10,278 memories.
`cairn/relevance.py:148` writes them, `cairn/memory_qf_backfill.py` backfills
them, and both `find_similar` (`cairn/embeddings.py:917`) and the daemon vector
search (`cairn/daemon.py:181`) take the maximum of a memory's content, topic and
question similarities.

The supplement has no flag and its contribution has not been measured.

### Work

1. Add `MEMORY_QF_RETRIEVAL_ENABLED` to `cairn/config.py`, default on, with an
   environment override. Gate the read-side supplement in `embeddings.py` and
   `daemon.py` on it. The write side is not gated.
2. Record which similarity source won (content, topic or question) in
   `score_components` on each delivery.
3. Run R1 with the supplement on and off.
4. Report the difference on the full query set and on the subset of queries
   whose relevant memories carry question vectors.
5. Report coverage: the number of live memories with question-form keywords and
   no vectors.

### Write-path gate

Read-side only. The flag changes no stored data.

### Acceptance

- R1 output for both configurations, with intervals, is committed under
  `docs/`.
- Deliveries logged after the change carry the winning source.
- If the supplement shows a loss on the full set, the result is raised as a
  finding in `docs/spec-remediation-2026-07.md` and the flag stays on until
  that is decided.

## R3 - Neighbour-file memories from the code graph

### Purpose

When a file is read or edited, `find_memories_for_file`
(`hooks/pretool_hook.py:223`) serves memories whose `associated_files` contains
that path. A correction recorded against a function's caller or callee is not
served, though it often applies to the edit in hand.

The code graph already holds the relationships. In this repository
`.code-review-graph/graph.db` has 25,225 `CALLS` edges and 1,883 `IMPORTS_FROM`
edges. About 4,800 live memories have `associated_files`.

### Work

1. Add `neighbour_files(file_path, repo_root, limit)` to `cairn/graph.py`. It
   returns files joined to the given file by `CALLS` or `IMPORTS_FROM` edges in
   either direction, ordered by edge count, excluding the file itself and test
   files.
2. In `sections_for_file` (`hooks/pretool_hook.py:379`), after the file's own
   memories, look up memories for up to three neighbour files with these
   restrictions:
   - corrections only;
   - exact path match only, never basename;
   - same project;
   - at most two memories in total;
   - not already served this session (use the existing `seen` set).
3. Label each served entry with the neighbour file it came from.
4. Log deliveries with `layer = 'file-neighbour'` so engagement can be compared
   with the direct file layer.
5. Flag `GRAPH_NEIGHBOUR_MEMORIES_ENABLED`, default off. Fail open when the
   graph is absent or stale.

### Write-path gate

Read-side only. The delivery log row is ephemeral.

### Acceptance

- Unit tests for `neighbour_files` against a fixture graph, including the
  no-graph case.
- Added hook time under 20 ms at the 95th percentile.
- After 200 `file-neighbour` deliveries with the flag on, report the lexical
  engagement rate beside the direct file layer for the same period. Compare
  only rows with `engaged_method = 'lexical'`.

## R4 - Embedding model evaluation

### Purpose

The embedder is `all-MiniLM-L6-v2`, loaded at `cairn/embeddings.py:318`, with
384 dimensions fixed in the `memories_vec` table definition. This item decides
whether a replacement is worth a migration. It does not perform the migration.

### Work

1. Choose two or three candidates and record the source for each claim about
   them from the model card. Selection criteria:
   - separate query and document encoding (instruction prefix or paired
     encoders);
   - at least one candidate at 384 dimensions, which avoids rebuilding
     `memories_vec`;
   - fits beside the reranker on an 8 GB GPU that has about 3.4 GB in use;
   - loadable offline under `HF_HUB_OFFLINE`.
2. For each candidate, embed the live memories into a scratch database under
   the session scratch directory. Never write candidate vectors to `cairn.db`.
3. Run R1 for the incumbent and each candidate. The similarity thresholds were
   set for the incumbent, so compare by rank (top `L1_MAX_RESULTS`) with
   thresholds disabled, and report threshold-sensitive results separately.
4. Measure single-query embed latency on the daemon path and peak GPU memory.
5. Write the result to `docs/threshold-empirical-2026-11.md` with a go or no-go
   recommendation.

### Go condition

A candidate qualifies when the paired bootstrap interval for its gain over the
incumbent excludes zero and its query latency is within the hook budget.

### If the result is go

A migration needs its own specification. It must cover: a second vec table and
dual read during transition; stamping `embedding_model_version` (30,879 rows
have none); re-embedding topic and question vectors; and recalibrating every
cosine threshold. The thresholds are `L1_SIM_THRESHOLD` 0.30,
`L1_5_SIM_THRESHOLD` 0.55, `L1_5_TOPIC_STICKY_SIM` 0.80, write dedup 0.85,
`CONSOLIDATION_SIMILARITY_THRESHOLD` 0.85, `CONTRADICTION_SIMILARITY_THRESHOLD`
0.70 and the calibration floor 0.40.

### Acceptance

- The results document exists and states the query count, the judged-pair count
  and the interval for each candidate.
- `cairn.db` is byte-identical in schema before and after (compare
  `sqlite_master`).

## Results

State as of 11 November 2026.

| Item | Outcome | Evidence |
|---|---|---|
| R0 | Done. Live database at schema 17; 708 stranded `superseded` verdicts applied; `executed` verdicts held back by the archive policy | `cairn/consolidate.py --apply-stored-supersessions`, `tests/test_supersession_schema.py` |
| R1 | Done. Baseline runs are identical across repeats. Opus passes the judge gate (87.9% on clear items); Sonnet does not (77.6%). The judge grades absolutely and on the current prompt | `cairn/eval_retrieval.py` |
| R2 | Done. No measurable effect of the per-question supplement; flag stays on | `docs/eval-question-supplement-2026-11.md` |
| R3 | Built, flag off. Added hook time p50 6 ms, p95 14 ms. The engagement comparison needs 200 `file-neighbour` deliveries with `CAIRN_GRAPH_NEIGHBOUR_MEMORIES=1` | `tests/test_graph_neighbour_memories.py` |
| R4 | No-go for migration. Re-test `snowflake-arctic-embed-s` with a fixed primary metric and about 300 judged turns | `docs/threshold-empirical-2026-11.md` |

## Considered and not specified

| Proposal | Reason |
|---|---|
| Entailment model as a pre-filter for the contradiction scan | Already built and disabled. `NLI_CONTRADICTION_PREFILTER_ENABLED` is off because the contradiction score had no discriminative power for supersession (area under curve about 0.5 on 1,854 pairs) and dropped about 21% of real supersessions. See `cairn/config.py:697`. |
| Context prefixes on ingested reference chunks | Confluence chunks already begin with the ancestor and heading path, and carry the page title in `topic` and `keywords`. A written context sentence would add an LLM call per chunk for 14,541 chunks, and the ingest lives in another repository. Revisit only if R1 shows reference retrieval is the weak layer. |
| Approximate nearest-neighbour index or vector quantisation | The brute-force scan over 56,587 indexed rows costs tens of milliseconds. |
| A newer reranker architecture | The trained student is limited by label volume. See remediation stage 3.1. |
