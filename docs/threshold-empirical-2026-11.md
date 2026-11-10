# Embedding model evaluation

State as of 11 November 2026.

## Question

The embedder is `all-MiniLM-L6-v2` (384 dimensions, no query instruction). We
tested whether a current small model with separate query encoding retrieves
better memories, as the basis for deciding whether a migration is worth
specifying.

Recommendation: no-go for a migration now. Re-test `snowflake-arctic-embed-s`
with a larger judged sample and a primary metric fixed in advance (see
Next step).

## Candidates

Both candidates keep 384 dimensions, so `memories_vec` would not need
rebuilding. Both use the query instruction "Represent this sentence for
searching relevant passages: ", and documents take no prefix.

| Model | Parameters | Licence | Published MTEB retrieval score |
|---|---|---|---|
| [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) | 33M | MIT | 51.68 |
| [Snowflake/snowflake-arctic-embed-s](https://huggingface.co/Snowflake/snowflake-arctic-embed-s) | 33M | Apache-2.0 | 51.98 |

## Method

`cairn/eval_embedders.py` copies the evaluation snapshot of `cairn.db` (taken
11 November 2026) and re-embeds every memory's content, topic and question
vectors with each candidate. Content is embedded in the storage format
(`project type topic content`). Question keywords take the query instruction.

`cairn/eval_retrieval.py` then runs 653 graded turns in rank mode:
`find_similar` alone, no reranker, every similarity threshold disabled, up to
21 candidates cut to seven after removing memories from the same session or
created after the turn. Rank mode is needed because each model has its own
cosine scale, so the production thresholds would favour the incumbent.

Labels and intervals are as in `docs/eval-question-supplement-2026-11.md`.
Opus judged every candidate any of the three configurations returned on the
100 judged turns (1,299 pairs, 1,038 of them new).

## Results

### Judged stratum (100 turns)

| Metric | Incumbent | bge-small | arctic-s |
|---|---|---|---|
| Precision, grade 2 or above | 0.347 | 0.344 | 0.335 |
| Turns with a grade-3 result | 0.41 | 0.41 | 0.43 |
| Grade 2 or above per turn | 2.00 | 2.19 | 1.98 |

Differences against the incumbent, with intervals:

| Metric | bge-small | arctic-s |
|---|---|---|
| Precision | -0.005 (-0.062 to +0.051) | -0.013 (-0.061 to +0.035) |
| Turns with a grade-3 result | 0.00 (-0.09 to +0.09) | +0.02 (-0.06 to +0.10) |
| Grade 2 or above per turn | +0.19 (-0.18 to +0.54) | -0.02 (-0.33 to +0.28) |

No interval excludes zero, so the go condition is not met.

### Agent stratum (all 653 turns)

Agent grades exist only for memories the incumbent delivered live. Any
recall-style comparison on them favours the incumbent, which is why both
candidates return fewer agent grade-3 memories (bge -0.094, arctic -0.085,
both intervals below zero).

The comparison within that set is not biased in the same way, because grade-3
and grade-0 memories were both selected by the incumbent. The incumbent
returns them at almost the same rate. Both candidates prefer the grade-3 ones.
Over 377 turns with a grade-0 or grade-3 label:

| Model | Grade-3 rate minus grade-0 rate | Minus incumbent (interval) |
|---|---|---|
| Incumbent | 0.051 | - |
| bge-small | 0.148 | +0.097 (+0.008 to +0.186) |
| arctic-s | 0.194 | +0.143 (+0.057 to +0.232) |

This metric was chosen after the results were seen. It is evidence for a
re-test, not grounds for a migration.

### Cost

Measured on the RTX 4070 laptop GPU while other evaluation jobs shared it, so
latency is an upper bound:

| Model | Query embed p50 | p95 | Peak GPU memory |
|---|---|---|---|
| Incumbent | 3.5 ms | 12.9 ms | 100 MB |
| bge-small | 6.8 ms | 22.9 ms | 145 MB |
| arctic-s | 9.5 ms | 22.1 ms | 144 MB |

Re-embedding the corpus took about two minutes per model. Both candidates fit
within the hook latency budget.

## Next step

Re-test `snowflake-arctic-embed-s` against the incumbent with:

- the grade-3 minus grade-0 discrimination as the primary metric, fixed before
  the run;
- about 300 judged turns, which would narrow the precision interval to roughly
  plus or minus 3 points;
- the judge given the context window, not only the current prompt
  (`--context` on the `agreement` and `judge` commands, which must pass its
  own agreement gate first).

The second candidate adds judging cost without a reason to expect a different
result, so the re-test needs only one.

If that run is positive, a migration needs its own specification covering: a
second vector table with dual reads during transition; stamping
`embedding_model_version` (30,879 rows had none until 11 November 2026);
re-embedding topic and question vectors; and recalibrating every cosine
threshold (`L1_SIM_THRESHOLD`, `L1_5_SIM_THRESHOLD`, `L1_5_TOPIC_STICKY_SIM`,
the 0.85 write dedup, `CONSOLIDATION_SIMILARITY_THRESHOLD`,
`CONTRADICTION_SIMILARITY_THRESHOLD` and the 0.40 calibration floor).

## Reproduce

```
.venv/bin/python -m cairn.eval_embedders embed --model BAAI/bge-small-en-v1.5
.venv/bin/python -m cairn.eval_embedders embed --model Snowflake/snowflake-arctic-embed-s
.venv/bin/python -m cairn.eval_retrieval run --config rank-incumbent
.venv/bin/python -m cairn.eval_retrieval run --config rank-bge-small
.venv/bin/python -m cairn.eval_retrieval run --config rank-arctic-s
.venv/bin/python -m cairn.eval_retrieval judge --configs rank-incumbent,rank-bge-small,rank-arctic-s --model opus --batch-size 25
.venv/bin/python -m cairn.eval_retrieval report --configs rank-incumbent,rank-bge-small,rank-arctic-s --model opus
.venv/bin/python -m cairn.eval_embedders latency --model <model>
```
