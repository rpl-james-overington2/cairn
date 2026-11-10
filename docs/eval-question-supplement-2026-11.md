# Per-question similarity supplement - evaluation

State as of 11 November 2026.

## Question

Memories carry question-form keywords, and each is embedded separately in
`memory_qf_embeddings`. Retrieval scores a memory as the best of its content,
topic and question similarities. We measured whether the question vectors
change what retrieval returns for the better.

## Method

`cairn/eval_retrieval.py` replays 653 graded turns from `memory_deliveries`
through `hooks.retrieval.hybrid_search` with Layer 1 parameters, against a
snapshot of `cairn.db` taken on 11 November 2026. Memories created after a turn
and memories from the turn's own session are excluded. We compared two
configurations: `baseline`, with `MEMORY_QF_RETRIEVAL_ENABLED` on, and `no-qf`,
with it off.

Two label sets score the results:

- Agent grades, written by the session agent at the time (1,017 grades). They
  exist only for memories the live retriever delivered, so they can show a
  loss but not a gain.
- Judge grades from Opus, for every candidate either configuration returned
  on the 100 turns with the most deliveries. On 200 pairs that also carry an
  agent grade, the judge agreed with the agent on 87.9% of clear items (agent
  grade 0 or 3), against a gate of 80%. Sonnet reached 77.6% and was not used.
  The sample holds six same-turn pairs whose agent grades differ by two or
  more, which is too few to measure ordering: Opus ordered five and tied one.

Intervals are 95% paired bootstrap intervals over queries.

## Results

The supplement changes the returned set on 179 of 653 queries.

| Metric | Queries | Baseline | No-qf | No-qf minus baseline (interval) |
|---|---|---|---|---|
| Agent grade-3 memories returned | 173 | 0.241 | 0.244 | +0.003 (-0.017 to +0.023) |
| Agent grade-0 memories returned | 220 | 0.145 | 0.170 | +0.025 (0.000 to +0.052) |
| Judged precision, grade 2 or above | 94 | 0.445 | 0.443 | -0.003 (-0.019 to +0.014) |
| Judged turns with a grade-3 result | 100 | 0.39 | 0.38 | -0.010 (-0.040 to +0.020) |

On the 192 queries whose relevant memories carry question vectors (38 of them
judged), the differences are of the same size with wider intervals: grade-3
recall +0.006 (-0.036 to +0.048), judged precision +0.002 (-0.032 to +0.041).

## Coverage

Of 28,817 live memories, 6,677 have question-form keywords and 847 of those
have no question vectors. `cairn/memory_qf_backfill.py` embeds them. The
supplement cannot act on those 847, so the measured effect is for 87% coverage.

## Conclusion

The supplement has no measurable effect on retrieval quality at this sample
size. The one interval that reaches zero points against switching it off:
without it, slightly more memories the agent graded as noise are returned.
The flag stays on.

A difference of about four points in judged precision would be needed for an
interval of this width to exclude zero. Settling a smaller effect needs more
judged turns.

## Limits

- The judge gives absolute grades and sees the current prompt only, while the
  agent graded with the recent context in view. `--context` on the `agreement`
  and `judge` commands shows the judge the context window.
- Agent grade-3 recall is 0.24 even for the baseline. The replay uses Layer 1
  parameters (threshold 0.30, up to seven results) and today's corpus, while
  most graded deliveries came from Layer 1.5 (threshold 0.55, up to three
  results) against the corpus of their day. Absolute values are therefore not
  comparable with live delivery rates; the paired differences are.
- Archived memories are retrieved as they are today, not as they were at the
  time of each turn.

## Reproduce

```
.venv/bin/python -m cairn.eval_retrieval snapshot
.venv/bin/python -m cairn.eval_retrieval build
.venv/bin/python -m cairn.eval_retrieval run --config baseline
.venv/bin/python -m cairn.eval_retrieval run --config no-qf
.venv/bin/python -m cairn.eval_retrieval agreement --n 200 --model opus
.venv/bin/python -m cairn.eval_retrieval judge --configs baseline,no-qf --model opus --batch-size 25
.venv/bin/python -m cairn.eval_retrieval report --configs baseline,no-qf --model opus
```
