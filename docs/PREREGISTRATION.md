# Pre-registration

Written on 2026-12-05, before any system was built or run. It fixes the data, the metrics and
the rules for deciding between configurations, so that results cannot steer the choice of how
they are judged. Changes after this date go in the Amendments section, with the date and the
reason. Earlier text is never edited.

## 1. Data

| Set | Size | Use |
|---|---|---|
| FinanceBench dev | 50 questions | All tuning and every development decision |
| FinanceBench test | 100 questions | Run only in M7, twice per final configuration. The code refuses to run it without an explicit flag. |
| XBRL numeric set | ~200 template questions, answers computed by code | The agent's structured-data tool (M4) |
| Unanswerable set | ~30 hand-verified questions | Abstention. Split 10 dev / 20 test with the same seed. |
| Human labels | 50 answers to dev questions | Judge calibration (M5) |

- **Source:** FinanceBench open-source sample, pinned to commit `cc39aeb4af` (full hash in the download manifest).
- **Split:** stratified by question type, seed `20261205`, frozen in `eval/datasets/splits.json`. Dev has 17 domain-relevant, 17 metrics-generated and 16 novel-generated questions.
- **Corpus:** all 368 FinanceBench PDFs in one shared index.

## 2. Metrics

**Headline metric:** answer correctness on the test set, with a bootstrap 95% CI, overall and by question type.
- **Numeric gold answers** (52 of 150) are scored by code: correct if a number in the answer is within ±1% of gold.
- **Text gold answers** are graded by the judge chosen in M5, against the gold answer.
- **An abstention counts as incorrect** on an answerable question.

**Retrieval metrics:**
- recall@5 (primary), recall@10, MRR and nDCG@10, against FinanceBench's gold evidence text;
- a chunk is relevant if it comes from the evidence's document and fuzzy-matches the evidence text;
- the match threshold is tuned once on dev in M1, then frozen.

**Grounding** (one judge call per answer; the judge does not see the gold answer):
- RAG triad: context relevance, groundedness and answer relevance, each scored 0–3;
- citation precision.

**Abstention:**
- precision and recall on the unanswerable set;
- the wrong-refusal rate on answerable questions.

**Operational:** p50 and p95 latency, tokens per query, and cost per query at list price, with and without the cache.

**Judge reliability** (each against the 50 human labels):
- Cohen's kappa;
- flip rate (the same 50 answers judged twice);
- parse-failure rate;
- leniency: how often the judge passes answers the human failed.

## 3. Decision rules

**Comparisons.** Every comparison is made on dev, paired by question, using a paired bootstrap with 10,000 resamples on per-question scores.

**Retrieval ladder.** Each rung is adopted only if dev recall@5 improves and the paired 95% CI of the difference excludes zero. Otherwise the simpler or cheaper option is kept:
1. naive baseline;
2. \+ Docling tables;
3. \+ section chunks and metadata filters;
4. \+ hybrid BM25 with reciprocal rank fusion;
5. \+ reranker.

**Reranker.**
- Among `bge-reranker-base`, MiniLM-L-12 and no reranker, the candidate is the one with the highest dev recall@5.
- It replaces "no reranker" only if the rung-5 rule is met.
- If two rerankers are within 0.01 recall@5 of each other, the one with lower p95 latency wins.

**Generator reasoning effort.** Medium reasoning effort replaces low only if dev correctness improves with a paired CI that excludes zero.

**Abstention threshold.**
- The reranker-score threshold is chosen on dev, using the 50 dev questions plus the 10 dev unanswerable questions.
- It maximises (correct answers + correct abstentions) / total.
- Ties go to the lower threshold, which abstains less.

**Judge selection.**
- The judge is the candidate with the highest Cohen's kappa against the human labels.
- Candidates within 0.05 kappa of each other are decided by lower flip rate.
- If no candidate reaches kappa ≥ 0.6, text-answer correctness is reported only for the human-labelled sample, and this is stated as a limitation.

**Test set.**
- Each final configuration is run twice. Both runs are reported, along with the spread between them.
- Nothing is changed after seeing test results.
- A bug fix found after a test run is reported, together with the results from before the fix.

## 4. Known limitations, stated in advance

- **Small dev set.** With 50 questions, only large differences will have CIs that exclude zero. Small real improvements may be rejected, and that will be reported as such.
- **Lenient numeric scoring.** An answer containing many numbers can match gold by chance.
- **Approximate relevance.** Fuzzy-matched relevance is a proxy. The threshold is checked by hand on borderline matches.
- **Preview models.** Free-tier and preview models can change over time. The reported model version is logged with every response.

## Amendments

None yet.
