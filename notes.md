## ector vs hybrid (library_guide.pdf, MIN_SCORE 0.55, RRF k=60)

| Question | Vector top (cosine) | Keyword match? | Hybrid effect |
|---|---|---|---|
| What is CampusNet? | Wi-Fi chunk 0.676 (next 0.591) | yes | same order, margin doubled (0.033 vs 0.016) |
| thesis copies | borrowing chunk 0.613 (next 0.599) | yes | confirms a shaky vector pick |
| Can I take books home? | ID/borrowing chunk 0.671 | no | synonyms: only vector can help |
| How much does colour printing cost? | printing chunk 0.671 | no | 'much' is not a stop word, AND query fails |
| What is the capital of France? | none (all < 0.55) | no | both empty, refused with 0 answer calls |

Findings:
- On a 1-document corpus vector search already ranks well; hybrid mainly widens the margin when both agree.
- Every chunk scored >= 0.55 for on-topic questions, so the cosine gate only filters off-topic ones.
- websearch_to_tsquery uses AND: one extra word ("much") kills the match. Day 11: try OR + ranking, and re-check the gate.
- Real gains need a bigger corpus and an eval set to measure recall@k, not 5 hand-picked questions.


Test vs eval: tests check my code logic with fakes (pass/fail, every commit, free). Evals check quality with the real model and DB (a score, run when quality-related settings change, costs API calls).

Measure retrieval and generation separately. A wrong answer doesn't say which half failed: if the right page wasn't retrieved, prompt changes can't help; if it was, retrieval changes can't help.

Golden set labels use pages, not chunk ids. Chunk ids change on every re-ingest, so chunk-id labels would break the moment I change chunk size.

recall@k = expected pages found in the top k ÷ expected pages (repeats count once). MRR = average of 1 / rank of the first correct page. Unanswerable questions are skipped (0 ÷ 0) and measured separately as gate stop rate per category.

Baseline: recall@5 1.00, MRR 1.00, recall@1 0.92 (only the multi-page questions lose points). Retrieval is saturated on a 4-page PDF (ceiling effect), so Day 11 changes need more documents or harder questions to show up here.

Faithful vs correct: faithful = every claim supported by the cited chunks. A true fact from the model's memory is still unfaithful for DocuMind.

Why a judge: validate_citations only checks that a cited id exists. It can't see a real id attached to a false claim. The judge reads the answer and the chunk text.

Judge design: yes/no per claim (not a 1-10 score), claims only in the schema, and my code computes the score, temperature 0, inputs neutralized. Checked live on a planted lie: 0.00.

Checking the judge found a judge bug: it marked correct arithmetic (30 rupees, 120 rupees) as unsupported. Judge said 0.83; my hand labels say 5/5. Fix on Day 11: a rule for derived claims.

Eval runner robustness: a Gemini 503 (server overload) crashed the first run. Retry server errors per question so one flaky call doesn't throw away the run.
Known gaps: _neutralize strips only chunk tags (a fake </answer> would survive); the judge gets all chunks from the cited pages.