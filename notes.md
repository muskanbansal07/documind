## Vector vs hybrid (library_guide.pdf, MIN_SCORE 0.55, RRF k=60)

| Question | Vector top (cosine) | Keyword match? | Hybrid effect |
|-------------------------------------|---|---|---|
| What is CampusNet?                  | Wi-Fi chunk 0.676 (next 0.591)     | yes | same order, margin doubled (0.033 vs 0.016) |
| thesis copies                       | borrowing chunk 0.613 (next 0.599) | yes | confirms a shaky vector pick                |
| Can I take books home?              | ID/borrowing chunk 0.671           |  no | synonyms: only vector can help              |
| How much does colour printing cost? | printing chunk 0.671               |  no | 'much' is not a stop word, AND query fails  |
| What is the capital of France?      | none (all < 0.55)                  |  no | both empty, refused with 0 answer calls     |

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

## Day 11: Using evals to improve

- **Improvement loop:** start from failures, write a hypothesis, change one thing, same set + settings before and after, check regressions (not just the target), watch noise (1 question = 1/30 here), don't tune until the golden set is memorised.

- **Judge v2:** a rule for derived claims fixed q06/q16 (0.83 → 1.00) without letting lies through. Tested both directions: planted false number still 0.00, planted wrong arithmetic rejected. Re-judged saved answers so only the ruler changed.

- **Changing the ruler:** a judge change is not a DocuMind improvement. Report it separately and re-score the baseline with the new judge.
- **Ceiling effect:** recall@5 = 1.0 on a tiny corpus says nothing. Adding a distractor PDF still didn't move recall (questions named the building), but precision@5 showed half the context was wrong pages.

- **Labels by (document, page):** with two PDFs, "page 1" is ambiguous. A test with the wrong document's page 1 at rank 1 proved the old eval would have counted it as a hit.

- **Metrics on tuples:** recall_at_k / reciprocal_rank only use set/in/==, so they work unchanged on (doc, page) pairs. Type hints don't enforce anything at runtime.

- **precision@k counts repeats** and divides by how many were actually retrieved; recall dedupes.

- **Chunk size trade-off (real numbers):** 150 → precision up (0.65) but recall@1 down (0.85): small chunks lose "which building" context. 600 → precision 0.43. Kept 300.

- **Re-chunking needs a re-ingest:** the byte-hash skip ignores code/config changes. Used DELETE FROM documents (chunks cascade), then ingest.

- **OR keyword search was worse** and let an off-topic question through: the keyword list has no gate. Negative result kept in the README.

- **Process mistakes today:** overwrote a results file by re-using the previous command (check output paths); sent code without running it (lambda: return, len(generator), missing =).

## Day 12: Streaming + Streamlit page

- **Streaming = perceived latency, not total latency.** Time to first token drops (about 0.5 s), total time stays the same. Still one Gemini call.
- **SSE format:** `event:` line, `data:` line, then an empty line. One `\n` ends a line, `\n\n` ends an event; without the empty line the client never delivers anything (silent). Data is `json.dumps`-ed so newlines inside the answer can't break the format. Tested as a property: exactly one `\n\n`, at the end.
- **Generators are lazy.** The route returns `StreamingResponse(gen)` before `gen` runs, FastAPI sends 200, then loops the generator. So a blank question still gets 422 (Pydantic runs first), but everything inside the generator can only report problems as events.
- **Errors mid-stream become `error` events** (same safe messages as /ask), via an inner `events()` wrapper with `yield from answer_stream(...)`. Test: fake stream yields a token then raises 429 → status 200, events [token, error].
- **Streaming vs structured output:** half-built JSON can't be validated, so streaming uses plain text with inline `[n]` and checks at the end. Markers can be split across pieces (`"["` + `"2]"`), so the regex runs on the joined text. `[1, 3]` wouldn't match `\[(\d+)\]`, hence the "one id per bracket" rule.
- **One `refused` event** for all three refusals (gate, model refuses, invalid citations) so the page treats them the same.
- **Two chunks, one source:** `[1][2]` were different chunks from page 1 (chunks are 300 chars, overlap 50), so validate_citations deduped them into one source.
- **Client vs server:** Streamlit is a separate program; it reads the HTTP stream line by line (`httpx2.stream` + `iter_lines`) and yields each event at the empty line. `parse_events` is only for tests (it needs the whole body).
- **CORS** doesn't apply: Streamlit's Python calls the API, not browser JavaScript.
- **Process mistakes today:** `req = AskRequest` instead of `req: AskRequest` (no body validation), uncompiled regex string, `"{}"` string instead of `{}` dict, `append(a, b)` instead of `append((a, b))`, dict vs attribute access on JSON-loaded sources, copied `raise HTTPException` into the generator.

## Day 13: Docker, CI, deployment

- **Image vs container:** the image is the packed app (layers, read-only); a container is a running copy. Order Dockerfile lines from least to most often changed: dependencies layer first, then the code, so editing code doesn't reinstall packages.
- **Never bake secrets into an image:** `.env` is in `.dockerignore`; anyone with the image can read every layer. Secrets go in Render's dashboard / GitHub Secrets.
- **Compose:** services find each other by name (`db`, `api`); `localhost` inside a container means that container. Ports are `host:container`. Volumes keep data when containers are deleted. `depends_on: service_healthy` waits for the db healthcheck.
- **On Render there is no Compose network:** the ui calls the api by its public HTTPS URL. The app must listen on `0.0.0.0:$PORT`.
- **Exit codes:** 127 = command not found (Render wrapped our `sh -c "..."` again, so the whole quoted string became one program name), 137 = SIGKILL after 10 s (`sh -c` didn't pass the stop signal on; `exec` fixed it), 143 = stopped by SIGTERM (fine).
- **CI:** tests use fakes, so no key or db is needed. Evals are not in CI (real API, quota, scores rather than pass/fail).
- **Rate limits:** fixed window, injectable clock for tests. Per client = fairness, daily global cap = cost protection. Behind the ui every request has the ui server's IP.
- **Free tiers have shapes you only find by running:** Gemini embeddings count each text (100/min, 1,000/day); Neon kills idle-in-transaction connections after 5 min and suspends after 5 min idle. Fixes: batch + pause, no connection held across slow work, one transaction per PDF.
- **Process mistakes today:** a screenshot showed the Neon password (reset it); `append` instead of `extend`; local `BATCH_SIZE = 2` instead of monkeypatch; `assert x == 5, 3`; sleep put in the insert loop; typed `...` from an example literally.

