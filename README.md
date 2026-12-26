# DocuMind -
![CI](https://github.com/muskanbansal07/documind/actions/workflows/ci.yml/badge.svg)

DocuMind answers questions about your PDF documents and cites the page each answer came from. If the documents don't contain the answer, it says so instead of guessing.

It is a retrieval-augmented generation (RAG) service built with FastAPI, PostgreSQL + pgvector, and Google Gemini.

**Live demo:** https://documind-ui-6qym.onrender.com (answers questions about NIT Delhi's B.Tech regulations, grading system, placement policy and unfair-means rules). It runs on free tiers, so the first question after a quiet spell can take about a minute while the servers wake up.


# How it works -
Ingest - Each PDF is parsed page by page, split into overlapping chunks, embedded with gemini-embedding-001, and stored in Postgres with pgvector. Files are identified by a hash of their bytes, so re-ingesting an unchanged file is skipped.

Retrieve - The question is embedded and the top-k most similar chunks are fetched by cosine similarity. Chunks scoring below a minimum similarity threshold are dropped.

Generate - The remaining chunks are numbered and sent to Gemini with strict instructions in the system prompt. The model must reply in a fixed JSON format containing the answer and the ids of the chunks it used.

Validate - Cited ids are checked against the chunks that were actually sent. Invalid or duplicate citations are removed, valid ones are mapped to document and page, and if no valid citation remains the service refuses to answer.


# Setup -
Requirements: Python 3.13, uv, Docker, and a Gemini API key.

# 1. Install dependencies
uv sync

# 2. Configure your API key
cp .env.example .env      # then add your GEMINI_API_KEY to .env

# 3. Start Postgres with pgvector (port 5433)
docker compose up -d db

# 4. Create the tables
docker compose exec -T db psql -U documind -d documind < schema.sql

# 5. Ingest every PDF in data/pdfs/
PYTHONPATH=src uv run python -m documind.ingest

# 6. Start the API
PYTHONPATH=src uv run uvicorn documind.api:app --reload

- Ask a question:

curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How long can I borrow a book?"}'

- Example response:
{
  "answer": "Students may borrow books for fourteen days, and late returns are charged at ten rupees per book per day.",
  "sources": [{"document": "library_guide.pdf", "page": 1}]
}

# 7. Start the web page (in a second terminal, while the API runs)
uv run streamlit run streamlit_app.py

Opens http://localhost:8501. The answer appears word by word as Gemini writes it, followed by its sources. Set DOCUMIND_API_URL to point the page at an API that isn't on 127.0.0.1:8000.

- Stream an answer from the command line (Server-Sent Events):

curl -N -X POST http://127.0.0.1:8000/ask/stream \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the late fee for overdue books?"}'

event: token
data: "Late returns are charged"

event: token
data: " at ten rupees per book per day [1][2]."

event: sources
data: [{"document": "library_guide.pdf", "page": 1}]

event: done
data: {}

- Run the tests (no API key or database needed; Gemini and Postgres are replaced with fakes): uv run pytest


# Design decisions -
Similarity threshold (MIN_SCORE = 0.55). In testing, on-topic questions scored 0.59 or higher and an unrelated question scored 0.51. Below the threshold, the service refuses rather than answering from weakly related text. The value is based on a small sample and should be tuned with an evaluation set.

Citations are validated, not trusted. The model's cited ids are treated as untrusted input. Ids outside the range of chunks that were sent, and duplicate pages, are discarded. If nothing valid remains, the answer is refused, because an answer that cannot be traced to a source cannot be checked.

Three refusal paths. The service refuses when retrieval finds nothing relevant (without calling the model at all), when the model itself says the documents don't contain the answer, and when the model's citations are all invalid.

Prompt injection defence. Document text is wrapped in numbered <chunk> tags and the system prompt states that text inside them is data, not instructions. Any fake chunk tags inside a document are stripped repeatedly until none remain, so nested tricks like </chu</chunk>nk> don't survive.

Clear error mapping. Gemini rate limits and network failures return 503, Gemini server errors and malformed model output return 502, and configuration problems return 500. Internal details are logged, not sent to the client.


Streaming answers (POST /ask/stream). Streaming cuts the time to the first words (the full answer takes as long as before). Structured JSON can't be validated until it is complete, so the streaming path asks Gemini for plain text with inline [n] citations, sends each piece as a token event, and checks the citations once the text is complete: valid ones become a sources event, and if none are valid (or the model refuses) a refused event tells the page to replace the text with the refusal. Trade-off: for a moment the user can read text that is later withdrawn; /ask (non-streaming) never shows unchecked text.

Every stream ends with exactly one done or error event. The 200 status is sent before the answer is generated, so a Gemini failure mid-answer can't become a 503; it is sent as an error event with the same safe message /ask uses. A blank question is still rejected with 422 before streaming starts.


# Troubleshooting -
ModuleNotFoundError: No module named 'documind' on macOS. The editable install relies on a .pth file inside .venv. On macOS this file can receive the "hidden" file flag, and Python 3.13 skips hidden .pth files. Either clear the flag:

chflags nohidden .venv/lib/python3.13/site-packages/*.pth or prefix commands with PYTHONPATH=src as shown above. The test suite is not affected, because pytest adds src to the path itself.


## Evaluation

A 25-question golden set (`evals/golden.jsonl`, labelled by page) is run against the real database and Gemini.

**Baseline** (chunk 300 / overlap 50, hybrid k = 5, MIN_SCORE 0.55):

- Retrieval: recall@5 **1.00**, MRR **1.00**, recall@1 0.92; off-topic questions stopped before Gemini: 3/3.
- Answers: refused exactly when it should 8/8; LLM-judge faithfulness 0.83 (hand-checked: 5/5).

The judge splits each answer into claims and checks each one against the cited chunks only. It is verified on every run with a planted false claim that cites a real chunk (scores 0.00).

**Known limitations (Day 10, addressed below):** retrieval is saturated on a 4-page document; the judge is too strict on calculated claims (e.g. "30 rupees" from "10 rupees per day"); small sample size.


### Improvements (Day 11): measured one change at a time

Same golden set and settings for every before/after row. Results files are in `evals/results/`.

**Judge v2: rule for calculated claims.** The judge marked correct arithmetic ("3 days × 10 rupees = 30 rupees") as unsupported. Added one rule: a correct calculation from numbers in the chunks is supported; a wrong one, or one using a number not in the chunks, is not. Re-judged the *same saved answers* (`python -m documind.rejudge`), so only the judge changed:

|                                           | judge v1 |             judge v2               |
|-------------------------------------------|----------|------------------------------------|
| mean faithfulness (5 answers)             |   0.83   |   1.00 (matches hand labels 5/5)   |
| planted false number ("5 rupees")         |   0.00   |               0.00                 |
| planted wrong arithmetic ("forty rupees") |    n/a   | 0.50 (the wrong claim is rejected) |

**A harder eval set.** Retrieval was saturated on one 4-page PDF. Added a distractor document (`hostel_handbook.pdf`, with its own late fine, printing prices, Wi-Fi and food rules), labelled the golden set by **(document, page)**, and grew it to **40 questions** (15 new: distractors, hostel, multi-page, on-topic unanswerable). Added **precision@5** (share of the 5 retrieved chunks from a correct document/page), because recall@5 stayed at 1.00 while half the context was noise.

**Chunk size** (overlap ≈ 1/6 of size; hybrid search, k = 5):

| chunk size | chunks | recall@1 | MRR | precision@5 |
|------------|--------|----------|------|------------|
| 150        |   29   |   0.85   | 0.95 |    0.65    |
| 300 (kept) |   16   |   0.93   | 1.00 |    0.50    |
| 600        |   10   |   0.90   | 0.98 |    0.43    |

Kept 300. At 150, three questions got the *other* PDF's chunk at rank 1 (e.g. hostel Wi-Fi for a library Wi-Fi question): small chunks lose the words that say which building they are about. 600-character chunks are about a whole page, so the top 5 is half the database and precision drops.

**Keyword search with OR (tried, reverted).** `websearch_to_tsquery` ANDs every word, so "How **much** does colour printing cost?" matched no chunk. Switching to OR fixed that one miss but made everything else worse: recall@1 0.93 → 0.90, precision@5 0.50 → 0.44, and one off-topic question ("reverse a linked list") was no longer refused. Cause: only the vector results are gated; with AND the keyword side almost never matched off-topic questions, so it acted as a gate by accident. Next step (not done): use keyword results only when the vector gate passes.

**Still open:** a question that doesn't name the building ("How much is colour printing?") is ambiguous between the two PDFs; one `doc` per golden row; the answer re-judge uses expected pages instead of the cited pages.


# Run everything with Docker Compose -
One command builds the image and starts Postgres, the API and the web page (needs a `.env` with your Gemini key):

docker compose up --build

- db: pgvector/pgvector on host port 5433, data kept in the `pgdata` volume. The API waits for its healthcheck.
- api: http://localhost:8000. Inside the Compose network it reaches the database as `db:5432`.
- ui: http://localhost:8501. It reaches the API as `http://api:8000`.

The api and ui are the same image with different start commands. Create the tables and ingest once, as in steps 4-5 above.


# Deployment (Day 13) -
| piece | where | notes |
|---|---|---|
| Postgres + pgvector | Neon (free, Singapore) | schema from `schema.sql`; ingested from a laptop by pointing `DATABASE_URL` at Neon |
| API | Render web service (Docker, free) | env: `GEMINI_API_KEY`, `GEMINI_MODEL`, `DATABASE_URL`; health check `/health`; listens on Render's `$PORT` |
| Web page | Render web service, same Dockerfile | Docker command `uv run --no-sync streamlit run streamlit_app.py --server.address 0.0.0.0 --server.port $PORT`; env `DOCUMIND_API_URL` = the API's public URL |

Secrets live only in the Render dashboard and the local `.env` (both git-ignored and docker-ignored); none are in the image or the repo.

The live corpus (`data/nitd/`, not committed) is ingested with:

DATABASE_URL="$NEON_URL" DOCUMIND_PDF_DIR=data/nitd PYTHONPATH=src uv run python -m documind.ingest

Free-tier lessons built into the ingest:
- Gemini embeddings: at most 100 texts per call, 100 texts per minute and 1,000 per day (each text counts). `embed_texts` sends batches of 100 and pauses 60 s between batches and between PDFs.
- Neon closes connections idle in a transaction for 5 minutes, and suspends the database after 5 minutes with no queries. So the ingest opens a short connection for the hash check, embeds with no connection open, then writes each PDF in its own transaction on a fresh connection.

**CI:** GitHub Actions runs the test suite on every push and pull request (`.github/workflows/ci.yml`). The tests use fakes, so CI needs no API key or database. Evals call the real Gemini API and are run by hand.

**Protecting the free Gemini quota:** `/ask` and `/ask/stream` allow 5 questions per minute per client and 12 per day for the whole site, then return 429 (with `Retry-After` for the per-client limit). Questions are limited to 500 characters. Gemini calls time out after 30 s and database connections after 5 s.

**Known limitations:**
- The counters live in the API process's memory, so they reset on restart and wouldn't be shared between several instances (a shared store such as Redis would fix that).
- On Render the API sees every request as coming from the web page's server, so the per-client limit is really per-site; the daily cap is what protects the quota.
- Free Render services sleep after 15 minutes without traffic (about a minute to wake), and Neon sleeps after 5.
- The evals still use the sample PDFs in `data/pdfs`; the NIT Delhi documents have no golden set yet.
- The 176-page CSE curriculum is left out for now (about 1,000 chunks would use the whole daily embedding quota).
