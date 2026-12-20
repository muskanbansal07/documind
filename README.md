# DocuMind -
DocuMind answers questions about your PDF documents and cites the page each answer came from. If the documents don't contain the answer, it says so instead of guessing.

It is a retrieval-augmented generation (RAG) service built with FastAPI, PostgreSQL + pgvector, and Google Gemini.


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
docker compose up -d

# 4. Create the tables
docker compose exec -T db psql -U documind -d documind < schema.sql

# 5. Ingest a PDF
PYTHONPATH=src uv run python -m documind.ingest data/pdfs/library_guide.pdf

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

- Run the tests (no API key or database needed; Gemini and Postgres are replaced with fakes): uv run pytest


# Design decisions -
Similarity threshold (MIN_SCORE = 0.55). In testing, on-topic questions scored 0.59 or higher and an unrelated question scored 0.51. Below the threshold, the service refuses rather than answering from weakly related text. The value is based on a small sample and should be tuned with an evaluation set.

Citations are validated, not trusted. The model's cited ids are treated as untrusted input. Ids outside the range of chunks that were sent, and duplicate pages, are discarded. If nothing valid remains, the answer is refused, because an answer that cannot be traced to a source cannot be checked.

Three refusal paths. The service refuses when retrieval finds nothing relevant (without calling the model at all), when the model itself says the documents don't contain the answer, and when the model's citations are all invalid.

Prompt injection defence. Document text is wrapped in numbered <chunk> tags and the system prompt states that text inside them is data, not instructions. Any fake chunk tags inside a document are stripped repeatedly until none remain, so nested tricks like </chu</chunk>nk> don't survive.

Clear error mapping. Gemini rate limits and network failures return 503, Gemini server errors and malformed model output return 502, and configuration problems return 500. Internal details are logged, not sent to the client.


# Troubleshooting -
ModuleNotFoundError: No module named 'documind' on macOS. The editable install relies on a .pth file inside .venv. On macOS this file can receive the "hidden" file flag, and Python 3.13 skips hidden .pth files. Either clear the flag:

chflags nohidden .venv/lib/python3.13/site-packages/*.pth or prefix commands with PYTHONPATH=src as shown above. The test suite is not affected, because pytest adds src to the path itself.


## Evaluation

A 25-question golden set (`evals/golden.jsonl`, labelled by page) is run against the real database and Gemini.

**Baseline** (chunk 300 / overlap 50, hybrid k = 5, MIN_SCORE 0.55):

- Retrieval: recall@5 **1.00**, MRR **1.00**, recall@1 0.92; off-topic questions stopped before Gemini: 3/3.
- Answers: refused exactly when it should 8/8; LLM-judge faithfulness 0.83 (hand-checked: 5/5).

The judge splits each answer into claims and checks each one against the cited chunks only. It is verified on every run with a planted false claim that cites a real chunk (scores 0.00).

**Known limitations:** retrieval is saturated on a 4-page document; the judge is too strict on calculated claims (e.g. "30 rupees" from "10 rupees per day"); small sample size.
