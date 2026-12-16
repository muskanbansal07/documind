"""FastAPI app exposing DocuMind's question answering over HTTP."""
from functools import lru_cache

from fastapi import FastAPI, Depends
from google import genai
from pydantic import BaseModel, Field, ConfigDict

from documind.answer import answer, Answer
from documind.config import load_config
from documind.db import get_connection

app = FastAPI(title="DocuMind")


class AskRequest(BaseModel):
    """Body of POST /ask: a non-blank question of at most 500 characters."""
    model_config = ConfigDict(str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=500)


@app.get("/health")
def health() -> dict:
    """Liveness check: returns ok if the server is up."""
    return {"status": "ok"}


@lru_cache
def get_settings():
    """Load (api_key, model) from the environment once and cache it."""
    return load_config()


@lru_cache
def get_client() -> genai.Client:
    """Return one shared Gemini client, created on first use."""
    api_key, _ = get_settings()
    return genai.Client(api_key=api_key)


def get_model() -> str:
    """Return the Gemini model name from settings."""
    _, model = get_settings()
    return model


def get_conn():
    """Open a database connection for one request and close it afterwards."""
    with get_connection() as conn:
        yield conn


@app.post("/ask", response_model=Answer)
def ask(
    req: AskRequest, 
    conn=Depends(get_conn), 
    client=Depends(get_client), 
    model: str = Depends(get_model)
    ) -> Answer:
    """Answer a question from the ingested documents, with page citations."""
    return answer(conn, client, model, req.question)