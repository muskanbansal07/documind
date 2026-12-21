"""FastAPI app exposing DocuMind's question answering over HTTP."""

from functools import lru_cache
import logging

import httpx2
from fastapi import FastAPI, Depends, HTTPException
from fastapi.responses import StreamingResponse
from google import genai
from google.genai import errors
from pydantic import BaseModel, Field, ConfigDict, ValidationError

from documind.answer import answer, Answer, answer_stream
from documind.config import load_config
from documind.db import get_connection
from documind.sse import format_event

app = FastAPI(title="DocuMind")

logger = logging.getLogger(__name__)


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
    try:
        return answer(conn, client, model, req.question)
    except errors.ClientError as e:
        logger.exception("Gemini client error")
        if e.code == 429:
            raise HTTPException(status_code=503, detail="Busy, please try again shortly.") from e
        raise HTTPException(status_code=500, detail="Server configuration error.") from e
    except errors.ServerError as e:
        logger.exception("Gemini server error")
        raise HTTPException(status_code=502, detail="Upstream model error, please retry.") from e
    except httpx2.TransportError as e:
        logger.exception("Could not reach Gemini")
        raise HTTPException(status_code=503, detail="Model service unreachable, please retry.") from e
    except ValidationError as e:
        logger.exception("Gemini returned output that failed the schema")
        raise HTTPException(status_code=502, detail="Upstream model returned an invalid answer.") from e


@app.post("/ask/stream")
def ask_stream(
    req: AskRequest, 
    conn=Depends(get_conn), 
    client=Depends(get_client), 
    model: str = Depends(get_model)
    ): 
    """Streaming the answer of a question from the ingested documents."""

    def events():
        try:
            yield from answer_stream(conn, client, model, req.question)

        except errors.ClientError as e:
            logger.exception("Gemini client error")
            if e.code == 429:
                yield format_event("error", {"detail": "Busy, please try again shortly."})
            else:
                yield format_event("error", {"detail": "Server configuration error."})
        except errors.ServerError as e:
            logger.exception("Gemini server error")
            yield format_event("error", {"detail": "Upstream model error, please retry."})
        except httpx2.TransportError as e:
            logger.exception("Could not reach Gemini")
            yield format_event("error", {"detail": "Model service unreachable, please retry."})

    return StreamingResponse(events(), media_type="text/event-stream")