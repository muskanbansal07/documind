"""Load settings (API key, model) from the environment / .env."""

import os

from dotenv import load_dotenv


def load_config() -> tuple[str, str]:
    load_dotenv()

    gemini_api_key = os.getenv("GEMINI_API_KEY")
    if not gemini_api_key:
        raise SystemExit("GEMINI_API_KEY is not set. Add it to your .env file")
    
    gemini_model = os.getenv("GEMINI_MODEL")
    if not gemini_model:
        raise SystemExit("GEMINI_MODEL is not set. Add it to your .env file")

    return gemini_api_key, gemini_model