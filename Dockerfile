FROM python:3.13-slim
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY README.md ./
COPY src ./src
COPY streamlit_app.py ./
RUN uv sync --frozen --no-dev
CMD ["sh", "-c", "exec uv run --no-sync fastapi run src/documind/api.py --host 0.0.0.0 --port ${PORT:-8000}"]