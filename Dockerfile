FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

WORKDIR /app
RUN useradd --create-home app && chown app /app
USER app

COPY --chown=app pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project
COPY --chown=app src ./src
RUN uv sync --locked --no-dev --no-editable

EXPOSE 8000
CMD ["/app/.venv/bin/uvicorn", "crag.api:app", "--host", "0.0.0.0", "--port", "8000"]
