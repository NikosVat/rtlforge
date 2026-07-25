# Phase 0 dev image: python:3.11-slim + uv, deps from the committed lockfile.
FROM python:3.11-slim

# Bring in uv from its official image.
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

ENV UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv

WORKDIR /app

# Dependency manifests first for layer caching.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project

# Copy the source and run the test suite as a build-time smoke check.
COPY . .
RUN uv run --frozen pytest -q
