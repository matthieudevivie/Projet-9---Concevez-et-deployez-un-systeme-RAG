# Image de l'API Puls-Events : le code, ses dépendances et l'index Faiss déjà construit.
FROM python:3.13-slim

# uv, copié depuis son image officielle (même version que sur le poste de développement)
COPY --from=ghcr.io/astral-sh/uv:0.11.3 /uv /usr/local/bin/uv

# Un utilisateur sans privilèges pour faire tourner l'API
RUN useradd --create-home api

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_NO_CACHE=1 \
    UV_PYTHON_DOWNLOADS=never \
    PATH="/app/.venv/bin:$PATH"

# 1. Les dépendances seules : cette couche reste en cache tant que uv.lock ne change pas.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

# 2. Le code, puis le paquet lui-même ; les données appartiennent à « api » (/rebuild les réécrit).
COPY README.md ./
COPY src ./src
RUN uv sync --locked --no-dev
COPY --chown=api data ./data

USER api
EXPOSE 8000
CMD ["uvicorn", "puls_events_rag.api:app", "--host", "0.0.0.0", "--port", "8000"]