FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.6.14 /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
# The lock targets the host's pinned interpreter; inside the image use the image's Python.
RUN rm -f .python-version && uv sync --frozen --no-dev --python /usr/local/bin/python3.12

ENV PATH=/app/.venv/bin:$PATH \
    HF_HOME=/data/hf \
    FASTEMBED_CACHE_PATH=/data/fastembed
COPY docker-entrypoint.sh /usr/local/bin/
RUN useradd --create-home rag && mkdir -p /data && chown -R rag /data /app
USER rag

EXPOSE 8090
ENTRYPOINT ["docker-entrypoint.sh"]
