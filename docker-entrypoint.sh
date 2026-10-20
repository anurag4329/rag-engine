#!/bin/sh
# Build the index on first start (fetches the docs, embeds via the configured endpoint), then serve.
set -e
INDEX=/data/index.db
if [ ! -f "$INDEX" ]; then
  rag --index "$INDEX" ingest --docs /data/fastapi
fi
exec rag --index "$INDEX" serve --host 0.0.0.0 --port 8090
