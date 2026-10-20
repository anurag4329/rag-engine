from __future__ import annotations

from pathlib import Path

import pytest

from rag_engine.chunking import chunk_pages
from rag_engine.corpus import load_pages
from rag_engine.embeddings import HashEmbedder
from rag_engine.index import Index

STATUS_MD = """# Response Status Code { #response-status-code }

You can declare the HTTP status code used for the response with the parameter `status_code`:

{* ../../docs_src/status/tutorial001.py hl[6] *}

/// tip

`201` is the status code for "Created".

///

## Shortcut to remember the names { #shortcut }

You can use the convenience variables from `fastapi.status`, like `status.HTTP_201_CREATED`, so you don't
have to memorize what each number means. Your editor will autocomplete them for you, which is very handy.
"""

CORS_MD = """# CORS (Cross-Origin Resource Sharing) { #cors }

CORS refers to situations when a frontend running in a browser has JavaScript code that communicates with a
backend, and the backend is in a different origin than the frontend.

## Use CORSMiddleware { #use-corsmiddleware }

Import `CORSMiddleware`, create a list of allowed origins, and add it as a middleware to your app with
`allow_origins`, `allow_credentials`, `allow_methods` and `allow_headers`.

{* ../../docs_src/cors/tutorial001.py ln[1:3] *}

<div class="termy">

```console
$ <font color="#4E9A06">fastapi</font> dev
```

</div>
"""

STATUS_PY = """from fastapi import FastAPI

app = FastAPI()


@app.post("/items/", status_code=201)
async def create_item(name: str):
    return {"name": name}
"""

CORS_PY = """from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()
SHOULD_NOT_BE_INCLUDED = True
"""


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    docs = tmp_path / "docs" / "en" / "docs" / "tutorial"
    docs.mkdir(parents=True)
    (docs / "response-status-code.md").write_text(STATUS_MD)
    (docs / "cors.md").write_text(CORS_MD)
    (tmp_path / "docs" / "en" / "docs" / "release-notes.md").write_text("# Release Notes\n\n" + "x " * 500)
    for rel, body in (("status/tutorial001.py", STATUS_PY), ("cors/tutorial001.py", CORS_PY)):
        p = tmp_path / "docs_src" / rel
        p.parent.mkdir(parents=True)
        p.write_text(body)
    return tmp_path


@pytest.fixture
def pages(repo: Path):
    return load_pages(repo)


@pytest.fixture
def index(pages, tmp_path: Path) -> Index:
    return Index.build(tmp_path / "idx.db", chunk_pages(pages, "section"), HashEmbedder(), {"chunker": "section"})
