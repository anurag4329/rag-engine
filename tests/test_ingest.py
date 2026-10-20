from __future__ import annotations

from rag_engine.chunking import MAX_CHARS, chunk_pages, fixed_chunks, section_chunks
from rag_engine.corpus import Page, page_url, parse_sections


def test_pages_exclude_release_notes_and_resolve_urls(pages):
    paths = sorted(p.path for p in pages)
    assert paths == ["tutorial/cors.md", "tutorial/response-status-code.md"]
    assert page_url("tutorial/cors.md") == "https://fastapi.tiangolo.com/tutorial/cors/"
    assert page_url("index.md") == "https://fastapi.tiangolo.com/"
    assert page_url("tutorial/dependencies/index.md") == "https://fastapi.tiangolo.com/tutorial/dependencies/"


def test_includes_are_inlined_and_line_ranges_respected(pages):
    status = next(p for p in pages if p.path.endswith("response-status-code.md"))
    assert '@app.post("/items/", status_code=201)' in status.text
    assert "{*" not in status.text
    cors = next(p for p in pages if p.path.endswith("cors.md"))
    assert "from fastapi.middleware.cors import CORSMiddleware" in cors.text
    assert "SHOULD_NOT_BE_INCLUDED" not in cors.text  # ln[1:3]


def test_admonitions_html_and_anchors_are_cleaned(pages):
    status = next(p for p in pages if p.path.endswith("response-status-code.md"))
    assert "Tip:" in status.text and "///" not in status.text
    assert "{ #" not in status.text
    assert [(s.title, s.anchor) for s in status.sections] == [
        ("Response Status Code", "response-status-code"),
        ("Shortcut to remember the names", "shortcut"),
    ]
    cors = next(p for p in pages if p.path.endswith("cors.md"))
    assert "<font" not in cors.text and "<div" not in cors.text
    assert "$ fastapi dev" in cors.text  # text inside console colouring survives


def test_headings_inside_code_blocks_are_not_sections():
    text, sections, title = parse_sections("# Real { #real }\n\n```python\n# not a heading\n```\n")
    assert [s.title for s in sections] == ["Real"] and title == "Real"


def test_section_chunks_carry_heading_path_and_deep_link(pages):
    chunks = chunk_pages(pages, "section")
    shortcut = next(c for c in chunks if "convenience variables" in c.text)
    assert shortcut.url.endswith("/tutorial/response-status-code/#shortcut")
    assert shortcut.heading == "Shortcut to remember the names"
    assert shortcut.embed_text.startswith("Response Status Code > Shortcut to remember the names")


def test_long_sections_split_at_paragraphs_without_breaking_code():
    para = "word " * 60 + "\n\n"
    code = "```python\n" + "x = 1\n" * 40 + "```\n\n"
    body = "# Big { #big }\n\n" + (para + code) * 8
    text, sections, title = parse_sections(body)
    page = Page("big.md", "https://x/big/", title, text, sections)
    chunks = section_chunks(page)
    assert len(chunks) > 1
    assert all(len(c.text) <= MAX_CHARS for c in chunks)
    assert all(c.text.count("```") % 2 == 0 for c in chunks)  # every fence that opens, closes


def test_fixed_chunks_overlap():
    page = Page("p.md", "u", "t", "a" * 2500, [])
    chunks = fixed_chunks(page, size=1000, overlap=200)
    assert [(c.start, c.end) for c in chunks] == [(0, 1000), (800, 1800), (1600, 2500)]
