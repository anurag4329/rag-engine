"""Load the FastAPI documentation as clean Markdown, with page URLs and section anchors.

The docs are MkDocs Markdown with three extensions that matter for retrieval:

- `{* ../../docs_src/x.py hl[6] ln[1:9] *}` includes a source file, optionally only some
  lines. Most code examples live in these files, so they are inlined, or the index would
  miss the code that answers "how do I ..." questions.
- `/// tip` ... `///` admonition blocks, kept as "Tip: ..." paragraphs.
- `# Title { #anchor }` headings, which give stable deep links into a page.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

SITE = "https://fastapi.tiangolo.com/"
# Excluded: release notes (huge, chronological, would dominate retrieval) and the API
# reference (stubs that MkDocs fills from docstrings, empty in the source tree).
EXCLUDE = ("release-notes.md", "reference/")

_INCLUDE = re.compile(r"\{\*\s+(\S+)(.*?)\*\}")
_LINES = re.compile(r"ln\[([^\]]*)\]")
_ANCHOR = re.compile(r"\s*\{\s*#([\w-]+)\s*\}\s*$")
_TAG = re.compile(r"</?[a-zA-Z][^>]*>")
_ADMONITION = re.compile(r"^///\s*(\w+)?(?:\s*\|\s*(.*))?\s*$")


@dataclass
class Section:
    level: int
    title: str
    anchor: str
    start: int  # character offsets into Page.text
    end: int


@dataclass
class Page:
    path: str  # relative to docs root, e.g. "tutorial/path-params.md"
    url: str
    title: str
    text: str
    sections: list[Section]

    def section_at(self, offset: int) -> Section | None:
        found = None
        for s in self.sections:
            if s.start <= offset:
                found = s
        return found


def page_url(path: str) -> str:
    stem = path.removesuffix(".md")
    if stem == "index":
        return SITE
    if stem.endswith("/index"):
        stem = stem.removesuffix("/index")
    return f"{SITE}{stem}/"


def _line_ranges(spec: str, n_lines: int) -> list[int]:
    keep: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            a, b = part.split(":")
            keep.extend(range(int(a or 1), int(b or n_lines) + 1))
        else:
            keep.append(int(part))
    return keep


def resolve_include(match: re.Match[str], repo: Path) -> str:
    rel = match.group(1)
    parts = [p for p in Path(rel).parts if p not in ("..", ".")]
    path = repo.joinpath(*parts)
    if not path.is_file():
        return ""
    lines = path.read_text(encoding="utf-8").splitlines()
    if m := _LINES.search(match.group(2)):
        wanted = _line_ranges(m.group(1), len(lines))
        lines = [lines[i - 1] for i in wanted if 0 < i <= len(lines)]
    lang = "python" if path.suffix == ".py" else path.suffix.lstrip(".")
    return f"```{lang}\n" + "\n".join(lines).rstrip() + "\n```"


def clean_markdown(raw: str, repo: Path) -> str:
    text = _INCLUDE.sub(lambda m: resolve_include(m, repo), raw)
    out: list[str] = []
    in_fence = False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            out.append(line)
            continue
        if in_fence:
            out.append(_TAG.sub("", line))  # console blocks carry <font>/<span> colouring
            continue
        if m := _ADMONITION.match(line.strip()):
            kind, title = m.group(1), m.group(2)
            if kind:
                label = kind.capitalize()
                out.append(f"{label}: {title.strip()}" if title else f"{label}:")
            continue
        out.append(_TAG.sub("", line))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip() + "\n"


def parse_sections(text: str) -> tuple[str, list[Section], str]:
    """Strip `{ #anchor }` from headings and record each section's span in the text."""
    lines = text.splitlines(keepends=True)
    out: list[str] = []
    heads: list[tuple[int, str, str, int]] = []
    pos = 0
    in_fence = False
    for line in lines:
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        m = None if in_fence else re.match(r"^(#{1,4})\s+(.*)$", line.rstrip("\n"))
        if m:
            title = m.group(2)
            anchor = ""
            if a := _ANCHOR.search(title):
                anchor = a.group(1)
                title = title[: a.start()].rstrip()
            line = f"{m.group(1)} {title}\n"
            heads.append((len(m.group(1)), title, anchor, pos))
        out.append(line)
        pos += len(line)
    clean = "".join(out)
    sections = [
        Section(level, title, anchor, start, heads[i + 1][3] if i + 1 < len(heads) else len(clean))
        for i, (level, title, anchor, start) in enumerate(heads)
    ]
    page_title = next((s.title for s in sections if s.level == 1), "")
    return clean, sections, page_title


def load_pages(repo: str | Path) -> list[Page]:
    """`repo` is a FastAPI checkout containing docs/en/docs and docs_src."""
    repo = Path(repo)
    root = repo / "docs" / "en" / "docs"
    pages = []
    for md in sorted(root.rglob("*.md")):
        rel = md.relative_to(root).as_posix()
        if any(rel == e or rel.startswith(e) for e in EXCLUDE):
            continue
        text, sections, title = parse_sections(clean_markdown(md.read_text(encoding="utf-8"), repo))
        if len(text) < 200:
            continue
        pages.append(Page(rel, page_url(rel), title or rel, text, sections))
    return pages
