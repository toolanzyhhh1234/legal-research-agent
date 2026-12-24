"""Structure for OALC documents: decision paragraphs and search chunks.

OALC texts carry no structure. Paragraph numbers are recovered per source:

- Federal Court: paragraphs start with their number ("89 In answer ..."),
  usually at the start of the line.
- NSW Caselaw: paragraphs are HTML list items rendered as "1. ...", but the
  extracted numbering restarts after every block quote, so the printed numbers
  are wrong. The true number is a running count of top-level items after the
  "Judgment" line that ends the cover page.
- High Court (.docx): as NSW, with items indented by one space; orders and
  footnotes are unindented and are not counted. Decisions extracted from RTF
  or PDF have lost their numbers and are not paragraphed.

Other documents (legislation, older or OCR'd decisions) are not paragraphed;
they are chunked on blank-line blocks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

CHUNK_CHARS = 1500  # target chunk size; a single long paragraph may exceed it


@dataclass(frozen=True)
class Paragraph:
    number: int | None  # judgment paragraph number, None for unnumbered blocks
    start: int  # character offsets into the document text
    end: int


@dataclass(frozen=True)
class Chunk:
    index: int
    start: int
    end: int
    first_para: int | None
    last_para: int | None


_FCA_PARA = re.compile(r"^(\d{1,4})[ \t]+(?=\S)", re.M)
_LIST_ITEM_0 = re.compile(r"^\d{1,4}\.[ \t]+(?=\S)", re.M)
_LIST_ITEM_1 = re.compile(r"^ \d{1,4}\.[ \t]+(?=\S)", re.M)


def _nsw_body_start(text: str) -> int:
    """Offset where an NSW Caselaw judgment starts (after the cover page)."""
    m = re.search(r"^\s*(Judgment|JUDGMENT)\s*$", text, re.M)
    return m.end() if m else 0


def paragraph_starts(text: str, source: str) -> list[tuple[int, int]]:
    """(offset, paragraph number) for each numbered paragraph, or [] if the
    document's paragraphs cannot be identified."""
    if source == "federal_court_of_australia":
        starts, expected = [], 1
        for m in _FCA_PARA.finditer(text):
            n = int(m.group(1))
            if n == expected:  # accept only the next number in sequence
                starts.append((m.start(), n))
                expected += 1
        return starts if len(starts) >= 3 else []
    if source == "nsw_caselaw":
        body = _nsw_body_start(text)
        items = [m.start() for m in _LIST_ITEM_0.finditer(text, body)]
        return [(off, i) for i, off in enumerate(items, start=1)] if len(items) >= 3 else []
    if source == "high_court_of_australia":
        items = [m.start() for m in _LIST_ITEM_1.finditer(text)]
        return [(off, i) for i, off in enumerate(items, start=1)] if len(items) >= 3 else []
    return []


def paragraphs(text: str, source: str) -> list[Paragraph]:
    """The document as consecutive spans: an unnumbered front block (cover page,
    headnote), numbered paragraphs, or blank-line blocks if none are numbered."""
    starts = paragraph_starts(text, source)
    if not starts:
        return _blocks(text)
    spans: list[Paragraph] = []
    if starts[0][0] > 0:
        spans += _blocks(text[: starts[0][0]])
    for (off, n), nxt in zip(starts, [*starts[1:], (len(text), None)], strict=True):
        spans.append(Paragraph(n, off, nxt[0]))
    return spans


def _blocks(text: str, base: int = 0) -> list[Paragraph]:
    """Blank-line-separated blocks of text (offsets relative to base)."""
    spans, pos = [], 0
    for m in re.finditer(r"\n\s*\n", text):
        if m.start() > pos:
            spans.append(Paragraph(None, base + pos, base + m.start()))
        pos = m.end()
    if pos < len(text) and text[pos:].strip():
        spans.append(Paragraph(None, base + pos, base + len(text)))
    return spans


_MARKER = re.compile(r"^\s*\d{1,4}\.?[ \t]+")


def render_body(text: str, source: str) -> tuple[str, list[Paragraph]]:
    """Text with each numbered paragraph's printed marker replaced by "[n] ",
    and the paragraph spans as offsets into the returned text."""
    out: list[str] = []
    spans: list[Paragraph] = []
    pos = length = 0
    for p in paragraphs(text, source):
        gap = text[pos : p.start]
        out.append(gap)
        length += len(gap)
        piece = text[p.start : p.end]
        if p.number is not None:
            piece = f"[{p.number}] " + _MARKER.sub("", piece, count=1)
        out.append(piece)
        spans.append(Paragraph(p.number, length, length + len(piece)))
        length += len(piece)
        pos = p.end
    out.append(text[pos:])
    return "".join(out), spans


def chunk(text: str, paras: list[Paragraph], size: int = CHUNK_CHARS) -> list[Chunk]:
    """Greedy chunks of whole paragraphs/blocks of `text` up to about `size`
    characters. A block longer than 2 x size is split on line breaks."""
    pieces: list[Paragraph] = []
    for p in paras:
        if p.end - p.start <= 2 * size:
            pieces.append(p)
            continue
        pos = p.start
        while pos < p.end:
            cut = text.rfind("\n", pos + size // 2, min(pos + size, p.end))
            end = p.end if p.end - pos <= size else (cut if cut > pos else pos + size)
            pieces.append(Paragraph(p.number, pos, end))
            pos = end
    chunks: list[Chunk] = []
    cur: list[Paragraph] = []
    for p in pieces:
        if cur and p.end - cur[0].start > size:
            chunks.append(_make_chunk(len(chunks), cur))
            cur = []
        cur.append(p)
    if cur:
        chunks.append(_make_chunk(len(chunks), cur))
    return chunks


def _make_chunk(index: int, ps: list[Paragraph]) -> Chunk:
    nums = [p.number for p in ps if p.number is not None]
    return Chunk(
        index, ps[0].start, ps[-1].end, nums[0] if nums else None, nums[-1] if nums else None
    )
