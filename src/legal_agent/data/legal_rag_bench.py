"""Loaders for Legal RAG Bench (Track A).

Legal RAG Bench: 100 expert-written questions on Victorian criminal law and
procedure, each labelled with one relevant passage from a corpus of 4,876
passages from the Judicial College of Victoria's Criminal Charge Book.

https://huggingface.co/datasets/isaacus/legal-rag-bench (see docs/data.md)
"""

from __future__ import annotations

import re
import shutil
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import datasets
from inspect_ai.dataset import MemoryDataset, Sample

from legal_agent.retrieval.bm25 import BM25Index
from legal_agent.tools.search_cli import passage_path  # noqa: F401  (re-exported)

HF_REPO = "isaacus/legal-rag-bench"


@dataclass(frozen=True)
class Passage:
    id: str
    title: str
    text: str
    footnotes: str


@cache
def load_passages() -> dict[str, Passage]:
    """Return the benchmark corpus keyed by passage ID."""
    rows = datasets.load_dataset(HF_REPO, name="corpus", split="test")
    return {
        r["id"]: Passage(
            id=r["id"], title=r["title"] or "", text=r["text"], footnotes=r["footnotes"] or ""
        )
        for r in rows
    }


def record_to_sample(record: dict) -> Sample:
    return Sample(
        id=str(record["id"]),
        input=record["question"],
        target=record["answer"],
        metadata={"relevant_passage_id": record["relevant_passage_id"]},
    )


def load_questions(limit: int | None = None) -> MemoryDataset:
    """Return the 100 benchmark questions as an Inspect dataset.

    target = reference answer; metadata.relevant_passage_id = gold passage.
    """
    rows = datasets.load_dataset(HF_REPO, name="qa", split="test")
    samples = [record_to_sample(r) for r in rows]
    if limit is not None:
        samples = samples[:limit]
    return MemoryDataset(samples=samples, name="legal-rag-bench")


# Repository root / indexes / ..., independent of the working directory.
INDEX_PATH = Path(__file__).resolve().parents[3] / "indexes" / "legal_rag_bench.sqlite"


def get_bm25_index(path: Path = INDEX_PATH, rebuild: bool = False) -> BM25Index:
    """Open the BM25 index of the benchmark passages, building it if needed."""
    if rebuild or not path.exists():
        passages = load_passages().values()
        return BM25Index.build(path, ((p.id, p.title, p.text) for p in passages))
    return BM25Index(path)


# Repository root / data / corpus / ..., mounted read-only into the Bash sandbox.
FILES_DIR = Path(__file__).resolve().parents[3] / "data" / "corpus" / "legal-rag-bench"


def passage_markdown(p: Passage) -> str:
    """A passage as a Markdown file: ID and title heading, text, then footnotes."""
    parts = [f"# [{p.id}] {p.title}".rstrip(), p.text.strip()]
    if p.footnotes.strip():
        parts.append("## Footnotes\n\n" + p.footnotes.strip())
    return "\n\n".join(parts) + "\n"


def export_passage_files(path: Path = FILES_DIR, rebuild: bool = False) -> Path:
    """Write every passage to its own Markdown file under chapter folders, plus a
    table of contents (TOC.md) listing each passage's file and title.

    Written to a temporary directory and renamed into place, so a partial export
    is never used.
    """
    if path.exists() and not rebuild:
        return path
    passages = load_passages()
    tmp = path.with_name(path.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    toc = ["# Table of contents", "", "One line per passage: file path, then title.", ""]
    for pid in sorted(passages, key=_natural_key):
        rel = passage_path(pid)
        f = tmp / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(passage_markdown(passages[pid]), encoding="utf-8")
        toc.append(f"{rel}\t{passages[pid].title}")
    (tmp / "TOC.md").write_text("\n".join(toc) + "\n", encoding="utf-8")
    if path.exists():
        shutil.rmtree(path)
    tmp.rename(path)
    return path


def _natural_key(passage_id: str) -> list[int | str]:
    """Sort 1.2-c2-s10 after 1.2-c2-s9, and 1.10 after 1.9."""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", passage_id)]
