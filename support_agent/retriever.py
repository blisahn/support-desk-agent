from dataclasses import dataclass
from pathlib import Path

import numpy as np
from langchain_core.embeddings import Embeddings

MAX_CHUNK_CHARS = 800


@dataclass
class Chunk:
    doc: str
    section: str
    text: str


def split_markdown(name: str, text: str) -> list[Chunk]:
    """Split a markdown file into chunks, one per `##` section.

    Long sections are split again on blank lines so a chunk stays under MAX_CHUNK_CHARS.
    """
    title = name
    sections: list[tuple[str, list[str]]] = []
    current = ("", [])
    for line in text.splitlines():
        if line.startswith("# "):
            title = line[2:].strip()
        elif line.startswith("## "):
            if current[1]:
                sections.append(current)
            current = (line[3:].strip(), [])
        else:
            current[1].append(line)
    if current[1]:
        sections.append(current)

    chunks = []
    for section, lines in sections:
        body = "\n".join(lines).strip()
        if not body:
            continue
        heading = f"{title} - {section}" if section else title
        for part in _pack_paragraphs(body):
            chunks.append(Chunk(doc=name, section=heading, text=part))
    return chunks


def _pack_paragraphs(body: str) -> list[str]:
    parts, buf = [], ""
    for para in body.split("\n\n"):
        if buf and len(buf) + len(para) > MAX_CHUNK_CHARS:
            parts.append(buf.strip())
            buf = ""
        buf += para + "\n\n"
    if buf.strip():
        parts.append(buf.strip())
    return parts


class DocIndex:
    """Keeps doc chunks and their embeddings in memory."""

    def __init__(self, docs_dir: Path, embeddings: Embeddings):
        self.docs_dir = docs_dir
        self.embeddings = embeddings
        self.chunks: list[Chunk] = []
        self.vectors: np.ndarray | None = None

    def build(self) -> None:
        chunks = []
        for path in sorted(self.docs_dir.glob("*.md")):
            chunks.extend(split_markdown(path.name, path.read_text(encoding="utf-8")))
        if not chunks:
            raise RuntimeError(f"no markdown docs found in {self.docs_dir}")

        texts = [f"{c.section}\n{c.text}" for c in chunks]
        self.vectors = _normalize(np.array(self.embeddings.embed_documents(texts)))
        self.chunks = chunks

    def search(self, query: str, k: int = 3, min_score: float = 0.2) -> list[tuple[Chunk, float]]:
        if self.vectors is None:
            self.build()
        q = _normalize(np.array([self.embeddings.embed_query(query)]))[0]
        scores = self.vectors @ q
        best = np.argsort(scores)[::-1][:k]
        return [(self.chunks[i], float(scores[i])) for i in best if scores[i] >= min_score]


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms
