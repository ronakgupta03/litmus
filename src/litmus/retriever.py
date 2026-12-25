from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from litmus.forensics.code_indexer import CodeChunk

_CAMEL_SPLIT_RE = re.compile(r"([a-z0-9])([A-Z])")
_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
        "have", "has", "had", "not", "but", "what", "how", "why", "does", "did",
        "can", "you", "your", "into", "about", "when", "where", "which", "their",
    }
)


def tokenize_code(text: str) -> list[str]:
    """Code-aware tokenizer splitting camelCase, PascalCase, and snake_case identifiers."""
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text):
        low_full = raw.lower()
        if len(low_full) >= 2 and low_full not in _STOPWORDS:
            tokens.append(low_full)
        # Split camelCase and snake_case into sub-tokens
        expanded = _CAMEL_SPLIT_RE.sub(r"\1_\2", raw)
        parts = [p.lower() for p in expanded.split("_") if len(p) >= 2]
        if len(parts) > 1:
            for p in parts:
                if p not in _STOPWORDS:
                    tokens.append(p)
    return tokens


@dataclass(frozen=True)
class RetrievalResult:
    score: float
    chunk: CodeChunk


class CodeRetriever:
    """Zero-dependency deterministic Okapi BM25 retriever over indexed code chunks."""

    def __init__(self, chunks: list[CodeChunk], k1: float = 1.5, b: float = 0.75) -> None:
        self._chunks = list(chunks)
        self._k1 = k1
        self._b = b
        self._doc_tfs: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        self._df: Counter[str] = Counter()

        for ch in self._chunks:
            doc_text = f"{ch.repo} {ch.path} {' '.join(ch.symbols)} {ch.text}"
            toks = tokenize_code(doc_text)
            tf = Counter(toks)
            self._doc_tfs.append(tf)
            self._doc_lens.append(len(toks))
            for term in tf:
                self._df[term] += 1

        self._n_docs = len(self._chunks)
        self._avg_dl = (sum(self._doc_lens) / self._n_docs) if self._n_docs else 1.0

    def query(self, text: str, top_k: int = 5, repo: str | None = None) -> list[RetrievalResult]:
        if not self._chunks or top_k <= 0:
            return []
        q_terms = tokenize_code(text)
        if not q_terms:
            return []

        scored: list[RetrievalResult] = []
        for idx, ch in enumerate(self._chunks):
            if repo is not None and ch.repo != repo:
                continue
            tf = self._doc_tfs[idx]
            dl = self._doc_lens[idx]
            score = 0.0
            for term in q_terms:
                f = tf.get(term, 0)
                if f == 0:
                    continue
                df = self._df[term]
                idf = math.log(1.0 + (self._n_docs - df + 0.5) / (df + 0.5))
                denom = f + self._k1 * (1.0 - self._b + self._b * (dl / self._avg_dl))
                score += idf * ((f * (self._k1 + 1.0)) / denom)
            if score > 0.0:
                scored.append(RetrievalResult(score=round(score, 6), chunk=ch))

        scored.sort(key=lambda r: (-r.score, r.chunk.repo, r.chunk.path, r.chunk.start_line))
        return scored[:top_k]
