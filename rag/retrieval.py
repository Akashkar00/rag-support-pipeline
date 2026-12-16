"""Stage 1: knowledge-base ingestion, chunking and retrieval.

Three modes:
  bm25   - lexical BM25 over stemmed, stopword-free tokens (title + text)
  tfidf  - cosine similarity over word-bounded character 3-5 grams
  hybrid - alpha * normalised BM25 + (1 - alpha) * char-tfidf cosine (default)
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from .text import raw_words, split_sentences, tokenize

MODES = ("bm25", "tfidf", "hybrid")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    text: str


def chunk_documents(docs: list[dict], max_words: int = 80, overlap_sentences: int = 1) -> list[Chunk]:
    """Pack whole sentences into chunks of <= max_words, with sentence overlap.

    Short documents (like the sample KB) become a single chunk; long ones are
    split without ever cutting a sentence in half, so every chunk is quotable.
    """
    chunks: list[Chunk] = []
    for doc in docs:
        sents = split_sentences(doc["text"])
        groups: list[list[str]] = []
        i = 0
        while i < len(sents):
            group, words, j = [sents[i]], len(sents[i].split()), i + 1
            while j < len(sents) and words + len(sents[j].split()) <= max_words:
                group.append(sents[j])
                words += len(sents[j].split())
                j += 1
            groups.append(group)
            if j >= len(sents):
                break
            i = max(j - overlap_sentences, i + 1)
        for n, group in enumerate(groups):
            chunks.append(Chunk(f"{doc['doc_id']}#c{n}", doc["doc_id"], doc["title"], " ".join(group)))
    return chunks


def _char_ngrams(text: str, n_min: int = 3, n_max: int = 5) -> Counter:
    feats: Counter = Counter()
    for w in raw_words(text):
        padded = f" {w} "
        for n in range(n_min, n_max + 1):
            for k in range(len(padded) - n + 1):
                feats[padded[k : k + n]] += 1
    return feats


class Retriever:
    def __init__(self, chunks: list[Chunk], mode: str = "hybrid", alpha: float = 0.6,
                 k1: float = 1.5, b: float = 0.75):
        if mode not in MODES:
            raise ValueError(f"unknown retrieval mode {mode!r}; choose from {MODES}")
        if not chunks:
            raise ValueError("knowledge base produced no chunks (are all documents empty?)")
        # Sort by id so results never depend on document order in the input file.
        self.chunks = sorted(chunks, key=lambda c: c.chunk_id)
        self.mode, self.alpha, self.k1, self.b = mode, alpha, k1, b
        n = len(self.chunks)

        # BM25 index
        self._tf = [Counter(tokenize(f"{c.title}. {c.text}")) for c in self.chunks]
        self._len = [sum(tf.values()) for tf in self._tf]
        self._avgdl = (sum(self._len) / n) or 1.0
        self._df: Counter = Counter()
        for tf in self._tf:
            self._df.update(tf.keys())
        self._idf = {t: self._bm25_idf(d) for t, d in self._df.items()}

        # Char n-gram TF-IDF index
        grams = [_char_ngrams(f"{c.title} {c.text}") for c in self.chunks]
        gdf: Counter = Counter()
        for g in grams:
            gdf.update(g.keys())
        self._gidf = {g: math.log((1 + n) / (1 + d)) + 1 for g, d in gdf.items()}
        self._gvecs = [self._vector(g) for g in grams]

    # ---- term statistics (also used by the generator for evidence strength) ----
    def _bm25_idf(self, df: int) -> float:
        n = len(self.chunks)
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def idf(self, term: str) -> float:
        return self._idf.get(term, 0.0)

    @property
    def unique_term_idf(self) -> float:
        """IDF of a term that occurs in exactly one chunk: the 'specificity' unit."""
        return self._bm25_idf(1)

    def in_vocabulary(self, term: str) -> bool:
        return term in self._df

    # ---- scoring ----
    def _vector(self, grams: Counter) -> dict[str, float]:
        vec = {g: (1 + math.log(c)) * self._gidf[g] for g, c in grams.items() if g in self._gidf}
        norm = math.sqrt(sum(x * x for x in vec.values()))
        return {g: x / norm for g, x in vec.items()} if norm else {}

    def _bm25(self, q_terms: list[str], i: int) -> float:
        tf, dl, score = self._tf[i], self._len[i], 0.0
        for t in q_terms:
            f = tf.get(t, 0)
            if f:
                score += self._idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self._avgdl))
        return score

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        q_terms = list(dict.fromkeys(tokenize(query)))
        n = len(self.chunks)
        bm = [self._bm25(q_terms, i) for i in range(n)]
        qv = self._vector(_char_ngrams(query))
        cos = [sum(w * gv.get(g, 0.0) for g, w in qv.items()) for gv in self._gvecs]
        max_bm = max(bm)
        if self.mode == "bm25":
            score = bm
        elif self.mode == "tfidf":
            score = cos
        else:
            score = [self.alpha * (bm[i] / max_bm if max_bm else 0.0) + (1 - self.alpha) * cos[i] for i in range(n)]

        order = sorted(range(n), key=lambda i: (-score[i], self.chunks[i].chunk_id))
        results = []
        for rank, i in enumerate(order[:top_k], start=1):
            c = self.chunks[i]
            results.append({
                "rank": rank,
                "chunk_id": c.chunk_id,
                "doc_id": c.doc_id,
                "title": c.title,
                "text": c.text,
                "score": round(score[i], 4),
                "bm25_score": round(bm[i], 4),
                "char_tfidf_score": round(cos[i], 4),
                "matched_terms": sorted(set(q_terms) & set(self._tf[i])),
            })
        return results
