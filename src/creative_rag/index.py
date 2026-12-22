"""Pure-Python hybrid retrieval index: BM25 + TF-IDF cosine + RRF + MMR diversity."""

from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import re

from .chunker import Chunk

TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_+-]{1,}", re.IGNORECASE)

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "you", "your", "can", "will", "into",
    "about", "which", "when", "where", "how", "what", "who", "all", "any",
    "its", "our", "out", "new", "use", "using", "used", "also", "more", "than",
    "then", "them", "they", "their", "there", "been", "being", "each", "both",
    "def", "return", "import", "true", "false", "none", "self", "class",
}


def tokenize(text: str) -> list[str]:
    """Extract lowercase informative word tokens."""
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


def _char_ngrams(tokens: list[str], n: int = 4) -> list[str]:
    """Compact character n-grams for fuzzy/morphological matching."""
    grams: list[str] = []
    for tok in tokens:
        if len(tok) >= n:
            for i in range(len(tok) - n + 1):
                grams.append(f"#{tok[i:i+n]}")
    return grams


class HybridRAGIndex:
    """Zero-dependency BM25 + TF-IDF hybrid index with RRF fusion and MMR reranking."""

    def __init__(self, chunks: list[Chunk] | None = None) -> None:
        self.chunks: list[Chunk] = list(chunks or [])
        self.doc_tokens: list[list[str]] = []
        self.doc_tf: list[Counter[str]] = []
        self.doc_len: list[int] = []
        self.avg_len: float = 0.0
        self.df: Counter[str] = Counter()
        self.idf_tfidf: dict[str, float] = {}
        self.tfidf_vecs: list[dict[str, float]] = []
        if self.chunks:
            self._build()

    def _build(self) -> None:
        n_docs = len(self.chunks)
        self.doc_tokens = []
        self.doc_tf = []
        self.doc_len = []
        self.df = Counter()

        for ch in self.chunks:
            # Boost title & domain tokens gently
            words = tokenize(f"{ch.domain} {ch.title} {ch.text}")
            features = words + _char_ngrams(words)
            tf = Counter(features)
            self.doc_tokens.append(words)
            self.doc_tf.append(tf)
            self.doc_len.append(len(words))
            for term in tf:
                self.df[term] += 1

        self.avg_len = sum(self.doc_len) / max(1, n_docs)
        self.idf_tfidf = {
            term: math.log((1.0 + n_docs) / (1.0 + df)) + 1.0
            for term, df in self.df.items()
        }

        self.tfidf_vecs = []
        for tf in self.doc_tf:
            vec: dict[str, float] = {}
            norm_sq = 0.0
            for term, count in tf.items():
                w = (1.0 + math.log(count)) * self.idf_tfidf[term]
                vec[term] = w
                norm_sq += w * w
            norm = math.sqrt(norm_sq) or 1.0
            for term in vec:
                vec[term] /= norm
            self.tfidf_vecs.append(vec)

    def add_chunks(self, new_chunks: list[Chunk]) -> None:
        """Append chunks and rebuild retrieval statistics."""
        self.chunks.extend(new_chunks)
        self._build()

    def _bm25_scores(self, q_tokens: list[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
        n_docs = len(self.chunks)
        if not n_docs or not q_tokens:
            return [0.0] * n_docs
        scores = [0.0] * n_docs
        for term in set(q_tokens):
            df = self.df.get(term, 0)
            if df == 0:
                continue
            idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
            for i in range(n_docs):
                tf = self.doc_tf[i].get(term, 0)
                if tf == 0:
                    continue
                denom = tf + k1 * (1.0 - b + b * (self.doc_len[i] / max(self.avg_len, 1e-6)))
                scores[i] += idf * (tf * (k1 + 1.0)) / denom
        return scores

    def _tfidf_scores(self, q_features: list[str]) -> list[float]:
        if not self.chunks or not q_features:
            return [0.0] * len(self.chunks)
        q_tf = Counter(q_features)
        q_vec: dict[str, float] = {}
        norm_sq = 0.0
        for term, count in q_tf.items():
            if term not in self.idf_tfidf:
                continue
            w = (1.0 + math.log(count)) * self.idf_tfidf[term]
            q_vec[term] = w
            norm_sq += w * w
        norm = math.sqrt(norm_sq) or 1.0
        for term in q_vec:
            q_vec[term] /= norm

        scores: list[float] = []
        for d_vec in self.tfidf_vecs:
            dot = sum(q_vec[t] * d_vec[t] for t in q_vec if t in d_vec)
            scores.append(dot)
        return scores

    def _cosine_doc_sim(self, idx_a: int, idx_b: int) -> float:
        va, vb = self.tfidf_vecs[idx_a], self.tfidf_vecs[idx_b]
        if len(va) > len(vb):
            va, vb = vb, va
        return sum(val * vb[t] for t, val in va.items() if t in vb)

    def search(
        self,
        query: str,
        top_k: int = 6,
        diverse: bool = True,
        mmr_lambda: float = 0.65,
        prefer_cross_domain: bool = False,
    ) -> list[dict[str, object]]:
        """Retrieve ranked chunks using BM25 + TF-IDF Reciprocal Rank Fusion + MMR."""
        if not self.chunks:
            return []
        q_tokens = tokenize(query)
        q_features = q_tokens + _char_ngrams(q_tokens)
        bm25 = self._bm25_scores(q_tokens)
        tfidf = self._tfidf_scores(q_features)

        bm25_order = sorted(range(len(self.chunks)), key=lambda i: bm25[i], reverse=True)
        tfidf_order = sorted(range(len(self.chunks)), key=lambda i: tfidf[i], reverse=True)

        rrf_k = 60.0
        rrf: list[float] = [0.0] * len(self.chunks)
        for rank, idx in enumerate(bm25_order):
            if bm25[idx] > 0:
                rrf[idx] += 1.0 / (rrf_k + rank + 1)
        for rank, idx in enumerate(tfidf_order):
            if tfidf[idx] > 0:
                rrf[idx] += 1.0 / (rrf_k + rank + 1)

        pool_size = min(len(self.chunks), max(top_k * 5, 25))
        candidates = sorted(range(len(self.chunks)), key=lambda i: rrf[i], reverse=True)[:pool_size]
        max_rrf = max(rrf[i] for i in candidates) or 1.0

        selected: list[int] = []
        if not diverse:
            selected = candidates[:top_k]
        else:
            seen_domains: set[str] = set()
            remaining = list(candidates)
            while remaining and len(selected) < top_k:
                best_idx = remaining[0]
                best_val = -1e9
                for idx in remaining:
                    rel = rrf[idx] / max_rrf
                    redundancy = max((self._cosine_doc_sim(idx, s) for s in selected), default=0.0)
                    domain_bonus = 0.0
                    if prefer_cross_domain and self.chunks[idx].domain not in seen_domains:
                        domain_bonus = 0.22
                    mmr = mmr_lambda * rel - (1.0 - mmr_lambda) * redundancy + domain_bonus
                    if mmr > best_val:
                        best_val = mmr
                        best_idx = idx
                selected.append(best_idx)
                seen_domains.add(self.chunks[best_idx].domain)
                remaining.remove(best_idx)

        results: list[dict[str, object]] = []
        for idx in selected:
            ch = self.chunks[idx]
            results.append(
                {
                    "chunk_id": ch.chunk_id,
                    "domain": ch.domain,
                    "title": ch.title,
                    "source_path": ch.source_path,
                    "start_line": ch.start_line,
                    "end_line": ch.end_line,
                    "text": ch.text,
                    "score": round(rrf[idx], 5),
                    "bm25": round(bm25[idx], 4),
                    "tfidf": round(tfidf[idx], 4),
                }
            )
        return results

    def stats(self) -> dict[str, object]:
        """Return index statistics."""
        domains = Counter(ch.domain for ch in self.chunks)
        return {
            "total_chunks": len(self.chunks),
            "total_domains": len(domains),
            "vocab_size": len(self.df),
            "domains": dict(domains.most_common()),
        }

    def save(self, path: Path) -> None:
        """Persist chunks to JSON index file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": 1, "chunks": [c.to_dict() for c in self.chunks]}
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "HybridRAGIndex":
        """Load persisted JSON index file."""
        payload = json.loads(path.read_text(encoding="utf-8"))
        chunks = [Chunk.from_dict(item) for item in payload.get("chunks", [])]
        return cls(chunks=chunks)
