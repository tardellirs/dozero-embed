"""DoZero: one object for both views of a DoZero model.

- single vector (mean pooling, branch "single-vector"): `encode`, `similarity`;
- multi-vector (MaxSim / late interaction, branch "main"): `encode_queries`, `encode_documents`;
- search on top of either view: `index(docs).search(query)` or the one-shot `search(query, docs)`.

Models are downloaded from the Hugging Face Hub on first use and cached by huggingface_hub.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import torch

MODELS = {
    "1.5M": "tardellirs/DoZero-Embed-PT-1.5M",
    "7.5M": "tardellirs/DoZero-Embed-PT-7.5M",
}
VIEWS = ("maxsim", "single")


def _resolve(model: str) -> str:
    key = model.upper().replace("DOZERO-", "").replace("DOZERO", "").strip("-_ ")
    for size, repo in MODELS.items():
        if key == size.upper() or key.endswith("-" + size.upper()) or model == repo:
            return repo
    if "/" in model or os.path.isdir(model):
        return model  # another repo id or a local dir with the same layout
    raise ValueError(f"unknown model {model!r}: use one of {list(MODELS)} or a repo id")


def _as_list(texts: str | Iterable[str]) -> tuple[list[str], bool]:
    if isinstance(texts, str):
        return [texts], True
    texts = list(texts)
    if not all(isinstance(t, str) for t in texts):
        raise TypeError("texts must be a string or a list of strings")
    return texts, False


@dataclass
class Hit:
    """One search result."""

    rank: int
    score: float
    index: int  # position of the document in the indexed list
    text: str

    def __repr__(self) -> str:
        short = self.text if len(self.text) <= 80 else self.text[:77] + "..."
        return f"Hit(rank={self.rank}, score={self.score:.4f}, index={self.index}, text={short!r})"


class Index:
    """Documents embedded once, searched many times. Build it with `DoZero.index(docs)`."""

    def __init__(self, model: "DoZero", docs: Sequence[str], view: str, batch_size: int):
        if view not in VIEWS:
            raise ValueError(f"view must be one of {VIEWS}")
        self.model, self.docs, self.view = model, list(docs), view
        if not self.docs:
            raise ValueError("cannot index an empty list of documents")
        if view == "maxsim":
            embs = [torch.as_tensor(e, dtype=torch.float32) for e in model.encode_documents(self.docs, batch_size=batch_size)]
            self._tokens = torch.cat(embs)
            self._doc_of = torch.cat([torch.full((e.shape[0],), i, dtype=torch.long) for i, e in enumerate(embs)])
        else:
            self._vectors = torch.as_tensor(model.encode(self.docs, batch_size=batch_size))

    def __len__(self) -> int:
        return len(self.docs)

    def scores(self, query: str) -> np.ndarray:
        """Score of every indexed document for one query (higher is better)."""
        if self.view == "maxsim":
            q = torch.as_tensor(self.model.encode_queries([query])[0], dtype=torch.float32)
            s = q @ self._tokens.T  # (query tokens, corpus tokens)
            best = torch.full((q.shape[0], len(self.docs)), float("-inf"))
            best = best.scatter_reduce(1, self._doc_of.expand(q.shape[0], -1), s, "amax")
            return best.sum(dim=0).numpy()
        return (self._vectors @ torch.as_tensor(self.model.encode(query))).numpy()

    def search(self, query: str | Iterable[str], top_k: int = 5) -> list[Hit] | list[list[Hit]]:
        """Top-k documents for a query (or a list of queries)."""
        queries, single = _as_list(query)
        out = []
        for q in queries:
            s = self.scores(q)
            order = np.argsort(-s)[: max(1, min(top_k, len(self.docs)))]
            out.append([Hit(rank=r + 1, score=float(s[i]), index=int(i), text=self.docs[i]) for r, i in enumerate(order)])
        return out[0] if single else out


class DoZero:
    """A DoZero model with both views.

    >>> from dozero import DoZero
    >>> m = DoZero("1.5M")                                   # or "7.5M" (default)
    >>> m.similarity("O Banco Central manteve a Selic.", "A taxa de juros não mudou.")
    >>> m.search("como renovar o passaporte?", ["texto 1", "texto 2"], top_k=1)
    """

    def __init__(self, model: str = "7.5M", device: str | None = None, threads: int | None = None):
        self.repo = _resolve(model)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if threads:
            torch.set_num_threads(threads)
        self._sv = None
        self._mv = None

    def __repr__(self) -> str:
        return f"DoZero({self.repo!r}, device={self.device!r})"

    # ---- the two views (loaded lazily: only the view you use is downloaded) ----
    @property
    def single_vector_model(self):
        if self._sv is None:
            from sentence_transformers import SentenceTransformer

            rev = None if os.path.isdir(self.repo) else "single-vector"
            self._sv = SentenceTransformer(self.repo, revision=rev, trust_remote_code=True, device=self.device)
        return self._sv

    @property
    def multi_vector_model(self):
        if self._mv is None:
            from sentence_transformers import MultiVectorEncoder

            self._mv = MultiVectorEncoder(self.repo, trust_remote_code=True, device=self.device)
        return self._mv

    # ---- single vector ----
    def encode(self, texts: str | Iterable[str], batch_size: int = 32, normalize: bool = True,
               show_progress: bool = False) -> np.ndarray:
        """Single-vector embeddings: shape (dim,) for one string, (n, dim) for a list. L2-normalized by default."""
        items, single = _as_list(texts)
        emb = self.single_vector_model.encode(items, batch_size=batch_size, normalize_embeddings=normalize,
                                              convert_to_numpy=True, show_progress_bar=show_progress)
        return emb[0] if single else emb

    def similarity(self, a: str | Iterable[str], b: str | Iterable[str]) -> float | np.ndarray:
        """Cosine similarity: a float for two strings, a matrix (len(a), len(b)) for lists."""
        ea, eb = self.encode(a), self.encode(b)
        sim = np.atleast_2d(ea) @ np.atleast_2d(eb).T
        return float(sim[0, 0]) if isinstance(a, str) and isinstance(b, str) else sim

    # ---- multi-vector ----
    def encode_queries(self, queries: Iterable[str], batch_size: int = 32) -> list[np.ndarray]:
        """MaxSim query token vectors: one (32, 128) array per query ([Q] prefix and query expansion included)."""
        items, _ = _as_list(queries)
        return [np.asarray(e) for e in self.multi_vector_model.encode_query(items, batch_size=batch_size)]

    def encode_documents(self, docs: Iterable[str], batch_size: int = 32) -> list[np.ndarray]:
        """MaxSim document token vectors: one (n_tokens, 128) array per document."""
        items, _ = _as_list(docs)
        return [np.asarray(e) for e in self.multi_vector_model.encode_document(items, batch_size=batch_size)]

    # ---- search ----
    def index(self, docs: Sequence[str], view: str = "maxsim", batch_size: int = 32) -> Index:
        """Embed documents once for repeated searches. view="maxsim" (best for search) or "single"."""
        return Index(self, docs, view, batch_size)

    def search(self, query: str | Iterable[str], docs: Sequence[str], top_k: int = 5,
               view: str = "maxsim") -> list[Hit] | list[list[Hit]]:
        """One-shot search: embed `docs`, then return the top-k for `query`. For many queries, use `index(docs)`."""
        return self.index(docs, view=view).search(query, top_k=top_k)
