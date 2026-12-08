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
    "37.5M": "tardellirs/DoZero-Embed-PT-37.5M",  # research preview: +1.1 MTEB-BR over the 7.5M at ~2.6x the CPU cost
}
VIEWS = ("maxsim", "single")


def _resolve(model: str) -> str:
    if not isinstance(model, str):
        raise TypeError(f"model must be a string such as '7.5M', not {type(model).__name__}")
    if os.path.isdir(model):
        return model  # a local directory always wins over an alias
    key = model.strip().upper().replace(",", ".").replace(" ", "-")
    for size, repo in MODELS.items():
        # "1.5M", "1.5", "dozero-1.5m", "DoZero-Embed-PT-1.5M" and the official repo id (any case)
        if key in (size, size[:-1], "DOZERO-" + size, "DOZERO-EMBED-PT-" + size, repo.upper()):
            return repo
    if "/" in model:
        return model  # another repo id with the same two-branch layout
    raise ValueError(f"unknown model {model!r}: use one of {list(MODELS)}, a Hub repo id or a local directory")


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
        if isinstance(docs, str):
            raise TypeError("docs must be a list of strings, not a single string (did you mean [docs]?)")
        self.model, self.view = model, view
        self.docs, _ = _as_list(docs)
        if not self.docs:
            raise ValueError("cannot index an empty list of documents")
        # blank documents still get an embedding, and it scores higher than many real documents: never return them
        self._blank = np.array([not d.strip() for d in self.docs])
        if view == "maxsim":
            embs = [torch.as_tensor(e, dtype=torch.float32) for e in model.encode_documents(self.docs, batch_size=batch_size)]
            self._tokens = torch.cat(embs)
            self._doc_of = torch.cat([torch.full((e.shape[0],), i, dtype=torch.long) for i, e in enumerate(embs)])
        else:
            self._vectors = torch.as_tensor(model.encode(self.docs, batch_size=batch_size))

    def __len__(self) -> int:
        return len(self.docs)

    def save(self, path: str) -> None:
        """Save the embedded documents (and their texts) to one .npz file; reload with `Index.load(path)`."""
        arrays = {"docs": np.array(self.docs, dtype=object), "view": np.array(self.view), "repo": np.array(self.model.repo),
                  "blank": self._blank}
        if self.view == "maxsim":
            arrays.update(tokens=self._tokens.numpy().astype(np.float16), doc_of=self._doc_of.numpy())
        else:
            arrays.update(vectors=self._vectors.numpy())
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path: str, model: "DoZero | None" = None) -> "Index":
        """Load an index saved with `save`. `model` defaults to the model that built it (queries must use the same model)."""
        z = np.load(path, allow_pickle=True)
        idx = cls.__new__(cls)
        idx.model = model or DoZero(str(z["repo"]))
        if idx.model.repo != str(z["repo"]):
            raise ValueError(f"index was built with {str(z['repo'])!r}, not {idx.model.repo!r}")
        idx.view, idx.docs, idx._blank = str(z["view"]), list(z["docs"]), z["blank"]
        if idx.view == "maxsim":
            idx._tokens = torch.from_numpy(z["tokens"].astype(np.float32))
            idx._doc_of = torch.from_numpy(z["doc_of"])
        else:
            idx._vectors = torch.from_numpy(z["vectors"])
        return idx

    def __repr__(self) -> str:
        return f"Index({len(self.docs)} docs, view={self.view!r}, model={self.model.repo!r})"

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
        if not isinstance(top_k, int) or top_k < 1:
            raise ValueError(f"top_k must be a positive integer, got {top_k!r}")
        queries, single = _as_list(query)
        out = []
        for q in queries:
            s = self.scores(q)
            ranked = np.where(self._blank, -np.inf, s)
            order = np.argsort(-ranked, kind="stable")[: min(top_k, int((~self._blank).sum()))]
            out.append([Hit(rank=r + 1, score=float(s[i]), index=int(i), text=self.docs[i]) for r, i in enumerate(order)])
        return out[0] if single else out


class DoZero:
    """A DoZero model with both views.

    >>> from dozero import DoZero
    >>> m = DoZero("1.5M")                                   # or "7.5M" (default), "37.5M"
    >>> m.similarity("O Banco Central manteve a Selic.", "A taxa de juros não mudou.")
    >>> m.search("como renovar o passaporte?", ["texto 1", "texto 2"], top_k=1)
    """

    def __init__(self, model: str = "7.5M", device: str | None = None, threads: int | None = None):
        self.repo = _resolve(model)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if threads:  # note: torch threads are process-wide, so this also affects other models in the process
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

            local = os.path.isdir(self.repo)
            if local and not os.path.isdir(os.path.join(self.repo, "1_Dense")):
                # without this, sentence-transformers "converts" the model with a random projection: wrong scores, no error
                raise ValueError(f"{self.repo!r} has no MaxSim projection (1_Dense): it is a copy of the single-vector "
                                 'branch. Use view="single", or download branch "main" (it serves both views).')
            # an explicit revision also silences the transformers "new version of the code was downloaded" warning
            self._mv = MultiVectorEncoder(self.repo, revision=None if local else "main", trust_remote_code=True,
                                          device=self.device)
        return self._mv

    # ---- single vector ----
    def encode(self, texts: str | Iterable[str], batch_size: int = 32, show_progress: bool = False) -> np.ndarray:
        """Single-vector embeddings, always L2-normalized: shape (dim,) for one string, (n, dim) for a list."""
        items, single = _as_list(texts)
        model = self.single_vector_model
        if not items:
            dim = (getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension)()
            return np.zeros((0, dim), dtype=np.float32)
        emb = model.encode(items, batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True,
                           show_progress_bar=show_progress)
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
