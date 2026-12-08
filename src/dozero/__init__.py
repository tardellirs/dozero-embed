"""DoZero: tiny Portuguese embedding models (1.5M / 7.5M / 37.5M parameters), trained from scratch.

    from dozero import DoZero
    m = DoZero("7.5M")                       # or "1.5M", "37.5M"
    m.encode(["texto 1", "texto 2"])          # single-vector embeddings (normalized)
    m.similarity("frase A", "frase B")        # cosine similarity
    m.search("minha consulta", docs, top_k=5) # MaxSim search over a list of texts
"""
from .model import MODELS, DoZero, Hit, Index

__all__ = ["DoZero", "Hit", "Index", "MODELS"]
__version__ = "1.3.0"
