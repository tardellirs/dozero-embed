"""Tests of the `dozero` package. They download DoZero-Embed-PT-1.5M from the Hub (~7 MB per view).
Run: python -m pytest tests/test_package.py   (or plain: python tests/test_package.py)"""
import numpy as np

from dozero import DoZero, Hit, MODELS
from dozero.model import _resolve

DOCS = ["A vacina da gripe está disponível nos postos de saúde.",
        "A Receita Federal abriu o prazo para a declaração do imposto de renda.",
        "O time venceu o clássico no domingo por dois a zero."]


def test_resolve():
    assert _resolve("1.5M") == MODELS["1.5M"] and _resolve("7.5m") == MODELS["7.5M"]
    assert _resolve("DoZero-Embed-PT-1.5M") == MODELS["1.5M"] and _resolve(MODELS["7.5M"]) == MODELS["7.5M"]
    assert _resolve("37.5M") == MODELS["37.5M"] and _resolve("37.5") == MODELS["37.5M"] and _resolve("7.5") == MODELS["7.5M"]


def test_all():
    m = DoZero("1.5M", device="cpu")
    one = m.encode("teste")
    many = m.encode(["teste", "outro texto"])
    assert one.shape == (128,) and many.shape == (2, 128)
    assert np.allclose(np.linalg.norm(many, axis=1), 1, atol=1e-4) and np.allclose(one, many[0], atol=1e-5)
    s = m.similarity("O Banco Central manteve a Selic.", "A taxa básica de juros não mudou.")
    assert isinstance(s, float) and 0 < s <= 1
    assert m.similarity(["a", "b"], ["c"]).shape == (2, 1)
    for view in ("maxsim", "single"):
        hits = m.search("onde tomar vacina contra gripe", DOCS, top_k=2, view=view)
        assert len(hits) == 2 and isinstance(hits[0], Hit) and hits[0].index == 0 and hits[0].score >= hits[1].score
    idx = m.index(DOCS)
    res = idx.search(["prazo do imposto de renda", "resultado do jogo de futebol"], top_k=1)
    assert [r[0].index for r in res] == [1, 2]
    q = m.encode_queries(["consulta"]); d = m.encode_documents(DOCS)
    assert q[0].shape == (32, 128) and len(d) == 3 and d[0].shape[1] == 128



def _raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc:
        return True
    raise AssertionError(f"{fn.__name__} did not raise {exc.__name__}")


def test_review_fixes():
    import os, tempfile
    from dozero import Index
    assert _resolve("1,5M") == MODELS["1.5M"] and _resolve("1.5") == MODELS["1.5M"]
    assert _resolve("someone/model-1.5M") == "someone/model-1.5M"  # not hijacked by the alias
    with tempfile.TemporaryDirectory() as d:
        local = os.path.join(d, "x-7.5M"); os.makedirs(local)
        assert _resolve(local) == local
    _raises(TypeError, _resolve, 15)
    m = DoZero("1.5M", device="cpu")
    assert m.encode([]).shape == (0, 128)
    _raises(TypeError, m.search, "vacina", "A vacina da gripe")  # docs as a string
    idx = m.index(DOCS + ["", "   "])
    hits = idx.search("vacina", top_k=10)
    assert len(hits) == 3 and all(h.text.strip() for h in hits)  # blank documents never returned
    _raises(ValueError, idx.search, "vacina", top_k=0)
    with tempfile.TemporaryDirectory() as d:
        for view in ("maxsim", "single"):
            ix = m.index(DOCS, view=view); f = os.path.join(d, f"i_{view}.npz"); ix.save(f)
            back = Index.load(f, m)
            a, b = ix.search("imposto de renda", top_k=3), back.search("imposto de renda", top_k=3)
            assert [h.index for h in a] == [h.index for h in b] and abs(a[0].score - b[0].score) < 1e-2


if __name__ == "__main__":
    test_resolve(); test_all(); test_review_fixes(); print("ok")
