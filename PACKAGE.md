# dozero-embed

Tiny Portuguese embedding models (1.5M and 7.5M parameters), trained from scratch. They run fast on a CPU.

```bash
pip install git+https://github.com/tardellirs/dozero-embed
```

```python
from dozero import DoZero

m = DoZero("7.5M")   # or "1.5M": ~5x faster, a bit less accurate

# similarity of two texts
m.similarity("O Banco Central manteve a Selic.", "A taxa básica de juros não mudou.")   # -> 0.55

# search a list of texts (MaxSim, the search view)
docs = ["A vacina da gripe está disponível nos postos de saúde.",
        "A Receita Federal abriu o prazo do imposto de renda.",
        "O time venceu o clássico no domingo."]
for hit in m.search("onde tomar vacina contra gripe", docs, top_k=2):
    print(hit.rank, round(hit.score, 2), hit.text)

# many queries over the same documents: embed them once
index = m.index(docs)
index.search("prazo do imposto de renda", top_k=1)

# embeddings for your own pipeline (normalized, shape (n, dim))
emb = m.encode(["texto 1", "texto 2"])
```

From the terminal:

```bash
dozero search "onde tomar vacina contra gripe" docs.txt --top-k 3   # one document per line
dozero similarity "frase A" "frase B"
dozero encode textos.txt -o embeddings.npy
```

Models are downloaded from the Hugging Face Hub on first use. The models, the live demo and the training code:
[collection](https://huggingface.co/collections/tardellirs/dozero-tiny-portuguese-embeddings-6b15d36c1921e6cad792ff42) ·
[demo](https://huggingface.co/spaces/tardellirs/DoZero) · [code](https://github.com/tardellirs/dozero-embed).
