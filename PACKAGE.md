# dozero-embed

Tiny Portuguese embedding models (1.5M and 7.5M parameters, plus a 37.5M research preview), trained from scratch. They run fast on a CPU.

```bash
pip install git+https://github.com/tardellirs/dozero-embed
```

On Linux without a GPU, first install the small CPU build of PyTorch:
`pip install torch --index-url https://download.pytorch.org/whl/cpu`.

```python
from dozero import DoZero

m = DoZero("7.5M")   # or "1.5M": ~5x faster, a bit less accurate; "37.5M": +1.1 MTEB-BR, ~2.6x slower

# similarity of two texts
m.similarity("O Banco Central manteve a Selic.", "A taxa básica de juros não mudou.")   # -> 0.36

# search a list of texts (MaxSim, the search view)
docs = ["A vacina da gripe está disponível nos postos de saúde.",
        "A Receita Federal abriu o prazo do imposto de renda.",
        "O time venceu o clássico no domingo."]
for hit in m.search("onde tomar vacina contra gripe", docs, top_k=2):
    print(hit.rank, round(hit.score, 2), hit.text)

# many queries over the same documents: embed them once
index = m.index(docs)
index.search("prazo do imposto de renda", top_k=1)
index.save("meu_indice.npz")          # later: Index.load("meu_indice.npz")

# embeddings for your own pipeline (normalized, shape (n, dim))
emb = m.encode(["texto 1", "texto 2"])
```

From the terminal:

```bash
dozero search "onde tomar vacina contra gripe" docs.txt --top-k 3   # one document per line
dozero similarity "frase A" "frase B"
dozero encode textos.txt -o embeddings.npy
```

**Good to know:**

- **Scores:** MaxSim scores are sums over 32 query tokens, so compare them within one search, not as absolute values.
  Single-vector scores are cosines, between -1 and 1.
- **Truncation:** documents are cut at 512 tokens and queries at 32 tokens.
- **Index size:** the MaxSim index keeps one 128-d vector per token, about 23 KB per paragraph (100k paragraphs ≈ 2 GB of
  RAM). For millions of documents, use a vector database with the single-vector view.

Models are downloaded from the Hugging Face Hub on first use. The models, the live demo and the training code:
[collection](https://huggingface.co/collections/tardellirs/dozero-tiny-portuguese-embeddings-6b15d36c1921e6cad792ff42) ·
[demo](https://huggingface.co/spaces/tardellirs/DoZero) · [code](https://github.com/tardellirs/dozero-embed).
