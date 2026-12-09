<div align="center">
<img src="brand/dozero_banner.png" alt="DoZero" width="760">

<h3>Tiny Portuguese embedding models, trained <i>do zero</i> (from scratch).</h3>

<a href="https://arxiv.org/abs/2612.13444">Paper (arXiv)</a> ·
<a href="https://huggingface.co/spaces/tardellirs/DoZero">Live demo</a> ·
<a href="https://huggingface.co/tardellirs/DoZero-Embed-PT-7.5M">DoZero-Embed-PT-7.5M</a> ·
<a href="https://huggingface.co/tardellirs/DoZero-Embed-PT-1.5M">DoZero-Embed-PT-1.5M</a> ·
<a href="https://huggingface.co/datasets/tardellirs/DoZero-Distill-PT">DoZero-Distill-PT</a> ·
<a href="https://huggingface.co/datasets/tardellirs/DoZero-Queries-PT">DoZero-Queries-PT</a> ·
<a href="https://huggingface.co/spaces/MTEB-BR/leaderboard">MTEB-BR leaderboard</a>
</div>

---

**DoZero** is a family of very small Brazilian-Portuguese text-embedding models, trained from random initialization.
Each model has **two views from one encoder**:

- **Multi-vector (MaxSim / ColBERT):** one 128-d vector per token, for search, reranking and RAG.
- **Single vector (mean pooling):** one vector per text, for classification, clustering, STS and any vector database.

This repository holds the code that produced the released models: data preparation and decontamination, teacher
embeddings, the Portuguese tokenizer, both training stages, synthetic search queries with hard-negative mining,
evaluation, and export (sentence-transformers and ONNX).

## Results on MTEB-BR

[MTEB-BR](https://huggingface.co/spaces/MTEB-BR/leaderboard) has 21 native Brazilian-Portuguese tasks. Scores below are
from the official leaderboard run (the board lists the single-vector view as the full entry and the MaxSim view among the
retrieval-only models); macro = mean of the 7 task-type means.

| Model | Params | Single model* | Single vector only | Retrieval (MaxSim) | CPU, passages/s** |
|---|---|---|---|---|---|
| [DoZero-Embed-PT-1.5M](https://huggingface.co/tardellirs/DoZero-Embed-PT-1.5M) | 1.5M | 48.6 | 46.0 | 50.2 | 390 |
| [DoZero-Embed-PT-7.5M](https://huggingface.co/tardellirs/DoZero-Embed-PT-7.5M) | 7.5M | **50.0** | **48.7** | 51.2 | 80 |
| [DoZero-Embed-PT-37.5M](https://huggingface.co/tardellirs/DoZero-Embed-PT-37.5M) (research preview) | 37.5M | 51.1 | 49.2 | **53.1** | 30 |

<sub>*MaxSim view on the 8 search tasks, single vector on the other 13. **One run for all models: AMD EPYC 7B12, 4 cores, PyTorch 2.15 through sentence-transformers `encode` (tokenization and pooling included), ~130-token passages, batch 32; multilingual-e5-small does 22/s on the same machine.</sub>

Scored as one model (MaxSim on the search tasks), no other model below 97M parameters scores higher than DoZero. As a
single vector only, the 7.5M (48.7) still tops every earlier model below 97M, and all three models are on the leaderboard's
size-vs-quality Pareto frontier. The 37.5M is a research preview: 5× the parameters of the 7.5M buy only +1.1, at
2.6× the CPU cost, so the 7.5M remains the recommended model.

<div align="center"><img src="cards/assets/mteb_br_pareto.png" alt="MTEB-BR Pareto frontier before and after DoZero" width="760"></div>

## Quick start (pip)

```bash
pip install git+https://github.com/tardellirs/dozero-embed
```

```python
from dozero import DoZero

m = DoZero("7.5M")   # or "1.5M", "37.5M"
m.similarity("O Banco Central manteve a taxa Selic.", "A taxa básica de juros não mudou.")
m.search("onde tomar vacina contra gripe", ["A vacina da gripe está nos postos de saúde.", "O time venceu no domingo."], top_k=1)
```

Also from the terminal: `dozero search "consulta" docs.txt`, `dozero similarity "A" "B"`, `dozero encode textos.txt -o emb.npy`.
See [PACKAGE.md](PACKAGE.md).

## Use the models with sentence-transformers

```python
from sentence_transformers import SentenceTransformer, MultiVectorEncoder  # sentence-transformers >= 6

# single vector: branch "single-vector"
model = SentenceTransformer("tardellirs/DoZero-Embed-PT-7.5M", revision="single-vector", trust_remote_code=True)
emb = model.encode(["O Banco Central manteve a Selic.", "A Selic ficou estável."], normalize_embeddings=True)

# multi-vector (MaxSim): branch "main"
mv = MultiVectorEncoder("tardellirs/DoZero-Embed-PT-7.5M", trust_remote_code=True)
q = mv.encode_query(["Qual é a alíquota do ISS?"])
d = mv.encode_document(["A alíquota do ISS varia de 2% a 5% conforme o município."])
```

An ONNX export (`onnx/model.onnx`) is in both branches; see the model cards for an `onnxruntime` example. GGUF files for
a patched llama.cpp are in [DoZero-Embed-PT-1.5M-GGUF](https://huggingface.co/tardellirs/DoZero-Embed-PT-1.5M-GGUF) and
[DoZero-Embed-PT-7.5M-GGUF](https://huggingface.co/tardellirs/DoZero-Embed-PT-7.5M-GGUF); see [gguf/](gguf/). Since v1.1,
PyTorch CPU inference computes only the 2 selected experts per token for batches (~2× faster, identical outputs;
see [CHANGELOG.md](CHANGELOG.md)).

## How the models were made

```
FineWeb-2 PT + ExtraGLUE ──► decontaminate vs. MTEB-BR ──► Qwen3-Embedding-8B teacher vectors
                                                                │
random init (configs/) ──► stage 1: single-vector distillation ─┘  (12 epochs, 800k texts)
                                   │
synthetic queries (Qwen4-35B-A3B) ─┼─► round-trip filter + decontamination + hard-negative mining
                                   │
                                   └─► stage 2: dual-view training (6 epochs, 548k pairs, MaxSim KD from a 27M ColBERT)
```

1. **Data.** 600k FineWeb-2 Portuguese passages plus 200k sentences, and 117k pairs from ExtraGLUE and FineWeb.
   Everything is decontaminated against all 21 MTEB-BR sources, using 13-word shingles and blocked source domains.
2. **Teacher.** Qwen3-Embedding-8B vectors for every text, sentence and pair.
3. **Tokenizer.** A Portuguese 16k Unigram (NFC, lowercased, accents kept) behind a hash embedding.
4. **Stage 1.** Single-vector distillation from random weights, with three losses:
   - 2·(1 − cos) to the teacher, through a train-only projection;
   - a relational KL;
   - MNRL on pairs.
5. **Synthetic queries.**
   - ~576k queries for ~300k passages, in four types (question, situation, keywords, topic); ~431k kept.
   - A round-trip check with Qwen3 keeps a query only if its passage ranks in the top 3 out of 600k.
   - Decontamination against the MTEB-BR queries.
   - Hard negatives are mined from the Qwen3 top-64.
6. **Stage 2.** Both views are trained together:
   - MaxSim MNRL with two mined hard negatives per query, masking false negatives by teacher score;
   - KL to a MoEdernColBERT-27M teacher, with a calibrated temperature;
   - the stage-1 losses stay on.
7. **Selection.** Final checkpoints, teacher and data were chosen on an external Portuguese dev set (MTEB tasks outside
   MTEB-BR) and on held-out synthetic queries. The base hyperparameters come from an earlier project tuned on MTEB-BR.

The full recipe, with the exact commands and arguments of the released models, is in **[docs/RECIPE.md](docs/RECIPE.md)**.

## Data

Both training sets are public, so you can skip the expensive steps (the 8B teacher and the LLM query generation):

| Dataset | What | Used in |
|---|---|---|
| [DoZero-Distill-PT](https://huggingface.co/datasets/tardellirs/DoZero-Distill-PT) | 600k passages + 200k sentences with Qwen3-Embedding-8B vectors, 117k pairs; decontaminated against MTEB-BR | stage 1 |
| [DoZero-Queries-PT](https://huggingface.co/datasets/tardellirs/DoZero-Queries-PT) | 690,021 synthetic query–passage pairs with 64 mined hard negatives each (430,892 in `train` for the 1.5M/7.5M, 259,129 more in `train_r3` for the 37.5M), plus a held-out dev split | stage 2 |

## Repository layout

| Path | What it holds |
|---|---|
| `modeling/` | Encoder code: ModernBERT-style attention, mixture-of-experts FFN, hash embedding (MoEdernBERT, Apache-2.0) |
| `configs/dozero-{1.5M,7.5M}/` | Architecture configs and the Portuguese tokenizer: the templates for random init |
| `pipeline/1_data/` | Corpus, pairs and decontamination (`prep_data.py`); Qwen3 teacher vectors |
| `pipeline/2_tokenizer/` | Portuguese Unigram tokenizer training |
| `pipeline/3_single_vector/` | Random init (`make_scratch.py`) and stage 1 (`train_single_vector.py`) |
| `pipeline/4_synthetic_queries/` | Passage selection, query generation, filtering and mining, pair merge, `dev_syn` eval |
| `pipeline/5_dual_view/` | KD-temperature calibration and stage 2 (`train_dual_view.py`) |
| `pipeline/6_eval/` | MTEB-BR (single vector and MaxSim), external dev set, macro score |
| `pipeline/7_export/` | sentence-transformers export, ONNX export, CPU benchmark, mteb `ModelMeta` |
| `gguf/` | llama.cpp patch (`dozero` architecture), GGUF converter, parity check |
| `cards/` | Model-card and Pareto-chart generators |
| `src/dozero/` | the `dozero` package: `DoZero` class (encode, similarity, search, index) and the `dozero` command |
| `tests/` | CPU test of filtering and mining on synthetic data; package tests |

## Requirements

Python 3.12 and two environments: `requirements.txt` (data, stage 1, evaluation, export) and `requirements-stage2.txt`
(pylate, for stage 2). `mteb` is installed from the MTEB-BR pull request branch; see [docs/RECIPE.md](docs/RECIPE.md),
section 0. All training ran on a single 48 GB GPU (A6000).

## Resources

- **Paper:** [arXiv:2612.13444](https://arxiv.org/abs/2612.13444) (also as [HTML](https://arxiv.org/html/2612.13444v1))
- **Collection:** [DoZero on Hugging Face](https://huggingface.co/collections/tardellirs/dozero-tiny-portuguese-embeddings-6b15d36c1921e6cad792ff42) (models, datasets, leaderboard)
- **Cite:** see `CITATION.cff` or the BibTeX below.

## License and credits

Code and models: Apache-2.0 (see `LICENSE` and `NOTICE`).

- **Encoder code:** MoEdernBERT by VAGO Solutions (Apache-2.0). No pretrained weights are used.
- **Teachers:** Qwen3-Embedding-8B (Qwen team) and SauerkrautLM-MoEdernColBERT-27M (VAGO Solutions).
- **Query generator:** Qwen4-35B-A3B.
- **Data:** FineWeb-2 (ODC-By) and ExtraGLUE (MIT).

```bibtex
@misc{dozero2026,
  title         = {DoZero: Tiny Portuguese Embedding Models Trained from Scratch},
  author        = {Tardelli Ronan Coelho Stekel},
  year          = {2026},
  eprint        = {2612.13444},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2612.13444}
}
```
