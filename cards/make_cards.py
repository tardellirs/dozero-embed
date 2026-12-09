"""Builds the DoZero model cards (README.md) for the 1.5M and 7.5M models.
Usage: make_cards.py  -> writes cards/README_1.5M.md and cards/README_7.5M.md
Assets referenced (uploaded to each repo under assets/): logo (LOGO), chart (CHART)."""
import os

H = os.path.dirname(os.path.abspath(__file__))
ORG = "tardellirs"
LOGO = "assets/dozero_banner.png"
CHART = "assets/mteb_br_pareto.png"
ACCENT = os.environ.get("DZ_ACCENT", "0A8F4A").lstrip("#")  # badge color, set from the chosen logo palette

M = {
    "1.5M": dict(
        repo=f"{ORG}/DoZero-Embed-PT-1.5M", params="1.5M", layers=2, hidden=128, hashp=32, active="0.9M", sv_dim=128,
        macro="48.6", sv_macro="46.0",
        types=["65.0", "38.6", "22.8", "59.1", "59.5", "50.2", "45.0"], sv_search=["40.0", "36.8"],
        tasks=["43.4", "56.9", "19.6", "84.5", "46.6", "50.2", "39.5", "50.5"],
        speed="390", latency="2.4", stage1="44.6", brtax="19.6",
        epyc=("**216**", "129", "**394**", "310", "2.4", "**1.7**", "**2,461**", "1,757"),
        lat_note="**One query at a time: ONNX Runtime has the lowest latency** (1.7 ms).",
        pitch="The smallest DoZero: **48.6 on MTEB-BR with 1.5M parameters**. Scored as one model (MaxSim on the search tasks), "
              "it beats every other model below 97M parameters except its larger DoZero siblings, and it is ~5× faster than the 7.5M on CPU.",
        pick="Pick it for MaxSim search on CPU or small devices, or to index a lot of text fast.",
        ablation=[("Earlier recipe: 70k synthetic pairs, no hard negatives (different init)", "47.0"),
                  ("Same recipe, KD teacher MoEdernColBERT-1.5M", "48.5"),
                  ("Same recipe, KD teacher MoEdernColBERT-27M (**this model**)", "**48.6**")],
        ablation_note="At this size the teacher size barely matters; the synthetic data did.",
    ),
    "7.5M": dict(
        repo=f"{ORG}/DoZero-Embed-PT-7.5M", params="7.5M", layers=6, hidden=256, hashp=64, active="4M", sv_dim=256,
        macro="50.0", sv_macro="48.7",
        types=["65.7", "39.7", "23.7", "61.4", "62.7", "51.2", "45.4"], sv_search=["46.2", "41.3"],
        tasks=["46.5", "56.1", "20.0", "84.7", "48.4", "51.5", "41.6", "49.1"],
        speed="80", latency="8.5", stage1="46.8", brtax="20.0",
        epyc=("**37**", "22", "**86**", "64", "**8.6**", "9.3", "**581**", "388"),
        lat_note="**One query at a time: the two backends are close** (PyTorch 8.6 ms, ONNX Runtime 9.3 ms).",
        pitch="The flagship DoZero: **50.0 on MTEB-BR with 7.5M parameters**. Scored as one model (MaxSim on the search tasks), "
              "no other model below 97M parameters scores higher except its 37.5M research-preview sibling; its single vector alone (48.7) also tops every earlier model below 97M.",
        pick="Pick it when you need one strong vector per text (any vector database, STS, dedup, classification), or the best search quality in the family.",
        ablation=[("KD teacher MoEdernColBERT-1.5M", "47.0"), ("KD teacher MoEdernColBERT-27M", "47.8"),
                  ("KD teacher MoEdernColBERT-115M", "47.4"), ("KD teacher Qwen3-8B cosines", "46.9"),
                  ("27M teacher + 70k synthetic pairs", "48.6"),
                  ("27M teacher + 431k synthetic pairs + hard negatives (**this model**)", "**50.0**")],
        ablation_note="The data was the bottleneck, not the teacher.",
    ),
}

ONNX_SECTION = """## CPU speed and ONNX

Speed on an AMD EPYC 7B12 (4 cores), PyTorch 2.15 through sentence-transformers `encode` against ONNX Runtime 1.32,
tokenization and mean pooling included, both backends in the same run (the family table above comes from a separate run
with more models; run-to-run differences are about 5%):

| Workload | PyTorch | ONNX Runtime |
|---|---|---|
| Passages (~130 tokens), batches of 32, 1 thread | {e[0]} /s | {e[1]} /s |
| Passages (~130 tokens), batches of 32, 4 threads | {e[2]} /s | {e[3]} /s |
| Queries, batches of 32, 4 threads | {e[6]} /s | {e[7]} /s |
| One query at a time, 4 threads | {e[4]} ms | {e[5]} ms |

- **Batches (indexing): use PyTorch.** On CPU, calls with ≥ 384 tokens compute only the 2 experts selected for each
  token instead of all 8 (since v1.1). That is ~2× faster than v1.0 and 1.3-1.7× faster than ONNX, with identical outputs.
- {lat_note} Both branches ship `onnx/model.onnx`, an fp32 export of the encoder whose outputs match PyTorch to 1e-5.
- **llama.cpp:** GGUF files (F16, Q8_0) are in [{repo_name}-GGUF](https://huggingface.co/{repo}-GGUF). They need a
  patched llama.cpp; the patch is on [GitHub](https://github.com/tardellirs/dozero-embed/tree/main/gguf).

```python
import numpy as np, onnxruntime as ort
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

repo = "{repo}"
tok = AutoTokenizer.from_pretrained(repo, revision="single-vector")
sess = ort.InferenceSession(hf_hub_download(repo, "onnx/model.onnx", revision="single-vector"))
enc = tok(["O Banco Central manteve a Selic."], padding=True, truncation=True, max_length=511, return_tensors="np")
hidden = sess.run(None, {{"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}})[0]
mask = enc["attention_mask"][..., None]
emb = (hidden * mask).sum(1) / mask.sum(1)           # mean pooling = the single-vector view
emb /= np.linalg.norm(emb, axis=1, keepdims=True)
```

With transformers < 4.58 and `optimum-onnx`, sentence-transformers can also load it directly with `backend="onnx"`.

"""

YAML = """---
license: apache-2.0
language:
- pt
library_name: sentence-transformers
pipeline_tag: sentence-similarity
tags:
- sentence-transformers
- feature-extraction
- colbert
- late-interaction
- multi-vector
- embeddings
- portuguese
- brazilian-portuguese
- retrieval
- distillation
- mixture-of-experts
- mteb-br
- dozero
datasets:
- tardellirs/DoZero-Distill-PT
- tardellirs/DoZero-Queries-PT
- HuggingFaceFW/fineweb-2
- PORTULAN/extraglue
---
"""


ARXIV = "https://arxiv.org/abs/2612.13444"
ARXIV_BADGE = (f'<a href="{ARXIV}"><img alt="arXiv: 2612.13444" src="https://img.shields.io/badge/arXiv-2612.13444-B31B1B?style=flat-square" '
               'style="display: inline-block; vertical-align: middle; margin: 2px;"/></a>')


def badge(label, msg, color):
    q = lambda s: s.replace("-", "--").replace("_", "__").replace(" ", "%20")
    return (f'<img alt="{label}: {msg}" src="https://img.shields.io/badge/{q(label)}-{q(msg)}-{color}?style=flat-square" '
            f'style="display: inline-block; vertical-align: middle; margin: 2px;"/>')


def card(k):
    m, o = M[k], M["7.5M" if k == "1.5M" else "1.5M"]
    tn = ["Class", "Clust", "Multi", "PairC", "STS", "Retr", "Rerank"]
    fam = []
    for kk in ("1.5M", "7.5M"):
        x = M[kk]
        name = f"**{x['repo'].split('/')[1]}** (this model)" if kk == k else f"[{x['repo'].split('/')[1]}](https://huggingface.co/{x['repo']})"
        fam.append(f"| {name} | {x['params']} | {x['layers']} × {x['hidden']} | {x['active']} | {x['macro']} | {x['sv_macro']} | {x['speed']} |")
    fam.append("| [DoZero-Embed-PT-37.5M](https://huggingface.co/tardellirs/DoZero-Embed-PT-37.5M) (research preview) | 37.5M | 8 × 400 | ~10.7M | 51.1 | 49.2 | 30 |")
    badges = " ".join([
        badge("MTEB-BR", m["macro"], ACCENT), badge("params", m["params"], "555"), badge("language", "pt-BR", "555"),
        badge("license", "Apache-2.0", "555"), badge("trained", "from scratch", ACCENT), ARXIV_BADGE,
    ])
    t = m["types"]
    onnx_section = ONNX_SECTION.format(e=m['epyc'], lat_note=m['lat_note'], repo=m['repo'], repo_name=m['repo'].split('/')[1])
    ab = "\n".join(f"| {a} | {b} |" for a, b in m["ablation"])
    return f"""{YAML}
<div align="center">
<img src="{LOGO}" alt="DoZero" width="820">
<h3>Tiny Portuguese embeddings, trained <i>do zero</i> (from scratch).</h3>
<p>{badges}</p>
<p><a href="https://arxiv.org/abs/2612.13444">Paper</a> · <a href="https://huggingface.co/spaces/tardellirs/DoZero">Live demo</a> · <a href="https://github.com/tardellirs/dozero-embed">Code</a> · <a href="https://huggingface.co/datasets/tardellirs/DoZero-Distill-PT">Distillation data</a> · <a href="https://huggingface.co/datasets/tardellirs/DoZero-Queries-PT">Synthetic queries</a> · <a href="https://huggingface.co/spaces/MTEB-BR/leaderboard">MTEB-BR leaderboard</a></p>
</div>

**{m['repo'].split('/')[1]}** is a {m['params']}-parameter Portuguese embedding model with **two views from one encoder**:

| View | Output | Use it for |
|---|---|---|
| **Multi-vector** (MaxSim / ColBERT) | one 128-d vector per token | search, reranking, RAG |
| **Single vector** (mean pooling) | one {m['sv_dim']}-d vector per text | classification, clustering, STS, dedup, any vector DB |

{m['pitch']}

## Highlights

- **Trained from scratch.** Random init, no pretrained weights; a Portuguese 16k tokenizer; distilled from Qwen3-Embedding-8B.
- **Tiny and fast.** {m['params']} parameters, about {m['active']} active per token (mixture-of-experts). On 4 CPU cores it embeds ~{m['speed']} passages per second, and one query takes ~{m['latency']} ms.
- **Search-grade quality.** Multi-vector retrieval nDCG@10 of {t[5]} on MTEB-BR, on par with multilingual-e5-small (118M, 50.7).
- **One checkpoint, two views.** The same encoder serves late-interaction search and classic single-vector tasks.

<div align="center">
<img src="{CHART}" alt="MTEB-BR Pareto frontier before and after DoZero" width="780">
</div>

## The DoZero family

| Model | Params | Layers × hidden | Active / token | MTEB-BR | Single vector only | CPU passages/s* |
|---|---|---|---|---|---|---|
{chr(10).join(fam)}

<sub>*One run for the three models: AMD EPYC 7B12, 4 cores, PyTorch 2.15 fp32 through sentence-transformers `encode` (tokenization and pooling included), ~130-token passages, batch 32; multilingual-e5-small does 22/s on the same machine. MTEB-BR = "single model" macro (see Results). The 37.5M is a research preview: +1.1 over the 7.5M at 2.6× the CPU cost.</sub>

{m['pick']}

## Quick start

**Easiest: the `dozero` package.** One install, both views, search included:

```bash
pip install git+https://github.com/tardellirs/dozero-embed
```

```python
from dozero import DoZero
m = DoZero("{m['params']}")
m.similarity("O Banco Central manteve a taxa Selic.", "A taxa básica de juros não mudou.")
m.search("onde tomar vacina contra gripe", ["A vacina da gripe está nos postos de saúde.", "O time venceu no domingo."], top_k=1)
```

There is also a `dozero` command (`dozero search "consulta" docs.txt`). With sentence-transformers directly:

**Search (multi-vector, MaxSim)** lives on the `main` branch. It needs sentence-transformers ≥ 6:

```python
from sentence_transformers import MultiVectorEncoder

model = MultiVectorEncoder("{m['repo']}", trust_remote_code=True)
queries = model.encode_query(["Qual é a alíquota do ISS para serviços de saúde?"])
docs = model.encode_document([
    "A alíquota do ISS varia de 2% a 5% conforme o município.",
    "O Banco Central manteve a taxa Selic.",
])
```

It also loads with [PyLate](https://github.com/lightonai/pylate) (`models.ColBERT("{m['repo']}", trust_remote_code=True)`, sentence-transformers 5.3).

- **Queries** get the `[Q] ` prefix and are expanded to 32 tokens.
- **Documents** get `[D] ` and are capped at 512 tokens.

**Everything else (single vector)** lives on the `single-vector` branch:

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("{m['repo']}", revision="single-vector", trust_remote_code=True)
emb = model.encode(["O Banco Central manteve a Selic.", "A Selic ficou estável."], normalize_embeddings=True)
print(emb @ emb.T)
```

**Usage notes:**

- **No instruction or prompt is needed.**
- **Tokenizer:** Portuguese 16k Unigram, NFC-normalized and lowercased, accents kept. Accentless text also works, because 15% of training inputs had their accents stripped.
- **Precision:** run in fp32.

{onnx_section}## Results on MTEB-BR

21 native Brazilian-Portuguese tasks (MTEB-BR, `por` v1). Per-task scores are from the official leaderboard run, where the single vector is the full entry and the MaxSim view is listed among the retrieval-only models. Macro = mean of the 7 task-type means. "Single model" routes the 8 search tasks to the multi-vector view and the other 13 to the single vector.

| Model | Params | Class | Clust | Multi | PairC | STS | Retr | Rerank | **Macro** |
|---|---|---|---|---|---|---|---|---|---|
| **This model** (single model) | **{m['params']}** | {t[0]} | {t[1]} | {t[2]} | {t[3]} | {t[4]} | **{t[5]}** | **{t[6]}** | **{m['macro']}** |
| This model, single vector only | {m['params']} | {t[0]} | {t[1]} | {t[2]} | {t[3]} | {t[4]} | {m['sv_search'][0]} | {m['sv_search'][1]} | {m['sv_macro']} |
| {o['repo'].split('/')[1]} (single model) | {o['params']} | {o['types'][0]} | {o['types'][1]} | {o['types'][2]} | {o['types'][3]} | {o['types'][4]} | {o['types'][5]} | {o['types'][6]} | {o['macro']} |
| DoZero-Embed-PT-37.5M (single model, research preview) | 37.5M | 66.4 | 41.5 | 23.9 | 61.6 | 63.0 | 53.1 | 47.8 | 51.1 |
| blink-latin-26M | 26.5M | | | | | | | | 47.9 |
| e5-small-v2 | 33M | | | | | | | | 45.9 |
| snowflake-arctic-embed-s | 33M | | | | | | | | 45.0 |
| all-MiniLM-L6-v2 | 23M | | | | | | | | 39.6 |
| potion-base-8M | 7.6M | | | | | | | | 36.4 |
| paraphrase-multilingual-MiniLM-L12-v2 | 118M | | | | | | | | 50.5 |
| multilingual-e5-small | 118M | 69.3 | 42.5 | 24.6 | 76.1 | 74.0 | 50.7 | 48.0 | 55.0 |

**Multi-vector view, per search task** (nDCG@10 for retrieval, MAP for reranking):

| Quati | JurisTCU | BRTaxQA | FaQuAD | MedPT | FaqBacen | QuatiReranking | JurisTCUReranking |
|---|---|---|---|---|---|---|---|
| {' | '.join(m['tasks'])} |

## Architecture

- **Encoder:** ModernBERT-style, with RoPE, pre-norm and grouped-query attention (4 heads, 2 KV heads). {m['layers']} layers, hidden size {m['hidden']}.
- **Feed-forward:** mixture-of-experts, 8 experts × 128, top-2 routing, plus a shared expert.
- **Embeddings:** a hash embedding over the 16k vocabulary ({m['hashp']} projections), so the vocabulary costs few parameters.
- **Heads:** a 128-d linear projection per token for MaxSim; mean pooling for the single vector.

The architecture code is MoEdernBERT from VAGO Solutions (Apache-2.0). **No pretrained weights are used:** every weight was trained from random initialization in this project.

## Training

All model training ran on a single cloud GPU; the query generation used an API. The full recipe, with exact commands, is in the
[code repository](https://github.com/tardellirs/dozero-embed/blob/main/docs/RECIPE.md), and both training sets are public:
[DoZero-Distill-PT](https://huggingface.co/datasets/tardellirs/DoZero-Distill-PT) (stage 1) and
[DoZero-Queries-PT](https://huggingface.co/datasets/tardellirs/DoZero-Queries-PT) (stage 2).

1. **Single-vector distillation** from Qwen/Qwen3-Embedding-8B, 12 epochs.
    - **Data:** 600k FineWeb-2 PT passages and 200k sentences, decontaminated against all 21 MTEB-BR sources (13-word shingles plus domain blocking).
    - **Losses:** 2·(1 − cos) to the teacher through a train-only projection, a relational KL, and 0.3 × MNRL on pairs.
    - **Result:** {m['stage1']} macro as a single vector.
2. **Synthetic search queries.**
    - **Generation:** ~576k queries for ~300k FineWeb-2 passages, written by Qwen4-35B-A3B (Apache-2.0). Each query is a question, a situation, keywords, or a topic.
    - **Filtering:** a round-trip check with Qwen3-Embedding-8B keeps a query only if its passage ranks top-3 out of 600k.
    - **Decontamination:** against MTEB-BR queries, by exact match, 6-word shingles, and embedding similarity.
    - **Result:** ~431k pairs, each with hard negatives mined from the Qwen3 top-64.
3. **Dual-view training**, 6 epochs on 548k pairs (117k original plus 431k synthetic). The single-vector losses stay on, and two losses are added:
    - **MaxSim MNRL** with 2 mined hard negatives per query, one from each rank band (2–10, 11–30, 31–64), masking false negatives by teacher score.
    - **KL** to the MaxSim scores of VAGOsolutions/SauerkrautLM-MoEdernColBERT-27M, with temperature calibrated to a fixed target entropy.

**Ablations** (single model, MTEB-BR):

| Setup | Macro |
|---|---|
{ab}

{m['ablation_note']} Final checkpoints, teacher and data were chosen on an external Portuguese dev set (tasks outside MTEB-BR) and held-out synthetic queries; the base hyperparameters come from an earlier project tuned on MTEB-BR.

## Limitations

- **Rare-domain vocabulary is the weak spot:** for example BRTaxQA (tax law) at {m['brtax']}, and MedPT clustering.
- **Portuguese only.**
- **Routing assumption:** the single-model score assumes search goes to the multi-vector view.
- **Index size:** a multi-vector index stores one 128-d vector per token, so it is larger than a single-vector index.

## License and credits

Apache-2.0.

- **Architecture code:** MoEdernBERT by VAGO Solutions.
- **Teachers:** Qwen3-Embedding-8B (Qwen team) and SauerkrautLM-MoEdernColBERT-27M (VAGO Solutions).
- **Query generator:** Qwen4-35B-A3B.
- **Data:** FineWeb-2 (ODC-By) and ExtraGLUE (MIT).
- **Benchmark:** MTEB-BR.

```bibtex
@misc{{dozero2026,
  title         = {{DoZero: Tiny Portuguese Embedding Models Trained from Scratch}},
  author        = {{Tardelli Ronan Coelho Stekel}},
  year          = {{2026}},
  eprint        = {{2612.13444}},
  archivePrefix = {{arXiv}},
  primaryClass  = {{cs.CL}},
  url           = {{https://arxiv.org/abs/2612.13444}}
}}
```
"""


if __name__ == "__main__":
    for k in M:
        open(f"{H}/README_{k}.md", "w").write(card(k))
        print("wrote", f"{H}/README_{k}.md")
