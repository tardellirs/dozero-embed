"""Stage-1 training data (texts + pairs), decontaminated against MTEB-BR (por, v1).

1. Every text of every MTEB-BR source dataset (all configs/splits/string columns) -> set of 13-word shingle hashes.
2. FineWeb-2 por_Latn (streaming): drop blocked domains, cut each doc into chunks of <= ~100 words,
   drop chunks sharing any 13-word shingle with MTEB-BR, keep N_TEXTS chunks.
3. Pairs: PORTULAN/extraglue pt-BR train splits (stsb >= 4.0, mrpc=1, rte entailment, qnli entailment)
   + pseudo-pairs from FineWeb-2 (first sentence -> rest of chunk). Also shingle-filtered.
Outputs data/texts.jsonl and data/pairs.jsonl."""
import hashlib, json, os, re, sys
from urllib.parse import urlparse
import mteb
from datasets import get_dataset_config_names, load_dataset

OUT = os.environ.get("DATA_DIR", "data"); os.makedirs(OUT, exist_ok=True)
N_TEXTS = int(os.environ.get("N_TEXTS", "300000"))
N_PSEUDO = int(os.environ.get("N_PSEUDO", "60000"))
BLOCK = ("tcu.gov.br", "bcb.gov.br", "receita.fazenda.gov.br", "gov.br/receitafederal", "planalto.gov.br",
         "pt.stackoverflow.com", "stackoverflow.com", "wikipedia.org", "scielo", "instagram.com")
W = re.compile(r"\w+", re.UNICODE)


def shingles(text, n=13):
    w = W.findall(text.lower())
    return {int(hashlib.blake2b(" ".join(w[i:i + n]).encode(), digest_size=8).hexdigest(), 16)
            for i in range(max(0, len(w) - n + 1))}


def walk_strings(ds):
    for col, feat in ds.features.items():
        if getattr(feat, "dtype", None) == "string":
            for v in ds[col]:
                if v:
                    yield v
        elif hasattr(feat, "feature") or isinstance(feat, (list, dict)):
            for v in ds[col]:
                for s in (v if isinstance(v, list) else [v]):
                    if isinstance(s, str) and s:
                        yield s


# 1) MTEB-BR shingles
bad = set(); n_eval = 0
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "6_eval"))
from mteb_br import mteb_br_tasks
for t in mteb_br_tasks():
    path, rev = t.metadata.dataset["path"], t.metadata.dataset.get("revision")
    try:
        cfgs = get_dataset_config_names(path, revision=rev)
    except Exception:
        cfgs = [None]
    loaded = 0
    for c in cfgs:
        try:
            dd = load_dataset(path, c, revision=rev); loaded += 1
        except Exception as e:  # one config can fail (e.g. a gated subset); a task with no loadable config aborts below
            print("skip", path, c, repr(e)[:120], flush=True); continue
        for split in dd:
            for s in walk_strings(dd[split]):
                bad |= shingles(s); n_eval += 1
    assert loaded, f"no config of {path} could be loaded: decontamination would be incomplete"
    print(f"{t.metadata.name}: {len(bad):,} shingles so far", flush=True)
print(f"eval texts {n_eval:,}, shingles {len(bad):,}", flush=True)


def clean(text):
    return not (shingles(text) & bad)


# 2) FineWeb-2 chunks
fw = load_dataset("HuggingFaceFW/fineweb-2", "por_Latn", split="train", streaming=True)
texts, pseudo = [], []
seen_docs = dropped_dom = dropped_contam = 0
for doc in fw:
    seen_docs += 1
    url = (doc.get("url") or "").lower()
    if any(b in url for b in BLOCK):
        dropped_dom += 1; continue
    words = doc["text"].split()
    for i in range(0, min(len(words), 400), 100):
        chunk = " ".join(words[i:i + 100])
        if len(chunk) < 80:
            continue
        if not clean(chunk):
            dropped_contam += 1; continue
        texts.append(chunk)
        if len(pseudo) < N_PSEUDO and i == 0:
            m = re.match(r"(.{30,200}?[.!?])\s+(.{100,})", chunk)
            if m:
                pseudo.append({"a": m.group(1), "b": m.group(2), "src": "fineweb_pseudo"})
    if len(texts) >= N_TEXTS:
        break
print(f"fineweb docs {seen_docs:,} dropped_domain {dropped_dom:,} dropped_contam {dropped_contam:,} kept {len(texts):,}", flush=True)
with open(f"{OUT}/texts.jsonl", "w") as f:
    for t in texts[:N_TEXTS]:
        f.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")

# 3) ExtraGLUE pt-BR pairs
pairs = []
def add(a, b, src):
    if a and b and clean(a) and clean(b):
        pairs.append({"a": a, "b": b, "src": src})
for r in load_dataset("PORTULAN/extraglue", "stsb_pt-BR", split="train"):
    if r["label"] >= 4.0: add(r["sentence1"], r["sentence2"], "stsb")
for r in load_dataset("PORTULAN/extraglue", "mrpc_pt-BR", split="train"):
    if r["label"] == 1: add(r["sentence1"], r["sentence2"], "mrpc")
for r in load_dataset("PORTULAN/extraglue", "rte_pt-BR", split="train"):
    if r["label"] == 0: add(r["premise"], r["hypothesis"], "rte")
for r in load_dataset("PORTULAN/extraglue", "qnli_pt-BR", split="train"):
    if r["label"] == 0: add(r["question"], r["sentence"], "qnli")
pairs += pseudo
from collections import Counter
print("pairs", len(pairs), Counter(p["src"] for p in pairs), flush=True)
with open(f"{OUT}/pairs.jsonl", "w") as f:
    for p in pairs:
        f.write(json.dumps(p, ensure_ascii=False) + "\n")
print("DONE", flush=True)
