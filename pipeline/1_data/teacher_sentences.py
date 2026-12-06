"""Short-sentence teacher set: sentences (5-40 words) split from the clean FineWeb chunks + unique sentences of the pairs.
-> data/sent.jsonl and data/sent_parts/part_XXXX.npy (Qwen3-Embedding-8B, no instruction, normalized, fp16)."""
import json, os, random, re, time, numpy as np
from sentence_transformers import SentenceTransformer
D = os.environ.get("DATA_DIR", "data"); P = f"{D}/sent_parts"; os.makedirs(P, exist_ok=True)
N = int(os.environ.get("N_SENT", "200000"))
if not os.path.exists(f"{D}/sent.jsonl"):
    random.seed(0); sents = set()
    for l in open(f"{D}/pairs.jsonl"):
        p = json.loads(l)
        for s in (p["a"], p["b"]):
            if 3 <= len(s.split()) <= 60: sents.add(s.strip())
    pair_n = len(sents)
    for l in open(f"{D}/texts.jsonl"):
        for s in re.split(r"(?<=[.!?])\s+", json.loads(l)["text"]):
            if 5 <= len(s.split()) <= 40: sents.add(s.strip())
        if len(sents) >= N: break
    sents = sorted(sents); random.shuffle(sents); sents = sents[:N]
    with open(f"{D}/sent.jsonl", "w") as f:
        for s in sents: f.write(json.dumps({"text": s}, ensure_ascii=False) + "\n")
    print("sentences", len(sents), "from pairs", pair_n, flush=True)
texts = [json.loads(l)["text"] for l in open(f"{D}/sent.jsonl")]
m = SentenceTransformer("Qwen/Qwen3-Embedding-8B", model_kwargs={"dtype": "bfloat16", "attn_implementation": "kernels-community/flash-attn2", "use_kernels": True}, device="cuda")
m.max_seq_length = 96
t0 = time.time(); B = 16384
for k, i in enumerate(range(0, len(texts), B)):
    f = f"{P}/part_{k:04d}.npy"
    if os.path.exists(f): continue
    e = m.encode(texts[i:i + B], batch_size=256, normalize_embeddings=True, convert_to_numpy=True)
    np.save(f + ".tmp.npy", e.astype(np.float16)); os.replace(f + ".tmp.npy", f)
    print(f"{i + len(e):,}/{len(texts):,} {(time.time()-t0)/60:.1f} min", flush=True)
print("DONE", (time.time() - t0) / 60, "min", flush=True)
