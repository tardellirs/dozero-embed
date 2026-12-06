"""Qwen3-Embedding-8B (no instruction, same settings as teacher_texts.py) for both sides of data/pairs.jsonl.
Saves data/qwen_pairs.npz with A, B (fp16, normalized), aligned with the pairs.jsonl lines."""
import json, os, time, numpy as np
from sentence_transformers import SentenceTransformer
D = os.environ.get("DATA_DIR", "data")
P = [json.loads(l) for l in open(f"{D}/pairs.jsonl")]
uniq = sorted(set([p["a"] for p in P] + [p["b"] for p in P]), key=len)  # length-sorted: fewer pad tokens
pos = {t: i for i, t in enumerate(uniq)}
kw = {"dtype": "bfloat16", "attn_implementation": os.environ.get("ATTN", "kernels-community/flash-attn2"), "use_kernels": True}
m = SentenceTransformer("Qwen/Qwen3-Embedding-8B", model_kwargs=kw, device="cuda"); m.max_seq_length = 256
print("pairs", len(P), "unique texts", len(uniq), flush=True); t0 = time.time()
E = m.encode(uniq, batch_size=128, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False).astype(np.float16)
A = E[[pos[p["a"]] for p in P]]; B = E[[pos[p["b"]] for p in P]]
np.savez(f"{D}/qwen_pairs.npz", A=A, B=B)
print("DONE", A.shape, f"{(time.time()-t0)/60:.1f} min", "diag cos mean", float((A.astype(np.float32) * B.astype(np.float32)).sum(1).mean()), flush=True)
