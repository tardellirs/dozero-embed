"""Qwen3-Embedding-8B teacher embeddings (no instruction) for data/texts.jsonl, saved in blocks
data/teacher_parts/part_XXXX.npy (fp16, 8192 texts each); existing blocks are skipped (resumable)."""
import json, os, time, numpy as np
from sentence_transformers import SentenceTransformer
D = os.environ.get("DATA_DIR", "data"); P = f"{D}/teacher_parts"; os.makedirs(P, exist_ok=True)
texts = [json.loads(l)["text"] for l in open(f"{D}/texts.jsonl")]
kw = {"dtype": "bfloat16", "attn_implementation": os.environ.get("ATTN", "kernels-community/flash-attn2"), "use_kernels": True}
m = SentenceTransformer("Qwen/Qwen3-Embedding-8B", model_kwargs=kw, device="cuda")
m.max_seq_length = 256
print("attn", m[0].auto_model.config._attn_implementation, "n", len(texts), flush=True)
t0 = time.time(); B = 8192
for k, i in enumerate(range(0, len(texts), B)):
    f = f"{P}/part_{k:04d}.npy"
    if os.path.exists(f):
        continue
    e = m.encode(texts[i:i + B], batch_size=128, normalize_embeddings=True, convert_to_numpy=True)
    np.save(f + ".tmp.npy", e.astype(np.float16)); os.replace(f + ".tmp.npy", f)
    print(f"{i + len(e):,}/{len(texts):,} {(time.time()-t0)/60:.1f} min", flush=True)
print("DONE", (time.time() - t0) / 60, "min", flush=True)
