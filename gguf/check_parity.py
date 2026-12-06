"""Compare llama.cpp (GGUF) embeddings with sentence-transformers for the same texts.

  llama-embedding -m DoZero-Embed-PT-7.5M-F16.gguf -f texts.txt --pooling mean --embd-normalize 2 \
      --embd-output-format array -c 8192 -b 8192 -ub 8192 > gguf_out.json
  python check_parity.py texts.txt gguf_out.json 7.5M
texts.txt: one text per line. Prints min / mean cosine (1.0 = identical)."""
import json, sys
import numpy as np
from sentence_transformers import SentenceTransformer

texts_file, out_file, size = sys.argv[1], sys.argv[2], sys.argv[3]
texts = [l.rstrip("\n") for l in open(texts_file, encoding="utf-8") if l.strip()]
ref = SentenceTransformer(f"tardellirs/DoZero-Embed-PT-{size}", revision="single-vector", trust_remote_code=True,
                          device="cpu").encode(texts, normalize_embeddings=True)
g = np.array(json.load(open(out_file)), dtype=np.float32)
g /= np.linalg.norm(g, axis=1, keepdims=True)
c = (g * ref).sum(1)
print(f"{len(texts)} texts | cosine min {c.min():.5f} mean {c.mean():.6f}")
