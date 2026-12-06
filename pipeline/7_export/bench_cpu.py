"""CPU speed of DoZero models: PyTorch vs ONNX fp32 vs ONNX int8, 1 and 4 threads. Encoder + mean pooling, tokenization included.
Each model dir is a single-vector dir with onnx/model.onnx and onnx/model_qint8.onnx (see export_onnx.py).
Passages come from --texts (jsonl with "text"); queries from --queries (jsonl with a "q" list, e.g. a generate_queries.py file),
or, without it, the first sentence of each passage.
Usage: bench_cpu.py OUT.json --model 1.5M=export/sv-1.5M --model 7.5M=export/sv-7.5M --texts data/texts.jsonl [--queries r2/gen_r2.jsonl]"""
import json, sys, time, platform, os, numpy as np, torch, onnxruntime as ort
from transformers import AutoModel, AutoTokenizer
import argparse
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--model", action="append", required=True, help="NAME=DIR")
ap.add_argument("--texts", required=True); ap.add_argument("--queries", default="")
A = ap.parse_args()
T = [json.loads(l)["text"] for _, l in zip(range(700), open(A.texts))]
Q = []
if A.queries:
    for l in open(A.queries):
        Q += json.loads(l).get("q") or []
        if len(Q) >= 512: break
else:
    Q = [t.split(". ")[0][:200] for t in T]
Q = (Q * (512 // max(1, len(Q)) + 1))[:512]
chunks = T[:256]; docs = [" ".join(T[i:i + 3]) for i in range(0, 3 * 128, 3)]
SETS = [("queries_bs32", Q[:512], 32, 64), ("passages_bs32", chunks, 32, 512), ("docs_bs16", docs, 16, 512), ("latency_bs1", Q[:100], 1, 64)]

def runner(kind, path, threads):
    if kind == "torch":
        torch.set_num_threads(threads)
        m = AutoModel.from_pretrained(path, trust_remote_code=True).eval()
        def f(ids, am):
            with torch.inference_mode():
                return m(input_ids=ids, attention_mask=am).last_hidden_state.numpy()
        return f
    so = ort.SessionOptions(); so.intra_op_num_threads = threads; so.inter_op_num_threads = 1
    s = ort.InferenceSession(f"{path}/onnx/{'model.onnx' if kind == 'onnx_fp32' else 'model_qint8.onnx'}", so, providers=["CPUExecutionProvider"])
    return lambda ids, am: s.run(None, {"input_ids": ids.numpy(), "attention_mask": am.numpy()})[0]

def run(f, tok, texts, bs, ml):
    t0 = time.perf_counter(); n = 0
    for i in range(0, len(texts), bs):
        e = tok(texts[i:i + bs], padding=True, truncation=True, max_length=ml, return_tensors="pt")
        h = f(e["input_ids"], e["attention_mask"]); m = e["attention_mask"].numpy()[..., None]
        _ = (h * m).sum(1) / m.sum(1); n += int(m.sum())
    return time.perf_counter() - t0, n

res = {"cpu": platform.processor() or open("/proc/cpuinfo").read().split("model name")[1].split("\n")[0].strip(": \t"),
       "nproc": os.cpu_count(), "torch": torch.__version__, "onnxruntime": ort.__version__, "rows": []}
print(res["cpu"], res["nproc"], flush=True)
for size, path in (m.split("=", 1) for m in A.model):
    tok = AutoTokenizer.from_pretrained(path)
    for threads in (1, 4):
        for kind in ("torch", "onnx_fp32", "onnx_int8"):
            f = runner(kind, path, threads)
            run(f, tok, Q[:64], 32, 64); run(f, tok, chunks[:32], 32, 512)  # warmup
            for name, texts, bs, ml in SETS:
                dt, n = min((run(f, tok, texts, bs, ml) for _ in range(3)), key=lambda x: x[0])
                row = {"size": size, "threads": threads, "backend": kind, "set": name, "texts_per_s": round(len(texts) / dt, 1),
                       "ms_per_text": round(1000 * dt / len(texts), 3), "tokens_per_text": round(n / len(texts))}
                res["rows"].append(row); print(row, flush=True)
json.dump(res, open(A.out, "w"), indent=1)
print("BENCH DONE")
