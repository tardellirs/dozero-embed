"""CPU test of filter_and_mine.py on tiny fake data (random vectors, --fake 1): runs every stage end to end and checks the outputs.
Usage: python3 test_filter_and_mine.py"""
import json, os, random, subprocess, sys, tempfile
import numpy as np
here = os.path.dirname(os.path.abspath(__file__)); d = tempfile.mkdtemp(prefix="filt_mine_test_"); rng = random.Random(0); nr = np.random.default_rng(0)
V = [f"w{k}" for k in range(3000)]; N, D = 1200, 64
texts = [" ".join(rng.choice(V) for _ in range(60)) for _ in range(N)]
texts[500] = texts[500].upper()                       # all-caps chunk -> chunk_caps
T = nr.standard_normal((N, D)).astype(np.float32)
for i in range(0, N, 4):                              # documents of 4 consecutive chunks: neighbours are close (would steal rank 1)
    for k in range(1, 4): T[i + k] = T[i] + 0.5 * nr.standard_normal(D)   # cos ~0.89: below the near-dup threshold, so only the +-3 window excludes them
T[900] = T[40]; texts[900] = texts[40]                # exact duplicate far away -> near-dup exclusion
T /= np.linalg.norm(T, axis=1, keepdims=True)
os.makedirs(f"{d}/teacher_parts")
for k in range(0, N, 512): np.save(f"{d}/teacher_parts/part_{k // 512:04d}.npy", T[k:k + 512].astype(np.float16))
open(f"{d}/texts.jsonl", "w").write("".join(json.dumps({"text": t}) + "\n" for t in texts))
hold = set(i for i in random.Random(1234).sample(range(800000), 2048) if i < N)
def q(n, pre="q"): return " ".join(f"{pre}{rng.randrange(10**6)}" for _ in range(n))
sel = [i for i in range(N) if i not in hold]; rng.shuffle(sel); dev = sel[:60]; tr = sel[60:700]
if 40 not in tr: tr.append(40)
if 500 not in tr: tr.append(500)
recs = []
for i in dev + tr:
    w = texts[i].split(); ty = rng.choice([["pergunta", "palavras"], ["situacao", "palavras"], ["pergunta", "situacao"], ["pergunta", "assunto"]])
    n = {"pergunta": 9, "situacao": 16, "palavras": 5, "assunto": 7}
    recs.append({"i": i, "split": "dev" if i in dev else "train", "dom": "", "types": ty, "skip": False, "q": [q(n[ty[0]]) + " " + w[3], q(n[ty[1]])]})
devs = set(dev)
t = [r for r in recs if r["split"] == "train" and r["i"] not in (40, 500) and not any((r["i"] + k) in devs for k in range(-3, 4))]
t[0]["skip"] = True; t[0]["q"] = []                                        # chunk_skip_llm
t[1]["q"] = ["só uma"]                                                     # chunk_invalid_json
t[2]["q"][0] = " ".join(texts[t[2]["i"]].split()[5:12])                    # copy_run
t[3]["types"] = ["pergunta", "palavras"]; t[3]["q"] = [q(9), q(14)]        # form_len (palavras with 14 words)
t[4]["q"][0] = "o que o autor diz sobre " + q(4)                           # form_meta
t[5]["types"][0] = t[6]["types"][0] = "pergunta"; t[5]["q"][0] = t[6]["q"][0] = "Qual é a consulta genérica repetida aqui?"  # dedup_generic
t[7]["types"][0] = "pergunta"; t[7]["q"][0] = "Qual o prazo da consulta de teste do benchmark?"                              # decont1_exact
t[8]["types"][0] = "situacao"; t[8]["q"][0] = "Preciso saber sobre " + "imposto devido na venda de imóvel rural herdado" + " " + q(6)  # decont2
open(f"{d}/gen.jsonl", "w").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs))
bench = [{"task": "FakeRetrieval", "kind": "query", "text": "qual o prazo da consulta de teste do benchmark"},
         {"task": "FakeRetrieval", "kind": "query", "text": "Como calcular o imposto devido na venda de imóvel rural herdado no Brasil?"},
         {"task": "FakeSTS", "kind": "other", "text": "uma frase qualquer de sts"}]
open(f"{d}/bench.jsonl", "w").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in bench))
cmd = [sys.executable, f"{here}/../pipeline/4_synthetic_queries/filter_and_mine.py", "--gen", f"{d}/gen.jsonl", "--texts", f"{d}/texts.jsonl", "--teacher_parts", f"{d}/teacher_parts",
       "--out_dir", f"{d}/out", "--tag", "t", "--fake", "1", "--device", "cpu", "--bench", f"{d}/bench.jsonl", "--instr_n", "300", "--topk", "64", "--sbs", "128"]
r = subprocess.run(cmd, capture_output=True, text=True); print(r.stdout[-3500:]); print(r.stderr[-2000:])
assert r.returncode == 0 and "DONE" in r.stdout
rep = json.load(open(f"{d}/out/filt_t_report.json")); dr = rep["drop"]
for k in ("chunk_skip_llm", "chunk_invalid_json", "chunk_caps", "copy_run", "form_len", "form_meta", "decont1_exact", "decont2_shingle6"): assert dr.get(k, 0) >= 1, (k, dr)
assert dr["dedup_generic"] == 2, dr
P = [json.loads(l) for l in open(f"{d}/out/pairs_t.jsonl")]; z = np.load(f"{d}/out/qwen_pairs_t.npz"); Dv = [json.loads(l) for l in open(f"{d}/out/dev_syn_t.jsonl")]
assert len(P) == len(z["A"]) == len(z["pos"]) > 300 and str(z["mode"]) in ("none", "query")
for j, p in enumerate(P):
    assert p["b"] == texts[p["pos"]] and p["pos"] == int(z["pos"][j]) and p["src"].startswith("syn_") and 1 <= p["rank"] <= 3
    assert p["pos"] not in hold and p["pos"] not in devs and not any((p["pos"] + k) in devs for k in range(-3, 4)), "dev/holdout leak"
    ng = [x for x in p["neg"] if x >= 0]; assert len(p["neg"]) == len(p["neg_s"]) == 64 and len(set(ng)) == len(ng)
    assert all(abs(x - p["pos"]) > 3 for x in ng), "same-document chunk mined as negative"
    assert not (set(ng) & (hold | devs)), "holdout/dev chunk mined as negative"
    assert all(texts[x] != p["b"] for x in ng), "duplicate of the positive mined as negative"
    assert all(p["neg_s"][k] >= p["neg_s"][k + 1] - 1e-6 for k in range(len(ng) - 1))
    v = z["A"][j].astype(np.float32); assert abs(float(v @ T[p["pos"]]) - p["pos_s"]) < 5e-3
p40 = [p for p in P if p["pos"] == 40]; assert all(900 not in p["neg"] for p in p40)
# ranks against an independent brute-force computation (same-document window + near-duplicates excluded)
Ex = [json.loads(l) for l in open(f"{d}/out/pairs_t_extra.jsonl")]; zd = np.load(f"{d}/out/qwen_dev_t.npz"); T16 = T.astype(np.float16).astype(np.float32)
def brute(v, pos):
    s = T16 @ v; ex = (np.abs(np.arange(N) - pos) <= 3) | (T16 @ T16[pos] >= 0.92); return 1 + int(((s > s[pos]) & ~ex).sum())
bad = sum(brute(z["A"][j].astype(np.float32), p["pos"]) != p["rank"] for j, p in enumerate(P)) + sum(brute(zd["A"][j].astype(np.float32), p["pos"]) != p["rank"] for j, p in enumerate(Dv))
assert bad <= 0.01 * (len(P) + len(Dv)), f"{bad} ranks differ from brute force"   # fp ties only
assert all(3 < p["rank"] <= 20 for p in Ex) and len(Ex) > 0, len(Ex)
nowin = np.mean([1 + int(((T16 @ z["A"][j].astype(np.float32)) > p["pos_s"] + 1e-4).sum()) <= 3 for j, p in enumerate(P)])
print(f"brute-force rank mismatches {bad}; kept pairs that would ALSO pass without the exclusions: {nowin:.3f}; extra {len(Ex)}")
assert all(x["pos"] in devs for x in Dv) and len(Dv) > 60
assert 0.5 < rep["round_trip"]["ALL"]["top3"] < 1.0, rep["round_trip"]
print("TEST OK |", len(P), "train pairs,", len(Dv), "dev pairs | drops", dr, "| dir", d)
