"""Calibrate --kd_temp for train_dual_view.py: the temperature of a live ColBERT teacher on the Q x [positives + mined negatives] matrix.
Rule: the tempered teacher target must have the mean entropy of the MoEdernColBERT-1.5M target ON THE SAME MATRICES.
Batches are built like train_dual_view.py builds them: BS random pairs (rank <= MAX_RANK), per query one mined negative per rank band (bands in
random order), documents deduplicated by text. The matrix is scored ONCE with the K=2 documents; the hn0 / hn1 formats are column subsets
(a MaxSim score does not depend on the other documents), so the three temperatures come from the same queries:
  hn0 = positives only (deduplicated) | hn1 = + first sampled band | hn2 = + second sampled band
Usage: calibrate_kd_temp.py name=colbert_dir [...]      e.g.  DATA=data_r2 REF=models/colbert-1.5M OUT=results/calib calibrate_kd_temp.py 27=models/colbert-27M
Writes OUT/kd_temp_<name>_hn<K>.txt (K = 0, 1, 2) and OUT/calib.json.
Env: DATA (dir with pairs.jsonl + texts.jsonl), PAIRS, REF (dir of VAGOsolutions/SauerkrautLM-MoEdernColBERT-1.5M), OUT, NB (40 batches), BS (128), DEV (cuda), MAX_RANK (3), STRATA, DOCLEN (180)."""
import json, os, random, sys, numpy as np, torch, torch.nn.functional as F
from pylate import models as plm
X = os.path.expanduser; E = os.environ.get; D = X(E("DATA", "data_r2")); dev = E("DEV", "cuda"); OUT = X(E("OUT", "results/calib")); os.makedirs(OUT, exist_ok=True)
NB, BS, MR, DOCLEN = int(E("NB", "40")), int(E("BS", "128")), int(E("MAX_RANK", "3")), int(E("DOCLEN", "180"))
STRATA = [(int(x.split("-")[0]) - 2, int(x.split("-")[1]) - 2) for x in E("STRATA", "2-10,11-30,31-64").split(",")]  # rank r = neg[r-2]
rng = random.Random(0); KS = (0, 1, 2)
texts = [json.loads(l)["text"] for l in open(f"{D}/texts.jsonl")]
P = [p for p in (json.loads(l) for l in open(X(E("PAIRS", f"{D}/pairs.jsonl")))) if p.get("rank", 0) <= MR]
print("pairs", len(P), "with neg", sum(1 for p in P if "neg" in p), flush=True)
def batch():
    """queries, documents (dedup by text), target column per query, mined negatives as (query, column, k) with k = 0 first band, 1 second."""
    pb = rng.sample(P, BS); col, ds = {}, []
    def add(t):
        if t not in col: col[t] = len(ds); ds.append(t)
        return col[t]
    tgt = [add(p["b"]) for p in pb]; own = []
    for q, p in enumerate(pb):
        ng = p.get("neg")
        if ng is None: continue
        picks = []
        for k, s in enumerate(rng.sample(range(len(STRATA)), min(2, len(STRATA)))):
            lo, hi = STRATA[s]; cand = [j for j in range(lo, min(hi, len(ng) - 1) + 1) if 0 <= ng[j] < len(texts) and j not in picks]
            if cand: j = rng.choice(cand); picks.append(j); own.append((q, add(texts[ng[j]]), k))
    return [p["a"] for p in pb], ds, tgt, own, [p.get("src", "?") for p in pb]
B = [batch() for _ in range(NB)]
print(f"batches {NB} x {BS} queries; mean docs hn2 {np.mean([len(b[1]) for b in B]):.1f}; queries with mined negatives {np.mean([len({q for q, _, _ in b[3]}) for b in B]) / BS:.1%}", flush=True)

def scores(d):
    t = plm.ColBERT(X(d), device=dev, trust_remote_code=True).eval(); t.document_length = DOCLEN; S = []
    def emb(txts, q):
        out = []
        for i in range(0, len(txts), 128):
            f = {k: v.to(dev) for k, v in t.tokenize(txts[i:i + 128], is_query=q).items()}
            e = F.normalize(t(f)["token_embeddings"].float(), dim=-1)
            if q: m = torch.ones(e.shape[:2], device=dev)
            else:
                m = f["attention_mask"].float()
                if getattr(t, "skiplist", None): m = m * (~torch.isin(f["input_ids"], torch.tensor(sorted(t.skiplist), device=dev))).float()
            out.append((e, m))
        return out
    with torch.no_grad():
        for qs, ds, _, _, _ in B:
            qe = emb(qs, True)[0][0]
            S.append(torch.cat([torch.einsum("qid,cjd->qcij", qe, de).masked_fill(dm[None, :, None, :] == 0, -1e4).max(-1).values.sum(-1) for de, dm in emb(ds, False)], 1).cpu())
    del t; return S

def fmt(S, K):
    """[(scores [Q, cols of the hn-K format], target column, bool mask of each query's own mined negatives)]"""
    out = []
    for s, (_, ds, tgt, own, _) in zip(S, B):
        cols = sorted(set(tgt) | {c for _, c, k in own if k < K}); pos = {c: i for i, c in enumerate(cols)}
        M = torch.zeros(len(tgt), len(cols), dtype=torch.bool)
        for q, c, k in own:
            if k < K and c != tgt[q]: M[q, pos[c]] = True
        out.append((s[:, cols], torch.tensor([pos[c] for c in tgt]), M))
    return out
def stats(Fm, k=1.0):
    h, p, a, m, n = [], [], [], [], []
    for s, tg, M in Fm:
        q = F.softmax(s * k, -1); ar = torch.arange(len(tg))
        h.append(float(-(q * torch.log(q + 1e-12)).sum(-1).mean())); p.append(float(q[ar, tg].mean())); a.append(float((s.argmax(-1) == tg).float().mean()))
        m.append(float((q * M).sum(-1).mean())); n.append(s.shape[1])
    return {"entropy": float(np.mean(h)), "p_pos": float(np.mean(p)), "top1": float(np.mean(a)), "mined_mass": float(np.mean(m)), "docs": float(np.mean(n))}
def solve(Fm, target):  # multiplier k such that entropy(softmax(k * S)) == target (the entropy decreases with k)
    lo, hi = 1e-3, 1e3
    for _ in range(60):
        mid = (lo * hi) ** 0.5
        if stats(Fm, mid)["entropy"] > target: lo = mid
        else: hi = mid
    return (lo * hi) ** 0.5

rep = {"data": D, "pairs": len(P), "nb": NB, "bs": BS, "ref": {}, "teachers": {}}
ref = scores(E("REF", "models/colbert-1.5M"))
for K in KS:
    rep["ref"][f"hn{K}"] = r = stats(fmt(ref, K))
    print(f"REF VAGO-1.5M hn{K}: docs {r['docs']:.0f} entropy {r['entropy']:.3f} p(pos) {r['p_pos']:.3f} top1 {r['top1']:.3f} mined_mass {r['mined_mass']:.3f}", flush=True)
for arg in sys.argv[1:]:
    n, d = arg.split("=", 1); S = scores(d); rep["teachers"][n] = {}
    for K in KS:
        Fm = fmt(S, K); raw = stats(Fm); k = solve(Fm, rep["ref"][f"hn{K}"]["entropy"]); cal = stats(Fm, k)
        rep["teachers"][n][f"hn{K}"] = {"kd_temp": round(1 / k, 3), "raw": raw, "tempered": cal}
        print(f"TEACHER {n} hn{K}: raw entropy {raw['entropy']:.3f} p(pos) {raw['p_pos']:.3f} top1 {raw['top1']:.3f} | --kd_temp {1/k:.3f} -> "
              f"entropy {cal['entropy']:.3f} p(pos) {cal['p_pos']:.3f} mined_mass {cal['mined_mass']:.3f}", flush=True)
        open(f"{OUT}/kd_temp_{n}_hn{K}.txt", "w").write(f"{1/k:.3f}")
json.dump(rep, open(f"{OUT}/calib.json", "w"), indent=1)
print("CALIB DONE", flush=True)
