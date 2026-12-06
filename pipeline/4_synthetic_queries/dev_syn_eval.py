"""dev_syn: rerank the synthetic dev queries (chunks reserved by select_chunks.py, never trained on, never a mined negative) against their
origin chunk + the mined Qwen negatives of filter_and_mine.py (up to 64). Both views of a dual-view student. Not MTEB-BR, not a model-selection
set of the benchmark: it answers "do the synthetic queries improve on unseen chunks".
Caveat: some of the mined negatives are true answers (false negatives); the same for every model, so only compare models.
Usage: dev_syn_eval.py DEV_SYN.jsonl TEXTS.jsonl STUDENT_DIR [STUDENT_DIR ...]
Env: DEVSYN_N (2000 queries, fixed sample), MAXRANK (3: dev pairs whose Qwen round-trip rank is <= this), DOCLEN (180, as in training), DEV (cuda), OUT (results/resS)
Prints DEVSYN <name> ... and writes OUT/<name>.json with mv/sv top1 + mrr10 (overall and by src)."""
import collections, json, os, random, sys, time, torch, torch.nn.functional as F
X = os.path.expanduser; E = os.environ.get; dev = E("DEV", "cuda"); OUT = X(E("OUT", "results/resS")); os.makedirs(OUT, exist_ok=True)
texts = [json.loads(l)["text"] for l in open(X(sys.argv[2]))]
P = [p for p in (json.loads(l) for l in open(X(sys.argv[1]))) if p["rank"] <= int(E("MAXRANK", "3"))]
random.Random(0).shuffle(P); P = P[:int(E("DEVSYN_N", "2000"))]
for p in P: p["c"] = [p["pos"]] + [n for n in p["neg"] if n >= 0]; assert texts[p["pos"]] == p["b"]
print("dev_syn queries", len(P), "mean candidates", sum(len(p["c"]) for p in P) / len(P), flush=True)
def report(name, ranks):
    out = {}
    for view, R in ranks.items():
        by = collections.defaultdict(list)
        for p, r in zip(P, R): by["ALL"].append(r); by[p["src"]].append(r)
        out[view] = {k: {"n": len(v), "top1": round(100 * sum(r == 1 for r in v) / len(v), 2), "mrr10": round(100 * sum(1 / r for r in v if r <= 10) / len(v), 2)} for k, v in by.items()}
    json.dump(out, open(f"{OUT}/{name}.json", "w"), indent=1)
    return " ".join(f"{v}_top1={out[v]['ALL']['top1']} {v}_mrr10={out[v]['ALL']['mrr10']}" for v in out) + " | mv top1 by src " + json.dumps({k: v["top1"] for k, v in out.get("mv", {}).items() if k != "ALL"})
@torch.no_grad()
def run(d):
    from pylate import models as plm
    from transformers import AutoModel, AutoTokenizer
    cb = plm.ColBERT(d, device=dev, trust_remote_code=True).eval(); cb.document_length = int(E("DOCLEN", "180"))
    tok = AutoTokenizer.from_pretrained(d, trust_remote_code=True); sv = AutoModel.from_pretrained(d, trust_remote_code=True).to(dev).eval()
    def mv(txts, q):
        f = {k: v.to(dev) for k, v in cb.tokenize(txts, is_query=q).items()}; e = F.normalize(cb(f)["token_embeddings"].float(), dim=-1)
        if q: return e, None
        m = f["attention_mask"].float()
        if getattr(cb, "skiplist", None): m = m * (~torch.isin(f["input_ids"], torch.tensor(sorted(cb.skiplist), device=dev))).float()
        return e, m
    def one(txts):  # single-vector view: mean pooling of the backbone, as eval_mteb_br.py (moe_pool.py, pool="hid")
        enc = tok(txts, padding=True, truncation=True, max_length=511, return_tensors="pt").to(dev)
        h = sv(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).last_hidden_state.float(); m = enc["attention_mask"].unsqueeze(-1).float()
        return F.normalize((h * m).sum(1) / m.sum(1).clamp(min=1), dim=-1)
    R = {"mv": [], "sv": []}
    for b in range(0, len(P), 32):
        pb = P[b:b + 32]; lines = sorted({c for p in pb for c in p["c"]}); at = {l: i for i, l in enumerate(lines)}; dt = [texts[l] for l in lines]
        qe, _ = mv([p["a"] for p in pb], True); qv = one([p["a"] for p in pb]); S_mv, S_sv = [], []
        for i in range(0, len(dt), 256):
            de, dm = mv(dt[i:i + 256], False)
            S_mv.append(torch.einsum("qid,cjd->qcij", qe, de).masked_fill(dm[None, :, None, :] == 0, -1e4).max(-1).values.sum(-1)); S_sv.append(qv @ one(dt[i:i + 256]).T)
        for view, S in (("mv", torch.cat(S_mv, 1)), ("sv", torch.cat(S_sv, 1))):
            for q, p in enumerate(pb):
                s = S[q, [at[c] for c in p["c"]]]; R[view].append(int((s > s[0]).sum()) + 1)  # candidate 0 is the origin chunk
    return R
for d in sys.argv[3:]:
    d = X(d).rstrip("/"); name = os.path.basename(d); t0 = time.time()
    print("DEVSYN", name, f"n={len(P)}", report(name, run(d)), f"{(time.time()-t0)/60:.1f} min", flush=True)
