"""Filter + round trip + hard-negative mining for the synthetic queries.
One GPU with >= 40 GB: Qwen3-Embedding-8B in bf16 (~16 GB) + the 600k chunk vectors
in fp16 (~5 GB) + search buffers.

Stages
  cpu  : form, copy (longest run of words shared with the chunk), all-caps chunks, dev_syn neighbours, generic-query dedup,
         decontamination layers 1-2 against the benchmark strings. Runs anywhere; writes cand_<tag>.jsonl + the report.
  all  : cpu + Qwen3 on the queries (instruction decided by measurement on a subsample) + decontamination layer 3 (cosine)
         + round trip against the chunk vectors (same-document lines +-WIN and near-duplicates of the origin excluded)
         + top-K negatives + files for training.

Outputs in --out_dir (TAG = --tag)
  pairs_TAG.jsonl        train pairs with rank <= --rank_keep. Lines: {"a": query, "b": chunk text, "src": syn_q|syn_long|syn_kw|syn_desc,
                         "pos": line of the chunk in texts.jsonl, "rank", "pos_s", "ovl", "dom", "neg": [K lines], "neg_s": [K cosines]}
                         Single-vector training reads only a/b/src; the other fields are for train_dual_view.py. -1 in "neg" = padding.
  qwen_pairs_TAG.npz     A = query vectors (fp16, normalized), aligned with pairs_TAG.jsonl; pos = chunk lines; mode = none|query.
                         The document side is teacher_parts[pos].
  pairs_TAG_extra.jsonl  train pairs with rank in (rank_keep, rank_log]: NOT for training by default (threshold tests).
  dev_syn_TAG.jsonl      pairs of the dev_syn chunks (rank <= rank_log), never trained on. qwen_dev_TAG.npz = their vectors.
  filt_TAG_report.json   every count and gate.

Benchmark strings (decontamination): --bench FILE (jsonl {"task","kind","text"}), or built here with the mteb that knows
"MTEB-BR (por, v1)" (an mteb build that includes the MTEB-BR benchmark). `--dump_bench FILE` only writes that file (CPU) and exits, so a machine without the benchmark
never needs the benchmark, a token or mteb: copy the file. The benchmark is read ONLY to exclude; nothing else uses it.
--decont require (default) aborts when the strings cannot be obtained; --decont off must be asked for explicitly and is reported.

Usage (GPU):
  python -u filter_and_mine.py --gen gen_p1.jsonl --texts data/texts.jsonl --teacher_parts data/teacher_parts --out_dir r2 --tag p1
CPU only:        python filter_and_mine.py --stage cpu --gen gen_p1.jsonl --texts texts.jsonl --out_dir out --tag p1 --bench bench.jsonl
Test:            python tests/test_filter_and_mine.py   (tiny fake data, random vectors, --fake 1)"""
import argparse, collections, glob, json, os, random, re, sys, time, unicodedata
import numpy as np


def _mteb_br_tasks():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "6_eval"))
    from mteb_br import mteb_br_tasks
    return mteb_br_tasks()

ap = argparse.ArgumentParser()
ap.add_argument("--gen", nargs="+", default=[]); ap.add_argument("--texts", default="texts.jsonl")
ap.add_argument("--teacher_parts", default=""); ap.add_argument("--out_dir", default="."); ap.add_argument("--tag", default="p1")
ap.add_argument("--stage", default="all", choices=["all", "cpu"])
ap.add_argument("--device", default="cuda"); ap.add_argument("--model", default="Qwen/Qwen3-Embedding-8B")
ap.add_argument("--fake", type=int, default=0, help="tests: no model; query vector = chunk vector + noise")
ap.add_argument("--instr", default="auto", choices=["auto", "none", "query"], help="query-side instruction of Qwen3 (documents never get one)")
ap.add_argument("--instr_n", type=int, default=4000, help="queries of the subsample that decides --instr auto")
ap.add_argument("--instr_gain", type=float, default=2.0, help="use the instruction only if round-trip top-1 improves by at least this many points")
ap.add_argument("--copy_run", type=int, default=5, help="drop a query that shares a run of >= N consecutive words with its chunk")
ap.add_argument("--rank_keep", type=int, default=3); ap.add_argument("--rank_log", type=int, default=20)
ap.add_argument("--win", type=int, default=3, help="lines within +-WIN of the origin = same document")
ap.add_argument("--near_dup", type=float, default=0.92, help="chunk with cosine >= this to the origin chunk = near-duplicate")
ap.add_argument("--topk", type=int, default=64); ap.add_argument("--fn", type=float, default=0.95, help="only reported here; the mask is applied in training")
ap.add_argument("--decont", default="require", choices=["require", "off"]); ap.add_argument("--bench", default="")
ap.add_argument("--bench_name", default="MTEB-BR (por, v1)"); ap.add_argument("--dump_bench", default="")
ap.add_argument("--bench_tasks", default="", help="tests only: comma-separated task names instead of --bench_name (Portuguese subsets)")
ap.add_argument("--decont_cos", type=float, default=0.93)
ap.add_argument("--holdout_n", type=int, default=2048); ap.add_argument("--holdout_range", type=int, default=800000,
                help="len(texts) seen by the trainers (600k chunks + 200k sentences with --sent 1)")
ap.add_argument("--kd_scale", type=float, default=11.22, help="--kd_vec_scale of the earlier in-batch runs; only to report the target entropy of the new pairs")
ap.add_argument("--dev_gen", nargs="*", default=[], help="later rounds: gen/sel files of EARLIER rounds; their split=dev chunks join the dev_syn set "
                "(no train query on them, on their +-WIN lines or on an identical text; never a mined negative). They are not re-mined")
ap.add_argument("--prev_pairs", nargs="*", default=[], help="later rounds: pair/dev files of EARLIER rounds (filter_and_mine.py outputs). A chunk that already has "
                "pairs there is skipped (never mined twice) and a query equal to one of theirs is dropped (generic)")
ap.add_argument("--enc_chunk", type=int, default=32768, help="queries per encode call (bounds the fp32 copies in RAM at 480k queries)")
ap.add_argument("--qbs", type=int, default=256); ap.add_argument("--sbs", type=int, default=1024); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
X = os.path.expanduser
SRC = {"pergunta": "syn_q", "situacao": "syn_long", "palavras": "syn_kw", "assunto": "syn_desc"}
# word limits per type: the prompt's range -30% / +30%. "palavras" is relaxed to 9 on purpose: the model writes 7-9 keywords in 41%
# of the cases (measured on gen_p1) and those are still keyword queries; >= 10 words (4%) is a bag-of-words summary of the chunk.
FORM = {"pergunta": (4, 18), "situacao": (10, 28), "palavras": (2, 9), "assunto": (3, 13)}
META = re.compile(r"\b(o texto|no texto|do texto|o trecho|no trecho|do trecho|neste trecho|o autor|a autora|segundo o|este artigo|o artigo acima)\b", re.I)
SW = set("a o as os um uma uns umas de do da dos das em no na nos nas por pelo pela pelos pelas para com sem sob sobre entre e ou mas que se "
         "como qual quais quando onde quem quanto quanta quantos quantas porque e sao foi ser estar esta estao tem ter ha ao aos seu sua "
         "seus suas meu minha eu me ele ela eles elas isso isto esse essa este esses essas estes estas ja nao mais muito tambem ate pode "
         "posso devo fazer faco".split())

def na(s): return "".join(c for c in unicodedata.normalize("NFD", s) if not unicodedata.combining(c))
def toks(s): return re.findall(r"\w+", na(s.lower()))
def norm(s): return " ".join(toks(s))
def caps_frac(t):
    al = [c for c in t if c.isalpha()]
    return sum(c.isupper() for c in al) / max(1, len(al))
def copy_stats(qt, ct, cidx, cset):
    """longest run of consecutive query words found in the chunk; fraction of the content words of the query that are in the chunk."""
    best = 0
    for i, w in enumerate(qt):
        for j in cidx.get(w, ()):
            l = 0
            while i + l < len(qt) and j + l < len(ct) and qt[i + l] == ct[j + l]: l += 1
            if l > best: best = l
    cont = [w for w in qt if w not in SW]
    return best, (sum(1 for w in cont if w in cset) / len(cont) if cont else 1.0)

# ---------------------------------------------------------------- benchmark strings (decontamination only)
def bench_strings(name):
    """Every string of up to 40 words of the benchmark tasks. kind = "query" under a queries table/column, else "other"."""
    import mteb
    out = []
    def emit(task, kind, v):
        if isinstance(v, str):
            if 0 < len(v.split()) <= 40: out.append({"task": task, "kind": kind, "text": v})
        elif isinstance(v, (list, tuple)):
            for x in v[:64]: emit(task, kind, x)
        elif isinstance(v, dict):
            for x in v.values(): emit(task, kind, x)
    def walk(o, task, kind):
        if isinstance(o, dict):  # plain dict or DatasetDict
            for k, v in o.items():
                if k in ("relevant_docs", "top_ranked", "instructions"): continue
                walk(v, task, "query" if k in ("queries", "query") else kind)
        elif hasattr(o, "column_names") and hasattr(o, "features"):  # datasets.Dataset
            for c in o.column_names:
                if "id" in c.lower().split("-") or c.lower() in ("id", "_id", "label", "labels", "score", "idx"): continue
                if len(o) == 0 or not isinstance(o[0][c], (str, list, tuple, dict)): continue
                k2 = "query" if c.lower() in ("query", "queries", "question") else kind
                for v in o[c]: emit(task, k2, v)
        else: emit(task, kind, o)
    tasks = mteb.get_tasks(tasks=a.bench_tasks.split(","), languages=["por"]) if a.bench_tasks else _mteb_br_tasks()
    for t in tasks:
        n0 = len(out); t.load_data(); walk(t.dataset, t.metadata.name, "other")
        print(f"  bench {t.metadata.name}: {len(out) - n0} strings, {sum(1 for x in out[n0:] if x['kind'] == 'query')} queries", flush=True)
    return out

if a.dump_bench:
    B_ = bench_strings(a.bench_name)
    with open(X(a.dump_bench), "w") as f:
        for x in B_: f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print("BENCH DUMPED", len(B_), "->", a.dump_bench); sys.exit(0)

# ---------------------------------------------------------------- stage cpu
t0 = time.time(); rep = {"args": vars(a)}; os.makedirs(X(a.out_dir), exist_ok=True); OUT = X(a.out_dir)
T_ = [json.loads(l)["text"] for l in open(X(a.texts))]
recs = {}
for f in a.gen:
    for l in open(X(f)):
        try: r = json.loads(l)
        except Exception: continue
        recs[r["i"]] = r  # last line of a chunk wins (resumed runs)
hold = set(i for i in random.Random(1234).sample(range(a.holdout_range), a.holdout_n) if i < len(T_))  # same holdout as the trainers
devset = {i for i, r in recs.items() if r["split"] == "dev"}; n_own_dev = len(devset)
for f in a.dev_gen:  # dev_syn chunks of earlier rounds
    for l in open(X(f)):
        r = json.loads(l)
        if r.get("split") == "dev": devset.add(r["i"])
prev_pos, prev_q = set(), set()
for f in a.prev_pairs:
    for l in open(X(f)):
        r = json.loads(l); prev_pos.add(r["pos"]); prev_q.add(norm(r["a"]))
devtxt = {T_[i] for i in devset}
rep["dev_chunks"] = {"own": n_own_dev, "with_dev_gen": len(devset)}; rep["prev"] = {"chunks": len(prev_pos), "queries": len(prev_q)}
if a.dev_gen or a.prev_pairs: print("dev_syn chunks", rep["dev_chunks"], "| earlier rounds", rep["prev"], flush=True)
drop = collections.Counter(); bytype = collections.defaultdict(collections.Counter); C = []
for i, r in recs.items():
    if r.get("skip"): drop["chunk_skip_llm"] += 1; continue
    q = r.get("q")
    if not (isinstance(q, list) and len(q) == 2 and all(isinstance(x, str) and x.strip() for x in q)): drop["chunk_invalid_json"] += 1; continue
    if i in hold: drop["chunk_in_text_holdout"] += 1; continue
    if i in prev_pos: drop["chunk_in_prev_pairs"] += 1; continue
    if caps_frac(T_[i]) > 0.3: drop["chunk_caps"] += 1; continue
    if r["split"] == "train" and (any((i + d) in devset for d in range(-a.win, a.win + 1)) or T_[i] in devtxt):
        drop["chunk_dev_neighbour"] += 1; continue
    ct = toks(T_[i]); cset = set(ct); cidx = collections.defaultdict(list)
    for j, w in enumerate(ct): cidx[w].append(j)
    for t, s in zip(r["types"], q):
        s = " ".join(s.split()); qt = toks(s); n = len(s.split()); lo, hi = FORM[t]; bytype[t]["generated"] += 1
        if n < lo or n > hi: why = "form_len"
        elif META.search(s): why = "form_meta"
        elif prev_q and norm(s) in prev_q: why = "dedup_prev"
        else:
            run, ovl = copy_stats(qt, ct, cidx, cset)
            why = "copy_run" if run >= a.copy_run else ""
        if why: drop[why] += 1; bytype[t][why] += 1; continue
        C.append({"i": i, "split": r["split"], "dom": r.get("dom", ""), "type": t, "q": s, "run": run, "ovl": round(ovl, 3)})
nq = collections.Counter(); seen = {}
for c in C:
    k = norm(c["q"]); c["_n"] = k
    if seen.setdefault(k, c["i"]) != c["i"]: nq[k] += 1
gen_dup = set(nq)  # same normalized query on different chunks: generic, drop every copy
def keep(c, why):
    drop[why] += 1; bytype[c["type"]][why] += 1; return False
C = [c for c in C if c["_n"] not in gen_dup or keep(c, "dedup_generic")]

bench = None
if a.decont != "off":
    try:
        bench = [json.loads(l) for l in open(X(a.bench))] if a.bench else bench_strings(a.bench_name)
    except Exception as e:
        sys.exit(f"ABORT: benchmark strings unavailable ({e!r}). Give --bench FILE (made with --dump_bench where mteb knows "
                 f"'{a.bench_name}') or pass --decont off explicitly.")
    nbq = sum(1 for x in bench if x["kind"] == "query")
    if not a.fake and (len(bench) < 1000 or nbq < 100):
        sys.exit(f"ABORT: only {len(bench)} benchmark strings / {nbq} search queries were collected: the extraction is wrong; fix it or pass --decont off explicitly.")
    bn = {norm(x["text"]) for x in bench}; bn.discard("")
    sh = set()
    for s in bn:
        w = s.split()
        for k in range(len(w) - 5): sh.add(hash(" ".join(w[k:k + 6])))
    def clean(c):
        w = c["_n"].split()
        if c["_n"] in bn: return keep(c, "decont1_exact")
        if any(hash(" ".join(w[k:k + 6])) in sh for k in range(len(w) - 5)): return keep(c, "decont2_shingle6")
        return True
    C = [c for c in C if clean(c)]
    rep["bench"] = {"strings": len(bench), "queries": sum(1 for x in bench if x["kind"] == "query"), "tasks": len({x["task"] for x in bench})}
else:
    print("WARNING: --decont off: NO decontamination against the benchmark in this run", flush=True)
rep["decont"] = a.decont
for c in C: bytype[c["type"]]["after_cpu"] += 1
rep["chunks"] = len(recs); rep["drop"] = dict(drop); rep["after_cpu"] = len(C)
rep["after_cpu_split"] = dict(collections.Counter(c["split"] for c in C))
rep["ovl_median_after_cpu"] = {t: float(np.median([c["ovl"] for c in C if c["type"] == t] or [0])) for t in FORM}
with open(f"{OUT}/cand_{a.tag}.jsonl", "w") as f:
    for c in C: f.write(json.dumps({k: v for k, v in c.items() if k != "_n"}, ensure_ascii=False) + "\n")
print(f"CPU stage: chunks {len(recs)} -> candidates {len(C)} {rep['after_cpu_split']} | drops {dict(drop)} | {time.time()-t0:.0f}s", flush=True)
for t in FORM: print(f"  {t:9s} {dict(bytype[t])} ovl median {rep['ovl_median_after_cpu'][t]:.2f}", flush=True)
def save_report():
    rep["bytype"] = {t: dict(v) for t, v in bytype.items()}
    json.dump(rep, open(f"{OUT}/filt_{a.tag}_report.json", "w"), indent=1, ensure_ascii=False, default=str)
save_report()
if a.stage == "cpu": print("CPU DONE"); sys.exit(0)

# ---------------------------------------------------------------- stage gpu
import torch
dev = a.device; rng = random.Random(a.seed)
parts = sorted(p for p in glob.glob(f"{X(a.teacher_parts)}/part_*.npy") if ".tmp" not in p)
assert parts, f"no part_*.npy in {a.teacher_parts}"
Tn = np.concatenate([np.load(p) for p in parts])
assert len(Tn) >= len(T_), f"teacher vectors {len(Tn)} < texts {len(T_)}"
Tn = Tn[:len(T_)]
half = dev.startswith("cuda")
TV = torch.from_numpy(Tn).to(dev); TV = TV.half() if half else TV.float(); del Tn
nrm = TV[:2048].float().norm(dim=-1); assert abs(float(nrm.mean()) - 1) < 0.02, f"teacher vectors are not normalized ({float(nrm.mean()):.3f})"
print(f"teacher parts {len(parts)} vectors {tuple(TV.shape)} {TV.dtype} | {time.time()-t0:.0f}s", flush=True)

if a.fake:
    pos_of = {c["q"]: c["i"] for c in C}; g = torch.Generator().manual_seed(1)
    def encode(txts, instr):
        out = []
        for s in txts:
            if s in pos_of: v = TV[pos_of[s]].float().cpu() + (0.9 if instr else 1.0) * (0.04, 0.12, 0.3)[len(s) % 3] * torch.randn(TV.shape[1], generator=g)
            elif s in T_idx: v = TV[T_idx[s]].float().cpu()
            else: v = torch.randn(TV.shape[1], generator=g)
            out.append(torch.nn.functional.normalize(v, dim=-1))
        return torch.stack(out).numpy().astype(np.float16)
    T_idx = {t: i for i, t in enumerate(T_)}
else:
    from sentence_transformers import SentenceTransformer
    m = None
    for kw in ({"dtype": "bfloat16", "attn_implementation": os.environ.get("ATTN", "kernels-community/flash-attn2"), "use_kernels": True},
               {"dtype": "bfloat16"}, {"torch_dtype": torch.bfloat16}):  # same settings as teacher_texts.py first; plain attention as fallback
        try: m = SentenceTransformer(a.model, model_kwargs=kw, device=dev); print("encoder kwargs", kw, flush=True); break
        except Exception as e: print("encoder load failed with", kw, repr(e)[:200], flush=True)
    assert m is not None, "could not load the encoder"
    m.max_seq_length = 256
    assert "query" in (m.prompts or {}), "the model config has no 'query' prompt"
    print("query instruction:", repr(m.prompts["query"]), flush=True)
    def encode(txts, instr):
        order = sorted(range(len(txts)), key=lambda k: len(txts[k]))  # length-sorted: fewer pad tokens
        kw = {"prompt_name": "query"} if instr else {}; out = None; te = time.time()
        for s0 in range(0, len(order), a.enc_chunk):  # in blocks: the fp32 copies of 480k x 4096 would take > 14 GB of RAM at once
            blk = order[s0:s0 + a.enc_chunk]
            E = m.encode([txts[k] for k in blk], batch_size=a.qbs, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False, **kw)
            if out is None: out = np.empty((len(txts), E.shape[1]), np.float16)
            out[blk] = E.astype(np.float16); del E
            if len(order) > a.enc_chunk: print(f"  encoded {min(s0 + a.enc_chunk, len(order))}/{len(order)} {(time.time()-te)/60:.1f} min", flush=True)
        return out

# sanity: the chunk vectors on disk are the vectors of the texts.jsonl lines (alignment + same encoder settings as teacher_texts.py)
ix = rng.sample(range(len(T_)), 64); E = torch.from_numpy(encode([T_[k] for k in ix], False)).float().to(dev)
cs = (E * TV[ix].float()).sum(-1); rep["align_cos_min"] = float(cs.min()); rep["align_cos_mean"] = float(cs.mean())
print(f"alignment check: cos(re-encoded chunk, teacher_parts row) mean {cs.mean():.4f} min {cs.min():.4f}", flush=True)
assert float(cs.mean()) > 0.97 and float(cs.min()) > 0.90, "teacher_parts do not match texts.jsonl (or the encoder settings differ from teacher_texts.py)"

noneg = torch.zeros(len(T_), dtype=torch.bool, device=dev)  # never a mined negative: text holdout of the trainers and dev_syn chunks
noneg[torch.tensor(sorted(hold | devset), dtype=torch.long, device=dev)] = True
KC = a.topk + 2 * a.win + 26  # candidates fetched per query: top-K + room for the exclusions

@torch.no_grad()
def search(Q, pos):
    """Q: [n, d] np.float16 (normalized), pos: origin lines. Returns rank (after exclusions; 9999 = beyond the candidates), pos_s, neg, neg_s."""
    R, PS, NG, NS = [], [], [], []
    for b in range(0, len(Q), a.sbs):
        q = torch.from_numpy(Q[b:b + a.sbs]).to(dev); q = q.half() if half else q.float()
        p = torch.tensor(pos[b:b + a.sbs], dtype=torch.long, device=dev)
        S, I = (q @ TV.T).float().topk(min(KC, len(T_)), dim=-1)
        ps = (q.float() * TV[p].float()).sum(-1)
        hit = I == p[:, None]; inlist = hit.any(-1)
        ps = torch.where(inlist, (S * hit).sum(-1), ps)  # same arithmetic as the candidates when the origin is in the list
        ex = (I - p[:, None]).abs() <= a.win  # same document (and the origin itself)
        for c in range(0, len(q), 256):  # near-duplicates of the origin chunk (repeated boilerplate, identical texts)
            ex[c:c + 256] |= torch.einsum("bkd,bd->bk", TV[I[c:c + 256]].float(), TV[p[c:c + 256]].float()) >= a.near_dup
        above = ((S > ps[:, None]) & ~ex).sum(-1)
        rank = torch.where(inlist, above + 1, torch.full_like(above, 9999))  # origin outside the KC candidates: rank beyond the list
        Sn = S.masked_fill(ex | noneg[I], -9.0); ns, k = Sn.topk(min(a.topk, Sn.shape[1]), dim=-1); ni = I.gather(1, k)
        ni = ni.masked_fill(ns <= -8.0, -1); ns = ns.masked_fill(ns <= -8.0, 0.0)
        if ni.shape[1] < a.topk:
            padn = a.topk - ni.shape[1]
            ni = torch.cat([ni, torch.full((len(ni), padn), -1, device=dev, dtype=ni.dtype)], 1); ns = torch.cat([ns, torch.zeros(len(ns), padn, device=dev)], 1)
        R.append(rank.cpu()); PS.append(ps.cpu()); NG.append(ni.cpu()); NS.append(ns.cpu())
    return torch.cat(R).numpy(), torch.cat(PS).numpy(), torch.cat(NG).numpy().astype(np.int32), torch.cat(NS).numpy().astype(np.float32)

def rt_table(rank, cs):
    out = {}
    for t in list(FORM) + ["ALL"]:
        k = [j for j, c in enumerate(cs) if t == "ALL" or c["type"] == t]
        if k: out[t] = {"n": len(k), "top1": round(float((rank[k] == 1).mean()), 4), "top3": round(float((rank[k] <= a.rank_keep).mean()), 4),
                        "top20": round(float((rank[k] <= a.rank_log).mean()), 4)}
    return out

# instruction or not: measured on a subsample. Documents never get an instruction (official Qwen3 usage and what teacher_texts.py did).
mode = a.instr
if mode == "auto":
    sub = rng.sample(range(len(C)), min(a.instr_n, len(C))); cs_ = [C[k] for k in sub]; pos_ = [c["i"] for c in cs_]
    tab = {}
    for name, ins in (("none", False), ("query", True)):
        r_, _, _, _ = search(encode([c["q"] for c in cs_], ins), pos_); tab[name] = rt_table(r_, cs_)
        print(f"instruction test [{name}] n={len(sub)}: " + " | ".join(f"{t} top1 {v['top1']:.3f} top3 {v['top3']:.3f}" for t, v in tab[name].items()), flush=True)
    gain = 100 * (tab["query"]["ALL"]["top1"] - tab["none"]["ALL"]["top1"])
    mode = "query" if gain >= a.instr_gain else "none"
    rep["instr_test"] = tab; rep["instr_gain_top1_points"] = round(gain, 2)
    print(f"instruction gain in top-1: {gain:+.2f} points (threshold {a.instr_gain}) -> mode {mode}", flush=True)
rep["mode"] = mode
if mode == "query":
    print("NOTE: with the instruction the query vectors live in another region of the space: --kd_vec_scale must be recalibrated "
          "(recalibrate on the merged pairs) and these vectors must not be used as single-vector distillation targets.", flush=True)

t1 = time.time(); Q = encode([c["q"] for c in C], mode == "query"); print(f"encoded {len(C)} queries in {(time.time()-t1)/60:.1f} min", flush=True)

# decontamination layer 3: cosine to the benchmark search queries (encoded the same way)
if bench is not None:
    bq = sorted({x["text"] for x in bench if x["kind"] == "query"})
    if bq:
        BQ = torch.from_numpy(encode(bq, mode == "query")).to(dev); BQ = BQ.half() if half else BQ.float(); mx = []
        for b in range(0, len(Q), 4096):
            q = torch.from_numpy(Q[b:b + 4096]).to(dev); q = q.half() if half else q.float(); mx.append((q @ BQ.T).float().max(-1).values.cpu())
        mx = torch.cat(mx).numpy(); bad = mx >= a.decont_cos
        for c in (c for c, b_ in zip(C, bad) if b_): keep(c, "decont3_cosine")
        rep["decont3"] = {"bench_queries": len(bq), "dropped": int(bad.sum()), "max_cos_p99": float(np.quantile(mx, 0.99)), "max_cos_max": float(mx.max())}
        C = [c for c, b_ in zip(C, bad) if not b_]; Q = Q[~bad]; del BQ
        print("decont layer 3:", rep["decont3"], flush=True)
    else: rep["decont3"] = "no benchmark queries found (kind=query)"; print("WARNING: no benchmark queries for layer 3", flush=True)

t1 = time.time(); rank, ps, neg, neg_s = search(Q, [c["i"] for c in C])
print(f"round trip + mining of {len(C)} queries against {len(T_)} chunks in {(time.time()-t1)/60:.1f} min", flush=True)
rep["round_trip"] = rt_table(rank, C)
for t, v in rep["round_trip"].items(): print(f"  round trip {t:9s} n={v['n']} top1 {v['top1']:.3f} rank<={a.rank_keep} {v['top3']:.3f} rank<={a.rank_log} {v['top20']:.3f}", flush=True)
rep["gate_round_trip"] = {"total_keep>=0.55": rep["round_trip"]["ALL"]["top3"] >= 0.55,
                          "palavras_keep>=0.45": rep["round_trip"].get("palavras", {"top3": 0})["top3"] >= 0.45}

tr = [j for j, c in enumerate(C) if c["split"] == "train" and rank[j] <= a.rank_keep]
ex_ = [j for j, c in enumerate(C) if c["split"] == "train" and a.rank_keep < rank[j] <= a.rank_log]
dv = [j for j, c in enumerate(C) if c["split"] == "dev" and rank[j] <= a.rank_log]
def line(j):
    c = C[j]
    return json.dumps({"a": c["q"], "b": T_[c["i"]], "src": SRC[c["type"]], "pos": c["i"], "rank": int(rank[j]), "pos_s": round(float(ps[j]), 4),
                       "ovl": c["ovl"], "dom": c["dom"], "neg": neg[j].tolist(), "neg_s": [round(float(x), 4) for x in neg_s[j]]}, ensure_ascii=False)
for name, J in ((f"pairs_{a.tag}.jsonl", tr), (f"pairs_{a.tag}_extra.jsonl", ex_), (f"dev_syn_{a.tag}.jsonl", dv)):
    with open(f"{OUT}/{name}", "w") as f:
        for j in J: f.write(line(j) + "\n")
np.savez(f"{OUT}/qwen_pairs_{a.tag}.npz", A=Q[tr], pos=np.array([C[j]["i"] for j in tr], np.int32), mode=mode)
np.savez(f"{OUT}/qwen_dev_{a.tag}.npz", A=Q[dv], pos=np.array([C[j]["i"] for j in dv], np.int32), mode=mode)
for j in range(len(C)):
    if rank[j] > a.rank_keep: bytype[C[j]["type"]]["rank_4_20" if rank[j] <= a.rank_log else "rank_gt20"] += 1
    else: bytype[C[j]["type"]]["kept_" + C[j]["split"]] += 1

# mining report: how full the lists are, false-negative share, and the rank bands
nt = neg[tr]; nst = neg_s[tr]; pst = ps[tr][:, None]
rep["mining"] = {"lists": len(tr), "mean_valid_negs": float((nt >= 0).sum(1).mean()) if len(tr) else 0,
                 "share_negs_fn(>=%.2f*pos)" % a.fn: float(((nst >= a.fn * pst) & (nt >= 0)).sum() / max(1, (nt >= 0).sum())),
                 "queries_with_a_non_fn_neg_in_band": {b_: float((((nst[:, lo:hi] < a.fn * pst) & (nt[:, lo:hi] >= 0)).any(1)).mean()) if len(tr) else 0
                                                       for b_, lo, hi in (("2-10", 0, 9), ("11-30", 9, 29), ("31-64", 29, a.topk))},
                 "pos_s_mean": float(ps[tr].mean()) if len(tr) else 0, "neg1_s_mean": float(nst[:, 0].mean()) if len(tr) else 0,
                 "neg64_s_mean": float(nst[:, -1].mean()) if len(tr) else 0}
print("mining:", rep["mining"], flush=True)

# KD target of the new pairs at the earlier runs' scale (reference on the old pairs: diag 0.620, off-diag 0.192, top1 0.926,
# entropy 2.941, p(diag) 0.465 at scale 11.22). A very different entropy here = recalibrate on the merged pairs.
if len(tr) >= 128:
    tr_ = np.asarray(tr); P_ = torch.tensor([C[j]["i"] for j in tr]); H, PD, T1, DG, OF = [], [], [], [], []
    for _ in range(40):
        ix = torch.tensor(rng.sample(range(len(tr)), 128)); s = torch.from_numpy(Q[tr_[ix.numpy()]]).float().to(dev) @ TV[P_[ix].to(dev)].float().T
        p_ = torch.softmax(s * a.kd_scale, -1); H.append(float(-(p_ * torch.log(p_ + 1e-12)).sum(-1).mean())); PD.append(float(p_.diagonal().mean()))
        T1.append(float((s.argmax(-1).cpu() == torch.arange(128)).float().mean())); DG.append(float(s.diagonal().mean()))
        OF.append(float((s.sum() - s.diagonal().sum()) / (s.numel() - 128)))
    rep["kd_target_new_pairs"] = {"scale": a.kd_scale, "entropy": float(np.mean(H)), "p_diag": float(np.mean(PD)), "inbatch_top1": float(np.mean(T1)),
                                  "diag_cos": float(np.mean(DG)), "offdiag_cos": float(np.mean(OF)), "ref_old_pairs": "entropy 2.941 p_diag 0.465 top1 0.926 diag 0.620 off 0.192"}
    print("KD target on the new pairs:", rep["kd_target_new_pairs"], flush=True)
rep["out"] = {"pairs_train": len(tr), "pairs_extra_rank4_20": len(ex_), "dev_syn": len(dv),
              "dev_syn_rank<=keep": int(sum(1 for j in dv if rank[j] <= a.rank_keep)),
              "train_by_src": dict(collections.Counter(SRC[C[j]["type"]] for j in tr)),
              "train_chunks": len({C[j]["i"] for j in tr}), "ovl_median_train": float(np.median([C[j]["ovl"] for j in tr])) if tr else 0}
rep["minutes"] = round((time.time() - t0) / 60, 1)
save_report()
print("OUT", rep["out"], "| gates", rep["gate_round_trip"], f"| {rep['minutes']} min", flush=True)
print("DONE", flush=True)
