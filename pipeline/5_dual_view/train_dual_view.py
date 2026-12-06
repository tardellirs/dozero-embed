"""Dual-view training with mined hard negatives for the MaxSim view (stage 2 of DoZero).
With none of the hard-negative options (--pairs --hn --fn_mask --fn_vec --max_rank --pair_w --dbg) it reduces to plain in-batch dual-view training.
  --hn K        per step and per query that has a mined `neg` list: K negatives, one per rank band of --hn_strata. The docs of the step are
                the positives + all sampled negatives, deduplicated by text; MaxSim MNRL and KD run on the Q x docs matrix.
  --fn_mask F   MaxSim MNRL only: -inf on candidates with Qwen score >= F * score of the positive, and on chunks within +-fn_win lines of it.
  --fn_vec NPZ  Qwen vectors (A = queries, B = documents of the pairs without `pos`) for the mask of the in-batch candidates.
Both views train together: single-vector mean pooling (the stage-1 losses stay on) and MaxSim token vectors through a pylate
Dense head. Extra losses on pairs: MNRL on the student's MaxSim scores (--mv) + KL to a ColBERT teacher's MaxSim scores (--kd).
Usage: train_dual_view.py OUT_DIR --init STAGE1_DIR [options]   (see docs/RECIPE.md, section 5)"""
import argparse, copy, json, math, os, random, shutil, time
import numpy as np, torch, torch.nn.functional as F
from huggingface_hub import snapshot_download
from transformers import AutoModel, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--mnrl", type=float, default=0.0); ap.add_argument("--epochs", type=int, default=2)
ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--maxlen", type=int, default=128)
ap.add_argument("--bs", type=int, default=512); ap.add_argument("--rel", type=float, default=0.5)
ap.add_argument("--init", required=True, help="stage-1 student dir")
ap.add_argument("--rev", default="9d360b8b88ae11bea5784bf9012ff509fdd5c2da")
ap.add_argument("--sent", type=int, default=0, help="also distill on the short-sentence set (data/sent_parts)")
ap.add_argument("--tau", type=float, default=0.05)
ap.add_argument("--distill", type=float, default=1.0, help="weight of the cos+mse+rel block")
ap.add_argument("--max_steps", type=int, default=0)
ap.add_argument("--pair_cap", default="", help="src=N,... keep at most N pairs of that src")
ap.add_argument("--pair_up", default="", help="src=K,... repeat that src K times")
ap.add_argument("--scale", type=float, default=20.0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--rel_nodiag", type=int, default=0)
ap.add_argument("--freeze_steps", type=int, default=0)
ap.add_argument("--noacc", type=float, default=0.0)
ap.add_argument("--mv", type=float, default=1.0, help="weight of MNRL on student MaxSim scores")
ap.add_argument("--kd", type=float, default=1.0, help="weight of KL to the original ColBERT MaxSim scores")
ap.add_argument("--mv_bs", type=int, default=128); ap.add_argument("--doclen", type=int, default=180)
ap.add_argument("--kd_file", default="", help="npz of precomputed teacher MaxSim scores for fixed pair batches (not used for the released models)")
ap.add_argument("--kd_scale", type=float, default=32.0, help="multiply per-token teacher scores (student uses 32 query tokens)")
ap.add_argument("--head_lr", type=float, default=1e-3)
ap.add_argument("--cb_base", default="models/colbert-1.5M", help="dir of VAGOsolutions/SauerkrautLM-MoEdernColBERT-1.5M: pylate module configs (and the MaxSim teacher when --kd_teacher is empty)")
ap.add_argument("--emb_lr", type=float, default=0.0, help="separate lr for the hash embedding table (0 = same as --lr)")
# --- options added for the 7.5M model; every default reproduces the earlier behaviour ---
ap.add_argument("--head_init", default="copy", choices=["copy", "random"],
                help="copy = 1_Dense of --init, else of --cb_base (old behaviour); random = fresh Dense hidden_size -> --head_out")
ap.add_argument("--head_out", type=int, default=128, help="token-vector dim of a --head_init random head")
ap.add_argument("--kd_teacher", default="", help="pylate ColBERT dir of the live MaxSim teacher (default: --cb_base)")
ap.add_argument("--device", default="cuda"); ap.add_argument("--data_dir", default="data"); ap.add_argument("--log_dir", default="logs")
ap.add_argument("--warmup", type=float, default=0.05, help="warmup fraction of the total steps")
ap.add_argument("--tf32", type=int, default=0, help="1 = allow TF32 matmul on Ampere+ GPUs (faster fp32, ~1e-3 relative error)")
ap.add_argument("--save_every", type=int, default=0, help="also save OUT_s<step> every N steps (0 = only at the end)")
ap.add_argument("--holdout", type=int, default=0, help="hold out N texts and N pairs (never trained on) and log dev losses")
ap.add_argument("--dev_every", type=int, default=500)
ap.add_argument("--hold_pairs_n", type=int, default=0, help="draw the pair holdout among the first N pairs only (0 = all pairs). With new pairs APPENDED to pairs.jsonl under new src names, N = old line count keeps exactly the old held-out pairs")
ap.add_argument("--kd_vec", default="", help="npz with A,B (fp16, L2-normalized single-vector teacher embeddings aligned with pairs.jsonl lines): KD target = scale * cos(A_i, B_j)")
ap.add_argument("--kd_vec_scale", type=float, default=20.0, help="multiplier of the teacher cosines in the --kd_vec target (calibrated to the VAGO target entropy)")
ap.add_argument("--kd_temp", type=float, default=1.0, help="divide the live teacher's MaxSim scores by this before the softmax (1 = old behaviour); use >1 for teachers with very sharp targets")
ap.add_argument("--kd_mix", type=float, default=0.0, help="with --kd_vec: weight of the live MaxSim teacher's probabilities in the KD target (0 = --kd_vec only, old behaviour)")
# --- hard negatives; every default reproduces in-batch-only training ---
ap.add_argument("--pairs", default="", help="pair file used instead of DATA_DIR/pairs.jsonl. Optional fields per line: pos (line of the chunk in texts.jsonl), rank, pos_s, neg, neg_s (filter_and_mine.py)")
ap.add_argument("--hn", type=int, default=0, help="mined negatives per query and step in the MaxSim view (pairs with a `neg` list); 0 = in-batch only")
ap.add_argument("--hn_strata", default="2-10,11-30,31-64", help="rank bands; rank r = neg[r-2] (rank 1 is the origin chunk, which filter_and_mine.py leaves out of `neg`). One negative per band; with K < bands the bands are drawn at random, with K > bands they repeat")
ap.add_argument("--fn_mask", type=float, default=0.0, help="MaxSim MNRL only: mask candidates whose Qwen score is >= this * the positive's score (0 = off). The KD term keeps them")
ap.add_argument("--fn_win", type=int, default=3, help="with --fn_mask: also mask chunks within +-N lines of the positive's line (same document)")
ap.add_argument("--fn_vec", default="", help="npz with A (query vectors, one row per pair-file line) and B (document vectors, needed only for the pairs without `pos`; may cover just the first rows): Qwen scores of the in-batch candidates for --fn_mask (default: --kd_vec)")
ap.add_argument("--max_rank", type=int, default=0, help="drop pairs whose `rank` is above this (pairs without `rank` stay)")
ap.add_argument("--pair_w", default="", help="src=w,...: relative sampling weight of each pair of that src (default 1) in the two pair batches; replaces --pair_up without duplicating lines")
ap.add_argument("--dbg", default="", help="write one JSON line per step describing the MaxSim batch (debugging)")
a = ap.parse_args()
NEW = a.hn > 0 or a.fn_mask > 0  # hard-negative MaxSim batch: deduplicated docs, explicit targets
PF = os.path.expanduser(a.pairs) if a.pairs else os.path.expanduser(a.data_dir) + "/pairs.jsonl"
assert not (NEW and a.kd_file), "--hn/--fn_mask cannot be combined with --kd_file (fixed in-batch teacher scores)"
torch.manual_seed(a.seed); random.seed(a.seed)
D = os.path.expanduser(a.data_dir); dev = a.device
if a.tf32: torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
assert not (a.holdout and a.kd_file), "--holdout cannot be combined with --kd_file (fixed batches index the full pairs.jsonl)"
texts = [json.loads(l)["text"] for l in open(f"{D}/texts.jsonl")]
import glob
parts = sorted(p_ for p_ in glob.glob(f"{D}/teacher_parts/part_*.npy") if ".tmp" not in p_)  # skip blocks being written
T = torch.from_numpy(np.concatenate([np.load(f) for f in parts]).astype(np.float32))
texts = texts[:len(T)]
n_chunk = len(texts)  # rows of T that are corpus chunks (before --sent appends the sentence set)
if a.sent:
    sp = sorted(glob.glob(f"{D}/sent_parts/part_*.npy"))
    if sp:
        TS = torch.from_numpy(np.concatenate([np.load(f) for f in sp]).astype(np.float32))
        st_ = [json.loads(l)["text"] for l in open(f"{D}/sent.jsonl")][:len(TS)]
        texts = texts + st_; T = torch.cat([T, TS])
print("teacher blocks", len(parts), "texts", len(texts), flush=True)
def _pair(l, i_):  # _i = line index (for --kd_vec / --fn_vec); the mined lists are kept (compact) only when --hn uses them
    p_ = dict(json.loads(l), _i=i_)
    if "neg" in p_:
        if a.hn > 0: p_["neg"] = np.asarray(p_["neg"], np.int32); p_["neg_s"] = np.asarray(p_["neg_s"], np.float32)
        else: del p_["neg"]; p_.pop("neg_s", None)
    return p_
pairs = [_pair(l, i_) for i_, l in enumerate(open(PF))] if a.mnrl > 0 else []
n_file = len(pairs)
if a.max_rank and pairs:  # before the grouping: only pairs with `rank` (the appended ones) can go, so the old groups and the old holdout do not move
    pairs = [p_ for p_ in pairs if p_.get("rank", 0) <= a.max_rank]; print("max_rank", a.max_rank, "kept", len(pairs), "of", n_file, flush=True)
if NEW and pairs:  # `pos` must point to the chunk text (the mask and the doc vectors rely on it)
    bad = sum(1 for p_ in pairs if "pos" in p_ and not (0 <= p_["pos"] < n_chunk and texts[p_["pos"]] == p_["b"]))
    assert bad == 0, f"{bad} pairs whose `pos` is not the line of `b` in texts.jsonl"
    print("pairs with pos", sum(1 for p_ in pairs if "pos" in p_), "with neg", sum(1 for p_ in pairs if "neg" in p_), "of", len(pairs), flush=True)
def _kv(s_): return {k: int(v) for k, v in (x.split("=") for x in s_.split(",") if x)}
if pairs:
    cap, up, by = _kv(a.pair_cap), _kv(a.pair_up), {}
    for p_ in pairs: by.setdefault(p_.get("src", "?"), []).append(p_)
    pairs = []
    for k, L in by.items():
        random.shuffle(L); pairs += L[:cap.get(k, len(L))] * up.get(k, 1)
    print("pairs by src", {k: len(v) for k, v in by.items()}, "->", len(pairs), flush=True)
hold_t, hold_p = [], []
if a.holdout:  # same RNG/seed as train_single_vector.py, so the same texts/pairs stay held out across the two stages
    rs = random.Random(1234)
    hold_t = sorted(rs.sample(range(len(texts)), min(a.holdout, len(texts) // 10)))
    if pairs:
        np_ = a.hold_pairs_n or len(pairs); assert np_ <= len(pairs)
        hi = set(rs.sample(range(np_), min(a.holdout, np_ // 10)))
        hold_p = [p_ for i_, p_ in enumerate(pairs) if i_ in hi]; pairs = [p_ for i_, p_ in enumerate(pairs) if i_ not in hi]
    print("holdout texts", len(hold_t), "pairs", len(hold_p), flush=True)
    if hold_p:  # fingerprint of the held-out pairs (compare it across runs to check the same pairs were held out; no RNG use)
        import hashlib; print("holdout pairs md5", hashlib.md5("\n".join(p_["a"] + "\t" + p_["b"] for p_ in hold_p).encode()).hexdigest(), flush=True)
hold_set = set(hold_t)
PW = {k: float(v) for k, v in (x.split("=") for x in a.pair_w.split(",") if x)}
if PW and pairs:
    pw_t = torch.tensor([PW.get(p_.get("src", "?"), 1.0) for p_ in pairs], dtype=torch.float64); pw_g = torch.Generator().manual_seed(a.seed)
    assert set(PW) <= {p_.get("src", "?") for p_ in pairs}, f"--pair_w names an unknown src: {sorted(set(PW) - {p_.get('src', '?') for p_ in pairs})}"
    sh_ = {}
    for p_, w_ in zip(pairs, pw_t.tolist()): sh_[p_.get("src", "?")] = sh_.get(p_.get("src", "?"), 0.0) + w_
    print("pair_w: expected share of a batch by src", {k: round(v / float(pw_t.sum()), 3) for k, v in sh_.items()}, flush=True)
def draw(n):
    """n distinct training pairs: uniform (same RNG use as in-batch-only training) or weighted by --pair_w."""
    if not PW: return random.sample(pairs, min(n, len(pairs)))
    return [pairs[i_] for i_ in torch.multinomial(pw_t, min(n, int((pw_t > 0).sum())), replacement=False, generator=pw_g).tolist()]
if NEW and hold_set:
    print("train pairs whose positive chunk is a held-out text:", sum(1 for p_ in pairs if p_.get("pos", -1) in hold_set), flush=True)
src = snapshot_download(a.init, revision=a.rev) if "/" in a.init and not os.path.isdir(a.init) else a.init
tok = AutoTokenizer.from_pretrained(src, trust_remote_code=True)
model = AutoModel.from_pretrained(src, trust_remote_code=True).to(dev).train()
proj = torch.nn.Linear(model.config.hidden_size, T.shape[1], bias=False).to(dev)
# ---- dual view: pylate ColBERT container sharing the SAME backbone module ----
from pylate import models as plm
pl_dir = a.out.rstrip("/") + "_plinit"
shutil.rmtree(pl_dir, ignore_errors=True)
shutil.copytree(src, pl_dir, copy_function=shutil.copyfile)
for f in ("modules.json", "config_sentence_transformers.json", "sentence_bert_config.json"):
    shutil.copyfile(os.path.join(a.cb_base, f), os.path.join(pl_dir, f))
if a.head_init == "random":  # student whose hidden size differs from the base ColBERT, or that does not descend from it
    shutil.rmtree(os.path.join(pl_dir, "1_Dense"), ignore_errors=True); os.makedirs(os.path.join(pl_dir, "1_Dense"))
    plm.Dense(in_features=model.config.hidden_size, out_features=a.head_out, bias=False).save(os.path.join(pl_dir, "1_Dense"))
elif not os.path.isdir(os.path.join(src, "1_Dense")):
    shutil.copytree(os.path.join(a.cb_base, "1_Dense"), os.path.join(pl_dir, "1_Dense"), dirs_exist_ok=True, copy_function=shutil.copyfile)
cb = plm.ColBERT(pl_dir, device=dev, trust_remote_code=True)
cb[0].auto_model = model  # share weights with the single-vector path
cb.document_length = a.doclen
head = cb[1].to(dev).train()
assert len(cb) == 2 and head.in_features == model.config.hidden_size, (
    f"ColBERT head is {head.in_features}->{head.out_features} but the backbone hidden size is {model.config.hidden_size}: use --head_init random")
assert cb.tokenizer.convert_tokens_to_ids(cb.query_prefix) < model.config.vocab_size, "[Q]/[D] prefix ids fall outside the embedding table"
kdz = None
if a.kd_file:
    kdz = np.load(a.kd_file); KD_IDX, KD_S = kdz["idx"], kdz["scores"]
    raw_pairs = [json.loads(l) for l in open(PF)]
    print("kd_file", a.kd_file, KD_IDX.shape, str(kdz["teacher"]), flush=True)
    tcb = None
elif a.kd_vec:
    _kv_ = np.load(a.kd_vec); VA, VB = torch.from_numpy(_kv_["A"]), torch.from_numpy(_kv_["B"])
    print("kd_vec", a.kd_vec, tuple(VA.shape), "scale", a.kd_vec_scale, "mix", a.kd_mix, flush=True)
    assert len(VA) == sum(1 for _ in open(PF)) and (len(VB) == len(VA) or NEW), "kd_vec rows do not match pairs.jsonl"
    tcb = plm.ColBERT(a.kd_teacher or a.cb_base, device=dev, trust_remote_code=True).eval() if (a.kd > 0 and a.kd_mix > 0) else None
    if tcb is not None:
        for p_ in tcb.parameters(): p_.requires_grad_(False)
        tcb.document_length = a.doclen
else:
    tcb = plm.ColBERT(a.kd_teacher or a.cb_base, device=dev, trust_remote_code=True).eval() if a.kd > 0 else None
    if tcb is not None:
        for p_ in tcb.parameters(): p_.requires_grad_(False)
        tcb.document_length = a.doclen
# ---- hard-negative batch: mined negatives, step documents, false-negative mask ----
FA = FB = None  # Qwen vectors for the mask of the in-batch candidates
if NEW and a.fn_mask > 0 and (a.fn_vec or a.kd_vec):
    if a.kd_vec and (not a.fn_vec or os.path.realpath(os.path.expanduser(a.fn_vec)) == os.path.realpath(os.path.expanduser(a.kd_vec))): FA, FB = VA, VB
    else: _fv = np.load(os.path.expanduser(a.fn_vec)); FA, FB = torch.from_numpy(_fv["A"]), torch.from_numpy(_fv["B"])
    assert len(FA) == sum(1 for _ in open(PF)), "fn_vec A rows do not match the pair file"
    print("fn_vec", a.fn_vec or a.kd_vec, tuple(FA.shape), "B rows", len(FB), flush=True)
if NEW:
    for nm_, QA_, DB_ in (("kd_vec", VA if a.kd_vec else None, VB if a.kd_vec else None), ("fn_vec", FA, FB)):
        if QA_ is None: continue
        assert QA_.shape[1] == T.shape[1], f"{nm_} dim {QA_.shape[1]} != teacher_parts dim {T.shape[1]}"
        assert all("pos" in p_ or p_["_i"] < len(DB_) for p_ in pairs), f"{nm_}: B has no row for some pair without `pos`"
STRATA = [(int(x.split("-")[0]) - 2, int(x.split("-")[1]) - 2) for x in a.hn_strata.split(",") if x]  # rank r -> index r-2 of `neg`, inclusive
assert a.hn == 0 or (STRATA and all(0 <= lo <= hi for lo, hi in STRATA)), "--hn_strata: ranks start at 2 (rank 1 is the origin chunk)"
def sample_negs(p):
    """Indices into p['neg']: one per rank band, bands in random order (K < bands = a random subset; K > bands = they repeat).
    Skips padding (-1), held-out texts and indices already drawn; a band with nothing left gives no negative."""
    ng = p.get("neg")
    if ng is None or a.hn <= 0: return []
    order = random.sample(range(len(STRATA)), len(STRATA)); picks = []
    for k in range(a.hn):
        lo, hi = STRATA[order[k % len(STRATA)]]
        cand = [j for j in range(lo, min(hi, len(ng) - 1) + 1) if 0 <= ng[j] < n_chunk and j not in picks and int(ng[j]) not in hold_set]
        if cand: picks.append(random.choice(cand))
    return picks
def step_docs(pb):
    """Documents of the step = positives + sampled negatives, deduplicated by text (two queries of the same chunk share ONE column, so
    an identical text is never a negative of its own query). Returns texts, chunk line per doc (-1 = not a corpus chunk), pair line per doc
    (-1 = it is nobody's positive), target column per query, and the mined negatives as (query, column, index in neg, Qwen score)."""
    col, ds, dline, dpi = {}, [], [], []
    def add(t_, line, pi):
        c = col.get(t_)
        if c is None: c = col[t_] = len(ds); ds.append(t_); dline.append(line); dpi.append(pi)
        else:
            if dline[c] < 0: dline[c] = line
            if dpi[c] < 0: dpi[c] = pi
        return c
    tgt = [add(p["b"], p.get("pos", -1), p["_i"]) for p in pb]; own = []
    for q, p in enumerate(pb):
        for j in sample_negs(p): own.append((q, add(texts[int(p["neg"][j])], int(p["neg"][j]), -1), j, float(p["neg_s"][j])))
    return ds, dline, dpi, tgt, own
def vec_scores(QA, DB, pb, dline, dpi):
    """Qwen cosine of every query against every document of the step. Document vector: T[line] for corpus chunks, else DB[pair line].
    Returns S [Q, docs] (CPU) and which documents have a vector."""
    dv = torch.zeros(len(dline), T.shape[1]); have = torch.zeros(len(dline), dtype=torch.bool)
    il = [c for c, l_ in enumerate(dline) if l_ >= 0]; ib = [c for c, l_ in enumerate(dline) if l_ < 0 and 0 <= dpi[c] < len(DB)]
    if il: dv[il] = T[[dline[c] for c in il]]; have[il] = True
    if ib: dv[ib] = DB[[dpi[c] for c in ib]].float(); have[ib] = True
    return QA[[p["_i"] for p in pb]].float() @ dv.T, have
def fn_mask_of(pb, dline, tgt, own, S, have):
    """[Q, docs] bool, True = removed from the MaxSim MNRL of that query. Sources: (1) the query's own mined negatives, by the scores of
    the mining file; (2) chunks within +-fn_win lines of the positive; (3) with vectors (S, have): any candidate with
    S >= fn_mask * score of the positive (pos_s of the file when present, else S at the target). The positive is never masked."""
    nq, ar = len(pb), torch.arange(len(pb)); M = torch.zeros(nq, len(dline), dtype=torch.bool); tg = torch.tensor(tgt)
    line = torch.tensor(dline); pos = torch.tensor([p.get("pos", -1) for p in pb])
    M |= (line[None] >= 0) & (pos[:, None] >= 0) & ((line[None] - pos[:, None]).abs() <= a.fn_win)
    ps = torch.tensor([float(p.get("pos_s", float("nan"))) for p in pb])
    if S is not None:
        ps = torch.where(torch.isnan(ps) & have[tg], S[ar, tg], ps)
        M |= (S >= a.fn_mask * ps[:, None]) & have[None] & (ps[:, None] > 0)  # NaN (no score for the positive) compares False
    for q, c, _, s_ in own:
        if ps[q] > 0 and s_ >= a.fn_mask * float(ps[q]): M[q, c] = True
    M[ar, tg] = False
    return M
dbg = open(a.dbg, "w") if a.dbg else None
def mv_embed(m, txts, is_query):
    feats = m.tokenize(txts, is_query=is_query)
    feats = {k: v.to(dev) for k, v in feats.items()}
    e = F.normalize(m(feats)["token_embeddings"].float(), dim=-1)
    if is_query:
        mask = torch.ones(e.shape[:2], device=dev)
    else:
        mask = feats["attention_mask"].float()
        if getattr(m, "skiplist", None):
            sk = torch.tensor(sorted(m.skiplist), device=dev)
            mask = mask * (~torch.isin(feats["input_ids"], sk)).float()
    return e, mask
def maxsim(qe, de, dm):
    sim = torch.einsum("qid,cjd->qcij", qe, de)
    sim = sim.masked_fill(dm[None, :, None, :] == 0, -1e4)
    return sim.max(-1).values.sum(-1)
print("dual-view ready; head", a.head_init, f"{head.in_features}->{head.out_features}", sum(p_.numel() for p_ in head.parameters()), "params; skiplist", len(getattr(cb, "skiplist", []) or []), flush=True)
pp = os.path.join(src, "proj.pt")
if os.path.exists(pp):  # stage 2: keep the trained projection
    proj.load_state_dict(torch.load(pp, weights_only=False).state_dict()); print("loaded proj.pt", flush=True)
emb_p = [p_ for n_, p_ in model.named_parameters() if n_.startswith("embeddings.hash_embeddings")] if a.emb_lr else []
rest_p = [p_ for n_, p_ in model.named_parameters() if not (a.emb_lr and n_.startswith("embeddings.hash_embeddings"))]
groups = [{"params": rest_p, "lr": a.lr}, {"params": proj.parameters(), "lr": 1e-3}] + ([{"params": emb_p, "lr": a.emb_lr}] if emb_p else [])
groups.append({"params": list(head.parameters()), "lr": a.head_lr})
opt = torch.optim.AdamW(groups, weight_decay=0.01)
spe = math.ceil((len(texts) - len(hold_t)) / a.bs)
steps = a.max_steps or a.epochs * spe
if a.max_steps: a.epochs = math.ceil(steps / spe)
warm = int(a.warmup * steps)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / max(1, warm)) * 0.5 * (1 + math.cos(math.pi * min(1, s / steps))))

def embed(batch, aug=True):
    if a.noacc and aug:
        import unicodedata
        batch = ["".join(c for c in unicodedata.normalize("NFD", x) if not unicodedata.combining(c))
                 if random.random() < a.noacc else x for x in batch]
    enc = tok(batch, padding=True, truncation=True, max_length=a.maxlen, return_tensors="pt").to(dev)
    # fp32 on purpose: bf16 triggers the packed varlen path, which differs from the fp32 eval path
    h = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).last_hidden_state
    m = enc["attention_mask"].unsqueeze(-1).float()
    return (h.float() * m).sum(1) / m.sum(1).clamp(min=1)

from safetensors.torch import save_file
def save(out):
    os.makedirs(out, exist_ok=True)
    # save_pretrained() rejects this config under TF5 (generation params in config): copy the original repo files
    # (config, tokenizer, remote code) and write the trained weights ourselves
    for f in os.listdir(src):
        if f.endswith((".py", ".json")) and not os.path.isdir(os.path.join(src, f)):
            shutil.copy(os.path.join(src, f), out)
    save_file({k: v.detach().contiguous().cpu() for k, v in model.state_dict().items()}, os.path.join(out, "model.safetensors"))
    torch.save(copy.deepcopy(proj).cpu(), os.path.join(out, "proj.pt"))  # train-time hidden->Dt projection (not part of the model)
    os.makedirs(os.path.join(out, "1_Dense"), exist_ok=True); head.save(os.path.join(out, "1_Dense"))  # trained ColBERT head (pylate Dense)
    for f in ("modules.json", "config_sentence_transformers.json", "sentence_bert_config.json"):
        shutil.copy(os.path.join(a.cb_base, f), out)  # sentence-transformers module configs of the multi-vector view
    json.dump(vars(a), open(os.path.join(out, "train_args.json"), "w"), indent=1)

@torch.no_grad()
def dev_eval():
    """Held-out distillation cos loss, single-vector MNRL and MaxSim MNRL (eval mode, no augmentation)."""
    model.eval(); head.eval(); cs, mn, mv = [], [], []
    for i in range(0, len(hold_t), a.bs):
        ix = hold_t[i:i + a.bs]; ps = F.normalize(proj(embed([texts[j] for j in ix], aug=False)), dim=-1)
        cs.append((1 - (ps * T[ix].to(dev)).sum(-1)).sum().item())
    for i in range(0, len(hold_p), a.bs):
        pb = hold_p[i:i + a.bs]
        ea = F.normalize(embed([p["a"] for p in pb], aug=False), dim=-1); eb = F.normalize(embed([p["b"] for p in pb], aug=False), dim=-1)
        mn.append(F.cross_entropy(a.scale * ea @ eb.T, torch.arange(len(pb), device=dev), reduction="sum").item())
    for i in range(0, len(hold_p), a.mv_bs):
        pb = hold_p[i:i + a.mv_bs]
        qe, _ = mv_embed(cb, [p["a"] for p in pb], True); de, dm = mv_embed(cb, [p["b"] for p in pb], False)
        mv.append(F.cross_entropy(maxsim(qe, de, dm), torch.arange(len(pb), device=dev), reduction="sum").item())
    model.train(); head.train()
    n = max(1, len(hold_p))
    return sum(cs) / max(1, len(hold_t)), sum(mn) / n, sum(mv) / n

os.makedirs(os.path.expanduser(a.log_dir), exist_ok=True)
log = open(os.path.join(os.path.expanduser(a.log_dir), f"train_{os.path.basename(a.out)}.log"), "a")
step = 0; t0 = time.time()
for ep in range(a.epochs):
    order = torch.randperm(len(texts)).tolist()
    if hold_set: order = [j for j in order if j not in hold_set]
    for i in range(0, len(order), a.bs):
        if step >= steps: break
        if a.freeze_steps and step == 0:
            for n_, p_ in model.named_parameters(): p_.requires_grad_(n_.startswith("embeddings."))
        if a.freeze_steps and step == a.freeze_steps:
            for p_ in model.parameters(): p_.requires_grad_(True)
        idx = order[i:i + a.bs]
        s = embed([texts[j] for j in idx]); t = T[idx].to(dev)
        sn = F.normalize(s, dim=-1); ps = F.normalize(proj(s), dim=-1)
        l_cos = (1 - (ps * t).sum(-1)).mean(); l_mse = F.mse_loss(ps, t) * t.shape[1]
        ss, tt_ = sn @ sn.T / a.tau, t @ t.T / a.tau
        if a.rel_nodiag:
            eye = torch.eye(len(idx), device=dev, dtype=torch.bool)
            ss, tt_ = ss.masked_fill(eye, -1e4), tt_.masked_fill(eye, -1e4)
        l_rel = F.kl_div(F.log_softmax(ss, -1), F.softmax(tt_, -1), reduction="batchmean")
        loss = a.distill * (l_cos + 0.5 * l_mse + a.rel * l_rel)
        l_mn = torch.tensor(0.0, device=dev)
        if pairs and a.mnrl > 0:
            pb = draw(a.bs)
            ea = F.normalize(embed([p["a"] for p in pb]), dim=-1); eb = F.normalize(embed([p["b"] for p in pb]), dim=-1)
            l_mn = F.cross_entropy(a.scale * ea @ eb.T, torch.arange(len(pb), device=dev))
            loss = loss + a.mnrl * l_mn
        l_mv = torch.tensor(0.0, device=dev); l_kd = torch.tensor(0.0, device=dev)
        if NEW and pairs and (a.mv > 0 or a.kd > 0):  # hard-negative batch: Q x (positives + mined negatives), deduplicated
            pb2 = draw(a.mv_bs); qs = [p["a"] for p in pb2]
            ds, dline, dpi, tgt_, own = step_docs(pb2); nq_, nd_ = len(qs), len(ds)
            qe, _ = mv_embed(cb, qs, True); de, dm = mv_embed(cb, ds, False)
            sc_ = maxsim(qe, de, dm); tg_ = torch.tensor(tgt_, device=dev)
            assert sc_.shape == (nq_, nd_) and nd_ <= nq_ * (1 + a.hn), (tuple(sc_.shape), nq_, nd_)
            M_ = None
            if a.fn_mask > 0:
                Sf, hv = vec_scores(FA, FB, pb2, dline, dpi) if FA is not None else (None, None)
                M_ = fn_mask_of(pb2, dline, tgt_, own, Sf, hv)
                assert M_.shape == sc_.shape and not M_[torch.arange(nq_), torch.tensor(tgt_)].any(), "the positive was masked"
            l_mv = F.cross_entropy(sc_.masked_fill(M_.to(dev), float("-inf")) if M_ is not None else sc_, tg_)
            if a.kd > 0:  # the KD target keeps every candidate (the teacher already says how good each one is)
                with torch.no_grad():
                    if a.kd_vec:
                        Sk, hk = vec_scores(VA, VB, pb2, dline, dpi); assert bool(hk.all()), "kd_vec: a step document has no Qwen vector"
                        tp_ = F.softmax(Sk.to(dev) * a.kd_vec_scale, -1)
                    if tcb is not None:  # live teacher on the same Q x docs matrix
                        tq, _ = mv_embed(tcb, qs, True); td, tdm = mv_embed(tcb, ds, False)
                        tl_ = F.softmax(maxsim(tq, td, tdm) / a.kd_temp, -1)
                        tp_ = a.kd_mix * tl_ + (1 - a.kd_mix) * tp_ if a.kd_vec else tl_
                assert tp_.shape == sc_.shape
                l_kd = F.kl_div(F.log_softmax(sc_, -1), tp_, reduction="batchmean")
            loss = loss + a.mv * l_mv + a.kd * l_kd
            hn_n = (nd_, len(own), int(M_.sum()) if M_ is not None else 0)
            if dbg:
                dbg.write(json.dumps({"step": step, "qi": [p["_i"] for p in pb2], "docs": ds, "dline": dline, "dpi": dpi, "tgt": tgt_,
                                      "own": [[q, c, int(j)] for q, c, j, _ in own], "mask": M_.nonzero().tolist() if M_ is not None else [],
                                      "sc": list(sc_.shape), "tp": list(tp_.shape) if a.kd > 0 else None, "mv": l_mv.item(), "kd": l_kd.item(),
                                      "tp_sum": float(tp_.sum(-1).mean()) if a.kd > 0 else None,
                                      "mnrl_qi": [p["_i"] for p in pb] if (a.mnrl > 0) else []}, ensure_ascii=False) + "\n"); dbg.flush()
        elif pairs and (a.mv > 0 or a.kd > 0):
            if kdz is not None:
                bi = step % len(KD_IDX); pb2 = [raw_pairs[int(i)] for i in KD_IDX[bi]]
            else:
                pb2 = draw(a.mv_bs)
            qs = [p["a"] for p in pb2]; ds = [p["b"] for p in pb2]
            qe, _ = mv_embed(cb, qs, True); de, dm = mv_embed(cb, ds, False)
            sc_ = maxsim(qe, de, dm)
            l_mv = F.cross_entropy(sc_, torch.arange(len(pb2), device=dev))
            if a.kd > 0:
                with torch.no_grad():
                    if kdz is not None:
                        tp_ = F.softmax(torch.from_numpy(KD_S[bi].astype(np.float32)).to(dev) * a.kd_scale, -1)
                    elif a.kd_vec:
                        ia = [p["_i"] for p in pb2]
                        tp_ = F.softmax((VA[ia].float().to(dev) @ VB[ia].float().to(dev).T) * a.kd_vec_scale, -1)
                    if tcb is not None:
                        tq, _ = mv_embed(tcb, qs, True); td, tdm = mv_embed(tcb, ds, False)
                        tl_ = F.softmax(maxsim(tq, td, tdm) / a.kd_temp, -1)
                        tp_ = a.kd_mix * tl_ + (1 - a.kd_mix) * tp_ if a.kd_vec else tl_
                l_kd = F.kl_div(F.log_softmax(sc_, -1), tp_, reduction="batchmean")
            loss = loss + a.mv * l_mv + a.kd * l_kd
        aux = model.pop_aux_losses()
        if aux:
            loss = loss + aux["lb_loss"] + aux["z_loss"]
        assert not NEW or torch.isfinite(loss), f"non-finite loss at step {step}"
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(proj.parameters()) + list(head.parameters()), 1.0)
        opt.step(); sched.step(); step += 1
        if step % 50 == 0:
            msg = (f"ep {ep} step {step}/{steps} loss {loss.item():.4f} cos {l_cos.item():.4f} mse {l_mse.item():.4f} "
                   f"rel {l_rel.item():.4f} mnrl {l_mn.item():.4f} mv {l_mv.item():.4f} kd {l_kd.item():.4f} maxshare {aux['max_share_worst'] if aux else -1:.3f} "
                   f"{(time.time()-t0)/60:.1f}min")
            if NEW and pairs and (a.mv > 0 or a.kd > 0):
                msg += f" | docs {hn_n[0]} hn {hn_n[1]} fn_masked {hn_n[2]} peak_gpu_gb {round(torch.cuda.max_memory_allocated() / 2**30, 1) if dev.startswith('cuda') else -1}"
            print(msg, flush=True); log.write(msg + "\n"); log.flush()
        if a.holdout and (step % a.dev_every == 0 or step == steps):
            dc, dm, dv_ = dev_eval()
            msg = f"DEV step {step}/{steps} dev_cos {dc:.4f} dev_mnrl {dm:.4f} dev_mv {dv_:.4f} {(time.time()-t0)/60:.1f}min"
            print(msg, flush=True); log.write(msg + "\n"); log.flush()
        if a.save_every and step % a.save_every == 0 and step < steps:
            save(f"{a.out.rstrip('/')}_s{step}")
save(a.out)
print("SAVED", a.out, f"{(time.time()-t0)/60:.1f} min", "peak_gpu_gb", round(torch.cuda.max_memory_allocated() / 2**30, 1) if dev.startswith("cuda") else -1, flush=True)
