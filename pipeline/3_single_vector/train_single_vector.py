"""Stage 1: single-vector distillation of a student (mean pooling of the encoder) from Qwen3-Embedding-8B vectors.
Losses: (1-cos) + 0.5*MSE through a train-only hidden->4096 projection + --rel x relational KL (temperature --tau)
        + --mnrl x MNRL on pairs + MoE auxiliary losses (load balance + z-loss).
Usage: train_single_vector.py OUT_DIR --init INIT_DIR [options]   (see docs/RECIPE.md, section 3)"""
import argparse, copy, json, math, os, random, shutil, time
import numpy as np, torch, torch.nn.functional as F
from huggingface_hub import snapshot_download
from transformers import AutoModel, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--mnrl", type=float, default=0.0); ap.add_argument("--epochs", type=int, default=2)
ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--maxlen", type=int, default=128)
ap.add_argument("--bs", type=int, default=512); ap.add_argument("--rel", type=float, default=0.5)
ap.add_argument("--init", required=True, help="student dir to start from, e.g. a random init from make_scratch.py")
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
ap.add_argument("--emb_lr", type=float, default=0.0, help="separate lr for the hash embedding table (0 = same as --lr)")
# --- options added for the 7.5M model; every default reproduces the earlier behaviour ---
ap.add_argument("--device", default="cuda"); ap.add_argument("--data_dir", default="data"); ap.add_argument("--log_dir", default="logs")
ap.add_argument("--warmup", type=float, default=0.05, help="warmup fraction of the total steps")
ap.add_argument("--tf32", type=int, default=0, help="1 = allow TF32 matmul on Ampere+ GPUs (faster fp32, ~1e-3 relative error)")
ap.add_argument("--save_every", type=int, default=0, help="also save OUT_s<step> every N steps (0 = only at the end)")
ap.add_argument("--holdout", type=int, default=0, help="hold out N texts and N pairs (never trained on) and log dev losses")
ap.add_argument("--dev_every", type=int, default=500)
a = ap.parse_args()
torch.manual_seed(a.seed); random.seed(a.seed)
D = os.path.expanduser(a.data_dir); dev = a.device
if a.tf32: torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
texts = [json.loads(l)["text"] for l in open(f"{D}/texts.jsonl")]
import glob
parts = sorted(p_ for p_ in glob.glob(f"{D}/teacher_parts/part_*.npy") if ".tmp" not in p_)  # skip blocks being written
T = torch.from_numpy(np.concatenate([np.load(f) for f in parts]).astype(np.float32))
texts = texts[:len(T)]
if a.sent:
    sp = sorted(glob.glob(f"{D}/sent_parts/part_*.npy"))
    if sp:
        TS = torch.from_numpy(np.concatenate([np.load(f) for f in sp]).astype(np.float32))
        st_ = [json.loads(l)["text"] for l in open(f"{D}/sent.jsonl")][:len(TS)]
        texts = texts + st_; T = torch.cat([T, TS])
print("teacher blocks", len(parts), "texts", len(texts), flush=True)
pairs = [json.loads(l) for l in open(f"{D}/pairs.jsonl")] if a.mnrl > 0 else []
def _kv(s_): return {k: int(v) for k, v in (x.split("=") for x in s_.split(",") if x)}
if pairs:
    cap, up, by = _kv(a.pair_cap), _kv(a.pair_up), {}
    for p_ in pairs: by.setdefault(p_.get("src", "?"), []).append(p_)
    pairs = []
    for k, L in by.items():
        random.shuffle(L); pairs += L[:cap.get(k, len(L))] * up.get(k, 1)
    print("pairs by src", {k: len(v) for k, v in by.items()}, "->", len(pairs), flush=True)
hold_t, hold_p = [], []
if a.holdout:  # own RNG, independent of the training stream
    rs = random.Random(1234)
    hold_t = sorted(rs.sample(range(len(texts)), min(a.holdout, len(texts) // 10)))
    if pairs:
        hi = set(rs.sample(range(len(pairs)), min(a.holdout, len(pairs) // 10)))
        hold_p = [p_ for i_, p_ in enumerate(pairs) if i_ in hi]; pairs = [p_ for i_, p_ in enumerate(pairs) if i_ not in hi]
    print("holdout texts", len(hold_t), "pairs", len(hold_p), flush=True)
hold_set = set(hold_t)
src = snapshot_download(a.init, revision=a.rev) if "/" in a.init and not os.path.isdir(a.init) else a.init
tok = AutoTokenizer.from_pretrained(src, trust_remote_code=True)
model = AutoModel.from_pretrained(src, trust_remote_code=True).to(dev).train()
proj = torch.nn.Linear(model.config.hidden_size, T.shape[1], bias=False).to(dev)
pp = os.path.join(src, "proj.pt")
if os.path.exists(pp):  # stage 2: keep the trained projection
    proj.load_state_dict(torch.load(pp, weights_only=False).state_dict()); print("loaded proj.pt", flush=True)
emb_p = [p_ for n_, p_ in model.named_parameters() if n_.startswith("embeddings.hash_embeddings")] if a.emb_lr else []
rest_p = [p_ for n_, p_ in model.named_parameters() if not (a.emb_lr and n_.startswith("embeddings.hash_embeddings"))]
groups = [{"params": rest_p, "lr": a.lr}, {"params": proj.parameters(), "lr": 1e-3}] + ([{"params": emb_p, "lr": a.emb_lr}] if emb_p else [])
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
    torch.save(copy.deepcopy(proj).cpu(), os.path.join(out, "proj.pt"))  # train-time 128->Dt projection, evaluated as an optional output head
    json.dump(vars(a), open(os.path.join(out, "train_args.json"), "w"), indent=1)

@torch.no_grad()
def dev_eval():
    """Held-out distillation cos loss and held-out single-vector MNRL (eval mode, no augmentation)."""
    model.eval(); cs, mn = [], []
    for i in range(0, len(hold_t), a.bs):
        ix = hold_t[i:i + a.bs]; ps = F.normalize(proj(embed([texts[j] for j in ix], aug=False)), dim=-1)
        cs.append((1 - (ps * T[ix].to(dev)).sum(-1)).sum().item())
    for i in range(0, len(hold_p), a.bs):
        pb = hold_p[i:i + a.bs]
        ea = F.normalize(embed([p["a"] for p in pb], aug=False), dim=-1); eb = F.normalize(embed([p["b"] for p in pb], aug=False), dim=-1)
        mn.append(F.cross_entropy(a.scale * ea @ eb.T, torch.arange(len(pb), device=dev), reduction="sum").item())
    model.train()
    return sum(cs) / max(1, len(hold_t)), sum(mn) / max(1, len(hold_p))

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
            pb = random.sample(pairs, min(a.bs, len(pairs)))
            ea = F.normalize(embed([p["a"] for p in pb]), dim=-1); eb = F.normalize(embed([p["b"] for p in pb]), dim=-1)
            l_mn = F.cross_entropy(a.scale * ea @ eb.T, torch.arange(len(pb), device=dev))
            loss = loss + a.mnrl * l_mn
        aux = model.pop_aux_losses()
        if aux:
            loss = loss + aux["lb_loss"] + aux["z_loss"]
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(proj.parameters()), 1.0)
        opt.step(); sched.step(); step += 1
        if step % 50 == 0:
            msg = (f"ep {ep} step {step}/{steps} loss {loss.item():.4f} cos {l_cos.item():.4f} mse {l_mse.item():.4f} "
                   f"rel {l_rel.item():.4f} mnrl {l_mn.item():.4f} maxshare {aux['max_share_worst'] if aux else -1:.3f} "
                   f"{(time.time()-t0)/60:.1f}min")
            print(msg, flush=True); log.write(msg + "\n"); log.flush()
        if a.holdout and (step % a.dev_every == 0 or step == steps):
            dc, dm = dev_eval()
            msg = f"DEV step {step}/{steps} dev_cos {dc:.4f} dev_mnrl {dm:.4f} {(time.time()-t0)/60:.1f}min"
            print(msg, flush=True); log.write(msg + "\n"); log.flush()
        if a.save_every and step % a.save_every == 0 and step < steps:
            save(f"{a.out.rstrip('/')}_s{step}")
save(a.out)
print("SAVED", a.out, f"{(time.time()-t0)/60:.1f} min", flush=True)
