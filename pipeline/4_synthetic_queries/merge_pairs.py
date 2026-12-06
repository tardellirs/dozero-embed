"""Build a NEW data dir for stage 2 (train_dual_view.py) without touching the old one.
  OUT/pairs.jsonl     = old pairs (verbatim, same order) + every new pair file appended, KEEPING pos, rank, pos_s, neg, neg_s
  OUT/qwen_pairs.npz  = A: query vectors of every line (old A + new A); B: document vectors of the OLD pairs only
                        (the documents of the new pairs are corpus chunks: train_dual_view.py reads them from teacher_parts[pos])   [only with --old_vec]
  OUT/texts.jsonl, teacher_parts, sent.jsonl, sent_parts = symlinks to the old ones
Prints the value for --hold_pairs_n (old line count). CPU only.
--old_n N: use only the first N lines of the old pair file / rows of --old_vec. Lets an earlier merged dir (whose appended
lines have no `neg`) serve as the source of the old pairs: --old_pairs OLD_MERGED/pairs.jsonl --old_vec OLD_MERGED/qwen_pairs.npz --old_n 117495
NOTE: the new query vectors may carry the Qwen instruction (mode "query") while the old ones do not. That is fine for --fn_vec (each query is
only compared with its own positive); as --kd_vec it needs --kd_vec_scale recalibrated on the merged pairs.
Usage: merge_pairs.py --old data --new_pairs r2/pairs_p1.jsonl,r2/pairs_r2.jsonl --new_vec r2/qwen_pairs_p1.npz,r2/qwen_pairs_r2.npz
                   --old_vec data/qwen_pairs.npz --out data_r2"""
import argparse, json, os, numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("--old", default="data"); ap.add_argument("--old_pairs", default="", help="default: OLD/pairs.jsonl")
ap.add_argument("--old_n", type=int, default=0); ap.add_argument("--new_pairs", required=True, help="comma-separated pair files of filter_and_mine.py")
ap.add_argument("--new_vec", default="", help="comma-separated qwen_pairs_*.npz, same order as --new_pairs")
ap.add_argument("--old_vec", default="", help="old qwen_pairs.npz; empty = do not build the merged vectors")
ap.add_argument("--out", required=True)
a = ap.parse_args(); X = os.path.expanduser; OLD, OUT = X(a.old), X(a.out)
assert os.path.realpath(OLD) != os.path.realpath(OUT), "--out must be a new directory"
os.makedirs(OUT, exist_ok=True)
for f in ("texts.jsonl", "teacher_parts", "sent.jsonl", "sent_parts"):
    src, dst = os.path.realpath(f"{OLD}/{f}"), f"{OUT}/{f}"
    if os.path.exists(src) and not os.path.lexists(dst): os.symlink(src, dst)
old = open(X(a.old_pairs) if a.old_pairs else f"{OLD}/pairs.jsonl").read().splitlines()
if a.old_n: assert a.old_n <= len(old); old = old[:a.old_n]
assert not any('"neg"' in l for l in old[-1000:]), "the old part contains mined pairs: wrong --old_n?"
old_src = {json.loads(l).get("src", "?") for l in old}
texts = [json.loads(l)["text"] for l in open(f"{OLD}/texts.jsonl")]
KEEP = ("a", "b", "src", "pos", "rank", "pos_s", "ovl", "dom", "neg", "neg_s"); files = [X(f) for f in a.new_pairs.split(",") if f]; n_new = []
with open(f"{OUT}/pairs.jsonl.tmp", "w") as f:
    for l in old: f.write(l + "\n")
    for nf in files:
        k = 0
        for l in open(nf):
            p = json.loads(l); k += 1
            assert p["src"] not in old_src, f"src name collides with an old one: {p['src']}"  # a shared src would reshuffle an old group
            assert texts[p["pos"]] == p["b"], f"{nf} line {k}: pos does not point to the chunk text"
            assert len(p["neg"]) == len(p["neg_s"]) and p["pos"] not in p["neg"], f"{nf} line {k}: bad neg list"
            f.write(json.dumps({x: p[x] for x in KEEP if x in p}, ensure_ascii=False) + "\n")
        n_new.append(k)
os.replace(f"{OUT}/pairs.jsonl.tmp", f"{OUT}/pairs.jsonl")
print("pairs: old", len(old), sorted(old_src), "+ new", dict(zip(files, n_new)), "=", len(old) + sum(n_new))
if a.old_vec:
    vf = [X(f) for f in a.new_vec.split(",") if f]; assert len(vf) == len(files), "--new_vec must list one npz per --new_pairs file"
    o = np.load(X(a.old_vec)); A1, B1 = o["A"][:len(old)], o["B"][:len(old)]
    assert len(A1) == len(B1) == len(old), "old vectors do not match the old pairs"
    As, modes = [A1.astype(np.float16)], []
    for nf, v, k in zip(files, vf, n_new):
        z = np.load(v); A2, pos = z["A"], z["pos"]; modes.append(str(z["mode"]))
        assert len(A2) == k and A2.shape[1] == A1.shape[1], f"{v}: rows/dim do not match {nf}"
        assert all(int(pos[j]) == json.loads(l)["pos"] for j, l in enumerate(open(nf))), f"{v} is not aligned with {nf}"
        As.append(A2.astype(np.float16))
    np.savez(f"{OUT}/qwen_pairs.npz", A=np.concatenate(As), B=B1.astype(np.float16), modes=np.array(modes))
    print(f"qwen_pairs: A {len(old) + sum(n_new)} rows, B {len(old)} rows (old pairs only), new query modes {modes}")
    if any(m != "none" for m in modes): print("NOTE: new query vectors WITH instruction: fine for --fn_vec; as --kd_vec recalibrate --kd_vec_scale first")
print("HOLD_PAIRS_N", len(old))
