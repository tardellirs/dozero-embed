"""Pareto frontier on MTEB-BR (macro vs. parameters, log x), before and after adding DoZero.
Data: the live leaderboard export (mteb-br-leaderboard/src/data.json), open models with a known size,
minus the two vocabulary-pruned models removed from the board on 2026-12-06.
Usage: make_pareto.py OUT.png [DATA_JSON]"""
import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = sys.argv[1]
data = sys.argv[2] if len(sys.argv) > 2 else "/Users/tardelli/Workplace/mteb-br-leaderboard/src/data.json"
ACC, ACC_SOFT, INK, MUTED, GRID, DOT = "#0A8F4A", "#0A8F4A", "#111827", "#6b7280", "#e5e7eb", "#b8bec6"
DROP = {"alphaedge-ai/multilingual-e5-small-por-32768", "alphaedge-ai/granite-embedding-107m-por-32768"}
d = json.load(open(data))
pts = [(m["params"] / 1e6, 100 * m["agg"]["macro"]["value"], m["name"]) for m in d["models"]
       if m["open"] and m["params"] and m["id"] not in DROP and not m["id"].startswith("tardellirs/DoZero")]
OURS = [(1.502, 48.599, "DoZero 1.5M"), (7.545, 49.976, "DoZero 7.5M"), (37.589, 51.0501, "DoZero 37.5M")]  # official leaderboard runs, 2026-12-06/08


def frontier(P):
    f, best = [], -1e9
    for p in sorted(P):
        if p[1] > best:
            f.append(p); best = p[1]
    return f


XMAX = 12000
def step_xy(F):  # "best score reachable with <= x params", drawn from the first point to XMAX
    xs = [p[0] for p in F] + [XMAX]; ys = [p[1] for p in F] + [F[-1][1]]
    return xs, ys
def step_at(F, x):
    v = np.full_like(x, np.nan, dtype=float)
    for p in F:
        v[x >= p[0]] = p[1]
    return v

before, after = frontier(pts), frontier(pts + OURS)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED})
fig, ax = plt.subplots(figsize=(10, 6.2), dpi=200)
fig.patch.set_facecolor("white"); ax.set_facecolor("white"); ax.set_xscale("log")
ax.grid(True, axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
ax.tick_params(length=0)

import matplotlib.patheffects as pe
HALO = [pe.withStroke(linewidth=3, foreground="white")]
ARROW = "#E8590C"  # orange, distinct from the indigo frontier
ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=22, color=DOT, edgecolor="white", linewidth=0.8, zorder=2,
           label=f"Open models on MTEB-BR ({len(pts)})")
xb, yb2 = step_xy(before)
ax.step(xb, yb2, where="post", color="#8b929b", lw=1.6, ls=(0, (4, 3)), zorder=3, label="Pareto frontier before DoZero")
xa, ya2 = step_xy(after)
ax.step(xa, ya2, where="post", color=ACC, lw=2.4, zorder=4, label="Pareto frontier with DoZero")
ax.scatter([p[0] for p in before], [p[1] for p in before], s=30, color="#8b929b", edgecolor="white", linewidth=1, zorder=4)
ax.scatter([p[0] for p in after if not p[2].startswith("DoZero")], [p[1] for p in after if not p[2].startswith("DoZero")],
           s=30, color="#8b929b", edgecolor="white", linewidth=1, zorder=4)
ax.scatter([p[0] for p in OURS], [p[1] for p in OURS], s=150, color=ACC, edgecolor="white", linewidth=2.2, zorder=6)
for x, y, n in OURS:
    if n.endswith("37.5M"):  # crowded area: label up-left with a leader line
        ax.text(x * 1.12, y + 0.35, f"{n}: {y:.1f} (preview)", ha="left", va="bottom", fontsize=9.6, fontweight="bold",
                color=INK, zorder=7, path_effects=HALO)
        continue
    ax.annotate(f"{n}\n{y:.1f}", (x, y), xytext=(x, y + 2.0), ha="center", va="bottom", fontsize=10.5,
                fontweight="bold", color=INK, zorder=7, linespacing=1.15)

# vertical arrows: gain over the old frontier
old = {n: (x, y) for x, y, n in before}
y_p2 = old["potion-base-2M"][1]; y_b8 = old["blink-8M"][1]
ax.plot([OURS[0][0], old["potion-base-2M"][0]], [y_p2, y_p2], color=ARROW, lw=1.2, ls=(0, (1, 2)), zorder=4)
for x, y0, y1, txt in [(OURS[0][0], y_p2, OURS[0][1], "+{d:.1f} pts\nsmaller model"),
                       (OURS[1][0], y_b8, OURS[1][1], "+{d:.1f} pts\nsame size")]:
    ax.annotate("", xy=(x, y1), xytext=(x, y0), zorder=5,
                arrowprops=dict(arrowstyle="-|>,head_length=0.7,head_width=0.35", color=ARROW, lw=2.0, shrinkA=2, shrinkB=10))
    right = x < 3
    ax.text(x * 1.07 if right else x / 1.06, (y0 + y1) / 2 + (0.6 if right else 0), txt.format(d=y1 - y0), ha="left" if right else "right", va="center", fontsize=9.6, fontweight="bold",
            color=ARROW, zorder=7, linespacing=1.2, path_effects=HALO)

# names: every frontier model (before and after) plus a few classic models, all in the same grey
nice = {"granite-embedding-97m-multilingual-r2": "granite-97m-multilingual-r2",
        "serafim-100m-portuguese-pt-sentence-encoder-ir": "serafim-100m-ir", "static-nomic-384-pten-v2": "static-nomic-pten-v2",
        "paraphrase-multilingual-MiniLM-L12-v2": "paraphrase-multilingual-MiniLM-L12-v2"}
lab = {  # name -> (text x in M, text y, ha)   [None x = same x as the point]
    "potion-base-2M": (None, 31.7, "center"), "potion-base-4M": (3.6, 36.1, "right"), "potion-base-8M": (8.1, 36.3, "left"),
    "blink-8M": (7.2, 38.8, "right"), "static-nomic-384-pten-v2": (13.4, 44.4, "left"),
    "blink-latin-26M": (25.0, 47.85, "right"), "blink-multilingual-64M": (61.0, 48.95, "right"),
    "F2LLM-v2-80M": (84.0, 47.6, "left"),
    "colibri-embed-ptbr": (140.0, 63.8, "right"), "embeddinggemma-300m": (None, 65.1, "center"),
    "llama-embed-nemotron-8b": (6900.0, 69.1, "right"),
    "all-MiniLM-L6-v2": (24.0, 39.6, "left"), "e5-small-v2": (35.0, 46.1, "left"),
    "paraphrase-multilingual-MiniLM-L12-v2": (125.0, 50.5, "left"), "multilingual-e5-small": (125.0, 55.0, "left"),
    "LaBSE": (500.0, 48.76, "left"), "bge-m3": (600.0, 60.5, "left"), "Qwen3-Embedding-8B": (6900.0, 65.1, "right"),
}
stack = [("granite-embedding-97m-multilingual-r2", 52.9), ("bekko-embedding-v1-a8m", 54.2),
         ("serafim-100m-portuguese-pt-sentence-encoder-ir", 55.5), ("brazembed-pt-br", 56.8), ("bekko-embedding-v1-a25m", 58.1)]
allp = {n: (x, y) for x, y, n in pts}
kw = dict(fontsize=8.4, color=MUTED, zorder=5, va="center", path_effects=HALO)
for n, (tx, ty, ha) in lab.items():
    if n in allp:
        x, y = allp[n]
        ax.text(x if tx is None else tx, ty, nice.get(n, n), ha=ha, **kw)
for n, ty in stack:  # crowded 97-123M frontier cluster: stacked labels on the left with leader lines
    x, y = allp[n]
    ax.text(84.0, ty, nice.get(n, n), ha="right", **kw)
    ax.plot([86.0, x / 1.04], [ty, y], color="#c3c8ce", lw=0.7, zorder=3)

ax.set_xlim(0.62, XMAX); ax.set_ylim(30, 71)
ticks = [1.5, 10, 100, 1000, 10000]
ax.set_xticks(ticks); ax.set_xticklabels(["1.5M", "10M", "100M", "1B", "10B"])
ax.set_xlabel("Parameters (log scale)"); ax.set_ylabel("MTEB-BR macro")
fig.text(0.065, 0.957, "DoZero moves the MTEB-BR Pareto frontier", fontsize=15, fontweight="bold", color=INK, ha="left")
fig.text(0.065, 0.918, "Best macro score reachable at each model size. Below 97M parameters, nothing beats DoZero: "
         "it replaces all 8 earlier frontier models.", fontsize=9.6, color=MUTED, ha="left")
ax.legend(loc="lower right", frameon=False, fontsize=9, labelcolor=MUTED, handletextpad=0.5)
fig.text(0.065, 0.012, "DoZero scored as one model: MaxSim view on the 8 search tasks, single vector on the other 13.\n"
         "Single vector alone: 49.2 (37.5M), 48.7 (7.5M) and 46.0 (1.5M); the 7.5M alone still tops every earlier model below 97M.", fontsize=7.8, color=MUTED, ha="left")
fig.subplots_adjust(left=0.065, right=0.985, top=0.865, bottom=0.15)
fig.savefig(out, facecolor="white")
print("wrote", out, "| before:", [p[2] for p in before if p[0] < 97], "| after:", [p[2] for p in after])
