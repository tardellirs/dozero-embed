"""Print per-type means and the macro score (mean of the 7 task-type means) for result JSONs written by eval_mteb_br.py / eval_maxsim.py.
Usage: macro.py [RESULT.json ...]   (default: $RESULTS_DIR/resB/*.json)"""
import json, sys, glob, os, statistics as st
T = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "task_types.json")))
types = sorted(set(T.values()))
def macro(sc):
    tm = {}
    for ty in types:
        ks = [k for k, v in T.items() if v == ty]
        if all(k in sc for k in ks):
            tm[ty] = st.mean(sc[k] for k in ks)
    return tm, (st.mean(tm.values()) if len(tm) == len(types) else None)
files = sys.argv[1:] or sorted(glob.glob(os.path.join(os.environ.get("RESULTS_DIR", "results"), "resB", "*.json")))
for f in files:
    sc = json.load(open(f)); tm, m = macro(sc)
    print(f"{os.path.basename(f)[:-5]:22s} " + " ".join(f"{ty[:5]}={tm.get(ty, float('nan')):.1f}" for ty in types) + f"  macro={m:.2f}" if m else f"{os.path.basename(f)[:-5]:22s} partial " + json.dumps({k: round(v, 1) for k, v in tm.items()}))
