"""Single-vector evaluation of a student dir on the 21 MTEB-BR tasks -> $RESULTS_DIR/resB/<name>.json.
Usage: eval_mteb_br.py STUDENT_DIR"""
import sys, os, json, time, mteb
from mteb.cache import ResultCache
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from moe_pool import MoEPooled
from mteb_br import mteb_br_tasks
sd = sys.argv[1]; head = sys.argv[2] if len(sys.argv) > 2 else None  # e.g. proj.pt
name = os.path.basename(sd.rstrip("/")) + (f"-{head.split('.')[0]}" if head else "")
model = MoEPooled(pool="hid", prefix="", student_dir=sd, tag=f"B-{name}", head_file=head)
tasks = mteb_br_tasks()
t0 = time.time()
res = mteb.evaluate(model, tasks, cache=ResultCache(os.path.join(os.environ.get("RESULTS_DIR", "results"), f"resB/{name}")), encode_kwargs={"batch_size": 256}, raise_error=False)
sc = {r.task_name: round(r.get_score() * 100, 2) for r in res.task_results}
os.makedirs(os.path.join(os.environ.get("RESULTS_DIR", "results"), "resB"), exist_ok=True)
json.dump(sc, open(os.path.join(os.environ.get("RESULTS_DIR", "results"), f"resB/{name}.json"), "w"), indent=1)
print(name, f"{(time.time()-t0)/60:.1f} min", json.dumps(sc))
