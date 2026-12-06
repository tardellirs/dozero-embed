"""External dev set for model selection: Portuguese MTEB tasks that are NOT in MTEB-BR (no test-set selection).
Usage: eval_external_dev.py mv MODEL_DIR   (MaxSim view: a sentence-transformers multi-vector dir, e.g. one prepared by eval_maxsim.py)
       eval_external_dev.py sv STUDENT_DIR (single-vector view)
Writes $RESULTS_DIR/resX/<mv|sv>_NAME.json and prints the mean. Env TASKS overrides the task list."""
import os, sys, json, time, mteb
from mteb.cache import ResultCache
mode, path = sys.argv[1], sys.argv[2].rstrip("/"); name = f"{mode}_{os.path.basename(path)}"
MV = ["BelebeleRetrieval", "WikipediaRetrievalMultilingual", "XPQARetrieval", "MintakaRetrieval", "WikipediaRerankingMultilingual"]
SV = ["SICK-BR-STS", "SICK-BR-PC", "MassiveIntentClassification", "SIB200ClusteringS2S"]
want = os.environ["TASKS"].split(",") if os.environ.get("TASKS") else (MV if mode == "mv" else SV)
tasks = list(mteb.get_tasks(tasks=want, languages=["por"], exclusive_language_filter=True))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mteb_br import mteb_br_tasks
br = {t.metadata.name for t in mteb_br_tasks()}
assert not [t.metadata.name for t in tasks if t.metadata.name in br], "task from MTEB-BR in the external dev set"
if mode == "mv":
    from mteb.models.sentence_transformer_wrapper import MultiVectorWrapper
    from mteb.models.model_implementations import slm_models as s
    model = MultiVectorWrapper(path, trust_remote_code=True)
    model.mteb_model_meta = s.slm_moederncolbert_1_5m.model_copy(update={"name": f"local/devext-{name}", "revision": None, "release_date": None})
    bs = 64
else:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from moe_pool import MoEPooled
    model = MoEPooled(pool="hid", prefix="", student_dir=path, tag=f"X-{name}", head_file=None); bs = 256
t0 = time.time()
res = mteb.evaluate(model, tasks, cache=ResultCache(os.path.join(os.environ.get("RESULTS_DIR", "results"), f"resX/{name}")), encode_kwargs={"batch_size": bs}, raise_error=False)
sc = {r.task_name: round(r.get_score() * 100, 2) for r in res.task_results}
os.makedirs(os.path.join(os.environ.get("RESULTS_DIR", "results"), "resX"), exist_ok=True); json.dump(sc, open(os.path.join(os.environ.get("RESULTS_DIR", "results"), f"resX/{name}.json"), "w"), indent=1)
print("DEVEXT", name, f"{(time.time()-t0)/60:.1f} min", f"mean={sum(sc.values())/max(1,len(sc)):.2f}", f"n={len(sc)}/{len(tasks)}", json.dumps(sc), flush=True)
