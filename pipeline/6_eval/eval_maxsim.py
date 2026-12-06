"""MaxSim (late-interaction) evaluation of a student on the 8 MTEB-BR search tasks. A dual-view student keeps its own 1_Dense head;
the sentence-transformers module configs ([Q]/[D] prefixes, 32-token queries) come from SauerkrautLM-MoEdernColBERT-1.5M.
Usage: eval_maxsim.py STUDENT_DIR | orig (orig = the 1.5M ColBERT itself, as a reference)   (env TASKS to restrict; env DOCLEN=N overrides document_length, results tagged -dN)"""
import os, shutil, sys, json, time, mteb
from huggingface_hub import snapshot_download
from mteb.cache import ResultCache
from mteb.models.sentence_transformer_wrapper import MultiVectorWrapper
from mteb.models.model_implementations import slm_models as s
REV = "9d360b8b88ae11bea5784bf9012ff509fdd5c2da"
src = snapshot_download("VAGOsolutions/SauerkrautLM-MoEdernColBERT-1.5M", revision=REV)
arg = sys.argv[1]
if arg == "orig":
    path, tag = src, "orig"
else:
    path, tag = arg.rstrip("/"), os.path.basename(arg.rstrip("/"))
    if not os.path.isdir(os.path.join(path, "1_Dense")):
        shutil.copytree(os.path.join(src, "1_Dense"), os.path.join(path, "1_Dense"))
    for f in ("modules.json", "config_sentence_transformers.json", "sentence_bert_config.json"):
        shutil.copy(os.path.join(src, f), path)
    if os.environ.get("DOCLEN"):  # the copied config says 512; train_dual_view.py trains with --doclen 180
        cf = os.path.join(path, "config_sentence_transformers.json"); c = json.load(open(cf))
        c["document_length"] = int(os.environ["DOCLEN"]); json.dump(c, open(cf, "w"), indent=2); tag += f"-d{os.environ['DOCLEN']}"
model = MultiVectorWrapper(path, trust_remote_code=True)
try: print("document_length check:", {k: v for k, v in vars(model.model[0]).items() if "length" in k}, flush=True)
except Exception as e_: print("document_length check skipped:", e_, flush=True)
model.mteb_model_meta = s.slm_moederncolbert_1_5m.model_copy(update={"name": f"local/maxsim-{tag}", "revision": None, "release_date": None})
SEARCH = ["Quati", "JurisTCU", "BRTaxQAR", "FaQuADIR", "MedPTRetrieval", "FaqBacenRetrieval", "QuatiReranking", "JurisTCUReranking"]
want = os.environ.get("TASKS", ",".join(SEARCH)).split(",")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mteb_br import mteb_br_tasks
tasks = [t for t in mteb_br_tasks() if t.metadata.name in want]
t0 = time.time()
res = mteb.evaluate(model, tasks, cache=ResultCache(os.path.join(os.environ.get("RESULTS_DIR", "results"), f"resM/{tag}")), encode_kwargs={"batch_size": 64}, raise_error=False)
sc = {r.task_name: round(r.get_score() * 100, 2) for r in res.task_results}
os.makedirs(os.path.join(os.environ.get("RESULTS_DIR", "results"), "resM"), exist_ok=True)
json.dump(sc, open(os.path.join(os.environ.get("RESULTS_DIR", "results"), f"resM/{tag}.json"), "w"), indent=1)
print("MAXSIM", tag, f"{(time.time()-t0)/60:.1f} min", json.dumps(sc))
