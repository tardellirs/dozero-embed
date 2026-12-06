"""Turn a trained student dir into a Sentence Transformers model (Transformer[remote code] + mean Pooling + Normalize),
check it against the eval wrapper, and optionally upload it (private) to the Hub.
Usage: make_st.py STUDENT_DIR OUT_DIR [REPO_ID]"""
import json, os, shutil, sys, numpy as np, torch
sd, out = sys.argv[1].rstrip("/"), sys.argv[2].rstrip("/")
repo = sys.argv[3] if len(sys.argv) > 3 else None
if os.path.exists(out):
    shutil.rmtree(out)
shutil.copytree(sd, out, ignore=shutil.ignore_patterns("1_Dense", "proj.pt", "head.pt", "modules.json", "config_sentence_transformers.json"))
os.makedirs(f"{out}/1_Pooling", exist_ok=True); os.makedirs(f"{out}/2_Normalize", exist_ok=True)
json.dump([{"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
           {"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"},
           {"idx": 2, "name": "2", "path": "2_Normalize", "type": "sentence_transformers.models.Normalize"}], open(f"{out}/modules.json", "w"), indent=1)
json.dump({"word_embedding_dimension": json.load(open(f"{sd}/config.json"))["hidden_size"], "pooling_mode_mean_tokens": True, "pooling_mode_cls_token": False,
           "pooling_mode_max_tokens": False, "include_prompt": True}, open(f"{out}/1_Pooling/config.json", "w"), indent=1)
json.dump({"max_seq_length": 511, "do_lower_case": False}, open(f"{out}/sentence_bert_config.json", "w"), indent=1)
json.dump({"prompts": {}, "default_prompt_name": None, "similarity_fn_name": "cosine"}, open(f"{out}/config_sentence_transformers.json", "w"), indent=1)
from sentence_transformers import SentenceTransformer
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "6_eval"))
from moe_pool import MoEPooled
txt = ["O Banco Central manteve a taxa Selic.", "A seleção brasileira venceu a partida por dois a zero.", "Como faço para renovar meu passaporte?"]
st = SentenceTransformer(out, trust_remote_code=True, device="cuda" if torch.cuda.is_available() else "cpu")
a = st.encode(txt, normalize_embeddings=True)
b = MoEPooled(pool="hid", prefix="", student_dir=sd, head_file=None)._emb(txt, "")
print("ST vs eval-wrapper cosine:", np.round((a * b).sum(1), 5).tolist(), "dim", a.shape)
if repo:
    from huggingface_hub import HfApi, create_repo
    create_repo(repo, private=True, exist_ok=True)  # uses your Hugging Face login / HF_TOKEN
    HfApi().upload_folder(folder_path=out, repo_id=repo, commit_message="upload student model")
    print("uploaded", repo)
