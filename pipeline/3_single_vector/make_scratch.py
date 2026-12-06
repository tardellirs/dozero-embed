"""Random-init student with the architecture and tokenizer of TEMPLATE_DIR (e.g. configs/dozero-1.5M), for from-scratch training.
Usage: make_scratch.py TEMPLATE_DIR OUT_DIR [SEED] [key=value ...]
Optional key=value pairs override the template config.json (JSON values), e.g. the 7.5M shape from the 1.5M template:
  make_scratch.py configs/dozero-1.5M init/custom 0 hidden_size=256 expert_dim=128 num_hidden_layers=6 num_attention_heads=4 num_key_value_heads=2 hash_projections=64
(layer_types defaults to num_hidden_layers x "moe" when only the depth is given)."""
import json, os, shutil, sys, torch
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModel
src, out = sys.argv[1], sys.argv[2]
rest = sys.argv[3:]; ov = dict(x.split("=", 1) for x in rest if "=" in x); rest = [x for x in rest if "=" not in x]
seed = int(rest[0]) if rest else 0
torch.manual_seed(seed)
shutil.copytree(src, out, dirs_exist_ok=True, ignore=shutil.ignore_patterns("model.safetensors", "proj.pt", "train_args.json", "1_Dense"))
if ov:
    c = json.load(open(os.path.join(src, "config.json")))
    assert all(k in c for k in ov), f"unknown config keys: {[k for k in ov if k not in c]}"
    c.update({k: json.loads(v) for k, v in ov.items()})
    if "num_hidden_layers" in ov and "layer_types" not in ov: c["layer_types"] = ["moe"] * c["num_hidden_layers"]
    json.dump(c, open(os.path.join(out, "config.json"), "w"), indent=2)
cfg = AutoConfig.from_pretrained(out if ov else src, trust_remote_code=True)
m = AutoModel.from_config(cfg, trust_remote_code=True)
sd = {k: v.detach().contiguous() for k, v in m.state_dict().items()}
save_file(sd, os.path.join(out, "model.safetensors"))
print("scratch", out, "params", sum(v.numel() for v in sd.values()), "hidden", cfg.hidden_size, "layers", cfg.num_hidden_layers, "emb std", float(sd["embeddings.hash_embeddings.weight"].std()))
