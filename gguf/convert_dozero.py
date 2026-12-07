#!/usr/bin/env python
"""Convert a DoZero (ModernBertHashMoEHybridModel, all layers "moe") sentence-transformers dir to GGUF (arch "dozero").

  python convert_dozero.py MODEL_DIR OUT.gguf --outtype f32|f16 --llama-cpp PATH/TO/llama.cpp

MODEL_DIR = the `single-vector` branch of tardellirs/DoZero-Embed-PT-{1.5M,7.5M} (see gguf/README.md).

The hash embedding LayerNorm(Linear(Embedding(id))) has no position / context dependency, so it is baked into a plain
[vocab, hidden] token_embd table. Everything else is a rename / transpose of the checkpoint.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("model_dir"); ap.add_argument("out")
ap.add_argument("--outtype", default="f32", choices=["f32", "f16"])
ap.add_argument("--llama-cpp", default="llama.cpp", help="patched llama.cpp checkout (for gguf-py)")
ap.add_argument("--name", default=None)
a = ap.parse_args()
sys.path.insert(0, str(Path(a.llama_cpp) / "gguf-py"))
import gguf
import torch
from safetensors.torch import load_file

d = Path(a.model_dir)
cfg = json.load(open(d / "config.json"))
assert all(t in ("moe", "attn_moe") for t in cfg["layer_types"]), "conv layers are not supported"
assert cfg["hidden_activation"] == "gelu" and cfg["num_shared_experts"] >= 1
sd = load_file(str(d / "model.safetensors"))
H, L = cfg["hidden_size"], cfg["num_hidden_layers"]
V = sd["embeddings.hash_embeddings.weight"].shape[0]

w = gguf.GGUFWriter(a.out, "dozero")
w.add_name(a.name or d.name)
w.add_type("model")
w.add_file_type(gguf.LlamaFileType.ALL_F32 if a.outtype == "f32" else gguf.LlamaFileType.MOSTLY_F16)
w.add_vocab_size(V)
w.add_context_length(cfg["max_position_embeddings"])
w.add_embedding_length(H)
w.add_block_count(L)
w.add_feed_forward_length(cfg["expert_dim"])
w.add_head_count(cfg["num_attention_heads"])
w.add_head_count_kv(cfg["num_key_value_heads"])
w.add_layer_norm_rms_eps(cfg["norm_eps"])
w.add_rope_freq_base(cfg["rope_theta"])
w.add_causal_attention(False)
w.add_pooling_type(gguf.PoolingType.MEAN)
w.add_expert_count(cfg["num_routed_experts"])
w.add_expert_used_count(cfg["top_k"])
w.add_expert_feed_forward_length(cfg["expert_dim"])
w.add_expert_shared_feed_forward_length(cfg["num_shared_experts"] * cfg["expert_dim"])

# ---- tokenizer: HF Unigram (NFC + Lowercase, WhitespaceSplit + Metaspace(prepend always), [CLS] A [SEP])
tk = json.load(open(d / "tokenizer.json"))
assert tk["model"]["type"] == "Unigram"
vocab = tk["model"]["vocab"]
tokens = [p for p, _ in vocab]; scores = [float(s) for _, s in vocab]
T = gguf.TokenType
special = {t["content"]: t["id"] for t in tk["added_tokens"] if t["id"] < len(vocab)}
types = [T.NORMAL] * len(vocab)
for name, i in special.items():
    types[i] = T.UNKNOWN if name == "<unk>" else T.CONTROL
while len(tokens) < V:  # embedding rows without a vocab piece ([Q] / [D] slots, never produced by the tokenizer)
    tokens.append(f"[UNUSED_{len(tokens)}]"); scores.append(-1e4); types.append(T.UNUSED)
w.add_tokenizer_model("t5")
w.add_token_list(tokens); w.add_token_scores(scores); w.add_token_types(types)
w.add_bos_token_id(special["[CLS]"]); w.add_eos_token_id(special["[SEP]"]); w.add_sep_token_id(special["[SEP]"])
w.add_unk_token_id(special["<unk>"]); w.add_pad_token_id(special["<pad>"]); w.add_mask_token_id(special["[MASK]"])
w.add_add_bos_token(True); w.add_add_eos_token(True); w.add_add_sep_token(False)
w.add_add_space_prefix(True)            # Metaspace prepend_scheme=always
w.add_remove_extra_whitespaces(True)    # WhitespaceSplit
w.add_normalizer_nfc(True); w.add_normalizer_lowercase(True)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ugm_charsmap import build_charsmap, dozero_mapping
w.add_precompiled_charsmap(build_charsmap(dozero_mapping()))  # quote Replace rules + Unicode whitespace, as in tokenizer.json

# ---- tensors
ft = np.float32 if a.outtype == "f32" else np.float16
def add(name, t, keep_f32=False):
    x = t.detach().float().numpy()
    x = np.ascontiguousarray(x.astype(np.float32 if (keep_f32 or x.ndim == 1) else ft))
    w.add_tensor(name, x)

with torch.no_grad():
    e = sd["embeddings.hash_embeddings.weight"].float() @ sd["embeddings.projection.weight"].float().T
    e = torch.nn.functional.layer_norm(e, (H,), sd["embeddings.norm.weight"].float(), sd["embeddings.norm.bias"].float(), 1e-5)
add("token_embd.weight", e)
add("output_norm.weight", sd["norm.weight"])
for i in range(L):
    p, b = f"layers.{i}.", f"blk.{i}."
    add(b + "attn_norm.weight", sd[p + "attention.norm.weight"])
    add(b + "attn_q.weight", sd[p + "attention.Q_proj.weight"])
    add(b + "attn_k.weight", sd[p + "attention.K_proj.weight"])
    add(b + "attn_v.weight", sd[p + "attention.V_proj.weight"])
    add(b + "attn_output.weight", sd[p + "attention.O_proj.weight"])
    add(b + "ffn_norm.weight", sd[p + "ffn_norm.weight"])
    add(b + "ffn_gate_inp.weight", sd[p + "ffn.router.weight"])
    # checkpoint: W_up / W_gate [E, D, H] (x @ W), W_down [E, H, D]; ggml wants [E, out, in] in numpy order
    add(b + "ffn_gate_exps.weight", sd[p + "ffn.W_gate"].permute(0, 2, 1))
    add(b + "ffn_up_exps.weight", sd[p + "ffn.W_up"].permute(0, 2, 1))
    add(b + "ffn_down_exps.weight", sd[p + "ffn.W_down"].permute(0, 2, 1))
    add(b + "ffn_gate_shexp.weight", sd[p + "ffn.shared_gate.weight"])
    add(b + "ffn_up_shexp.weight", sd[p + "ffn.shared_up.weight"])
    add(b + "ffn_down_shexp.weight", sd[p + "ffn.shared_down.weight"])

w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
print("wrote", a.out)
