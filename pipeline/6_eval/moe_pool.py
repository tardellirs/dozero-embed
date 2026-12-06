"""Single-vector mteb wrapper for a student dir (mean pooling of the encoder), so it runs on every MTEB-BR task.
Without STUDENT_DIR it wraps SauerkrautLM-MoEdernColBERT-1.5M (reference only).
POOL: 'dense' = ColBERT token vectors (Dense head, per-token L2-normalized) mean-pooled;
      'hid'   = backbone hidden states mean-pooled (no Dense);
      'cls'   = first token hidden state.
PREFIX: '[D] ' / '[Q] ' / '' prepended to every text (doc prefix for everything by default).
For trained students (STUDENT_DIR), the student's own head is used (mean pooling + projection)."""
import os, numpy as np, torch, torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer
from mteb.models.abs_encoder import AbsEncoder
from mteb.models.model_meta import ModelMeta, ScoringFunction

REPO = "VAGOsolutions/SauerkrautLM-MoEdernColBERT-1.5M"
REV = "9d360b8b88ae11bea5784bf9012ff509fdd5c2da"


class MoEPooled(AbsEncoder):
    def __init__(self, pool="dense", prefix="[D] ", qprefix=None, max_len=511, student_dir=None, tag="pooled", head_file="head.pt"):
        self.pool, self.prefix, self.qprefix, self.max_len = pool, prefix, qprefix, max_len
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        src = student_dir or REPO
        kw = {} if student_dir else {"revision": REV}
        self.tok = AutoTokenizer.from_pretrained(src, trust_remote_code=True, **kw)
        self.model = AutoModel.from_pretrained(src, trust_remote_code=True, **kw).to(self.dev).eval()
        self.head = None
        if student_dir and head_file and os.path.exists(os.path.join(student_dir, head_file)):
            self.head = torch.load(os.path.join(student_dir, head_file), map_location=self.dev, weights_only=False)
            self.head.eval()
        elif pool == "dense":
            w = load_file(hf_hub_download(REPO, "1_Dense/model.safetensors", revision=REV))
            self.dense = torch.nn.Linear(128, 128, bias=False).to(self.dev)
            self.dense.weight.data = next(iter(w.values())).to(self.dev).float()
        n_par = sum(p.numel() for p in self.model.parameters())
        self.mteb_model_meta = ModelMeta(loader=None, name=f"local/{tag}" if student_dir else f"{REPO} ({tag})",
            revision=None if student_dir else REV, release_date=None if student_dir else "2026-10-17",
            languages=["por-Latn"], n_parameters=n_par, memory_usage_mb=6, max_tokens=max_len, embed_dim=self.model.config.hidden_size if pool in ("hid", "cls") and self.head is None else 128,
            license="apache-2.0", open_weights=True, public_training_code=None, public_training_data=None,
            framework=["PyTorch"], similarity_fn_name=ScoringFunction.COSINE, use_instructions=False, training_datasets=None)

    @torch.no_grad()
    def _emb(self, texts, prefix):
        out = []
        for i in range(0, len(texts), 256):
            b = [prefix + (t or " ") for t in texts[i:i + 256]]
            enc = self.tok(b, padding=True, truncation=True, max_length=self.max_len, return_tensors="pt").to(self.dev)
            h = self.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).last_hidden_state.float()
            m = enc["attention_mask"].unsqueeze(-1).float()
            if self.head is not None:
                v = self.head((h * m).sum(1) / m.sum(1).clamp(min=1))
            elif self.pool == "cls":
                v = h[:, 0]
            elif self.pool == "hid":
                v = (h * m).sum(1) / m.sum(1).clamp(min=1)
            else:
                t = F.normalize(self.dense(h), dim=-1)
                v = (t * m).sum(1) / m.sum(1).clamp(min=1)
            out.append(F.normalize(v, dim=-1).cpu().numpy())
        return np.concatenate(out)

    def encode(self, inputs, *, task_metadata=None, hf_split=None, hf_subset=None, prompt_type=None, **kw):
        texts = [x for b in inputs for x in b["text"]]
        is_q = prompt_type is not None and "query" in str(prompt_type).lower()
        return self._emb(texts, self.qprefix if (is_q and self.qprefix is not None) else self.prefix)
