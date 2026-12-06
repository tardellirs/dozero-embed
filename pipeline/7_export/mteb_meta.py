"""ModelMetas for the DoZero models (tardellirs/DoZero-Embed-PT-{1.5M,7.5M}, released 2026-12-06, not in the mteb registry).
Each repo holds two views of one encoder:
- branch `single-vector`: mean pooling (dense), evaluated on all 21 MTEB-BR tasks;
- branch `main`: MaxSim / late interaction (ColBERT-style), evaluated on the 8 search tasks only.
The two views share the model name and differ by revision, so their results land in different revision folders.
The revisions below are the ones evaluated for the leaderboard (later commits only add card and ONNX files; the weights are unchanged)."""
from mteb.models.model_implementations import slm_models as s
from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.models.sentence_transformer_wrapper import SentenceTransformerEncoderWrapper

_SPEC = {  # size: (single-vector sha, main sha, n_parameters, embedding params, active params, hidden)
    "1.5M": ("4108d16982d401f2d1126d3510fc5e579585b813", "b9641266c3f0e0bc7d4cf60a14a36e1460ef71c5", 1_502_144, 516_416, 910_000, 128),
    "7.5M": ("8ed37558bd9d8cb5f2f0158eab68e0338c249c3b", "d98170dc9c445b8d4c4c750d469d79ee898d3888", 7_544_704, 1_041_024, 4_010_000, 256),
}
_COMMON = dict(languages=["por-Latn"], open_weights=True, release_date="2026-12-06", license="apache-2.0",
               public_training_code="https://github.com/tardellirs/dozero-embed", public_training_data=None, use_instructions=False,
               adapted_from=None, superseded_by=None, training_datasets=None)


def _sv(size):
    sv_rev, _, n, emb, act, hid = _SPEC[size]
    name = f"tardellirs/DoZero-Embed-PT-{size}"
    return ModelMeta(loader=SentenceTransformerEncoderWrapper, loader_kwargs=dict(trust_remote_code=True),
                     name=name, revision=sv_rev, model_type=["dense"], n_parameters=n, n_embedding_parameters=emb,
                     n_active_parameters_override=act, memory_usage_mb=round(n * 4 / 2**20) + 1, max_tokens=512,
                     embed_dim=hid, similarity_fn_name=ScoringFunction.COSINE,
                     framework=["Sentence Transformers", "PyTorch", "safetensors"],
                     reference=f"https://huggingface.co/{name}", **_COMMON)


def _mv(size):
    _, mv_rev, n, emb, act, _ = _SPEC[size]
    name = f"tardellirs/DoZero-Embed-PT-{size}"
    base = s.slm_moederncolbert_1_5m  # same loader: sentence-transformers MultiVectorEncoder + trust_remote_code
    return base.model_copy(update=dict(name=name, revision=mv_rev, n_parameters=n, n_embedding_parameters=emb,
                                       n_active_parameters_override=act, memory_usage_mb=round(n * 4 / 2**20) + 1,
                                       max_tokens=512, embed_dim=128, reference=f"https://huggingface.co/{name}", **_COMMON))


dozero_1_5m_sv, dozero_7_5m_sv = _sv("1.5M"), _sv("7.5M")
dozero_1_5m_mv, dozero_7_5m_mv = _mv("1.5M"), _mv("7.5M")
