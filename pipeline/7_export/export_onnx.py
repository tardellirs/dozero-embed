"""Export the DoZero encoder to ONNX (input_ids, attention_mask -> last_hidden_state), check parity with PyTorch,
and write a dynamically quantized int8 copy. The same encoder serves both views (mean pooling / Dense 128 for MaxSim),
which sentence-transformers applies on top, so one ONNX file per model covers both branches.
Usage: export_onnx.py MODEL_DIR OUT_DIR"""
import sys, os, json, numpy as np, torch
from transformers import AutoModel, AutoTokenizer

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
tok = AutoTokenizer.from_pretrained(src, trust_remote_code=True)
model = AutoModel.from_pretrained(src, trust_remote_code=True).eval().float()
for layer in model.layers:  # inference: dense MoE path for any length, one chunk (tracing must not bake a chunk loop)
    if hasattr(layer, "ffn"):
        layer.ffn._DICHT_SCHWELLE = float("inf")
        layer.ffn._STUECK_TOKEN = 10**9


class Enc(torch.nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m
    def forward(self, input_ids, attention_mask):
        return self.m(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state


enc = Enc(model).eval()
ex = tok(["Uma frase de exemplo para exportar.", "Outra frase, um pouco mais longa, para ter padding no lote."],
         padding=True, return_tensors="pt")
path = os.path.join(out, "model.onnx")
torch.onnx.export(enc, (ex["input_ids"], ex["attention_mask"]), path, input_names=["input_ids", "attention_mask"],
                  output_names=["last_hidden_state"], opset_version=17, dynamo=False,
                  dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"},
                                "last_hidden_state": {0: "batch", 1: "seq"}})

from onnxruntime.quantization import quantize_dynamic, QuantType
qpath = os.path.join(out, "model_qint8.onnx")
quantize_dynamic(path, qpath, weight_type=QuantType.QInt8)

import onnxruntime as ort
texts = ["Oi.", "Qual é a alíquota do ISS para serviços de saúde em São Paulo?",
         " ".join(["O Banco Central manteve a taxa Selic e sinalizou cautela com a inflação."] * 40)]  # long: hits 511
res = {}
for name, p in (("fp32", path), ("int8", qpath)):
    sess = ort.InferenceSession(p, providers=["CPUExecutionProvider"])
    worst, cosmin = 0.0, 1.0
    for bs_texts in (texts[:1], texts[:2], texts, texts * 11):  # batch sizes 1, 2, 3, 33 with padding
        e = tok(bs_texts, padding=True, truncation=True, max_length=511, return_tensors="pt")
        with torch.inference_mode():
            ref = enc(e["input_ids"], e["attention_mask"]).numpy()
        o = sess.run(None, {"input_ids": e["input_ids"].numpy(), "attention_mask": e["attention_mask"].numpy()})[0]
        m = e["attention_mask"].numpy()[..., None].astype(bool)
        worst = max(worst, float(np.abs((o - ref) * m).max()))
        a = (o * m).sum(1) / m.sum(1); b = (ref * m).sum(1) / m.sum(1)
        cos = (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
        cosmin = min(cosmin, float(cos.min()))
    res[name] = {"max_abs_diff_tokens": worst, "min_cos_mean_pooled": cosmin, "size_mb": round(os.path.getsize(p) / 2**20, 2)}
    print(name, res[name])
json.dump(res, open(os.path.join(out, "parity.json"), "w"), indent=1)
