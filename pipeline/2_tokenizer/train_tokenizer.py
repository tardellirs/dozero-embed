"""Train a Portuguese Unigram tokenizer (keeps accents, lowercases) on the decontaminated distillation texts,
with the same specials/ids, pre-tokenizer, post-processor and decoder as a template tokenizer
(the released one used SauerkrautLM-MoEdernColBERT-1.5M's tokenizer as the template).
Usage: train_tokenizer.py TEMPLATE_TOKENIZER_JSON OUT_DIR [VOCAB=16000]"""
import json, os, sys
from tokenizers import Tokenizer, normalizers, trainers, models
orig, out = sys.argv[1], sys.argv[2]; V = int(sys.argv[3]) if len(sys.argv) > 3 else 16000
os.makedirs(out, exist_ok=True)
D = os.environ.get("DATA_DIR", "data")
def it():
    for f in ("texts.jsonl", "sent.jsonl"):
        for l in open(f"{D}/{f}"):
            yield json.loads(l)["text"]
t = Tokenizer.from_file(orig)
t.normalizer = normalizers.Sequence([normalizers.Replace("``", '"'), normalizers.Replace("''", '"'),
                                     normalizers.NFC(), normalizers.Lowercase()])
t.model = models.Unigram()
tr = trainers.UnigramTrainer(vocab_size=V, special_tokens=["<pad>", "<unk>", "[CLS]", "[SEP]", "[MASK]"],
                             unk_token="<unk>", shrinking_factor=0.75, max_piece_length=16, n_sub_iterations=2)
t.train_from_iterator(it(), trainer=tr)
t.add_special_tokens(["[Q] ", "[D] "])
print("vocab", t.get_vocab_size(), "ids", [t.token_to_id(x) for x in ["<pad>", "<unk>", "[CLS]", "[SEP]", "[MASK]", "[Q] ", "[D] "]])
t.save(os.path.join(out, "tokenizer.json"))
cfg = {"tokenizer_class": "PreTrainedTokenizerFast", "model_max_length": 512, "pad_token": "<pad>", "unk_token": "<unk>",
       "cls_token": "[CLS]", "sep_token": "[SEP]", "mask_token": "[MASK]", "padding_side": "right", "truncation_side": "right"}
json.dump(cfg, open(os.path.join(out, "tokenizer_config.json"), "w"), indent=2)
print("enc", t.encode("A situação econômica do país é preocupante, disse o ministro.").tokens)
