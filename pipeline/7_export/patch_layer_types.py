"""Rename layer_type "attn_moe" -> "moe" in config.json + modeling file (transformers >= 5.12 validates layer_types
against a fixed list, so AutoTokenizer/AutoConfig without trust_remote_code refused "attn_moe"). The modeling code
still accepts the legacy "attn_moe" value. Usage: patch_layer_types.py DIR [DIR ...]"""
import json, sys, pathlib
for d in map(pathlib.Path, sys.argv[1:]):
    m = d / "modeling_modernbert_hash_moe_v10.py"
    s = m.read_text()
    if "_LEGACY_LAYER_TYPES" not in s:
        rep = [
            ('            "conv", "conv", "attn_moe",\n            "conv", "conv", "attn_moe",\n            "conv",         "attn_moe",\n            "conv",         "attn_moe",',
             '            "conv", "conv", "moe",\n            "conv", "conv", "moe",\n            "conv",         "moe",\n            "conv",         "moe",'),
            ('        self.layer_types = list(layer_types)',
             '        # "moe" (attention + MoE FFN) is the serialized name; "attn_moe" is the legacy name, still accepted\n'
             '        self.layer_types = [_LEGACY_LAYER_TYPES.get(t, t) for t in layer_types]'),
            ('            assert t in ("conv", "attn_moe"), f"Unknown layer_type: {t}"',
             '            assert t in ("conv", "moe"), f"Unknown layer_type: {t}"'),
            ('        super().__init__()\n        self.layer_type = layer_type\n',
             '        super().__init__()\n        layer_type = "attn_moe" if layer_type == "moe" else layer_type  # internal name\n        self.layer_type = layer_type\n'),
            ('class ModernBertHashMoEHybridConfig(PretrainedConfig):',
             '_LEGACY_LAYER_TYPES = {"attn_moe": "moe"}\n\n\nclass ModernBertHashMoEHybridConfig(PretrainedConfig):'),
        ]
        for a, b in rep:
            assert s.count(a) == 1, (m, a[:60], s.count(a))
            s = s.replace(a, b)
        m.write_text(s)
    c = d / "config.json"
    cfg = json.loads(c.read_text())
    cfg["layer_types"] = [{"attn_moe": "moe"}.get(t, t) for t in cfg["layer_types"]]
    c.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n")
    print("patched", d, cfg["layer_types"])
