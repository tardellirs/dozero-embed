"""Build a SentencePiece-style precompiled charsmap (XCDA trie + replacement strings) for llama.cpp's UGM tokenizer.

Layout read by llama.cpp (src/llama-vocab.cpp, llm_tokenizer_ugm): uint32 LE byte size of the trie, the trie units
(uint32 LE, darts-clone format), then the replacement strings, each null-terminated. A matched key yields the offset
of its replacement inside the string block.
"""
import struct


def build_charsmap(mapping: dict[str, str]) -> bytes:
    # replacement strings block
    blob = b""
    offs: dict[str, int] = {}
    for rep in dict.fromkeys(mapping.values()):
        offs[rep] = len(blob)
        blob += rep.encode("utf-8") + b"\0"

    # byte trie: node = {"ch": {byte: node}, "val": offset or None}
    root = {"ch": {}, "val": None}
    for key, rep in mapping.items():
        n = root
        kb = key.encode("utf-8")
        assert kb and 0 not in kb
        for b in kb:
            n = n["ch"].setdefault(b, {"ch": {}, "val": None})
        n["val"] = offs[rep]

    units: dict[int, int] = {}   # index -> packed unit
    used_base: set[int] = set()  # each base (index ^ offset) belongs to one node, so a label check cannot hit another node's child
    labels = {0: 0}              # index -> label byte of the unit stored there (root: 0)
    queue = [(root, 0)]
    while queue:
        node, idx = queue.pop(0)
        need = sorted(node["ch"]) + ([0] if node["val"] is not None else [])
        base = 0
        if need:
            base = 1
            while base in used_base or any((base ^ c) in labels for c in need):
                base += 1
            used_base.add(base)
        offset = idx ^ base
        assert offset < (1 << 21)
        units[idx] = (offset << 10) | ((1 << 8) if node["val"] is not None else 0) | labels[idx]
        if node["val"] is not None:
            labels[base] = -1
            units[base] = (1 << 31) | node["val"]
        for c, child in node["ch"].items():
            labels[base ^ c] = c
            queue.append((child, base ^ c))

    size = (max(max(units), max(used_base, default=0) | 0xFF) | 0xFF) + 1
    arr = [0] * size
    for i, u in units.items():
        arr[i] = u
    xcda = struct.pack(f"<{size}I", *arr)
    return struct.pack("<I", len(xcda)) + xcda + blob


def lookup(charsmap: bytes, text: bytes, pos: int = 0):
    """Reference reader, same walk as llama.cpp normalize_prefix(). Returns (matched_len, replacement) or None."""
    n = struct.unpack_from("<I", charsmap)[0]
    arr = struct.unpack_from(f"<{n // 4}I", charsmap, 4)
    reps = charsmap[4 + n:]
    base = lambda u: (u >> 10) << ((u & (1 << 9)) >> 6)
    idx = base(arr[0])
    best = None
    for i in range(pos, len(text)):
        c = text[i]
        if c == 0:
            break
        idx ^= c
        if idx >= len(arr) or (arr[idx] & ((1 << 31) | 0xFF)) != c:
            break
        leaf = (arr[idx] >> 8) & 1
        idx ^= base(arr[idx])
        if leaf:
            off = arr[idx] & ((1 << 31) - 1)
            best = (i - pos + 1, reps[off:reps.index(b"\0", off)])
    return best


def whitespace_mapping() -> dict[str, str]:
    """Every Unicode whitespace character except U+0020 -> U+0020 (what tokenizers' WhitespaceSplit treats as a separator)."""
    return {chr(c): " " for c in range(0x110000) if chr(c).isspace() and c != 0x20 and not 0x1C <= c <= 0x1F}


def dozero_mapping() -> dict[str, str]:
    """What the DoZero tokenizer.json normalizers do before NFC + lowercase: the two quote Replace rules, plus Unicode
    whitespace -> U+0020 (WhitespaceSplit), so the GGUF tokenizes like the Hugging Face tokenizer."""
    m = whitespace_mapping()
    m.update({"``": '"', "''": '"'})
    return m


if __name__ == "__main__":
    m = whitespace_mapping()
    m.update({"``": '"', "''": '"'})
    cm = build_charsmap(m)
    for k, v in m.items():
        assert lookup(cm, k.encode()) == (len(k.encode()), v.encode()), repr(k)
    for s in ["a", "`", "'x", "é", "▁", "中", "\xa1", "\xc2"]:
        assert lookup(cm, s.encode("utf-8", "surrogatepass") if s != "\xc2" else b"\xc2") is None, repr(s)
    print(f"ok: {len(m)} keys, {len(cm)} bytes")
