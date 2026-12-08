"""Command line: `dozero search`, `dozero similarity`, `dozero encode`.

    dozero search "como renovar o passaporte?" docs.txt --top-k 3
    dozero similarity "O Banco Central manteve a Selic." "A taxa de juros não mudou."
    dozero encode textos.txt -o embeddings.npy
Text files have one text per line (empty lines are skipped).
"""
import argparse
import sys


def _read_lines(path: str) -> list[str]:
    try:
        if path == "-":
            if hasattr(sys.stdin, "reconfigure"):
                sys.stdin.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
            lines = list(sys.stdin)
        else:
            with open(path, encoding="utf-8-sig") as f:
                lines = list(f)
    except FileNotFoundError:
        raise SystemExit(f"dozero: file not found: {path}")
    except UnicodeDecodeError:
        raise SystemExit(f"dozero: {path} is not UTF-8 text; save it as UTF-8 and try again")
    lines = [line.strip() for line in lines if line.strip()]
    if not lines:
        raise SystemExit(f"dozero: no text found in {path} (one text per line)")
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="dozero", description="DoZero: tiny Portuguese embeddings (1.5M / 7.5M / 37.5M parameters).")
    from . import __version__
    ap.add_argument("--version", action="version", version=f"dozero {__version__}")
    ap.add_argument("--model", default="7.5M", help='"7.5M" (default), "1.5M", "37.5M" (research preview), a repo id or a local directory')
    # --model is accepted before or after the subcommand
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    sub = ap.add_subparsers(dest="cmd", required=True, parser_class=lambda **kw: argparse.ArgumentParser(parents=[common], **kw))
    s = sub.add_parser("search", help="rank the lines of a text file for a query")
    s.add_argument("query"); s.add_argument("docs", help="text file, one document per line ('-' = stdin)")
    s.add_argument("--top-k", type=int, default=5); s.add_argument("--single", action="store_true", help="use the single-vector view instead of MaxSim")
    m = sub.add_parser("similarity", help="cosine similarity of two texts")
    m.add_argument("a"); m.add_argument("b")
    e = sub.add_parser("encode", help="single-vector embeddings of the lines of a text file -> .npy")
    e.add_argument("texts", help="text file, one text per line ('-' = stdin)"); e.add_argument("-o", "--output", required=True)
    a = ap.parse_args(argv)

    if a.cmd == "search" and a.top_k < 1:
        ap.error("--top-k must be at least 1")
    from .model import DoZero
    try:
        model = DoZero(a.model)
    except ValueError as err:
        ap.error(str(err))
    if a.cmd == "search":
        docs = _read_lines(a.docs)
        for h in model.search(a.query, docs, top_k=a.top_k, view="single" if a.single else "maxsim"):
            print(f"{h.rank:>2}. [{h.score:.3f}] {h.text}")
    elif a.cmd == "similarity":
        print(f"{model.similarity(a.a, a.b):.4f}")
    else:
        import numpy as np
        texts = _read_lines(a.texts)
        emb = model.encode(texts, show_progress=len(texts) > 256)
        np.save(a.output, emb)
        print(f"saved {emb.shape[0]} x {emb.shape[1]} embeddings to {a.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
