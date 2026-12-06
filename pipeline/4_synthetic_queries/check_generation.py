"""Validity and type gates of a generation file: skip rate, invalid JSON, copied 4-grams, word overlap with the chunk,
length per query type, cost per chunk. Run it inside the data dir (reads texts.jsonl from the working directory).
Usage: check_generation.py GEN_FILE [SEL_FILE]"""
import json, re, sys, statistics as st
T=[json.loads(l)["text"] for l in open("texts.jsonl")]
seen={}
for l in open(sys.argv[1]):
    r=json.loads(l); seen[r["i"]]=r
only=set(json.loads(l)["i"] for l in open(sys.argv[2])) if len(sys.argv)>2 else None
R=[r for r in seen.values() if only is None or r["i"] in only]
valid=lambda r: (not r["skip"]) and isinstance(r.get("q"),list) and len(r["q"])==2 and all(isinstance(x,str) and x.strip() for x in r["q"])
tok=lambda s: re.findall(r"\w+", s.lower())
n=copy4=0; ovl=[]; by={}
for r in R:
    if not valid(r): continue
    ct=tok(T[r["i"]]); grams=set(tuple(ct[k:k+4]) for k in range(len(ct)-3)); cs=set(ct)
    for t,q in zip(r["types"], r["q"]):
        qt=tok(q); n+=1
        c=any(tuple(qt[k:k+4]) in grams for k in range(len(qt)-3)); copy4+=c
        o=sum(1 for w in qt if w in cs)/max(1,len(qt)); ovl.append(o)
        b=by.setdefault(t,[[],[],0]); b[0].append(len(qt)); b[1].append(o); b[2]+=c
print(sys.argv[1], "chunks",len(R),"skip %.3f"%(sum(1 for r in R if r["skip"])/len(R)),"invalid",sum(1 for r in R if not r["skip"] and not valid(r)),
      "| copy4 %.3f"%(copy4/n),"ovl med %.2f"%st.median(ovl), "cost/chunk %.2e"%(sum(r["cost"] for r in R)/len(R)))
for t,(L,O,c) in sorted(by.items()): print(f"  {t:9s} n={len(L)} words med={st.median(L)} ovl med={st.median(O):.2f} copy4={c/len(L):.3f}")
