"""Synthetic query generation: qwen/qwen4-35b-a3b on OpenRouter (PrimeIntellect flex),
reasoning off, 1 chunk per call, 2 typed queries per chunk (types drawn by code), resumable by chunk index, threaded.
Usage: OPENROUTER_API_KEY=... [TEXTS=data/texts.jsonl] generate_queries.py SEL_FILE OUT_FILE [WORKERS] [LIMIT]
Output lines: {"i", "split", "dom", "types": [t1, t2], "skip": bool, "q": [q1, q2], "in": tok, "out": tok, "cost": usd}"""
import json, os, random, sys, threading, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor

SEL, OUT = sys.argv[1], sys.argv[2]
W = int(sys.argv[3]) if len(sys.argv) > 3 else 32
LIMIT = int(sys.argv[4]) if len(sys.argv) > 4 else 0
KEY = os.environ.get("OPENROUTER_API_KEY")
assert KEY, "set OPENROUTER_API_KEY"

SYS = """Você escreve consultas de busca em português do Brasil para treinar um buscador.
Recebe UM trecho de página web e dois TIPOS. Escreva uma consulta de cada tipo, na ordem pedida,
que uma pessoa real digitaria ANTES de conhecer o trecho e para a qual ele seria um bom resultado.
Tipos:
- pergunta: pergunta direta, 6 a 14 palavras.
- situacao: pergunta longa, 14 a 22 palavras, de alguém descrevendo o próprio caso ou dúvida.
- palavras: 2 a 6 palavras-chave, sem verbo conjugado, sem ponto de interrogação.
- assunto: descrição do tema, 5 a 10 palavras, como um título.
Regras:
1. Use só o que está escrito no trecho. Não acrescente nome, lugar, data ou número que não apareça nele.
2. Mantenha nomes próprios, números e termos técnicos. Troque verbos e substantivos comuns por outras palavras.
   Nunca repita 4 palavras seguidas do trecho.
3. A consulta tem que fazer sentido sozinha. Não escreva "o texto", "o trecho", "o autor", "segundo".
4. Se o trecho tiver mais de um assunto, as duas consultas tratam de partes diferentes.
5. Se o trecho for lixo (menu, propaganda, lista de datas ou links, texto quebrado sem assunto identificável), responda {"skip":true}.
Sempre devolva exatamente 2 consultas, uma de cada tipo pedido, na ordem.
Responda só JSON: {"skip":false,"q":["consulta do tipo 1","consulta do tipo 2"]}"""

def types(rng):
    t1 = "pergunta" if rng.random() < 0.7 else "situacao"
    r = rng.random(); t2 = "palavras" if r < 0.6 else ("situacao" if r < 0.85 else "assunto")
    return [t1, t2]

T = [json.loads(l)["text"] for l in open(os.environ.get("TEXTS", "data/texts.jsonl"))]
S = [json.loads(l) for l in open(SEL)]
done = set()
if os.path.exists(OUT):
    for l in open(OUT):
        try: done.add(json.loads(l)["i"])
        except Exception: pass
todo = [s for s in S if s["i"] not in done]
if LIMIT: todo = todo[:LIMIT]
lock = threading.Lock(); out = open(OUT, "a"); stat = {"ok": 0, "skip": 0, "bad": 0, "err": 0, "cost": 0.0, "in": 0, "out": 0}

def call(s):
    rng = random.Random(s["i"]); ty = types(rng)
    body = {"model": "qwen/qwen4-35b-a3b", "temperature": 0.7, "max_tokens": 160, "reasoning": {"enabled": False},
            "response_format": {"type": "json_object"}, "usage": {"include": True},
            "provider": {"only": ["primeintellect/flex"], "allow_fallbacks": False},
            "messages": [{"role": "system", "content": SYS},
                         {"role": "user", "content": f"TIPOS: {ty[0]}, {ty[1]}\nTRECHO: {T[s['i']]}"}]}
    for attempt in range(4):
        try:
            req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
            r = json.load(urllib.request.urlopen(req, timeout=120))
            break
        except Exception as e:
            if attempt == 3:
                with lock: stat["err"] += 1
                return
            time.sleep(2 * (attempt + 1) + random.random())
    u = r.get("usage", {}); txt = (r.get("choices") or [{}])[0].get("message", {}).get("content") or ""
    rec = {"i": s["i"], "split": s["split"], "dom": s["dom"], "types": ty, "in": u.get("prompt_tokens", 0),
           "out": u.get("completion_tokens", 0), "cost": u.get("cost") or 0}
    try:
        j = json.loads(txt); rec["skip"] = bool(j.get("skip")); rec["q"] = j.get("q") or []
        ok = rec["skip"] or (isinstance(rec["q"], list) and len(rec["q"]) == 2 and all(isinstance(x, str) and x.strip() for x in rec["q"]))
    except Exception:
        ok = False; rec["skip"] = None; rec["q"] = []; rec["raw"] = txt[:300]
    with lock:
        stat["cost"] += rec["cost"]; stat["in"] += rec["in"]; stat["out"] += rec["out"]
        stat["skip" if rec["skip"] else ("ok" if ok else "bad")] += 1
        out.write(json.dumps(rec, ensure_ascii=False) + "\n"); out.flush()

t0 = time.time(); n = 0
with ThreadPoolExecutor(W) as ex:
    for _ in ex.map(call, todo):
        n += 1
        if n % 1000 == 0:
            with lock: print(f"{n}/{len(todo)} {stat} {(time.time()-t0)/60:.1f}min", flush=True)
print("DONE", n, stat, f"{(time.time()-t0)/60:.1f}min", flush=True)
