"""Choose chunks for synthetic-query generation.
- CPU junk pre-filter;
- excludes the 2048-text --holdout (same RNG as the trainers: Random(1234).sample(range(800000), 2048));
- reserves 3000 chunks as dev_syn (queries generated, never trained on);
- N chunks = 35% domain-regex + 65% random.
Run it inside the data dir: it reads texts.jsonl from the working directory (800,000 lines expected for the holdout).
NOTE: the pilot selection of the released models (sel_p1.jsonl) was made with an earlier version without the "caps" junk rule,
the +-3-line guard around dev_syn chunks and the stricter domain regex, so this version does not reproduce it bit for bit.
Later selections must pass the earlier selection files as exclude files.
Writes sel_<tag>.jsonl lines {"i": line index in texts.jsonl, "split": "train"|"dev", "dom": domain or ""}.
Usage: select_chunks.py N TAG [exclude_sel_file ...]"""
import json, random, re, sys

N, TAG = int(sys.argv[1]), sys.argv[2]
excl, guard = set(), set()
for f in sys.argv[3:]:
    for l in open(f):
        r = json.loads(l); excl.add(r["i"])
        if r["split"] == "dev": guard.add(r["i"])  # dev_syn chunks of earlier selections
T = [json.loads(l)["text"] for l in open("texts.jsonl")]
hold = set(i for i in random.Random(1234).sample(range(800000), 2048) if i < len(T))

DATE = re.compile(r"\b(segunda|terça|quarta|quinta|sexta|sábado|domingo)-?(feira)?,? \d{1,2} de \w+ de \d{4}", re.I)
def junk(t):
    w = t.split()
    if len(w) < 40: return "short"
    nonalpha = sum(1 for c in t if c.isdigit() or c in "|>/\\#*=_[]{}<@") / max(1, len(t))
    if nonalpha > 0.12: return "symbols"
    if len(DATE.findall(t)) >= 3: return "dates"
    if t.count(" > ") >= 3 or t.count(" | ") >= 4: return "menu"
    if len(set(w)) / len(w) < 0.4: return "repetitive"
    al = [c for c in t if c.isalpha()]
    if sum(c.isupper() for c in al) / max(1, len(al)) > 0.3: return "caps"  # all-caps menus/headers
    return ""

DOM = {  # word boundaries matter ("lei" matched "leitura/leite"), generic words dropped
    "direito": r"\b(leis?\b|artigo \d|art\. ?\d|decreto|jurisprud|tribuna(l|is)\b|processo judicial|advogad|ju[ií]z(a|es)?\b|sentença|recurso (especial|extraordinário|ordinário|de revista|de apelação)|agravo|STF\b|STJ\b|TST\b|código civil|código penal|constituição|constitucional|contrat(o|os|ual)\b|cláusula|direito d[oe]|réu\b|habeas)",
    "tributos": r"\b(impostos?\b|tribut(o|os|ário|ária|ação)\b|ICMS\b|ISS\b|IPI\b|IRPF\b|IRPJ\b|PIS\b|COFINS\b|alíquota|contribuinte|declaração de imposto|cont[áa]bil|contabilidade|nota fiscal|simples nacional|MEI\b|fisco\b|receita federal)",
    "saude": r"\b(doença|sintoma|tratamento (médico|de saúde|da doença|com)|médic[oa]s?\b|paciente|diagnóstic|remédio|medicamento|hospital|vacina|infecç|câncer|diabetes|pressão arterial|gravidez|cirurgi|saúde\b)",
    "financas": r"\b(banco (central|do brasil)|bancos? (públic|privad|digita)|bancári|cartão de crédito|empréstimo|financiamento|juros\b|investiment|poupança|conta corrente|Pix\b|boleto|tarifa bancária|crédito consignado|previdência|aposentadoria|FGTS\b|INSS\b|banco\b)",
    "servico_publico": r"\b(concurso público|edital|prefeitura|servidor(es)? públic|órgão público|licitação|ministério d|secretaria (municipal|estadual|de estado|d[ae])|governo federal|cartório|CPF\b|RG\b|certidão|carteira de (identidade|trabalho|motorista)|título de eleitor)",
    "educacao": r"\b(escolas?\b|ensino (médio|fundamental|superior|público|a distância)|alun[oa]s?\b|professor(a|es|as)?\b|universidade|vestibular|ENEM\b|matrícula|cursos? (de|superior|técnico)|faculdade|educação\b)",
}
ACR = {"ISS", "IPI", "PIS", "MEI", "RG", "CPF", "STF", "STJ", "TST", "ENEM", "FGTS", "INSS", "IRPF", "IRPJ", "ICMS", "COFINS"}  # count only in upper case
DOMRE = {k: re.compile(v, re.I) for k, v in DOM.items()}
def dom(t):
    hits = {k: sum(1 for m in r.finditer(t) if not (m.group(1).upper() in ACR and m.group(1) != m.group(1).upper())) for k, r in DOMRE.items()}
    k = max(hits, key=hits.get)
    return k if hits[k] >= 3 else ""

rng = random.Random(20261204)
idx = [i for i in range(len(T)) if i not in hold and i not in excl]
rng.shuffle(idx)
WIN = 3  # chunks of one document are consecutive lines (up to 4): lines within +-3 of a dev_syn chunk never get train queries
def near(i, G): return any((i + d) in G for d in range(-WIN, WIN + 1))
stats = {}
good = []
for i in idx:
    j = junk(T[i]); stats[j or "ok"] = stats.get(j or "ok", 0) + 1
    if not j: good.append(i)
    if len(good) >= 8 * N + 3000: break  # 8x (was 4x): the stricter domain regex needs a longer scan to fill the 35%
dev = good[:3000] if not excl else []
guard |= set(dev)
rest = [i for i in good[len(dev):] if not near(i, guard)]
stats["dev_neighbour"] = len(good) - len(dev) - len(rest)
d_items, r_items = [], []
for i in rest:
    d = dom(T[i])
    if d and len(d_items) < int(0.35 * N): d_items.append((i, d))
    elif not d and len(r_items) < N - int(0.35 * N): r_items.append((i, ""))
    if len(d_items) >= int(0.35 * N) and len(r_items) >= N - int(0.35 * N): break
with open(f"sel_{TAG}.jsonl", "w") as f:
    for i in dev: f.write(json.dumps({"i": i, "split": "dev", "dom": dom(T[i])}) + "\n")
    for i, d in d_items + r_items: f.write(json.dumps({"i": i, "split": "train", "dom": d}) + "\n")
from collections import Counter
print("prefilter", stats, "| dev", len(dev), "train", len(d_items) + len(r_items),
      "domains", dict(Counter(d for _, d in d_items)))
