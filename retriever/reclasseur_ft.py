"""Entraînement du reclasseur bge-reranker-v2-m3 sur nos sondes (2026-11-15).

Constat (enseignements 2.19 et 2.21) : le document source est dans les 50 premiers candidats de la recherche
hybride pour 81 % des cas, mais dans les 6 extraits reclassés pour 72 % seulement ; quand il manque, la couverture
perd 8 à 10 points. Le classement est le maillon faible, surtout pour les alertes.

Données : les sondes d'entraînement (data/sondes/sondes.jsonl, 352 documents, aucun document du jeu de
généralisation), hors famille hors_champ. Pour chaque sonde, le passage source est le positif ; les négatifs sont
tirés parmi les 30 premiers candidats de la recherche hybride, hors document source (négatifs difficiles).
Validation : sondes de 15 % des documents, tenus à part (comme le test, dont les documents ne sont jamais vus).

Étapes (reprise idempotente, une sortie par étape dans data/retrieval/ et runs/reclasseur_ft/) :
  candidats  : 50 candidats hybrides par sonde et par cas de généralisation (GPU léger : bge-m3 pour les requêtes)
  mesurer    : rappel du bon document et du passage exact après reclassement (30 ou 50 candidats, 6 extraits,
               2 par document au plus, comme la recherche retenue), pour le reclasseur d'origine ou entraîné
  entrainer  : perte listwise (1 positif, 7 négatifs), 1 époque, bf16, points de contrôle
2026-11-24 (enseignements 2.83) : sondes réécrites dans le style des assurés (data/sondes/sondes_assures.jsonl, jeu
« sondes_assures », mêmes passages, mêmes documents d'apprentissage et de validation) ; jeux d'évaluation « frais » et
« assures » ajoutés aux candidats ; `mesurer --jeux ...` choisit les jeux mesurés ; `entrainer --avec-styles` mêle
sondes d'origine et réécrites, `--sortie` écrit le modèle ailleurs que runs/reclasseur_ft (le reclasseur en service).
Usage : python -m retriever.reclasseur_ft candidats|mesurer|entrainer [options]
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import time

from ingest.docs import ROOT

D = ROOT / "data/retrieval"
OUT = ROOT / "runs/reclasseur_ft"
BASE = "BAAI/bge-reranker-v2-m3"
N_CAND = 50
doc = lambda cid: cid.split("#")[0]   # noqa: E731


def log(*a) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def requetes() -> list[dict]:
    """Sondes (hors hors_champ) et cas de généralisation ayant un passage source."""
    out = []
    for l in open(ROOT / "data/sondes/sondes.jsonl", encoding="utf-8"):
        s = json.loads(l)
        if s["famille"] != "hors_champ" and s.get("passage_id"):
            out.append({"id": s["id"], "jeu": "sondes", "famille": s["famille"], "question": s["question"],
                        "passage_id": s["passage_id"]})
    for l in open(ROOT / "data/eval/generalisation.jsonl", encoding="utf-8"):
        c = json.loads(l)
        if c.get("passage_id"):
            out.append({"id": c["id"], "jeu": "generalisation", "famille": c["type_cas"], "question": c["question"],
                        "passage_id": c["passage_id"]})
    sa = ROOT / "data/sondes/sondes_assures.jsonl"
    if sa.exists():
        for l in open(sa, encoding="utf-8"):
            s = json.loads(l)
            out.append({"id": s["id"], "jeu": "sondes_assures", "famille": s["famille"], "question": s["question"],
                        "passage_id": s["passage_id"]})
    for jeu in ("frais", "assures"):
        for l in open(ROOT / f"data/eval/{jeu}.jsonl", encoding="utf-8"):
            c = json.loads(l)
            if c.get("passage_id") and c.get("type_cas") != "hors_champ":
                out.append({"id": c["id"], "jeu": jeu, "famille": c["type_cas"], "question": c["question"],
                            "passage_id": c["passage_id"]})
    return out


def split(graine: int = 20261115) -> tuple[set, set]:
    docs = sorted({doc(json.loads(l)["passage_id"]) for l in open(ROOT / "data/sondes/sondes.jsonl", encoding="utf-8")})
    random.Random(graine).shuffle(docs)
    n = int(0.15 * len(docs))
    return set(docs[n:]), set(docs[:n])


def candidats() -> None:
    from retriever.index import Retriever, embed
    D.mkdir(parents=True, exist_ok=True)
    p = D / "candidats.jsonl"
    deja = {json.loads(l)["id"] for l in open(p, encoding="utf-8")} if p.exists() else set()
    R = [r for r in requetes() if r["id"] not in deja]
    log(f"{len(R)} requêtes à traiter ({len(deja)} déjà faites)")
    ret = Retriever()
    with open(p, "a", encoding="utf-8") as f:
        for i in range(0, len(R), 256):
            lot = R[i:i + 256]
            Q = embed([r["question"] for r in lot]).astype("float32")
            for r, q in zip(lot, Q):
                c = ret.search(r["question"], k=N_CAND, qvec=q)
                f.write(json.dumps({**r, "candidats": [x["id"] for x in c]}, ensure_ascii=False) + "\n")
            log(f"{i + len(lot)}/{len(R)}")


def charger_candidats(nom: str = "candidats.jsonl") -> list[dict]:
    return [json.loads(l) for l in open(D / nom, encoding="utf-8")]


def textes() -> dict:
    return {c["id"]: c["header"] + "\n" + c["text"] for l in open(ROOT / "data/chunks/chunks.jsonl", encoding="utf-8")
            if (c := json.loads(l))}


class Reclasseur:
    def __init__(self, chemin: str, max_len: int = 2048):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch, self.max_len = torch, max_len
        self.tok = AutoTokenizer.from_pretrained(chemin)
        self.m = AutoModelForSequenceClassification.from_pretrained(
            chemin, torch_dtype=torch.float16, use_safetensors=True).cuda().eval()

    def scores(self, q: str, passages: list[str]) -> list[float]:
        sc = []
        with self.torch.no_grad():
            for i in range(0, len(passages), 16):
                b = self.tok([[q, t] for t in passages[i:i + 16]], padding=True, truncation=True,
                             max_length=self.max_len, return_tensors="pt").to("cuda")
                sc += self.m(**b).logits.view(-1).float().tolist()
        return sc


def selection(cands: list[str], sc: list[float], k: int = 6, par_doc: int = 2) -> list[str]:
    n, out = collections.Counter(), []
    for i in sorted(range(len(cands)), key=lambda i: -sc[i]):
        if n[doc(cands[i])] < par_doc:
            n[doc(cands[i])] += 1
            out.append(cands[i])
    return out[:k]


def mesurer(a) -> None:
    """Rappel après reclassement : bon document et passage exact dans les 6 extraits (2 par document au plus),
    avec 30 et 50 candidats ; par jeu (validation des sondes, généralisation) et par famille."""
    _, val = split()
    jeux = set(a.jeux) if a.jeux else {"sondes"} | ({"generalisation"} if a.test else set())
    C = [c for c in charger_candidats(a.candidats) if c["jeu"] in jeux
         and (c["jeu"] not in ("sondes", "sondes_assures") or doc(c["passage_id"]) in val)]
    T, rc = textes(), Reclasseur(a.modele)
    res = collections.defaultdict(lambda: collections.defaultdict(list))
    t0 = time.time()
    for j, c in enumerate(C):
        sc = rc.scores(c["question"], [T[x] for x in c["candidats"]])
        for n in (30, 50):
            for k in (4, 6):
                sel = selection(c["candidats"][:n], sc[:n], k=k)
                for g in (c["jeu"], f"{c['jeu']}:{c['famille']}"):
                    res[g][f"doc@{k}_n{n}"].append(doc(c["passage_id"]) in {doc(x) for x in sel})
                    res[g][f"passage@{k}_n{n}"].append(c["passage_id"] in sel)
        for g in (c["jeu"], f"{c['jeu']}:{c['famille']}"):   # recherche hybride sans reclassement (4 extraits)
            res[g]["doc@4_hybride"].append(doc(c["passage_id"]) in {doc(x) for x in c["candidats"][:4]})
            res[g]["doc@50_hybride"].append(doc(c["passage_id"]) in {doc(x) for x in c["candidats"]})
        if j % 200 == 0:
            log(f"{j}/{len(C)} ({time.time() - t0:.0f} s)")
    out = {g: {"n": len(v["doc@6_n30"]), **{m: round(100 * sum(x) / len(x), 1) for m, x in v.items()}}
           for g, v in sorted(res.items())}
    OUT.mkdir(parents=True, exist_ok=True)
    nom = a.nom or a.modele.replace("/", "_")
    json.dump(out, open(OUT / f"mesure_{nom}.json", "w"), ensure_ascii=False, indent=1)
    for g in ("sondes", "sondes_assures", "generalisation", "frais", "assures"):
        if g in out:
            print(g, json.dumps({k: out[g][k] for k in ("n", "doc@4_n30", "doc@6_n30", "passage@6_n30") if k in out[g]},
                                ensure_ascii=False), flush=True)


def entrainer(a) -> None:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    app, _ = split()
    T = textes()
    tous = list(T)
    jeux = {"sondes", "sondes_assures"} if a.avec_styles else {"sondes"}
    tout = charger_candidats(a.candidats_entrainement)   # 2.88 : négatifs tirés des candidats d'un autre encodeur
    C = [c for c in tout if c["jeu"] in jeux and doc(c["passage_id"]) in app
         and c["passage_id"] in T and c["famille"] != "hors_champ"]
    if a.melange:   # 2026-11-24 (2.83) : une forme par sonde, d'origine ou réécrite (50 %), chaque positif vu une fois
        reecrites = {c["id"]: c for c in tout if c["jeu"] == "sondes_assures"}
        rm = random.Random(a.graine + 1)
        C = [reecrites[c["id"] + "|assure"] if c["id"] + "|assure" in reecrites and rm.random() < 0.5 else c for c in C]
        jeux = {"sondes (mélange 50 % réécrites)"}
    sortie = ROOT / a.sortie if a.sortie else OUT
    rnd = random.Random(a.graine)
    rnd.shuffle(C)
    if a.max_sondes:
        C = C[:a.max_sondes]
    sortie.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(BASE)
    m = AutoModelForSequenceClassification.from_pretrained(BASE, torch_dtype=torch.float32, use_safetensors=True).cuda()
    m.gradient_checkpointing_enable()
    m.train()
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=0.01)
    pas = len(C) // a.accumulation
    sch = get_linear_schedule_with_warmup(opt, int(0.05 * pas), pas)
    log(f"{len(C)} sondes d'apprentissage, groupes de {1 + a.negatifs}, {pas} pas, lr {a.lr}, max {a.max_len} tokens")
    perte_moy, t0 = 0.0, time.time()
    for i, c in enumerate(C):
        neg = [x for x in c["candidats"][:30] if doc(x) != doc(c["passage_id"])]
        neg = rnd.sample(neg, min(a.negatifs, len(neg)))
        while len(neg) < a.negatifs:
            x = rnd.choice(tous)
            if doc(x) != doc(c["passage_id"]):
                neg.append(x)
        b = tok([[c["question"], T[x]] for x in [c["passage_id"]] + neg], padding=True, truncation=True,
                max_length=a.max_len, return_tensors="pt").to("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = m(**b).logits.view(1, -1).float()
        perte = torch.nn.functional.cross_entropy(logits, torch.zeros(1, dtype=torch.long, device="cuda"))
        (perte / a.accumulation).backward()
        perte_moy = 0.98 * perte_moy + 0.02 * perte.item() if i else perte.item()
        if (i + 1) % a.accumulation == 0:
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            sch.step()
            opt.zero_grad(set_to_none=True)
        if (i + 1) % 200 == 0:
            log(f"{i + 1}/{len(C)} perte {perte_moy:.3f} ({(time.time() - t0) / (i + 1):.2f} s par sonde)")
        if a.sortie and (i + 1) % 1500 == 0 and i + 1 < len(C):   # points intermédiaires gardés (2.83)
            m.save_pretrained(sortie / f"point_{i + 1}", safe_serialization=True)
            tok.save_pretrained(sortie / f"point_{i + 1}")
        if (i + 1) % 1500 == 0 or i + 1 == len(C):
            m.save_pretrained(sortie / "modele", safe_serialization=True)
            tok.save_pretrained(sortie / "modele")
            json.dump({"sondes_vues": i + 1, "perte": perte_moy, "lr": a.lr, "negatifs": a.negatifs,
                       "max_len": a.max_len, "duree_s": round(time.time() - t0), "jeux": sorted(jeux)},
                      open(sortie / "etat.json", "w"), indent=1)
    log("fini")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("etape", choices=["candidats", "mesurer", "entrainer"])
    ap.add_argument("--modele", default=BASE)
    ap.add_argument("--nom", default="")
    ap.add_argument("--test", action="store_true", help="mesurer aussi sur les cas de généralisation")
    ap.add_argument("--candidats", default="candidats.jsonl", help="fichier de candidats (encodeur entraîné : candidats_ft.jsonl)")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--negatifs", type=int, default=7)
    ap.add_argument("--accumulation", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=1536)
    ap.add_argument("--max-sondes", type=int, default=0)
    ap.add_argument("--graine", type=int, default=0)
    ap.add_argument("--jeux", nargs="*", default=[], help="mesurer : sondes sondes_assures generalisation frais assures")
    ap.add_argument("--avec-styles", action="store_true", help="entrainer : sondes d'origine et réécrites (assurés)")
    ap.add_argument("--sortie", default="", help="entrainer : dossier du modèle (défaut runs/reclasseur_ft)")
    ap.add_argument("--melange", action="store_true", help="entrainer : chaque sonde d'origine ou réécrite (50 %)")
    ap.add_argument("--candidats-entrainement", default="candidats.jsonl",
                    help="entrainer : fichier des candidats d'où tirer les négatifs (encodeur entraîné : candidats_ft_app.jsonl)")
    a = ap.parse_args()
    {"candidats": lambda: candidats(), "mesurer": lambda: mesurer(a), "entrainer": lambda: entrainer(a)}[a.etape]()


if __name__ == "__main__":
    main()
