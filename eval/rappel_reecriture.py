"""Réécriture de la question en requête médicale avant la recherche, mesurée sans juge (2026-11-24, enseignements 2.85).

Constat (2.83) : le style des assurés coûte 10 à 12 points de bon document parmi les 6 extraits, dont la moitié dès la
recherche hybride (bon document parmi 50 candidats : 81,1 sur les cas de test, 70,3 sur les mêmes sondes réécrites
comme par des assurés). Le reclasseur ne voit que ces 50 candidats : l'entraîner aux deux styles ne peut pas rendre ce
qui manque avant lui. Ici, le modèle servi (le livrable) traduit d'abord la question en une courte requête de
vocabulaire médical (une génération de 60 tokens au plus, sans raisonnement), et la recherche hybride est faite avec :
  Q    la question seule (aujourd'hui) ;
  R    la requête réécrite seule ;
  Q+R  la question suivie de la requête (une seule recherche) ;
  F    fusion par rang (RRF) des listes de Q et de R ;
  U    réunion des 30 premiers de Q et des 30 premiers de R, tous reclassés (montage de l'essai 2.41, ajouté le
       2026-11-24 pour séparer l'effet du montage de celui de la requête ; doc@50 et doc@30 y portent sur la réunion).
Mesures : bon document parmi les 50 et les 30 premiers candidats (plafond du reclasseur), puis, avec le reclasseur en
service (RECLASSEUR, scores calculés sur la question d'origine), bon document et passage exact parmi les 6 extraits
(2 par document au plus), comme retriever/reclasseur_ft.mesurer.
Jeux : frais et assures (cas à passage source, hors champ exclus), sondes_assures (documents de validation),
generalisation (style d'origine, non-régression).
Essai voisin sans gain (2.41, eval/test_reformulation.py, 2026-11-18) : seconde recherche avec une requête de mots-clés
écrite par le MoE de base, candidats réunis (30 + 30) puis reclassés contre la question : jeu assurés, passage 48,8 à
47,9 %, document 59,9 à 61,1 %. Diffère ici : requête écrite par le livrable, plafond du premier étage mesuré (50 et
30 candidats), requête jointe à la question (Q+R), fusion par rang avant la coupe à 30 (F), sondes réécrites. Les candidats de Q viennent de data/retrieval/candidats.jsonl (même recherche).
Étapes : reecrire (appels au serveur vLLM, reprise idempotente, data/retrieval/reecritures__<modele>.jsonl) ;
mesurer (bge-m3, BM25 et reclasseur ; runs/reclasseur_ft/mesure_reecriture__<modele>.json).
Usage : python -m eval.rappel_reecriture reecrire --modele mes [--parallele 2] [--max 5]
        RECLASSEUR=runs/reclasseur_ft/modele python -m eval.rappel_reecriture mesurer --modele mes [--nom suffixe]
        ENCODEUR=runs/encodeur_ft/modele INDEX_DENSE=data/index_ft/dense.npy RECLASSEUR=... python -m
          eval.rappel_reecriture mesurer --modele mes --recalculer-q --nom encodeur_ft     (encodeur entraîné, 2.88)
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import json
import os
import time

import httpx

from ingest.docs import ROOT
from retriever.reclasseur_ft import D, OUT, charger_candidats, doc, selection, split

JEUX = ("frais", "assures", "sondes_assures", "generalisation")
CONSIGNE = ("Tu prépares une recherche dans une base de recommandations médicales françaises (HAS, sociétés savantes, "
            "Assurance maladie). Réécris la question ci-dessous en une requête de recherche courte (10 à 25 mots) : "
            "termes médicaux exacts (maladie, symptôme, médicament, examen, population, âge), synonymes utiles, sans "
            "formule de politesse, sans phrase, sans prénom ni nom de personne. Garde les éléments du cas qui comptent (âge, durée, signe de gravité). "
            "Réponds par la requête seule, sur une ligne.")


def demandes() -> list[dict]:
    _, val = split()
    return [c for c in charger_candidats() if c["jeu"] in JEUX
            and (c["jeu"] not in ("sondes", "sondes_assures") or doc(c["passage_id"]) in val)]


async def reecrire(a) -> None:
    p = D / f"reecritures__{a.modele}.jsonl"
    deja = {json.loads(l)["id"] for l in open(p, encoding="utf-8")} if p.exists() else set()
    R = [c for c in demandes() if c["id"] not in deja][: a.max or None]
    print(f"{len(R)} questions à réécrire ({len(deja)} déjà faites)", flush=True)
    http, sem, lock, t0 = httpx.AsyncClient(base_url=a.url, timeout=120), asyncio.Semaphore(a.parallele), asyncio.Lock(), time.time()
    fait = 0

    async def un(c):
        nonlocal fait
        corps = {"model": a.modele, "max_tokens": 60, "temperature": 0.0,
                 "chat_template_kwargs": {"enable_thinking": False},
                 "messages": [{"role": "system", "content": CONSIGNE}, {"role": "user", "content": c["question"]}]}
        async with sem:
            for essai in range(3):
                try:
                    r = await http.post("/chat/completions", json=corps)
                    r.raise_for_status()
                    break
                except httpx.HTTPError as e:
                    if essai == 2:
                        print(f"erreur {c['id']} : {type(e).__name__}", flush=True)
                        return
                    await asyncio.sleep(10)
        req = (r.json()["choices"][0]["message"].get("content") or "").strip().splitlines()
        async with lock:
            with open(p, "a", encoding="utf-8") as f:
                f.write(json.dumps({"id": c["id"], "jeu": c["jeu"], "requete": req[0] if req else ""},
                                   ensure_ascii=False) + "\n")
            fait += 1
            if a.max or fait % 100 == 0:
                print(f"{fait}/{len(R)} ({time.time() - t0:.0f} s) {c['question'][:80]!r} -> {req[0] if req else ''!r}",
                      flush=True)
    await asyncio.gather(*(un(c) for c in R))


def mesurer(a) -> None:
    from retriever.index import ICFG, Retriever, embed
    from retriever.reclasseur_ft import Reclasseur, textes
    suffixe = f"__{a.nom}" if a.nom else ""   # autre reclasseur ou autre réglage : ne pas écraser la mesure
    W = {(x := json.loads(l))["id"]: x["requete"] for l in open(D / f"reecritures__{a.modele}.jsonl", encoding="utf-8")}
    C = [c for c in demandes() if W.get(c["id"])]
    print(f"{len(C)} questions réécrites", flush=True)
    ret, T = Retriever(), textes()
    rc = Reclasseur(os.environ.get("RECLASSEUR") or str(OUT / "modele"))
    pos = {cid: i for i, cid in enumerate(ret.ids)}
    res = collections.defaultdict(lambda: collections.defaultdict(list))
    # 2026-11-24 : sélections par cas, pour un test apparié (McNemar) ; la première mesure ne gardait que des moyennes
    fsel = open(OUT / f"selections_reecriture__{a.modele}{suffixe}.jsonl", "w", encoding="utf-8")
    t0 = time.time()
    for b in range(0, len(C), 128):
        lot = C[b:b + 128]
        VR = embed([W[c["id"]] for c in lot]).astype("float32")
        VQR = embed([c["question"] + "\n" + W[c["id"]] for c in lot]).astype("float32")
        # --recalculer-q (2026-11-24, 2.88) : candidats de la question recalculés avec l'encodeur actif (ENCODEUR,
        # INDEX_DENSE), sinon ceux de data/retrieval/candidats.jsonl (encodeur d'origine)
        VQ = embed([c["question"] for c in lot]).astype("float32") if a.recalculer_q else [None] * len(lot)
        for c, vr, vqr, vq in zip(lot, VR, VQR, VQ):
            L = {"Q": [x["id"] for x in ret.search(c["question"], k=50, qvec=vq)] if a.recalculer_q else c["candidats"],
                 "R": [x["id"] for x in ret.search(W[c["id"]], k=50, qvec=vr)],
                 "Q+R": [x["id"] for x in ret.search(c["question"] + "\n" + W[c["id"]], k=50, qvec=vqr)]}
            rrf = collections.defaultdict(float)
            for v in ("Q", "R"):
                for r, x in enumerate(L[v]):
                    rrf[x] += 1.0 / (ICFG["rrf_k"] + r + 1)
            L["F"] = sorted(rrf, key=lambda x: -rrf[x])[:50]
            L["U"] = list(dict.fromkeys(L["Q"][:30] + L["R"][:30]))
            uni = sorted({x for v in L.values() for x in v[:30]} & set(pos))
            S = dict(zip(uni, rc.scores(c["question"], [T[x] for x in uni])))
            bon, pas = doc(c["passage_id"]), c["passage_id"]
            ligne = {"id": c["id"], "jeu": c["jeu"], "famille": c["famille"], "passage_id": pas}
            for v, lst in L.items():
                cut = lst if v == "U" else lst[:30]
                sel = selection(cut, [S[x] for x in cut], k=6)
                ligne[v] = {"top30": cut, "extraits": sel}
                for g in (c["jeu"], f"{c['jeu']}:{c['famille']}"):
                    res[g][f"{v}:doc@50"].append(bon in {doc(x) for x in (lst if v == "U" else lst[:50])})
                    res[g][f"{v}:doc@30"].append(bon in {doc(x) for x in cut})
                    res[g][f"{v}:doc@6"].append(bon in {doc(x) for x in sel})
                    res[g][f"{v}:passage@6"].append(pas in sel)
            fsel.write(json.dumps(ligne, ensure_ascii=False) + "\n")
        print(f"{b + len(lot)}/{len(C)} ({time.time() - t0:.0f} s)", flush=True)
    fsel.close()
    out = {g: {"n": len(v["Q:doc@6"]), **{m: round(100 * sum(x) / len(x), 1) for m, x in v.items()}}
           for g, v in sorted(res.items())}
    json.dump(out, open(OUT / f"mesure_reecriture__{a.modele}{suffixe}.json", "w"), ensure_ascii=False, indent=1)
    for g in JEUX:
        if g in out:
            print(g, out[g]["n"], "  ".join(f"{v}: {out[g][f'{v}:doc@50']:.1f} / {out[g][f'{v}:doc@30']:.1f} / "
                                            f"{out[g][f'{v}:doc@6']:.1f} / {out[g][f'{v}:passage@6']:.1f}"
                                            for v in ("Q", "R", "Q+R", "F", "U") if f"{v}:doc@6" in out[g]), flush=True)
    print("(bon document parmi 50 / 30 candidats / 6 extraits ; passage exact parmi 6 extraits)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("etape", choices=["reecrire", "mesurer"])
    ap.add_argument("--modele", default="mes")
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--parallele", type=int, default=2)
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--nom", default="", help="mesurer : suffixe des fichiers de sortie")
    ap.add_argument("--recalculer-q", action="store_true",
                    help="mesurer : candidats de la question recalculés (encodeur entraîné : ENCODEUR et INDEX_DENSE)")
    a = ap.parse_args()
    if a.etape == "reecrire":
        asyncio.run(reecrire(a))
    else:
        mesurer(a)


if __name__ == "__main__":
    main()
