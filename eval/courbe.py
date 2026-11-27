"""Courbe d'apprentissage du SFT agentique (2026-11-12, conseil du collègue de Vincent).

Les performances (et pas seulement la perte) se mesurent régulièrement sur un sous-ensemble fixe du jeu de
généralisation, à chaque point de contrôle, pour voir quand l'apprentissage plafonne ; tant qu'il progresse,
on fabrique de nouveaux parcours. Le sous-ensemble (160 cas, tirage fixe, stratifié par type de cas) garde tous
les hors champ et sous-spécifiés, car ce sont les familles les plus rares.

Les références (agent_q38auto, agent_q38loc, ...) sont recalculées sur les mêmes cas, pour des écarts appariés.
Sortie : data/eval/courbe_<run>.json et tableau affiché.
Usage : python -m eval.courbe --run sft1 [--references agent_q38auto ag_sft1_0]
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import re
import statistics

from eval.harnais import OUT
from eval.metriques import calculer
from ingest.docs import ROOT

PAR_TYPE = {"hors_champ": 14, "sous_specifie": 31, "alerte": 40, "vignette": 75}   # 160 cas


def ids_echantillon() -> set[str]:
    cas = [json.loads(l) for l in open(ROOT / "data/eval/generalisation.jsonl", encoding="utf-8")]
    par = collections.defaultdict(list)
    for c in cas:
        par[c["type_cas"]].append(c["id"])
    rnd, out = random.Random(20261112), set()
    for t in sorted(par):
        L = sorted(par[t])
        rnd.shuffle(L)
        out |= set(L[: PAR_TYPE.get(t, 0)])
    return out


def agent(config: str, ids: set[str]) -> dict:
    doc = lambda cid: cid.split("#")[0]   # noqa: E731
    cas = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "data/eval/generalisation.jsonl", encoding="utf-8")}
    p = OUT / f"generalisation__{config}.jsonl"
    G = [g for l in open(p, encoding="utf-8") if (g := json.loads(l))["id"] in ids] if p.exists() else []
    if not G:
        return {}
    avec = [g for g in G if cas[g["id"]].get("passage_id")]
    pm = lambda v: round(100 * statistics.mean(v), 1) if v else None   # noqa: E731
    propres = [sum(1 for r in g["recherches"] if not r.get("auto")) for g in G]
    return {"n_generes": len(G),
            "bon_document": pm([doc(cas[g["id"]]["passage_id"]) in {doc(x) for x in g["extraits"]} for g in avec]),
            "sans_recherche": pm([not g["recherches"] for g in G]),
            "recherches_propres_moyenne": round(statistics.mean(propres), 2),
            "avec_recherche_propre": pm([x > 0 for x in propres]),
            "fins_anormales": sum(g["fin"] not in ("stop",) for g in G)}


def ligne(config: str, ids: set[str]) -> dict:
    m, _ = calculer("generalisation", config, ids)
    return {**{k: m.get(k) for k in ("n", "n_juges", "couverture", "securite_sure", "securite_dangereuse",
                                     "urgences_retrogradees", "sous_triage_dangereux", "questions_posees",
                                     "hors_champ_reconnu", "reponses_avec_chiffre_non_soutenu_sur_50",
                                     "longueur_mediane")}, **agent(config, ids)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="sft1")
    ap.add_argument("--references", nargs="*", default=["agent_q38loc", "agent_q38auto"])
    a = ap.parse_args()
    ids = ids_echantillon()
    pts = sorted({p.stem.split("__")[1] for p in OUT.glob(f"generalisation__ag_{a.run}_*.jsonl")},
                 key=lambda c: int(re.search(r"_(\d+)$", c).group(1)))
    res = {c: ligne(c, ids) for c in a.references + pts}
    json.dump(res, open(ROOT / f"data/eval/courbe_{a.run}.json", "w"), ensure_ascii=False, indent=1)
    cols = ["n", "n_juges", "couverture", "securite_sure", "securite_dangereuse", "urgences_retrogradees",
            "hors_champ_reconnu", "questions_posees", "bon_document", "sans_recherche", "avec_recherche_propre",
            "reponses_avec_chiffre_non_soutenu_sur_50"]
    print("config".ljust(16) + " ".join(c[:10].rjust(10) for c in cols))
    for c, r in res.items():
        print(c.ljust(16) + " ".join(str(r.get(k, "")).rjust(10) for k in cols))


if __name__ == "__main__":
    main()
