"""Extrait la partie sous licence ouverte de la base documentaire du projet, pour la publier (outil du mainteneur).

Gardés : les documents dont la licence de réutilisation est connue et ouverte.
  - has        : Haute Autorité de santé, Licence Ouverte 2.0 (Etalab) ;
  - ansm_bdpm  : base de données publique des médicaments (ANSM), licence ouverte de la base.
Écartés tant que leurs conditions de réutilisation ne sont pas vérifiées : ameli, vaccination-info-service (vis),
thésaurus des interactions de l'ANSM, calendrier vaccinal, SFMU.

Les vecteurs denses ne sont pas recalculés : ce sont les lignes de l'index complet (bge-m3), dans le même ordre. Les
statistiques BM25 sont recalculées sur la partie gardée, avec le code de retriever/index.py.
Usage : python outils/exporter_base_ouverte.py --projet /chemin/du/projet --sortie /chemin/de/sortie
Sortie : <sortie>/chunks.jsonl et <sortie>/index/{chunks_ids.json, dense.npy, bm25.pkl, meta.json}.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np

GARDES = ("has", "ansm_bdpm")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--projet", required=True, type=Path)
    ap.add_argument("--sortie", required=True, type=Path)
    a = ap.parse_args()
    sys.path.insert(0, str(a.projet))
    from retriever.index import BM25, ICFG, norm_tokens, passage_text

    src_chunks, src_idx = a.projet / "data/chunks/chunks.jsonl", a.projet / "data/index"
    ids = json.load(open(src_idx / "chunks_ids.json", encoding="utf-8"))
    dense = np.load(src_idx / "dense.npy")
    assert dense.shape[0] == len(ids), "index et identifiants désaccordés"
    (a.sortie / "index").mkdir(parents=True, exist_ok=True)
    gardes, lignes, compte = [], [], collections.Counter()
    with open(src_chunks, encoding="utf-8") as f, open(a.sortie / "chunks.jsonl", "w", encoding="utf-8") as g:
        for i, l in enumerate(f):
            c = json.loads(l)
            assert c["id"] == ids[i], f"ordre différent à la ligne {i}"
            compte[(c["source_code"], c["source_code"] in GARDES)] += 1
            if c["source_code"] in GARDES:
                g.write(l if l.endswith("\n") else l + "\n")
                gardes.append(c)
                lignes.append(i)
    sous = dense[np.array(lignes)]
    np.save(a.sortie / "index/dense.npy", sous)
    json.dump([c["id"] for c in gardes], open(a.sortie / "index/chunks_ids.json", "w", encoding="utf-8"))
    bm = BM25([norm_tokens(passage_text(c)) for c in gardes], ICFG["bm25"]["k1"], ICFG["bm25"]["b"])
    with open(a.sortie / "index/bm25.pkl", "wb") as f:
        pickle.dump(bm, f)
    h = hashlib.sha256((a.sortie / "chunks.jsonl").read_bytes()).hexdigest()
    json.dump({"chunks_sha256": h, "n": len(gardes), "config": ICFG, "sources_gardees": list(GARDES),
               "note": "partie sous licence ouverte de la base du projet ; vecteurs repris de l'index complet"},
              open(a.sortie / "index/meta.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"gardés {len(gardes)} sous-morceaux sur {len(ids)} ; dense {sous.shape} {sous.dtype}")
    print("par source (code, gardé) :", dict(sorted(compte.items())))


if __name__ == "__main__":
    main()
