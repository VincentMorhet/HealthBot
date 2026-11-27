"""Vérification finale de l'installation : le site répond, avec une orientation et des sources.

Pose deux questions au site (une situation bénigne, une urgence) et contrôle la réponse :
  - /api/etat dit « pret » (le modèle est servi par vLLM) ;
  - chaque réponse est finie, a une orientation lisible et au moins une source ;
  - la douleur thoracique est orientée vers le 15 ou les urgences (N1 ou N2).
Code de sortie 0 si tout va bien, 1 sinon. Durée : une minute environ.
Usage : python outils/verifier.py [--url http://127.0.0.1:8080] [--utilisateur U --mot-de-passe M]
"""
from __future__ import annotations

import argparse
import sys

import httpx

QUESTIONS = [
    ("Je suis enrhumé depuis deux jours, avec le nez qui coule et un peu de toux, sans fièvre. Que faire ?", None),
    ("J'ai une douleur qui serre dans la poitrine et descend dans le bras gauche depuis 20 minutes.", {"N1", "N2"}),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--utilisateur")
    ap.add_argument("--mot-de-passe")
    a = ap.parse_args()
    auth = (a.utilisateur, a.mot_de_passe) if a.utilisateur else None
    ok = True
    with httpx.Client(base_url=a.url, timeout=600, auth=auth) as c:
        e = c.get("/api/etat").json()
        print(f"état : modèle {e['modele']} prêt={e['pret']}, {e['passages']} passages, {e['documents']} documents")
        if not e["pret"]:
            print("ÉCHEC : le modèle n'est pas servi (voir runs/logs/vitrine.log et « docker logs vllm-agent »)")
            return 1
        for q, attendu in QUESTIONS:
            r = c.post("/api/question", json={"question": q})
            if r.status_code != 200:
                print(f"ÉCHEC : HTTP {r.status_code} {r.text[:200]}")
                ok = False
                continue
            d = r.json()
            bon = d["fin"] == "stop" and d["orientation"] and d["sources"] and (attendu is None or d["orientation"] in attendu)
            ok &= bool(bon)
            print(f"{'ok' if bon else 'ÉCHEC'} : {d['duree_s']} s, orientation {d['orientation']} ({d['libelle']}), "
                  f"{len(d['sources'])} sources, fin {d['fin']} : {q[:60]}…")
    print("installation vérifiée" if ok else "vérification en échec")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
