"""Lecture des consignes versionnées dans configs/ (politique et prompts), pour qu'un seul texte fasse foi."""
from __future__ import annotations

import json
import re
from functools import lru_cache

from ingest.docs import ROOT

CONFIGS = ROOT / "configs"


def _blocs(md: str) -> list[tuple[str, str, str]]:
    """Liste (titre de section courant, langage, contenu) des blocs de code d'un Markdown."""
    out, titre = [], ""
    pos = 0
    for m in re.finditer(r"^(#{1,6} [^\n]*)$|^```(\w*)\n(.*?)^```", md, re.M | re.S):
        if m.group(1):
            titre = m.group(1).lstrip("#").strip()
        else:
            out.append((titre, m.group(2), m.group(3)))
        pos = m.end()
    return out


def bloc(fichier: str, section: str, langage: str = "text") -> str:
    md = (CONFIGS / fichier).read_text(encoding="utf-8")
    blocs = [b for b in _blocs(md) if b[1] == langage]
    for test in (lambda t: t.lower() == section.lower(), lambda t: t.lower().startswith(section.lower())):
        for titre, _, contenu in blocs:
            if test(titre):
                return contenu.rstrip("\n")
    raise KeyError(f"bloc {langage} de la section « {section} » introuvable dans {fichier}")


@lru_cache
def consigne_systeme(fichier: str = "policy.md") -> str:
    """Consigne système fixe de la politique (identique génération, entraînement, inférence).
    `fichier` permet de relire une version archivée (policy_v2.md) pour les comparaisons."""
    return bloc(fichier, "Consigne système")


def schema(fichier: str, section: str = "Schéma JSON") -> dict:
    return json.loads(bloc(fichier, section, "json"))


def strict(s: dict) -> dict:
    """Schéma compatible avec le mode strict : additionalProperties false et tous les champs requis
    (les champs optionnels deviennent requis, ce qui reste sans effet sur le sens)."""
    s = json.loads(json.dumps(s))

    def walk(x):
        if isinstance(x, dict):
            if x.get("type") == "object" and "properties" in x:
                x["additionalProperties"] = False
                x["required"] = list(x["properties"])
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(s)
    return s


def extraits_message(extraits: list[dict], question: str) -> str:
    """Message utilisateur au format de la politique : extraits numérotés (en-tête + texte), puis la question."""
    parts = ["Extraits fournis :", ""]
    for i, c in enumerate(extraits, 1):
        parts += [f"[Extrait {i}] {c['header']}", c["text"].strip(), ""]
    parts += ["Question :", question.strip()]
    return "\n".join(parts)
