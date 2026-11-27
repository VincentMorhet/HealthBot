"""Format commun des documents du corpus.

Chaque document devient data/docs/<source>/<doc_id>.md, avec un en-tête YAML :

    id               identifiant unique global "<source>:<identifiant stable>"
    source           nom complet de la source (ex. "Haute Autorité de santé (HAS)")
    source_code      code court (has, ameli, vis, ansm_bdpm, ansm_thesaurus, calendrier, sfmu)
    titre            titre du document
    url              URL d'origine
    date_publication AAAA-MM-JJ, AAAA-MM ou AAAA (la plus précise connue), ou null
    statut           "en vigueur" | "ancienne" | "remplacée probable"
    role             rôle du document (recommandation, synthese, fiche, guide, argumentaire, page, rcp...)
    classe           classe de la source (ex. RecommandationsProfessionnelles, sante_grand_public)
    + champs libres éventuels (publication_id, publication_titre, licence, collecte...)

Le corps est du Markdown (titres, listes, tableaux).
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "data" / "docs"

SOURCES = {
    "has": "Haute Autorité de santé (HAS)",
    "ameli": "Assurance Maladie, ameli.fr (rubrique Santé)",
    "vis": "Vaccination Info Service (Santé publique France)",
    "ansm_bdpm": "ANSM, base de données publique des médicaments (RCP)",
    "ansm_thesaurus": "ANSM, thésaurus des interactions médicamenteuses",
    "calendrier": "Ministère de la Santé, calendrier des vaccinations",
    "sfmu": "Société française de médecine d'urgence (SFMU)",
}
STATUTS = {"en vigueur", "ancienne", "remplacée probable"}
REQUIRED = ["id", "source", "source_code", "titre", "url", "date_publication", "statut", "role", "classe"]


def safe_name(s: str) -> str:
    n = re.sub(r"[^A-Za-z0-9_.-]+", "_", s)
    if len(n) > 150:  # tronqué + empreinte pour éviter les collisions entre identifiants longs
        n = n[:141] + "_" + hashlib.sha1(s.encode()).hexdigest()[:8]
    return n


def write_doc(meta: dict, body: str) -> Path:
    meta = dict(meta)
    meta.setdefault("source", SOURCES[meta["source_code"]])
    missing = [k for k in REQUIRED if k not in meta]
    if missing:
        raise ValueError(f"champs manquants {missing} pour {meta.get('id')}")
    if meta["statut"] not in STATUTS:
        raise ValueError(f"statut invalide {meta['statut']}")
    if not meta["id"].startswith(meta["source_code"] + ":"):
        raise ValueError("l'id doit commencer par '<source_code>:'")
    d = DOCS / meta["source_code"]
    d.mkdir(parents=True, exist_ok=True)
    p = d / (safe_name(meta["id"].split(":", 1)[1]) + ".md")
    head = yaml.safe_dump(meta, allow_unicode=True, sort_keys=False, width=1000)
    p.write_text(f"---\n{head}---\n\n{body.strip()}\n", encoding="utf-8")
    return p


def read_doc(p: Path) -> tuple[dict, str]:
    t = p.read_text(encoding="utf-8")
    if not t.startswith("---\n"):
        raise ValueError(f"pas d'en-tête YAML : {p}")
    _, head, body = t.split("---\n", 2)
    return yaml.safe_load(head), body.strip()


def iter_docs(source_code: str | None = None):
    base = DOCS / source_code if source_code else DOCS
    for p in sorted(base.rglob("*.md")):
        yield p


# ---------------------------------------------------------------- dates
MOIS = {"janvier": 1, "janv": 1, "février": 2, "fevrier": 2, "févr": 2, "fevr": 2, "mars": 3, "avril": 4,
        "avr": 4, "mai": 5, "juin": 6, "juillet": 7, "juil": 7, "août": 8, "aout": 8, "septembre": 9,
        "sept": 9, "octobre": 10, "oct": 10, "novembre": 11, "nov": 11, "décembre": 12, "decembre": 12,
        "déc": 12, "dec": 12}
_DATE_FR = re.compile(r"(\d{1,2})(?:er)?\s+([a-zéèûô]+)\.?\s+(\d{4})", re.I)
_MOIS_AN = re.compile(r"\b([a-zéèûô]+)\.?\s+(\d{4})\b", re.I)


def parse_date_fr(s: str) -> str | None:
    """'4 décembre 2013' -> '2013-12-04' ; 'juil. 2019' -> '2019-07' ; sinon None."""
    m = _DATE_FR.search(s)
    if m and m.group(2).lower() in MOIS:
        return f"{int(m.group(3)):04d}-{MOIS[m.group(2).lower()]:02d}-{int(m.group(1)):02d}"
    m = _MOIS_AN.search(s)
    if m and m.group(1).lower() in MOIS:
        return f"{int(m.group(2)):04d}-{MOIS[m.group(1).lower()]:02d}"
    return None
