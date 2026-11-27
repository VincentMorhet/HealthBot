"""Accès aux sous-morceaux (data/chunks/chunks.jsonl) sans tout garder en mémoire."""
from __future__ import annotations

import json

from ingest.docs import ROOT

CHUNKS = ROOT / "data/chunks/chunks.jsonl"


def charger(ids=None, doc_ids=None) -> dict[str, dict]:
    """Sous-morceaux complets (avec texte) dont l'id est dans `ids` ou le doc_id dans `doc_ids`."""
    ids = set(ids or ())
    doc_ids = set(doc_ids or ())
    out = {}
    with open(CHUNKS, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["id"] in ids or r["doc_id"] in doc_ids:
                out[r["id"]] = r
    return out
