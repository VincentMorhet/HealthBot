"""Reconstruit data/index/bm25.pkl à partir de data/chunks/chunks.jsonl (une demi-minute, sans GPU).

Le fichier BM25 n'est pas publié sur Hugging Face : c'est un pickle, qu'il vaut mieux produire soi-même que
télécharger. Ce script vérifie d'abord que data/chunks/chunks.jsonl correspond à data/index/meta.json.
Usage (racine du dépôt) : PYTHONPATH=. python outils/construire_bm25.py
"""
from __future__ import annotations

import hashlib
import json
import pickle

from retriever.index import BM25, CHUNKS, ICFG, IDX, load_chunks, norm_tokens, passage_text


def main() -> None:
    meta = json.load(open(IDX / "meta.json", encoding="utf-8"))
    h = hashlib.sha256(CHUNKS.read_bytes()).hexdigest()
    if h != meta["chunks_sha256"]:
        raise SystemExit(f"ARRÊT : {CHUNKS} ne correspond pas à {IDX / 'meta.json'} (empreinte différente)")
    chunks = load_chunks()
    ids = json.load(open(IDX / "chunks_ids.json", encoding="utf-8"))
    if [c["id"] for c in chunks] != ids or len(ids) != meta["n"]:
        raise SystemExit("ARRÊT : sous-morceaux et identifiants de l'index désaccordés")
    bm = BM25([norm_tokens(passage_text(c)) for c in chunks], ICFG["bm25"]["k1"], ICFG["bm25"]["b"])
    with open(IDX / "bm25.pkl", "wb") as f:
        pickle.dump(bm, f)
    print(f"BM25 écrit : {IDX / 'bm25.pkl'} ({len(chunks)} sous-morceaux)")


if __name__ == "__main__":
    main()
