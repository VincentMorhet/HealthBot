"""Index hybride : BM25 + vecteurs denses bge-m3 (local, GPU du Spark), fusion par rang réciproque.

Construction : python -m retriever.index build
Recherche    : python -m retriever.index search "question" [--k 4]

Fichiers (data/index/) : chunks_ids.json (ordre des lignes), dense.npy (float16, normalisés),
bm25.pkl (statistiques BM25), meta.json (configuration et empreinte de chunks.jsonl).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import math
import pickle
import re
import unicodedata
from collections import Counter
from functools import lru_cache

import numpy as np
import yaml

from ingest.docs import ROOT

CFG = yaml.safe_load(open(ROOT / "configs" / "retriever.yaml", encoding="utf-8"))
ICFG = CFG["index"]
IDX = ROOT / ICFG["repertoire"]
CHUNKS = ROOT / CFG["decoupage"]["sortie"]

STOP = set("""a au aux avec ce ces dans de des du elle en et eux il ils je la le les leur lui ma mais me même mes moi
mon ne nos notre nous on ou par pas pour qu que qui sa se ses son sur ta te tes toi ton tu un une vos votre vous
c d j l m n s t y été être est sont ai as avons avez ont était ces cet cette ceux celle celles dont où si plus
moins très tout tous toute toutes comme ainsi aussi alors donc car ni soit sans sous chez entre vers lors""".split())


def norm_tokens(s: str) -> list[str]:
    s = unicodedata.normalize("NFKD", s.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return [w for w in re.findall(r"[a-z0-9]+", s) if len(w) >= 2 and w not in STOP]


def load_chunks() -> list[dict]:
    return [json.loads(l) for l in open(CHUNKS, encoding="utf-8")]


def passage_text(c: dict) -> str:
    return c["header"] + "\n" + c["text"]


@lru_cache
def encoder():
    import torch
    from sentence_transformers import SentenceTransformer
    # ENCODEUR (2026-11-16) : encodeur entraîné (retriever/encodeur_ft.py), avec INDEX_DENSE pour ses vecteurs
    m = SentenceTransformer(os.environ.get("ENCODEUR") or ICFG["dense"]["modele"],
                            device="cuda" if torch.cuda.is_available() else "cpu",
                            model_kwargs={"torch_dtype": torch.float16})
    m.max_seq_length = ICFG["dense"]["max_tokens"]
    return m


def embed(texts: list[str], batch: int | None = None) -> np.ndarray:
    e = encoder().encode(texts, batch_size=batch or ICFG["dense"]["lot"], normalize_embeddings=True,
                         show_progress_bar=len(texts) > 1000, convert_to_numpy=True)
    return e.astype(np.float16)


# ---------------------------------------------------------------- BM25
class BM25:
    def __init__(self, docs_tokens: list[list[str]], k1: float, b: float):
        self.k1, self.b = k1, b
        self.N = len(docs_tokens)
        self.dl = np.array([len(d) for d in docs_tokens], dtype=np.float32)
        self.avgdl = float(self.dl.mean())
        df = Counter()
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for i, d in enumerate(docs_tokens):
            for w, tf in Counter(d).items():
                self.postings.setdefault(w, []).append((i, tf))
                df[w] += 1
        self.idf = {w: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for w, n in df.items()}
        self.postings = {w: (np.array([p[0] for p in L], dtype=np.int32), np.array([p[1] for p in L], dtype=np.float32))
                         for w, L in self.postings.items()}

    def scores(self, q: list[str]) -> np.ndarray:
        s = np.zeros(self.N, dtype=np.float32)
        norm = self.k1 * (1 - self.b + self.b * self.dl / self.avgdl)
        for w in set(q):
            if w not in self.postings:
                continue
            ids, tf = self.postings[w]
            s[ids] += self.idf[w] * tf * (self.k1 + 1) / (tf + norm[ids])
        return s


def build() -> None:
    IDX.mkdir(parents=True, exist_ok=True)
    chunks = load_chunks()
    ids = [c["id"] for c in chunks]
    print(f"{len(chunks)} sous-morceaux", flush=True)
    bm = BM25([norm_tokens(passage_text(c)) for c in chunks], ICFG["bm25"]["k1"], ICFG["bm25"]["b"])
    with open(IDX / "bm25.pkl", "wb") as f:
        pickle.dump(bm, f)
    print("BM25 écrit", flush=True)
    # tri par longueur pour des lots homogènes (plus rapide), puis remise dans l'ordre
    order = sorted(range(len(chunks)), key=lambda i: chunks[i]["n_tokens"])
    E = embed([passage_text(chunks[i]) for i in order])
    dense = np.zeros_like(E)
    dense[np.array(order)] = E
    np.save(IDX / "dense.npy", dense)
    json.dump(ids, open(IDX / "chunks_ids.json", "w"))
    h = hashlib.sha256(CHUNKS.read_bytes()).hexdigest()
    json.dump({"chunks_sha256": h, "n": len(ids), "config": ICFG}, open(IDX / "meta.json", "w"), indent=1)
    print("index dense écrit", dense.shape, flush=True)


# ---------------------------------------------------------------- recherche
class _Unpickler(pickle.Unpickler):
    """bm25.pkl écrit par « python -m retriever.index build » référence __main__.BM25."""
    def find_class(self, module, name):
        if name == "BM25":
            return BM25
        return super().find_class(module, name)


class Retriever:
    def __init__(self):
        self.chunks = load_chunks()
        meta = json.load(open(IDX / "meta.json"))
        if meta["n"] != len(self.chunks):
            raise RuntimeError("index obsolète : relancer python -m retriever.index build")
        self.ids = json.load(open(IDX / "chunks_ids.json"))
        self.pos = {cid: i for i, cid in enumerate(self.ids)}
        self.dense = np.load(os.environ.get("INDEX_DENSE") or IDX / "dense.npy").astype(np.float32)
        with open(IDX / "bm25.pkl", "rb") as f:
            self.bm = _Unpickler(f).load()
        excl = set(ICFG["filtres"]["exclure_statuts"])
        self.allowed = np.array([c["statut"] not in excl for c in self.chunks])
        self.doc_arr = np.array([c["doc_id"] for c in self.chunks], dtype=object)

    def search(self, query: str, k: int | None = None, exclude_docs: set[str] | None = None,
               only_docs: set[str] | None = None, qvec: np.ndarray | None = None) -> list[dict]:
        k = k or ICFG["k"]
        n = ICFG["candidats_par_methode"]
        mask = self.allowed.copy()
        if exclude_docs:
            mask &= ~np.isin(self.doc_arr, list(exclude_docs))
        if only_docs:
            mask &= np.isin(self.doc_arr, list(only_docs))
        q = qvec if qvec is not None else embed([query])[0].astype(np.float32)
        ds = self.dense @ q
        ds[~mask] = -np.inf
        bs = self.bm.scores(norm_tokens(query))
        bs[~mask] = -np.inf
        rrf = {}
        for scores in (ds, bs):
            top = np.argpartition(-scores, min(n, len(scores) - 1))[:n]
            top = top[np.argsort(-scores[top])]
            for r, i in enumerate(top):
                if np.isfinite(scores[i]):
                    rrf[int(i)] = rrf.get(int(i), 0.0) + 1.0 / (ICFG["rrf_k"] + r + 1)
        best = sorted(rrf, key=lambda i: -rrf[i])[:k]
        return [dict(self.chunks[i], score=rrf[i]) for i in best]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "search"])
    ap.add_argument("query", nargs="?")
    ap.add_argument("--k", type=int, default=None)
    a = ap.parse_args()
    if a.cmd == "build":
        build()
    else:
        r = Retriever()
        for c in r.search(a.query, a.k):
            print(f"{c['score']:.4f} {c['id']} | {c['header'][:160]}")


if __name__ == "__main__":
    main()
