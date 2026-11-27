"""Harnais d'évaluation : génère les réponses des cinq configurations du BRIEF §8 sur les deux jeux.

Configurations (même consigne système, celle de configs/policy.md, pour toutes) :
  base          : modèle de base, question seule (pas de bloc d'extraits)
  base_doc      : modèle de base + passage source du cas (plafond)
  base_rag      : modèle de base + RAG (index complet, k = 4)
  ft_rag        : modèle fine-tuné + RAG (k = 4)            -> la cible
  ft_doc        : modèle fine-tuné + passage source (plafond du modèle fine-tuné)
  sft_rag       : adaptateur SFT seul (sans DPO) + RAG, diagnostic ajouté le 2026-11-11
  base_rag_v3   : base + RAG avec la consigne de la politique v3 (les configurations ci-dessus : v2)
  prof_rag_v2, prof_rag_v3 : le professeur (Qwen3.5, OVH) + RAG, voir eval/prof.py
Le RAG cherche dans tout l'index (les documents tenus à part y sont : ils ne sont exclus que de l'entraînement).
Génération : serveur vLLM local (API OpenAI), décodage glouton (température 0), 1 200 tokens de sortie au plus,
contexte 32 k.

Sorties : data/eval/generations/<jeu>__<config>.jsonl (reprise idempotente).
Usage : python -m eval.harnais --config base_rag [--jeu generalisation acquisition] [--modele ministral-base]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re

import httpx

from common.chunks import charger
from common.prompts import consigne_systeme, extraits_message
from ingest.docs import ROOT

CONFIGS = {"base": None, "base_doc": "doc", "base_rag": "rag", "ft_rag": "rag", "ft_doc": "doc", "sft_rag": "rag",
           "base_rag_v3": "rag", "prof_rag_v2": "rag", "prof_rag_v3": "rag",
           "agent_base": "agent", "agent_prof": "agent", "agent_test": "agent",
           # candidats élèves de moins de 30B (demande de Vincent, 2026-11-11), servis par OVH, avec l'outil
           "agent_q38": "agent", "agent_q9": "agent", "agent_mss": "agent", "agent_gpt20": "agent",
           # au-delà de 30B (accord de Vincent, 2026-11-11) : OVH (gpt-oss-120b) ou Spark (vLLM local)
           "agent_gpt120": "agent", "agent_q36moe": "agent", "agent_q122": "agent", "agent_q38loc": "agent",
           "agent_g4moe": "agent", "agent_aw35": "agent",
           "agent_q36auto": "agent", "agent_q38auto": "agent"}   # RAG agentique : eval/agent.py
OUT = ROOT / "data/eval/generations"
# consigne par configuration : v2 pour les configurations évaluées avant le 2026-11-11, v3 sinon
POLITIQUE = {"base_rag_v3": "policy.md", "prof_rag_v3": "policy.md", "prof_rag_v2": "policy_v2.md"}
JEUX = ("generalisation", "acquisition")


def mode_config(config: str) -> str | None:
    """Mode d'extraits ; « ck_<run>_<étape> » : point de contrôle évalué en cours d'entraînement (RAG, politique v3)."""
    if config.startswith("ag_"):          # point de contrôle d'un modèle agentique (eval/agent.py)
        return "agent"
    return "rag" if config.startswith("ck_") else CONFIGS[config]


def config_valide(config: str) -> str:
    if config in CONFIGS or re.fullmatch(r"(ck|ag)_[A-Za-z0-9]+_\d+", config):
        return config
    raise argparse.ArgumentTypeError(f"configuration inconnue : {config}")


def contextes(cas: list[dict], mode: str | None) -> dict[str, list[str]]:
    """Identifiants des sous-morceaux fournis pour chaque cas, selon le mode."""
    if mode is None:
        return {c["id"]: [] for c in cas}
    if mode == "doc":
        return {c["id"]: [c["passage_id"]] for c in cas}
    cache = ROOT / "data/eval/rag_k4.json"          # même RAG pour base_rag et ft_rag
    if cache.exists():
        R = json.load(open(cache))
        if all(c["id"] in R for c in cas):
            return {c["id"]: R[c["id"]] for c in cas}
    from retriever.index import Retriever, embed
    ret = Retriever()
    Q = embed([c["question"] for c in cas]).astype("float32")
    R = json.load(open(cache)) if cache.exists() else {}
    for c, q in zip(cas, Q):
        R[c["id"]] = [x["id"] for x in ret.search(c["question"], k=4, qvec=q)]
    json.dump(R, open(cache, "w"))
    return {c["id"]: R[c["id"]] for c in cas}


def message(question: str, extraits: list[dict]) -> str:
    if not extraits:
        return "Question :\n" + question.strip()
    return extraits_message(extraits, question)


async def generer(jeu: str, config: str, modele: str, url: str, parallele: int) -> None:
    cas = [json.loads(l) for l in open(ROOT / f"data/eval/{jeu}.jsonl", encoding="utf-8")]
    ctx = contextes(cas, mode_config(config))
    ch = charger(ids={i for v in ctx.values() for i in v})
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{jeu}__{config}.jsonl"
    faits = {json.loads(l)["id"] for l in open(out, encoding="utf-8")} if out.exists() else set()
    todo = [c for c in cas if c["id"] not in faits]
    sysp = consigne_systeme(POLITIQUE.get(config, "policy.md" if config.startswith("ck_") else "policy_v2.md"))
    sem, lock = asyncio.Semaphore(parallele), asyncio.Lock()
    async with httpx.AsyncClient(base_url=url, timeout=900) as http:
        async def one(c):
            msgs = [{"role": "system", "content": sysp},
                    {"role": "user", "content": message(c["question"], [ch[i] for i in ctx[c["id"]]])}]
            async with sem:
                r = await http.post("/chat/completions", json={"model": modele, "messages": msgs,
                                                               "max_tokens": 1200, "temperature": 0.0})
                r.raise_for_status()
                d = r.json()
            ch0 = d["choices"][0]
            async with lock:
                with open(out, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"id": c["id"], "config": config, "modele": modele, "extraits": ctx[c["id"]],
                                        "reponse": ch0["message"]["content"], "fin": ch0["finish_reason"],
                                        "usage": d.get("usage")}, ensure_ascii=False) + "\n")
        await asyncio.gather(*(one(c) for c in todo))
    print(f"{jeu} {config} : {len(todo)} réponses générées ({len(faits)} déjà faites)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=config_valide, required=True)
    ap.add_argument("--jeu", nargs="+", default=list(JEUX))
    ap.add_argument("--modele", default="ministral-base")
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--parallele", type=int, default=16)
    a = ap.parse_args()
    for j in a.jeu:
        asyncio.run(generer(j, a.config, a.modele, a.url, a.parallele))


if __name__ == "__main__":
    main()
