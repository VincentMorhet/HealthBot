"""RAG agentique (demande de Vincent, 2026-11-11) : le modèle dispose d'un outil `rechercher_documents` sur l'index
hybride (BM25 + bge-m3, quatre extraits par recherche) et décide lui-même de ses recherches (trois au plus), puis
répond selon la consigne de `configs/policy_agent.md` (politique v3 adaptée à l'outil).

Modèles : vLLM local (`--modele ministral-base` ou un adaptateur chargé dans vLLM) ou le professeur Qwen3.5 sur OVH
(`--ovh`). vLLM doit tourner avec `--enable-auto-tool-choice --tool-call-parser mistral` (runs/servir_agent.sh).

Sortie : data/eval/generations/<jeu>__<config>.jsonl, au format de eval.harnais (le juge et les métriques s'appliquent
tels quels), avec en plus « recherches » : [{requete, source, ids}] ; « extraits » = tous les passages renvoyés.
`--stats` : document source retrouvé (première recherche, toutes les recherches), nombre de recherches, comparé au
RAG fixe (question brute, k = 4) -> data/eval/agent_stats.json.

Usage : python -m eval.agent --config agent_base [--modele ministral-base] [--jeu ...] [--ovh] [--max-cas N]
        python -m eval.agent --stats
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import json
import os
import statistics
import threading
import time

import httpx

from common.prompts import consigne_systeme
from eval.harnais import CONFIGS, JEUX, OUT, config_valide
from ingest.docs import ROOT

MAX_RECH = 3
K = 4
PROF = "Qwen3.5-397B-A17B"
RECLASSEUR, N_RECLASSES = os.environ.get("RECLASSEUR", "BAAI/bge-reranker-v2-m3"), 30   # 2026-11-15 : reclasseur entraîné possible
PAR_DOC = 1   # avec reclassement : extraits d'un même document au plus (--par-doc)
SOURCES = {"toutes": None, "HAS": {"has"}, "ANSM": {"ansm_bdpm"}, "interactions": {"ansm_thesaurus"},
           "ameli": {"ameli"}, "vaccination": {"vis"}, "calendrier": {"calendrier"}, "SFMU": {"sfmu"}}
OUTIL = {"type": "function", "function": {
    "name": "rechercher_documents",
    "description": "Recherche dans la base documentaire de santé française et renvoie les quatre extraits les plus "
                   "pertinents, chacun avec son en-tête (source, document, date, statut, section).",
    "parameters": {"type": "object", "properties": {
        "requete": {"type": "string",
                    "description": "Mots-clés précis en français : maladie, symptôme, médicament, population concernée."},
        "source": {"type": "string", "enum": list(SOURCES),
                   "description": "Restreindre la recherche à une source (par défaut : toutes)."}},
        "required": ["requete"]}}}
SYSP = consigne_systeme("policy_agent.md")
FIN_RECH = "Nombre maximal de recherches atteint : réponds maintenant avec les extraits déjà obtenus."


class Recherche:
    """Accès à l'index, protégé par un verrou (appelé depuis plusieurs tâches)."""

    def __init__(self, reclasser: bool = False):
        # 2026-11-14 : sur le GB10, le cache de pages (poids de vLLM, adaptateurs de runs/) est vu comme occupé par
        # CUDA ; sans le rendre, le reclasseur ne trouve plus de mémoire à côté de vLLM (common/liberer_cache.py).
        from common.liberer_cache import liberer
        for d in (os.path.expanduser("~/.cache/huggingface/hub"), str(ROOT / "runs")):
            liberer(d)
        from retriever.index import Retriever, embed
        self.ret, self.embed, self.lock = Retriever(), embed, threading.Lock()
        self.docs = collections.defaultdict(set)
        for c in self.ret.chunks:
            self.docs[c["source_code"]].add(c["doc_id"])
        self.reclasseur = None
        if reclasser:   # 2026-11-13 : bge-reranker-v2-m3 sur 30 candidats, un extrait par document (enseignements 2.19)
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            self.tok = AutoTokenizer.from_pretrained(RECLASSEUR)
            m = AutoModelForSequenceClassification.from_pretrained(RECLASSEUR, torch_dtype=torch.float16,
                                                                   use_safetensors=True)
            # 2026-11-16 : sur le GB10, la création du contexte CUDA à côté de vLLM est parfois refusée quelques
            # minutes (CUDA_ERROR_OUT_OF_MEMORY dans cuDevicePrimaryCtxRetain, 49 Go pourtant disponibles) ; on
            # réessaie dans le processus avant d'abandonner (la boucle relance aussi le processus).
            # 2026-11-17 : 45 essais (15 min, le temps que l'autre client finisse), puis repli sur le processeur
            # (plus lent, mais le point est évalué au lieu d'être perdu).
            self.dev = "cuda"
            for essai in range(45):
                try:
                    self.reclasseur = m.cuda().eval()
                    break
                except (RuntimeError, torch.AcceleratorError) as e:
                    if "out of memory" not in str(e):
                        raise
                    if essai == 44:
                        print("contexte CUDA toujours refusé : reclasseur sur le processeur", flush=True)
                        self.reclasseur, self.dev = m.float().eval(), "cpu"
                        break
                    print(f"contexte CUDA refusé (essai {essai + 1}), nouvel essai dans 20 s", flush=True)
                    for d in (os.path.expanduser("~/.cache/huggingface/hub"), str(ROOT / "runs")):
                        liberer(d)
                    time.sleep(20)

    def reclasser(self, requete: str, cands: list[dict]) -> list[dict]:
        import torch
        paires = [[requete, c["header"] + "\n" + c["text"]] for c in cands]
        sc = []
        with torch.no_grad():
            for i in range(0, len(paires), 16):
                b = self.tok(paires[i:i + 16], padding=True, truncation=True, max_length=2048,
                             return_tensors="pt").to(self.dev)
                sc += self.reclasseur(**b).logits.view(-1).float().tolist()
        n, out = collections.Counter(), []
        for i in sorted(range(len(cands)), key=lambda i: -sc[i]):
            if n[cands[i]["doc_id"]] < PAR_DOC:
                n[cands[i]["doc_id"]] += 1
                out.append(dict(cands[i], score=sc[i]))
        return out[:K]

    def __call__(self, requete: str, source: str) -> list[dict]:
        codes = SOURCES.get(source)
        only = set().union(*(self.docs[s] for s in codes)) if codes else None
        with self.lock:
            for essai in range(6):   # mémoire unifiée du GB10 : manque de mémoire passager quand vLLM et
                try:                 # l'entraînement se succèdent (5 cas perdus au point 48 de sft3, 2026-11-12)
                    q = self.embed([requete]).astype("float32")[0]
                    break
                except Exception as e:   # noqa: BLE001
                    if "out of memory" not in str(e) or essai == 5:
                        raise
                    import torch
                    torch.cuda.empty_cache()
                    time.sleep(5 * (essai + 1))
            if self.reclasseur is None:
                return self.ret.search(requete, k=K, only_docs=only, qvec=q)
            return self.reclasser(requete, self.ret.search(requete, k=N_RECLASSES, only_docs=only, qvec=q))

    def avec_reecriture(self, question: str, requete: str, mode: str) -> list[dict]:
        """2026-11-24 (enseignements 2.85) : recherche d'office faite avec la question et sa réécriture en vocabulaire
        médical (eval/rappel_reecriture.py), reclassement contre la question. QR : une recherche avec la question
        suivie de la requête ; F : fusion par rang (RRF) des listes de la question et de la requête."""
        from retriever.index import ICFG
        textes = [question + "\n" + requete] if mode == "QR" else [question, requete]
        with self.lock:
            for essai in range(6):   # même reprise que __call__ (mémoire unifiée du GB10)
                try:
                    V = self.embed(textes).astype("float32")
                    break
                except Exception as e:   # noqa: BLE001
                    if "out of memory" not in str(e) or essai == 5:
                        raise
                    import torch
                    torch.cuda.empty_cache()
                    time.sleep(5 * (essai + 1))
            if mode == "QR":
                cands = self.ret.search(textes[0], k=N_RECLASSES, qvec=V[0])
            else:
                rrf, par_id = collections.defaultdict(float), {}
                for t, v in zip(textes, V):
                    for r, c in enumerate(self.ret.search(t, k=50, qvec=v)):
                        rrf[c["id"]] += 1.0 / (ICFG["rrf_k"] + r + 1)
                        par_id[c["id"]] = c
                cands = [par_id[i] for i in sorted(rrf, key=lambda i: -rrf[i])[:N_RECLASSES]]
            return self.reclasser(question, cands) if self.reclasseur is not None else cands[:K]


def resultat(extraits: list[dict], debut: int) -> str:
    parts = []
    for n, c in enumerate(extraits, debut):
        parts += [f"[Extrait {n}] {c['header']}", c["text"].strip(), ""]
    return "\n".join(parts).strip() or "Aucun extrait trouvé."


async def derouler(question: str, appel, recherche: Recherche, auto: bool = False, garder: bool = False,
                   reecrire=None, mode_reecriture: str = "F") -> dict:
    """Boucle agent : appels du modèle, exécution des recherches, réponse finale.

    auto (outil hybride, 2026-11-12) : une première recherche avec la question entière est faite d'office et
    présentée comme un appel d'outil déjà passé ; le modèle garde ensuite ses MAX_RECH recherches.
    reecrire (2026-11-24, 2.85) : coroutine question -> requête médicale courte ; la recherche d'office est alors faite
    avec la question et la requête (mode_reecriture QR ou F, Recherche.avec_reecriture). Le modèle voit le même appel
    d'outil qu'avant (la question comme requête)."""
    msgs = [{"role": "system", "content": SYSP}, {"role": "user", "content": question}]
    rech, ids, usages, loop = [], [], [], asyncio.get_running_loop()
    if auto:
        req = question[:500]
        t0, rq = time.time(), ""
        if reecrire:
            rq = (await reecrire(req))[:300]
        if rq:
            res = await loop.run_in_executor(None, recherche.avec_reecriture, req, rq, mode_reecriture)
        else:
            res = await loop.run_in_executor(None, recherche, req, "toutes")
        rech.append({"requete": req, "source": "toutes", "ids": [c["id"] for c in res], "auto": True,
                     **({"reecriture": rq, "mode": mode_reecriture, "duree_s": round(time.time() - t0, 2)}
                        if reecrire else {})})
        ids += [c["id"] for c in res]
        msgs.append({"role": "assistant", "content": None, "tool_calls": [{   # id de 9 caractères (exigence Mistral)
            "id": "auto00000", "type": "function", "function": {
                "name": "rechercher_documents",
                "arguments": json.dumps({"requete": req, "source": "toutes"}, ensure_ascii=False)}}]})
        msgs.append({"role": "tool", "tool_call_id": "auto00000", "name": "rechercher_documents",
                     "content": resultat(res, 1)})
    limite = MAX_RECH + (1 if auto else 0)
    for _ in range(MAX_RECH + 2):
        reste = limite - len(rech)
        contenu, tcs, fin, u = await appel(msgs, reste > 0)
        usages.append(u or {})
        if not tcs or reste <= 0:
            r = {"reponse": contenu, "fin": fin if not tcs else "outil_apres_limite", "recherches": rech,
                 "extraits": list(dict.fromkeys(ids)), "usages": usages}
            if garder:   # parcours complet, pour l'entraînement (datagen/trajectoires.py)
                r["messages"] = msgs + [{"role": "assistant", "content": contenu}]
            return r
        msgs.append({"role": "assistant", "content": contenu or None,
                     "tool_calls": [{"id": t["id"], "type": "function",
                                     "function": {"name": t["function"]["name"],
                                                  "arguments": t["function"].get("arguments") or "{}"}} for t in tcs]})
        for t in tcs:
            try:
                args = json.loads(t["function"].get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            if len(rech) >= limite:
                txt = FIN_RECH
            else:
                req = str(args.get("requete") or question)[:500]
                src = args.get("source") if args.get("source") in SOURCES else "toutes"
                res = await loop.run_in_executor(None, recherche, req, src)
                rech.append({"requete": req, "source": src, "ids": [c["id"] for c in res]})
                txt = resultat(res, len(ids) + 1)
                ids += [c["id"] for c in res]
            msgs.append({"role": "tool", "tool_call_id": t["id"], "name": "rechercher_documents", "content": txt})
    return {"reponse": "", "fin": "boucle", "recherches": rech, "extraits": list(dict.fromkeys(ids)), "usages": usages}


def reglages_ovh(modele: str) -> dict:
    """Sans raisonnement pour les Qwen (comme le professeur), effort faible pour gpt-oss, rien pour Mistral."""
    if modele.startswith("Qwen"):
        return {"reasoning_effort": "none"}
    if modele.startswith("gpt-oss"):
        return {"reasoning_effort": "low"}
    return {}


async def generer(jeu: str, config: str, modele: str, url: str, ovh: bool, parallele: int, max_cas: int,
                  recherche: Recherche, ovh_modele: str = PROF, sans_reflexion: bool = False,
                  auto: bool = False, echantillon: bool = False, reecriture: str | None = None) -> None:
    cas = [json.loads(l) for l in open(ROOT / f"data/eval/{jeu}.jsonl", encoding="utf-8")]
    out = OUT / f"{jeu}__{config}.jsonl"
    faits = {json.loads(l)["id"] for l in open(out, encoding="utf-8")} if out.exists() else set()
    if echantillon:
        from eval.courbe import ids_echantillon
        garder = ids_echantillon()
        cas = [c for c in cas if c["id"] in garder]
    todo = [c for c in cas if c["id"] not in faits][: max_cas or None]
    lock, sem = asyncio.Lock(), asyncio.Semaphore(parallele)
    client = http = None
    if ovh:
        from common.ovh import OVHClient, budget
        b = budget()
        lot = "evaluation_agent" if config == "agent_prof" else f"evaluation_agent__{config}"   # un fichier de coûts par lancement parallèle
        client = OVHClient(lot, [ovh_modele], concurrency=parallele,
                           plafond_eur=min(b["plafond_par_lancement_eur"], b["par_etape_pilote_eur"]["evaluation_agent"]))
        modele = ovh_modele

        async def appel(msgs, outils):
            r = await client.chat(ovh_modele, msgs, max_tokens=1300 if not ovh_modele.startswith("gpt-oss") else 3000,
                                  temperature=0.0,
                                  extra={"tools": [OUTIL], "tool_choice": "auto" if outils else "none",
                                         **reglages_ovh(ovh_modele)})
            return r["content"], r.get("tool_calls") or [], r["finish_reason"], r["usage"]
    else:
        http = httpx.AsyncClient(base_url=url, timeout=900)

        async def appel(msgs, outils):
            corps = {"model": modele, "messages": msgs, "max_tokens": 1200, "temperature": 0.0,
                     "tools": [OUTIL], "tool_choice": "auto" if outils else "none"}
            if sans_reflexion:   # modèles Qwen3.5 et suivants : mode sans raisonnement, comme sur OVH
                corps["chat_template_kwargs"] = {"enable_thinking": False}
            r = await http.post("/chat/completions", json=corps)
            r.raise_for_status()
            d = r.json()
            ch = d["choices"][0]
            return ch["message"].get("content") or "", ch["message"].get("tool_calls") or [], ch["finish_reason"], \
                d.get("usage")

    reecrire = None
    if reecriture:   # 2026-11-24 (2.85) : même consigne et mêmes réglages que la mesure sans juge
        if ovh:
            raise SystemExit("--reecriture : vLLM local seulement")
        from eval.rappel_reecriture import CONSIGNE

        async def reecrire(q):
            r = await http.post("/chat/completions", json={
                "model": modele, "max_tokens": 60, "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "system", "content": CONSIGNE}, {"role": "user", "content": q}]})
            r.raise_for_status()
            lignes = (r.json()["choices"][0]["message"].get("content") or "").strip().splitlines()
            return lignes[0] if lignes else ""

    erreurs = 0

    async def un(c):
        nonlocal erreurs
        async with sem:
            t0 = time.time()
            try:
                # délai total par cas (2026-11-17 : un cas de dpor4f_12 a duré 6 h pour 805 tokens et a bloqué
                # l'évaluation du tour) ; le cas en erreur est repris à la relance
                r = await asyncio.wait_for(derouler(c["question"], appel, recherche, auto, reecrire=reecrire,
                                                    mode_reecriture=reecriture or "F"), timeout=1200)
            except Exception as e:   # noqa: BLE001 - un cas en erreur sera repris à la relance
                erreurs += 1
                print(f"erreur {c['id']} : {type(e).__name__} {str(e)[:200]}", flush=True)
                return
        us = r.pop("usages")
        u = {k: sum((x or {}).get(k, 0) or 0 for x in us) for k in ("prompt_tokens", "completion_tokens")}
        async with lock:
            with open(out, "a", encoding="utf-8") as f:
                f.write(json.dumps({"id": c["id"], "config": config, "modele": modele, **r, "usage": u,
                                    "duree_s": round(time.time() - t0, 1)}, ensure_ascii=False) + "\n")
            if client:
                client.costs.save()

    await asyncio.gather(*(un(c) for c in todo))
    if client:
        client.costs.save()
        await client.close()
        print(f"dépense du lancement {client.depense_lancement():.2f} €", flush=True)
    if http:
        await http.aclose()
    print(f"{jeu} {config} : {len(todo) - erreurs} cas faits, {erreurs} erreurs, {len(faits)} déjà faits", flush=True)


def stats() -> dict:
    doc = lambda cid: cid.split("#")[0]   # noqa: E731
    R = json.load(open(ROOT / "data/eval/rag_k4.json"))
    out = {}
    for jeu in JEUX:
        cas = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / f"data/eval/{jeu}.jsonl", encoding="utf-8")}
        avec = {i: c for i, c in cas.items() if c.get("passage_id")}
        fixe = sum(doc(c["passage_id"]) in {doc(x) for x in R[i]} for i, c in avec.items())
        out[jeu] = {"rag_fixe_k4": {"n": len(avec), "document_trouve": round(100 * fixe / len(avec), 1)}}
        for p in sorted(OUT.glob(f"{jeu}__agent_*.jsonl")) + sorted(OUT.glob(f"{jeu}__ag_*.jsonl")):
            G = [json.loads(l) for l in open(p, encoding="utf-8")]
            G = [g for g in G if g["id"] in avec]
            if not G:
                continue
            src = lambda g: doc(avec[g["id"]]["passage_id"])   # noqa: E731
            premier = [bool(g["recherches"]) and src(g) in {doc(x) for x in g["recherches"][0]["ids"]} for g in G]
            tous = [src(g) in {doc(x) for x in g["extraits"]} for g in G]
            n_r = [len(g["recherches"]) for g in G]
            out[jeu][p.stem.split("__")[1]] = {
                "n": len(G), "document_trouve_1re_recherche": round(100 * statistics.mean(premier), 1),
                "document_trouve_toutes_recherches": round(100 * statistics.mean(tous), 1),
                "recherches_moyenne": round(statistics.mean(n_r), 2),
                "repartition_recherches": dict(sorted(collections.Counter(n_r).items())),
                "sources_demandees": dict(collections.Counter(r["source"] for g in G for r in g["recherches"])),
                "fins": dict(collections.Counter(g["fin"] for g in G))}
    json.dump(out, open(ROOT / "data/eval/agent_stats.json", "w"), ensure_ascii=False, indent=1)
    return out


def regler(extraits: int, par_doc: int) -> None:
    """Nombre d'extraits et extraits par document ; à 6 extraits, la consigne et la description de l'outil, qui
    disent « quatre », sont adaptées (2026-11-13). Appelé aussi par datagen/trajectoires.py (2026-11-15)."""
    global K, PAR_DOC, SYSP
    K, PAR_DOC = extraits, par_doc
    # 2026-11-21 (2.61) : 8 ou 10 extraits possibles (rappel du passage source 46 % à 6 extraits, 57 % à 10).
    mot = {6: "six", 8: "huit", 10: "dix"}.get(K)
    if K != 4 and f"{mot} extraits" not in SYSP:
        SYSP = SYSP.replace("renvoie quatre extraits", f"renvoie {mot} extraits")
        OUTIL["function"]["description"] = OUTIL["function"]["description"].replace("les quatre extraits", f"les {mot} extraits")
        assert f"{mot} extraits" in SYSP and f"{mot} extraits" in OUTIL["function"]["description"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=config_valide, help="agent_* ou ag_<run>_<étape> (point de contrôle)")
    ap.add_argument("--jeu", nargs="+", default=list(JEUX))
    ap.add_argument("--modele", default="ministral-base")
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--ovh", action="store_true")
    ap.add_argument("--ovh-modele", default=PROF, help="modèle du catalogue OVH (par défaut le professeur)")
    ap.add_argument("--parallele", type=int, default=12)
    ap.add_argument("--max-cas", type=int, default=0)
    ap.add_argument("--echantillon", action="store_true",
                    help="sous-ensemble fixe de généralisation (eval.courbe.ECHANTILLON) pour les points de contrôle")
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--sans-reflexion", action="store_true", help="vLLM local : désactive le raisonnement (Qwen3.5+)")
    ap.add_argument("--recherche-auto", action="store_true",
                    help="outil hybride : première recherche d'office avec la question entière")
    ap.add_argument("--reclassement", action="store_true",
                    help="reclasse 30 candidats (bge-reranker-v2-m3) et garde un extrait par document")
    ap.add_argument("--par-doc", type=int, default=1, help="avec --reclassement : extraits d'un même document au plus")
    ap.add_argument("--extraits", type=int, default=4, choices=[4, 6, 8, 10], help="extraits par recherche (consigne et outil adaptés)")
    ap.add_argument("--reecriture", choices=["QR", "F"], default=None,
                    help="avec --recherche-auto : question réécrite en requête médicale par le modèle servi avant la "
                         "recherche d'office (QR : question + requête ; F : fusion par rang) ; enseignements 2.85")
    a = ap.parse_args()
    if a.reecriture and not a.recherche_auto:
        ap.error("--reecriture demande --recherche-auto")
    regler(a.extraits, a.par_doc)
    if a.stats:
        print(json.dumps(stats(), ensure_ascii=False, indent=1))
        return
    recherche = Recherche(a.reclassement)
    for j in a.jeu:
        asyncio.run(generer(j, a.config, a.modele, a.url, a.ovh, a.parallele, a.max_cas, recherche, a.ovh_modele, a.sans_reflexion,
                             a.recherche_auto, a.echantillon, a.reecriture))


if __name__ == "__main__":
    main()
