"""Site de démonstration : l'assistant santé RAG du projet (2026-11-23, demande de Vincent). Prototype de recherche,
servi en local ; aucune question n'est écrite sur disque.

Le site expose la chaîne même des évaluations (eval/agent.py) :
  1. recherche faite d'office avec la question (coupée à 500 caractères) ;
  2. recherche hybride BM25 + bge-m3 sur l'index du projet, 30 candidats reclassés par le reclasseur entraîné
     (RECLASSEUR), 6 extraits dont 2 par document au plus ;
  3. réponse du modèle servi par vLLM (par défaut le livrable fusionné runs/fusion/dpok16_8), selon la consigne
     configs/policy_agent.md, sans raisonnement, température 0 ; le modèle peut relancer trois recherches ;
  4. orientation lue par règle (datagen/filtre.lire_orientation) et sources renvoyées avec leurs métadonnées.
Points d'accès : GET / (page), GET /api/etat, POST /api/question {"question": "..."}.
Accès (2026-11-23, ouverture au réseau local demandée par Vincent) : authentification HTTP sur toutes les
pages, empreinte PBKDF2 salée dans ~/.config/vitrine/acces.json (droits 600) ; `--definir-acces <identifiant>` tire un
mot de passe aléatoire et l'affiche une fois. Le serveur refuse d'écouter hors de la machine sans fichier d'accès.
Trois questions au plus en même temps (le GPU du Spark est partagé) ; au-delà, réponse 429.
Réseaux autorisés (2026-11-23, demande de Vincent : tout 10.10.0.0/24) : `--reseaux 10.10.0.0/24 ...` ; toute autre
adresse reçoit 403 (la machine elle-même est toujours autorisée).
Usage : RECLASSEUR=runs/reclasseur_ft/modele PYTHONPATH=. .venv/bin/python -m vitrine.serveur [--port 8080]
        [--hote 127.0.0.1] [--modele mes] [--url http://127.0.0.1:8000/v1]   (lanceur : runs/vitrine.sh)
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import hmac
import ipaddress
import json
import os
import secrets
import mimetypes
import statistics
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx

from datagen.filtre import lire_orientation
from eval import agent

STATIC = Path(__file__).resolve().parent / "static"
MAX_QUESTION = 2000
LIBELLES = {"N1": "Appeler le 15 immédiatement", "N2": "Aller aux urgences sans attendre",
            "N3": "Consulter un médecin dans les 24 h", "N4": "Prendre rendez-vous avec votre médecin",
            "N5": "Autosoins et conseil du pharmacien", "NA": "Question d'information"}
ETAT = {"modele": "", "url": "", "recherche": None, "passages": {}, "durees": [], "reecriture": None}


def reecrire_factory(url: str, modele: str):
    """2026-11-24 (enseignements 2.85, choix de Vincent : activer après mesure du temps de réponse) : la question est
    d'abord réécrite en requête médicale courte par le même modèle, avec la consigne et les réglages de la mesure
    (eval/rappel_reecriture.CONSIGNE, 60 tokens, sans raisonnement), puis la recherche d'office fusionne par rang les
    listes de la question et de la requête (eval.agent.Recherche.avec_reecriture)."""
    from eval.rappel_reecriture import CONSIGNE

    async def reecrire(q):
        async with httpx.AsyncClient(base_url=url, timeout=60) as http:
            r = await http.post("/chat/completions", json={
                "model": modele, "max_tokens": 60, "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "system", "content": CONSIGNE}, {"role": "user", "content": q}]})
        r.raise_for_status()
        lignes = (r.json()["choices"][0]["message"].get("content") or "").strip().splitlines()
        return lignes[0] if lignes else ""
    return reecrire
ACCES_DEFAUT = Path.home() / ".config" / "vitrine" / "acces.json"
ACCES = {"fiche": None, "valides": set()}
FILE_QUESTIONS = threading.BoundedSemaphore(3)
RESEAUX: list = []   # vide : pas de filtrage par adresse


def adresse_autorisee(ip: str) -> bool:
    a = ipaddress.ip_address(ip.removeprefix("::ffff:"))
    return not RESEAUX or a.is_loopback or any(a in r for r in RESEAUX)


def empreinte(mdp: str, sel: bytes) -> str:
    return hashlib.pbkdf2_hmac("sha256", mdp.encode(), sel, 200_000).hex()


def definir_acces(chemin: Path, utilisateur: str) -> None:
    mdp = secrets.token_urlsafe(12)
    sel = secrets.token_bytes(16)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    chemin.write_text(json.dumps({"utilisateur": utilisateur, "sel": sel.hex(), "empreinte": empreinte(mdp, sel)}))
    os.chmod(chemin, 0o600)
    print(f"accès enregistré dans {chemin} ; identifiant : {utilisateur} ; mot de passe : {mdp}")


def autorise(entete: str | None) -> bool:
    f = ACCES["fiche"]
    if f is None:
        return True
    if not entete or not entete.startswith("Basic "):
        return False
    if entete in ACCES["valides"]:
        return True
    try:
        u, _, m = base64.b64decode(entete[6:]).decode("utf-8").partition(":")
    except (ValueError, UnicodeDecodeError):
        return False
    ok = hmac.compare_digest(u, f["utilisateur"]) and hmac.compare_digest(empreinte(m, bytes.fromhex(f["sel"])),
                                                                          f["empreinte"])
    if ok:
        ACCES["valides"].add(entete)
    return ok


def appel_factory(url: str, modele: str):
    async def appel(msgs, outils):
        corps = {"model": modele, "messages": msgs, "max_tokens": 1200, "temperature": 0.0,
                 "tools": [agent.OUTIL], "tool_choice": "auto" if outils else "none",
                 "chat_template_kwargs": {"enable_thinking": False}}
        async with httpx.AsyncClient(base_url=url, timeout=600) as http:
            r = await http.post("/chat/completions", json=corps)
        r.raise_for_status()
        d = r.json()
        ch = d["choices"][0]
        return ch["message"].get("content") or "", ch["message"].get("tool_calls") or [], ch["finish_reason"], \
            d.get("usage")
    return appel


async def repondre(question: str) -> dict:
    t0 = time.time()
    mode = ETAT["reecriture"]
    r = await agent.derouler(question, appel_factory(ETAT["url"], ETAT["modele"]), ETAT["recherche"], auto=True,
                             reecrire=reecrire_factory(ETAT["url"], ETAT["modele"]) if mode else None,
                             mode_reecriture=mode or "F")
    duree = round(time.time() - t0, 1)
    ETAT["durees"] = (ETAT["durees"] + [duree])[-50:]
    rep = r.get("reponse") or ""
    o = lire_orientation(rep)
    sources = []
    for n, i in enumerate(r.get("extraits", []), 1):
        c = ETAT["passages"].get(i, {})
        sources.append({"n": n, "id": i, "source": c.get("source", ""), "titre": c.get("titre") or c.get("document", ""),
                        "date": c.get("date", ""), "statut": c.get("statut", ""), "section": c.get("section", ""),
                        "url": c.get("url", ""), "extrait": (c.get("text") or "").strip()[:700]})
    us = r.get("usages", [])
    return {"reponse": rep, "fin": r.get("fin"), "orientation": o, "libelle": LIBELLES.get(o, ""),
            "recherches": [{"requete": x["requete"], "source": x["source"], "auto": bool(x.get("auto")),
                            "reecriture": x.get("reecriture", ""),
                            "n": len(x["ids"])} for x in r.get("recherches", [])],
            "sources": sources, "duree_s": duree, "modele": ETAT["modele"],
            "tokens": {k: sum((u or {}).get(k, 0) or 0 for u in us) for k in ("prompt_tokens", "completion_tokens")},
            "appels_modele": len(us)}


def modele_pret() -> bool:
    try:
        r = httpx.get(ETAT["url"] + "/models", timeout=3)
        return r.status_code == 200 and any(m.get("id") == ETAT["modele"] for m in r.json().get("data", []))
    except httpx.HTTPError:
        return False


class Gestionnaire(BaseHTTPRequestHandler):
    server_version = "vitrine/1.0"

    def log_message(self, fmt, *args):   # pas de contenu de question dans les journaux
        pass

    def envoyer(self, code: int, corps: bytes, type_: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", type_)
        self.send_header("Content-Length", str(len(corps)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(corps)

    def json(self, code: int, obj) -> None:
        self.envoyer(code, json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def refuser(self) -> bool:
        """Vrai (et réponse 403 ou 401 envoyée) si l'adresse n'est pas autorisée ou si l'authentification échoue."""
        if not adresse_autorisee(self.client_address[0]):
            print(f"{time.strftime('%T')} refus : adresse {self.client_address[0]} hors des réseaux autorisés", flush=True)
            self.envoyer(403, "Accès réservé au réseau interne.".encode(), "text/plain; charset=utf-8")
            return True
        if autorise(self.headers.get("Authorization")):
            return False
        time.sleep(1)   # freine les essais de mot de passe
        corps = "Accès réservé : identifiant et mot de passe requis.".encode()
        self.send_response(401)
        self.send_header("WWW-Authenticate", 'Basic realm="Assistant sante (prototype interne)", charset="UTF-8"')
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(corps)))
        self.end_headers()
        self.wfile.write(corps)
        return True

    def do_GET(self):
        if self.refuser():
            return
        chemin = self.path.split("?", 1)[0]
        if chemin == "/api/etat":
            d = ETAT["durees"]
            return self.json(200, {"modele": ETAT["modele"], "pret": modele_pret(), "extraits": agent.K,
                                   "par_document": agent.PAR_DOC, "passages": len(ETAT["passages"]),
                                   "documents": len({c["doc_id"] for c in ETAT["passages"].values()}),
                                   "reclasseur": Path(agent.RECLASSEUR).name, "reecriture": ETAT["reecriture"],
                                   "duree_mediane_s":
                                       round(statistics.median(d), 1) if d else None})
        nom = "index.html" if chemin in ("/", "/index.html") else chemin.removeprefix("/static/")
        f = (STATIC / nom).resolve()
        if STATIC not in f.parents or not f.is_file():
            return self.envoyer(404, b"introuvable", "text/plain; charset=utf-8")
        type_ = mimetypes.guess_type(f.name)[0] or "application/octet-stream"
        if type_.startswith("text/") or type_ in ("application/javascript", "image/svg+xml"):
            type_ += "; charset=utf-8"
        self.envoyer(200, f.read_bytes(), type_)

    def do_POST(self):
        if self.refuser():
            return
        if self.path != "/api/question":
            return self.json(404, {"erreur": "introuvable"})
        try:
            n = int(self.headers.get("Content-Length") or 0)
            q = str(json.loads(self.rfile.read(min(n, 20000)) or b"{}").get("question", "")).strip()
        except (ValueError, json.JSONDecodeError):
            return self.json(400, {"erreur": "requête illisible"})
        if not q:
            return self.json(400, {"erreur": "question vide"})
        if len(q) > MAX_QUESTION:
            return self.json(400, {"erreur": f"question trop longue ({MAX_QUESTION} caractères au plus)"})
        t0 = time.time()
        if not FILE_QUESTIONS.acquire(blocking=False):
            return self.json(429, {"erreur": "L'assistant traite déjà plusieurs questions : réessayez dans quelques "
                                             "secondes."})
        try:
            r = asyncio.run(asyncio.wait_for(repondre(q), timeout=600))
        except (httpx.HTTPError, asyncio.TimeoutError) as e:
            print(f"{time.strftime('%T')} erreur modèle : {type(e).__name__}", flush=True)
            return self.json(503, {"erreur": "Le modèle ne répond pas pour le moment. Vérifiez que vLLM est démarré "
                                             "(runs/vitrine.sh)."})
        finally:
            FILE_QUESTIONS.release()
        print(f"{time.strftime('%T')} question de {len(q)} caractères : {r['duree_s']} s, orientation "
              f"{r['orientation']}, {len(r['sources'])} extraits, {r['appels_modele']} appels ({time.time() - t0:.1f} s)",
              flush=True)
        self.json(200, r)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--hote", default="127.0.0.1", help="0.0.0.0 pour ouvrir le site au réseau local")
    ap.add_argument("--modele", default="mes", help="nom du modèle servi par vLLM")
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--reecriture", choices=["F", "QR"], default=None,
                    help="question réécrite en requête médicale avant la recherche (2.85) ; désactivée par défaut")
    ap.add_argument("--acces", default=str(ACCES_DEFAUT), help="fichier d'accès (identifiant, sel, empreinte)")
    ap.add_argument("--definir-acces", metavar="IDENTIFIANT", help="tire un mot de passe, l'enregistre et l'affiche")
    ap.add_argument("--reseaux", nargs="*", default=[], help="réseaux autorisés, par exemple 10.10.0.0/24")
    ap.add_argument("--sans-mot-de-passe", action="store_true",
                    help="écoute hors de la machine sans authentification (décision de Vincent, réseau local, 2026-11-23)")
    a = ap.parse_args()
    if a.definir_acces:
        definir_acces(Path(a.acces), a.definir_acces)
        return
    RESEAUX[:] = [ipaddress.ip_network(r, strict=False) for r in a.reseaux]
    if Path(a.acces).exists() and not a.sans_mot_de_passe:
        ACCES["fiche"] = json.loads(Path(a.acces).read_text())
    elif a.hote not in ("127.0.0.1", "localhost", "::1") and not a.sans_mot_de_passe:
        raise SystemExit(f"refus d'écouter sur {a.hote} sans fichier d'accès : lancer d'abord --definir-acces <identifiant>")
    agent.regler(6, 2)   # réglage des évaluations : 6 extraits, 2 par document au plus
    ETAT.update(modele=a.modele, url=a.url.rstrip("/"), reecriture=a.reecriture)
    print("chargement de l'index et du reclasseur…", flush=True)
    ETAT["recherche"] = agent.Recherche(reclasser=True)
    ETAT["passages"] = {c["id"]: c for c in ETAT["recherche"].ret.chunks}
    print(f"index : {len(ETAT['passages'])} passages ; reclasseur {agent.RECLASSEUR} ; modèle {a.modele} sur {a.url} "
          f"({'prêt' if modele_pret() else 'pas encore prêt'})", flush=True)
    srv = ThreadingHTTPServer((a.hote, a.port), Gestionnaire)
    print(f"site : http://{a.hote}:{a.port}/ ({'mot de passe requis' if ACCES['fiche'] else 'sans mot de passe'} ; "
          f"réseaux autorisés : {', '.join(map(str, RESEAUX)) or 'tous'}, plus la machine elle-même)", flush=True)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        srv.shutdown()


if __name__ == "__main__":
    main()
