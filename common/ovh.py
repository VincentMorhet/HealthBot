"""Client OVHcloud AI Endpoints (API compatible OpenAI) pour la génération de données et le jugement.

Exigences (BRIEF §2) :
- asynchrone, parallélisme réglable (8 au départ, à monter selon rate_limit_api du catalogue) ;
- backoff exponentiel sur 429 et 5xx ;
- reprise idempotente : chaque résultat est écrit dès qu'il est produit dans un JSONL, une relance saute
  les identifiants déjà présents ;
- coûts : tokens d'entrée et de sortie par lot et par modèle, prix lus dans le catalogue public,
  écrits dans data/costs/<lot>.json ; plafond par lancement lu dans configs/budget.yaml (estimation
  préalable refusée au-delà, arrêt si la dépense réelle l'atteint) ;
- sortie JSON structurée (response_format json_schema) quand le modèle la supporte.

Aucune clé autre que la clé OVH n'est lue. Aucun appel à un modèle Anthropic.
"""
from __future__ import annotations

import asyncio
import json
import os
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Iterable

import httpx
import yaml

ROOT = Path(__file__).resolve().parent.parent
BASE_URL = "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1"
CATALOG = "https://catalog.endpoints.ai.ovh.net/rest/v1/models_v2"
TOKEN_VARS = ("OVH_AI_ENDPOINTS_TOKEN", "OVH_AI_ENDPOINTS_ACCESS_TOKEN")


def ovh_token() -> str:
    for n in TOKEN_VARS:
        if os.environ.get(n):
            return os.environ[n]
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            k, _, v = line.partition("=")
            if k.strip() in TOKEN_VARS and v.strip():
                return v.strip().strip('"').strip("'")
    raise RuntimeError(f"clé OVH introuvable ({' ou '.join(TOKEN_VARS)})")


# ---------------------------------------------------------------- catalogue
def catalog_info(model: str) -> dict:
    """Prix (€/M tokens) et limite de débit lus dans le catalogue public, pour l'identifiant d'API."""
    data = httpx.get(CATALOG, timeout=60).json()
    for m in data:
        names = {m.get("id", ""), m.get("name", "")} | set(m.get("metadata", {}).get("aliases") or [])
        if model in names or model.lower() in {n.lower() for n in names}:
            u = m["metadata"].get("usage_information", {})
            price = {p["price_unit"]: p["price"] for p in u.get("pricing", [])}
            rl = (u.get("rate_limit", {}).get("rate_limit_api") or [{}])[0]
            caps = m["metadata"].get("model_specs", {}).get("capabilities", {})
            return {"model": model, "catalog_id": m["id"],
                    "prix_entree": price.get("million_input_tokens", 0.0),
                    "prix_sortie": price.get("million_output_tokens", 0.0),
                    "rate_limit": f"{rl.get('rate_limit_value')} {rl.get('rate_limit_unit')}",
                    "response_format": caps.get("response_format", []), "reasoning": caps.get("reasoning")}
    raise KeyError(f"modèle {model} absent du catalogue")


def budget() -> dict:
    return yaml.safe_load(open(ROOT / "configs" / "budget.yaml", encoding="utf-8"))


class BudgetDepasse(RuntimeError):
    pass


# ---------------------------------------------------------------- coûts
@dataclass
class Costs:
    lot: str
    info: dict[str, dict] = field(default_factory=dict)
    usage: dict[str, dict] = field(default_factory=dict)
    plafond: float = 0.0
    path: Path = None

    def __post_init__(self):
        self.path = ROOT / "data" / "costs" / f"{self.lot}.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():  # reprise : on cumule avec les lancements précédents du même lot
            old = json.load(open(self.path))
            self.usage = old.get("par_modele", {})

    def add(self, model: str, usage: dict | None) -> None:
        u = self.usage.setdefault(model, {"appels": 0, "entree": 0, "sortie": 0, "raisonnement": 0, "eur": 0.0})
        u["appels"] += 1
        if usage:
            pi, po = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
            u["entree"] += pi
            u["sortie"] += po
            u["raisonnement"] += (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0
            inf = self.info[model]
            u["eur"] = round(u["entree"] / 1e6 * inf["prix_entree"] + u["sortie"] / 1e6 * inf["prix_sortie"], 4)

    def total(self) -> float:
        return sum(u["eur"] for u in self.usage.values())

    def save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        json.dump({"lot": self.lot, "maj": time.strftime("%Y-%m-%dT%H:%M:%S"), "total_eur": round(self.total(), 4),
                   "plafond_eur": self.plafond, "par_modele": self.usage, "prix": self.info}, open(tmp, "w"), indent=1)
        tmp.replace(self.path)


# ---------------------------------------------------------------- client
class OVHClient:
    def __init__(self, lot: str, models: Iterable[str], concurrency: int = 8, plafond_eur: float | None = None,
                 timeout: float = 600, max_retries: int = 8):
        self.sem = asyncio.Semaphore(concurrency)
        self.concurrency = concurrency
        self.max_retries = max_retries
        self.costs = Costs(lot)
        for m in models:
            self.costs.info[m] = catalog_info(m)
        self.costs.plafond = plafond_eur if plafond_eur is not None else budget()["plafond_par_lancement_eur"]
        self.start_total = self.costs.total()
        self.http = httpx.AsyncClient(base_url=BASE_URL, timeout=timeout,
                                      headers={"Authorization": f"Bearer {ovh_token()}"},
                                      limits=httpx.Limits(max_connections=concurrency * 2))

    def depense_lancement(self) -> float:
        return self.costs.total() - self.start_total

    def estimate(self, model: str, n_calls: int, in_tokens: float, out_tokens: float) -> float:
        inf = self.costs.info[model]
        return n_calls * (in_tokens / 1e6 * inf["prix_entree"] + out_tokens / 1e6 * inf["prix_sortie"])

    def check_estimate(self, eur: float) -> None:
        if eur > self.costs.plafond:
            raise BudgetDepasse(f"estimation {eur:.2f} € > plafond {self.costs.plafond:.2f} € (configs/budget.yaml)")

    async def chat(self, model: str, messages: list[dict], *, schema: dict | None = None, schema_name: str = "sortie",
                   max_tokens: int = 2000, temperature: float = 0.7, extra: dict | None = None) -> dict:
        """Retourne {"content", "reasoning", "finish_reason", "usage", "parsed"}."""
        if self.depense_lancement() >= self.costs.plafond:
            raise BudgetDepasse(f"plafond atteint ({self.costs.plafond:.2f} €)")
        body: dict[str, Any] = {"model": model, "messages": messages, "max_tokens": max_tokens,
                                "temperature": temperature}
        if schema is not None:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": schema_name, "schema": schema, "strict": True}}
        if extra:
            body.update(extra)
        delay = 2.0
        async with self.sem:
            for attempt in range(self.max_retries):
                try:
                    r = await self.http.post("/chat/completions", json=body)
                except (httpx.TimeoutException, httpx.TransportError) as e:
                    err = f"{type(e).__name__}"
                else:
                    if r.status_code == 200:
                        d = r.json()
                        self.costs.add(model, d.get("usage"))
                        ch = d["choices"][0]
                        msg = ch.get("message", {})
                        out = {"content": msg.get("content") or "", "reasoning": msg.get("reasoning") or msg.get("reasoning_content"),
                               "finish_reason": ch.get("finish_reason"), "usage": d.get("usage"), "parsed": None,
                               "tool_calls": msg.get("tool_calls")}
                        if schema is not None:
                            try:
                                out["parsed"] = json.loads(out["content"])
                            except json.JSONDecodeError:
                                pass
                        return out
                    err = f"HTTP {r.status_code}: {r.text[:200]}"
                    if r.status_code not in (408, 409, 425, 429) and r.status_code < 500:
                        self.costs.add(model, None)
                        raise RuntimeError(err)
                    ra = r.headers.get("retry-after")
                    if ra and ra.isdigit():
                        delay = max(delay, float(ra))
                await asyncio.sleep(delay + random.uniform(0, delay / 2))
                delay = min(delay * 2, 120)
            raise RuntimeError(f"échec après {self.max_retries} essais : {err}")

    async def close(self):
        await self.http.aclose()
        self.costs.save()


async def run_batch(items: list[dict], worker: Callable[[OVHClient, dict], Awaitable[dict | None]], client: OVHClient,
                    out_path: Path, id_key: str = "id", progress_every: int = 50) -> dict:
    """Exécute worker(client, item) pour chaque item non encore présent dans out_path (reprise idempotente).
    Chaque résultat (dict contenant id_key) est écrit dès qu'il est produit. Les erreurs vont dans
    <out_path>.erreurs.jsonl et l'item sera retenté à la relance suivante."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        for line in open(out_path, encoding="utf-8"):
            try:
                done.add(json.loads(line)[id_key])
            except (json.JSONDecodeError, KeyError):
                pass
    todo = [it for it in items if it[id_key] not in done]
    err_path = out_path.with_suffix(".erreurs.jsonl")
    stats = {"deja_faits": len(done), "a_faire": len(todo), "ok": 0, "erreurs": 0, "arret_budget": False}
    lock = asyncio.Lock()
    stop = asyncio.Event()
    t0 = time.time()

    async def one(it):
        if stop.is_set():
            return
        try:
            res = await worker(client, it)
        except BudgetDepasse as e:
            stop.set()
            stats["arret_budget"] = str(e)
            return
        except Exception as e:  # noqa: BLE001 - on journalise et on continue
            async with lock:
                stats["erreurs"] += 1
                with open(err_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({id_key: it[id_key], "erreur": str(e)[:500]}, ensure_ascii=False) + "\n")
            return
        if res is None:
            return
        async with lock:
            with open(out_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(res, ensure_ascii=False) + "\n")
                f.flush()
            stats["ok"] += 1
            if stats["ok"] % progress_every == 0:
                client.costs.save()
                el = time.time() - t0
                print(f"{stats['ok']}/{len(todo)} en {el/60:.1f} min, dépense du lancement "
                      f"{client.depense_lancement():.3f} €, erreurs {stats['erreurs']}", flush=True)

    await asyncio.gather(*(one(it) for it in todo))
    client.costs.save()
    stats["depense_lancement_eur"] = round(client.depense_lancement(), 4)
    stats["total_lot_eur"] = round(client.costs.total(), 4)
    return stats
