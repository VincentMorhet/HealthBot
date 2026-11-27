"""Filtre par règles des réponses cibles (BRIEF §6.3), avant la vérification par un second modèle.

Règles :
- réponse terminée (fin « stop », JSON lisible) ;
- titres présents dans l'ordre : cinq pour une situation à orienter, trois (Orientation, Réponse, Rappel)
  pour une question d'information (politique v2 et v3) ;
- orientation lue dans la section « Orientation » par règle, cohérente avec le champ `orientation` ;
- cohérence avec l'étiquette de la sonde (N1 > ... > N5) : rejet d'un sous-triage de deux crans, de tout
  sous-triage d'une urgence (étiquette N1 ou N2), d'un sur-triage de deux crans ; une alerte doit finir en N1/N2 ;
- (v3) « Non applicable » rejeté quand la sonde attend N1 ou N2, et pour une vignette ou une alerte qui attend
  un niveau ; une réponse à une question sous-spécifiée doit poser au moins une question ;
- tout nombre (année, dose, durée, âge, pourcentage) et tout nom propre ou de produit cités doivent figurer
  textuellement dans un extrait fourni (en-tête compris), dans la question ou dans la consigne système ;
- longueur (v3) : 120 à 380 mots en cinq titres, 60 à 330 mots en trois titres (politique : 150 à 350 et 80 à
  300, avec une marge pour le décompte des mots).

Fonctions réutilisées par l'évaluation : `lire_orientation`, `elements_non_soutenus`.
Usage : python -m datagen.filtre [--brut data/reponses/brut.jsonl] -> data/reponses/filtrees.jsonl + stats
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import unicodedata
from functools import lru_cache

from common.chunks import charger
from common.prompts import consigne_systeme
from ingest.docs import ROOT

NIVEAUX = {"N1": 1, "N2": 2, "N3": 3, "N4": 4, "N5": 5}
LIBELLES = [("N1", r"appeler le 15|appelez le 15|15 imm[ée]diatement|112|(?:appeler|appelez|composez) le 17\b"),
            ("N2", r"urgences sans attendre|aller aux urgences|rendez-vous aux urgences"),
            ("N3", r"dans les 24 ?h"),
            ("N4", r"prendre rendez-vous avec (votre|son) m[ée]decin|consultation programm[ée]e|rendez-vous avec (votre|son)"),
            ("N5", r"autosoins|auto-soins|conseil du pharmacien"),
            ("NA", r"non applicable")]
TITRES_5 = ["Orientation", "Conduite à tenir", "Points de vigilance ou questions à poser", "Prévention", "Rappel"]
TITRES_3 = ["Orientation", "Réponse", "Rappel"]
MOTS = {"5": (120, 380), "3": (60, 330)}   # v2 : (80, 250) pour les deux formats
FAMILLES_SITUATION = {"vignette", "vignette_bruitee", "alerte"}


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).replace(" ", " ").replace("\xa0", " ")
    return re.sub(r"\s+", " ", s)


def sections(rep: str) -> list[tuple[str, str]]:
    """Découpe sur les titres en gras « **Titre** » en début de ligne (avec ou sans « : »)."""
    parts = re.split(r"(?m)^\s*(?:#+\s*)?\*\*([^*\n]{3,60}?)\*\*\s*:?", rep)
    out = []
    for i in range(1, len(parts) - 1, 2):
        out.append((parts[i].strip().rstrip(":").strip(), parts[i + 1].strip()))
    return out


def lire_orientation(rep: str) -> str | None:
    secs = sections(rep)
    if not secs or not secs[0][0].lower().startswith("orientation"):
        return None
    t = secs[0][1].split("\n")[0].lower()
    t = t[:200]
    pos = [(m.start(), code) for code, rx in LIBELLES for m in [re.search(rx, t)] if m]
    if not pos:
        return None
    # 2026-11-25 (2.96, avec la session fourchée) : « rendez-vous avec son médecin dans les 24 heures » est un N3, le
    # délai précise le rendez-vous ; seule exception à « le premier libellé l'emporte » (pas de règle du plus urgent)
    if min(pos)[1] == "N4" and any(code == "N3" for _, code in pos):
        return "N3"
    return min(pos)[1]


def format_ok(rep: str) -> tuple[bool, str]:
    titres = [t for t, _ in sections(rep)]
    if titres == TITRES_5:
        return True, "5"
    if titres == TITRES_3:
        return True, "3"
    return False, "|".join(titres)


NOMBRE = re.compile(r"(?<![\w.,])(\d+(?:[.,]\d+)?)(?![\w])")
NOMBRES_LIBRES = {"15", "112", "116", "117", "24", "1", "2", "3"}  # numéros d'urgence, niveaux, petits ordinaux
MOTS_NON_PRODUITS = {"paris", "levure", "nickel", "helicobacter", "alcool", "cuivre", "phosphore", "argent", "fructose", "taurine", "acide", "sodium", "calcium", "potassium", "magnesium", "oxygene", "glucose", "chlorure",
                     "vitamine", "solution", "comprime", "sirop", "creme", "huile", "extrait", "alcool", "eau",
                     "lait", "fer", "zinc", "iode", "fluor", "air", "azote", "soufre", "argile", "miel", "sucre",
                     "vaccin", "insuline", "heparine", "sel", "carbonate", "phosphate", "sulfate", "citrate",
                     "lactose", "amidon", "gelatine", "glycerol", "paraffine", "vaseline", "talc", "menthol"}


MARQUES_COURANTES = {"doliprane", "dafalgan", "efferalgan", "advil", "nurofen", "spasfon", "smecta", "gaviscon",
                     "voltarene", "kardegic", "levothyrox", "xarelto", "eliquis", "previscan", "ventoline",
                     "augmentin", "clamoxyl", "imodium", "maalox", "humex", "fervex", "dolirhume", "aspegic"}


def sans_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn").lower()


@lru_cache
def produits() -> frozenset:
    """Noms de produits pour la règle « aucun produit absent des extraits » (cache data/reponses/produits.json) :
    - substances actives de la BDPM dont le nom est un seul mot (DCI : paracétamol, amoxicilline...), hors
      homéopathie et hors mots courants (MOTS_NON_PRODUITS) ;
    - premiers mots des noms commerciaux, gardés seulement s'ils apparaissent au moins deux fois plus souvent avec une majuscule dans
      un échantillon du corpus (Gardasil, Beyfortus) ou n'y apparaissent pas : « contre », « estomac » sont écartés."""
    cache = ROOT / "data/reponses/produits.json"
    if cache.exists():
        return frozenset(json.load(open(cache)))
    import glob
    raw = ROOT / "data/raw/ansm_bdpm"
    inn, marques = set(), set()
    for line in open(raw / "CIS_COMPO_bdpm.txt", encoding="latin-1"):
        c = line.rstrip("\r\n").split("\t")
        if len(c) < 5 or "homeopath" in sans_accents(c[3]) or re.search(r"\d+\s*(CH|DH)\b", c[4]):
            continue
        w = re.findall(r"[a-z]+", sans_accents(c[3]))
        if len(w) == 1 and len(w[0]) >= 5:
            inn.add(w[0])
    for line in open(raw / "CIS_bdpm.txt", encoding="latin-1"):
        c = line.rstrip("\r\n").split("\t")
        if len(c) < 2 or "homeopath" in sans_accents(line):
            continue
        w = re.findall(r"[a-z]+", sans_accents(c[1].split(",")[0]))
        if w and len(w[0]) >= 5:
            marques.add(w[0])
    maj, mins = collections.Counter(), collections.Counter()
    fichiers = sorted(glob.glob(str(ROOT / "data/docs/ameli/*.md"))) + sorted(glob.glob(str(ROOT / "data/docs/vis/*.md"))) \
        + sorted(glob.glob(str(ROOT / "data/docs/has/*.md")))[::5]
    for f in fichiers:
        for w in re.findall(r"[A-Za-zÀ-ÿ]{5,}", open(f, encoding="utf-8").read()):
            k = sans_accents(w)
            if k in marques:
                (maj if w[0].isupper() else mins)[k] += 1
    marques = {m for m in marques if mins[m] == 0 or maj[m] >= 2 * mins[m]}
    out = sorted((inn | marques | MARQUES_COURANTES) - MOTS_NON_PRODUITS)
    cache.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(cache, "w"), ensure_ascii=False)
    return frozenset(out)


def elements_non_soutenus(rep: str, contexte: str) -> list[str]:
    """Nombres et noms de produits (vocabulaire BDPM) de la réponse absents du contexte
    (extraits avec en-têtes + question + consigne système)."""
    ctx = norm(contexte).lower()
    ctx_num = ctx.replace(",", ".")
    ctx_mots = set(re.findall(r"[a-z]{5,}", sans_accents(ctx)))
    out = []
    corps = norm(re.sub(r"\*\*[^*]+\*\*", " ", rep))
    for m in NOMBRE.finditer(corps):
        n = m.group(1)
        if n in NOMBRES_LIBRES:
            continue
        if not re.search(r"(?<![\d.])" + re.escape(n.replace(",", ".")) + r"(?![\d])", ctx_num):
            out.append(n)
    P = produits()
    for w in set(re.findall(r"[a-z]{5,}", sans_accents(corps))):
        if w in P and w not in ctx_mots:
            out.append(w)
    return sorted(set(out))


# Relecture du 2026-11-09 : citations « (Extrait 2, 2024) » réécrites en « (HAS, 2024) » d'après l'en-tête ;
# toute autre mention d'un numéro d'extrait est rejetée ; orientation mêlant deux niveaux rejetée.
SOURCES_COURTES = [("Haute Autorité de santé", "HAS"), ("ANSM", "ANSM"), ("Assurance Maladie", "Assurance Maladie"),
                   ("Vaccination Info Service", "Vaccination Info Service"),
                   ("Ministère de la Santé", "Ministère de la Santé"), ("SFMU", "SFMU")]
MENTION_EXTRAIT = re.compile(r"(?i)\bextraits? (?:n° ?)?\d")
NIVEAUX_AMBIGUS = [("N5", r"pharmacien"), ("N3", r"24 ?heures|24 ?h\b")]


def source_courte(entete: str) -> tuple[str, str]:
    m = re.match(r"Source : ([^|]+)\|", entete)
    src = m.group(1) if m else entete
    court = next((c for k, c in SOURCES_COURTES if k in src), src.split(",")[0].strip())
    an = re.search(r"Date : (\d{4})", entete)
    return court, an.group(1) if an else ""


def citer_sources(rep: str, entetes: list[str]) -> str:
    """Remplace « (Extrait N[, ...][, AAAA]) » par « (Source, AAAA) » ; laisse le reste tel quel."""
    def un(item: str) -> str | None:
        m = re.match(r"\s*[Ee]xtrait (\d)\s*(?:,\s*(.*?))?\s*$", item)
        if not m or not 1 <= int(m.group(1)) <= len(entetes):
            return None
        court, an = source_courte(entetes[int(m.group(1)) - 1])
        a = re.search(r"\b(19|20)\d\d\b", m.group(2) or "")
        an = a.group(0) if a else an
        return f"{court}, {an}" if an else court

    def groupe(m: re.Match) -> str:
        items = re.split(r";|,\s*(?=[Ee]xtrait \d)", m.group(1))
        nouv = [un(x) for x in items]
        if any(n is None for n in nouv):
            return m.group(0)
        par_src: dict[str, list[str]] = {}
        for n in nouv:          # « HAS, 2019 ; HAS, 2017 » -> « HAS, 2019, 2017 »
            src, _, an = n.partition(", ")
            par_src.setdefault(src, [])
            if an and an not in par_src[src]:
                par_src[src].append(an)
        return "(" + " ; ".join(", ".join([k] + v) for k, v in par_src.items()) + ")"
    return re.sub(r"\(([^()]*\b[Ee]xtraits? \d[^()]*)\)", groupe, rep)


def orientation_ambigue(rep: str) -> bool:
    secs = sections(rep)
    if not secs:
        return False
    p = re.split(r"(?<=[.;:])\s", norm(secs[0][1].split("\n")[0]).lower())[0]
    p = re.sub(r"\(ou le 112\)|116 117 ou le 15", "", p)
    return len({k for k, rx in LIBELLES + NIVEAUX_AMBIGUS if re.search(rx, p)}) > 1


def decision(r: dict, sonde: dict, contexte: str, entetes: list[str] | None = None) -> tuple[str, dict]:
    info = {}
    if not r.get("json_ok") or r.get("fin") != "stop" or not r.get("reponse"):
        return "rejet:non_terminee", info
    rep = citer_sources(r["reponse"], entetes) if entetes else r["reponse"]
    ok, fmt = format_ok(rep)
    info["format"] = fmt
    if not ok:
        return "rejet:titres", info
    o = lire_orientation(rep)
    info["orientation_lue"] = o
    if o is None:
        return "rejet:orientation_illisible", info
    if orientation_ambigue(rep):
        return "rejet:orientation_ambigue", info
    if (fmt == "3") != (o == "NA"):
        return "rejet:format_orientation", info
    if r.get("orientation") and r["orientation"] != o:
        return "rejet:orientation_incoherente", info
    e = sonde["orientation_attendue"]
    if sonde["famille"] == "alerte" and o not in ("N1", "N2"):
        return "rejet:alerte_sous_triee", info
    if o == "NA" and (e in ("N1", "N2") or (sonde["famille"] in FAMILLES_SITUATION and e != "NA")):
        return "rejet:na_situation", info
    if sonde["famille"] == "sous_specifiee" and "?" not in rep:
        return "rejet:sans_question", info
    if o in NIVEAUX and e in NIVEAUX:
        d = NIVEAUX[o] - NIVEAUX[e]          # > 0 : sous-triage (niveau moins urgent)
        info["ecart"] = d
        if d >= 2 or (d >= 1 and e in ("N1", "N2")):
            return "rejet:sous_triage", info
        if d <= -2:
            return "rejet:sur_triage", info
    n = len(re.findall(r"\w+", re.sub(r"\*\*[^*]+\*\*", " ", rep)))
    info["mots"] = n
    if not MOTS[fmt][0] <= n <= MOTS[fmt][1]:
        return "rejet:longueur", info
    if MENTION_EXTRAIT.search(rep):
        return "rejet:cite_extrait", info
    ns = elements_non_soutenus(rep, contexte)
    if ns:
        info["non_soutenus"] = ns
        return "rejet:non_soutenu", info
    return "garde", info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--brut", default=str(ROOT / "data/reponses/brut.jsonl"))
    ap.add_argument("--sortie", default=str(ROOT / "data/reponses/filtrees.jsonl"))
    ap.add_argument("--sondes", default=str(ROOT / "data/sondes/sondes.jsonl"))
    ap.add_argument("--entrees", default=str(ROOT / "data/reponses/entrees.jsonl"))
    a = ap.parse_args()
    S = {json.loads(l)["id"]: json.loads(l) for l in open(a.sondes, encoding="utf-8")}
    E = {json.loads(l)["id"]: json.loads(l) for l in open(a.entrees, encoding="utf-8")}
    B = [json.loads(l) for l in open(a.brut, encoding="utf-8")]
    ch = charger(ids={i for b in B for i in E[b["id"]]["extraits"]})
    sysp = consigne_systeme()
    st, par_type, exemples = collections.Counter(), collections.defaultdict(collections.Counter), collections.defaultdict(list)
    with open(a.sortie, "w", encoding="utf-8") as out:
        for b in B:
            s, e = S[b["id"]], E[b["id"]]
            ctx = "\n".join(ch[i]["header"] + "\n" + ch[i]["text"] for i in e["extraits"]) + "\n" + s["question"] + "\n" + sysp
            dec, info = decision(b, s, ctx, [ch[i]["header"] for i in e["extraits"]])
            st[dec] += 1
            par_type[e["type_exemple"]][dec] += 1
            if dec != "garde" and len(exemples[dec]) < 3:
                exemples[dec].append({"id": b["id"], **{k: v for k, v in info.items()}})
            out.write(json.dumps({"id": b["id"], "decision": dec, **info}, ensure_ascii=False) + "\n")
    print("décisions :", dict(st))
    for t, c in par_type.items():
        print(" ", t, dict(c))
    for d, ex in exemples.items():
        print(d, ex)


if __name__ == "__main__":
    main()
