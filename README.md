# HealthBot : assistant d'information en santé (prototype de recherche)

Site web de démonstration d'un assistant qui répond en français aux questions de santé à partir des
recommandations officielles françaises (HAS, ANSM, Assurance Maladie, vaccination-info-service, SFMU), et qui
indique vers qui se tourner : appeler le 15, aller aux urgences, consulter dans les 24 heures, prendre
rendez-vous, ou autosoins avec conseil du pharmacien.

> **Avertissement.** Prototype de recherche. Les réponses sont générées automatiquement et ne remplacent pas
> l'avis d'un professionnel de santé. Ce n'est pas un dispositif médical. En cas d'urgence : 15, 112, ou 114 par SMS.
> Ne pas l'ouvrir au public avec de vraies questions de patients sans hébergement adapté aux données de santé.

## Fonctionnement

1. **Recherche hybride** : la question (coupée à 500 caractères) est cherchée par mots-clés (BM25) et par le
   sens (bge-m3) dans l'index des documents, puis les deux listes sont fusionnées par rang. En option, la question
   est d'abord réécrite en requête médicale courte par le même modèle (`--reecriture F`).
2. **Reclassement** : un reclasseur (bge-reranker-v2-m3, affiné sur les documents du projet) trie les 30
   meilleurs candidats et garde 6 extraits, 2 par document au plus.
3. **Réponse** : un modèle Qwen3.6-35B-A3B affiné, servi par vLLM, rédige la réponse selon la consigne de
   `configs/policy_agent.md` (température 0, sans raisonnement). Il peut relancer jusqu'à trois recherches.
4. **Orientation** : le niveau est lu par règle dans la section « Orientation » de la réponse
   (`datagen/filtre.lire_orientation`), et les sources sont renvoyées avec leurs métadonnées.

## Contenu du dépôt

| Dossier | Rôle |
|---|---|
| `vitrine/` | serveur HTTP (`serveur.py`, bibliothèque standard Python) et page web (`static/`) |
| `eval/agent.py` | chaîne RAG : outil de recherche, boucle d'appels au modèle, reclassement |
| `eval/rappel_reecriture.py` | consigne de réécriture de la question en requête médicale |
| `retriever/` | index hybride BM25 + bge-m3, reclasseur affiné |
| `datagen/filtre.py` | lecture de l'orientation dans la réponse |
| `common/`, `ingest/` | utilitaires (consignes, sous-morceaux, format des documents, client OVHcloud) |
| `configs/` | consigne système du modèle et configuration de l'index |
| `runs/vitrine.sh`, `runs/servir_modele.sh` | lancement de vLLM (Docker) et du site |

Les modules `eval/harnais.py`, `eval/metriques.py` et `eval/courbe.py` sont présents parce que la chaîne les
importe ; ils servent aux évaluations du projet.

## Non inclus

Le dépôt contient le code seulement. Pour faire tourner le site, il faut aussi :

- le corpus des documents (`data/docs/`) et ses sous-morceaux (`data/chunks/chunks.jsonl`) ;
- l'index construit (`data/index/` : `python -m retriever.index build`) ;
- le reclasseur affiné (`runs/reclasseur_ft/modele`, chemin donné par la variable `RECLASSEUR`) ;
- le modèle affiné, fusionné (`runs/fusion/dpok16_8`, ou le chemin donné par `MODELE_FUSION`).

Aucun fichier `.env` ni aucune clé n'est nécessaire au site.

## Lancement

Prérequis : Python 3.12, une carte NVIDIA (développé sur un DGX Spark, 128 Go de mémoire unifiée), Docker avec
l'image `nvcr.io/nvidia/vllm:26.09-py3`, et les éléments ci-dessus.

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
# vLLM (si besoin) puis le site, sur http://127.0.0.1:8080/
setsid nohup bash runs/vitrine.sh --attendre > runs/logs/vitrine.log 2>&1 &
# arrêt
pkill -f vitrine.serveur ; docker rm -f vllm-agent
```

Variables utiles de `runs/vitrine.sh` : `HOTE` (0.0.0.0 pour le réseau local), `PORT`, `RESEAUX` (réseaux
autorisés, par exemple `10.0.0.0/24`), `REECRITURE=F`, `OUVERT=1` (sans mot de passe), `MODELE_FUSION`.

## Accès et sécurité

- Par défaut, le site n'écoute que sur la machine (127.0.0.1).
- Hors de la machine, une authentification HTTP est exigée. `python -m vitrine.serveur --definir-acces <identifiant>`
  tire un mot de passe aléatoire, l'affiche une fois et n'en garde qu'une empreinte PBKDF2 salée dans
  `~/.config/vitrine/acces.json`.
- `--reseaux` limite les adresses autorisées ; trois questions au plus sont traitées en même temps.
- Aucune question n'est écrite sur disque ; le journal ne garde que la longueur, la durée et l'orientation.

## Points d'accès

- `GET /` : la page ;
- `GET /api/etat` : modèle prêt, nombre de passages et de documents, durée médiane ;
- `POST /api/question` avec `{"question": "..."}` : réponse, orientation, sources, recherches faites.

## Licence

Aucune licence n'est encore choisie pour ce code : tous droits réservés. Le modèle de base Qwen3.6-35B-A3B est
publié sous licence Apache 2.0.
