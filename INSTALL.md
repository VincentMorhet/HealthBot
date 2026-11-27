# Installation pas à pas

Ce guide est écrit pour être suivi sans aide, par une personne ou par un agent (Claude, par exemple). Chaque étape
donne une commande, ce qu'elle produit et une vérification. **Ne passer à l'étape suivante que si la vérification
est bonne.** En cas d'échec, voir « Dépannage » en fin de page, puis signaler l'étape et la sortie exacte.

Résultat : le site de l'assistant sur `http://127.0.0.1:8080/`, qui répond avec le modèle affiné
[VincentMORHET/Healthbot](https://huggingface.co/VincentMORHET/Healthbot), la recherche hybride et le reclasseur.

> **Avertissement.** Prototype de recherche : ne remplace pas un avis médical. Ne pas ouvrir le site sur Internet
> sans mot de passe, ni y faire poser de vraies questions de patients sans hébergement certifié pour les données de
> santé (HDS).

## Installation en une commande

Sur une machine Linux qui a les prérequis de l'étape 1 :

```bash
curl -fsSL https://raw.githubusercontent.com/VincentMorhet/HealthBot/main/installer.sh | bash
```

`installer.sh` enchaîne les étapes 1 à 7 de ce guide avec leurs vérifications, dans `~/HealthBot` (variable
`DOSSIER`). Il n'utilise jamais sudo : s'il manque un logiciel, il le dit et s'arrête. Il se relance sans risque
après une coupure. `SANS_LANCEMENT=1` s'arrête avant de lancer le modèle. Les étapes ci-dessous détaillent ce qu'il
fait, pour une installation à la main ou un dépannage.

## 1. Prérequis

| Besoin | Valeur | Vérification |
|---|---|---|
| Système | Linux, avec `git`, `curl`, `bash` | `uname -s` affiche `Linux` |
| GPU NVIDIA | 64 Go de mémoire GPU au moins (modèle en FP8 : environ 35 Go, adaptateur : 7,5 Go, plus le cache). Testé seulement sur un NVIDIA DGX Spark (GB10, 128 Go de mémoire unifiée, ARM64, CUDA 13) | `nvidia-smi` liste la carte |
| Docker | avec le NVIDIA Container Toolkit | `docker run --rm --gpus all nvcr.io/nvidia/vllm:26.09-py3 nvidia-smi` liste la carte |
| Python | 3.12 | `python3.12 --version` |
| Disque | 120 Go libres (modèle de base 67 Go, dépôt Hugging Face 10 Go, image vLLM, environnement Python) | `df -h .` |
| Réseau | accès à github.com, huggingface.co, nvcr.io, download.pytorch.org, pypi.org | |

L'image `nvcr.io/nvidia/vllm:26.09-py3` est volumineuse : la commande de vérification la télécharge. Si nvcr.io
refuse le téléchargement, se connecter avec une clé NGC gratuite (`docker login nvcr.io`).

## 2. Récupérer le code

```bash
git clone https://github.com/VincentMorhet/HealthBot.git
cd HealthBot
```

Vérification : `ls` montre `vitrine`, `eval`, `retriever`, `runs`, `outils`, `INSTALL.md`.

Toutes les commandes suivantes se lancent depuis ce dossier.

## 3. Environnement Python

PyTorch doit correspondre à la carte et à CUDA. Sur le DGX Spark (ARM64, CUDA 13) :

```bash
python3.12 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
.venv/bin/pip install -r requirements.txt
```

Sur une autre machine, remplacer la troisième ligne par la commande donnée sur https://pytorch.org pour sa
version de CUDA, puis installer `requirements.txt`.

Vérification : `.venv/bin/python -c "import torch; print(torch.cuda.is_available())"` affiche `True`.

## 4. Téléchargements (environ 80 Go)

```bash
bash outils/telecharger.sh
```

Le script télécharge, dans l'ordre :
1. le dépôt Hugging Face `VincentMORHET/Healthbot` dans `runs/hf/Healthbot` (adaptateur, reclasseur, base) ;
2. copie la base documentaire dans `data/chunks/chunks.jsonl` et `data/index/` ;
3. télécharge `Qwen/Qwen3.6-35B-A3B` et `BAAI/bge-m3` dans le cache Hugging Face (`~/.cache/huggingface/hub`) ;
4. reconstruit `data/index/bm25.pkl` (une demi-minute).

Il peut être relancé après une coupure : ce qui est déjà téléchargé n'est pas refait. Si le modèle de base est
déjà dans le cache, `SANS_QWEN=1 bash outils/telecharger.sh` le saute.

Vérifications :
- la dernière ligne affichée est `terminé` ;
- `wc -l data/chunks/chunks.jsonl` affiche `47036` ;
- `ls data/index` affiche `bm25.pkl chunks_ids.json dense.npy meta.json` ;
- `ls runs/hf/Healthbot` contient `adapter_model.safetensors`, `reclasseur` et `base`.

## 5. Essai de la recherche (sans le modèle de langue)

```bash
PYTHONPATH=. .venv/bin/python -m retriever.index search "fièvre chez un enfant de 3 ans" --k 3
```

Vérification : trois passages s'affichent, avec leur source (HAS ou ANSM).

## 6. Lancer le modèle et le site

```bash
mkdir -p runs/logs
setsid nohup bash runs/vitrine.sh --attendre > runs/logs/vitrine.log 2>&1 &
```

Le script démarre vLLM dans un conteneur Docker nommé `vllm-agent`. Le modèle de base est servi en FP8 avec
l'adaptateur, sous le nom `mes`, sur `127.0.0.1:8000`. Ensuite, le site démarre sur `127.0.0.1:8080`. Le
premier démarrage prend de 5 à 15 minutes, le temps de charger le modèle.

Réglages possibles, en variables d'environnement :

| Variable | Rôle | Défaut |
|---|---|---|
| `MEMOIRE_GPU` | part de la mémoire GPU donnée à vLLM | `0.48` (DGX Spark, mémoire partagée) ; sur une carte dédiée de 80 Go, `0.80` |
| `PORT` | port du site | `8080` |
| `HOTE` | adresse d'écoute ; `0.0.0.0` pour le réseau local (voir étape 8) | `127.0.0.1` |
| `REECRITURE` | `F` : la question est réécrite en requête médicale avant la recherche (réglage du site d'origine) | désactivée |

Vérifications, dans l'ordre :
- `curl -s 127.0.0.1:8000/v1/models` liste un modèle `mes` (répéter toutes les minutes pendant le chargement) ;
- `tail -3 runs/logs/vitrine.log` affiche une ligne `site : http://127.0.0.1:8080/` ;
- `curl -s 127.0.0.1:8080/api/etat` contient `"pret": true`.

## 7. Vérification finale

```bash
.venv/bin/python outils/verifier.py
```

Elle pose deux questions, un rhume puis une douleur dans la poitrine. Il faut une orientation, des sources, et le 15
ou les urgences pour la douleur. Elle dure environ une minute.

Vérification : la dernière ligne est `installation vérifiée`.

## 8. Ouvrir le site au réseau local (facultatif)

Créer un accès protégé par mot de passe. Le mot de passe s'affiche une seule fois : le noter.

```bash
PYTHONPATH=. .venv/bin/python -m vitrine.serveur --definir-acces <identifiant>
pkill -f vitrine.serveur
HOTE=0.0.0.0 RESEAUX="192.168.1.0/24" setsid nohup bash runs/vitrine.sh > runs/logs/vitrine.log 2>&1 &
```

`RESEAUX` liste les réseaux autorisés, séparés par des espaces ; toute autre adresse reçoit un refus. Le site
refuse d'écouter hors de la machine sans fichier d'accès. Ne pas utiliser `OUVERT=1` (sans mot de passe) hors d'un
réseau de confiance.

## 9. Arrêter

```bash
pkill -f vitrine.serveur ; docker rm -f vllm-agent
```

## Dépannage

| Symptôme | Cause probable | Que faire |
|---|---|---|
| `curl 127.0.0.1:8000/v1/models` ne répond pas après 20 minutes | vLLM n'a pas démarré | `docker logs vllm-agent 2>&1 \| tail -50`. Mémoire insuffisante : augmenter `MEMOIRE_GPU` sur une carte dédiée, ou réduire `--max-model-len` dans `runs/servir_modele.sh` |
| `GPU occupé par une autre tâche` dans le journal | un conteneur `vllm-agent` ou `sft-agent` tourne déjà | l'arrêter (`docker rm -f vllm-agent`) ou relancer avec `--attendre` |
| erreur de mémoire CUDA au chargement du reclasseur (DGX Spark) | le cache de pages des fichiers du modèle n'est pas rendu à CUDA | `.venv/bin/python -m common.liberer_cache ~/.cache/huggingface/hub runs`, puis relancer le site (le lanceur le fait déjà une fois) |
| `index obsolète` ou `ne correspond pas` | base et index désaccordés | relancer `bash outils/telecharger.sh` |
| erreur « fichier introuvable » sur un modèle au démarrage | téléchargement incomplet (le site fonctionne hors ligne, `HF_HUB_OFFLINE=1`) | relancer `bash outils/telecharger.sh` |
| le site répond 503 | vLLM arrêté ou en cours de chargement | vérifier l'étape 6 |
| le site répond 429 | trois questions sont déjà en cours | attendre quelques secondes |
| `outils/verifier.py` : la douleur thoracique n'est pas orientée vers le 15 | réponse inattendue du modèle | relancer une fois ; si cela se répète, signaler la réponse complète |

## Différences avec le site d'origine

- **Modèle :** le site d'origine sert le modèle fusionné (adaptateur intégré aux poids), puis quantifié en FP8. Ici,
  le modèle de base est quantifié en FP8 et l'adaptateur appliqué par vLLM. Les réponses peuvent différer
  légèrement.
- **Base documentaire :** seuls les documents sous licence ouverte sont publiés, soit la HAS et la base des
  médicaments de l'ANSM (92 % des sous-morceaux). Les pages ameli, vaccination-info-service, le thésaurus des
  interactions, le calendrier vaccinal et la SFMU manquent. La consigne du modèle cite encore ces sources : une
  recherche limitée à l'une d'elles ne renvoie rien, et le modèle cherche alors ailleurs.

## Pour un agent

- Suivre les étapes dans l'ordre et faire chaque vérification ; ne pas sauter l'étape 7.
- Ne pas modifier `configs/policy_agent.md` : le modèle a été entraîné avec cette consigne.
- Ne pas ouvrir le site hors de la machine sans l'étape 8, ni sans l'accord de la personne responsable.
- Les téléchargements sont longs (environ 80 Go) : les lancer en tâche détachée et suivre leur avancement.
- En cas d'échec, rapporter l'étape, la commande et les 20 dernières lignes de sortie, sans inventer de correctif
  qui toucherait la consigne, le modèle ou l'index.
