#!/usr/bin/env bash
# Télécharge tout ce que le site utilise et qui n'est pas dans ce dépôt, puis reconstruit l'index BM25.
#   1. VincentMORHET/Healthbot (Hugging Face, environ 10 Go) dans runs/hf/Healthbot : adaptateur LoRA, reclasseur
#      affiné (reclasseur/), partie ouverte de la base documentaire (base/) ;
#   2. la base est copiée là où le code l'attend : data/chunks/chunks.jsonl et data/index/ ;
#   3. Qwen/Qwen3.6-35B-A3B (environ 67 Go) et BAAI/bge-m3 (environ 2,3 Go) dans le cache Hugging Face
#      (~/.cache/huggingface/hub), que le conteneur vLLM monte ;
#   4. data/index/bm25.pkl est reconstruit localement (outils/construire_bm25.py).
# Reprise possible : relancer le script, les fichiers déjà présents ne sont pas retéléchargés.
# Usage (racine du dépôt, environnement Python activé ou PY=chemin/vers/python) : bash outils/telecharger.sh
#   SANS_QWEN=1 pour sauter le modèle de base (s'il est déjà dans le cache).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
HF=${HF:-$(dirname "$PY")/hf}
log() { echo "$(date '+%F %H:%M:%S') $*"; }
[ -x "$HF" ] || { log "ARRÊT : $HF introuvable (pip install -r requirements.txt)"; exit 1; }
unset HF_HUB_OFFLINE
log "1. VincentMORHET/Healthbot -> runs/hf/Healthbot"
"$HF" download VincentMORHET/Healthbot --local-dir runs/hf/Healthbot > /dev/null
log "2. base documentaire -> data/chunks et data/index"
mkdir -p data/chunks data/index
cp runs/hf/Healthbot/base/chunks.jsonl data/chunks/chunks.jsonl
cp runs/hf/Healthbot/base/index/dense.npy runs/hf/Healthbot/base/index/chunks_ids.json \
   runs/hf/Healthbot/base/index/meta.json data/index/
if [ "${SANS_QWEN:-0}" != 1 ]; then
  log "3a. Qwen/Qwen3.6-35B-A3B -> cache Hugging Face (environ 67 Go)"
  "$HF" download Qwen/Qwen3.6-35B-A3B > /dev/null
fi
log "3b. BAAI/bge-m3 -> cache Hugging Face"
"$HF" download BAAI/bge-m3 --exclude "onnx/*" --exclude "imgs/*" > /dev/null
log "4. index BM25"
PYTHONPATH=. "$PY" outils/construire_bm25.py
log "terminé"
