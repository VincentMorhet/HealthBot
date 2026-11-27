#!/usr/bin/env bash
# Installateur en une commande, pour Linux : enchaîne les étapes d'INSTALL.md avec leurs vérifications.
#   1. prérequis (GPU NVIDIA, Docker avec accès au GPU, Python 3.12, git, curl, disque) ;
#   2. code (clone de github.com/VincentMorhet/HealthBot, ou le dossier où se trouve ce script) ;
#   3. environnement Python (.venv, PyTorch pour CUDA, requirements.txt) ;
#   4. téléchargements depuis Hugging Face, environ 80 Go (outils/telecharger.sh) ;
#   5. essai de la recherche documentaire ;
#   6. lancement de vLLM et du site (runs/vitrine.sh), attente du modèle (de 5 à 15 minutes) ;
#   7. vérification finale (outils/verifier.py).
# Rien n'est installé avec sudo : s'il manque un logiciel, le script le dit et s'arrête. Relançable sans risque :
# chaque étape déjà faite est sautée.
#
# Usage :
#   curl -fsSL https://raw.githubusercontent.com/VincentMorhet/HealthBot/main/installer.sh | bash
#   ou, dans un clone : bash installer.sh
# Variables (facultatives) :
#   DOSSIER         dossier d'installation si le script est lancé hors d'un clone (défaut : ~/HealthBot)
#   TORCH_INDEX     index PyTorch (défaut : https://download.pytorch.org/whl/cu130, pour CUDA 13)
#   MEMOIRE_GPU     part de la mémoire GPU donnée à vLLM (défaut 0.48, DGX Spark ; 0.80 sur une carte dédiée de 80 Go)
#   PORT            port du site (défaut 8080)
#   SANS_LANCEMENT  1 : s'arrêter après l'étape 5 (tout est prêt, rien n'est lancé)
set -euo pipefail
log() { echo "$(date '+%F %H:%M:%S') $*"; }
echec() { echo; log "ÉCHEC à l'étape $1 : $2"; echo "Voir INSTALL.md, section « Dépannage »."; exit 1; }
DEPOT=https://github.com/VincentMorhet/HealthBot.git
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu130}
PORT=${PORT:-8080}
export PORT MEMOIRE_GPU=${MEMOIRE_GPU:-0.48}

# ---------------------------------------------------------------- 1. prérequis
log "1. prérequis"
[ "$(uname -s)" = Linux ] || echec 1 "ce script est prévu pour Linux"
for c in git curl docker nvidia-smi; do command -v $c > /dev/null || echec 1 "commande « $c » introuvable"; done
command -v python3.12 > /dev/null || echec 1 "Python 3.12 introuvable (Ubuntu : sudo apt install python3.12 python3.12-venv)"
python3.12 -c "import venv, ensurepip" 2> /dev/null || echec 1 "module venv absent (Ubuntu : sudo apt install python3.12-venv)"
nvidia-smi -L > /dev/null 2>&1 || echec 1 "nvidia-smi ne voit aucune carte NVIDIA"
docker info > /dev/null 2>&1 || echec 1 "Docker ne répond pas (droits : sudo usermod -aG docker \$USER, puis se reconnecter)"
log "   carte : $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)"
mem=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -dc '0-9')
if [ -n "$mem" ] && [ "$mem" -lt 60000 ]; then
  echec 1 "mémoire GPU de $((mem / 1024)) Go : il en faut 64 au moins (modèle 35 Go en FP8, adaptateur 7,5 Go, cache)"
fi
[ -z "$mem" ] && log "   mémoire GPU non rapportée (mémoire unifiée, comme sur le DGX Spark) : $(free -g | awk '/^Mem/{print $2}') Go de mémoire"

# ---------------------------------------------------------------- 2. code
ICI=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" 2> /dev/null && pwd || true)
if [ -n "$ICI" ] && [ -f "$ICI/INSTALL.md" ] && [ -d "$ICI/vitrine" ]; then
  cd "$ICI"
  log "2. code : dossier existant $PWD"
else
  DOSSIER=${DOSSIER:-$HOME/HealthBot}
  if [ -d "$DOSSIER/.git" ]; then
    log "2. code : mise à jour de $DOSSIER"
    git -C "$DOSSIER" pull -q --ff-only || echec 2 "git pull refusé dans $DOSSIER"
  else
    log "2. code : clone dans $DOSSIER"
    git clone -q "$DEPOT" "$DOSSIER" || echec 2 "clone impossible"
  fi
  cd "$DOSSIER"
fi
libre=$(df -BG --output=avail . | tail -1 | tr -dc '0-9')
[ "$libre" -ge 120 ] || log "   ATTENTION : $libre Go libres ici, il en faut environ 120 (moins si les modèles sont déjà dans le cache)"

# ---------------------------------------------------------------- 3. environnement Python
if .venv/bin/python -c "import torch, transformers, sentence_transformers, httpx, yaml, huggingface_hub; assert torch.cuda.is_available()" 2> /dev/null; then
  log "3. environnement Python : déjà prêt"
else
  log "3. environnement Python (quelques minutes)"
  [ -d .venv ] || python3.12 -m venv .venv
  .venv/bin/pip install -q --upgrade pip
  .venv/bin/pip install -q torch==2.14.1 --index-url "$TORCH_INDEX" \
    || echec 3 "PyTorch introuvable sur $TORCH_INDEX (choisir l'index de sa version de CUDA sur https://pytorch.org, variable TORCH_INDEX)"
  .venv/bin/pip install -q -r requirements.txt || echec 3 "pip install -r requirements.txt"
  .venv/bin/python -c "import torch; assert torch.cuda.is_available()" 2> /dev/null \
    || echec 3 "PyTorch ne voit pas le GPU (index $TORCH_INDEX inadapté à la carte ou au pilote ?)"
fi

# ---------------------------------------------------------------- 4. téléchargements
log "4. téléchargements (environ 80 Go la première fois ; reprise possible en relançant)"
bash outils/telecharger.sh || echec 4 "outils/telecharger.sh"
[ "$(wc -l < data/chunks/chunks.jsonl)" -eq 47036 ] || echec 4 "data/chunks/chunks.jsonl incomplet"
for f in bm25.pkl chunks_ids.json dense.npy meta.json; do [ -s data/index/$f ] || echec 4 "data/index/$f absent"; done

# ---------------------------------------------------------------- 5. recherche
log "5. essai de la recherche documentaire"
HF_HUB_OFFLINE=1 PYTHONPATH=. .venv/bin/python -m retriever.index search "fièvre chez un enfant de 3 ans" --k 3 2> /dev/null \
  | grep -q "Haute Autorité de santé" || echec 5 "la recherche ne renvoie aucun passage de la HAS"
log "   la recherche répond"
if [ "${SANS_LANCEMENT:-0}" = 1 ]; then
  log "prêt ; lancement sauté (SANS_LANCEMENT=1). Pour lancer : voir INSTALL.md, étape 6"
  exit 0
fi

# ---------------------------------------------------------------- 6. lancement
mkdir -p runs/logs
if curl -sf "127.0.0.1:$PORT/api/etat" > /dev/null 2>&1; then
  log "6. un site répond déjà sur le port $PORT : il est réutilisé"
else
  log "6. lancement de vLLM et du site (premier chargement du modèle : de 5 à 15 minutes)"
  setsid nohup bash runs/vitrine.sh --attendre >> runs/logs/vitrine.log 2>&1 < /dev/null &
  for i in $(seq 1 180); do
    curl -sf "127.0.0.1:$PORT/api/etat" 2> /dev/null | grep -q '"pret": true' && break
    grep -q "ÉCHEC" runs/logs/vitrine.log && echec 6 "$(grep ÉCHEC runs/logs/vitrine.log | tail -1) ; docker logs vllm-agent 2>&1 | tail -50"
    [ $((i % 6)) -eq 0 ] && log "   en attente du modèle ($((i / 6)) min)"
    sleep 10
  done
  curl -sf "127.0.0.1:$PORT/api/etat" | grep -q '"pret": true' || echec 6 "le site n'est pas prêt après 30 minutes (runs/logs/vitrine.log)"
fi

# ---------------------------------------------------------------- 7. vérification
log "7. vérification finale"
.venv/bin/python outils/verifier.py --url "http://127.0.0.1:$PORT" || echec 7 "outils/verifier.py"
echo
log "installation terminée : http://127.0.0.1:$PORT/"
log "arrêt : pkill -f vitrine.serveur ; docker rm -f vllm-agent"
