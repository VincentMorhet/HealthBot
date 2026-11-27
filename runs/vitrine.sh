#!/usr/bin/env bash
# Lance le site de démonstration interne (vitrine/serveur.py) avec le modèle de référence fusionné (2026-11-23) :
#   1. si vLLM sert déjà le modèle « mes », il est réutilisé ;
#   2. sinon, si le GPU est pris par une autre tâche (vllm-agent ou sft-agent), refus, ou attente avec --attendre ;
#   3. sinon, vLLM est démarré avec le livrable (runs/fusion/dpok16_8 par défaut, ou le chemin donné par MODELE_FUSION).
# Le site écoute sur 127.0.0.1:8080 (HOTE=0.0.0.0 pour l'ouvrir au réseau local, PORT pour changer de port) ; hors de la
# machine, mot de passe exigé (vitrine.serveur --definir-acces), sauf OUVERT=1 (sans mot de passe, décision de Vincent).
# Usage : setsid nohup bash runs/vitrine.sh [--attendre] > runs/logs/vitrine.log 2>&1 &
#         arrêt : pkill -f vitrine.serveur ; docker rm -f vllm-agent
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export HF_HUB_OFFLINE=1 RECLASSEUR=$PWD/runs/reclasseur_ft/modele PYTHONPATH=.
log() { echo "$(date '+%F %H:%M:%S') $*"; }
QWEN=(--reasoning-parser qwen3 --tool-call-parser qwen3_coder --language-model-only)
FUSION=${MODELE_FUSION:-/runs/fusion/dpok16_8}; HOTE=${HOTE:-127.0.0.1}; PORT=${PORT:-8080}
sert_mes() { curl -sf 127.0.0.1:8000/v1/models 2>/dev/null | grep -q '"id":"mes"'; }
if ! sert_mes; then
  while docker ps --format '{{.Names}}' | grep -qE '^(vllm-agent|sft-agent)$'; do
    [ "${1:-}" = "--attendre" ] || { log "GPU occupé par une autre tâche ($(docker ps --format '{{.Names}}' | tr '\n' ' ')) : relancer avec --attendre"; exit 1; }
    sleep 60
  done
  log "démarrage de vLLM avec $FUSION (nom servi : mes)"
  runs/servir_modele.sh "$FUSION" mes 0.48 --quantization fp8 "${QWEN[@]}" > /dev/null
  for i in $(seq 1 120); do sert_mes && break
    docker ps --format '{{.Names}}' | grep -q '^vllm-agent$' || break; sleep 10; done
  sert_mes || { log "ÉCHEC vLLM"; docker logs vllm-agent 2>&1 | tail -15; exit 1; }
  $PY -m common.liberer_cache "$HOME/.cache/huggingface/hub" runs > /dev/null 2>&1
fi
log "vLLM sert « mes » ; démarrage du site sur http://$HOTE:$PORT/"
# RESEAUX : réseaux autorisés, séparés par des espaces (par exemple RESEAUX="10.10.0.0/24")
# REECRITURE=F : question réécrite en requête médicale avant la recherche (2.85 ; activée le 24 novembre à 18 h 25 par
# choix de Vincent, après mesure : 13,1 s en médiane contre 12,4 sans, p90 14,9 s dans les deux cas)
exec $PY -u -m vitrine.serveur --hote "$HOTE" --port "$PORT" --modele mes ${OUVERT:+--sans-mot-de-passe} \
  ${RESEAUX:+--reseaux $RESEAUX} ${REECRITURE:+--reecriture $REECRITURE}
