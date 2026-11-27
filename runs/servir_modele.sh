#!/usr/bin/env bash
# vLLM générique pour tester un modèle candidat en RAG agentique (2026-11-11).
# Usage : runs/servir_modele.sh <id HF> <nom servi> <mémoire 0-1> [options vLLM supplémentaires...]
# Exemple Qwen3.5+ : runs/servir_modele.sh Qwen/Qwen3.6-35B-A3B-FP8 q36moe 0.60 --reasoning-parser qwen3 \
#   --tool-call-parser qwen3_coder --language-model-only
cd "$(dirname "$0")/.."
MODELE=$1; NOM=$2; MEM=$3; shift 3
docker rm -f vllm-ft vllm-agent > /dev/null 2>&1 || true
docker run -d --name vllm-agent --gpus=all --ipc=host -e HF_HUB_OFFLINE=1 \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" -v "$PWD/runs:/runs:ro" -p 127.0.0.1:8000:8000 \
  nvcr.io/nvidia/vllm:26.09-py3 \
  vllm serve "$MODELE" --max-model-len 32768 --gpu-memory-utilization "$MEM" --served-model-name "$NOM" \
    --enable-auto-tool-choice "$@"
