#!/usr/bin/env bash
# Usage: MODE=tp2|pp2 [EXTRA_ARGS="<vllm flags>"] bash serve.sh  ->  http://localhost:8000, model "qwen3-8b"
set -euo pipefail

MODE="${MODE:-tp2}"
PORT="${PORT:-8000}"
MODEL_REPO="${MODEL_REPO:-Qwen/Qwen3-8B}"
MODEL_REVISION="${MODEL_REVISION:-b968826d9c46dd6066d109eabc6255188de91218}"
MODEL_DIR="${MODEL_DIR:-/tmp/models/${MODEL_REPO##*/}}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
VLLM_VERSION="0.34.0"

if ! python -c "import vllm, sys; sys.exit(vllm.__version__ != '$VLLM_VERSION')" 2>/dev/null; then
  echo "[serve] installing vllm==$VLLM_VERSION ..."
  pip install -q "vllm==$VLLM_VERSION"
fi

if [ ! -f "$MODEL_DIR/config.json" ]; then
  echo "[serve] downloading $MODEL_REPO ($MODEL_REVISION) to $MODEL_DIR ..."
  python - <<PY
from huggingface_hub import snapshot_download
snapshot_download("$MODEL_REPO", revision="$MODEL_REVISION", local_dir="$MODEL_DIR",
                  allow_patterns=["*.json", "*.safetensors", "*.txt", "tokenizer*", "*.model"])
PY
fi

case "$MODE" in
  tp2) PARALLEL="--tensor-parallel-size 2" ;;
  pp2) PARALLEL="--pipeline-parallel-size 2" ;;
  *)   echo "[serve] unknown MODE=$MODE (use tp2 or pp2)"; exit 1 ;;
esac

echo "[serve] MODE=$MODE  PARALLEL=$PARALLEL  EXTRA_ARGS=$EXTRA_ARGS"
# shellcheck disable=SC2086
exec vllm serve "$MODEL_DIR" --served-model-name qwen3-8b $PARALLEL --dtype half --port "$PORT" $EXTRA_ARGS
