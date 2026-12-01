#!/usr/bin/env bash
# Usage: MODE=tp2|pp2 [MODEL_REPO=...] [DRAFT_REPO=Qwen/Qwen3-0.6B SPEC_TOKENS=3] [EXTRA_ARGS="<vllm flags>"] bash serve.sh
#        -> http://localhost:8000, model "qwen3-8b"
set -euo pipefail

MODE="${MODE:-tp2}"
PORT="${PORT:-8000}"
MODEL_REPO="${MODEL_REPO:-Qwen/Qwen3-8B}"
MODEL_REVISION="${MODEL_REVISION:-b968826d9c46dd6066d109eabc6255188de91218}"
MODEL_DIR="${MODEL_DIR:-/tmp/models/${MODEL_REPO##*/}}"
DRAFT_REPO="${DRAFT_REPO:-}"            # empty = no speculative decoding
DRAFT_REVISION="${DRAFT_REVISION:-main}"
DRAFT_DIR="${DRAFT_DIR:-/tmp/models/${DRAFT_REPO##*/}}"
SPEC_TOKENS="${SPEC_TOKENS:-3}"         # how many words the draft model guesses per step (K)
SPEC_METHOD="${SPEC_METHOD:-}"          # empty = separate small model; "eagle3" = EAGLE-3 draft head
SPEC_PER_BS="${SPEC_PER_BS:-}"          # optional K by load: [[from,to,K],...], or "auto" = computed by tools/spec_table.py
EXTRA_ARGS="${EXTRA_ARGS:-}"
SERVED_NAME="${SERVED_NAME:-qwen3-8b}"       # model name in the API; the bonus model uses qwen3-30b-a3b
GATE_K="${GATE_K:-0}"                  # >0 = put server/gate.py in front: at most GATE_K long prompts in vLLM at once
VLLM_VERSION="0.34.0"

# Pre-downloaded packages/weights from an attached Kaggle Dataset (see notebook/prepare_dataset.ipynb).
# Found automatically anywhere under /kaggle/input (up to 5 levels deep); without them everything is downloaded as before.
KAGGLE_INPUT="${KAGGLE_INPUT:-/kaggle/input}"   # attached datasets/notebooks are mounted somewhere below this
WHEELS_DIR="${WHEELS_DIR:-$(find "$KAGGLE_INPUT" -maxdepth 5 -type d -name wheels -print -quit 2>/dev/null || true)}"
# Models from the input are OFF by default: reading weights from a mounted notebook output was ~20 s per layer
# (12+ min for Int8), while HuggingFace downloads them in ~1 min. Set OFFLINE_MODELS=1 to use them anyway.
OFFLINE_MODELS="${OFFLINE_MODELS:-0}"
LOCAL_MODELS="${LOCAL_MODELS:-}"
if [ "$OFFLINE_MODELS" = "1" ] && [ -z "$LOCAL_MODELS" ]; then
  LOCAL_MODELS="$(find "$KAGGLE_INPUT" -maxdepth 5 -type d -name models -print -quit 2>/dev/null || true)"
fi
echo "[serve] offline wheels: ${WHEELS_DIR:-none}  offline models: ${LOCAL_MODELS:-none}"

if ! python -c "import vllm, sys; sys.exit(vllm.__version__ != '$VLLM_VERSION')" 2>/dev/null; then
  if [ -n "$WHEELS_DIR" ]; then
    echo "[serve] installing vllm==$VLLM_VERSION offline from $WHEELS_DIR ..."
    pip install -q --no-index --find-links "$WHEELS_DIR" "vllm==$VLLM_VERSION"
  else
    echo "[serve] installing vllm==$VLLM_VERSION from PyPI ..."
    pip install -q "vllm==$VLLM_VERSION"
  fi
fi

download() {  # download <repo> <revision> <dir>; skipped if already there or copied from the dataset
  local name="${1##*/}"
  if [ -z "$LOCAL_MODELS" ] && [ -L "$3" ]; then rm -f "$3"; fi   # drop a link to the input left by an earlier run
  if [ ! -f "$3/config.json" ] && [ -n "$LOCAL_MODELS" ] && [ -f "$LOCAL_MODELS/$name/config.json" ]; then
    echo "[serve] using $1 from $LOCAL_MODELS/$name"
    mkdir -p "$(dirname "$3")" && ln -sfn "$LOCAL_MODELS/$name" "$3"
  fi
  if [ ! -f "$3/config.json" ]; then
    echo "[serve] downloading $1 ($2) to $3 ..."
    python - "$1" "$2" "$3" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo, rev, local_dir = sys.argv[1:4]
snapshot_download(repo, revision=rev, local_dir=local_dir,
                  allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "tokenizer*", "*.model"])
PY
  fi
}

download "$MODEL_REPO" "$MODEL_REVISION" "$MODEL_DIR"

SPEC=()
if [ -n "$DRAFT_REPO" ]; then
  download "$DRAFT_REPO" "$DRAFT_REVISION" "$DRAFT_DIR"
  CFG="\"model\": \"$DRAFT_DIR\", \"num_speculative_tokens\": $SPEC_TOKENS"
  [ -n "$SPEC_METHOD" ] && CFG="$CFG, \"method\": \"$SPEC_METHOD\""
  [ "$SPEC_PER_BS" = "auto" ] && SPEC_PER_BS="$(python "$(dirname "$0")/tools/spec_table.py")"
  [ -n "$SPEC_PER_BS" ] && CFG="$CFG, \"num_speculative_tokens_per_batch_size\": $SPEC_PER_BS"
  SPEC=(--speculative-config "{$CFG}")
fi

case "$MODE" in
  tp2) PARALLEL="--tensor-parallel-size 2" ;;
  pp2) PARALLEL="--pipeline-parallel-size 2" ;;
  *)   echo "[serve] unknown MODE=$MODE (use tp2 or pp2)"; exit 1 ;;
esac

echo "[serve] MODE=$MODE  MODEL=$MODEL_REPO as $SERVED_NAME  DRAFT=${DRAFT_REPO:-none}  SPEC_TOKENS=$SPEC_TOKENS  SPEC_METHOD=${SPEC_METHOD:-draft_model}  SPEC_PER_BS=${SPEC_PER_BS:-none}  GATE_K=$GATE_K  EXTRA_ARGS=$EXTRA_ARGS"
if [ "$GATE_K" -gt 0 ]; then
  echo "[serve] gate on: vLLM on :8001, gate on :$PORT, GATE_K=$GATE_K"
  # shellcheck disable=SC2086
  vllm serve "$MODEL_DIR" --served-model-name "$SERVED_NAME" $PARALLEL --dtype half --port 8001 "${SPEC[@]}" $EXTRA_ARGS &
  VLLM_PID=$!
  GATE_K="$GATE_K" PORT="$PORT" GATE_UPSTREAM=http://127.0.0.1:8001 python "$(dirname "$0")/server/gate.py" &
  GATE_PID=$!
  trap 'kill $VLLM_PID $GATE_PID 2>/dev/null' EXIT INT TERM
  wait -n "$VLLM_PID" "$GATE_PID"   # if either one stops, stop the other and exit (the notebook sees the crash)
  exit $?
fi
# shellcheck disable=SC2086
exec vllm serve "$MODEL_DIR" --served-model-name "$SERVED_NAME" $PARALLEL --dtype half --port "$PORT" "${SPEC[@]}" $EXTRA_ARGS
