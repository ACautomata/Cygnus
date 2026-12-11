#!/usr/bin/env bash
# Serve one checkpoint as eight TP=1 vLLM replicas on the K100_AI cards.
#
# Usage:
#   serve_eval_replicas.sh start <model> <served-name> <log-dir> [first-port]
#   serve_eval_replicas.sh stop <log-dir>
#   serve_eval_replicas.sh wait <first-port> [replicas] [timeout-seconds]
#
# Each replica runs in its own session so stop can signal the whole process
# group, including the vLLM engine children.
#
# The training-bound eight-dataset evaluation reads /v1/models and requires
# every served name to report the same checkpoint root as the final training
# checkpoint. Pass the checkpoint's absolute path as <model>, and keep that
# path identical on every replica mounted by the evaluation process.
#
# Overridable environment variables:
#   REPLICAS (default 8), CARD_OFFSET (default 0),
#   MAX_MODEL_LEN (default 12288).
#   HF_HOME is optional and is forwarded unchanged when set. No root cache is
#   selected by this script; local model paths remain the model source.
#
# Prefix caching and async scheduling are off: the paper's vLLM 0.7.3 had
# neither, and the HCU stack produced degenerate token loops with prefix
# caching in the T7 diagnostics.
set -e

CARDS=${REPLICAS:-8}
CARD_OFFSET=${CARD_OFFSET:-0}
# The eight-benchmark eval needs prompt + a 4096-token completion plus slack;
# 6144 rejected long HotPotQA prompts with HTTP 400 (T8b).
MAX_MODEL_LEN=${MAX_MODEL_LEN:-12288}
DTK_ENV=/opt/dtk/env.sh
if [ -f "$DTK_ENV" ]; then
  source "$DTK_ENV"
fi

HF_ENV=()
if [ -n "${HF_HOME:-}" ]; then
  HF_ENV+=("HF_HOME=$HF_HOME")
fi

start_replicas() {
  model=$1
  served_name=$2
  log_dir=$3
  first_port=${4:-8000}
  mkdir -p "$log_dir"
  index=0
  while [ "$index" -lt "$CARDS" ]; do
    port=$((first_port + index))
    card=$((CARD_OFFSET + index))
    setsid env \
      HIP_VISIBLE_DEVICES="$card" \
      "${HF_ENV[@]}" \
      HF_HUB_OFFLINE=1 \
      HF_HUB_DISABLE_TELEMETRY=1 \
      nohup vllm serve "$model" \
        --served-model-name "$served_name" \
        --port "$port" \
        --max-model-len "${MAX_MODEL_LEN}" \
        --gpu-memory-utilization 0.85 \
        --no-enable-prefix-caching \
        --no-async-scheduling \
      > "$log_dir/replica-$index.log" 2>&1 &
    echo "$!" > "$log_dir/replica-$index.pid"
    echo "started replica $index on card $card port $port pid $!"
    index=$((index + 1))
  done
}

stop_replicas() {
  log_dir=$1
  for pid_file in "$log_dir"/replica-*.pid; do
    [ -e "$pid_file" ] || continue
    pid=$(cat "$pid_file")
    if kill -0 "$pid" 2>/dev/null; then
      kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
      echo "stopped process group $pid"
    fi
    rm -f "$pid_file"
  done
}

wait_replicas() {
  first_port=${1:-8000}
  replicas=${2:-$CARDS}
  timeout=${3:-1200}
  deadline=$((SECONDS + timeout))
  index=0
  while [ "$index" -lt "$replicas" ]; do
    port=$((first_port + index))
    until curl -sf "http://127.0.0.1:$port/v1/models" >/dev/null; do
      if [ "$SECONDS" -ge "$deadline" ]; then
        echo "replica on port $port not ready before timeout" >&2
        return 1
      fi
      sleep 5
    done
    echo "replica on port $port ready"
    index=$((index + 1))
  done
}

case ${1:-} in
  start) shift; start_replicas "$@" ;;
  stop) shift; stop_replicas "$@" ;;
  wait) shift; wait_replicas "$@" ;;
  *)
    echo "usage: $0 {start <model> <served-name> <log-dir> [first-port]|stop <log-dir>|wait [first-port] [replicas] [timeout]}" >&2
    exit 2
    ;;
esac
