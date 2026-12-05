#!/usr/bin/env bash
# Quick end-to-end check: run the bench on one contract with a few providers.
# All output is shown and also concatenated into results/smoke/<timestamp>.log
# Usage: ./smoke-bench.sh
set -u
cd "$(dirname "$0")"

CONTRACT="UA-2016-10-10-001036-b-b1"

# "<provider> <model>" pairs
RUNS=(
  "openai gpt-6-luna"
  "anthropic claude-haiku-5-5"
  "cohere command-a-plus-05-2026"
  "mistral mistral-small-latest"
  "openrouter google/gemma-4-31b-it:free"
  "deepseek deepseek-flash"
  "zai glm-4.6v-flash"
  "gemini gemini-4-hydrogen"
)

LOG_DIR="results/smoke"
LOG="$LOG_DIR/$(date +%Y-%m-%d_%H-%M-%S).log"
mkdir -p "$LOG_DIR"

failed=()
{
  echo "smoke bench, contract $CONTRACT, $(date -Iseconds)"
  echo
  for run in "${RUNS[@]}"; do
    read -r provider model <<< "$run"
    echo "=== $provider/$model ==="
    uv run python -m src.bench "$model" --provider "$provider" --contract "$CONTRACT" 2>&1 || failed+=("$provider/$model")
    echo
  done
  if ((${#failed[@]})); then
    echo "failed: ${failed[*]}"
  else
    echo "all runs finished"
  fi
} | tee "$LOG"

echo "log: $LOG"
grep -q "^failed:" "$LOG" && exit 1 || exit 0
