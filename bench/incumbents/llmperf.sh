#!/usr/bin/env bash
# LLMPerf - the API-shaped load harness (canonical repository; the Emerging-AI copy is an older fork).
# https://github.com/ray-project/LLMPerf (Apache-2.0)
TOOL=llmperf
. "$(dirname "$0")/_common.sh"

command -v llmperf >/dev/null 2>&1 || die "llmperf is not installed (pip install git+https://github.com/ray-project/LLMPerf)"

OPENAI_API_BASE="$TARGET/v1" OPENAI_API_KEY="${OPENAI_API_KEY:-unused}" \
  llmperf --model "$MODEL" --llm-api openai --num-concurrent-requests 4 --timeout 600 \
  > "$OUT/stdout.log" 2>&1
code=$?
printf 'llmperf exit=%s  raw=%s\n' "$code" "$OUT"
exit "$code"
