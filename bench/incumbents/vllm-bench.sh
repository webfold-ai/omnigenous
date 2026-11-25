#!/usr/bin/env bash
# vLLM's own benchmark suite - the shape most users compare against.
# https://github.com/vllm-project/vllm/tree/main/benchmarks (Apache-2.0)
TOOL=vllm-bench
. "$(dirname "$0")/_common.sh"

command -v vllm >/dev/null 2>&1 || die "the vllm CLI is not installed (pip install vllm)"

case "$WORKLOAD" in
  ttft|itl|throughput) SUB="serve" ;;
  cache-hit)           SUB="serve" ;;
  *)                   die "workload '$WORKLOAD' is not one vllm bench runs here" ;;
esac

vllm bench "$SUB" --backend openai --base-url "$TARGET" --model "$MODEL" \
  --num-prompts 200 --save-result --result-dir "$OUT" 2>&1 | tee "$OUT/stdout.log"
code=${PIPESTATUS[0]}
printf 'vllm-bench exit=%s  raw=%s\n' "$code" "$OUT"
exit "$code"
