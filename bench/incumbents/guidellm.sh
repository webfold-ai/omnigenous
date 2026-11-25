#!/usr/bin/env bash
# GuideLLM - the primary incumbent for TTFT, ITL and throughput.
# https://github.com/vllm-project/guidellm (Apache-2.0)
TOOL=guidellm
. "$(dirname "$0")/_common.sh"

command -v guidellm >/dev/null 2>&1 || die "guidellm is not installed (uv pip install guidellm)"
printf 'guidellm version: %s\n' "$(guidellm --version 2>/dev/null || echo unknown)" | tee "$OUT/version.txt"

case "$WORKLOAD" in
  ttft)       RATE="--rate-type synchronous" ;;
  itl)        RATE="--rate-type constant --rate 4" ;;
  throughput) RATE="--rate-type throughput" ;;
  *)          die "workload '$WORKLOAD' is not one GuideLLM measures here (ttft|itl|throughput)" ;;
esac

# shellcheck disable=SC2086
guidellm benchmark run --target "$TARGET" --model "$MODEL" $RATE \
  --output-path "$OUT/guidellm.json" 2>&1 | tee "$OUT/stdout.log"
code=${PIPESTATUS[0]}
printf 'guidellm exit=%s  raw=%s\n' "$code" "$OUT"
exit "$code"
