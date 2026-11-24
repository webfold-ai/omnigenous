#!/usr/bin/env bash
# AIPerf - the cross-check for the numbers GuideLLM produces.
# https://github.com/ai-dynamo/aiperf (Apache-2.0)
TOOL=aiperf
. "$(dirname "$0")/_common.sh"

command -v aiperf >/dev/null 2>&1 || die "aiperf is not installed (uv pip install aiperf)"

case "$WORKLOAD" in
  ttft)       MODE="--measurement-type=latency" ;;
  itl)        MODE="--measurement-type=latency" ;;
  throughput) MODE="--measurement-type=throughput" ;;
  *)          die "workload '$WORKLOAD' is not one AIPerf measures here (ttft|itl|throughput)" ;;
esac

aiperf profile --url "$TARGET" --model "$MODEL" $MODE \
  --output-dir "$OUT" 2>&1 | tee "$OUT/stdout.log"
code=${PIPESTATUS[0]}
printf 'aiperf exit=%s  raw=%s\n' "$code" "$OUT"
exit "$code"
