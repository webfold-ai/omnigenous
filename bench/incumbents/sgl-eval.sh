#!/usr/bin/env bash
# sgl-eval - the accuracy side of the quality column.
# https://github.com/sgl-project/sgl-eval (Apache-2.0)
TOOL=sgl-eval
. "$(dirname "$0")/_common.sh"

command -v sgl-eval >/dev/null 2>&1 || die "sgl-eval is not installed (see the upstream README)"
[ "$WORKLOAD" = "quality" ] || die "sgl-eval measures the quality workload only (got '$WORKLOAD')"

sgl-eval run --base-url "$TARGET" --model "$MODEL" --output-dir "$OUT" 2>&1 | tee "$OUT/stdout.log"
code=${PIPESTATUS[0]}
printf 'sgl-eval exit=%s  raw=%s\n' "$code" "$OUT"
exit "$code"
