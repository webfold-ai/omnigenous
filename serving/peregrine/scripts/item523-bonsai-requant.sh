#!/bin/bash
# item523 — the dequant A/B for the native Bonsai path: let the PrismML REFERENCE runtime
# dequantize its own PQ2_0 (the one layout peregrine's reader could not settle by a forward pass)
# and re-express every quantized tensor in a type peregrine reads without dispute (Q8_0). The
# native bench then loads THAT file with the same Hadamard un-fold and forward and scores the same
# text: coherent here and broken on the original isolates the PQ2_0 dequant; broken here too moves
# the search to the un-fold or the forward. A derived, labelled file — never a substitute for the
# official bytes, and deleted after the control.
#   item523-bonsai-requant.sh <TYPE> <output-directory>
# Operately: benchmark-qwen4-gsq-rco-2-GHqEBlVnjBQifCMXRHEP5Y (Orca item 523).
# Environment: ITEM523_PRISM (required), ITEM523_SOURCE (required), ITEM523_VARIANT, ITEM523_RUN,
# ITEM523_WORK (receipts).
set -u
umask 077
: "${ITEM523_PRISM:?ITEM523_PRISM must name the reference runtime directory}"
: "${ITEM523_SOURCE:?ITEM523_SOURCE must name the GGUF directory}"
: "${ITEM523_WORK:?ITEM523_WORK must name the private work directory}"
VARIANT=${ITEM523_VARIANT:-Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf}
IN=$ITEM523_SOURCE/$VARIANT
TYPE=${1:?type}; OUTDIR=${2:?output directory}
RUN=${ITEM523_RUN:-$ITEM523_WORK/run}
mkdir -p "$OUTDIR" "$ITEM523_WORK/bonsai-native"
TAG=$RUN/requant-$(date -u +%Y%m%dT%H%M%SZ)
LOG=$TAG.log
exec >>"$LOG" 2>&1
at() { date -u +%FT%TZ; }
say() { echo "$(at) $*"; }
BASE=${VARIANT%.gguf}
OUT=$OUTDIR/$BASE.requant-$TYPE.gguf
FREE=$(df -Pm "$OUTDIR" | awk 'NR==2 {print $4}')
say "##### requant: $($ITEM523_PRISM/llama-cli --version 2>&1 | sed -n 2p): $VARIANT -> $TYPE at $OUT (root/$(df -Pm / | awk 'NR==2 {print $4}') MiB free, out fs $FREE MiB free)"
t0=$(date +%s)
"$ITEM523_PRISM/llama-quantize" --allow-requantize "$IN" "$OUT" "$TYPE" 8 > "$TAG.q.raw" 2>&1
rc=$?
say "quantize rc=$rc wall=$(( $(date +%s) - t0 ))s"
grep -E "\[ [0-9]+/ [0-9]+\]|requant|total size|quantizing|Info: file type|Info: file size" "$TAG.q.raw" | tail -8 | cut -c1-160
[ $rc -eq 0 ] || { tail -20 "$TAG.q.raw" | cut -c1-200; exit $rc; }
SZ=$(stat -c %s -- "$OUT")
SHA=$(sha256sum -- "$OUT" | awk '{print $1}')
say "derived file: $OUT $SZ bytes sha256 $SHA (labelled: requantized from the official $VARIANT by the reference runtime)"
jq -n --arg out "$OUT" --argjson size "$SZ" --arg sha "$SHA" --arg type "$TYPE" --arg from "$VARIANT" --argjson rc "$rc" \
  '{kind: "requant", from: $from, type: $type, path: $out, bytes: $size, sha256: $sha, rc: $rc}' > "$TAG.json"
cat "$TAG.json"
cp -- "$TAG".* "$ITEM523_WORK/bonsai-native/" 2>/dev/null
echo "$OUT $SHA" > "$ITEM523_WORK/bonsai-native/requant-latest.txt"
say "##### done: $TAG"
