#!/bin/bash
# item 708 rows, hold 4: llama.cpp b13171 (the item 710 lane b13171 CUDA build, streamed from the box) on the same file and
# the same prompt texts (the bench's own --pin files), -ngl 10, greedy, 32 new tokens: 2K and 8K.
# Run under lease708.sh.
set -u
W=<desktop-home>/item708-rows
LB=<desktop-home>/item708-llama/build/bin/llama-cli
GGUF=<cache>/item578-e3a/gguf/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
at() { date -u +%FT%TZ; }
echo "== $(at) llama.cpp b13171 (CUDA): $($LB --version 2>/dev/null | head -1); $(sha256sum "$LB" | cut -c1-16); $(nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader | head -1)"
for n in 2k 8k; do
  python3 -c "import json; p=json.load(open('$M/prompts-$n.json')); print(p['prompts'][0]['text'])" > "$M/llama-prompt-$n.txt"
  echo "-- $(at) llama.cpp $n: $(wc -c < "$M/llama-prompt-$n.txt") prompt bytes, -ngl 10, temp 0, 32 new, load $(cut -d' ' -f1-3 /proc/loadavg)"
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 5 > "$M/llama-$n.vram" 2>/dev/null & sp=$!
  LD_LIBRARY_PATH=$(dirname "$LB") timeout 1700 "$LB" -m "$GGUF" -ngl 10 -f "$M/llama-prompt-$n.txt" -n 32 --temp 0 -st --no-warmup --jinja --chat-template '{{ messages[0]["content"] }}' > "$M/llama-b13171-$n.out" 2>&1
  rc=$?; kill $sp 2>/dev/null
  echo "   rc=$rc at $(at); vram used max $(sort -n "$M/llama-$n.vram" | tail -1) MiB"
  grep -E "^\[ Prompt:" "$M/llama-b13171-$n.out" | head -2
  echo "   text: $(awk 'f{print; exit} /sampling:/{f=1}' "$M/llama-b13171-$n.out" | cut -c1-160)"
done
