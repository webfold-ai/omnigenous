#!/bin/bash
# THE REQUEST LOOP (PeeWee's recipe): one completion every 30 s for 30+ minutes.
# Per request: wall, prompt/completion tokens, tok/s, the text, the server's RSS + VmHWM,
# the GPU bytes, and the tier bill lines the request produced. Ends with /health + /v1/models.
OUT=/home/liam/peewee/serve/loop.csv
FAIL=/home/liam/peewee/serve/loop-fail.log
TIERLOG=/home/liam/peewee/serve/tier-bill.log
LOG=/home/liam/peewee/serve/server.log
PROG=/home/liam/peewee/serve/loop-progress.log
echo "n,prompt,wall_s,prompt_tok,completion_tok,tok_s,rss_kb,hwm_kb,gpu_mib" > "$OUT"
: > "$FAIL"; : > "$TIERLOG"; : > "$PROG"
PROMPTS=(
"What is the capital of France?"
"def add(a, b):"
"Johann Sebastian Bach was born in"
"The capital of France is"
"What is 17 times 4?"
"Name three primary colors."
"Who wrote Pride and Prejudice?"
"What do cats usually eat?"
"Give me a synonym for happy."
"At what temperature does water boil in Celsius?"
)
n=0
start=$(date +%s)
while true; do
  el=$(( $(date +%s) - start ))
  [ "$el" -ge 1800 ] && break
  p="${PROMPTS[$((n % ${#PROMPTS[@]}))]}"
  before=$(wc -l < "$LOG" 2>/dev/null); before=${before:-0}
  t0=$(date +%s.%N)
  resp=$(curl -s -m 150 http://127.0.0.1:8090/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d "{\"model\":\"servefold-q4\",\"messages\":[{\"role\":\"user\",\"content\":\"$p\"}],\"max_tokens\":48,\"temperature\":0}")
  t1=$(date +%s.%N)
  wall=$(awk "BEGIN{printf \"%.2f\", $t1-$t0}")
  ctok=$(python3 -c "import json,sys
try: print(json.loads(sys.stdin.read())['usage']['completion_tokens'])
except Exception: print('')" <<< "$resp")
  ptok=$(python3 -c "import json,sys
try: print(json.loads(sys.stdin.read())['usage']['prompt_tokens'])
except Exception: print('')" <<< "$resp")
  text=$(python3 -c "import json,sys
try: print(json.loads(sys.stdin.read())['choices'][0]['message']['content'].replace(chr(10),' ')[:400])
except Exception: print('')" <<< "$resp")
  if [ -z "$ctok" ]; then echo "req $n FAILED rc-body: ${resp:0:200}" >> "$FAIL"; fi
  tok=$(awk "BEGIN{printf \"%.2f\", ($ctok+0)/($wall+0.001)}")
  spid=$(pgrep -x qwen4_serve | head -1)
  rss=$(awk '/^VmRSS/{print $2}' /proc/$spid/status 2>/dev/null)
  hwm=$(awk '/^VmHWM/{print $2}' /proc/$spid/status 2>/dev/null)
  swp=$(awk '/^VmSwap/{print $2}' /proc/$spid/status 2>/dev/null)
  gpu=$(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits 2>/dev/null | paste -sd+ | bc 2>/dev/null)
  echo "$n,\"$p\",$wall,${ptok:-0},${ctok:-0},$tok,${rss:-0},${hwm:-0},${gpu:-NA}" >> "$OUT"
  echo "text[$n]: $text" >> "$PROG"
  tail -n +"$((before+1))" "$LOG" 2>/dev/null | grep -E "fetched|moe-fetch|\[vram-pool\]" >> "$TIERLOG"
  echo "[$n] wall $wall s, tok/s $tok, rss ${rss:-?} kB, hwm ${hwm:-?} kB, swap ${swp:-?} kB, gpu ${gpu:-NA} MiB" >> "$PROG"
  n=$((n+1))
  el2=$(( $(date +%s) - start ))
  left=$(( 30 - el2 % 30 ))
  [ "$left" -gt 0 ] && sleep "$left"
done
echo "── health ──" >> "$PROG"
curl -s -m 30 http://127.0.0.1:8090/health >> "$PROG" 2>&1; echo >> "$PROG"
curl -s -m 30 http://127.0.0.1:8090/v1/models >> "$PROG" 2>&1; echo >> "$PROG"
echo "LOOP-DONE requests=$n" >> "$PROG"
