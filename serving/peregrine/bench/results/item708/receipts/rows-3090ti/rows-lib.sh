#!/bin/bash
# item 708 lane: the rows library - bench() runs the e3a bench with a VRAM sampler beside it and
# prints the rows; sourced by the pass scripts under the lease. Needs M, BIN, GGUF in the env.
at() { date -u +%FT%TZ; }
sampler() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 5 > "$1" 2>/dev/null & echo $!; }
# bench <tag> <np> <ngen> <ctx> <arms> <prompts> <extra flags...>   (the env decides B or C)
bench() {
  local tag=$1 np=$2 ngen=$3 ctx=$4 arms=$5 prompts=$6; shift 6
  local sp=$M/$tag.vram spid; spid=$(sampler "$sp")
  echo "-- $(at) $tag: np=$np arms=$arms prompts=$prompts pool=${SERVEFOLD_VRAM_POOL:-off} batch=${SERVEFOLD_EXPERT_BATCH:-on}; load $(cut -d' ' -f1-3 /proc/loadavg); MemAvailable $(awk '/^MemAvailable:/ {print int($2/1024)}' /proc/meminfo) MiB; vram free $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) MiB"
  nice -n 5 "$BIN" "$GGUF" "$np" "$ngen" "$ctx" --arms "$arms" --repeat 1 --prompts "$prompts" "$@" > "$M/$tag.rows.jsonl" 2> "$M/$tag.rows.err"
  local rc=$?; kill "$spid" 2>/dev/null
  local vmax; vmax=$(sort -n "$sp" 2>/dev/null | tail -1)
  echo "   rc=$rc at $(at); rows $(grep -c '"kind":"row"' "$M/$tag.rows.jsonl"), vram used max ${vmax:-?} MiB; chunk lines $(grep -c '\[chunk\] pos' "$M/$tag.rows.err"); pool lines $(grep -c '\[vram-pool\]' "$M/$tag.rows.err")"
  python3 - "$M/$tag.rows.jsonl" <<'PY'
import json, sys
for line in open(sys.argv[1]):
    try: r = json.loads(line)
    except Exception: continue
    k = r.get("kind")
    if k == "row":
        f16 = r['first16']
        print(f"   {r['name']} {r['arm']}: ttft {r['ttft_ms']} ms, prefill {r['prefill_tok_s']} tok/s, decode {r['decode_tok_s']} tok/s, out {r['out_tokens']}, eos {r['stopped_eos']}, strict {r['strict_pass']}, first16 {f16[:8] if f16 else None}, answer {r['answer_visible'][:70]!r}")
    elif k == "nll":
        print(f"   nll {r['name']}: {r['bits_per_token']} bits/token, perplexity {r['perplexity']}, {r['prompt_tokens']} tokens")
    elif k == "load":
        print(f"   load {r.get('load_s')} s, RSS {r.get('rss_mib')} MiB, vram free after load {r.get('vram_free_mib_after_load')} MiB, pool {json.dumps(r.get('pool'))[:200]}")
    elif k == "pin" and r.get("arm") != "seq":
        print(f"   pin {r['name']} {r['arm']}: equal_first16 {r['equal_first16']} equal_all {r['equal_all_ids']}")
    elif k == "floor":
        print("   FLOOR", json.dumps(r)[:200])
PY
}
