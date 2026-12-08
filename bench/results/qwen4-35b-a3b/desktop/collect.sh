#!/bin/bash
# vrampool desktop RESULT COLLECTOR — reads ~/peewee/factory/vrampool-results and prints
# the measurement table: per arm x prompt the tok/s, the disk miss rate, the pool's last
# report line, the peak device bytes and the peak RSS. Run after (or during) measure.sh.
OUT=$HOME/peewee/factory/vrampool-results
for tag in t2-off t2-on t4-off t4-on long; do
  ls "$OUT/$tag.out."*.log >/dev/null 2>&1 || continue
  echo "==== $tag"
  for f in "$OUT/$tag.out."*.log; do
    i=${f##*.}
    spd=$(grep -h "\[speed\]" "$f" | sed 's/.*generation: //')
    gen_s=$(echo "$spd" | sed 's/.*in \([0-9.]*\) s.*/\1/')
    tiers=$(grep -h "\[tiers\]" "$f")
    misses=$(echo "$tiers" | sed 's/.*disk misses \([0-9]*\),.*/\1/')
    hits=$(echo "$tiers" | sed 's/.*cache hits \([0-9]*\),.*/\1/')
    moved=$(echo "$tiers" | sed 's/.*), \([0-9]*\) B moved.*/\1/')
    mp_s=NA
    [ -n "$misses" ] && [ -n "$gen_s" ] && mp_s=$(awk -v m="$misses" -v s="$gen_s" 'BEGIN{printf "%.0f", m/s}')
    gpu=$(sort -n "$OUT/$tag.gpu.$i.log" 2>/dev/null | tail -1)
    rss=$(cat "$OUT/$tag.rss.$i.log" 2>/dev/null)
    echo "  prompt $i: $spd · misses ${misses:-?} (${mp_s}/s) · disk hits ${hits:-?} · moved $((moved/1000000)) MB · gpu_max ${gpu:-NA} MiB · rss $((rss/1024)) MiB"
  done
  grep -h "vram-pool" "$OUT/$tag.err."*.log 2>/dev/null | tail -1 | sed 's/^/  pool: /'
done
[ -f "$OUT/tally-long-0.txt" ] && echo "==== oracle (tally-long-0.txt)" && "$HOME/peewee/factory/qwen4-bin/route_oracle" "$OUT/tally-long-0.txt" 2>/dev/null | sed 's/^/  /'
