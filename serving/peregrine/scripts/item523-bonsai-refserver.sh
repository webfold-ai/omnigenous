#!/bin/bash
# Reference rows through the reference runtime's SERVER, for the speculative (MTP) and
# non-speculative rows alike, from a RENAMED copy of the pinned build on a loopback non-default
# port. Why a renamed copy: the benchmark host carries a system unit (lfm2-inference.service,
# its model file gone) that fails 0.3 s after every start and re-arms every 5 s, and whose
# ExecStartPre is `pkill -x llama-server` — it sends SIGTERM to every process NAMED llama-server
# on the host, this job's included. The copy is made from the pinned build this item already
# uses and lives in the item's scratch; nothing of the host's is touched.
#
# Per prompt: the templated prompt of the parity file (the bench's own), n_predict N, temperature
# 0, streamed, so every token's arrival is timestamped (first visible token latency; inter-token
# latency median and max), with the server's own timings for prefill and decode rates. VRAM and
# RAM are sampled every 0.5 s for the whole run.
#   item523-bonsai-refserver.sh <parity.json> [spec=off|draft-mtp] [port=8471] [ctx=2560] [n=128] [repeats=2]
# Environment: ITEM523_PRISM (required), ITEM523_SOURCE (required), ITEM523_VARIANT, ITEM523_RUN,
# ITEM523_WORK (receipts). The copy keeps the pinned build's shared libraries through
# LD_LIBRARY_PATH (its RUNPATH is $ORIGIN, which the copy's directory does not carry).
# Operately: benchmark-qwen4-gsq-rco-2-GHqEBlVnjBQifCMXRHEP5Y (Orca item 523).
set -u
umask 077
: "${ITEM523_PRISM:?ITEM523_PRISM must name the reference runtime directory}"
: "${ITEM523_SOURCE:?ITEM523_SOURCE must name the GGUF directory}"
: "${ITEM523_WORK:?ITEM523_WORK must name the private work directory}"
VARIANT=${ITEM523_VARIANT:-Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf}
GGUF=$ITEM523_SOURCE/$VARIANT
RUN=${ITEM523_RUN:-$ITEM523_WORK/run}
export LD_LIBRARY_PATH=$ITEM523_PRISM${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
PARITY=${1:?parity.json}; SPEC=${2:-off}; PORT=${3:-8471}; CTX=${4:-2560}; N=${5:-128}; REPEATS=${6:-2}
command -v jq >/dev/null || { echo "jq is needed"; exit 65; }
command -v perl >/dev/null || { echo "perl is needed (Time::HiRes timestamps)"; exit 65; }
BIN=$RUN/bin/llama-prism-ref-server
mkdir -p "$(dirname "$BIN")"
cp -f "$ITEM523_PRISM/llama-server" "$BIN"
# ggml loads its backends (libggml-cuda, the libggml-cpu variants) from the EXECUTABLE's
# directory unless GGML_BACKEND_PATH says otherwise: the copy would otherwise come up with
# "no backends are loaded" and exit before listening (measured). Point it at the pinned build.
export GGML_BACKEND_PATH=$ITEM523_PRISM
for so in "$ITEM523_PRISM"/libggml-*.so "$ITEM523_PRISM"/libllama-*.so; do
  ln -sf "$so" "$RUN/bin/"
done
TAG=$RUN/refserver-$(date -u +%Y%m%dT%H%M%SZ)-$SPEC
mkdir -p "$TAG" "$ITEM523_WORK/bonsai-native"
LOG=$TAG/refserver.log
exec >>"$LOG" 2>&1
at() { date -u +%FT%TZ; }
say() { echo "$(at) $*"; }
say "##### reference server rows: $("$BIN" --version 2>&1 | grep -i -E 'version|build' | head -2 | paste -sd ';' -), binary $BIN (a copy of the pinned build under a name the host's unit does not kill), spec $SPEC, port $PORT, ctx $CTX, n $N, repeats $REPEATS, on $VARIANT"
SPECS=(--spec-type "$SPEC"); [ "$SPEC" = off ] && SPECS=()
( while true; do echo "$(date -u +%T) $(nvidia-smi --query-gpu=memory.used,memory.free,temperature.gpu --format=csv,noheader)"; sleep 0.5; done ) > "$TAG/vram.txt" & VS=$!
"$BIN" -m "$GGUF" --host 127.0.0.1 --port "$PORT" -c "$CTX" -np 1 -sp --fit-ctx 256 -t 8 "${SPECS[@]}" > "$TAG/server.log" 2>&1 &
SRV=$!
say "server pid $SRV"
t0=$(date +%s.%N)
for _ in $(seq 1 240); do
  kill -0 "$SRV" 2>/dev/null || { say "server exited early: $(tail -3 "$TAG/server.log" | tr '\n' ' ' | cut -c1-300)"; kill "$VS" 2>/dev/null; exit 70; }
  rc=$(curl -s -o /dev/null -w '%{http_code}' -m 2 "http://127.0.0.1:$PORT/health")
  [ "$rc" = 200 ] && break
  sleep 0.5
done
[ "$rc" = 200 ] || { say "server never answered /health with 200 (last http $rc): $(tail -3 "$TAG/server.log" | tr '\n' ' ' | cut -c1-300)"; kill "$SRV" "$VS" 2>/dev/null; exit 70; }
say "listening after $(awk -v a=$t0 -v b="$(date +%s.%N)" 'BEGIN{printf "%.1f", b-a}')s; rss $(awk '/VmRSS/ {print int($2/1024)}' /proc/"$SRV"/status 2>/dev/null) MiB"
grep -E "spec|draft|mtp|n_ctx|offloaded|CUDA0 model buffer" "$TAG/server.log" | cut -c1-160 | head -8
# per-token arrival times come from a stream timestamped at read time
NRUNS=$(jq '.runs | length' "$PARITY")
for r in $(seq 1 "$REPEATS"); do
  for i in $(seq 0 $((NRUNS - 1))); do
    name=$(jq -r ".runs[$i].name" "$PARITY")
    jq -r ".runs[$i].prompt" "$PARITY" > "$TAG/$name.prompt"
    jq -n --arg p "$(cat "$TAG/$name.prompt")" --argjson n "$N" '{prompt: $p, n_predict: $n, temperature: 0, stream: true, cache_prompt: false, timings_per_token: false}' > "$TAG/$name.req.json"
    ts=$(date +%s.%N)
    curl -sN -m 1200 -H 'Content-Type: application/json' -d @"$TAG/$name.req.json" "http://127.0.0.1:$PORT/completion" \
      | perl -MTime::HiRes=time -ne 'BEGIN { $| = 1 } printf "%.6f\t%s", time, $_' > "$TAG/$name.r$r.stream"
    rc=$?
    # the first visible content and the token arrival gaps
    perl -e '
      my ($f, $t0) = @ARGV; open F, "<", $f or die; my (@arr, $text, $tim, $first);
      while (my $t = <F>) { chomp $t; my ($ts, $j) = split /\t/, $t, 2; next unless $j =~ /^data: /; (my $d = $j) =~ s/^data: //; $d =~ s/\s+$//;
        next if $d eq "[DONE]";
        my ($c) = $d =~ /"content":"((?:[^"\\]|\\.)*)"/; my ($stop) = $d =~ /"stop":(true|false)/;
        if (defined $c && length $c && !defined $first) { $first = $ts; }
        if (defined $c && length $c) { push @arr, $ts; $text .= $c; }
        if (defined $stop && $stop eq "true") { $tim = $d; }
      }
      my ($pn, $pms, $dn, $dms) = $tim =~ /"prompt_n":(\d+).*?"prompt_ms":([0-9.]+).*?"predicted_n":(\d+).*?"predicted_ms":([0-9.]+)/s;
      my @gaps = map { $arr[$_] - $arr[$_-1] } 1 .. $#arr; my @s = sort { $a <=> $b } @gaps;
      my $med = @s ? $s[int(@s/2)] : undef; my $max = @s ? $s[-1] : undef;
      printf "{\"chunks\":%d,\"first_visible_s\":%s,\"inter_token_median_ms\":%s,\"inter_token_max_ms\":%s,\"prompt_n\":%s,\"prompt_ms\":%s,\"predicted_n\":%s,\"predicted_ms\":%s,\"text\":\"%s\"}\n",
        scalar(@arr), (defined $first ? sprintf("%.3f", $first - $t0) : "null"), (defined $med ? sprintf("%.1f", $med*1000) : "null"),
        (defined $max ? sprintf("%.1f", $max*1000) : "null"), ($pn // "null"), ($pms // "null"), ($dn // "null"), ($dms // "null"), $text;
    ' "$TAG/$name.r$r.stream" "$ts" > "$TAG/$name.r$r.json"
    say "$name r$r curl rc=$rc: $(cut -c1-260 "$TAG/$name.r$r.json")"
  done
done
# the server is ours (pid recorded above): stop it by pid, then its sampler
RSSMAX=$(awk '/VmHWM/ {print int($2/1024)}' /proc/"$SRV"/status 2>/dev/null)
kill -TERM "$SRV" 2>/dev/null; wait "$SRV" 2>/dev/null; kill "$VS" 2>/dev/null
say "server rss peak (VmHWM) ${RSSMAX:-?} MiB; vram during the run: peak used $(awk '{if ($2+0 > m) m = $2+0} END {print m}' "$TAG/vram.txt") MiB, min free $(awk 'NR==1 || $4+0 < m {m = $4+0} END {print m}' "$TAG/vram.txt") MiB, max temp $(awk '{if ($6+0 > m) m = $6+0} END {print m}' "$TAG/vram.txt") C"
jq -s --arg spec "$SPEC" --arg bin "$BIN" --argjson port "$PORT" --argjson ctx "$CTX" --argjson n "$N" '{kind: "reference_server_rows", spec: $spec, binary: $bin, port: $port, ctx: $ctx, n_predict: $n, rows: .}' "$TAG"/*.r*.json > "$TAG/refserver.json"
cat "$TAG/refserver.json"
cp -r "$TAG" "$ITEM523_WORK/bonsai-native/" 2>/dev/null
say "##### done: $TAG"
