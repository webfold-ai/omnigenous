#!/bin/bash
# item 708 lane: the device tests ONE PROCESS EACH, inside ONE lease hold (the item lease is one
# hold per pass with a 1,800 s lease-free window after it). The full serial lib suite dies with
# the teardown SIGSEGV at serve::gpu_chunk::tests::a_second_width_in_one_context on main too (the
# item 710 merge gate's suite.out), so the device tests are run alone, as that gate ran them.
# Usage: 06-device-tests.sh [test ...]   (default: the gpu_chunk pins, the ignored 708 batch pin,
#                                         the pool's eviction pin, the as-stored device tests)
set -u
W=<lane>
cd "$W/omnigenous" || exit 66
export PEREGRINE_GGUF_FIXTURES=<fixtures>
T=<shm>/target/debug/deps
BIN=$(ls -t $T/peregrine-* 2>/dev/null | grep -v '\.d$' | head -1)
[ -n "$BIN" ] || { echo "no test binary: run 05-tests.sh first"; exit 65; }
HEAD=$(git rev-parse --short HEAD)
M=$W/logs/device-$(date -u +%Y%m%dT%H%M%SZ); mkdir -p "$M"
AS=serve::mod""el::asstored_device_tests
if [ $# = 0 ]; then
  set -- \
    serve::gpu_chunk::tests::chunked_device_prefill_pins_the_sequential_greedy_tokens \
    serve::gpu_chunk::tests::the_dial_sizes_auto_for_the_device_chain \
    serve::gpu_chunk::tests::one_token_chunk_vs_sequential_per_layer \
    serve::gpu_chunk::tests::partial_chunks_pin_the_sequential_greedy_tokens \
    serve::gpu_chunk::tests::every_width_pins_the_sequential_greedy_tokens \
    serve::gpu_chunk::tests::a_second_width_in_one_context \
    serve::gpu_chunk::tests::forty_tokens_at_six \
    "serve::gpu_chunk::tests::batched_device_experts_pin_the_host_fold=--ignored" \
    "$AS" \
    "serve::gpu::qwen4_device_tests::same_prompt_twice_is_bit_identical_on_the_real_checkpoint=--ignored"
fi
echo "== $(date -u +%FT%TZ) device tests one process each at $HEAD; bin $(sha256sum "$BIN" | cut -c1-16); root $(df -Pm / | awk 'NR==2{print $4}') MB; shm $(df -Pm /dev/shm | awk 'NR==2{print $4}') MB"
cat > "$M/run.sh" <<EOF
#!/bin/bash
set -u
cd "$W/omnigenous"
export PEREGRINE_GGUF_FIXTURES=<fixtures> SERVEFOLD_VRAM_POOL_REPORT=0
pass=0; fail=0
while [ \$# -gt 0 ]; do
  spec=\$1; shift
  name=\${spec%%=*}; flag=\${spec#*=}; [ "\$flag" = "\$spec" ] && flag=
  log="$M/\$(echo "\$name" | tr ':' '_').log"
  echo "-- \$(date -u +%FT%TZ) \$name \$flag"
  timeout 600 $BIN "\$name" --exact \$flag --test-threads=1 --nocapture > "\$log" 2>&1; rc=\$?
  echo "   rc=\$rc \$(grep -E '^test result' "\$log" | head -1)"
  [ \$rc = 0 ] && pass=\$((pass+1)) || fail=\$((fail+1))
done
echo "== device tests: \$pass passed, \$fail failed (process exit codes)"
exit 0
EOF
chmod +x "$M/run.sh"
bash "$W/lease708-retry.sh" "device tests $HEAD" -- bash "$M/run.sh" "$@" 2>&1 | tee "$M/summary.log" | grep --line-buffered -E "^-- |rc=|passed|lease|ADMISSION|NOT RUN"
for f in "$M"/*.log; do
  [ "$(basename "$f")" = summary.log ] && continue
  grep -E "^test |test result|\[chunk-pin\]|\[vram-pool\] (refused|device|layer)|panicked|SIGSEGV|Segmentation" "$f" | head -8 | cut -c1-200 | sed "s#^#$(basename "$f" .log | cut -c1-60): #"
done
echo "logs: $M"
