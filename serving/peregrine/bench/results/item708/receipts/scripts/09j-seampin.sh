#!/bin/bash
# item 708: rebuild the lib test binary at the head, then the real-file seam pin alone under the
# lease (the per-row chain off for both its runs, the gate asserted armed after the device run),
# beside the fixture batch pin.
set -u
W=<lane>
export ROOT_FLOOR=4000 GATE_MIB=30000
export PEREGRINE_REAL_QWEN4_GGUF=<cache>/item578-e3a/gguf/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
export PEREGRINE_REAL_PROMPT_FILE=$W/work/prompt-32.ids PEREGRINE_REAL_QWEN4_TMAX=4096
cd "$W/omnigenous" || exit 66
export PEREGRINE_GGUF_FIXTURES=<fixtures>
export GIT_CONFIG_GLOBAL=/dev/null CARGO_NET_GIT_FETCH_WITH_CLI=true RUSTFLAGS="-C target-cpu=haswell" CARGO_INCREMENTAL=0
export CARGO_TARGET_DIR=<shm>/target
echo "== $(date -u +%FT%TZ) rebuild lib tests at $(git rev-parse --short HEAD)"
nice -n 10 cargo test -p peregrine --features gpu --lib --no-run -j 4 > "$W/logs/build-tests.log" 2>&1; echo "build rc=$?"; git checkout -- Cargo.lock 2>/dev/null
cd "$W"
bash "$W/06-device-tests.sh" \
  "serve::gpu_chunk::tests::device_experts_reproduce_the_host_expert_seam_on_the_real_file=--ignored" \
  "serve::gpu_chunk::tests::batched_device_experts_pin_the_host_fold=--ignored" 2>&1 | tail -14
