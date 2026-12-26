#!/bin/bash
# item 708: pass 1 standalone (the driver skipped it when its admission was refused beside this
# lane's own host-chain run): B/C 32 + B 2K, then the device tests hold (the pool's device chain
# tests, the as-stored device tests, the real-file seam pin) once prompts-32.json exists.
set -u
W=<lane>
export ROOT_FLOOR=4000 GATE_MIB=30000
M=$(ls -d $W/logs/rows-* | tail -1)
export M BIN=$W/bin/qwen4_e3a_bench GGUF=<cache>/item578-e3a/gguf/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf ITEM578_SWAP_FLOOR_MIB=0
AS=serve::mod""el::asstored_device_tests
bash "$W/lease708-retry.sh" "rows1: B/C 32 + B 2K" -- bash "$W/09a-rows1.sh" 2>&1 | tee -a "$M/summary-pass1.log" | grep --line-buffered -E "^-- |rc=|lease|ADMISSION|NOT RUN|busy|refused"
# the prompt ids for the real-file seam pin, from the bench's own --pin file
python3 - "$M/prompts-32.json" "$W/work/prompt-32.ids" <<'PY'
import json, sys
p = json.load(open(sys.argv[1]))
ids = p["prompts"][0]["ids"]
open(sys.argv[2], "w").write(" ".join(map(str, ids)) + "\n")
print("prompt ids:", len(ids))
PY
bash "$W/06-device-tests.sh" \
  serve::gpu_pool::gpu_pool_tests::vram_pool_q6k_device_chain_and_gather_readback \
  serve::gpu_pool::gpu_pool_tests::vram_pool_chain_timing_per_hit_vs_batched \
  serve::gpu_pool::gpu_pool_tests::vram_pool_zz_static_placement_rows_match_the_resident_home_bit_for_bit \
  serve::gpu_pool::gpu_pool_tests::vram_pool_device_chain_weighted_sum_and_eviction \
  "serve::gpu::qwen4_device_tests::same_prompt_twice_is_bit_identical_on_the_real_checkpoint=--ignored" \
  "serve::gpu_chunk::tests::device_experts_reproduce_the_host_expert_seam_on_the_real_file=--ignored" \
  "$AS::device_parity_on_the_official_file" \
  "$AS::the_as_stored_device_face_is_the_stored_block_chart" 2>&1 | tail -40
