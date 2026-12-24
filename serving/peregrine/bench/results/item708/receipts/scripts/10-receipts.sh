#!/bin/bash
# item 708 lane: assemble the receipts directory in the clone from the lane's logs (the rows, the
# device tests, the gate), generate the rows tables from the rows, and leave the tree ready for the
# README commit. Run after every row pass landed.
set -u
W=<lane>
R=$W/omnigenous/serving/peregrine/bench/results/item708/receipts
rm -rf "$R"; mkdir -p "$R/rows-3060" "$R/rows-3090ti" "$R/gate" "$R/scripts"
M=$(ls -d $W/logs/rows-* | tail -1)
# the rows: jsonl, vram samplers, summaries, the prompt pin files
for f in "$M"/*.rows.jsonl "$M"/*.vram "$M"/summary*.log "$M"/host-rows.out "$M"/prompts-*.json; do
  [ -f "$f" ] && cp "$f" "$R/rows-3060/"
done
# the bench stderr without the per-expert tier fetch lines (thousands; the pool and chunk lines stay)
for f in "$M"/*.rows.err; do
  [ -f "$f" ] && grep -vE "^\[moe-tiers\] layer [0-9]+ expert [0-9]+: fetched" "$f" > "$R/rows-3060/$(basename "$f")"
done
# the desktop rows, when they have been brought home
if [ -d "$W/rows-3090ti" ]; then cp "$W"/rows-3090ti/* "$R/rows-3090ti/" 2>/dev/null; fi
# the device tests (one directory per run) and the serial suite log
for d in $W/logs/device-*; do [ -d "$d" ] && cp -r "$d" "$R/gate/"; done
cp "$W/logs/test-serve__gpu_chunk__tests.log" "$R/gate/serial-lib-suite.log" 2>/dev/null
cp "$W/logs/build-tests.log" "$R/gate/build-lib-tests.log" 2>/dev/null
cp "$W/logs/check.log" "$R/gate/cargo-check.log" 2>/dev/null
cp "$W/logs/build-release-bench.log" "$R/gate/build-release-bench.log" 2>/dev/null
cp "$W/logs/clippy-lib.log" "$R/gate/clippy-lib.log" 2>/dev/null
cp "$W/logs/clippy-examples.log" "$R/gate/clippy-examples.log" 2>/dev/null
cp "$W/logs/fmt-touched.txt" "$R/gate/rustfmt-touched.txt" 2>/dev/null
cp "$W/logs/fmt-bench.txt" "$R/gate/rustfmt-bench.txt" 2>/dev/null
sha256sum "$W/bin/qwen4_e3a_bench" > "$R/gate/bench-binary.sha256" 2>/dev/null
# the scripts that produced the rows
cp "$W"/*.sh "$R/scripts/" 2>/dev/null
cp "$W"/seam_compare.py "$W"/check_readme_numbers.py "$R/" 2>/dev/null
# the item 710 reference rows this README quotes, and the file's expert types by family
cp -r "$W"/ref710 "$R/item710-merge-gate" 2>/dev/null
# the tables
( cd "$R/rows-3060" && python3 "$R/seam_compare.py" . > "$R/rows-table-3060.md" 2>&1 ) || true
( cd "$R/rows-3090ti" && [ -f B-32.rows.jsonl ] && python3 "$R/seam_compare.py" . > "$R/rows-table-3090ti.md" 2>&1 ) || true
( cd "$R" && python3 check_readme_numbers.py > check-output.txt 2>&1; echo "check rc=$?" )
head -3 "$R/check-output.txt"
du -sm "$R"
