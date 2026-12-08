# The HTTP server on the desktop, 8 December 2026

Our run. No llama.cpp. Code: `peewee/serve-desktop` at `d0d10339` (the example `qwen4_serve` from
`twn-lloyd/qwen4-serve-real` `7fa79c6b`, the speed slice `peewee/vram-pool` `45fdffbc` merged in, a
clean exit). Machine: Ryzen 9 9950X3D, 14.9 GB RAM, RTX 3060 12 GB, NVMe. Model: the 36 GB
UD-Q4_K_XL pair, experts on NVMe with one RAM tier of 50 MiB a layer (26 experts a layer, 2.25 GB
for the model), the GPU pool off.

## What it did

Thirty minutes of requests, one every 30 seconds, 48 tokens each, temperature 0: 60 requests, 60
answered, none failed; the memory watcher never fired. The table of every request is `loop.csv`.

| | |
|---|---|
| load | 6.8 to 7.2 s; 4.60 GiB resident at ready |
| generation | 2.43 to 2.89 tok/s a request, mean 2.65 (39 to 48 tokens in 13.5 to 19.8 s) |
| resident size | 8.16 to 8.37 GiB steady, 8.39 GiB at peak |
| swap of the server | 0 kB throughout |
| device memory | none: the pool is off, so no device context is made |
| tier bill | tier 1 holds 1,040 experts (2.254 GB), 9,200 on disk; the per-layer fetch cache stays at 26 experts of its 50 MiB; 360,712 fetch lines, a warm fetch of 1,966,080 bytes in 0.5 to 16 ms |
| `/health`, `/v1/models` | both answered; the model id is `servefold-q4` |

Three of the answers (the example applies the model's chat template, so each begins with the
model's own thinking text):

| prompt | answer, start |
|---|---|
| What is the capital of France? | `<think>The user is asking a simple factual question: "What is the capital of France?" The answer is Paris. I should give a direct, concise answer. Maybe add a tiny bit of useful context but not overdo it.</think>The` |
| def add(a, b): | `<think>The user has written a Python function definition stub: `def add(a, b):` — they likely want me to complete it. I should provide the implementation and maybe some explanation/examples. Keep it concise but helpful. I'll` |
| Johann Sebastian Bach was born in | `<think>Johann Sebastian Bach was born in Eisenach, a town in Thuringia, Germany — traditionally 31 March 1685 (though the exact date is uncertain; his baptism record survives dated 26 or` |

## One setting that cost a factor of 2.5

The first start set `MALLOC_ARENA_MAX=2` to save memory. The same three prompts then took
1.12 / 1.14 / 1.12 tok/s (42.9 / 42.2 / 43.0 s) at 7.2 to 7.3 GiB steady. With the cap removed:
2.84 / 2.78 / 2.71 tok/s (16.9 / 17.3 / 17.7 s) at 8.0 to 8.1 GiB steady, the texts identical.
The eight threads that fetch and pack a layer's experts from NVMe contend on two arenas. Do not
set that variable for this server.

## The start, as run

Paths on the desktop: the tree `~/peewee/serve` at `d0d10339`, the target directory
`~/peewee/serve-target`, the scripts and logs beside them. `build-run.sh`:

```bash
#!/bin/bash
cd ~/peewee/serve
source ~/.cargo/env
CARGO_BUILD_JOBS=4 nice -n 10 env RUSTFLAGS="-C target-cpu=native" \
  CARGO_TARGET_DIR=/home/liam/peewee/serve-target \
  ~/.cargo/bin/cargo build --release -p peregrine --features gpu --example qwen4_serve > build.log 2>&1
```

`serve-start-noarena.sh` (the configuration left running):

```bash
setsid nohup systemd-run --user --scope -p MemoryMax=10G -p MemorySwapMax=0 --unit=servefold-first -- \
  sudo -n env HOME=/home/liam \
  SERVEFOLD_MOE_TIERS=52428800 SERVEFOLD_MOE_TIER0_BYTES=0 SERVEFOLD_VRAM_POOL=0 \
  VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.json VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json \
  /home/liam/peewee/serve-target/release/examples/qwen4_serve \
  /srv/models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf 0.0.0.0:8090 q4 \
  > /home/liam/peewee/serve/server.log 2>&1 < /dev/null &
```

`mem-watcher.sh` reads `MemAvailable` every 2 s and stops the scope under 2 GiB. A request, from
`request-loop.sh`:

```bash
curl -s -m 150 http://127.0.0.1:8090/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"servefold-q4","messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":48,"temperature":0}'
```

Stop it with `systemctl --user stop servefold-first.scope`, then end the watcher.

## Files

`loop.csv` (one line a request: prompt, wall time, tokens, tok/s, resident and peak size),
`loop-progress.log`, `build.log`, the four scripts, and the first 60 lines of `server.log` and the
first 40 of `tier-bill.log`; the full logs are 121 MB and 40 MB and are not committed.
`watch.log` does not exist: the watcher never fired.
