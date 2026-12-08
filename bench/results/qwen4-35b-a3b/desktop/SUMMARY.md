# Desktop grid, 8 December 2026: Qwen4-35B-A3B with the experts on NVMe

Our run. No llama.cpp. Code: `peewee/vram-pool` at `45fdffbc`, built by `build.sh` with native
flags; the grid is `measure.sh`; `measure.log` is its log. Machine: Ryzen 9 9950X3D (16 cores,
32 threads), 14.9 GB RAM, RTX 3060 12 GB, NVMe. Model: the 36 GB UD-Q4_K_XL pair. Every run sat
inside `systemd-run --user --scope -p MemoryMax=9G -p MemorySwapMax=0` with a watcher killing it
under 2 GiB available; swap stayed near 380 MiB and available memory never went under 13.5 GiB.
17 runs, all exit 0; the exit-time crash of the earlier binary did not occur.

## Arms

256 tokens a prompt, four prompts an arm, except the long run (1024 tokens, one prompt).

| arm | RAM tier for experts, per layer | GPU pool | tok/s, per prompt | expert reads from NVMe a second | pool hits | device memory at peak |
|---|---|---|---|---:|---:|---|
| `t2-off` | 50 MiB (about 2 GiB) | off | 2.8 / 2.7 / 2.9 / 2.6 | about 795 | none | 1 MiB |
| `t2-on` | 50 MiB | on | 1.6 / 1.6 / 1.6 / 1.5 | about 289 | 36.9 % | 7.2 to 7.9 GiB |
| `t4-off` | 100 MiB (about 4 GiB) | off | 2.7 / 1.8 / 2.3 / 2.6 | about 660 | none | 1 MiB |
| `t4-on` | 100 MiB | on | 1.5 / 1.5 / 1.5 / 1.6 | about 241 | about 37 % | 7.2 to 8.0 GiB |
| `long` | 50 MiB | on, route tally on | 1.7 | about 288 | 39.1 % at the end | 9.3 GiB |

Peak resident size per run is in `<arm>.rss.<i>.log` (5.2 GiB for `t2-off`, up to 10.5 GiB for
`t4-on`).

## What the grid says

- **Eight parallel reads are the gain of this slice.** The same machine gave 1.9 to 2.4 tok/s and
  about 540 expert reads a second with serial reads; `t2-off` holds about 800 reads a second, about
  1.6 GB/s from NVMe.
- **The GPU pool, as it stands, loses.** With it on, generation falls to 1.5 to 1.6 tok/s. Two
  measured reasons: about 63 % of the misses are refused for the device with the line "native type
  14 has no exact per-32 GPU chart (Q6_K's scales run per 16): stays CPU" (the Q6_K down
  projection; about 50,000 such lines a run, counted in `err-heads/counts.txt`), and every hit
  pays a submit-and-readback chain of about 2 to 3 ms against about 1 ms for a page-cache-warm
  read from NVMe. The pool filled 3,102 experts in 7.7 GiB with no eviction and never reached its
  8 GiB budget: the refusals cap it.
- **The text differs between pool off and pool on.** Pooled hits run their gemvs on the device in
  another floating-point order, and greedy decode amplifies near-ties. The CPU path is pinned
  bit-identical by the library's fixtures.
- **What a static placement could reach**, from the long run's route tally (329,920 routed uses
  over 40 layers by 256 experts), the share of uses covered by the best experts of each layer:
  26 a layer cover 54.99 %, 64 cover 82.49 %, 128 cover 97.30 %, 256 cover all. A profiled top
  64 a layer is 2,560 experts, about 5.5 GiB: about twice the adaptive pool's 39 % for fewer
  bytes.

## Files

Per arm and prompt `i` (0 to 3): `<arm>.out.<i>.log` (text, speed, the tier bill),
`<arm>.rss.<i>.log`, `<arm>.gpu.<i>.log`, `<arm>.watch.<i>.log`, `tally-<arm>-<i>.txt` (the route
tally). The full `.err` logs are 206 MB of fetch lines and are not committed;
`err-heads/<arm>.err.<i>.head.log` holds the first 40 lines of each and `err-heads/counts.txt`
the line and refusal counts of each.
