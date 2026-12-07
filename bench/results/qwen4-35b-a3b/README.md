# Receipts: Qwen4-35B-A3B on peregrine

Our runs. No llama.cpp is anywhere in them. The model is the 36 GB UD-Q4_K_XL pair: two GGUF
files, the second holding the 11.5 GB per-layer embedding table, which is read through the file
and never resident. The state of the work is in [`docs/STATE.md`](../../../docs/STATE.md).

## Build box

8 cores, 71 GB RAM, CPU only, Linux. One run per prompt, 32 generated tokens, under
`/usr/bin/time -v`, with every expert resident:

```sh
cargo run --release -p peregrine --example generate -- \
  /path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf "What is the capital of France?"
```

| file | code | experts |
|---|---|---|
| `box-fourprompts-dequant.log` | `peewee/qwen4-real` at `6bff6eb4`, the serving path repaired | resident, dequantised to f16 |
| `box-fourprompts-native.log` | the native-rows commits of [#34](https://github.com/webfold-ai/omnigenous/pull/34) | resident in their own Q4_K bytes |

Each file holds the boundary rank probe and the four prompts with their text, speed and resident
size. The logs do not name their commit; the description of #34 does.

## Desktop

Ryzen 9 9950X3D, 14.9 GB RAM, RTX 3060 12 GB, NVMe, Linux. Code: `peewee/vram-pool` at
`45fdffbc`. The scripts that made the runs are beside the logs: `desktop/build.sh` (native
flags), `desktop/measure.sh` (the grid), `desktop/collect.sh`. Every run sits inside
`systemd-run --user --scope -p MemoryMax=9G -p MemorySwapMax=0`, with a watcher that kills it
under 2 GiB available.

| arm | RAM tier for experts, per layer | GPU pool | tokens per prompt |
|---|---|---|---|
| `t2-off`, `t2-on` | 50 MiB (about 2 GiB for the model) | off, on | 256 |
| `t4-off`, `t4-on` | 100 MiB (about 4 GiB for the model) | off, on | 256 |
| `long` | 50 MiB | on, route tally on | 1024 |

Files per arm and prompt `i` (0 to 3): `<arm>.out.<i>.log` (text, speed, the tier bill),
`<arm>.err.<i>.log` (pool report, fetch lines), `<arm>.rss.<i>.log` (peak resident),
`<arm>.gpu.<i>.log` (device memory samples), `<arm>.watch.<i>.log` (the watcher). The route
tallies are `tally-<arm>-<i>.txt`; `desktop/SUMMARY.md` is the table of the arms and the oracle
coverage of the long run's tally.
