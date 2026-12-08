# CPU expert matvec: what one expert costs by weight format and by build

One expert (layer 0, expert 0 of 256) of the medium qwen4exp fixture
(`~/factory/peewee-notes/lazytier/medium-qwen4-*.gguf`, hidden 2048, dff 512,
Q4_K gate/up, Q5_K down — 3,145,728 weights, 1,966,080 B at the Q4-chart face)
run through the REAL dispatch (`cpu_matvec_f32_with`): the same face and the
same per-32 int8 activation quantisation the decode uses. Gate-up and down
timed separately; each number is the MINIMUM of 200 runs after 5 warm-ups, one
pinned core (`HASHTRINITY_POOL_WIDTH=1 taskset -c 7`, the calling thread is
the only executor). Weights per format: Q2/Q4 charts via `pack_proj_f32` and
f16 via `f16_row_proj` from the fixture's own rows dequantised with the
crate's dequant; Q4_K passthrough (`q4k_passthrough_raw`) and Q5_K native
(`native_face_proj`) are the FILE'S OWN bytes, no re-quantisation. `Q6_K` and
`Q8_0` are LEFT OUT: the tree has no f32 writer for these ggml block types
(`serve/gguf.rs` and apeiron `format::quant` dequantize, never quantize) and
no file on the box carries such expert slabs — no writer was invented. The
mixed-quant ladder's cold formats therefore cannot be served or measured
today; writing them is a prerequisite for the ladder, not this table.

- Box: AMD Ryzen 7 5700X 8-Core; SIMD flags: ssse3 sse4_1 sse4_2 avx f16c fma
  avx2 bmi1 bmi2 (NO avx-512 — none of the numbers below says anything about
  AVX-512).
- Toolchain: rustc 1.96.0 (ac68faa20 2026-05-25) (no rust-toolchain.toml in
  the tree); example commit `df9513dc` (branch `peewee/kernel-bench`, base
  `peewee/gpu-hc` `07cb7433`), built with
  `CARGO_HOME=~/factory/.cargo-home --offline`, private targets
  `~/.target/kernelbench` (default) and `~/.target/kernelbench-v3`.
- Load at run time: run A 3.30, run B 8.31 (1/5/15 min). The min of 200 runs
  is the statistic; core 7 showed 0.90 (A) / 0.81 (B) idle just before each.
- Checksum tolerance (the tree's own): per row
  `bound = Σ_j |w_j|·s_{b(j)}/2 + slack + 1e-6`, the activation half-step
  bound of `gguf_fetch_slab_raw_packs_a_native_face_that_serves_within_bound`
  (tiers_gguf_tests.rs), which on the native faces uses the exact act-plan
  scales (`s = scale/2^32`) and that test's `(bound+1)·2^-32` finisher slack;
  on the DP4A faces `s` is the dispatch's absmax/127 scale and the error is
  scaled by the block's decoded weight scale `d_b` (`Σ_b 32·|d_b|·s_b/2`)
  plus an f32 accumulation slack `(k/32)·2^-23` of the row magnitude (f16:
  `k·2^-24`). Every row passed its bound in BOTH builds, and the max|diff|
  values are bit-identical across the builds (the portable and AVX2 kernels
  agree bit for bit, as the tree claims).
- Effective GB/s is bytes/ns over an L3-resident working set (the whole bench
  is ~11 MB against 32 MB L3): these are compute floors, not DRAM numbers.

## Run A: default flags (`cargo build --release --example expert_matvec_bench --offline`; the `cfg(target_feature = "avx2")` row kernels compile out)

```
# Tue Dec  8 17:18:14 UTC 2026  load: 3.30, 3.88, 4.03
format             proj face         kernel                                  bytes       ns min   ns/1024w     GB/s    max|diff|  bound@worst
Q2 chart         gateup rowq2        row_dot_portable                       786432    1011852.0     494.07     0.78     1.688e-3     3.286e-2
Q2 chart           down rowq2        row_dot_portable                       393216     503592.0     491.79     0.78     9.238e-4     1.647e-2
Q4 chart         gateup rowq         row_dot_portable                      1310720     801370.0     391.29     1.64     2.147e-3     7.860e-3
Q4 chart           down rowq         row_dot_portable                       655360     412958.0     403.28     1.59     1.189e-3     4.082e-3
f16 row chart    gateup rowh         scalar f16 widen (f16_to_f32 sum)     4194304    2118426.0    1034.39     1.98     2.326e-7     8.868e-4
f16 row chart      down rowh         scalar f16 widen (f16_to_f32 sum)     2097152    1068982.0    1043.93     1.96     2.737e-8     1.161e-4
Q4_K file        gateup rowq         row_dot_portable                      1310720     804677.0     392.91     1.63     2.136e-3     8.025e-3
Q5_K file          down native       row_dot_plan>q8act_q5_k(avx)           720896     269124.0     262.82     2.68     2.550e-3     4.050e-2

format              ns gateup      ns down  ns per expert B per expert  floor 8/layer
Q2 chart            1011852.0     503592.0      1515444.0      1179648      12.124 ms
Q4 chart             801370.0     412958.0      1214328.0      1966080       9.715 ms
f16 row chart       2118426.0    1068982.0      3187408.0      6291456      25.499 ms
Q4_K file            804677.0          0.0       804677.0      1310720 n/a (one dot only)
Q5_K file                 0.0     269124.0       269124.0       720896 n/a (one dot only)
```

(The per-expert cells of the two one-dot rows show the dot alone; the floor is
n/a where a format has only one of the two dots.)

## Run B: `RUSTFLAGS="-C target-cpu=x86-64-v3" cargo build --release --example expert_matvec_bench --offline` (AVX2, FMA, F16C, BMI2)

```
# Tue Dec  8 17:20:42 UTC 2026  load: 8.31, 6.14, 4.87
format             proj face         kernel                                  bytes       ns min   ns/1024w     GB/s    max|diff|  bound@worst
Q2 chart         gateup rowq2        row_dot_q2_avx2                        786432     115631.0      56.46     6.80     1.688e-3     3.286e-2
Q2 chart           down rowq2        row_dot_q2_avx2                        393216      68480.0      66.88     5.74     9.238e-4     1.647e-2
Q4 chart         gateup rowq         row_dot_q4_avx2                       1310720     100793.0      49.22    13.00     2.147e-3     7.860e-3
Q4 chart           down rowq         row_dot_q4_avx2                        655360      63663.0      62.17    10.29     1.189e-3     4.082e-3
f16 row chart    gateup rowh         row_dot_f16_avx2                      4194304      96924.0      47.33    43.27     8.036e-8     8.868e-4
f16 row chart      down rowh         row_dot_f16_avx2                      2097152      45707.0      44.64    45.88     3.596e-8     1.161e-4
Q4_K file        gateup rowq         row_dot_q4_avx2                       1310720     100111.0      48.88    13.09     2.136e-3     8.025e-3
Q5_K file          down native       row_dot_plan>q8act_q5_k(avx)           720896     238455.0     232.87     3.02     2.550e-3     4.050e-2

format              ns gateup      ns down  ns per expert B per expert  floor 8/layer
Q2 chart             115631.0      68480.0       184111.0      1179648       1.473 ms
Q4 chart             100793.0      63663.0       164456.0      1966080       1.316 ms
f16 row chart         96924.0      45707.0       142631.0      6291456       1.141 ms
Q4_K file            100111.0          0.0       100111.0      1310720 n/a (one dot only)
Q5_K file                 0.0     238455.0       238455.0       720896 n/a (one dot only)
```

`row_dot_plan>q8act_q5_k(avx)` names the native family's kernel, which picks
its AVX2 body at RUNTIME (`#[target_feature]` behind an `avx` flag) — so it is
the same AVX2 kernel in BOTH builds on this box; only the rowdot.rs/rowh
kernels change with the flags. The v3 numbers carry NO AVX-512 implication:
the box has no AVX-512.

## What the two tables imply

Per-layer floor, 8 experts a layer, gate-up plus down (the bench's own summary
rows above): default build 9.7 ms (Q4 chart) to 25.5 ms (f16); v3 build 1.32
(Q4 chart), 1.47 (Q2 chart), 1.14 ms (f16); the file's own mixed pair
(Q4_K gate-up + Q5_K down) is 8×(100.1+238.5) µs = 2.71 ms. The measured ~4
ms/layer decode floor is the DESKTOP 9950X3D through the real server
(DRAM-cold experts, attention and routing inside the number) — a different
CPU and a bigger scope; on THIS box's CPU the L3-resident compute floor of
one layer's experts is ~1.3-2.7 ms at v3 and ~8.6 ms mixed in the default
(scalar) build.

Does the cost follow the bytes? NO, in either build. Time per byte spans
3.0-45.9 GB/s across formats at v3 (0.8-2.7 in the scalar build); per BIT,
v3 costs are f16 2.9, Q4 11.1, Q2 20.6, native Q5_K 42.3 ns per 1024 weights
per bit/weight (scalar: 65, 80, 164, 48). Within the DP4A family the ladder
does NOT shrink compute with the bytes: Q2 saves 40% of Q4's bytes and costs
15% MORE time per weight (`row_dot_q2_avx2` unpacks two-bit codes; it is not
lookup-style enough). f16 is the most bytes and the fastest per weight — the
cost follows the inner loop, not the streamed bytes. The outlier is the
native face: the exact-`i128` `q8act_q5_k` kernel costs 3.7× Q4's DP4A per
weight on the SAME down projection (232.9 vs 62.2 ns/1024w at v3) while
serving the file's own 5.5 bpw — the one place where a repacked (DP4A-style)
kernel primitive for the native family would pay, IF its exactness contract
can be traded; that is a kernel question this bench does not answer.
Q6_K/Q8_0 rows need writers first.

## Command lines

```sh
# build A (default)
cd serving/peregrine
CARGO_BUILD_JOBS=4 CARGO_HOME=$HOME/factory/.cargo-home CARGO_TARGET_DIR=$HOME/.target/kernelbench \
  cargo build --release --example expert_matvec_bench --offline
# build B (x86-64-v3)
CARGO_BUILD_JOBS=4 CARGO_HOME=$HOME/factory/.cargo-home CARGO_TARGET_DIR=$HOME/.target/kernelbench-v3 \
  RUSTFLAGS="-C target-cpu=x86-64-v3" cargo build --release --example expert_matvec_bench --offline
# run (either build)
HASHTRINITY_POOL_WIDTH=1 taskset -c 7 nice -n 10 <target>/release/examples/expert_matvec_bench \
  ~/factory/peewee-notes/lazytier/medium-qwen4-00001-of-00002.gguf 200
# lint
CARGO_HOME=$HOME/factory/.cargo-home cargo clippy --example expert_matvec_bench --offline -- -D warnings
```

Raw run logs: `~/factory/peewee-notes/kernelbench/runA-default.log`,
`runB-v3.log` (both builds on the box).
