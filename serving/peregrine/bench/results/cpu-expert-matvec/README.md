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

## After: the native rows serve through apeiron's `row_dot_fast` (`SERVEFOLD_ROWS`, branch `peewee/fast-rows-wire`)

The apeiron pin moved `c4632984` → `23b133b5e19c0744d3e95f31c567f2d87e9d0ccd` (apeiron
`peewee/fast-rows`, PR #58 — the fastrows row kernels), and the dispatch reads
`SERVEFOLD_ROWS` once per call: `fast` — the default on a build with AVX2 — serves
`row_dot_fast`'s f32 directly, and any family it refuses falls back to today's exact path;
`exact` is the pre-pin path unchanged. Without AVX2 compiled in, the exact path serves
whatever the variable says and the memory report names it. One shared `native_row_dot` serves
BOTH rown arms (`cpu_matvec_f32_with` and the rows subset `cpu_matvec_f32_rows_with`), so the
sequential route, the subset route and this bench cannot drift apart. The new bound test
(`servefold_rows_fast_stays_inside_the_fetch_bound_and_exact_is_todays`, tiers_gguf_tests.rs,
runs under the 25-test `cargo test --lib tiers` lane) pins Q5_K AND Q6_K: `fast` within the
fetch half-step bound of the dequantized f64 reference, `|fast − exact|` within the same
bound, and `exact` bit-identical (`to_bits`) to the old `row_dot_plan` → `native_dot_to_f32`
call.

Both runs below are the SAME v3 binary as Run B (`RUSTFLAGS="-C target-cpu=x86-64-v3"`,
private target `~/.target/rowswire`), one pinned core, 200 runs after 5 warm-ups; only
`SERVEFOLD_ROWS` differs. Load was heavier than Run B's (14.48 / 13.80 vs 8.31), so the
unchanged rows wobble a few percent — the native row does not.

## Run B′: v3 build, `SERVEFOLD_ROWS=exact` (today's path, unchanged)

```
# Tue Dec  8 21:02:06 UTC 2026  load: 14.48 11.99 10.09
format             proj face         kernel                                  bytes       ns min   ns/1024w     GB/s    max|diff|  bound@worst
Q2 chart         gateup rowq2        row_dot_q2_avx2                        786432     125459.0      61.26     6.27     1.688e-3     3.286e-2
Q2 chart           down rowq2        row_dot_q2_avx2                        393216      74742.0      72.99     5.26     9.238e-4     1.647e-2
Q4 chart         gateup rowq         row_dot_q4_avx2                       1310720     107024.0      52.26    12.25     2.147e-3     7.860e-3
Q4 chart           down rowq         row_dot_q4_avx2                        655360      68300.0      66.70     9.60     1.189e-3     4.082e-3
f16 row chart    gateup rowh         row_dot_f16_avx2                      4194304     106573.0      52.04    39.36     8.036e-8     8.868e-4
f16 row chart      down rowh         row_dot_f16_avx2                      2097152      47530.0      46.42    44.12     3.596e-8     1.161e-4
Q4_K file        gateup rowq         row_dot_q4_avx2                       1310720     104740.0      51.14    12.51     2.136e-3     8.025e-3
Q5_K file          down native       row_dot_plan>q8act_q5_k(avx)           720896     252681.0     246.76     2.85     2.550e-3     4.050e-2

format              ns gateup      ns down  ns per expert B per expert  floor 8/layer
Q2 chart             125459.0      74742.0       200201.0      1179648       1.602 ms
Q4 chart             107024.0      68300.0       175324.0      1966080       1.403 ms
f16 row chart        106573.0      47530.0       154103.0      6291456       1.233 ms
Q4_K file            104740.0          0.0       104740.0      1310720 n/a (one dot only)
Q5_K file                 0.0     252681.0       252681.0       720896 n/a (one dot only)
```

## Run B″: v3 build, `SERVEFOLD_ROWS=fast`

```
# Tue Dec  8 21:02:12 UTC 2026  load: 13.80 11.89 10.07
format             proj face         kernel                                  bytes       ns min   ns/1024w     GB/s    max|diff|  bound@worst
Q2 chart         gateup rowq2        row_dot_q2_avx2                        786432     119899.0      58.54     6.56     1.688e-3     3.286e-2
Q2 chart           down rowq2        row_dot_q2_avx2                        393216      72879.0      71.17     5.40     9.238e-4     1.647e-2
Q4 chart         gateup rowq         row_dot_q4_avx2                       1310720     107035.0      52.26    12.25     2.147e-3     7.860e-3
Q4 chart           down rowq         row_dot_q4_avx2                        655360      67809.0      66.22     9.66     1.189e-3     4.082e-3
f16 row chart    gateup rowh         row_dot_f16_avx2                      4194304     105721.0      51.62    39.67     8.036e-8     8.868e-4
f16 row chart      down rowh         row_dot_f16_avx2                      2097152      45206.0      44.15    46.39     3.596e-8     1.161e-4
Q4_K file        gateup rowq         row_dot_q4_avx2                       1310720     104579.0      51.06    12.53     2.136e-3     8.025e-3
Q5_K file          down native       row_dot_fast>q5_k(avx2)                720896      87798.0      85.74     8.21     2.550e-3     4.050e-2

format              ns gateup      ns down  ns per expert B per expert  floor 8/layer
Q2 chart             119899.0      72879.0       192778.0      1179648       1.542 ms
Q4 chart             107035.0      67809.0       174844.0      1966080       1.399 ms
f16 row chart        105721.0      45206.0       150927.0      6291456       1.207 ms
Q4_K file            104579.0          0.0       104579.0      1310720 n/a (one dot only)
Q5_K file                 0.0      87798.0        87798.0       720896 n/a (one dot only)
```

THE HEADLINE ROW: the file's own Q5_K down falls 232.87 → **85.74 ns/1024 weights**
(238455 → 87798 ns min, 2.71× on the same down projection), its kernel column naming
`row_dot_fast>q5_k(avx2)` where `SERVEFOLD_ROWS=exact` names `row_dot_plan>q8act_q5_k(avx)`.
The checksum is untouched: `max|diff| 2.550e-3` against `bound 4.050e-2` in BOTH runs — the
fast twin lands inside the same fetch bound, and the new test pins that (plus exact's bit
identity) for Q5_K and Q6_K. It does not reach FastRows' microbench 50.0 ns/1024w: that
number drives ONE cache-hot 2048-wide row through the bare kernel 1000×; this bench's
number carries the dispatch's own per-call activation plan and the 512-row sweep of the real
matvec. The Q2/Q4/f16/Q4_K rows are byte-identical code paths — their deltas are load noise.

Per-layer floor, 8 experts, gate/up at the file's Q4_K passthrough + down at the native rate:
`SERVEFOLD_ROWS=exact` 8×(104.7+252.7) µs = 2.859 ms — `SERVEFOLD_ROWS=fast`
8×(104.6+87.8) µs = **1.539 ms** (the before-tree's mixed pair was 2.709 ms). The file's own
mixed pair now sits between the Q4 chart (1.399 ms) and f16 (1.207 ms) per-layer floors
instead of at twice the Q4 chart.

## Command lines (the after runs)

```sh
# build (x86-64-v3, the same flags as Run B)
cd serving/peregrine
CARGO_BUILD_JOBS=4 CARGO_TARGET_DIR=$HOME/.target/rowswire RUSTFLAGS="-C target-cpu=x86-64-v3" \
  cargo build --release --offline --example expert_matvec_bench
# run twice, only the dial differs (min of 200 after 5 warm-ups, one pinned core)
HASHTRINITY_POOL_WIDTH=1 SERVEFOLD_ROWS=exact taskset -c 7 nice -n 10 \
  ~/.target/rowswire/release/examples/expert_matvec_bench \
  ~/factory/peewee-notes/lazytier/medium-qwen4-00001-of-00002.gguf 200
HASHTRINITY_POOL_WIDTH=1 SERVEFOLD_ROWS=fast  taskset -c 7 nice -n 10 \
  ~/.target/rowswire/release/examples/expert_matvec_bench \
  ~/factory/peewee-notes/lazytier/medium-qwen4-00001-of-00002.gguf 200
# tiers lane (25 tests incl. the new bound test), same v3 flags
CARGO_BUILD_JOBS=4 CARGO_TARGET_DIR=$HOME/.target/rowswire RUSTFLAGS="-C target-cpu=x86-64-v3" \
  cargo test --offline --lib tiers
# lints
CARGO_TARGET_DIR=$HOME/.target/rowswire RUSTFLAGS="-C target-cpu=x86-64-v3" \
  cargo clippy --lib --offline -- -D warnings          # rc 0
CARGO_TARGET_DIR=$HOME/.target/rowswire cargo clippy --example expert_matvec_bench \
  --offline -- -D warnings                             # rc 0
```

The memory report's own receipt line, on a real load of the same file through `qwen4_serve`
(`SERVEFOLD_MEM=1 SERVEFOLD_ROWS=fast`): the v3 build prints

```
  native rows      Q5_K rows served fast (apeiron row_dot_fast, avx2)
```

and a default-flags build of the same run prints the honest no-AVX2 case,

```
  native rows      Q5_K rows served exact (SERVEFOLD_ROWS=fast, no AVX2 compiled in)
```

so a receipt can never mistake the format that served.

Ran against apeiron `23b133b5e19c0744d3e95f31c567f2d87e9d0ccd` (`peewee/fast-rows`, PR #58).
