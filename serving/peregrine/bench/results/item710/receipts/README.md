# Item 710 receipts - the chain onto apeiron v0.5.0

Operately `orca-item-710-the-chain-GqJueXbebLvAZeNCBHbuYU` (Orca item 710).
Follow-up branch `yokoszn/item710-tag-gate`. PR 112 was merged by the owner by hand (merge commit
`6968a4ddbe119ea69586850797aba946cd19e983`, merged 2026-12-21T08:16:15Z, zero reviews) [receipt:
`rows/pr112-merge.json`]; the owner ruling is that the merge stands as the review and the gate runs
post-merge at the merge result, fixes forward. This branch is NOT the PR 113 slot.

**Every number in this README is read from a committed receipt file under this directory, and
`check_readme_numbers.py` (committed, its run in `check-output.txt`) finds each one there.** Fix
round 1 (the round-2 review's G2) rewrote the file on that rule: rows whose numbers had no committed
receipt are marked NOT RUN below, and the second serving-build pass's rows and stderr - the pass the
UD row's text described - are committed as their own files (`rows/ud-device-rows-pass2.*`).

## The merge result, and this branch

A clean checkout of main `9252200b` (the merge result plus two documentation commits) does not
compile the serving lib with the `gpu` feature: **4 errors** [receipt:
`gate/merge-result-cargo-check.log`, a `cargo check --features gpu --lib` at that commit] -
`qkv_rope_batch_bytes` takes 12 arguments but 11 were supplied, `attn_prefill_tiled_bytes` takes 11
but 10 were, and two non-exhaustive `Carrier` matches (the tag has 18 variants; `Q5K`, `IQ2_XXS`,
`IQ2_XS`, `IQ2_S`, `IQ1_S`, `IQ3_XXS`, `IQ3_S`, `IQ1_M` were not covered). This branch fixes exactly
those four: the two `subgroup` arguments (now the named constant `PREFILL_SUBGROUP`, value 1) and
the eight carrier arms in both matches. Every count below is at this branch's head, which is main
plus that fix.

## The pin

| what | value |
|---|---|
| tag | `v0.5.0`, tag object `fd7b8d6d2fcee5fa336989c5570e5606369f5c67`, deref `5d25d4a80f22a7bba73f602add258a0f2e3a908b` |
| `apeiron` | `git+https://github.com/webfold-ai/apeiron?tag=v0.5.0#5d25d4a8` (was `?tag=v0.4.2#f7ae7ead`) |
| `nous` | `0.1.0` from the same tag source, `default-features = false, features = ["engine"]` |
| feature | `gpu = ["nous/gpu"]` (was `apeiron/gpu`) |

`nous` has no release target of its own - `.caretaker/release-targets.toml` lists only
`apeiron-derive` and `apeiron` - so it is consumed through the apeiron workspace by the apeiron tag.
The lock diff names the tag.

## The derived as-stored list at the tag (split: the basis, the peregrine chain)

`refused_as_stored_is_derived_from_the_basis` probes every as-stored serving entry
(`row_dot_native`, `row_dot_fast`) of the tag's `chart_native` face. Measured:

| type | row_dot_native | row_dot_fast | basis serves |
|---|---|---|---|
| Q2_K | no | yes | yes |
| Q3_K | no | no | no |
| Q4_K | yes | no | yes |
| Q5_K | yes | yes | yes |
| Q6_K | yes | yes | yes |
| Q8_0 | yes | yes | yes |
| IQ2_XXS | no | no | no |
| IQ2_XS | no | no | no |
| IQ3_XXS | no | no | no |
| IQ1_S | no | no | no |
| IQ4_NL | no | no | no |
| IQ3_S | no | no | no |
| IQ2_S | no | no | no |
| IQ4_XS | no | no | no |
| IQ1_M | no | no | no |

`BASIS_AS_STORED` = {Q2_K, Q4_K, Q5_K, Q6_K, Q8_0}; `REFUSED_AS_STORED` = the other ten; the two
partition the fifteen packed types. The UD-Q4_K_M splits carry only Q4_K/Q5_K/Q6_K/Q8_0 and the
GSQ-RCO shard is read at the row below - the table is recorded as measured.

**Correction after the first row pass (the derivation fix).** The table above read only
`chart_native`. The test now probes four entries by type id - the CPU chart's `row_dot_native` and
`row_dot_fast`, the DP4A table (`Carrier::lattice_of_ggml_type`) and the IQ4 carrier
(`lattice_rows`) - and a type served by any of them is served. Measured at the tag: **`Q3_K` alone
is refused**; the chart serves `Q2_K`/`Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`, and the DP4A table and the IQ4
carrier serve `IQ4_XS`/`IQ4_NL`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ1_S`/`IQ3_XXS`/`IQ3_S`/`IQ1_M`.
`BASIS_AS_STORED` is the 14, `REFUSED_AS_STORED` is {`Q3_K`}.

**Second correction, after the serving-build pass (this head).** "Served" there is the BASIS's
verdict - the device chain's lattice carriers. The HOST loader (`load_model_qwen4exp_gguf`) serves
natively only what `chain_native_able` names - `Q5_K`/`Q6_K`/`Q8_0` - and every other expert type
takes the role-chart path, which dequantizes; in a serving build the dequantizer refuses the IQ
family by name (`gguf.rs`, `refused_at_dequantizer`, `#[cfg(not(any(test, feature = "oracle")))]`).
In the TEST build the oracle decoder exists, so a test loads such a file by dequantizing its IQ
experts into the chart. That was the UD-Q4_K_M row at `53ea093d`; at this head the host expert loop
serves the two IQ4 types as stored through the carrier (the section below) and the row is the
serving-build load. The derivation test's
"BASIS_AS_STORED is the 14" stands as a statement about the basis; it is not a statement that the
host loader serves the nine IQ types as stored.

**The Q8_0 and Q5_K grouping.** In the tag's device chain a `Q8_0` tensor is served only as stored,
in the `Q8` chart (`nous/src/gpu/decode/upload.rs:150`), and the as-stored `Q5_K` branch of
`pack_group` consults its own header (`nous/src/gpu/decode/state.rs:218`); `pack_group` refuses a
mixed group by name, so the lossy Q8_0 re-chart the item 727 audit found is never taken.

## basis_identity at the tag (split: the chain's builders, the vendored fork) - NOT RUN at this head

NOT RUN: no committed receipt. The per-builder SPIR-V byte-length table the first lane measured at
the tag (the shared names and the `APEIRON_FORK_FORMS=1` forms) was recorded only in that lane's
review logs, which are not in this repository, so the numbers are withdrawn here rather than
restated without a receipt. The method stands - the chain's builders beside the vendored fork's on
fixed synthetic shapes, byte lengths compared - and a run at this head with its log under `rows/` is
what would restore the table.

## The loader fix: the split KVs are advisory (Orca item 710, this branch)

`Gguf::open` decided a split set by the filename suffix and refused a missing sibling outright, so
the GSQ-RCO IQ2_S file (named as part one of two) could not load, and the detection arms that
route by `Gguf::open(path).is_ok()` misread it. Now:

- a named sibling that is not on disk is recorded in `Gguf::missing_splits` and the load goes on
  with the parts that exist; a sibling on disk that does not parse is still a hard error naming it;
  a path the naming pattern cannot read names no sibling and is not an error; a tensor named in two
  parts is a corrupt set, refused by name (fix round 1);
- the load succeeds if and only if every tensor the architecture needs is in the loaded parts:
  `Gguf::require_tensors` refuses by name, listing the absent tensors and the missing path, and
  every lazy `no tensor` refusal carries the missing paths too;
- the qwen4exp loader runs the check before any tensor byte is read, over its own read sites
  family for family (the hc mixers, the recurrent or the attention family per layer, the indexer,
  the PLE module and its table, the router and the experts, the shared expert, the head; the lm
  head only when present - the forward ties to the embedding otherwise); the nextn/MTP block is
  never listed.

**Fix round 1 - the presence gates when a part is missing.** The round-2 review named the hole:
with every part loaded a presence gate (the indexer behind `indexer.q_proj`, the PLE module behind
`ple_key`, the shared expert behind `ffn_gate_shexp`, the lm head behind `output.weight`) IS the
file's own word, but with a declared part missing the marker may be in that part, and its absence
then dropped the whole family silently - the PLE block skipped, the head tied, the shared expert
gone: a wrong model, not a refusal. The rule is now `qwen4exp_split_preflight` (kept apart from the
loader so it is testable on a synthetic GGUF alone):

- the split metadata is accounted first (`Gguf::split_account`): with a part missing, a header that
  names no `split.tensors.count` refuses, and parts holding more tensors than it names refuse;
- with a part missing, every presence-gated family is required by the HEADER'S OWN DECLARATION
  instead of its marker - the PLE module on every layer `ple.layers` names and its table, the
  indexer on every attention layer when `attention.indexer.head_count` is above zero, the shared
  expert unless `expert_shared_feed_forward_length` declares none, the lm head unless
  `tie_word_embeddings` declares it tied - and an undeclared family's absent marker is itself
  required, so its absence refuses by name with the missing path;
- a deficit - tensors the metadata names that are in no loaded part - is admitted only once every
  tensor the loader reads is present, which leaves the skip list (`SPLIT_SKIP_LIST_INFIX =
  ".nextn."`, the nextn/MTP block the loader never reads, BY NAME) as the only family that can be
  absent; the admission is printed with its count.

Tests on synthetic GGUFs (header-only writes, no fixture) [synthetic]: a file named with the
`-00001-of-00002` suffix carrying two-part metadata but a complete tensor set opens and passes the
needed set under the missing part; the same with one needed tensor absent refuses by name with the
missing path, and a lazy read of it refuses the same way; a present but corrupt sibling is still an
error - **3 passed / 0 failed** at `53ea093d` [receipt: `rows/newtests.log`]. Fix round 1, at the
fix head: part two holding the PLE table refuses by name (`per_layer_token_embd.weight` and the
missing path); part two holding the PLE module's marker refuses by name (`blk.1.ple_key.weight`,
`blk.1.ple_conv1d.weight`, the table); part two holding only a nextn tensor loads (the deficit of
one admitted under the skip list); the skip list names the GSQ shard's six and the toy fixture's
three nextn tensors and no trunk, head or PLE tensor; a missing part with no tensor count refuses;
a tensor in two parts refuses by name - **6 passed / 0 failed** [receipt: `gate/<test name>.log`].
The IQ2_S shard re-read on the release bench at the fix head (the bench `a60e448b4cfd7e6a`, built
at `fec4b56a`) refuses by name: `1 needed tensor(s) in no loaded part: per_layer_token_embd.weight
— the split set names a part that is not on disk: …-00002-of-00002.gguf` [receipt:
`rows/gsq-rco-refusal-r1.log`].

## The item 720 builders' subgroup width: explicit, never a default (Orca item 710)

`qkv_rope_batch_bytes` and `attn_prefill_tiled_bytes` take the device's subgroup width as their
last argument, and it selects the reduction form: `1` is the portable form (the row's shared tree
for the absmax, the non-online attention walk), exact on every device at some cost; the device's
own width (32 on the 3060) selects the `subgroupMax` forms, exact only where the width is the
device's. The chain built for the literal `1` at both call sites; at `53ea093d` the value is the
named constant `PREFILL_SUBGROUP` (`serving/peregrine/src/serve/gpu.rs`) with its reason, and the
two call sites name it. It is not `attn_tile_shape`'s `kp` (the K-slab dim-chunk count, also 1), a
different parameter. The pin that catches a wrong value is the row below.

## The IQ4 carriers in a serving build (Orca item 710, this branch)

The coordinator's decision on the correction above, under the owner law - the stored block is the
carrier and there is no dequantizing step on the serving path: in a serving build the two IQ4
types, `IQ4_XS` and `IQ4_NL`, are served by the nous iq4 carrier's row dot [receipt:
`gate/an_iq4_row_through_the_loop_is_the_carrier_row_dot.log`] (`nous/src/engine/iq4_carrier.rs`
at the tag: `Q8Activation::quantize` over the Q32.32 activation, `iq4_rows` folding every stored
block against the int8 chart, exactly, in Q32.32) AS STORED - never by the test-build oracle decoder
and never by an f32 expansion. Wired (`471783d3`, `cb96fc0e`, `e03fef67`):

- `chain_native_able` - the ONE function the dense pack, the expert loop and the tier fetch share -
  names `IQ4_XS` and `IQ4_NL` beside `Q5_K`/`Q6_K`/`Q8_0`, and `iq4_carrier_type` names the two
  the carrier serves; `native_face_proj` packs their blocks VERBATIM into `Proj::rown` as it does
  the K-quants';
- the native face's activation plan is an enum - the chart families' `ActPlan`, or the carrier's
  `Q8Activation` built from the same Q32.32 vector under the same pre-shift - so BOTH matvec routes
  (the sequential matvec and the rows subset) fold an IQ4 row through
  `nous::engine::iq4_carrier::iq4_rows` and finish with the one division to f32. The derivation
  test still holds `chain_native_able` inside the basis (the two are `iq4_carrier`-served there).

Tests [synthetic]: **`an_iq4_row_through_the_loop_is_the_carrier_row_dot`** - an IQ4_XS weights row (four IQ4_XS blocks of 256) and an IQ4_NL weights row (four IQ4_NL blocks of 32), gguf-shaped, through the three CPU routes the loop runs [receipt: `gate/an_iq4_row_through_the_loop_is_the_carrier_row_dot.log`]
(the sequential matvec, forced portable, the rows subset) equal `iq4_rows` on the same bytes
and the same Q32.32 activation bit for bit, and sit within the activation quantization bound of the
f64 reference over the oracle dequant (the decoder a serving build does not carry): **passed** at
`e03fef67` [receipt: `gate/an_iq4_row_through_the_loop_is_the_carrier_row_dot.log`].

The release lock, run: **`the_release_rlib_has_no_iq4_xs_decoder_and_references_the_iq4_carrier`**
(`tests/refused_as_stored_release_lock.rs` - the `nm` check the file had documented and never run):
`nm -C` over the `libperegrine` rlib the test links finds **0 `IQ4_XS` decoder symbols and the iq4
carrier row dot referenced** - in the dev profile's rlib and in the RELEASE rlib
(`libperegrine-bbd3ba340b25cfbd.rlib`, built `--release --features gpu` at `e03fef67`), 6 passed /
0 failed both times [receipt: `gate/release-lock-dev.log`, `gate/release-lock-release.log`].

The e3a bench gained `--nll` (the quality column: each scored prompt's own text teacher-forced
through the served read, `Engine::bits_per_token`, and its perplexity) and a per-pass swap floor
(`ITEM578_SWAP_FLOOR_MIB`, default unchanged at 2,000 MiB) at `8e617b0a`.

## The gate at the fix head (`fec4b56a`; the lib code head is `decb4c70`, the tests' `fadb3796`)

| gate | result |
|---|---|
| lib suite, `--features gpu`, serial | **75 passed, 1 FAILED, 3 ignored**, then the known teardown SIGSEGV (exit 101, signal 11 during `gpu_chunk::tests::a_second_width_in_one_context`) [receipt: `gate/lib-suite-fix.log`] - the count is of the tests that ran before the abort, the six new split tests among them; the tests after it in alphabetical order are run by name below, as at every head of this branch |
| the FAILED test | `countlm_serve::tests::modelfold_written_artifact_loads_and_scores_identically` - pre-existing on the modelfold side (item 578 class: `bad magic (not a HTCLM01 .seed)` at `countlm_serve.rs:1241`), the same panic the reviewer recorded at `d7e2bfe8`; FAILED alone too [receipt: `gate/modelfold_written_artifact_loads_and_scores_identically-fix.log`] |
| the named tests the abort cuts off | `a_second_width_in_one_context` **passed** (0.79 s), `every_width_pins_the_sequential_greedy_tokens` **passed** (5.69 s), `vram_pool_device_chain_weighted_sum_and_eviction` **passed** (0.40 s) [receipt: `gate/<name>-fix.log`]; `refused_as_stored_is_derived_from_the_basis`, `qwen4_fixture_loads_by_architecture`, `an_iq4_row_through_the_loop_is_the_carrier_row_dot` **passed** [receipt: `gate/<name>.log`] |
| the release lock, dev profile and RELEASE profile | **6 passed / 0 failed** both; `nm -C` on the rlib: 0 `IQ4_XS` decoder symbols, the iq4 carrier row dot referenced (the dev rlib `libperegrine-20b6f026e922db9c.rlib`, the RELEASE rlib `libperegrine-bbd3ba340b25cfbd.rlib`) [receipt: `gate/release-lock-dev.log`, `gate/release-lock-release.log`] |
| the split tests (named) | **9 passed / 0 failed** - the three of the first pass and the six of fix round 1 [receipt: `gate/a_*.log`, `gate/the_skip_list_names_the_nextn_block_and_nothing_else.log`]; each also ran in the suite before the abort |
| clippy `--lib -D warnings -A clippy::too_many_arguments`, and `--examples` | clean [receipt: `gate/clippy-fix-lib.log`, `gate/clippy-examples-fix.log`]; the release bench rebuilt at this head (`qwen4_e3a_bench` `a60e448b4cfd7e6a`) [receipt: `gate/build-release-bench-fix.log`] |
| rustfmt `--check --edition 2021` on every touched file | 0 lines of diff on `gguf.rs` and `loaders.rs` [receipt: `gate/rustfmt-fix.txt`] and on the bench [receipt: `gate/rustfmt-bench-fix.txt`] |

The previous head's gate (`14932939`, the receipts README of the last pass) read 69 passed, 3
ignored, 1 FAILED then the known teardown SIGSEGV (exit 101, signal 11 during
`gpu_chunk::tests::a_second_width_in_one_context`) [receipt: `gate/lib-suite.log`]; the named tests
alone passed (`a_second_width_in_one_context` 1.29 s, `every_width_pins_the_sequential_greedy_tokens`
11.96 s, `vram_pool_device_chain_weighted_sum_and_eviction` 0.50 s), the release lock 6 passed /
0 failed in both profiles, clippy `--lib` and `--examples` clean at `14932939` [receipt:
`gate/clippy-lib.log`, `gate/clippy-examples-1493.log`], rustfmt 0 lines of diff [receipt:
`gate/rustfmt-*.txt`]; `--tests` carries 12 pre-existing lints outside this change (`zaya/tests.rs`,
`asstored_tests.rs`, `qwen4_load_tests.rs`, `fold_prune.rs`, `hadamard.rs`). The lib suite log is
from that head; the fix head's suite is the row above.

## The rows

| row | where | result |
|---|---|---|
| GSQ-RCO IQ2_S at 32 and 2K through the chain, llama.cpp b13171 beside it on the same file | the 8 GiB card | **not runnable - refused BY NAME at the load** [other_checkpoint GSQ-RCO-IQ2_S, split d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11, like-for-like on one split]: `load_model_qwen4exp_gguf: …-00001-of-00002.gguf: 1 needed tensor(s) in no loaded part: per_layer_token_embd.weight — the split set names a part that is not on disk: …-00002-of-00002.gguf`, at `14932939` [receipt: `rows/gsq-rco-refusal.log`] and again at the fix head on the rebuilt release bench [receipt: `rows/gsq-rco-refusal-r1.log`]. **The previous head's reading is corrected by this measurement**: the header (metadata only) carries the whole nextn block (6 tensors on `blk.40`) and the PLE module on block 1 (`qwen4exp.ple.layers = [1]`, 6 tensors), and NOT `per_layer_token_embd.weight` - the 912th tensor is the PLE table, which the forward needs (`qwen4.rs`: "a PLE block without the per-layer table" panics). Part 1 alone is not a whole model; the download of part 2 is the blocker. |
| llama.cpp b13171 on the same file, by its suffixed name and through a symlink without the suffix | the 8 GiB card | **refused both ways** [other_checkpoint GSQ-RCO-IQ2_S]: by the suffixed name, `failed to open GGUF file '…-00002-of-00002.gguf' (No such file or directory)' then `failed to load GGUF split`; through the symlink, `invalid split file name` [receipt: `rows/llama-b13171-verdicts.log`]. The reference runtime names the missing file; ours names the missing tensor. |
| **UD-Q4_K_M in the SERVING build** - the device chain at 32 and 2K | the 8 GiB card | **the pair LOADS** [real: the UD-Q4_K_M parts, sha256 d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433 and 419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4; split 9b4490db3a8a where the pin applies]: the first serving-build load of this pair at any head (before this branch the IQ4_XS experts were refused at the dequantizer). Two passes, both stopped by a word rather than finished - **pass 1** (the first serving-build pass; load 64.0 s, RSS 23,716.4 MiB, high-water 24,156.3; stopped at the bench's own swap floor, SwapFree 726 MiB while MemAvailable read 30,952 MiB after the load) [receipt: `rows/ud-device-rows.jsonl`, `rows/ud-device-rows.err`] and **pass 2** (at `8e617b0a`, the bench binary `1812d2441a7a656e`, the swap floor set to 0 for the pass; load 35.91 s, RSS 23,704.2 MiB, high-water 24,156.3, MemAvailable 35,504 MiB after the load; stopped by the owner's word after the 2K seq row) [receipt: `rows/ud-pass-H1.log`, `rows/ud-device-rows-pass2.jsonl`, `rows/ud-device-rows-pass2.err`]. **The 32-token rows of pass 2**, one run each [receipt: `rows/ud-device-rows-pass2.jsonl`]: arithmetic (32 prompt tokens) seq TTFT 7,671 ms, prefill 4.1717 tok/s, decode 3.6623 tok/s; auto (chunk 64) 7,441 ms / 4.3007 / 3.3321; format (58) seq 11,780 / 4.9236 / 5.5443, auto 11,171 / 5.1919 / 3.8235; coding (53) seq 15,441 / 3.4325 / 3.4098, auto 11,268 / 4.7037 / 4.05. **The seq and auto arms do NOT agree on the first 16 greedy tokens on two of the three prompts** [receipt: `rows/ud-first16-compare.log`, by `first16_compare.py` over the rows' `first16`]: arithmetic 14 of 16 agree (first differing index 14), format 11 of 16 (index 11), coding 16 of 16 - and pass 1's one pair, arithmetic, read the same 14 of 16 at the same index. **The 2K row** (2,062 prompt tokens, arithmetic, seq): **TTFT 636,832 ms, prefill 3.2379 tok/s, decode 5.0322 tok/s over 128 tokens in 25.2 s** [receipt: `rows/ud-device-rows-pass2.jsonl`]; the auto 2K row and the other 2K prompts are NOT RUN - the pass was stopped by the owner's word, and the pair has since left the box, so the rows were not re-taken. |
| the quality column, the device chain | the 8 GiB card | each scored prompt's own text teacher-forced through the served read (`--nll`, `Engine::bits_per_token`), pass 2 [real: the UD-Q4_K_M parts, same shas; split 9b4490db3a8a where the pin applies]: arithmetic **9.161 bits/token** (perplexity 572.458; 32 tokens; 8.93 s), format **9.3429** (649.386; 29; 8.05 s), coding **6.148** (70.913; 53; 12.2 s) [receipt: `rows/ud-device-rows-pass2.jsonl`]; pass 1 read the same three bits/token with its own timings (7.02 / 6.86 / 12.79 s) [receipt: `rows/ud-device-rows.jsonl`]. |
| where the 2K prefill goes - the bench's chunk instrument over the 2K seq row | the 8 GiB card | over the 15 chunk lines the pass wrote (positions 64 to 1,024, 64 rows each): **wall 7,779.9 to 9,207.2 ms per chunk; device submits 1,725.5 to 2,322.4 ms = 20.2 to 26.6 percent of the wall; host seams 5,998.1 to 7,152.1 ms; the routed experts 3,943.5 to 4,941.5 ms over 0 rows on the device** [receipt: `rows/ud-chunk-ranges.log`, by `chunk_ranges.py` over `rows/ud-device-rows-pass2.err`]. The device path is host-bound: the GPU works a fifth to a quarter of the prefill and waits on the host's expert matvecs; the next change is the routed experts onto the device carriers. |
| the CPU reference and the first-token agreement | the 8 GiB card's host (the CPU chain, no device; the box at load 13 to 22, two other lanes' test builds beside) | the arithmetic prompt at 32 prompt tokens on the CPU chain: TTFT 17,929 ms, prefill 1.78 tok/s, decode 1.45 tok/s (16 tokens out, EOS at the 8th) [real: the UD-Q4_K_M parts, sha256 d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433 and 419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4; split 9b4490db3a8a where the pin applies] [receipt: `rows/ud-cpu-rows.jsonl`, `rows/ud-final-hold.log`]. **THE FIRST TOKEN DISAGREES with the device chain's seq row** - CPU `[4754, 8944, 763, 220, 19, 17, 92, 248046, …]` against device `[760, 1156, 369, 9859, 264, 4145, …]`: **0 of 1 agree** [receipt: `rows/ud-first-token-compare.log`]. The two chains serve the same file through different faces - on the host the exact native Q5_K/Q6_K/Q8_0 rows and the iq4 carrier; on the device Q8 charts (the Q5_K-to-Q8 conversion, the Q6_K dequant fallback) beside the same host expert seam - and this pass does not establish which chain's answer is the reference one; the quality column above was taken on the device chain. The 2,062-token CPU row was NOT run: the CPU chain's 2K prefill reads 1.3 to 2.5 tok/s on this model (the item 578 rows), the whole lease cap alone. |
| the 16-token pin under `PREFILL_MATCH_DECODE=1`, the arithmetic prompt, every arm | the 8 GiB card (the box at load 19 to 22) | **at 32 prompt tokens: 5 of 5 arms agree** with the seq arm on the first 16 greedy tokens (seq, 16, 32, 64 and auto all `[760, 1156, 369, 9859, …]`); the dial-on load 88.82 s [real: the UD-Q4_K_M parts, same shas; split 9b4490db3a8a where the pin applies] [receipt: `rows/ud-pin-rows.jsonl`]. The pass was stopped before the 2K rows: the 2,062-token seq prefill read about 1.4 tok/s at that load and could not finish inside the lease cap (the bench's `pin` rows are written at a run's end, so none was written; the agreement above is read from the rows' `first16`). The dial-on rows read 3 to 4 times slower than the dial-off rows of the main pass (seq at 32: TTFT 21,852 ms against 7,671; prefill 1.4644 against 4.1717 tok/s; decode 1.0176 against 3.6623) beside a box load of 19 to 22 against 3 to 6 - the dial and the co-tenants are confounded in this pass and not separated. |
| the counting pin: `iq4_xs_layers0_7_gateup_through_the_chain_loader_expand_nothing` at the tag, the features `gpu,expand-count`, re-run in the last head's hold | the 8 GiB card | **passed**: **1 passed / 0 failed** in 15.08 s, its own workspace build (a local clone of the cargo checkout at `5d25d4a8`, a release target in tmpfs) - layers 0-7 gate/up through the chain loader - 16 IQ4_XS tensors (the weight format IQ4_XS, the file's own gguf rows), stored GGUF bytes 2,281,701,376 (0.53125 B/w), carrier 2,684,354,560 B (0.625 B/w: the nibble plane plus dm), **f32 expansions 0**; the CPU carrier `iq4_rows` 262,144 rows x 2048 in 0.22 s, f32 expansions 0; device `NVIDIA GeForce RTX 3060`; shard 1 sha256 d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433 [other_checkpoint UD-Q4_K_M, like-for-like on one split] [receipt: `rows/counting-pin.log`]. The pin lives in apeiron's `nous` at the tag; this branch's change is in peregrine. |
| Bonsai dial-zero at 32 and 2K: the PQ2_0 weights of the mtp file as stored (the file's own gguf rows), the device decode, `SERVEFOLD_CHUNKED_PREFILL` unset, one run per n_prompt | the 8 GiB card | **run** [other_checkpoint Bonsai 2.5-27B, split ededc9fc0a8a6a8dd30914d107b2d2ce7674d789f1d05a1a481f240609aa6c23, like-for-like on one split] [receipt: `rows/bonsai-dial-zero-rows.jsonl`]: the ctx rows - 32 prompt tokens: TTFT 5,047 ms, prefill 6.3 tok/s, decode 7.1 tok/s (decode step median 158.8 ms); 2,062 prompt tokens: TTFT 410,011 ms, prefill 5.0 tok/s, decode 5.0 tok/s (step median 236.0 ms); the scored prompts (strict pass 6 of 6, the two runs of each identical 3 of 3) - arithmetic (32 tokens) TTFT 5,427 / 5,233 ms, prefill 5.9 / 6.1 tok/s, decode 7.1 / 6.5; format (29) TTFT 4,785 / 4,660 ms, 6.1 / 6.2, 7.0 / 6.8; coding (53) TTFT 8,588 / 8,553 ms, 6.2 / 6.2, 6.5 / 6.6; the load 30.77 s, RSS 8,038.5 MiB (high-water 8,584.8), 1,134 MiB of 8,192 free on the card after the load [receipt: `rows/bonsai-dial-zero.log`]. The `--info` load's device-face column read 0 in this build (`gpu_asked` false on that load), so the fit gate passed on that reading; the residency is read from the card. |
| the subgroup pin: the device chain's first token against the host run's at 8 / 128 / 2,062, and the sub-32 mutation | the 8 GiB card | **the first-token oracle does not separate subgroup 1 from 32 on the 3060** [other_checkpoint Bonsai 2.5-27B, split ededc9fc0a8a6a8dd30914d107b2d2ce7674d789f1d05a1a481f240609aa6c23, like-for-like on one split]: the sub-32 mutation agrees with the subgroup-1 run on all six rows (the three scored prompts and ctx 32 / 148 / 2,062; first token and every generated id; TTFT 5,175 / 4,442 / 8,209 / 4,897 / 23,513 / 400,358 ms against 5,570 / 4,538 / 7,951 / 4,958 / 22,936 / 381,164 ms at 1, one run each) [receipt: `rows/subgroup-pin-mutation-compare.log`]; on a 32-lane device both reduction forms are exact maxima, as the builders' sources say. The host twin agrees with the subgroup-1 run on the first token and every id of the two prompts it completed before the 1,800 s lease cap (arithmetic, 32 prompt tokens: TTFT 149,745 ms host / 5,570 ms device; format, 29: 160,593 / 4,538 ms) [receipt: `rows/subgroup-pin-compare.log`, `rows/subgroup-pin-runs.log`]; the host as-stored prefill reads 0.21 tok/s, so the two host rows at 128 and 2,062 prompt tokens - and the run that separates the two subgroups - belong to the owner's desktop host (the RTX 3090 Ti, the item 709 lane's lease); not run here, by the coordinator's word. |

## Decisions

- **The GSQ-RCO IQ2_S file is NOT a whole model named as part one of two** [other_checkpoint GSQ-RCO-IQ2_S]: the
  previous head read its header (GGUF v3, 911 tensors in part 1, `split.no=0`, `split.count=2`,
  `split.tensors.count=912`) and inferred that the absent tensor was in the nextn block [receipt:
  `rows/gsq-rco-refusal.log`]. Measured at `14932939`, by the loader's own refusal and a second
  header read, and again at the fix head [receipt: `rows/gsq-rco-refusal-r1.log`]: the nextn block
  is complete (6 tensors) and the absent 912th tensor is `per_layer_token_embd.weight`, the PLE
  table. The `Gguf::open` fix (the section above) loads the present parts and refuses this file by
  name with the missing path - which is the rule working, and the row is its receipt on the real
  file. Part 2 is the download the coordinator takes.
- **The UD-Q4_K_M pair loads in a serving build at this head** [other_checkpoint UD-Q4_K_M]: the
  coordinator's decision under the owner law - the stored block is the carrier, no dequantizing
  step on the serving path - is wired (the IQ4 carriers section): the host expert loop serves the
  IQ4_XS and IQ4_NL rows through the nous iq4 carrier's row dot, as stored. The device upload
  refuses an IQ4 native face BY NAME (`None` out of `new_qwen4`, an `Err` in the VRAM pool's shared
  pair) - the Q5_K-to-Q8-chart conversion on that path is the lossy re-chart class the item 727
  audit named, recorded, not fixed here. THE MEASURED BOTTLENECK (the chunk instrument on the 2K
  row, the row above) [receipt: `rows/ud-chunk-ranges.log`]: per 64-token chunk 7,779.9 to 9,207.2
  ms of wall, 20.2 to 26.6 percent on the device, the routed experts 3,943.5 to 4,941.5 ms on the
  host over 0 rows on the device - the device path is host-bound; moving the routed experts onto
  the device carriers (which the counting pin proves bit-exact) is the next change.
- **The PR 115 chunk arm is dropped at this re-pin.** apeiron PR 142 (the GDN chunk form) is not in
  `v0.5.0`; the owner leans to not use it (item 748). Nothing is changed here for it.
- PR 142's absence also means the chain's chunked-prefill arm stays on the tag's own chunk form.
- **The seq/auto agreement claim is reduced to what the receipts show** (fix round 1) [receipt:
  `rows/ud-first16-compare.log`]: the first 16 greedy tokens agree on one of the three 32-token
  prompts (coding, 16 of 16) and disagree on two (arithmetic 14 of 16 at index 14, format 11 of 16
  at index 11), in pass 2 and in pass 1's one pair. The earlier README's "agree on all three
  prompts" was wrong; a chunked prefill that changes the greedy ids is a finding for the next
  pass, not a pass.
