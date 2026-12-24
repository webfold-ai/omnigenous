# The item 710 rebase note - for items 708 and 709 (PR 113, then PR 115)

Orca item 710 (`orca-item-710-the-chain-GqJueXbebLvAZeNCBHbuYU`) merged as omnigenous main
`4de3ce62` (PR 117, the reviewed head `881025ae`). This note is the map for the two item 709
branches that still stand on the v0.4.2 basis: what the merged tree pins and where every seam of
the item 710 change lives (file:line at `4de3ce62`), which lossy path item 831 replaces, the order
the two PRs rebase in, and the rows each owes once it stands on the tag. Every count quoted from a
PR body is that PR's own at its v0.4.2 head and is re-measured at the tag; the merge gate's own
receipts are under `bench/results/item710/receipts/merge-gate/`.

## 1. What merged, and the pins

- `serving/peregrine/Cargo.toml`: `apeiron = { git = "https://github.com/webfold-ai/apeiron", tag
  = "v0.5.0" }` and `nous = { git = ".../apeiron", tag = "v0.5.0", package = "nous",
  default-features = false, features = ["engine"] }` - both crates by the one tag, `nous` through
  the apeiron workspace (it has no release target of its own); the feature is `gpu = ["nous/gpu"]`
  (was `apeiron/gpu`). A branch that still names `apeiron::gpu` paths or the `apeiron/gpu` feature
  must move them to `nous::gpu` and `nous/gpu`.
- The merge fixed exactly what the v0.5.0 basis broke at the merge result: the two `subgroup`
  arguments of `qkv_rope_batch_bytes` and `attn_prefill_tiled_bytes` (now the named constant, section
  5) and the eight `Carrier` arms the two non-exhaustive matches lacked (`Q5K`, `IQ2_XXS`, `IQ2_XS`,
  `IQ2_S`, `IQ1_S`, `IQ3_XXS`, `IQ3_S`, `IQ1_M`).
- The split KVs are advisory and the qwen4exp loader runs a completeness pre-flight (section 4).

## 2. The two-table derivation, and how to extend it

`refused_as_stored_is_derived_from_the_basis` (`serving/peregrine/src/serve/model/qwen4_load_tests.rs`,
the test at line 697) answers "which packed weight types does the basis serve AS STORED" in two
tables:

- **table one** probes the CPU chart face alone - `nous::engine::chart_native::{row_dot_native,
  row_dot_fast}` - and reads `Q3_K` refused, `Q2_K`/`Q4_K`/`Q5_K`/`Q6_K`/`Q8_0` served;
- **table two** probes FOUR as-stored serving entries by type id - the CPU chart's two, the DP4A
  lattice table (`Carrier::lattice_of_ggml_type`) and the IQ4 carrier (`iq4_carrier::lattice_rows`) -
  and a type served by any entry is served: `BASIS_AS_STORED` is the fourteen, `REFUSED_AS_STORED`
  is `{Q3_K}` (`serving/peregrine/src/serve/gguf.rs`, the two constants).

To extend: add one entry to the test's `entries` array - a name and a closure that calls the new
serving function on empty inputs and reads its refusal: the two chart faces match
`ChartNativeError::UnsupportedType { .. }` (`qwen4_load_tests.rs:717-730`), the carrier
`MatvecError::UnsupportedQuant { .. }` (`:739-741`; there is no `MatvecError::Unsupported`), and the
DP4A table is `Carrier::lattice_of_ggml_type(t).is_some()` (`:733`) - every other outcome means the
entry serves the type. If the basis gains a packed type, add the type id to `GGUF_PACKED_WEIGHT_TYPES`
beside the two constants. The rule stays one line: served as stored iff any entry serves it. What the
table does NOT say is what the HOST loader serves natively: that is `chain_native_able` (section 3), a
subset.

## 3. The iq4 carrier seam in the host expert loop, and the device refusal

Under the owner law of item 523 - the stored block is the carrier and there is no dequantizing step
on the serving path - the host expert loop serves `IQ4_XS` and `IQ4_NL` rows as stored:

- `chain_native_able` (`model/loaders.rs:2328`) is the ONE function the dense pack, the expert loop
  and the tier fetch share; it names `IQ4_XS`/`IQ4_NL` beside `Q5_K`/`Q6_K`/`Q8_0`, and
  `iq4_carrier_type` (`loaders.rs:2341`) names the two the carrier serves;
- `native_face_proj` (`model/quant.rs:1245`) packs their stored blocks VERBATIM into `Proj::rown`;
- `NativePlan` (`model/matvec.rs:647`) is the native face's activation plan - `Chart(ActPlan)` for
  the chart families, `Iq4(Q8Activation)` for the carrier - built by `native_plan` (`matvec.rs:661`)
  from the same Q32.32 vector under the same pre-shift, so BOTH matvec routes (the sequential
  matvec and the rows subset) fold an IQ4 row through `native_row_dot` (`matvec.rs:755`) into
  `nous::engine::iq4_carrier::iq4_rows` and finish with the one division `iq4_dot_to_f32`
  (`matvec.rs:798`, Q32.32 to f32);
- the pure test `an_iq4_row_through_the_loop_is_the_carrier_row_dot` holds the loop to the carrier
  bit for bit, and the release lock `tests/refused_as_stored_release_lock.rs` holds the `nm` check:
  the rlib carries no IQ4 decoder symbol and references the carrier row dot, in the dev and the
  release profile.

The DEVICE refuses an IQ4 native face by name: `device_face` (`serve/gpu.rs:6348`) returns an
`Option`, and a stored `IQ4_XS`/`IQ4_NL` face is the `None` (its doc, lines 6344-6347); `new_qwen4`
carries the `None` out as no device context, and the VRAM pool's `build_shared`
(`serve/gpu_pool.rs:1544`) returns the named `Err`. A branch that puts IQ4 experts on the device
must add the device-carrier upload (the nous IQ4/DP4A lattice kernels the counting pin proves
bit-exact) rather than route the face through the chart.

## 4. The advisory split rule and its pre-flight

- `Gguf::open` (`serve/gguf.rs:662`) opens the named sibling parts through `open_splits`
  (`gguf.rs:695`): a named sibling not on disk is recorded in `missing_splits` (`gguf.rs:536`) and
  the open goes on; a sibling that does not parse is a hard error naming it; a tensor named in two
  parts is a corrupt set, refused by name;
- `split_account` (`gguf.rs:624`) accounts the split metadata against the loaded parts: with a
  part missing, a header that names no `split.tensors.count` refuses and parts holding more tensors
  than it names refuse;
- `require_tensors` (`gguf.rs:775`) refuses by name, listing the absent tensors and the missing
  path;
- `qwen4exp_split_preflight` (`model/loaders.rs:2384`, its shape `Qwen4Shape` at 2350) is the rule,
  run before any tensor byte is read: every family the loader reads is required; with a part
  missing the presence-gated families are required by the HEADER'S declarations (`ple.layers`,
  `attention.indexer.head_count`, `expert_shared_feed_forward_length`, `tie_word_embeddings`), never
  by a marker's presence; a deficit is admitted only once every tensor the loader reads is present,
  which leaves the skip list (`SPLIT_SKIP_LIST_INFIX = ".nextn."`, `gguf.rs:595`, the nextn/MTP block
  the loader never reads) as the only family that can be absent.

**A rebase that adds a read site adds a family to the pre-flight.** The needed list mirrors the
loader's read sites family for family; a new tensor family the loader reads (a new block arm, a new
head) that the pre-flight does not name is a family whose absence loads and panics at the forward
instead of refusing at the load. The synthetic tests under `serve::gguf::tests` are the pattern.

## 5. PREFILL_SUBGROUP

`const PREFILL_SUBGROUP: u32 = 1` (`serve/gpu.rs:4483`) is passed at both call sites of the item 720
builders (`gpu.rs:4989` and `gpu.rs:5031`). `1` is the portable reduction form (the row's shared tree
for the absmax, the non-online attention walk), exact on every device; the device's own width (32 on
the 3060) selects the `subgroupMax` forms, exact only where the width is the device's. It is not
`attn_tile_shape`'s `kp`. The pin that catches a wrong value is
`every_width_pins_the_sequential_greedy_tokens`; the first-token oracle does NOT separate `1` from
`32` on the 3060 (both reduction forms are exact maxima on a 32-lane device).

## 6. The lossy Q5_K-to-Q8 re-chart on the device path (item 831 replaces it)

`device_face` (`gpu.rs:6348`) builds the col-major `(words, dm)` chart a projection serves on the
device from the served face, by three routes: (a) a sub-Q8 chart walked back and re-packed at Q8
through the regular packer (`gpu.rs:6358-6376`); (b) **`native_gpu_chart`** (`model/quant.rs:1371`,
called from `device_face` at `gpu.rs:6392`) - the stored `Q5_K`/`Q8_0` native face (the file's own
block bytes) converted to the `Q8` DP4A chart: the codes re-based to unsigned and `d` folded to f16,
which is the conversion item 831 is about - its own record names this site and the item 727 audit's
reading of it (0 of 70,623,232 UD `Q8_0` blocks identical after the conversion); (c) the `Q6_K`
fallback - `Q6_K`, whose scales run per 16 and have no exact per-32 pair, dequantized to f32 and
charted at Q8 (`gpu.rs:6408-6425`). **The code's own docs disagree on route (b)'s exactness**, and
item 831 is where that is settled: `gpu.rs:6341` says "native Q8_0/Q5_K faces exactly through
[`native_gpu_chart`]" and `quant.rs:1359-1370` says "Nothing re-quantizes ... Q8_0 is exact outright",
while `gpu.rs:6346-6347` says "the `Q5_K`-to-Q8-chart conversion above is the lossy re-chart class the
item 727 audit named". The merge gate's rows record the consequence as measured - the device chain's
first token DISAGREES with the as-stored host chain's on the arithmetic prompt
(`bench/results/item710/receipts/merge-gate/`), and llama.cpp b13171 answers with the host chain.
**Item 831's acceptance is its own done-means**: the device upload serves `Q5_K` and `Q8_0` faces
through the nous DP4A carriers as stored (no Q8 chart conversion, no dequant fallback on a served
path), refuses by name what it cannot serve as stored, and a pin on the UD file - the first-token
agreement of the device chain against the as-stored host chain at 32 and at 2K - passes on the 3060
and the 3090 Ti; the UD device row re-measured with the quality column beside the host row; the
record on the item and in webfold-research. A rebase must not "fix" the disagreement by re-charting
on the host side: the host loop is the as-stored reference, and the device path is what changes.

## 7. The rebase order: PR 113 first on main, then PR 115 without its chunk arm

**PR 113** (`yokoszn/item709-bonsai-prefill` -> `main`, "Bonsai as stored - the fold on the device
through the exact FWHT and Q32.32 glue; the batch prefill designed on the PQ2_0 DP4A family"): the
v0.4.2 basis, conflicting against main. Rebase it onto `4de3ce62` first. The conflicts to expect, by
section above: the pins and the lock (section 1), every `apeiron::gpu` path and the `gpu` feature
edge (section 1), the `Carrier` matches and the two builder arities (section 1 - take main's), and
the pre-flight's families wherever the branch adds a read site (section 4). Its offset pins were
developed against a local, uncommitted apeiron override carrying the dynamic-offset runtime; at
`v0.5.0` they stand on the tag or they do not stand.

**PR 115** (`yokoszn/item709-coopmat` -> `yokoszn/item710-chain-onto-nous`, the branch PR 112
merged from; "the coopmat PQ2 GEMM in the Bonsai chunk - the stored scale face bound, the DM32
expansion skipped"): rebase it onto PR 113's rebased branch, **without its chunk arm**. The GDN
chunk dial (`SERVEFOLD_BONSAI_GDN_CHUNKED`): the default `0` - the device per-token rule - stays;
the `1` device chunk form (`delta_chunk_module`) and the host chunk forms depend on apeiron PR 142's
GDN chunk form, which is not in `v0.5.0` and which the owner leans not to use (item 748) - drop
those arms and their call sites with the rebased PR, and keep what stands on the tag: the
cooperative-matrix PQ2_0 GEMM (`coopmat_gemm_pq2_module`, item 717), item 720's per-row kernels as
batch forms, the half-tile token tail, item 723's host twin and the device attention read, and the
dial-zero fix.

## 8. The rows each owes at the tag

Both PRs' rows in their bodies are the v0.4.2 basis's (PR 113's in
`serving/peregrine/docs/item709-bonsai-prefill.md` and `bench/results/item709/receipts/`); every one
is re-measured at `v0.5.0`, each with its receipt, the split tag on every comparison:

- **PR 113 owes**: its pins, each in its own process (the two offset pins, the tail pin, the DM32
  oracle, the device fold parity, the Bonsai device parity); the Bonsai 2.5-27B as-stored rows on the
  named host - prefill and decode at the 32/29/53/264-token prompts and the 2K prefill, TTFT and
  decode - like-for-like on the one split; the gpu-feature lib suite once under the lease with every
  failure named and its class (the item 578 pre-existing test and the teardown SIGSEGV are main's);
  rustfmt and clippy on the serving crate (pre-existing at main named, not fixed); the exposure scan
  over the branch's files.
- **PR 115 owes**: its measured table re-run at the tag on the named host (the 3090 Ti rows belong
  to the item 709 lane's lease) - prefill at the 32/29/53/264-token prompts for each chunk width it
  keeps, the 2K prefill, TTFT and decode - MINUS the GDN dial `1` rows the dropped arm carried; the
  stage table (`--profile --chunk 32`, one step); the Prism reference quoted as the item 688 record's,
  not re-run; the lib suite, rustfmt, clippy and the exposure scan as above.
- **The merge gate at `4de3ce62`** (this branch's `bench/results/item710/receipts/merge-gate/`) is
  the baseline both re-measure against: the suite's count with its failure list, `basis_identity` in
  both modes with every DIFF row named, the chain pin, the same-prompt-twice test, the UD-Q4_K_M row
  at 32 and 2K with the 16-token pin, the first-token disagreement, and llama.cpp b13171 beside the
  chain on the same file - the reference runtime answers with the as-stored host chain, not with the
  device chain (section 6's defect; item 831's acceptance is its own done-means, section 6, and the
  visible-answer agreement is the merge gate's finding beside it).
