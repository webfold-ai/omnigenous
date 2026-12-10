# The overlap index: apeiron, modelfold, peregrine

**What this is.** One owner per capability, across the three projects, with the copies that must go
and the parts that must not. It is an **index**, not a new narrative: the laws live in
`apeiron/docs/ATLAS-PATTERN.md` and `caretaker/docs/{ml-architecture-standard,rust-implementation-spec}.md`,
the numbers live in the files named in §3, and the standards' controls (`MIG-4`, `DEP-1`, `FACE-2`,
`SEED-2`, `REG-1`, `REG-3`) are what make a row binding rather than a suggestion.

**Scope.** `apeiron` (the core), `modelfold` (the lift and the corpus casters), `peregrine` (this
repo: the serving runtime, the transport, the decentralized training). The rule the whole thing
follows: **apeiron owns the arithmetic; modelfold owns the lift; peregrine owns the service.** A
capability with two implementations is a defect with a name, not a choice.


## 0b. Corrections after reading the code (2026-11-24, second pass)

The first pass over-claimed. Reading each accused file changed four verdicts, and the correction
narrows the work to where it actually is:

| file I had accused | what it actually does | verdict |
|---|---|---|
| `peregrine/serving/peregrine/src/serve/decider.rs` | **20 `apeiron` references**; its `gram_inverse` is a thin wrapper over `chol_solve` that symmetrises the result | **not a duplicate** - it is a call site |
| `peregrine/shared/modeling/src/native_tokenizer.rs` | `pub use tokenizer::Tokenizer as NativeTokenizer` - an adapter over the `tokenizer` crate | **not a duplicate** |
| `peregrine/shared/core/src/sha256.rs` | uses `apeiron::crypto` | **not a duplicate** |
| `peregrine/serving/peregrine/src/serve/model/{quant,pack,q1,tern3_io}.rs` | the **serving carrier charts**, and they consume `modelfold::quant::gptq` / `modelfold::simt::Carrier` | **not a duplicate of apeiron** - they depend on `modelfold` |

**The real chain, therefore: `peregrine` -> `modelfold` -> (modelfold re-implements apeiron).** The
duplication is concentrated in `modelfold`, which owns the lift and the casters but has its own
`cholesky_upper`, `ridge_solve`, `cast::heads::ridge`, `spectral`, `tokenizer` and `cast::*` quantisers
where apeiron has `learn::solve::chol`, `learn::solve::eig`, `learn::fold::fit` and `learn::nanoquant`.
`peregrine` is consuming the wrong rung, which is fixed by moving `modelfold` onto apeiron, not by
touch-ups here.

**The Nous line is apeiron's and is not duplicated.** `Nous` in apeiron is the carrier/mixer family:
`src/carrier.rs` (the exact diffusive three-cell line, `nu = 1/2`), `src/engine/mixer/*` (including
`f32_carrier.rs`), with the proofs `Nous/Model/SpeculativeRollback.lean` (SPEC-L1),
`Nous.Seq.ChunkedRounding.chunked_discrepancy_uniform_bound` and `Nous/Seq/DeltaCarrier.lean`. The word
"carrier" in `peregrine/serving/peregrine` is the **precision** carrier (tern3/q4/q8 charts) - a
different concept with the same word, and not a copy. Nothing in `modelfold` or `peregrine` implements
a diffusive carrier or a chunked-rounding bound.

## 0c. What was deleted, with the gate numbers

| what | size | gate |
|---|---|---|
| `shared/modeling/src/{optimizer,trainer,python_causal_lm,python_distributed_causal_lm,python_distributed_trainer,fp32_gradient_accumulator,parallelism,distro}.rs` | **3,289 lines** | `cargo build -p peregrine-modeling` - `Finished` |
| `python/` (the PyTorch training bridge: `pyo3_tch`, `LocalTrainer`, `DistroResult`) | the whole crate | `cargo metadata` resolves, 34 members |
| `webtrainer-wasm::top_modes` (its own deflated power iteration) | 45 lines | replaced by `apeiron::learn::solve::eig::top_eigh`; `cargo test --manifest-path webtrainer-wasm/Cargo.toml` - **4 passed, 0 failed** |
| `webtrainer-core`'s local fold + local `f64` Cholesky | 2 functions | replaced by `gram_fold_i8` + `chol_solve`; `cargo test -p webtrainer-core` - **16 passed, 0 failed**, incl. the two new controls |
| `shared/modeling`'s undeclared `seed_format` | - | declared at `webtrainer-ai/seed-format` `bac79ef`, a published source (`DEP-1`) |

---

## 1. The overlap table

`owner` is the one implementation that stays. `copies` are the ones to repoint or delete.

### 1.1 The arithmetic — apeiron owns all of it

| capability | owner | copies to retire | action |
|---|---|---|---|
| **Gram accumulation** (order-free, exact `i64`) | `apeiron::learn::gram::gram_fold_i8` — `src/learn/gram.rs:123` | `peregrine/webtrainer-core/src/lib.rs:235` `struct GramShard` (its own doc says it matches `gram_fold_i8`); `peregrine/webtrainer-wasm/src/lib.rs:1148` `pub fn gram_diag` | `GramShard` keeps its *API* and delegates the fold to `gram_fold_i8`; `gram_diag` delegates too |
| **spectrum / top modes / cone** | `apeiron::learn::solve::eig::top_eigh` — `src/learn/solve/eig.rs:840` | `peregrine/webtrainer-wasm/src/lib.rs:205` `fn top_modes` (own power iteration); `modelfold/src/spectral.rs`; `modelfold/src/auto/dual.rs:103` `fn tokenize` (its own tokenizer) | delete the local power iteration; `modelfold/src/spectral.rs` keeps the *lift* but takes the spectrum from `top_eigh` |
| **the read (ridge/least squares)** | `apeiron::learn::solve::chol::chol_solve` — `src/learn/solve/chol.rs:839`, with the fixed-point faces `src/learn/solve/q32.rs:61` `to_grid` / `:75` `from_grid` | `peregrine/webtrainer-core/src/lib.rs:447` `pub fn solve_ridge` (own `f64` Cholesky); `peregrine/serving/peregrine/src/serve/decider.rs:318` `fn gram_inverse` (own Q32.32 inverse); `modelfold/src/auto/dual.rs:249` `fn ridge_solve`; `modelfold/src/quant.rs:389` `fn cholesky_upper`; `modelfold/src/cast/heads.rs:75` `pub fn ridge`; `modelfold/src/spectral_image.rs:132` `pub fn ridge` | every one of these becomes a call into `chol_solve`. The ridge is **`ridge · mean(diag(H))`** — `apeiron/src/learn/fold/fit/fold_fit.rs` — never an absolute λ |
| **inverse** | `apeiron::learn::solve::inv::inv_factor_upper` — `src/learn/solve/inv.rs:307` | `peregrine/serving/peregrine/src/serve/decider.rs:318` | delete the local inverse |
| **matmul / syrk** | `apeiron::learn::solve::gemm` — `src/learn/solve/gemm.rs:449`,`465`; `syrk` — `src/learn/solve/syrk.rs:317` | scattered local GEMMs in `modelfold/src/cast/*` and `peregrine/serving/peregrine/src/serve/model/matvec.rs` | audit per site; keep only what is genuinely not a GEMM |
| **the cell / trichotomy algebra** | `apeiron::cell::Cell` — `src/cell.rs` (`mul` = `Trichotomy.Basic.mul`, commutative and associative on every face: that is what licenses folding in any order) | `modelfold/src/arch.rs`, `modelfold/src/runtime.rs`; `peregrine/serving/peregrine/src/serve/gpu.rs`, `.../model/instrument.rs`, `.../serve/walker.rs` | use `apeiron::cell`; no local trichotomy |
| **hashing / tables / counts** | `apeiron::map` — `src/map/table/*`, `src/map/hashtrinity/*` (14 modules), `src/map/count.rs:88`, `src/map/coord/address.rs:432` | local maps/counters in `peregrine/shared/*` and `peregrine/serving/peregrine/src/serve/recall.rs` | one map implementation; the store itself stays `iotadb` (`MIG-4`) |
| **quantisation formats** | `apeiron::learn::nanoquant`, `learn::iq1s`, `learn::onebit_bits`, `apeiron::format` (`gguf`, `bpe.rs:263`, `packing.rs:869`) | `peregrine/serving/peregrine/src/serve/model/{tern3_io,q1,quant,pack}.rs` (4 files); `modelfold/src/cast/quantize.rs`, `modelfold/src/cast/phasefold/*` (10 files) | the formats are read/written by `apeiron::format`; the local ones become readers of it |
| **the backward pass** | `apeiron::learn::grad` — `mod.rs`, `model.rs` (whole-model Qwen2 backward over the engine's exact tape), `dense.rs`, `attn.rs`, `head.rs`, `load.rs`; plus `apeiron/src/gpu/nn/train/*` | `peregrine/shared/modeling/src/{fp32_gradient_accumulator,optimizer,trainer,python_causal_lm,python_distributed_causal_lm,python_distributed_trainer}.rs` — a **PyTorch training path** in the tree (`SEED-2`: inference and training are Rust on the core, not Python) | the PyTorch path goes; the harness calls the Rust core |
| **crypto / hashing of bytes** | `apeiron::crypto` — `src/crypto/*`; `src/map/hashtrinity/crypto.rs` | `peregrine/shared/core/src/sha256.rs` | one implementation |
| **quantiles / CI** | `statfold` (`sketch::DdSketch::quantile`, `infer::bootstrap_ci`) | `apeiron/src/learn/fold/fit/quant.rs` is a *fit* quantiser, not a statistic — **not** a duplicate; `modelfold/src/cast/metrics.rs` and `peregrine` metrics are *domain* metrics | keep separate; statistics belong to `statfold` |
| **tokenizer / codes** | the standalone `tokenizer` crate (`webfold-ai/tokenizer`) — `Set`/`Map`/`Count` faces | `modelfold/src/tokenizer.rs`; `modelfold/src/cast/{ngram,lloyd,quantize}.rs`; `modelfold/src/auto/dual.rs:103`; `peregrine/shared/modeling/src/{native_tokenizer,auto_tokenizer}.rs`; `peregrine/serving/peregrine/src/serve/model/loaders.rs` | one tokenizer; the `lloyd` codebook face belongs to it (it is the same lift law) |

### 1.2 The lift — modelfold owns it, apeiron owns the spectrum under it

| capability | owner | note |
|---|---|---|
| **the spectral lift** (learned projection of the raw input) | `modelfold::spectral` (`src/spectral.rs`), `modelfold::spectral_image` (`src/spectral_image.rs`), `modelfold::vision/*` (17 modules: `clip`, `sam2`, `geometry`, `observation`, `depth`, `face`, `track`, `coco`, `dataset`, `metric`, `model`, `post`, `wire`) | `peregrine/serving/peregrine/src/serve/decider.rs` + `serve/model/vision.rs` are the **same decision law, written twice** — the image decision belongs to `modelfold::vision`, and peregrine calls it |
| **the cone diagnostic** | `modelfold::spectral::cone_fraction` (`src/spectral.rs:198`) over apeiron's `top_eigh` | the cone is a *measurement*, printed with the number (`REG-3`) |
| **the trainer** | `modelfold::foldtrain` (`src/foldtrain.rs`) with the ridge taken from `chol_solve` | `peregrine/webtrainer-core` and `peregrine/webtrainer-wasm` are a second trainer |
| **the corpus casters** | `modelfold::cast/*` (36 modules: `lloyd`, `ngram`, `quantize`, `heads`, `phasefold/*`, `linear`, `knfold`, `seasonal`, `regime`, `entropy`, `moments`, `tabular`, `series`, `stamps`, `tirex`, `kronos`, `chronos2`, `gift`, `toto`, `timesfm`, `ltsf`, `gluonts`, `cmap`, `data`, `direct`, `emit`, `foundation`, `harness`, `metrics`, `model`, `pipeline`, `skill`, `trace`, `bench`, `common`, `cli`) | the largest single surface in the portfolio, and **unique** — but `cast/heads.rs`'s ridge and `cast/quantize.rs`'s encoding are the copies listed in §1.1 |

### 1.3 The service — peregrine owns it

| capability | owner | unique to peregrine |
|---|---|---|
| **serving runtime** | `peregrine/serving/peregrine` — `src/serve/*` (23 modules) + `src/serve/model/*` (32 modules: the GGUF/tern3/q1 loaders, the forward, the batcher, the KV pool, the session, the recall) | no apeiron or modelfold equivalent |
| **the Dynamo forks** | `peregrine/serving/peregrine/crates/pgn-{tokens,kv-hashing,kv-score,mocker}` (Apache-2.0, `c3b7504`) | the KV-aware routing; unique |
| **transport / P2P** | `peregrine/shared/network` (19 modules) + `architectures/inference-only/*` | apeiron has 1 unrelated hit, modelfold 0 — **unique** |
| **decentralized training** | `peregrine/architectures/decentralized/solana-*` (coordinator, authorizer, mining-pool, distributor, treasurer, tooling) | **unique** |
| **infra optimisation** | `placement`, `energy-sched`, `zeus-opt`, `cost-estimate`, `compute-catalog`, `energy-meter`, `llm-perf-model` | **unique** |
| **the harness and the estimator** | `webtrainer-harness`, `webtrainer-estimator` | **unique** |
| **the CLI** | `peregrine_core::cli` (`shared/core/src/cli.rs`) | one parser; main's duplicate `webtrain-cli` was deleted |
| **event sourcing / coordinator / tui / client / data-provider** | `shared/{event-sourcing,coordinator,tui,client,data-provider}` | **unique** |
| **routing / switchyard** | `modelfold::auto` (`src/auto/*`, 28 modules) vs `ai-gateway`'s switchyard | **cross-repo** duplicate: one switchyard law, two implementations |

---

### 1.4 The pipeline and the gate

| capability | owner | note |
|---|---|---|
| **the Pipeline document** (typed steps, the asset graph derived from names, the content-addressed version) | `webtrainer-pipeline` (`src/pipeline.rs`) | no copy: Dagster's asset rule is the shape, not its scheduler |
| **the dev-environment run spec** | `webtrainer-pipeline` (`src/devenv.rs`, `src/submit.rs`) | velda's idea; the job document is roadrunner's `JobSpec` subset |
| **the step-to-record mapping and the cache** | `webtrainer-pipeline` (`src/record.rs`, `src/run.rs`) over `iotadb::experiment` | the record is iotadb's; this crate decides the fingerprint's fields |
| **the model/dataset gate** | caretaker, over the declaration `webfold-ml.yaml`; the comparison is `webtrainer-pipeline::mlgate` | CML's pattern; one implementation of the comparison |
| **the ModelKit artefact** | freighter (the registry), `webtrainer-pipeline::modelkit` (the manifest) | KitOps' shape |

## 2. The unique parts, stated so nobody merges them away

**apeiron — the core.** The exact Q32.32 engine (`src/engine/*`: steps, kernels, chart, num) with its
forward tape; `learn::grad` — the whole-model backward, asserted against a central difference of the
KL loss; `learn::fold/*` — the *transfer* pipeline (`fit`: GPTQ-E8 + the exact `c`/`r`/`d` refit +
`e8_icm_step`, `corrector`, `eigh`, `fnorm`; `run`, `layer`, `finish`, `stats`/`hocapture`);
`learn::solve/*` — `chol`, `eig`, `inv`, `gemm`, `syrk`, `q32`; `map` — the table algebra and
`hashtrinity`; `cell` — the trichotomy; `numeric`; `crypto`; `format` — GGUF, BPE, packing;
`gpu` — the kernels (`nn`, `attn`, `kern`, `limb`, `decode`, `chart`); `kepler`; `attn_cut`; `policy`;
`exchange`; `carrier`.

**modelfold — the lift and the casters.** `spectral.rs` + `spectral_image.rs` + `vision/*` (the image
lift, CLIP/SAM2 geometry, the observation and metric laws); `cast/*` (36 modules — the corpus→codes
casters for time series, tabular, audio, text, foundation models); `auto/*` (28 — routing, switchyard,
dual models); `audio/*`; `simt_nn/*`; `plant`; `medical`; `eval`; `boost`; `eo/` (the vision
foundations); `bin/*` (34 — the bench drivers); `foldtrain`; `train`; `arch`; `pipeline*`; `data`;
`countlm`; `rotorlm`; `checkpoint`; `integrity`; `sparse_fft`; `text_embed`; `gpu`.

**peregrine — the service.** Everything in §1.3, plus the `mlperf/apeiron_arm` bench arm (the harness
boundary over the core), and the `shared/*` service crates.

**webtrainer-pipeline — the pipeline layer.** The Pipeline document and its derived graph, the
dev-environment run spec, the step-to-record mapping with the Fingerprint cache, the
`webfold-ml` comparison and the ModelKit manifest. New here, with no copy in the three projects
above: `docs/DATA-PIPELINES.md` is the map.

---

## 3. The records that already exist — cite these, do not restate them

| what | where it lives |
|---|---|
| the atlas (the four moves, the primitives, the law) | `apeiron/docs/ATLAS-PATTERN.md` |
| the checkpoint round-trip, measured | `apeiron/ROUNDTRIP-MEASURED.md` (+ `bench-results/*.json`) |
| the MLPerf/AlgoPerf arms and their numbers | `webtrainer/mlperf/REPORT.md`, `mlperf/README.md` (the Python-port row, labelled as such) |
| the apeiron-arm run on the official harness | `webtrainer/docs/ALGOPERF-APEIRON-RUN.md` (+ `monoid-train-benchmarks/results/algoperf-apeiron/measurements.csv`) |
| the arm's equivalence to the harness's own arm | `webtrainer/mlperf/apeiron_arm/crosscheck.py` (relative `6.9e-8` on correlated data) |
| the eval incumbents and the licence discipline | `webtrainer/docs/EVAL-INCUMBENTS.md` |
| the port roadmap (GPU work, G0–G7) | `webtrainer/docs/PORT-ROADMAP.md` |
| the tokenizer/H-Net comparison | `tokenizer/docs/H-NET-COMPARISON.md` |
| the statistics/identifiability law | `webtrainer/docs/LIFT-STATISTICS-IDENTIFIABILITY.md` |
| the standards (the controls that make the rows binding) | `caretaker/docs/ml-architecture-standard.md`, `caretaker/docs/rust-implementation-spec.md` |
| the dependency rule (no local paths) | `caretaker` `DEP-1` + `webtrainer/ci/check-dep-sourcing.sh` |

---

## 4. The order of the dedup — each row is a PR with its gate

| # | what | repo | why first | gate |
|---|---|---|---|---|
| 1 | **DONE** - `webtrainer-core::GramShard` delegates the fold to `gram_fold_i8` and the read to `chol_solve`; its zero-dependency rule (which was the drift) is traded for the dependency on the core | peregrine | it is the copy the whole MLPerf arm was measured against | `cargo test -p webtrainer-core`: **16 passed, 0 failed**, of which the two new controls `overlap_control::the_fold_is_gram_fold_i8` and `::the_read_solves_the_ridge_normal_equations`; `cargo test --manifest-path webtrainer-wasm/Cargo.toml`: **4 passed, 0 failed** |
| 2 | `serve/decider.rs`'s `gram_inverse` → `chol_solve`; `serve/walker.rs`, `serve/gpu.rs`, `serve/model/instrument.rs` → `apeiron::cell` | peregrine | the decision path runs on the box | `cargo test -p peregrine` |
| 3 | `webtrainer-wasm`'s `top_modes` → `top_eigh`; `gram_diag` → `gram_fold_i8` | peregrine | the wasm trainer is a public surface | `cargo test -p webtrainer-wasm` |
| 4 | `shared/modeling`'s PyTorch training path (`optimizer`, `trainer`, `python_*_trainer`, `fp32_gradient_accumulator`) → the Rust core (`SEED-2`) | peregrine | it is the largest semantic duplication and it is the one that breaks the law | the crate's own tests; the training bench |
| 5 | `modelfold`'s `ridge_solve`, `cholesky_upper`, `cast/heads.rs::ridge` → `chol_solve` | modelfold | the same arithmetic, twice, in the lift project | `cargo test -p modelfold` |
| 6 | `modelfold/src/tokenizer.rs` + `cast/{ngram,lloyd,quantize}` + `auto/dual.rs::tokenize` → the `tokenizer` crate | modelfold | one tokenizer | `cargo test -p modelfold` |
| 7 | `serving/peregrine/src/serve/model/{tern3_io,q1,quant,pack}` → `apeiron::format`/`learn::nanoquant` | peregrine | the formats are apeiron's | `cargo test -p peregrine` |
| 8 | `modelfold::vision` vs `peregrine`'s image decision law → one, called | both | the image decision was written twice | the image-lift bench |
| 9 | `ai-gateway`'s switchyard vs `modelfold::auto`'s → one law | ai-gateway + modelfold | cross-repo | the gateway parity tests |

**Every row carries the same rule: the API stays where it is, the arithmetic moves to apeiron, and a
control test asserts the copy is gone.** A row is done when the duplicate implementation is deleted,
not when it is called.

---

## 4b. What row 1 changed, and the one limit it exposed

- `webtrainer-core`'s `Cargo.toml` no longer claims "genuinely zero-dep": it depends on `apeiron` at
  the same pinned rev as `serving/peregrine`, and the comment says why (the rung ladder, and this
  index).
- `GramShard::from_quantized_codes` folds **one Gram over `[X | Y]`** with
  `apeiron::learn::gram::gram_fold_i8`, so `B = XᵀY` is the cross block of that fold rather than a
  second loop.
- `GramShard::solve_ridge` keeps its exact law - `(G/scale + λI)⁻¹ (B/scale)` - with
  `chol_solve` doing the arithmetic; a singular centred Gram raises the ridge rather than clamping a
  pivot (silently clamping a pivot was the old behaviour).
- **The limit**: `gram_fold_i8` takes `i8` codes, i.e. `nmax <= 127`, and the wasm trainer's grid
  defaulted to 255 (clamped up to 4096). That grid **was** the drift: its control
  `identity_fold_matches_dense` failed on the new guard, and the fix is to use the core's grid
  (`nmax = 127`) rather than to re-add a wider local fold. If a wider grid is ever needed, the face
  belongs in `apeiron::learn::gram` (an `i16`/`i32` fold with the same law, tested against
  `gram_fold_i8` on the `i8` range) - not here.

## 5. Not decided here

- The **switchyard** has two homes (ai-gateway, `modelfold::auto`) and the owner is a call for the
  portfolio, not for this repo.
- The **PyTorch training path** removal (§4 row 4) changes what `webtrainer-harness` can drive; the
  replacement is the Rust core's trainer, and the harness's own tests decide how it lands.
- **`modelfold/src/cast/phasefold/*`** (10 modules) may be the phase-fold law that apeiron's
  `learn/fold/*` also implements; that needs a reading, not a decision.

## 6. The modelfold pass (2026-11-24) - what the reading changed

**`modelfold` is not "one repo left to do".** Reading each accused file gave four verdicts, and three
of my earlier ones were wrong again:

| file | what it does | verdict |
|---|---|---|
| `foldtrain::solve_spd` | the crate's declared single SPD-solve surface | **was** a local Cholesky -> now `apeiron::learn::solve::chol::chol_solve` |
| `auto::dual::ridge_solve` | ridge over an f64 design | **was** a second Cholesky -> now that surface |
| `bin/harness.rs::inv_ridge` | `(G + λI)⁻¹` | **was** a hand-rolled Gauss-Jordan -> now that surface |
| `quant::cholesky_upper` | GPTQ's error-feedback factor, the **upper factor of `H⁻¹`** | **was** local -> now `apeiron::learn::solve::inv::inv_factor_upper` |
| `cast::heads::ridge` | folds through `LinearFold` | **not a duplicate** - it is already this crate's surface |
| `src/tokenizer.rs` | a **BPE reader for foreign `tokenizer.json`** (HuggingFace artifacts, lifted through wirefold's JSON parser) | **not a duplicate** - structurally a different job from the `tokenizer` crate's learned count fold |
| `cast/{ngram,lloyd,quantize}` | the corpus casters (codebook / n-gram / grid encoding) | **not** the `tokenizer` crate's law; they are the cast layer |

**The one item left in modelfold**: `foldtrain::cholesky` returns a **raw lower factor `L`** of `H`.
The core exports a solve and the factor of the *inverse*, but no raw factor - so this one needs a
`pub fn chol_factor` in `apeiron::learn::solve::chol` (wrapping the existing internal `factor_scaled`
+ `equilibrate`, with a test asserting `L·Lᵀ = A`). That is an apeiron change, then a one-line
delegation here.

**Where the work actually is:** `modelfold` PR #27 (four factorisations -> the core) and this repo
(`webtrainer-core`, `webtrainer-wasm`, and the deleted PyTorch training half). The tokenizer is a
separate repo with a separate job, and the two tokenizers are not copies of each other.

## 7. Correction: the tokenizer reader moved

I recorded above that modelfold's `src/tokenizer.rs` was "not a duplicate, so it stays where it is".
That was the wrong call. It is not a *copy* of the count fold - true - but "text to ids" is one home,
and the home is the `tokenizer` crate. It moved there as `artifact` (1,509 lines, one public type),
and modelfold now depends on `webfold-ai/tokenizer` at `5131052` and re-exports, with its own public
API unchanged.

The two types stay two types, and that is the structural distinction worth keeping:

| | `tokenizer::Tokenizer` | `tokenizer::artifact::Tokenizer` |
|---|---|---|
| what it is | the count fold: context -> next-token counts | a reader for a **foreign** vocabulary |
| where the vocabulary comes from | counting a corpus | `tokenizer.json` (byte-level BPE / cl100k `Split` / SentencePiece byte-fallback) or GGUF metadata |
| cost per token | a fixed number of table probes | merges by rank, per the artifact's own rules |
| what it is for | our own models | running somebody else's |

Gates: tokenizer crate `cargo test` **14 passed, 0 failed** (+1 doc test); modelfold `cargo build
--lib` Finished; `cargo test --lib tokenizer` 1 passed.

## 8. What I was not mentioning (measured 2026-11-24, third pass)

Evidence is the **ref count to the owner** in each file: 0 means the file does not call the
primitive's home at all, so whatever it does, it does with its own arithmetic.

| duplicate | where | refs to owner | what it does (the structural role) | where the primitive belongs |
|---|---|---|---|---|
| **SIMT / GPU kernels** | `modelfold/src/simt/{dp4a,gemv,superblock}.rs`, `src/simt_nn.rs` | **0 / 0 / 0 / 0** | the integer-dot (DP4A) chart GEMM, the float-carrier GEMM family, the row-tiled SUPERBLOCK kernels, and the transformer forward's glue | `apeiron::gpu::kern` (gemm), `gpu::limb` (DP4A), `gpu::nn` (fwd/attn/train). **The largest duplicate in the portfolio, and I had not named it once.** |
| **byte-level BPE** | `apeiron/src/format/bpe.rs` | n/a - it is *in* the core | "Byte-level BPE tokenizer for the served Qwen/GPT-2-family checkpoints" | `tokenizer::artifact`. A tokenizer inside the core is a duplicate of the tokenizer repo, whoever wrote it |
| **the tokenizer stage** | `modelfold/src/cast/quantize.rs` | 0 | "The tokenizer stage - a closed-form replacement" | `tokenizer` |
| **the forward** | `peregrine/serving/peregrine/src/serve/model/{attn,forward,matvec,kvpool}.rs`, `shared/modeling/src/{rope,sampling,native_model}.rs` | attn 2, forward 0, matvec 21, kvpool 0, rope 0, sampling 0, native_model 0 | the CPU f64 reference forward, RoPE, the projection dispatch, the delta-gather KV pool, the tch-free model path | `apeiron::engine` (the exact forward) + `gpu::nn`. **Serving may keep its entry point; it may not keep its arithmetic.** |
| **per-matmul Gram** | `peregrine/serving/peregrine/src/serve/model/calib.rs` | 0 | GPTQ/merge CALIBRATION: the per-matmul input Grams | `apeiron::learn::gram::gram_fold_i8` / `learn::solve::syrk::wsyrk` |
| **safetensors reader** | `peregrine/serving/peregrine/src/serve/model/tensors.rs`, `shared/modeling/src/safetensor_utils.rs` | 1, 0 | the container reader and the f16/bf16 load-time numerics | `apeiron::format` (one container reader) |
| **Q1_0 sign code** | `peregrine/serving/peregrine/src/serve/model/q1.rs` | 0 | the one-bit sign code, `QK1 = 128`, packer and row dots | `apeiron::learn::onebit_bits` |
| **GPTQ / nanoquant** | `modelfold/src/quant.rs` | 3 (partial) | the weight packers: ternary/GPTQ, q4/q2 charts, superblock | `apeiron::learn::fold::fit` (the GPTQ-E8 transfer) + `learn::nanoquant` |

**The order to fix them in** (largest duplicated arithmetic first, and each keeps its role):

1. `modelfold/src/simt/*` + `simt_nn.rs` -> `apeiron::gpu::{kern,limb,nn}`;
2. `apeiron/src/format/bpe.rs` -> `tokenizer::artifact`, and the core depends on the tokenizer crate;
3. `peregrine`'s forward (`attn`, `forward`, `matvec`, `kvpool`, `rope`, `sampling`, `native_model`) -> `apeiron::engine` + `gpu::nn`;
4. `calib.rs` -> `gram_fold_i8` / `wsyrk`; `q1.rs` -> `onebit_bits`; `tensors.rs` -> `format`;
5. `modelfold/src/quant.rs` -> `learn::fold::fit` + `nanoquant`.

**The one honest caveat**: a ref count of 0 proves a file does not *call* the owner; it does not alone
prove the file is a copy. Each row above was read at least to its module header, and the rows where I
had read further are marked. The rows I have not read line-by-line are the forward (`forward.rs`,
`kvpool.rs`) and `quant.rs` - read them before moving, or the move is a guess.

## 9. Done since §8 (with the numbers)

| primitive | removed from | replaced by | evidence it was a copy |
|---|---|---|---|
| SIMT kernel layer | `modelfold/src/simt/{superblock,dp4a,gemv}.rs` - **~5,250 lines** | `pub use apeiron::gpu::simt::*` | identical module docs; superblock 2039 vs 2163 lines, dp4a 1687 vs 1687, gemv 1527 vs 1541 |
| byte-level BPE | `apeiron/src/format/bpe.rs` - **1,266 lines** | the `tokenizer` crate's `artifact` module | **no users in any of our trees**; a tokenizer inside the core is the tokenizer repo's job |
| foreign-tokenizer reader | `modelfold/src/tokenizer.rs` - **1,509 lines** | `tokenizer::artifact` (dep at `5131052`) | one home for "text to ids", two types because two laws |
| SPD solve / ridge / inverse / upper factor | `foldtrain::solve_spd`, `dual::ridge_solve`, `harness::inv_ridge`, `quant::cholesky_upper` | `chol_solve`, `inv_factor_upper` | four local factorisations, one of them a Gauss-Jordan |

**Gates**: apeiron `cargo build --lib` Finished; tokenizer `cargo test` 14 passed + 1 doc test; modelfold
`cargo build --lib` Finished, `cargo test --lib` 1039 passed with 3 failures of which **two fail at base
too** and the third (`artifact_roundtrip`) **passes in isolation** (a fixed `target/` path shared with
another test) - so no regressions.

**Corrected again by reading, not by name**: `peregrine/serve/model/q1.rs` is a *packer and row-dot* for
`Q1_0`, while `apeiron::learn::onebit_bits` is *bit-budget accounting* (`bits_sign`, `total_bits`) - two
different questions, **not a duplicate**. The §8 row was wrong.

## 10. The five items, settled (2026-11-24, final)

| # | item | outcome | evidence |
|---|---|---|---|
| 1 | peregrine's forward -> `apeiron::engine` + `gpu::nn` | **not a swap - a port** | `forward.rs` is a deliberate **CPU f64 reference** (the control the engine is checked against); `matvec`/`attn` are the serving dispatch. Moving them means apeiron grows a *serving* forward, which is a design decision, not a deletion |
| 2 | `calib.rs` Gram -> `gram_fold_i8`/`wsyrk` | **done** | `accum_gram` now calls `apeiron::learn::solve::syrk::wsyrk` with a power-of-two scaling and its square undone; `cargo build -p peregrine` Finished (1m10s); `cargo test -p peregrine --lib` **113 passed, 4 failed** - and the **same four fail with the change reverted**, so they are pre-existing |
| 3 | `tensors.rs` + `safetensor_utils.rs` -> `apeiron::format` | **not a duplicate** | apeiron has **no safetensors reader** (one doc mention, `gpu/nn/spec.rs:795`); these files are the only implementation. The move would be the reverse - apeiron gaining a reader - which is a decision, not a dedup |
| 4 | `modelfold/src/quant.rs` -> `learn::fold::fit` + `nanoquant` | **not a swap - a port** | the two APIs answer different questions: `fold_fit` is the *transfer* pipeline (GPTQ-E8 + the `c`/`r`/`d` refit over a Hessian), while `quant.rs` exposes the *packers* peregrine calls (`gptq_ternary`, `gptq_affine`, `round_ternary`, the carriers). Same primitive family, different entry points |
| 5 | `foldtrain::cholesky` -> the core's factor | **done** | `apeiron::learn::solve::chol::chol_factor` added (`L·Lᵀ = A` as its test, passing), published at apeiron `30b8948`; modelfold pins that rev and delegates; `cargo build --lib` Finished |

**So of the five: two were real and are done, two are not swaps at all, and one is not a duplicate.**
That is the answer, and it is the one the measurements give - not the one the list promised.

**The lesson this pass kept re-teaching**: a ref count of 0 proves a file does not *call* the owner. It
does not prove the file is a copy. Of the rows I accused across these passes, **six** turned out to be
call sites, adapters, or different jobs (`decider.rs`, `native_tokenizer.rs`, `sha256.rs`, the serving
`carrier` files, `q1.rs`, `cast::heads::ridge`), and three were genuine (`simt/*`, `format/bpe.rs`,
`tokenizer.rs`). Reading first is not optional, and "the same name" is not evidence.


## uzu (trymirai/uzu, MIT, Copyright (c) 2025 Mirai Tech Inc.)

Upstream commit taken: `c8b1acda666bf4fed15c3b0efe3e55d0fd3af074` (read and forked on the build
box 10.0.63.10).

**Taken as code** — `crates/uzu-engine-macros` → `webtrainer/serving/peregrine/crates/pgn-uzu-macros`
(the kernel variant DSL: `#[kernel]`, `#[gpu_type]`, `#[uzu_config]`/`#[uzu_config_abstract]`,
`#[uzu_test]`/`#[uzu_bench]`), with upstream's per-variant expansion made conditional so it does
not depend on uzu's Slang/Metal build script.

**Taken as structure, read on the box (not as code)** — the `encodable_block` abstraction
(`transformer`, `mixer/attention`, `mlp/moe`, `residual`, stream ops, `linear`, `weaver`) and the
generated `Any*` config algebra. Three readings, with receipts:

1. **Weaver selection semantics** (`encodable_block/weaver.rs`, `weaver_layer.rs`): `top_children`,
   `top_children_with_prune_noise` and `frontier_select` are a STRUCTURED selection over a
   frontier buffer (`frontier: B::GlobalGpuBuffer`), not a plain top-k. It therefore does NOT map
   onto the Qwen3.5/3.6 softmax top-k contract our served path implements; it is a candidate only
   for structured-expert models.
2. **Expert-weight placement** (`GlobalBufferCpuGpu` in `safetensors.rs`, `encodable_block/mlp/moe.rs`,
   `engine/language_model/stream/stream.rs`): a CPU/GPU buffer duality — the same SSD+RAM+VRAM
   residency question our expert cache has to answer (llama.cpp's `-ncmoe` is a STATIC split, so
   the cache is ours to build), not a ready-made tiering.
3. **Matmul scheduling** (`backends/common/kernel/matmul/{routing.rs,plan}`): the scheduling our
   GEMM planning is compared against.

**Refused** — uzu-engine's GPU backends and shader toolchain (Metal, Slang, Slang-Vulkan,
WebGPU/naga, clang-ast), `crates/legacy`, the apps, the dependency chain, and uzu-engine's
MoE/weaver CODE (ours is authoritative: `apeiron::src/gpu/nn/moe.rs`,
`apeiron::src/engine/ops/moe.rs`, `serving/peregrine/src/serve/model/moe.rs`). The router-bias
rule stays ours: the bias steers SELECTION and must never enter the mixture weight.

**Licence evidence** — `serving/peregrine/crates/LICENSE.uzu` is upstream's MIT licence file
unchanged; every copied file carries an SPDX header with
`Copyright (c) 2025 Mirai Tech Inc.` and `SPDX-License-Identifier: MIT`; the provenance row is in
`serving/peregrine/crates/UPSTREAM.md`.

---

## MSA (arXiv:2603.28764) — item 358

Cayco-Gajic and Pellegrino, "Geometry-aware similarity metrics for neural representations on
Riemannian and statistical manifolds", arXiv:2603.28764v2, 7 Nov 2026 (NeurIPS 2026 Oral).
A reading, not an adoption: no code and no benchmark was taken, and the paper's code is not
available yet. The full reading is `webfold-research` `docs/RESEARCH-MSA-2603.28764.md`; the
design in this stack is `apeiron` `docs/design/msa-pullback-metric.md`.

| our take | the paper's section | taken / not taken / correspondence-only | why |
|---|---|---|---|
| the pullback metric `G(p) = J(p)ᵀJ(p)` of a hidden state, as a Gram | §2, p.4; App. A1.8, p.25 | **correspondence-only** | our `deltanet_chunk` (`serving/peregrine/src/serve/model/deltanet.rs:358`) is the forward state map; the Gram of its Jacobian w.r.t. the input is not computed |
| the spectral ratio `sqrt(1 − λ_m/λ_1)` of a pencil `(G, G′)` | Definition 2.1, p.4 | **correspondence-only** | `top_eigh` (`apeiron` `src/learn/solve/eig.rs:840`) gives the top spectrum of ONE matrix, the cone diagnostic (`serving/peregrine/src/serve/decider.rs:23, 619`); there is no pencil solve |
| the `T² = S¹ × S¹` torus delayed-copy task | §3.2, p.7-8; App. A3.3, p.33-34 | **correspondence-only** | our served architecture is a DeltaNet/attention/MoE mix, so the linear-recurrence part is the paper's model class, but the paper's models are dense and `n = 100` |
| the Jacobian of the representation w.r.t. input coordinates | §2, p.3-4 | **not taken** | no JVP/VJP surface in the serving forward; the backward in `apeiron` `src/learn/grad/model.rs:651` is a scalar-loss gradient for the attention schedule |
| Fisher-Rao metric of a statistical manifold and its MSA | §3.3, p.9-10 | **not taken** | nothing in this stack is a probabilistic model over a parameter manifold; the Cramér-Rao link is a formal lemma in `apeiron`'s proof corpus, not an estimator |
| the formulation of RBF-CKA through the pullback metric | App. A1.7, p.22-25 | **not taken** | our CKA/RSA comparisons are harness-level, and this would be a separate derivation |
| the `O(ε)` stability bound for the MSA estimate | Prop. A4, App. A1.6, p.21-22 | **correspondence-only** | our exactness story is Q32.32 with stated discrepancy bounds (the `delta_head_chunk` law); same purpose, different object |
