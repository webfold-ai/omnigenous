# Calculon: what to adopt, lift, recreate, skip

Researched 2026-10-24. Upstream read from a shallow clone (never executed). Our side read from local checkouts. Claims I could not verify are marked **[UNVERIFIED]**.

Vocabulary used in the verdicts:
- **ADOPT** = use the upstream artifact as is (data, golden numbers).
- **LIFT** = port the algorithm and constants nearly line for line into Rust, with an attribution header (licence permits).
- **RECREATE** = write fresh in our idiom, taking only the idea.
- **SKIP** = leave it.

---

## 1. Licence, provenance, citations

**What it is (verified).** A Python analytical performance model for transformer LLM *training*, plus a search over parallel execution strategies. It is not "Stanford-style". The authors are Mikhail Isaev and Richard Vuduc (Georgia Tech) and Nic McDonald and Larry Dennison (NVIDIA). It was built for hardware/algorithm co-design. The repo lives under the `calculon-ai` GitHub org, not NVIDIA's.

| Item | Finding |
|---|---|
| Repo | `github.com/calculon-ai/calculon`, cloned at `caa4b11f8fe1fee3ba57adaacb7590d7deabd053` ("Add inputs/output to stats", 2024-02-22). The default branch has had no commits since then. |
| Package | `calculon/__init__.py` says `__version__ = '0.1.0'`. `setup.py` has `install_requires=[]`. `psutil` is imported by the search commands but not declared. |
| Licence | **Apache-2.0**. `LICENSE` is the full text and ends with "Copyright [2022] [Michael Isaev, Nic McDonald]". Every `.py` file carries the Apache header. |
| NOTICE | `NOTICE` reads "Calculon - Co-design for large scale parallel applications / Copyright 2022 Michael Isaev, Nic McDonald / All rights reserved." The "All rights reserved" wording is stray. The grant in `LICENSE` and the file headers governs. |
| Decision | Lifting is permitted. For any lifted file or table we do three things and no more. (1) Keep the upstream copyright/attribution header on the lifted file. (2) Add a `NOTICE` entry carrying upstream's NOTICE text. (3) Mark modifications ("Rust port, modified"). No fork-and-follow. We do not track upstream, which is dormant. |
| Our licence | `webtrainer-harness/Cargo.toml` is `MIT OR Apache-2.0`. The new crate `llm-perf-model` will be **Apache-2.0 only**, so the lifted portions are not relicensed under MIT. |
| Citation (primary) | M. Isaev, N. McDonald, L. Dennison, R. Vuduc, "Calculon: a Methodology and Tool for High-Level Co-Design of Systems and Large Language Models", SC '23. DOI 10.1145/3581784.3607102 (README link). |
| Citation (secondary) | Isaev, McDonald, Vuduc, "Scaling Infrastructure to Support Multi-Trillion Parameter LLM Training" (OpenReview `rqn2v1Ltgn0`, listed in README). |
| Validation source | S. Korthikanti et al., "Reducing Activation Recomputation in Large Transformer Models", arXiv 2205.05198. This is the Megatron-on-Selene paper whose numbers are hard-coded in `calculon/llm/validation.py`. |
| Parameter formula | `Llm.Application.num_parameters` cites Narayanan et al., SC'21 (Megatron-LM scaling), Eq. 2. |
| Follow-ups (secondhand) | arXiv 2506.15006 "Scaling Intelligence: Designing Data Centers for Next-Gen Language Models". Per the WebFetch summary it extends Calculon to MoE, expert parallelism and SwiGLU, and claims "within 10%" and "±10%" (Selene A100 for the original; Mistral on 64 H100 for the extension). It says details are in a separate paper that I did not find. arXiv 2410.00273 (per a search snippet) adds NVS-domain size, GPU placement and 2D tensor parallelism. **[UNVERIFIED]**: I read neither paper in full. The ACM PDF returned 403, so I have no first-hand numbers from the SC'23 paper. |

**Commands (corrected).** There are no commands named `optimal-execution`, `run` or `stats`. From `calculon/llm/*.py` and `calculon/version.py`, the `NAME`/`ALIASES` pairs are:

| Command | Alias | File | Does |
|---|---|---|---|
| `llm` | none | `llm/runner.py` (`Runner`) | One calculation: `llm <app.json> <exe.json> <sys.json> <stats.json\|->` (`-l` adds per-layer rows, `-p` writes the peers file). |
| `llm-optimal-execution` | `loe` | `llm/optimal_execution.py` (`OptimalExecution`) | Search: `<app> <num_procs> <max_batch> <dtype> <sys> <out.json\|csv>`, with `-t` top-n, `-m` mbs-break, `-f` fused-activation mode, `--no-tp-overlap`, `--no-dp-overlap`, `-c` cpus. |
| `llm-all-executions` | `lae` | `llm/all_executions.py` (`AllExecutions`) | The same enumeration, dumping every feasible run to CSV for plotting. |
| `llm-validation` | `lv` | `llm/validation.py` (`Validation`) | Three published-number checks: `seqsel_fig1`, `seqsel_fig7`, `seqsel_tab5`. |
| `llm-parameter-calculator` | `lpc` | `llm/parameter_calculator.py` | Parameter count from an application JSON. |
| `version` | `v` | `version.py` | Prints the version. |

"Stats" is the JSON returned by `Llm.get_stats_json`. Its field list is `Llm.get_stats_fields()` at `llm.py:417`.

**Published validation accuracy.**
- **Repo.** `Validation` compares against numbers transcribed from arXiv 2205.05198. Fig 1 covers parameter+optimizer and activation GiB for megatron-22B, gpt3-175B, turing-530B and megatron-1T, each with and without sequence parallelism plus selective recompute. Fig 7 covers relative activation memory across `none/seq/sel/seqsel/full`. Tab 5 covers end-to-end batch time. The Table 5 targets are 22B full 1.42 s and seqsel 1.10 s; 175B 18.13/13.75; 530B 49.05/37.83; 1T 94.42/71.49. The repo prints average and max percent error but **ships no expected-output file**. I did not run it, so I cannot give the percent errors first-hand. **[UNVERIFIED]**
- **Claim.** Secondhand, via arXiv 2506.15006: the original Calculon is "±10%" of real performance on Megatron 22B/175B/530B/1T on A100 Selene. **[UNVERIFIED]** against the SC'23 text.
- **Coverage.** Only one hardware family (A100, NVLink8 plus IB) and only dense GPT-style Megatron models were validated. Nothing covers H100/L4/T4/MI300X, sub-1B models, or non-Megatron stacks (torch FSDP, DisTrO).

---

## 2. What the tool models and how

All paths are under `calculon/`.

### 2.1 Specs

**System JSON** (`system.py` `System`; shipped `systems/a100_80g.json`, `a100_80e.json`, `h100_80g_nvl8.json`). Required top-level keys are `matrix`, `vector`, `mem1`, `mem2`, `processing_mode` and `networks`.
- **`matrix`/`vector`** (`processor.py` `Processor`): per datatype, `tflops` plus a `gflops_efficiency` step table of `[op_gflops, eff]` pairs, strictly descending. For example, the A100 matrix engine is 312 TFLOPS at 0.95 for ops of at least 128 GFLOP, 0.9 for at least 16, 0.6 for at least 1, and 0.1 below. `Processor.throughput = peak × efficiency(op_flops)`.
- **`mem1`/`mem2`** (`memory.py` `Memory`): `GiB`, `GBps` and an `MB_efficiency` step table by transfer size. `mem1` is HBM. `mem2` is the offload tier (host or CXL), 512 GiB at 32 GB/s in the A100 file. `mem2.GiB = 0` disables offload.
- **`processing_mode`** (`System.get_processing_time`): `roofline` gives `max(flop_time, mem_time)`. `no_overlap` gives their sum. The shipped systems use `no_overlap`, which is pessimistic per kernel.
- **`networks[]`** (`network.py` `Network`): ordered tiers, each with `bandwidth` (GB/s), `efficiency`, `size` (max group), `latency`, `ops`, `must_be_filled` and `processor_usage`. `ops` holds a `[scalar, offset]` pair for each of `p2p`, `reduce_scatter`, `all_gather` and `all_reduce`. The cost is `Network.time = latency + op_size·scalar·(1 + offset/comm_size) / (bw·eff)`.
  - Example: `all_reduce` is `[2.0, -1]` on NVLink, which is the ring factor 2(n-1)/n. `all_gather` and `reduce_scatter` are `[1.5, -1]` there.
  - `processor_usage` is the fraction of compute stolen by driving communication. It slows overlapped compute by `1/(1-usage)`.
  - `check_network_assignments` in `llm.py` rejects a strategy whose group does not fit a tier (`size`) or leaves a `must_be_filled` tier partly empty.

**Application JSON** (`Llm.Application`, `llm.py:31`, models under `models/`). Keys are `hidden`, `feedforward`, `seq_size`, `attn_heads`, `attn_size` and `num_blocks`. There is no vocab size, no KV-head count, no gated-MLP flag and no MoE field. `num_parameters()` hard-codes a 51200 vocabulary.

**Execution JSON** (`Llm.Execution`, `llm.py:54`, 23 required fields, enforced as an exact key set by `from_json`):
- **Counts:** `num_procs`, `tensor_par`, `pipeline_par` and `data_par`, with the invariant `num_procs == tp·pp·dp`.
- **Network assignment:** `tensor_par_net`, `pipeline_par_net` and `data_par_net`, each an index into `networks`.
- **Batch:** `batch_size` (global) and `microbatch_size`.
- **Numerics and kernels:** `datatype` (`float8/float16/bfloat16/float32`), `fused_activation` and `attention_type` (`multihead` or `multiquery`).
- **Recompute:** `activation_recompute` (`full`, `attn_only`, `none`) and `seq_par_ag_redo`.
- **Schedule:** `pipeline_interleaving`.
- **Sharding and offload:** `optimizer_sharding`, `weight_offload`, `activations_offload` and `optimizer_offload`.
- **TP communication:** `tensor_par_comm_type` (`ar`, `p2p_rs_ag`, `rs_ag`) and `tensor_par_overlap` (`none`, `ring`, `pipe`).
- **DP and mode:** `data_par_overlap` and `training`.

### 2.2 Execution model of one transformer block

`Llm._build_attn_block` and `_build_mlp_block` (`llm.py:638`, `:901`) build a list of `Layer` objects from `layers.py`:
- **Attention:** Fork, LayerNorm, TPComm (the TP "f" op), Q/K/V `Linear`, `BatchMatMul` for QK^T, `SoftMax`, `DropOut`, `BatchMatMul` for PV, the output projection as `LinearOverlapped`, TPComm ("g"), `DropOut` and a residual `ElementWise`.
- **MLP:** Fork, LayerNorm, TPComm, `Linear` (h→ff), `GeLU`, `Linear` (ff→h) via `LinearOverlapped`, TPComm, `DropOut` and a residual `ElementWise`. This is a 2-matrix GELU MLP. SwiGLU is not modeled.
- **FLOP model** (`layers.py`):
  - `Linear`: fw = agrad = wgrad = `2mnk`.
  - `BatchMatMul`: fw = `batch·2mnk`, agrad = twice that.
  - `LayerNorm`: 9/14/7 per element for fw/agrad/wgrad.
  - `GeLU`: 8/13 per element.
  - `SoftMax`: 5/8 per element.
  - Adam: `Layer.get_optim_step_flops` = 11 per weight-grad element.
  - Bytes per op: inputs + outputs + weights times `bytes_per_element`.
- **Time per op** (`Layer.compute_processing_time`): `get_processing_time(flops/(peak·eff(flops)), bytes/(bw·eff(bytes)))`. Matrix-engine layers use `sys.matrix`. Everything else, including the optimizer, uses `sys.vector`.
- **Memory per layer:** `get_weight`, `get_activation`, `get_weight_grad` (low-precision, divided by DP when sharded), `get_activation_grad`, and `get_optimizer`. The last is an fp32 master copy plus two fp32 moments, divided by DP when sharded.

### 2.3 Parallelism and optimizations

| Feature | Where | How it is modeled |
|---|---|---|
| Tensor parallel | `TPComm`, `LinearOverlapped` (`layers.py`) | The 3 comm types are `ar` (all-reduce), `rs_ag` (reduce-scatter plus all-gather, which implies sequence parallelism), and `p2p_rs_ag`. Per-layer comm bytes and times are split into a *baseblock* and an *edgeblock*. The edge block sits at a chunk boundary and carries the p2p form. `ring`/`pipe` overlap tiles the GEMM against its collective and computes exposed communication from `net_tile - flop_tile_slowed`. |
| Sequence parallel | `Execution._sequence_par = (comm_type == 'rs_ag')` | LayerNorm/Dropout activations shrink by TP. `seq_par_ag_redo` re-gathers instead of storing. |
| Pipeline parallel | `Llm.compile` and `_compute_batch_stats` | 1F1B schedule. `bubble_time = (pp-1)·chunk_time + extra_interleaving_bubbles·chunk_time - bubble_reduction_time`. Interleaving divides the bubble. Uneven block counts are handled via `_bubble_reduction_blocks`. PP sends p2p activations of size `batch·seq·hidden` (divided by TP under `rs_ag`). |
| Data parallel | `_compute_batch_stats` (about `llm.py:1695` on) | One all-reduce per block of weights. With optimizer sharding it becomes reduce-scatter plus all-gather. `data_par_overlap` hides it behind backward of the next chunk. It cannot overlap memory accesses, and cannot overlap TP when both sit on one network tier. DP/PP collisions on one tier are counted. |
| Recompute | `_build_*_block`, `_block_re_*` stats | `full` rebuilds everything and stores only a checkpoint per block. `attn_only` is selective recompute. `none` stores all activations. |
| Optimizer sharding | `Layer.shard_optimizer` | Divides optimizer state *and* low-precision grads by DP. That is ZeRO-1 plus gradient sharding. Weights are never sharded, so there is **no ZeRO-3/FSDP**. |
| Offload tiers | `weight_offload`, `activations_offload`, `optimizer_offload` | Offload traffic runs over `mem2` and is hidden behind block time. Only the excess is charged (`*_offload_overhead = max(0, offload_time + mem_time - block_time)`). Required-bandwidth outputs: `get_act_offload_bw_req` and siblings. Needs at least 3 blocks per processor. |
| Memory capacity | `_get_mem_cap_reqs`, `_check_mem_caps` | Tier-1 = weights + activations + checkpoints + weight grads + optimizer + one block of activation grads. Moved to tier-2 under offload. Exceeding capacity raises `Llm.Error`, which the search counts as "bad". |
| Inference | `training=False` | Only drops backward, optimizer and recompute and runs the forward over `seq_size` tokens. **There is no autoregressive decode and no KV cache.** (grep for `kv`/`inference` in `llm.py` finds only comments.) |
| Not modeled | greps over `llm.py`/`layers.py` | MoE or experts, SwiGLU/gated MLP, GQA (only MHA and MQA), FlashAttention (only `fused_activation`), embeddings and LM head compute (only the parameter count includes them), rotary embedding, loss, data loading, checkpointing, stragglers, failures and local-SGD/DiLoCo/DisTrO-style sparse sync. |

**Time assembly** (`Llm.get_total_time`):
`total = fw + bw + optim + fw_offload_overhead + bw_offload_overhead + recompute + exposed_recomm + bubble + exposed_tp + exposed_pp + exposed_dp`. `get_sample_rate = global_batch / total_time`, so the "step" is one global batch. Efficiencies:
- `get_compute_efficiency`: ideal matrix-peak time over compute time.
- `get_system_efficiency`: compute time over total time.
- `get_total_efficiency`: ideal time over total. This is an MFU-like number against matrix peak, counting fw, agrad, wgrad and optimizer FLOPs but not recompute.

### 2.4 Strategy search (`OptimalExecution.search`, `optimal_execution.py`)

Exhaustive enumeration, parallelised by `multiprocessing.Pool` over `(tp, pp, dp, ppint, batch, recompute, optimizer_sharding, tp_comm_type)` tuples.
- **Candidate generation:**
  - tp comes from `Llm.get_all_tensor_parallelisms`: divisors of `num_procs` that also divide `hidden` and `attn_heads`.
  - pp comes from `get_all_pipeline_parallelisms`: divisors with `num_blocks % pp == 0`. This excludes the uneven-blocks case that `compile` itself supports.
  - Batch size is the largest multiple of dp up to `max_batch_size`, not a free variable.
- **Inner loops:** ag-redo, dp overlap, tp overlap, three offload flags (only if `mem2` exists), fused activation, valid microbatch sizes (divisors of the local batch whose `mbs·seq` divides by tp), and the TP/PP/DP-to-network assignment (`num_nets^3`).
- **Scoring:** compile, run, and keep the top-N by `sample_rate`. Failures are counted as bad.
- **Hard-coded:** `attention_type: 'multihead'`.
- **Cost:** README says about 1 minute to search Turing-530B on 5128 A100s, multi-process. Per-evaluation cost is pure Python float arithmetic.

---

## 3. Mapping: upstream capability to our platform

Our side today, as read:
- `webtrainer-harness/src/costmodel.rs`: `roofline_ceiling_seconds` (single kernel, 6-row `HW` table L4/T4/A100-80GB/H100/B200/MI300X), `estimate_arm`/`arm_seconds` (`est_seconds` or `training.total_steps × sec_per_step`), `check_budget` (flat `SAFETY_FACTOR = 1.5`), `metered_usd`.
- `pricing.rs`: `PriceBook` and `Rate`, with Modal and Verda tables.
- `spec.rs`: `Training { total_steps, sec_per_step }` and a strict YAML schema.
- `record.rs`: `RunRecord` with `in_container_s`, `metrics`, hardware, `command`, `git_sha`. Content-addressed.
- `saga.rs`: maps a job to a saga envelope. A saga worker will reject it today because `ProviderKind` has no compute-job variant (harness README).

No model, strategy, memory-fit or communication model exists anywhere on our side. `sec_per_step` is typed in by a human. `docs/SCALING.md` uses a hand "6ND FLOPs at 40 percent utilisation" estimate for the 100M-byte rung and says "the first metered run decides".

| # | Upstream capability (file / symbol) | Ours today | Gap | Verdict | Lives in | Effort |
|---|---|---|---|---|---|---|
| 1 | Per-layer FLOP/byte model, fw/agrad/wgrad/optim (`layers.py`: `Linear`, `BatchMatMul`, `LayerNorm`, `GeLU`, `SoftMax`, `DropOut`, `ElementWise`, `Fork`) | None; only `costmodel.rs::roofline_ceiling_seconds` for one kernel | The whole model-level estimate | **LIFT** formulas and constants (the 9/14/7, 8/13, 5/8, 11 factors) | `llm-perf-model::layers` | M |
| 2 | Size-dependent efficiency curves (`Processor.efficiency`, `Memory.efficiency`) | `mem_eff`/`cmp_eff` scalar arguments, defaulting to nothing | Efficiency by op size is the calibration surface | **LIFT** | `llm-perf-model::system` | S |
| 3 | `processing_mode` roofline vs no_overlap (`System.get_processing_time`) | roofline `max` only | Missing the pessimistic `sum` mode | **LIFT** (one fn) | `system` | S |
| 4 | Network tiers and collective cost (`Network.time`, `ops` scalar/offset, `must_be_filled`, `processor_usage`) | Nothing; hosting-runtime has no comm model | All of it | **LIFT** | `llm-perf-model::network` | S |
| 5 | TP: ar/rs_ag/p2p_rs_ag, sequence parallel, ring/pipe overlap (`TPComm`, `LinearOverlapped.compute_processing_time`) | `shared/modeling/src/parallelism.rs` has `ParallelismConfig {dp, tp}` (execution only, no cost) | No cost model for the TP we can already run | **LIFT** | `llm-perf-model::tp` | M |
| 6 | PP 1F1B, interleaving, bubble (`Llm._compute_batch_stats`) | Nothing; webtrainer has no PP | Needed only for large-model rungs | **LIFT**, behind a feature flag | `llm-perf-model::pp` | M |
| 7a | Synchronous DP all-reduce / ZeRO-style sharding and overlap | Nothing | Needed for multi-GPU gradient arms | **LIFT** | `llm-perf-model::dp` | S |
| 7b | Decentralised sync (Peregrine/DisTrO, DiLoCo) | Execution exists: `OptimizerDefinition::Distro { compression_topk, compression_chunk, quantize_1bit }` (`shared/core/src/definitions.rs:356`). No cost model. | **Upstream cannot model this**: its DP term is a datacentre collective, not a WAN payload every N steps | **RECREATE** (new) | `llm-perf-model::sync_policy` | M |
| 8 | Recompute: full / attn_only / none, AG-redo | Nothing | Memory-fit and the 33% recompute FLOP tax | **LIFT** | `layers`/`strategy` | S |
| 9 | Offload tiers (`mem2`, weight/act/optimizer offload, required-BW outputs) | Nothing | Rare for our single-node cloud GPU jobs | **LIFT** in phase 2, low priority | `llm-perf-model::offload` | S |
| 10 | Memory accounting (`_get_mem_cap_reqs`, `get_weight_space`, `get_optimizer_space`, `get_act_space`) | Nothing; "will it fit" is discovered by OOM on a paid GPU | High-value guard | **LIFT**, then extend for vocab, GQA, SwiGLU | `llm-perf-model::memory` | S-M |
| 11 | Strategy search (`OptimalExecution.search`, `get_all_*_parallelisms`, `get_valid_*`) | Nothing | Pick `tp,pp,dp,mbs,recompute` per hardware | **LIFT** the enumeration, rewrite as pruned parallel search (§4.5) | `llm-perf-model::search` | S |
| 12 | `llm-all-executions` (dump all feasible) | Nothing | Needed for plots and calibration | **RECREATE** (`search --all`) | `search` | S |
| 13 | `llm` single run and stats JSON (`Runner`, `get_stats_json`) | `ArmEstimate`/`JobEstimate` (cost only) | Time/memory/MFU breakdown | **RECREATE** as our `Estimate` (§4.6) | `cost-estimate` | S |
| 14 | `llm-validation` targets (fig1, fig7, tab5) | No validation of any estimate | Golden tests | **ADOPT** the published numbers as test vectors (arXiv 2205.05198 is the source), **ADOPT** `validation/seqsel/**.json` as inputs | `llm-perf-model/tests/golden` | S |
| 15 | Application JSON and shipped models (`models/*.json`) | `LlamaConfig` in `shared/modeling/src/models/llama.rs` (hidden_size, intermediate_size, vocab_size, num_hidden_layers, num_attention_heads, num_key_value_heads, tie_word_embeddings) | Mapping; Calculon lacks vocab, KV heads, gated MLP, tied embeddings | **RECREATE** `ModelSpec`, `from_llama_config`. **ADOPT** the 13 model JSONs as reference data and test inputs. | `llm-perf-model::model` | S |
| 16 | System JSON and shipped specs (`systems/*.json`) | `HW` table in `costmodel.rs` (nominal HBM GB/s, TFLOPS, launch us) | No interconnect, no efficiencies, no capacity | **ADOPT** the file format (read upstream JSON as is, so we can import theirs), **RECREATE** our own specs seeded from the `HW` table, then calibrate | `llm-perf-model::system`, `systems/*.json` | S |
| 17 | `num_parameters` / `llm-parameter-calculator` | None | Trivial, but upstream's hard-coded 51200 vocab is wrong for us | **RECREATE** | `model` | S |
| 18 | Peers file (`Execution.get_peers_json`) | Nothing | Rank-to-group map for torch distributed | **SKIP** until a runner needs it | none | none |
| 19 | Embedding, LM head, loss compute and memory | Not in Calculon | Material for small models and big vocab (a 20M model's embedding is a large share) | **RECREATE** (new) | `layers` | S |
| 20 | GQA, SwiGLU, FlashAttention, tied embeddings, FP8 | Not in Calculon | Our actual model family is Llama (`llama.rs`: gate/up/down projections) | **RECREATE** (new) | `layers` | S-M |
| 21 | MoE | Not in Calculon (the 2025 follow-up adds it but isn't public as far as I found) | `shared/modeling/src/models/deepseek.rs` exists | **RECREATE** later | `model` | L |
| 22 | Inference: prefill/decode, KV cache | Not in Calculon (`training=False` is forward-only) | `ptyktos-gpumode` roofline exists in spirit (not on disk, see §5) | **RECREATE** later, as a separate `serve` module | `serve` | M |
| 23 | Calibration against measured runs | Not in Calculon (static JSON) | The core of making it believable | **RECREATE** (new, §4.7) | `llm-perf-model::calibrate` | M |
| 24 | Pricing | Not in Calculon (no dollars) | Our `PriceBook` already does it | Keep ours. Compose (§4.6). | `webtrainer-harness` | S |
| 25 | `scripts/` (3dplot, heatmap, find_huge, json_to_csv) | n/a | none | **SKIP** (matplotlib, Python) | none | none |
| 26 | `CommandLine` registry, argparse CLIs | `webtrainer-harness/src/main.rs` | none | **SKIP** (we add `plan`/`search` subcommands to our own CLI) | none | none |

**Why not just run Calculon.** The harness is "std plus hashtrinity, no Python, no serde, no clap" (README). The platform direction is Rust. Calculon is unmaintained since Feb 2024 and its model omits things we need (rows 7b, 19, 20). The Python source is under 5k lines and mostly stats plumbing (`llm.py` is 2388 lines, of which `get_stats_fields`/`display_stats`/debug logging are well over a third), so a Rust port is cheaper than a sidecar. The one place upstream still earns its keep is as an **offline oracle**. A human generates golden vectors once in a sandbox, we commit them with provenance, and CI never runs Python.

Rough size: the lifted core (layers, memory, TP/PP/DP assembly, network, search) is roughly 1,800 to 2,500 lines of Rust. That is my estimate, not measured.

---

## 4. Rust design: `llm-perf-model`

### 4.1 Placement and dependencies
- A standalone crate in the webtrainer repo beside the harness (`/home/user/webtrainer/llm-perf-model/`), with its own empty `[workspace]` like `webtrainer-harness/Cargo.toml`. License `Apache-2.0`.
- **No dependencies by default** (std only), because the harness avoids serde and clap. JSON and YAML I/O goes through a small `Wire` trait. Reuse `hashtrinity`'s surface when the crate is built inside the harness, and offer an optional `serde` feature for hosting-runtime consumers.
- The shared `Estimate` type lives in a micro-crate `cost-estimate`, also std-only. This keeps DTE-style estimators and the optimizer from depending on the perf model. `webtrainer-harness`, `llm-perf-model` and the other agents' components all depend on `cost-estimate`.
- Parallel search uses `std::thread::scope`. No rayon.

### 4.2 Module layout
```
llm-perf-model/
  src/
    system.rs     SystemSpec, Engine, EffCurve, Mem, NetTier, ProcMode      (Calculon system.py/processor.py/memory.py/network.py)
    model.rs      ModelSpec { hidden, ffn, layers, heads, kv_heads, head_dim, vocab, seq, mlp: Gelu|SwiGlu, tied_emb, moe: Option<_> }
    strategy.rs   Strategy (Calculon Execution fields) + SyncPolicy (new)
    layers.rs     Op cost: flops/bytes/params/acts per stage                  (layers.py)
    block.rs      build block, per-block stats                                (llm.py _build_*_block, _compute_block_stats)
    assemble.rs   TP/PP/DP/bubble/offload assembly, memory                    (llm.py _compute_batch_stats)
    search.rs     enumerate, prune, score                                     (optimal_execution.py)
    calibrate.rs  fit efficiency overlays from RunRecords
    golden/       tests only
  systems/        a100_80g.json (upstream, ADOPT), h100_sxm.json, ... (ours)
  models/         upstream 13 JSONs (ADOPT), llama-style ones (ours)
```

### 4.3 Core types (sketch)
```rust
pub struct SystemSpec {
    pub name: String,
    pub gpu_key: String,                    // joins PriceBook "cloud/gpu" and costmodel HW name
    pub matrix: Engine, pub vector: Engine, // per dtype: peak_tflops + EffCurve (descending gflops thresholds)
    pub mem1: Mem, pub mem2: Option<Mem>,   // GiB, GB/s, EffCurve by MB
    pub mode: ProcMode,                     // Roofline | NoOverlap
    pub nets: Vec<NetTier>,                 // bandwidth, eff, size, latency, ops{scalar,offset}, must_be_filled, processor_usage
    pub provenance: Provenance,             // source URL/date; "nominal" vs "calibrated(id)"
}
pub struct Strategy {
    pub tp: u32, pub pp: u32, pub dp: u32,
    pub tp_net: u8, pub pp_net: u8, pub dp_net: u8,
    pub global_batch: u32, pub micro_batch: u32, pub seq_len: u32,
    pub dtype: Dtype,
    pub recompute: Recompute,               // Full | AttnOnly | None
    pub tp_comm: TpComm,                    // Ar | P2pRsAg | RsAg(seq-par)
    pub tp_overlap: Overlap,                // None | Ring | Pipe
    pub pp_interleave: u32,
    pub opt_shard: OptShard,                // None | Zero1Grad (Calculon) | Fsdp   (Fsdp is new)
    pub offload: Offload,
    pub flash_attn: bool, pub fused_act: bool,
    pub sync: SyncPolicy,                   // Sync (Calculon) | LocalSgd{h} | Distro{topk,chunk,quantize_1bit,wan}
}
pub struct Optimizer { AdamW /*2 moments*/, Muon /*1 momentum*/, Distro /*delta + error feedback*/ }
```
`SyncPolicy::Distro` payload per step is about `numel/chunk × topk × (idx_bytes + val_bytes)`, with `val_bytes = 1/8` when `quantize_1bit`. This derives from `CompressDCT::compress` returning `(idx, val)` (`distro.rs:345`), and it is an assumption until measured. The WAN tier is a `NetTier` flagged `wan` with latency and jitter, and the model charges one exchange per outer step, overlapped with the next compute step if the system allows.

### 4.4 Extensions beyond Calculon (the "RECREATE" items)
Each is a test-gated increment with its own golden check (parameter counts against HF configs; FLOPs against `6·N·D + attention` closed forms):
1. **Vocab:** embedding lookup bytes, LM-head GEMM (2·b·s·h·V fw), logits and softmax-loss activation memory (b·s·V·bytes, which is large for small models), and tied-embedding parameter dedup.
2. **Llama-style block:** RMSNorm, SwiGLU (3 matrices: gate, up, down, as in `llama.rs`), GQA (`num_key_value_heads`), RoPE as vector flops.
3. **FlashAttention:** no `s×s` activation storage, same FLOPs, lower memory traffic.
4. **FP8, fp32 master/accumulator** variants and Muon/Distro optimizer state sizes.
5. **Overheads Calculon omits:** dataloader stall, checkpoint write every N steps, eval steps, startup (taken from `Rate.startup_s`), and a spot-preemption restart factor. Without these an analytic model is a lower bound, and the Estimate must say so (§4.6).

### 4.5 Search
Port `OptimalExecution.search` but prune. At our scale (1 to 64 GPUs, 20M to 7B parameters) the space is small and a straightforward `std::thread` split over `(tp, pp)` is enough. Pruning order, cheapest test first:
1. Divisibility (hidden, heads, kv_heads, blocks, `micro_batch·seq % tp`).
2. Network fit and `must_be_filled`.
3. Memory fit via closed-form sizes, before any time computation.
4. Lower bound: `ideal_flops / (np · peak)` already above the incumbent, so skip.
5. Full evaluation.

Return `Vec<Ranked<Estimate>>` ordered by step time, tie-broken by memory headroom. Expose `--all` (Calculon's `llm-all-executions`) and `--top-n`. The search is the *inner* loop: hardware is fixed, strategy varies.

### 4.6 One common `Estimate` type (crate `cost-estimate`)
The same type is produced by `llm-perf-model`, by a DTE-style estimator, and by a measured-record estimator, and consumed by the SkyPilot-style optimizer, `webtrainer-harness`, saga-planner and margin.

```rust
pub struct Band { pub p50: f64, pub lo: f64, pub hi: f64 }       // lo <= p50 <= hi; never NaN

pub struct Estimate {
    pub schema: u32,
    pub workload: WorkloadRef,        // model_id/hash, tokens_total or total_steps, global_batch, seq_len, dtype, optimizer
    pub resources: ResourceRef,       // gpu_key (matches PriceBook/HW), count, nodes, interconnect tier names
    pub strategy: Option<StrategyRef>,// digest + human summary "tp2 pp1 dp4 mbs8 rsag recompute=attn"
    pub step_s: Option<Band>,         // None when infeasible
    pub total_s: Option<Band>,        // steps*step_s + overheads
    pub tokens_per_s: Option<Band>,
    pub mfu: Option<f64>,             // against matrix peak, definition stated in provenance
    pub phases: Vec<(Phase, f64)>,    // Fw, Bw, Recompute, Optim, Bubble, TpExposed, PpExposed, DpExposed, Offload, Other
    pub link_s: Vec<(Tier, f64)>,     // time on each link regardless of overlap (Calculon get_*_comm_link_time)
    pub mem: MemEstimate,             // tier1/tier2 bytes by component, capacity, fits
    pub binding: Binding,             // Compute | MemBandwidth | Network(tier) | MemoryCapacity | Pipeline
    pub feasible: bool, pub infeasible_reason: Option<String>,
    pub usd: Option<UsdBand>,         // None until priced; filled only by the PriceBook stage
    pub provenance: EstimateProvenance,
}
pub struct EstimateProvenance {
    pub estimator: String,            // "llm-perf-model@0.1.0", "dte@..."
    pub method: Method,               // Analytic | Regression | Measured | Heuristic
    pub system_spec_sha: String, pub calibration_id: Option<String>, pub inputs_sha: String,
    pub confidence: Confidence,       // Uncalibrated | Calibrated{n, mape, bias} | Measured{n}
    pub assumptions: Vec<String>,     // e.g. "no dataloader stall", "NVLink8 tier assumed"
}
pub trait Estimator { fn estimate(&self, q: &Query) -> Result<Estimate, String>; fn name(&self) -> &str; }
pub struct Query { pub workload: WorkloadRef, pub resources: ResourceRef, pub strategy: Option<Strategy> }
```
Rules that carry over from the harness's existing principles:
- **Unknown stays unknown.** `Option`, never a default guess (costmodel.rs, pricing.rs docs).
- **Analytic means optimistic.** If `confidence == Uncalibrated`, `lo = p50` and `hi = 2.0·p50`. The factor 2.0 is my assumption, to be replaced by measured bias.
- **Pricing is a separate stage.** `PriceBook::gpu_rate` yields a `Rate`. `usd = Band × rate.usd_per_s × count + (rate.startup_s + rate.idle_s) × rate`. The perf model never sees money. If either the time or the rate is unknown, `usd` stays `None` and `check_budget` refuses, as it does today.

**How it feeds the harness `training` block.**
- The strict `Training { total_steps, sec_per_step }` in `spec.rs` stays valid for hand-typed values.
- Add an optional `perf:` sub-block, for example `training: {tokens: 1.6e9, perf: {model: models/llama-20m.json, system: h100_sxm, strategy: auto}}`.
- At `plan` time the harness calls the estimator, sets `sec_per_step = estimate.step_s.p50` and `total_steps = tokens / (global_batch · seq)`, and stores the `Estimate` in the `ArmEstimate.notes`. The existing `arm_seconds` path then continues unchanged.
- `check_budget` then uses `usd.hi` instead of the flat `SAFETY_FACTOR` when the estimate carries a band. `SAFETY_FACTOR` remains the fallback.

**margin.** `crates/margin/services/policy/src/proposal.rs` `ActionProposal.estimated_cost_worst_case` and `maximum_loss` take `Estimate.usd.hi`. `crates/margin/crates/spend_rule` `ToolCallCost.cost_usd_micros` takes the p50 in micro-USD as the *pre-flight* charge. The metered `RunRecord.usd_metered` replaces it afterwards, so the ledger holds estimate and actual side by side.

**saga.** Attach the `Estimate` digest to the envelope in `webtrainer-harness/src/saga.rs::job_template`, so `plan` in the saga's own plan/apply/verify becomes a verifiable pre-flight: the planner can refuse a recipe whose `Estimate.feasible == false`. This depends on the open item in the harness README (a compute-job `ProviderKind`). I verified `hosting-core/src/provider.rs` still lists only `ProxmoxVe, Cozystack, Binarylane, Digitalocean, Tascloud, Hetzner, Vultr, Other(String)`, so `Other("compute-job")` is the zero-code path today. **metering-ingest** (`UsageEvent`) and **cost-esg** are the *actuals* side. They are not touched, but `cost-esg`'s kWh figure could be added to `Estimate` as `energy_kwh` later.

### 4.7 Calibration against measured `RunRecord`s
Calculon's accuracy depends entirely on its efficiency tables and network factors. Upstream's tables are hand-set for A100/Selene. Ours must be fitted per GPU/fabric from our own runs.

**Data needed.** Today `RunRecord` has `in_container_s` (whole process time), hardware, `command` and free numeric `metrics`. That is not enough to fit a step model. Arms must also print, in the existing `PTYK_METRICS` line: `step_s_p50`, `step_s_p10`, `step_s_p90`, `tokens_per_s`, `peak_mem_gib`, and the strategy as numeric keys (`cfg_tp`, `cfg_pp`, `cfg_dp`, `cfg_mbs`, `cfg_gbs`, `cfg_seq`). No schema bump is required for that. A v2 record with a `config` map and a string `model_sha` is cleaner, and the harness `docs/ECOSYSTEM.md` already argues for a v2 (environment map, nullable seed), so fold it in there.

**Procedure.**
1. **Select.** `exit_code == 0`, `step_s_p50` present, drop the first K steps (warmup, compile). Group by `(gpu_key, dtype, model family)`.
2. **Level 0, scalar.** `k = median(measured_step / predicted_step)` per group. Closed form, needs 1 run. Apply as a multiplicative derate on compute time. This replaces the hand "40 percent MFU" in `docs/SCALING.md`.
3. **Level 1, curves.** Fit the three highest-leverage tables to the log-ratio: matrix-engine efficiency steps, `mem1` bandwidth efficiency, and the net tier `efficiency` (only if a multi-GPU run exists). Minimise `Σ (ln measured - ln predicted)²` with monotone and `0 < eff ≤ 1` constraints, using bounded coordinate descent or Nelder-Mead (≤ 10 parameters). It needs about 3x as many *distinct* configs as free parameters.
4. **Validate.** Leave-one-config-out; report MAPE and signed bias. A fit that does not beat Level 0 on held-out runs is rejected.
5. **Persist.** Write `calibration/<system>.<sha>.json` containing the overlay, record ids (content ids from `RunRecord.id`), MAPE, bias and n. `EstimateProvenance.calibration_id` points at it and `Confidence::Calibrated{n, mape, bias}` sets the band: `lo = p50·(1 - mape)`, `hi = p50·(1 + mape + max(bias,0))`.
6. **Drift.** On every new record, recompute the residual against the live calibration. Past a threshold, flag recalibration. The same residual feeds `metered vs estimate` reporting in `report`.

**Honest caveat.** With our current scale (zero metered runs on paid hardware, per `docs/SCALING.md`), Level 0 will be the only fit that is identifiable for a long time. Do not claim ±10% until held-out MAPE shows it on our hardware.

### 4.8 Composition with the DTE-style estimator (another agent researches it; boundary only)
- DTE (ICICLE-ai/distributed_training_estimator_of_LLM) is treated as a second `Estimator` implementation returning the same `Estimate` with `method: Regression` or `Heuristic`. Its internals are out of scope here.
- Calculon-style is **white-box**: it needs a `SystemSpec` and a `Strategy`, explains *why* (`phases`, `binding`), and can search. A DTE-style estimator is **black-box or empirical**: it is cheap to call and good as a cross-check.
- **Rule:** `plan` runs every registered estimator and reports disagreement. If `max/min > 1.5` on `step_s.p50`, `plan` warns and the guard takes the larger `hi`. When both are calibrated, the lower-MAPE one is primary. Measured records override both (`Method::Measured`).
- Neither estimator reads prices. Neither owns the search over strategies unless it declares `can_search()`.

### 4.9 Composition with the SkyPilot-style optimizer (another agent researches it; boundary only)
- The optimizer is the *outer* loop over `(cloud, gpu_key, count, spot)`. Candidates come from `PriceBook` keys (`cloud/gpu`, `cloud/gpu:spot`).
- Per candidate it calls `Estimator::estimate` (inner loop: best strategy for that hardware) and prices the result. Its objective is minimum `usd.p50` subject to `feasible`, `total_s.hi ≤ deadline` and `usd.hi ≤ remaining budget`. The remaining-budget input is the same `budget_usd - spent` that `check_budget` uses.
- From memory, SkyPilot's `Task.set_time_estimator` and `Optimizer.optimize` have exactly this shape, a function from resources to seconds multiplied by an hourly price. **[UNVERIFIED]** here; the SkyPilot agent owns that claim. Our `Estimator` trait is the equivalent seam.
- Cache the inner search by `(model_sha, system_sha, gpu_count, global_batch, seq)`. Spot preemption enters as an expected-restart factor in `total_s`, not in `step_s`.

### 4.10 Tests
- **Golden:** reproduce upstream `validation/seqsel/{fig1,fig7,tab5}` inputs and compare to the published arXiv 2205.05198 numbers, with tolerances set once from a sandboxed upstream run and committed with provenance (who ran it, commit `caa4b11`).
- **Invariants:** port `_misc_sanity_checks` (`llm.py:1942`) as property tests, plus `tp·pp·dp == np` and monotonicity (more bandwidth never slows a step).
- **Closed forms:** dense FLOPs against `6·N·D` plus attention, and parameter counts against known HF configs.
- Pure functions only. Offline and deterministic, per the harness's own rule.

### 4.11 Phasing
1. **P1 (S+M, about a week):** `system`, `model` (with vocab, GQA, SwiGLU), `layers`, `memory`, DP/TP sync, single-node search, Level-0 calibration, golden tests, `Estimate`, harness `perf:` hook. This alone replaces the hand `sec_per_step`.
2. **P2 (M):** PP and interleaving, offload, FSDP, `SyncPolicy::Distro/LocalSgd`, Level-1 fitting, multi-estimator reconciliation.
3. **P3 (L):** MoE, inference prefill/decode with KV cache, energy (`cost-esg`).

---

## 5. Risks

1. **Accuracy is unproven for us.** The ±10% claim is for A100/Selene/Megatron dense models, and I could not verify it first-hand. Small models (20M to 1B), H100/L4/T4/MI300X and torch-native stacks are outside it. Mitigation: calibrate, band the output, and label `Uncalibrated`.
2. **Optimism bias.** The model has no dataloader, checkpoint, straggler, failure or startup terms and assumes ideal overlap. Used raw it under-budgets. Mitigation: explicit overhead terms and a conservative uncalibrated band.
3. **Upstream is dormant and has quirks.** The repo is idle since Feb 2024. Things I read that we must not copy blindly:
   - `systems/a100_80e.json` has `"GiB": 80000000000` (a unit slip).
   - `get_all_pipeline_parallelisms` forbids uneven block splits that `compile` supports.
   - Dead code after a `return` in `get_act_grad_space_min`.
   - `chunk_dp_time // chunk_bw_time` is a floor-division on floats.
   - `get_act_checkpoint_size_min` returns `None` in inference.
   - The search hard-codes `multihead`, and the parameter count hard-codes vocab 51200.
   Mitigation: port against the golden tests, not against the code.
4. **Mismatch with how we train.** Peregrine/DisTrO and DiLoCo synchronise over the internet rather than a datacentre collective. Calculon's DP term is wrong for that, so row 7b is new work. If we skip it, multi-node Peregrine estimates will be badly wrong.
5. **The `ptyktos-gpumode` hardware model is not on this machine.** `grep -rl gpumode /home/user` finds only mentions in `costmodel.rs`, `pricing.rs`, the harness README and `docs/ECOSYSTEM.md`. The nominal `HW` table cannot be checked against its source, and the prices are labelled "via ptyktos-gpumode docs/COSTS.md". Treat the `HW` figures as vendor nominals, not measurements.
6. **Nominal peaks are not dense peaks.** The `HW` table's H100 989 TFLOPS is the dense bf16 figure, and B200 1800 may or may not be dense. Check each against vendor datasheets when building `SystemSpec`s. **[UNVERIFIED]** I did not recheck them here.
7. **Licence hygiene.** Apache-2.0 requires keeping notices and a NOTICE entry. The stray "All rights reserved" in upstream's `NOTICE` is not a restriction on the licence grant, but quote it verbatim in our NOTICE. Keep the crate Apache-2.0 only.
8. **Estimate type sprawl.** If DTE-style and SkyPilot-style components each define their own result struct, we get three incompatible types. Fix: land `cost-estimate` first, before any of the three code paths hardens.
9. **False precision in the harness.** `compare()` only reports ratios at matched quality. A cheap, precise-looking `Estimate` must not let anyone quote a dollar ratio before there is a metered run. `Confidence` is therefore shown in `plan` output.
10. **Search cost at larger scale.** The unpruned space grows fast (`num_nets^3` network assignments alone). Fine at 64 GPUs. If we ever search 1000s of GPUs, prune harder or port Calculon's `--mbs-break` heuristic (`-m`).
11. **Provenance of prices.** All the PriceBook rates are labelled "SOURCED, read 2026-10-10" and I did not re-verify them. They are not part of this model, only of the downstream USD stage.

## 6. What I did not verify
- SC'23 paper body and its exact error table (ACM returned 403). The ±10% is secondhand.
- Upstream numerical output: I never executed Calculon, so the golden tolerances in §4.10 are yet to be generated.
- The SkyPilot `set_time_estimator` shape and the DTE repo (owned by the other agents).
- Inference/ MoE capability in arXiv 2506.15006 (summary only).
- The file lengths quoted for upstream (`llm.py` 2388, `layers.py` 940) come from `wc -l` on the clone. The "over a third is stats plumbing" figure is my estimate from the outline.

## 7. Implementation status (llm-perf-model, 2026-10-25)
`llm-perf-model/` implements P1 and P2 except FSDP, Level-1 only when identifiable, and no harness `perf:` hook. Measured errors against the arXiv 2205.05198 targets (upstream never executed): Table 5 batch time mean 3.65 percent, max 8.87 percent (530B seqsel); Figure 1 activations max 8.74 percent; Figure 1 parameters+optimizer 5.6 to 10.8 percent low; Figure 7 selective-only about 15 percent low and full-recompute 10 to 30 percent high. Upstream bug not copied: the recompute accumulators add a running forward prefix sum. WAN sync (local SGD, Distro) and the vocabulary terms use this crate's own constants and are UNVERIFIED against a real run. Not done: MoE, inference/KV cache, FSDP. The harness `training.perf` hook is done (webtrainer-harness `src/perf/`, reconciled with webtrainer-estimator; see its README); the harness has no subcommand yet that fits a calibration from records.
