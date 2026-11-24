# ICICLE-ai/distributed_training_estimator_of_LLM: what to adopt, lift, recreate, skip

Researched 2026-10-24. Upstream read from a shallow clone (`git clone --depth 1`, HEAD `712a46fe8b1071b0a56b3e655379a3ad80f6aa5a`, 2025-07-08, "Update"); nothing was executed. Paper read from the arXiv PDF text. Our side read from local checkouts. Items marked **[unverified]** were not confirmed from a file or the paper text I read. Items marked **[from knowledge]** are standard published results I did not re-read here.

## 0. Verdict in six lines

1. The method is worth taking and the code is mostly not. It is a bottom-up estimator: per-operator regressors (RandomForest / XGBoost over profiled kernel shapes), per-collective regressors over NCCL timings keyed by (nodes, GPUs-per-node), composed into one optimizer-step time by a closed-form pipeline timeline (paper Eq. 7). About 560 lines of Python carry the whole method (`Estimator/*.py`).
2. It models **time only**. No memory model, no cost, no MFU, no uncertainty, no ZeRO-2/3 or FSDP, no sequence/context/expert parallelism, no WAN or decentralised sync. The memory and dollar halves of our goal are not in it at all.
3. Licence is MIT (c) 2025 ICICLE. We may lift. The vendored Megatron/NeoX/MegaBlocks files under `Kernel_sampling/` are Apache-2.0 from other authors and we skip them anyway.
4. Reported accuracy is real but thin: mean absolute end-to-end error 4.98% (A100, Perlmutter) and 9.38% (GH200, Vista), **n = 5 configurations per cluster**, ground truth = the *minimum* observed batch time, GPT-NeoX only, up to 20B parameters and 128 GPUs. I recomputed both means from the paper's Table IX and they check.
5. Build a Rust `estimator` crate (`webtrainer-estimator`, standalone like `webtrainer-harness`) that keeps upstream's decomposition and timeline, replaces the sklearn regressors with an analytic roofline prior plus learned correction from our own probe runs, and adds the memory model, band output and a calibration loop against our content-addressed `RunRecord`s.
6. Do not port the Python sampling harness. Run NVIDIA `nccl-tests` and a small `tch` GEMM probe as ordinary harness arms; their output becomes RunRecords, which is the calibration dataset.

## 1. Licence, provenance, citations

| Item | Finding |
|---|---|
| Repo licence | `LICENSE` = **MIT License**, "Copyright (c) 2025 Intelligent Cyberinfrastructure with Computational Learning in the Environment -- ICICLE". Read in full. We may copy, modify and relicense under our own (MIT OR Apache-2.0) terms. Obligation: keep the MIT notice with any substantial lifted portion. Decision: put a provenance header on each lifted file (see 3). |
| Third-party files inside the repo | `Kernel_sampling/megatron/fused_kernels/*` carry "Copyright (c) 2025, NVIDIA CORPORATION ... Apache License 2.0"; `Kernel_sampling/megatron/{norms,cross_entropy}.py` carry EleutherAI and NVIDIA Apache-2.0 headers; `Kernel_sampling/megatron_moe/*` is derived from MegaBlocks (Apache-2.0). The repo's MIT file does not relicense these. **Decision: lift nothing from `Kernel_sampling/megatron*`.** |
| Code provenance | Single commit visible in the shallow clone; full history not inspected. No tags, no releases, no CI, no tests, no NOTICE file. |
| Paper | Biyao Zhang, Mingkai Zheng, Debargha Ganguly, Xuecen Zhang, Vikash Singh, Vipin Chaudhary, Zhao Zhang. **"Efficient Fine-Grained GPU Performance Modeling for Distributed Deep Learning of LLM."** arXiv:2509.22832v1 [cs.DC], 26 Sep 2025. PDF metadata licence CC BY 4.0. Funding: NSF OAC 2112606 (ICICLE), also #2320952, #2117439. The paper lists **no code link**; the repo README does not cite the paper. The link between them is **inferred** (same operator list, same Llemma-7B 4-2-2 example, same Perlmutter and Vista clusters, same authors' institutions) and I consider it certain in practice. |
| Paper's own baselines it cites | Megatron-LM (Shoeybi 2020; Narayanan 2021, SC21), Korthikanti 2023 (activation recompute), ZeRO (Rajbhandari 2020/2021), GPT-NeoX-20B (Black 2022, arXiv:2204.06745), Kundu et al. IISWC 2024 (analytic, <10% error, **implementation not public**), Alpa, Daydream, Habitat, LogP/LogGOPS. It does not discuss Echo, Calculon or vTrain. |
| Frameworks the numbers came from | GPT-NeoX with DeeperSpeed (`requirements.txt` pins `EleutherAI/DeeperSpeed@91d1c55b`), ZeRO stage 1, FusedAdam, fp16, micro-batch 4. |

Provenance rule for our code: a one-line header `// Method: Zhang et al., arXiv:2509.22832. Formula/logic ported from ICICLE-ai/distributed_training_estimator_of_LLM @712a46f (MIT).` on each file that ports upstream logic, plus a `THIRD-PARTY-NOTICES` entry carrying the MIT text. Nothing else is required.

## 2. What upstream actually models

### 2.1 Layout (files I read)

- `Estimator/mml_3d_prediction.py` (246 lines): the composition. Entry `one_batch_predict(config_path)`; core `get_operator_statistics(...)`.
- `Estimator/predictor.py` (283 lines): `class Predictor` with `rebuild_operator_model`, `rebuild_nccl_model`, `predict_operator`, `predict_nccl_operator`, `mp_allreduce`, `dp_allreduce`, `dp_allgather`, `pp_p2p`, `operator_statistic`.
- `Estimator/encoder_config_to_layer_input.py` and `Estimator/layer_input_to_predictor_input.py`: two stages of feature maps, config to layer shape, shape to regressor features.
- `Estimator/tools.py`: YAML loading plus PyTorch-profiler Chrome-trace parsing (`get_GPU_runtime_list`).
- `Estimator/target_config/llemma_7b_4_2_2_{P,V}.yml`: example inputs. `Estimator/results/llemma_7b_4_2_2_P.csv`: per-operator output of one run.
- `Estimator/regressors/{Perlmutter,Vista}/{operator,nccl}/*.csv`: raw sampling data (4.6 MB total) plus one index CSV per directory (`NVIDIAA100-SXM4-80GB.csv`, `NVIDIAGH200120GB.csv`) naming the winning model and hyperparameters per operator.
- `Kernel_sampling/` (operator sampling via `torch.profiler`; `target_functions.py` has 21 operator functions + `moe`) and `NCCL_sampling/` (`nccl_functions.py`, `sampling_controller.py`; collectives under `torchrun`).

### 2.2 Compute-time model

- Each transformer block is split into operators: `embedding, RMSlayernorm/layernorm, linear1 (QKV), RoPE, flash_atten (or baddbmm+softmax/ScaledUpperTriangMaskedSoftmax+bmm), linear2 (out-proj), linear3 (MLP up), gelu, linear4 (MLP down), res_add, linear_final, parallel_cross_entropy_128`, plus three optimizer operators `firstStage_/middleStage_/lastStage_optimizer` (FusedAdam step).
- Per operator one regressor for forward and one for backward (columns `F_dur(us)`, `B_dur(us)`); optimizers have a single `dur`. Model class per operator is **RandomForest ("rforest") or XGBoost, chosen by lowest validation error**; the chosen type and hyperparameters sit in the index CSV (`Best_model`, `Best_config`, `Best_error%`). Paper III-B: 80/20 split to choose, then refit on all data.
- Features (`layer_input_to_predictor_input.py`, `linear1`): `[l*b, dim, 3*dim//mp]`, i.e. the GEMM M,K,N after tensor-parallel sharding; `flash_atten`: `[b, l, h//mp, dim//h]`; `baddbmm`: `[b*(h//mp), l, dim//h, l]`; norms and `res_add`: `[b, l, dim]`; `embedding`: `[b*l, ceil(50257/(128*mp))*128, dim]`. Paper Table I lists the same.
- Ground truth for one operator is the span from first to last associated CUDA kernel in a PyTorch-profiler trace (`tools.get_GPU_runtime_list`), after 10 warm-up and 10 measured iterations, taking the mean of the 5 median samples. Operators are timed in isolation, no overlap.
- Sampled grid (paper Table VI): mp 1..16 (x2), b 4..8 (x2), h 16..80 (+8), l 1024..5120 (+512), d 2048..8129 (+512) (`8129` is as printed; probably a typo for 8192). `Kernel_sampling/sampling_controller.py` header comments say 13,824 combinations per operator. The shipped `linear1` file has 1,756 rows (a subset).

### 2.3 Communication model

- Four collective families: MP all-reduce (`allreduce_fp16`, small messages), DP all-reduce and all-gather (`allreduce_large_fp16`, `allgather_large_fp16`, message range up to 1.2e9 elements), PP point-to-point (`p2p_fp16`). `reducescatter_large` has a sampling config but is **not used** by the estimator.
- One regressor per (collective, precision, nodes, gpus_per_node) when a dedicated data file exists, otherwise a pooled model that takes `[shape, nodes, GPUsPerNode]` (`predictor.rebuild_nccl_model` / `predict_nccl_operator`).
- Feature engineering encodes ring-algorithm structure: all-reduce `[bytes/(n*g), 2*(n*g-1)]`, all-gather `[bytes/(n*g), n*g-1]`, p2p `[bytes]` (`layer_input_to_predictor_input.allreduce_large_fp16` etc.), with `shape*2` = fp16 bytes. This is the one piece of communication physics in the code and it is good.
- **Topology** is not a graph. It is two integers plus heuristics in `Predictor`: `mp_allreduce` and `dp_allreduce` derive `(nodes, gpus_per_node)` from `mp`, `dp` and the node size; `pp_p2p` picks 2 nodes x 1 GPU if `mp*dp*pp >= gpus_per_node`, else 1 node x 2 GPUs (almost always the former). Only (nodes, gpus_per_node) combinations that were sampled exist; an unsampled combination makes `rebuild_nccl_model` fail on `df[...].index[0]` (reading, not run) **[unverified at runtime]**.
- Fabrics covered: Perlmutter 4xA100 per node, NVLink3 + Slingshot-10; Vista 1xGH200 per node, NDR InfiniBand (paper Table V). No Ethernet, PCIe-only, multi-rail or WAN.

### 2.4 Parallelism and the timeline (the part worth keeping)

Paper Eq. 7, implemented as `all_F_all_B` + terms in `get_operator_statistics`:

```
T_step = (m - 1 + p) * (maxStageFwd + maxStageBwd)      # m = steps_per_update (micro-batches), p = pp
       + DPAllReduce(first-stage params)                  # only stage 1's gradient sync is exposed
       + max over stages [ Optimizer_s + DPAllGather(params_s / dp) ]
stage fwd:  head = embedding_fwd + mp_allreduce + n_head*enc_fwd ; middle = n_mid*enc_fwd ;
            tail = n_tail*enc_fwd + norm_fwd + linear_final_fwd + cross_entropy_fwd
stage bwd:  analogous, with enc_bwd := enc_bwd + enc_fwd           # see note A
enc_fwd = sum(operator fwd) + fwd_syncs * mp_allreduce ; enc_bwd likewise with bwd_syncs
PP p2p is added to the sender stage:   fwd: head+p2p, middle+p2p, tail ; bwd: head, middle+p2p, tail+p2p
layers per stage (pp_partitions): head = ceil((E+5)/pp)-2, middle = floor((E+5)/pp), tail = floor((E+5)/pp)-3
```

- Parallelism covered: **3D (PP x TP("mp") x DP), non-interleaved, GPipe-form bound** (`all_F_all_B`; a `noninterleaved_1F1B` helper exists but is unused). **ZeRO-1 only**, expressed as bucketed gradient all-reduce (`dp_allreduce_cost`, bucket = `comm_bucket`) followed by an all-gather of the 1/dp parameter shard (`dp_allgather_cost`), matching DeepSpeed ZeRO-1 as run in GPT-NeoX. Not covered: ZeRO-2/3, FSDP, sequence parallel, context parallel, expert parallel, interleaved/virtual pipeline, ZeRO-offload, gradient compression, async/decentralised sync.
- Overlap: modelled only by the structure of Eq. 7 (stage-1 gradient sync exposed, other stages hidden behind the preceding backward passes; update hidden behind the slowest stage). No overlap fraction parameter.
- Note A: `encoder_bwd += encoder_fwd` in `get_operator_statistics` means **full activation recomputation is baked in** (backward = bwd kernels + a second forward). This matches GPT-NeoX checkpointed runs and also our torchtitan path (`webtrainer/python/python/peregrine/models/ttitan.py:308` sets `activation_checkpoint.mode = "full"`), but it is unstated in the paper text I read and not switchable in the code. **[inferred from code; the paper does not say]**
- Defects seen on reading (all **[unverified by execution]**): (a) optimizer, DP all-reduce and all-gather are forced to 0 when `dp == 1` (`... if dp > 1 else 0`, lines 64-76), so a pure TP/PP job has no optimizer time; (b) `pp == 1` breaks the stage split (`pp-2` middle stages); (c) vocab size 50257 is hard-coded in `get_embedding_parameters` and in `layer_input_to_predictor_input`; (d) the encoder parameter count is MHA + 4d GELU-MLP only; (e) `middle_fwd` ignores the embedding for `pp == 1`; (f) prints inside the hot path.

### 2.5 Memory model

**None.** `grep -rniE "memory|oom|vram|zero|fsdp|mfu|flops|price|dollar"` over all `.py/.md/.yml/.sh` finds only ZeRO1 comments, `profile_memory=True` in the NCCL sampler, and unrelated words. The paper says memory estimation is prior work it does not attempt (intro, citing refs [5], [6]). Parameters per stage are computed (`get_encoder_parameters`, paper Eq. 6, Table III) but only to size the DP collectives.

### 2.6 Architectures

GPT-NeoX parallel-residual transformer: multi-head attention (no GQA/MQA), 4d GELU MLP (no SwiGLU, no gated MLP), LayerNorm or RMSNorm, RoPE, fused-softmax or FlashAttention. The "LLaMA-13B" and "Llemma-7B" in paper Table IV are **GPT-NeoX with those widths and depths and `MLP Activation = Gelu`**, not real Llama blocks (so intermediate size 4d, not 11008 / 13824). A MoE sampler exists (`Kernel_sampling/megatron_moe`, `configs/test/moe.yml`, `target_functions.moe`) but the estimator's `function_list` has no MoE entry: **MoE is sampled, not estimated.**

### 2.7 Calibration and accuracy

- Training data per cluster: the operator and NCCL sweeps above. The per-operator model-selection and hyperparameter-search code is **not in the repo**; only the winning `Best_config` values and a `Best_error%` column are shipped. The unit of `Best_error%` is undefined in the repo (Perlmutter operator medians 0.048 and a maximum 0.119; Vista operator maximum 66.9 for `firstStage_optimizer`/`dur`; Vista NCCL maximum 17.0). **[unverified: percent vs fraction]**
- End-to-end validation (paper Tables VIII, IX): 5 configurations x 2 clusters: GPT-20B (4-4-8), GPT-20B (4-8-4), GPT-20B (8-4-4), LLaMA-13B (4-8-2), Llemma-7B (4-2-2) with x-y-z = PP-MP-DP, up to 128 GPUs, micro-batch 4, 16 (8 for Llemma) iterations per update. Prediction target = **minimum** measured batch time.
- Reported "Overall" signed errors: Perlmutter -8.82, +3.94, -5.87, -4.95, +1.30 %; Vista -9.15, -15.16, -8.41, -9.02, -5.18 %. Mean absolute: 4.976% and 9.384% (I recomputed: matches the paper's 4.98% / 9.38%).
- Component errors are much worse than the total: DP all-gather +37.9% / -52.5%, PP p2p up to -36%, DP all-reduce -49.7%, Max-update -46.4% to +25.5%; compute stages -0.5% to -14%. The paper argues communication is under 5% of iteration time so it washes out; on Vista MP all-reduce dominates yet stays within about 11%.
- Run-to-run spread (Table VIII): Perlmutter average within 0.16-0.8% of minimum; **Vista average is 5.2% to 108% above the minimum**. Predicting the minimum therefore understates what a bill sees on jittery fabrics; the paper itself calls the model "conservative" on Vista because it underestimates (negative errors), which is the opposite of conservative for cost.
- Reproducibility check I could do without running anything: `results/llemma_7b_4_2_2_P.csv` holds every intermediate. Re-evaluating Eq. 7 from its `stage_fwd`, `stage_bwd`, `pp_p2p`, `dp_allreduce`, `update` rows gives **9,465,235.013464015 us**, identical to the file's `all_F_all_B_max_optimizer` row to all digits. The README prints 9,480,819.17 us for the same config (0.16% different: different regressor rebuild or code version). The paper's measured minimum is 9.57 s, so the shipped numbers give -1.1% (CSV) or -0.9% (README) where Table IX prints +1.30%. Sign convention or version drift; **[unverified which]**. Small, but it means "the paper's number" and "the repo's number" are not the same artefact.

### 2.8 Runtime and dependencies

Predictor needs pandas, scikit-learn, xgboost, joblib, pyyaml, numpy and runs on CPU. Sampling needs PyTorch, DeeperSpeed, flash-attn 2.5.6, Slurm/torchrun. All Python. The "model" is data (CSV) plus a hyperparameter index; no pickles are shipped (they are rebuilt and cached on first call, `random_state=42`).

## 3. Mapping: upstream capability to our platform

Our-side citations: H = `/home/user/webtrainer/webtrainer-harness/src/`; M = `/home/user/webtrainer/shared/modeling/src/`.

| # | Upstream capability (file::symbol) | Ours today | Gap | Verdict | Where it lives | Effort |
|---|---|---|---|---|---|---|
| 1 | Operator decomposition of a transformer block (`encoder_config_to_layer_input.py`, `layer_input_to_predictor_input.py`) | None. H`costmodel.rs::roofline_ceiling_seconds(gpu, bytes, flops, fp8, mem_eff, cmp_eff)` prices one kernel, caller supplies bytes and flops. M`models/llama.rs::LlamaConfig` and `models/deepseek.rs` hold real configs (hidden, intermediate, heads, `num_key_value_heads`, vocab, layers). | No path from a config to FLOPs/bytes per op. Upstream's block is MHA + 4d GELU only; ours needs GQA, SwiGLU, tied embeddings, MoE. | **LIFT the shape maps (port, with header) + RECREATE the block generator** to cover Llama/DeepSeek | `webtrainer-estimator::model` (new crate, webtrainer repo); reads `LlamaConfig` JSON | S |
| 2 | Per-operator RF/XGBoost regressors (`Predictor.rebuild_operator_model`, `predict_operator`) | None. | Needs per-GPU data we do not have for H100/L40S/B200 (the only shipped data are A100-SXM4-80GB on Perlmutter and GH200 on Vista). | **RECREATE** in Rust: analytic roofline prior (`gpu::NOMINAL`, efficiency curve vs GEMM size) + learned residual table from our probes. In-house learners exist: `modelfold` has `boost`, `ridgefold`, and `guardfold` (split-conformal). Do not port sklearn. | `webtrainer-estimator::ops` (`Roofline`, `Learned` behind feature `learned` using modelfold) | M (prior) + M (learned) |
| 3 | Sampled data CSVs (`Estimator/regressors/*`) | None. | Tiny, two clusters, fp16 only. | **LIFT as test fixtures only** (A100-80GB and GH200 rows, MIT notice) to sanity-check our prior. Not a production data source. | `webtrainer-estimator/tests/fixtures/dte/` | S |
| 4 | Kernel sampling harness (`Kernel_sampling/*`, PyTorch profiler, Megatron kernels) | `webtrain-harness` arms already run an argv, time it, meter dollars and write sealed records (H`runner.rs`, H`record.rs::parse_metrics` reads `PTYK_METRICS {json}`). | Need a GEMM/norm/attention micro-benchmark that prints `PTYK_METRICS`. | **SKIP the code; RECREATE as harness arms.** Rust probe bin on `tch` (already a dependency of M) timing GEMM shapes with CUDA events; Apache-2.0 vendored files not touched. | `webtrainer/tools/rust-tools/estimator-probe` (new member) + `jobs/probe_*.yaml` | M |
| 5 | NCCL sampling (`NCCL_sampling/*`, torchrun) | None. M`parallelism.rs` has `ParallelismConfig {dp, tp}` and a `Communicator` over NCCL / torch.distributed but no timing. | No measured collective curves. | **SKIP code; ADOPT the method with `nccl-tests`** (`all_reduce_perf`, `all_gather_perf`, `reduce_scatter_perf`, `sendrecv_perf`) run as harness arms; parse its table into metrics. | probes in `jobs/`, parser in `estimator::comm::fit` | M |
| 6 | Collective feature engineering (ring steps and bytes/rank features) | None. | None to port; it is a two-line alpha-beta model. | **ADOPT idea, RECREATE as alpha-beta per tier**: `t = alpha*steps + bytes_per_rank/beta`, with algorithm factors (ring 2(n-1)/n, tree, NVLS) and a learned multiplicative correction per (collective, tier, size bucket). | `estimator::comm` | S (model) + M (fit) |
| 7 | Topology as (nodes, gpus_per_node) + `pp_p2p` heuristic | Nothing. Hardware is `{profile, gpu, count, vcpus, spot}` (H`spec.rs::Hardware`) and a price key `cloud/gpu` (H`pricing.rs`). | No node size, no fabric, no tiers. | **RECREATE**: `Fabric { tiers: Vec<Tier> }` (NVLink, PCIe, IB/RoCE, Ethernet, WAN) with explicit placement of TP inside the fastest tier, DP across, PP across. | `estimator::hw` | S |
| 8 | Timeline composition, Eq. 7 (`mml_3d_prediction.py::all_F_all_B`, `get_operator_statistics`, `pp_partitions`) | None. H`costmodel.rs::arm_seconds` = `total_steps * sec_per_step` where `sec_per_step` is a user number (H`spec.rs::Training`). | The whole step-time derivation. | **LIFT the formula and stage partition; RECREATE the code with fixes**: dp==1 optimizer bug, pp==1, 1F1B and interleaved schedules, exposed-comm overlap parameter, configurable activation recompute. Pin parity with upstream via the shipped `results/llemma_7b_4_2_2_P.csv` (exact reproduction, section 4.5). | `estimator::timeline` | M |
| 9 | ZeRO-1 comm model (`dp_allreduce_cost`, `dp_allgather_cost`) | M`parallelism.rs` is dp x tp; the Python path `ttitan.py` uses torchtitan FSDP, compile on, full AC. | FSDP (ZeRO-3-like) comm is different: per-layer all-gather fwd and bwd plus reduce-scatter, about 1.5x DDP volume, overlap with compute **[from knowledge]**. Upstream has none of ZeRO-2/3/FSDP. | **RECREATE** `Sharding::{Ddp, Zero1, Zero2, Fsdp}` with the collective schedule per mode. Keep upstream's Zero1 as the parity case. | `estimator::timeline::sharding` | M |
| 10 | Memory model | Nothing in estimator; M`metrics` exports `peregrine_gpu_memory` gauge only after the fact. | Entire pre-run memory: weights, grads, optimizer states, activations, logits, comm buffers, fragmentation. **Upstream has none.** | **RECREATE from published formulas** (ZeRO paper byte counts per parameter; Korthikanti 2023 activation formula `s*b*h*(34 + 5*a*s/h)` per layer with TP/SP/selective/full recompute; logits `b*s*V`) **[from knowledge]**. Verdict: Fits / Tight / Oom per worst stage. | `estimator::memory` | M |
| 11 | MFU / FLOPs accounting | Nothing. | Need model FLOPs per step and MFU = model FLOPs / (step_s * n_gpu * peak). | **RECREATE** (Narayanan 2021 `96*B*s*l*h^2*(1 + s/(6h) + V/(16*l*h))` with recompute; derive exact per-op sums instead) **[from knowledge]**. | `estimator::flops` | S |
| 12 | Uncertainty | None; `SAFETY_FACTOR = 1.5` fixed in H`costmodel.rs`. | Bands, coverage, calibration. | **RECREATE** (section 4.4). | `estimator::band`, `estimator::calibrate` | M |
| 13 | Calibration against real runs | Harness records seconds, dollars and arbitrary `metrics` per run (H`record.rs::RunRecord`) but no prediction is stored with a run. | Frozen prediction in the record; error stats; refit. | **RECREATE** loop in section 4.6. Upstream's was five hand-collected points. | `webtrain-harness` (`plan` stores, `calibrate` subcommand) + `estimator::calibrate` | M |
| 14 | Cost (dollars) | H`pricing.rs::PriceBook::gpu_rate`, `costmodel::estimate_arm`, `check_budget` already do seconds x rate + startup + idle, "unknown stays unknown". | Takes a point `sec_per_step`. | **ADOPT ours; feed it a band.** Upstream contributes nothing. | `webtrain-harness` | S |
| 15 | Run overheads (startup, checkpoint, eval, data stalls, spot preemption, straggler/jitter) | Startup/idle only (H`pricing.rs::MODAL_STARTUP_S_DEFAULT`, `MODAL_IDLE_S`). | Upstream predicts the *minimum* batch time and ignores all of this; paper Table VIII shows Vista averages up to 108% above its minimum. | **RECREATE** as an `Overheads` block with its own band; calibrated from `client_elapsed_s - in_container_s` and step-time spread. | `estimator::overhead` | S |
| 16 | Decentralised synchronisation (DiLoCo / DisTrO / integer-grid fold exchange) | `webtrainer-core` (order-free integer-grid merge; `lloyd_fit` codebook `k`); Peregrine exchange over iroh. | **Not covered by upstream at all** (its network is a datacentre fabric). Step time for our actual product is local compute + outer sync bytes / peer bandwidth + latency, every H inner steps. | **RECREATE, own design**; reuse the alpha-beta machinery with a `Wan` tier and probe it with real peer pairs. | `estimator::sync` (`AllReduce`, `Distro`, `FoldMerge`) | L |
| 17 | MoE / expert parallel | M`models/deepseek.rs` (MoE config). | Upstream samples MoE kernels only; no all-to-all, no router imbalance. | **RECREATE later** (active-parameter FLOPs, all-to-all alpha-beta, imbalance factor as a band input). | `estimator::model::moe` | M (phase 2) |
| 18 | Hardware table | H`costmodel.rs::HW` (L4, T4, A100-80GB, H100, B200, MI300X) | Missing A10, L40S, A100-40GB that `PriceBook` prices; some entries look off vs vendor datasheets as I recall them (L4 bf16 60 TFLOPS looks low, B200 1800 looks low) **[unverified; re-read datasheets before relying]**. Table lacks NVLink/PCIe bandwidths and HBM capacity (needed for memory). | **ADOPT and extend**; move it to the estimator crate and re-export from the harness. | `estimator::hw::NOMINAL` | S |
| 19 | CLI / YAML config (`target_config/*.yml` with `function_list`, `encoder_function_list`, `fwd_syncs`) | H`spec.rs` strict YAML via hashtrinity. | Upstream's config leaks implementation (operator names); ours should take model + parallelism + hardware. | **SKIP** upstream format. | n/a | n/a |
| 20 | Python reference implementation | None needed. | Python-only deps (sklearn, xgboost, pandas, DeeperSpeed, flash-attn). | **SKIP running it** (and per policy, we never execute it). | n/a | n/a |

Platform placement (all as capabilities / backend services, no new orchestrator):

- **Library**: `webtrainer-estimator`, standalone crate (own empty workspace, dependency `hashtrinity` only, optional `modelfold` for learned correction), exactly like `webtrainer-harness`. The harness path-depends on it. Later it can be promoted to `hosting-runtime/crates/estimator` if deploy-api needs it; keeping it pure (no IO) makes that a move, not a rewrite.
- **Capability 1, `plan`**: `webtrain-harness plan` prints estimate bands per arm. This already is saga's `plan` phase in the harness's envelope mapping (README "Saga": `plan` is estimate and budget guard, `apply` is run, `verify` is compare). No change to saga beyond what is already noted there (`ProviderKind` has no compute-job variant yet).
- **Capability 2, quote**: a `deploy-api` ability (`hosting-runtime/crates/deploy-api`) that wraps the library for the portal's pre-run quote. **[not designed against deploy-api's ability/grant model; I did not read `abilities.rs` in depth]**.
- **Capability 3, actuals feed**: `usage-collector` + `metering-ingest` (`hosting-runtime/crates/`) are the platform source of measured GPU-seconds for runs not started by the harness; they deliver the same facts as a RunRecord and can be mapped to one for calibration **[mapping not designed]**.
- **Capability 4, money**: `margin`'s ledger models realized / committed / forecast (per `docs/margin-in-the-harness.md`, Seam B text). The plan's p90 dollar figure is a natural `forecast`, then `committed` at run start, `realized` from metering. Caveat found while reading: that doc records that `crates/margin/crates/spend_rule` does not compile (E0204, `Copy` derived on `String`-holding structs), so any budget-cap reuse needs that fixed first. Not required for v1; the harness's own `check_budget` suffices.
- **Capability 5, energy**: `cost-esg` (kWh and CO2) can take estimated GPU-seconds x TDP from the same hardware table. Optional.
- **Recalibration scheduling**: run `estimator calibrate` as a recurring `lore-runner` workflow job **[I did not read lore-runner's job API]**; v1 is a manual subcommand.

## 4. Concrete Rust design: `webtrainer-estimator`

Style constraints matching `webtrainer-harness`: no serde, no clap, `hashtrinity::Table` for maps, strict YAML via its surface, `Res<T> = Result<String>` errors that name what and where, `None` instead of guessing.

### 4.1 Types

```rust
// ---- inputs ----------------------------------------------------------------
pub struct ModelSpec {
    pub name: String,
    pub layers: u32, pub hidden: u32, pub heads: u32, pub kv_heads: u32,
    pub ffn_hidden: u32, pub gated_mlp: bool,          // SwiGLU: 3 mats, plain: 2
    pub vocab: u32, pub tied_embeddings: bool,
    pub seq_len: u32,
    pub norm: Norm,                                    // Layer | Rms
    pub moe: Option<Moe>,                              // phase 2: experts, top_k, shared, dense_first_k
}
impl ModelSpec { pub fn from_llama_config_json(s: &str) -> Res<Self>; pub fn params(&self) -> Params /*total, active, per-layer, embed*/ }

pub struct TrainSpec {
    pub micro_batch: u32, pub grad_accum: u32,         // global batch = micro*accum*dp*seq tokens
    pub precision: Precision,                          // Bf16 | Fp16 | Fp8 | Fp32 (param/compute/grad dtypes)
    pub optimizer: Optimizer,                          // AdamW | Muon | Sgd | None (fold arms)
    pub recompute: Recompute,                          // None | Selective | Full   (ttitan.py:308 => Full)
    pub flash_attention: bool, pub compiled: bool,
    pub total_steps: u64, pub eval_every: Option<u64>, pub ckpt_every: Option<u64>,
}

pub struct Parallelism {
    pub dp: u32, pub tp: u32, pub pp: u32, pub ep: u32, pub cp: u32,   // product = world size
    pub sharding: Sharding,                            // Ddp | Zero1 | Zero2 | Fsdp
    pub schedule: PipeSchedule,                        // GPipe | OneF1B | Interleaved{virtual_stages}
    pub sequence_parallel: bool,
    pub dp_overlap: f64,                               // fraction of DP comm hidden, prior 0.0..1.0
}

pub struct GpuSpec { pub name: String, pub hbm_gb: f64, pub hbm_gbps: f64,
    pub tflops_bf16: f64, pub tflops_fp8: Option<f64>, pub launch_us: f64, pub tdp_w: f64 }
pub struct Tier { pub kind: TierKind /*NvLink|Pcie|Ib|Eth|Wan*/, pub alpha_us: f64, pub gbps_per_gpu: f64, pub jitter: f64 }
pub struct Fabric { pub gpus_per_node: u32, pub intra: Tier, pub inter: Option<Tier>, pub wan: Option<Tier> }
pub struct Hardware { pub gpu: GpuSpec, pub fabric: Fabric, pub cloud: String, pub spot: bool }  // cloud/gpu key joins PriceBook

// ---- outputs ---------------------------------------------------------------
pub struct Band { pub p10: f64, pub p50: f64, pub p90: f64 }     // invariants: p10<=p50<=p90, all finite >=0
pub enum Fidelity { Analytic, Probed, Calibrated { records: u32, cell: String } }

pub struct MemBreakdown { pub weights: u64, pub grads: u64, pub optimizer: u64,
    pub activations: u64, pub logits: u64, pub comm_buffers: u64, pub workspace: u64, pub total: Band_u64 }
pub enum Fit { Fits, Tight /*p90 > 90% HBM*/, Oom /*p10 > HBM*/, Unknown }

pub struct Estimate {
    pub step_s: Band,                  // steady-state optimizer step
    pub run_s: Band,                   // total_steps*step + startup + ckpt + eval + restarts
    pub tokens_per_s: Band, pub mfu: Band,
    pub mem_per_gpu: MemBreakdown,     // worst stage
    pub fit: Fit,
    pub components: Vec<(String, Band, CompKind)>,   // compute | comm | bubble | optimizer | overhead
    pub fidelity: Fidelity, pub assumptions: Vec<String>,
    pub inputs_sha256: String,         // canonical hash of inputs + calibration id: frozen into the plan record
}
pub fn estimate(m:&ModelSpec, t:&TrainSpec, p:&Parallelism, h:&Hardware, cal:&Calibration) -> Res<Estimate>;
```

Traits (the real boundaries, per "an interface only where it protects an external boundary"): `OpModel { fn time(&self, op:&Op, gpu:&GpuSpec) -> Band }` implemented by `Roofline` (default, from H`costmodel.rs` formula with a GEMM-size efficiency curve) and `Learned` (table + boost residual from probe RecordSets); `CollModel { fn time(&self, c:&Coll, f:&Fabric, group:&Group) -> Band }` implemented by `AlphaBeta` and `Learned`. `Calibration` is plain data (efficiency multipliers per (gpu, op-class), per (tier, collective, size-bucket), and residual quantiles per cell) that serialises as canonical JSON with a content id, the same way records do.

### 4.2 Algorithm (what `estimate` does)

1. `flops::per_step` and per-op (FLOPs, bytes) from `ModelSpec` and `TrainSpec` (GQA, gated MLP, tied embeddings, Full/Selective recompute adds one forward).
2. Per-op time = `OpModel::time` (roofline prior `max(bytes/(hbm*eta_mem), flops/(peak*eta_cmp)) + launch`, `eta_cmp` a function of GEMM M,K,N; learned residual when the probe table covers the shape).
3. Layers per stage by upstream `pp_partitions` generalised (embedding and head-loss weights instead of the fixed `+5`).
4. Collectives: TP all-reduce (or RS+AG with sequence parallel) per layer; DP gradient sync per `Sharding`; PP p2p; EP all-to-all in phase 2. Group placement decides the tier: TP in `intra`, DP/PP over `inter`/`wan`.
5. Timeline: upstream Eq. 7 generalised: `(m-1+p)*(maxF+maxB)` for GPipe/1F1B, interleaved variant `bubble/v`, plus `exposed_dp = (1-dp_overlap)*DP_comm + first_stage_term`, plus `max_s(optimizer_s + gather_s)`. Fix upstream's `dp == 1` zero-optimizer bug.
6. Memory per stage (all **[from knowledge]**): weights `P_s*bytes_w`, grads, Adam states with ZeRO/FSDP sharding by `dp`, activations per Korthikanti with TP/SP/recompute, logits `mb*s*V/tp`, NCCL/FSDP buffers, a fragmentation factor with a band. `Fit` from the band vs `hbm_gb`.
7. Overheads (startup, checkpoint, eval, data stall, spot restart expectation) added to `run_s`.
8. Bands: log-normal combination. Each component carries `sigma` from fidelity (prior: Analytic 0.30, Probed 0.15; **these priors are my guesses, to be replaced by calibration**). Compute components add in quadrature on the log scale; comm components use larger sigma (paper: component errors up to 50%) and fabric `jitter`. Calibrated cells replace sigma with empirical conformal quantiles of `log(measured/predicted)`.

### 4.3 Wiring into webtrainer-harness and the PriceBook

- `spec.rs::Training` today is `{ total_steps, sec_per_step }`. Extend strictly (the parser already rejects unknown keys): `training: { total_steps, sec_per_step }` **or** `training: { total_steps, estimate: { model: <path|preset>, parallelism: {...}, train: {...}, fabric: <preset> } }`, exactly one of the two. `est_seconds` stays.
- `costmodel.rs::arm_seconds` returns `(Band, notes)`; `ArmEstimate` gains `run_seconds_band` and `usd_band` (`usd = secs * rate.usd_per_s + startup/idle`, applied to each quantile, so the band carries through `PriceBook` unchanged).
- `check_budget`: replace the flat `SAFETY_FACTOR = 1.5` by **p90 dollars** when `Fidelity::Calibrated` and the cell has passed the gate in 4.6; for `Analytic`/`Probed` keep `max(p90, 1.5*p50)` so an uncalibrated estimate is never more trusting than today. "Unknown stays unknown": no `GpuSpec` for the arm's `gpu` means no estimate, refuse (as `gpu_rate` already does).
- `plan` prints: step time band, run time band, dollars band, per-GPU memory and Fit, MFU, fidelity, and the assumption list. `Oom` blocks `run`.
- `RunRecord`: add the frozen plan reference (`estimate_id`, `inputs_sha256`, predicted p10/p50/p90 for step time, peak memory, dollars) to the sealed body so a prediction cannot be edited after the outcome is known. Training arms print additional `PTYK_METRICS` keys (existing mechanism, `record.rs::parse_metrics`): `steps`, `warmup_s`, `step_s_p50`, `step_s_p90`, `tokens`, `peak_mem_bytes`, `mfu_reported`. A schema bump (`SCHEMA_VERSION` 1 to 2) is needed for the new body fields **[the exact migration of v1 records is not designed]**.
- Shared hardware table: `costmodel::HW` moves to `estimator::hw::NOMINAL` and `roofline_ceiling_seconds` becomes a thin re-export so its tests keep passing.

### 4.4 Output and uncertainty contract

`Band` is always (p10, p50, p90). Contract tests: monotone, finite, `p50` equals the point estimate, total band wider than any single component band, dollars band = seconds band x rate. Report coverage next to every number once calibrated ("p90 covered 8/9 held-out runs"), and `fidelity` always. Never print a bare number.

### 4.5 Parity and unit tests that need no GPU

1. **Upstream parity (deterministic)**: feed `results/llemma_7b_4_2_2_P.csv` rows (`stage_fwd`, `stage_bwd`, `pp_p2p`, `dp_allreduce`, `update`; pp=4, m=8) into `timeline::compose`; require 9,465,235.0135 us (I reproduced this value by hand to all printed digits). This pins the Eq. 7 port independent of any regressor.
2. Byte-count and FLOP tests against Llama-7B/13B published parameter counts (6.74B, 13.0B) **[from knowledge]**.
3. Memory: ZeRO paper's worked numbers for a 7.5B model (about 120 GB baseline, 31.4 GB with ZeRO-1 at 64 GPUs) **[from knowledge; re-verify before encoding]**.
4. Property tests: monotonicity in micro-batch count, bubble fraction `(p-1)/(m+p-1)` for GPipe/1F1B, `dp==1` has non-zero optimizer time (the upstream bug), band ordering.
5. Fixture sanity: with the shipped A100 operator CSVs, the learned layer must reproduce its own training points within 10% (smoke test of the table lookup, not a validation).

### 4.6 Validation against our own measured RunRecords: calibration loop and acceptance

**Ground truth definition (differs from upstream on purpose).** For each completed training RunRecord: `step_meas` = median steady-state step time with the first `warmup_s` excluded; `run_meas` = `in_container_s` plus metered startup/idle (what `usd_metered` is built from); `mem_meas` = peak allocated bytes from the arm's metrics. Upstream scores against the *minimum* batch time, which flatters the model; we score against what we pay for.

**Loop.**
1. `plan` writes an `Estimate` and its `inputs_sha256`; `run` copies the reference into every record it seals (so prediction precedes outcome and is tamper-evident).
2. Probe campaign per new GPU type (a few dollars, harness arms): GEMM sweep (the 8 distinct GEMM shapes per model family plus a square sweep), attention/norm/elementwise, `nccl-tests` all-reduce / all-gather / reduce-scatter / send-recv at 4 B to 4 GB for each (tier, group size); WAN pair probe for decentralised sync. Output is ordinary RunRecords with metrics.
3. `webtrain-harness calibrate --records DIR --out calibration.json`: (a) fit per-(gpu, op-class) efficiency multipliers and per-(tier, collective) alpha, beta by robust (Huber) regression on log ratios, using `modelfold::ridgefold` for the fit; (b) compute split-conformal quantiles (`guardfold`) of `log(meas/pred)` per cell; (c) write a content-addressed `Calibration` and record which RunRecord ids it used.
4. Walk-forward evaluation only: calibration trained on records with `started_at` before T is scored on records after T. Seeds of the same job/arm are kept in the same fold (no leakage across seeds).
5. Re-run on every new batch of records; the `plan` output names the calibration id used.

**Acceptance metric (gate per cell = (gpu, count bucket, parallelism family, sharding)).**

| Metric | Definition | v1 gate to relax budget safety | v2 gate |
|---|---|---|---|
| Time MAPE | mean over held-out records of `abs(step_pred_p50 - step_meas)/step_meas` | <= 15% | <= 10% |
| Time P90-APE | 90th percentile of the same | <= 25% | <= 18% |
| Bias | median signed error | within +/-5% | within +/-3% |
| Band coverage | share of held-out `step_meas` inside [p10, p90] | 80% +/- 10 points | same |
| Band sharpness | mean `p90/p50` | <= 1.35 | <= 1.25 |
| Memory (safety) | `peak_pred_p90 >= mem_meas` for all held-out; MAPE of p50 | 100% no under-cover, MAPE <= 15% | MAPE <= 8% |
| Beats baseline | MAPE below that of "roofline at fixed 40% MFU" by at least 25% relative | required | required |
| Sample size | at least 20 held-out records across at least 3 distinct configs in the cell | required | at least 50 |

A cell that fails stays at the old rule (`max(p90, 1.5 x p50)`); a cell that passes may use `p90` directly in `check_budget`, which is the practical payoff (the flat 1.5 factor goes away only where evidence supports it). The 15%/10% targets are set against upstream's reported 5-15% with the caveat that its evidence is n=5 per cluster and minimum-time ground truth; I regard 10% on a mean-time target for a cloud-jittery fabric as ambitious and the v1 number as the realistic first milestone. **[targets are my judgement, not measured]**

**Honest limit to state in the first release.** Until probes and at least a first batch of real training records exist (README: "the arms exist as code but have not run on a real host; every dollar is an estimate"), every estimate is `Fidelity::Analytic` with wide bands. The crate's first useful output is the memory/Fit check and the MFU sanity bound, because those are physics-dominated; time and dollar bands tighten only as records accrue.

### 4.7 Build order

1. S: `hw`, `model`, `flops`, `band`, harness `plan` shows MFU-bounded step time band (Analytic). Parity test 1.
2. M: `memory` + `Fit`, `timeline` with Ddp/Zero1/Fsdp, bubble, overheads. Property tests.
3. M: harness schema bump, frozen-prediction fields, `PTYK_METRICS` training keys, `calibrate` skeleton and the acceptance report.
4. M: `estimator-probe` (tch GEMM) + `nccl-tests` parser + probe jobs; first H100 (Verda/Modal rates already in `PriceBook`) campaign.
5. L: decentralised sync model (`Distro`, `FoldMerge`, WAN probes); MoE/EP.

## 5. Risks and unknowns

1. **Accuracy claims are not independently verified.** 4.98%/9.38% are from the paper, n=5 per cluster, minimum-time target, one framework. I verified the arithmetic of the means, the Eq. 7 reproduction from the shipped CSV, and the 0.16%/1.1% discrepancies between README, CSV and paper, not the regressors or the measurements themselves.
2. **Ground-truth mismatch for billing.** Upstream predicts minimum batch time; Vista averages were up to 108% higher. A cost estimator must target mean/p90 wall time plus overheads; upstream says nothing on that.
3. **Hardware metadata inconsistencies in the paper.** Table V lists A100 "GPU Memory 40 GB HBM2" while the shipped data are named `NVIDIAA100-SXM4-80GB`; Vista is "H200-96GB" in the text and "GH200 120GB" in file names. Treat the shipped data as the 80 GB and GH200 variants, **[unverified]**.
4. **Data is narrow and not our hardware.** Only A100-80GB and GH200, fp16, GPT-NeoX shapes. Our prices cover H100/B200/L40S/A10/A100-40GB. Upstream data is a smoke fixture, not a prior. Probing is therefore unavoidable, and its cost (GPU-hours) must be budgeted through the harness itself.
5. **No licence risk on the repo, but the repo contains Apache-2.0 third-party files** under an MIT file. Rule: lift only from `Estimator/`. Paper is CC BY 4.0, cite it.
6. **Upstream code quality.** No tests, no CI, hard-coded vocab, `dp>1` optimizer bug, unsampled-topology failure mode, unused 1F1B helper, model-selection code missing (only winners shipped). Port logic, not structure.
7. **Architecture drift.** Upstream is GPT-NeoX (MHA, GELU 4d). Our models are Llama/DeepSeek (GQA, SwiGLU, MoE) and our trainer is torchtitan FSDP with compile and full recompute. Upstream's ZeRO-1 comm term does not describe our default; FSDP comm modelling is new work with no upstream evidence and **[from knowledge]** formulas only.
8. **Decentralised training is out of scope upstream.** Our central product risk: the biggest uncertainty (WAN bandwidth, peer churn, straggler sync) is exactly what upstream does not model. Treat step-time estimates for Peregrine-style runs as `Analytic` until WAN probes exist.
9. **Dependence on facts I did not verify:** `deploy-api` ability model, `lore-runner` job API, `metering-ingest` to RunRecord mapping, saga `ProviderKind` extension timing (README says a worker rejects the envelope today), margin `spend_rule` compile fix. `modelfold` `boost`/`ridgefold`/`guardfold` API shapes were seen only by directory listing and headers, not exercised.
10. **Formulas marked [from knowledge]** (ZeRO byte counts, Korthikanti activation memory, Narayanan FLOPs, FSDP comm volume, GPU datasheet numbers) must each be re-checked against the primary source and encoded with a test before use; none was re-read in this task.
11. **Execution hygiene.** Nothing from upstream was executed or imported. The shallow clone and the extracted paper text were deleted after reading.

## 6. Implementation notes (crate `webtrainer-estimator`, added after building it)

- Correction to 2.3: upstream's ring-step features (`layer_input_to_predictor_input.allreduce_*`) are never used. `rebuild_nccl_model` trains on the raw `shape` column (and `nodes`, `GPUsPerNode` for pooled files). The ring structure lives only in our analytic prior.
- Re-verified from the paper text (arXiv PDF): Table IV presets, Eq. 3-7, Table VIII (Llemma-7B 4-2-2 Perlmutter minimum 9.57 s). ZeRO Table 1 (7.5B/128B/1T rows) and Korthikanti Eq. 1/2/4/5 were read from the arXiv PDFs and are now test vectors, so the "[from knowledge]" flags in 3 #10 are discharged for those formulas; FSDP comm volume and GPU datasheet numbers are still unverified.
- Measured: with the shipped A100 sample files, our re-implemented learners give 9.409 s for Llemma-7B 4-2-2 versus upstream's 9.465 s (-0.6%) and the paper's measured minimum 9.57 s (-1.7%); this is one configuration, in-distribution.
