# Zeus (ml-energy/zeus): what to ADOPT, LIFT, RECREATE, SKIP

Research only. No code changed in any of our repos. Upstream was cloned shallow into
`/tmp/claude-0/-home-user/516393cd-0ecc-5083-a3e3-3876406e05b3/scratchpad/research-zeus/zeus-src` and read, never run
(the clone is deleted at the end of this task). Date of research: 2026-10-24.

Legend: **[R]** = read in source or docs. **[U]** = unverified (from memory or inference; check before relying on it).

---

## 0. Decision in one paragraph

Zeus is two things with different answers. The Python library (`zeus/`, ~9k lines of the `zeus.*` modules read) is a
training-loop integration layer (callbacks, torch/jax sync, pandas/sklearn); we do **not** adopt it, because our harness
direction is Rust. `zeusd/` is a **Rust, Apache-2.0, ~11k-line** privileged device daemon that already does what we need
at the device layer: NVML (via `nvml-wrapper`), AMD SMI (dlopen FFI, ABI 24/25/26), RAPL (powercap sysfs plus MSR/HSMP),
wraparound-safe cumulative energy, demand-driven power streaming, per-API-group JWT scopes, and a hardened systemd unit.
So: **ADOPT `zeusd` as-is for operator-side node reads now; LIFT its device modules into a new `energy-meter` crate;
RECREATE the optimisers (power cap, batch size) as small Rust modules driven by our own price book; RECREATE carbon and
tariff handling around AEMO and Aurora data; SKIP Perseus, Windows EMI, Apple/Jetson SoC, the Python callback layer and
the batch-size server.** Zeus's tenant isolation is not sufficient for our multi-tenant case (JWT scopes are per API group,
not per device or lease), so tenant-visible telemetry needs a lease-scoped front end that we write.

Big non-obvious finding: **the platform already measures GPU energy in two places, ad hoc, and measures none in
product code.** `modelfold/src/gpu/vulkan.rs` (`pub mod nvml`, dlopen of `libnvidia-ml.so.1`,
`nvmlDeviceGetTotalEnergyConsumption`) and `modelfold/examples/energy_bracket.rs` do exactly the Zeus window technique
for GPU 0 (and `bedrock/examples/simt_profile.rs` repeats it). Nothing records it into `RunRecord`, and
`hosting-runtime`'s `energy_kwh` / `carbon_kg_co2` meters are a **model**, not a measurement.

---

## 1. Licence, provenance, citations

| Item | Value |
|---|---|
| Repo | https://github.com/ml-energy/zeus |
| Commit read | `5202270e8721a1b323befea600391595353841d9` ("[Zeusd] Tracked operations (#295)"), committed 2026-10-21 [R] |
| Python package | `zeus/__init__.py`: `__version__ = "0.16.0"` [R] |
| Rust daemon | `zeusd/Cargo.toml`: `zeusd` 0.5.0, `license = "Apache-2.0"`, author Jae-Won Chung [R] |
| Licence | **Apache-2.0, verified three ways**: `LICENSE` is the full Apache 2.0 text (169 lines, only the unfilled appendix boilerplate, no project copyright line); `pyproject.toml` line 12 `license = "Apache-2.0"`; `zeusd/Cargo.toml` `license = "Apache-2.0"` [R] |
| NOTICE file | None in the tree [R] |
| Per-file headers | None: grep for `Copyright` / `SPDX` in `zeusd/src` and `zeus/` returned nothing [R] |
| Distribution | `cargo install zeusd` (README) and Docker image `mlenergy/zeusd` [R, README]; I did not check crates.io itself [U] |

Provenance rule for any lifted file (provenance notes only, no fork-and-follow): put at the top of each lifted file
`// Derived from ml-energy/zeus @ 5202270 (zeusd/src/<path>), Apache-2.0. Modified: <what>.`, keep a copy of the Apache-2.0
text in `energy-meter/LICENSES/Zeus-Apache-2.0.txt`, and add a line to the workspace third-party notices
(`ptyktos-coding-agent/THIRD-PARTY-NOTICES.txt` style). Our crates are `MIT OR Apache-2.0` (e.g. `webtrain-harness/Cargo.toml`);
Apache-2.0 lifted code is compatible, and the lifted files simply remain Apache-2.0. We do not track upstream afterwards.

Citations:
- Zeus: J. You, J.-W. Chung, M. Chowdhury, "Zeus: Understanding and Optimizing GPU Energy Consumption of DNN Training",
  USENIX NSDI 2023. Abstract: finds job- and GPU-level configurations for **recurring** training jobs using just-in-time
  energy profiling and online exploration-exploitation; 15.3% to 75.8% energy efficiency improvement across workloads
  (usenix.org/conference/nsdi23/presentation/you, fetched). Upstream asks that this paper be cited for the library in general
  (`docs/research_overview/index.md`) [R]. The two knobs (batch size, GPU power limit) are confirmed by the code
  (`zeus/optimizer/power_limit.py`, `zeus/optimizer/batch_size/`), not by the fetched abstract page.
- Perseus: J.-W. Chung, Y. Gu, I. Jang, L. Meng, N. Bansal, M. Chowdhury, "Reducing Energy Bloat in Large Model Training",
  SOSP 2024, arXiv:2312.06902. Up to 30% energy reduction without slowdown by removing "intrinsic" (pipeline stage
  imbalance) and "extrinsic" (stragglers in data-parallel pipelines) energy bloat; computes the iteration-time/energy Pareto
  frontier with a graph-cut algorithm; the problem is NP-hard so solutions are approximate (arXiv page and
  `docs/research_overview/perseus.md`, fetched).
- Also listed upstream, not read: Chase (ICLR workshop 2023, arXiv:2303.02508), ML.ENERGY Benchmark (arXiv:2505.06371),
  "Where Do the Joules Go?" (arXiv:2601.22076) [U].

---

## 2. Inventory: what Zeus contains (upstream paths and symbols actually read)

### 2.1 Device abstraction

| Area | Upstream path / symbol [R] | What it does |
|---|---|---|
| GPU trait + registry | `zeus/device/gpu/common.py` (`GPU`, `GPUs`, `EmptyGPUs`); `zeus/device/gpu/__init__.py::get_gpus()` | One abstract class per GPU with `get_total_energy_consumption`, `get_instant_power_usage`, `get_average_power_usage`, `set_power_management_limit`, `set_gpu_locked_clocks`, persistence mode. `get_gpus()` tries NVML, then AMD SMI, else `ZeusGPUInitError`. |
| NVIDIA | `zeus/device/gpu/nvidia.py` (`NVIDIAGPU`, `ZeusdNVIDIAGPU`, `NVIDIAGPUs._init_gpus`) | Total energy via `nvmlDeviceGetTotalEnergyConsumption` (mJ since driver load), only if arch >= Volta (`supports_get_total_energy_consumption`). Instant/average power through `nvmlDeviceGetFieldValues` with `NVML_FI_DEV_POWER_INSTANT` / `NVML_FI_DEV_POWER_AVERAGE`, scope probed once: GPU scope first, then module scope for Grace-Hopper style superchips (`_resolve_power_field_scope`; module scope includes CPU, and Zeus warns). Honours `CUDA_VISIBLE_DEVICES`; **refuses MIG** ("NVML currently does not support measuring the power or energy consumption of MIG slices"). If `ZEUSD_SOCK_PATH`/`ZEUSD_HOST_PORT` is set, uses the daemon for privileged calls. |
| AMD | `zeus/device/gpu/amd.py` (`AMDGPU`, `AMDGPUs`); Rust `zeusd/src/devices/gpu/amdsmi/{mod.rs,ffi.rs}` | Energy via `amdsmi_get_energy_count` (accumulator x resolution). **Validated at startup**: sleeps 0.5 s, compares counter delta to `power x time`, and only trusts the counter if the ratio is within (0.1, 10) (`AMDGPUs.__init__`, ~line 615-660). MI250/MI250X dual-die: odd-indexed chiplet reports no power, even-indexed reports the combined power of both dies; Zeus disables the odd chiplet and warns. Known driver bug ROCm/amdsmi#38 (counter advances at the wrong rate) is cited in `docs/zeusd/index.md`. Rust side loads `libamd_smi.so` at runtime, supports ABI 24, 25, 26 (ROCm 6.3+), and **serialises all AMD SMI calls on ROCm older than 7.2** (`AMDSMI_CALL_LOCK`, thread-safety bug). |
| CPU RAPL | `zeus/device/cpu/rapl.py` (`RAPLFile`, `RAPLCPU`, `RaplWraparoundTracker`); Rust `zeusd/src/devices/cpu/rapl.rs` (`RaplCpu::get_cpu_energy`, `get_dram_energy`) | Reads `/sys/class/powercap/intel-rapl/intel-rapl:N/energy_uj` and the `dram` sub-zone; container path `/zeus_sys/class/powercap/intel-rapl` (Docker masks the real one). Wraparound: Python spawns a poller process (sleep 1 s, 0.1 s near the max); Rust counts `raw < last_raw` per read **and** a 30 s keepalive in `DeviceExecutor::start` (`devices/executor.rs`, `devices/cpu/mod.rs` ~line 171) reads the counter even when nobody asks, so a wrap needs to be at least 30 s apart to be caught. Unit tests: `monotonic_increase_no_wraparound`, `single_wraparound`, `multiple_wraparounds`, `wraparound_to_zero`, `dram_wraparound`. |
| CPU control | `zeusd/src/devices/cpu/{msr.rs,hsmp.rs,power_limit_snapshot.rs}` | RAPL power limits and time windows through `/dev/cpu/N/msr` (`MSR_PKG_POWER_LIMIT` 0x610 etc.) and AMD EPYC socket limit through `/dev/hsmp` ioctl (`HsmpMessage`, size asserted 44). Original limits persisted so `reset` restores them. Not needed for measurement. |
| Windows CPU | `zeus/device/cpu/emi.py` | Energy Meter Interface IOCTLs (`RAPL_Package{N}_PKG/DRAM` channels, picowatt-hours to mJ). |
| SoC | `zeus/device/soc/{apple.py,jetson.py}` | Apple Silicon via external `zeus-apple-silicon`; Jetson via INA3221 rail files under `/sys/bus/i2c/drivers/ina3221*` polled by a helper process. |
| Not present | n/a | **No IPMI/DCMI, Redfish, PDU, or whole-node (wall-socket) source. No per-VM, per-container or per-process attribution** (only `get_current_rapl_zone_id(pid)` mapping a process to the RAPL package of its CPU affinity). |

### 2.2 Measurement windows, counters versus sampling, accuracy caveats

- `zeus/monitor/energy.py::ZeusMonitor` [R]: `begin_window(key)` / `end_window(key)`; many concurrent named windows; start
  state is the counter value (`MeasurementState`), result is `Measurement{time, gpu_energy, cpu_energy, dram_energy, soc_energy}`
  in joules (counter mJ / 1000). `sync_execution` (torch/jax/cupy) is called before the start read and before the end read so
  asynchronously dispatched GPU work lands inside the window. `end_window(cancel=True)` returns zeros and logs nothing.
- **Counter, not sampling, on Volta+**: energy = `E(end) - E(start)` from the driver's monotonic counter. Pre-Volta GPUs fall
  back to `zeus/monitor/power.py::PowerMonitor` (a spawned process sampling `nvmlDeviceGetPowerUsage` and integrating with
  `sklearn.metrics.auc`); the poll period is inferred by `infer_gpu_counter_update_period` (1000 back-to-back samples, finds
  the minimum interval between value changes, halves it, caps at 0.1 s).
- **Short-window zero problem**: `end_window` warns "energy consumption of one or more GPUs was measured as zero ... shorter than
  the GPU's energy counter update period"; `approx_instant_energy=True` substitutes `instant_power x elapsed`.
  `zeusd/src/main.rs` warns that many NVIDIA power counters refresh at most ~10 Hz. Our own `modelfold/examples/simt_gemv.rs`
  comment says the mJ counter ticks every ~10-100 ms and uses a dedicated >=300 ms pass [R, ours].
- **Thermal stability**: `zeus/profile.py` (`profile_parameters`, `measure`) determines a cooldown duration and measurement
  duration that give low-variance per-iteration energy (idle cooldown, warmup, then measured iterations; temperature read via
  `_read_avg_gpu_temperature`) [R]. Methodology is in an external blog post [U for its numbers].
- **Scope caveat**: GPU numbers are board power from the GPU's own sensors (GPU scope or module scope on Grace-Hopper), CPU
  numbers are RAPL package (+ DRAM sub-zone), so **neither is wall-socket energy**: PSU losses, fans, disks, NICs and
  non-RAPL DRAM are not included. RAPL itself is a model-based estimate on Intel [U: general knowledge, not in Zeus docs].
- RAPL energy files are root-only (mode 0400) since CVE-2020-8694; that is why `docs/getting_started/index.md` says CPU energy
  needs root, and why zeusd exists for reads [R].

### 2.3 Optimisers

**Power limit** (`zeus/optimizer/power_limit.py`) [R]
- `GlobalPowerLimitOptimizer(Callback)`: state machine `Ready -> Warmup -> Profiling -> Done` (pydantic models `Ready`,
  `Warmup`, `Profiling`, `Done`), advanced by `on_step_begin` / `on_epoch_end`. For each candidate limit (swept from the
  GPU's constraint range) it sets the limit, runs `warmup_steps`, opens a `ZeusMonitor` window for `profile_steps`, records
  `PowerLimitMeasurement{power_limit, energy, time}` (energy summed and time maxed with `all_reduce` across ranks), then picks
  the optimum and holds it. Epoch end during profiling cancels the window and retries that limit.
- Selectors (`OptimumSelector`): `Energy` (argmin energy), `Time` (argmin time), `ZeusCost(eta_knob, world_size)`
  (cost = `eta*energy + (1-eta)*max_power*time`, `zeus/utils/metric.py::zeus_cost`), `MaxSlowdownConstraint(factor)` (lowest
  limit whose time <= factor x time at max limit).
- Needs `SYS_ADMIN` (or root) to set the limit, or `zeusd`.

**Batch size** (`zeus/optimizer/batch_size/`) [R]
- Client (`client.py`) plus FastAPI/SQLAlchemy/Alembic **server** (`server/{router,optimizer,explorer,mab}.py`, `migrations/`).
  `JobParams` (`common.py`): `batch_sizes`, `default_batch_size`, `eta_knob`, `beta_knob` (early stop when cost exceeds
  `beta x best`), `target_metric`, `max_epochs`, `num_pruning_rounds`, MAB priors.
- Stage 1 `PruningExploreManager` walks batch sizes down then up from the default, dropping those that fail to reach the
  target metric. Stage 2 `GaussianTS` (`mab.py`): Gaussian-prior Thompson sampling over surviving batch sizes with reward
  = negative `zeus_cost` of each completed run. **It only makes sense for recurring jobs with a convergence target.**

**Perseus / pipeline frequency** (`zeus/optimizer/pipeline_frequency/`) [R]
- Client `PipelineFrequencyOptimizer(Callback)` registers ranks with a server over HTTP (`REGISTER_JOB_URL`, `GET_FREQUENCY_SCHEDULE_URL`),
  receives a per-forward/backward-op frequency schedule, and `FrequencyController` (`frequency_controller.py`) locks GPU
  clocks (`set_gpu_locked_clocks`, memory clock pinned to max) from a separate process.
- Server `server/scheduler.py::FrequencyScheduler` + `PointSolution` replay a schedule file; **the planner itself is the
  external `lowtime` package** (`pyproject.toml` line 45: extra `pfo-server = [... "lowtime" ...]`), not in this repo.
  Requires pipeline parallel degree (`JobInfo{pp_degree, dp_degree, tp_degree}`) and PyTorch (`import torch` in `optimizer.py`).

### 2.4 `zeusd` privilege separation [R]

- Single privileged process per node; unprivileged clients call it (README: "lets unprivileged applications safely change
  GPU configuration without granting them `SYS_ADMIN`").
- `config.rs::ApiGroup` = `gpu-control`, `gpu-read`, `cpu-read`, `cpu-control`, enabled by `--enable`; `/discover` and `/time`
  always on. Disabled group => 404 from `auth.rs::AuthMiddleware` regardless of token.
- Transports: UDS (default `/run/zeusd/zeusd.sock`, `--socket-permissions` default **666**, `--socket-uid/--socket-gid`), TCP
  (default `127.0.0.1:4938`, warns if no signing key), Windows named pipe with SDDL.
- Auth (`auth.rs`): HS256 JWT, `Claims{sub, scopes: Vec<ApiGroup>, exp}`; `required_scope(path)` maps path prefixes
  (`/gpu/set_*`, `/gpu/reset_*` => control; `/gpu/*` => read; likewise `/cpu`). **There is no device, tenant, lease, or
  time-window claim, and read routes take an unconstrained `gpu_ids` query (`routes/gpu.rs::GpuReadQuery`).**
- Concurrency: one OS thread plus ordered queue per device (`devices/executor.rs::DeviceExecutor`, bounded tracking of 1024),
  tracked asynchronous power-limit operations with retention and cancellation (`operations.rs`, `OperationLimits`).
- Demand-driven streaming: `power_streaming.rs` / `devices/gpu/power.rs` / `devices/cpu/power.rs`: pollers sleep with zero
  SSE subscribers (`subscriber_count`, `Notify`), default 20 Hz GPU and 10 Hz CPU, CPU power derived from energy deltas
  (`power_from_energy_delta`).
- Hardening (`packaging/systemd/zeusd.service`): `CapabilityBoundingSet=CAP_SYS_ADMIN CAP_SYS_RAWIO CAP_CHOWN`,
  `NoNewPrivileges`, `ProtectSystem=strict`, `ProtectHome`, `PrivateTmp`, `ProtectKernelModules`, `RestrictAddressFamilies=AF_UNIX AF_INET AF_INET6`,
  `SystemCallFilter=@system-service`; `ProtectKernelTunables=false` because control writes sysfs.
- `devices/gpu/command_override.rs`: for HPC users without root, replaces control writes with admin-blessed commands from a
  TOML file (argv without shell, placeholder allow-list, file ownership check). Irrelevant to us.
- Docs: `docs/zeusd/deployment.md` notes `CAP_DAC_READ_SEARCH` can read RAPL files but "also bypasses read permissions elsewhere".

### 2.5 Carbon and price handling [R]

- `zeus/monitor/carbon.py`: `CarbonIntensityProvider` ABC (`get_current_carbon_intensity`, `get_recent_carbon_intensity`,
  `update_period`, `history_length`), `ElectrictyMapsClient` (ElectricityMaps v3 `carbon-intensity/latest|history`, lat/lon,
  `estimate`, `emissionFactorType` direct or lifecycle; history is 24 hourly values; the request code I read sends **no API
  token header**). `CarbonEmissionMonitor` runs a helper process with a `ZeusMonitor`, closes a window at each hour boundary,
  and computes `gCO2eq = joules / 3.6e6 * intensity[hour]` per device (`_update_carbon_emissions`).
- `zeus/monitor/price.py`: `OpenEIClient` (OpenEI utility-rates API: `energy_rate_structure`, `energy_weekday_schedule`,
  `energy_weekend_schedule`), `EnergyCostMonitor` does the same hourly-bucket integration with a time-of-use tariff. OpenEI
  coverage is US utilities [U].

### 2.6 Things that are not in Zeus (relevant gaps for us)

Whole-node/wall power, per-VM attribution, MIG or shared-GPU attribution, tenant-scoped authorisation, a ledger or billing
concept, Rust library API (the daemon is the Rust surface; the measurement logic is Python), AEMO/Australian data.

---

## 3. Our side today (what decides the gaps) [R, ours]

- `webtrainer/webtrainer-harness/src/costmodel.rs`: cost = `(run seconds + startup + idle) x rate`; `metered_usd(rate,
  in_container_seconds)`; `roofline_ceiling_seconds` with a hard-coded `HW` table (L4, T4, A100-80GB, H100, B200, MI300X:
  HBM GB/s, TFLOPS, launch us), **no watts column**; `compare()` prints ratios only if `matched_quality`.
- `src/pricing.rs`: `Rate{usd_per_s, source, startup_s, idle_s}`, price book keyed `cloud/gpu`, `local_usd_per_hour`
  ("amortizes owned hardware"), unknown rate stays `None` and blocks the run. No electricity term.
- `src/record.rs::RunRecord`: fields incl. `in_container_s`, `usd_metered`, `usd_per_s`, `metrics` (parsed from the arm's
  final `PTYK_METRICS {...}` line, `METRICS_PREFIX`), `log_sha256`, content `id` = sha256 of canonical JSON of `body()`;
  `load_records` rejects an id mismatch. `SCHEMA_VERSION` in the body. **No energy, power or carbon field.**
- `src/runner.rs::run` / `spawn_and_wait` / `ssh_argv`: argv-only, `local` or `ssh host` (RunPod, DO, Verda, Slurm login
  node); Modal refused (no Rust SDK).
- `src/main.rs::execute()` builds the `RunRecord`; `cmd_run` enforces `check_budget(.., SAFETY_FACTOR=1.5)` before the run and
  stops when `spent >= budget_usd`. README: standalone crate, one dependency (hashtrinity), "no serde, no clap".
- `webtrainer/shared/metrics/src/lib.rs` (Peregrine client metrics): `nvml-wrapper = "0.11.0"` (`shared/metrics/Cargo.toml`),
  OpenTelemetry gauges `peregrine_gpu_usage_percent`, `peregrine_gpu_memory`, `peregrine_gpu_temp` (utilisation, memory, temperature
  only). **No power, no energy.** `telemetry/` (otel collector, prometheus, grafana dashboards) has no power panels (grep
  hits in dashboards were unrelated JSON).
- `modelfold/src/gpu/vulkan.rs` `pub mod nvml` (line ~903) and `modelfold/examples/energy_bracket.rs`: hand-rolled
  `dlopen("libnvidia-ml.so.1")`, `nvmlInit_v2`, `nvmlDeviceGetHandleByIndex_v2(0)`, `nvmlDeviceGetTotalEnergyConsumption`,
  `nvmlDeviceGetPowerUsage`; the example brackets any child process and prints `ENERGY_BRACKET mJ=.. s=.. avgW=.. exit=..`;
  doc comment recommends the difference method (run N and 2N tokens, `(E_2N - E_N)/N`).
- `hosting-runtime/crates/cost-esg/src/lib.rs`: `compute_esg(VmMetricsWindow, PowerProfile, EsgRates) -> EsgBreakdown{kwh,
  cost, kg_co2}`; **pure model** ported from PegaProx: `total_w = (active_w + idle_share_w + mem_w) * pue`,
  `kwh = total_w * running_hours / 1000`, `co2 = kwh * kg_co2_per_kwh`. `regions/launceston_tas.rs`:
  `LAUNCESTON_AURORA_BLENDED_KWH_AUD = 0.2389` (blend of Tariff 94 peak 0.25612 / shoulder 0.21464 / off-peak 0.20445 weighted by
  one bill), `TASMANIA_GRID_KG_CO2_PER_KWH = 0.10`.
- `hosting-runtime/crates/usage-collector`: `emit.rs::meters::{ENERGY_KWH="energy_kwh", CARBON_KG_CO2="carbon_kg_co2"}` among six
  meters; `build_events()` calls `compute_esg`; idempotency key `"{deployment_id}:{meter}:{window_start_unix}"`;
  `observer.rs` reads Proxmox RRD (`get_rrddata`), "running" inferred from memory; `config.rs` states node power numbers are
  "PegaProx generic - **not measured**", per-node core counts measured 2026-08-15, `unknown_nodes` counted when a node lacks a spec.
  Explicit comment: "Fixing that needs a measured idle wattage per node, which needs a power meter".
- `hosting-runtime/crates/metering-ingest`: `UsageEvent{deployment_id, tenant_id, meter, value, timestamp, idempotency_key}` -
  **no dimensions/metadata field** (so cannot tag measured vs modelled). Dedup via Valkey `SET NX`, POST to OpenMeter.
- `tasmanian-cloud/docs/fmea/compute-metering.md` FM on carbon factors: "the only real check is dashboard row 5, comparing
  billed `energy_kwh` against an actual PDU reading"; refresh obligation for the carbon factor from AEMO's monthly TAS feed.
- `tasmanian-cloud/docs/rfcs/0026-talos-workers-on-elphrd-hosts.md`: GPU workloads deferred ("no NVIDIA fleet"). Proxmox GPU
  passthrough is explicitly deferred (`proxmox-client/src/lib.rs` ~line 127).
- `ptyktos-coding-agent/crates/margin`: `services/ledger/src/event.rs` (`Event{event_id, tenant_id, event_type, amount: Dec,
  currency: Currency, accounting_class, realization, source_system, source_reference, evidence_ids, idempotency_key}`),
  `ledger.rs` (hash-chained JSONL `Journal`, `append()` invariants, `Snapshot.expense` described as "the arm-A cost series for A/B
  metrics", protected reserve 10 USDC), `packages/schemas/economic-event.schema.json` (currency enum **USDC, EURC**; event types
  include `fee.paid`; amount is a decimal string), `crates/spend_rule/src/lib.rs` (`ToolSpendCap`, `ToolCallCost{cost_usd_micros,
  iso_week}`, `SpendAggregator::{fold, evaluate}` -> `Allow|Deny|Exempt|NoCap`, deny reason `ToolSpendCapExceeded`).
- `saga/crates/saga-envelope`: README of the harness notes `ProviderKind` has no compute-job variant yet (envelopes are rejected today).

---

## 4. Mapping table

Effort: S = days, M = 1-3 weeks, L = more. "Where" names the crate/repo and whether it is a capability (library) or backend
service (daemon). No new orchestrator (per `tasmanian-cloud/CLAUDE.md`).

| # | Zeus capability (upstream) | Ours today | Gap | Verdict | Where it lives | Effort |
|---|---|---|---|---|---|---|
| 1 | GPU energy window via NVML total-energy counter (`ZeusMonitor`, `NVIDIAGPU.get_total_energy_consumption`; Rust `zeusd/src/devices/gpu/nvml.rs::NvmlGpu`) | `modelfold/src/gpu/vulkan.rs` `mod nvml` + `examples/energy_bracket.rs` (GPU 0 only, unsafe dlopen, not a product); `webtrainer/shared/metrics` has no power | No multi-GPU, no records, no reset/decrease handling, no CPU/DRAM, no AMD | **LIFT** `nvml.rs` + `GpuManager` trait shape into `energy-meter`; retire the modelfold copy later | New lib crate `energy-meter` (capability) in `hosting-runtime/crates/`, also built standalone for the harness | S |
| 2 | Pre-Volta power polling and integration (`PowerMonitor`, `infer_gpu_counter_update_period`) | none | Needed only where no energy counter exists (pre-Volta, AMD with bad counter, module scope) | **RECREATE** a trapezoid integrator (~100 lines) with update-period inference | `energy-meter::integrate` | S |
| 3 | AMD SMI (`amd.py`; `zeusd/src/devices/gpu/amdsmi/{mod,ffi}.rs`, ABI 24/25/26, call serialisation, counter sanity check, MI250 dual-die handling) | none; harness has `profile: rocm`, MI300X in `HW` and the README mentions RunPod AMD pods | Cannot meter AMD arms | **LIFT** `ffi.rs` and ABI probing; **RECREATE** the validation as a Rust startup self-test | `energy-meter` feature `amdsmi` | M |
| 4 | CPU + DRAM RAPL (`rapl.py`; `zeusd/src/devices/cpu/rapl.rs` read path, wrap tests) | `cost-esg` model only; `usage-collector` says node power "not measured" | No measured node CPU/DRAM energy to calibrate `PowerProfile` | **LIFT** read path and the five wraparound tests; drop control code. Quick win in the meantime: **ADOPT `zeusd` binary as-is** on PVE nodes (`--enable cpu-read`, UDS 0660 owned by the collector's group) | `energy-meter` feature `rapl`; node daemon `energyd` (backend service); consumer `usage-collector` | S (ADOPT) / M (LIFT) |
| 5 | CPU power capping: MSR and HSMP (`devices/cpu/{msr,hsmp,power_limit_snapshot}.rs`) | none | Not needed for metering; possible later "eco" tier | **SKIP** now | n/a | n/a |
| 6 | Windows EMI, Apple Silicon, Jetson (`emi.py`, `soc/*`) | none | Tas Cloud is Linux; no such fleet | **SKIP** | n/a | n/a |
| 7 | Named windows API (`begin_window/end_window`, concurrent windows, `sync_execution`, `cancel`, `approx_instant_energy`, `CUDA_VISIBLE_DEVICES` mapping, MIG refusal) | `energy_bracket.rs` brackets one child | No in-process windows, no device selection, no honest short-window flag | **RECREATE** as `energy_meter::Window`, keep the semantics (zero-energy warning becomes a `flags: ["window_shorter_than_counter_period"]` field, never silently approximated) | `energy-meter` | S |
| 8 | Thermally stable profiling (`zeus/profile.py`) | difference method in `energy_bracket.rs` doc | Variance control for per-token joules | **RECREATE** minimal cooldown+duration helper in the bracket bin (low priority) | `energy-bracket` bin | S |
| 9 | `zeusd` daemon: API groups, UDS/TCP, JWT scopes, per-device executor threads, demand-driven poller, tracked operations, systemd unit | Nothing equivalent. Runtime services use axum (`deploy-api`) and tokio | Need a node-local privileged reader that is multi-tenant safe | **ADOPT** unchanged for operator-only reads now; **LIFT** `executor.rs`, `power_streaming.rs`, `operations.rs` ideas and the systemd unit; **RECREATE** HTTP in axum with **lease-scoped claims** (see 6.4); drop command overrides | New backend service `energyd` (own crate in `hosting-runtime/crates/`), deployed by Galvanize/Ansible role on PVE hosts, privileged DaemonSet on Talos nodes | M (ADOPT S, lease-scoped front end M-L) |
| 10 | Power-limit optimiser (`GlobalPowerLimitOptimizer`, selectors `Energy/Time/ZeusCost/MaxSlowdownConstraint`) | none; `plan`/`run` fix hardware per arm | No energy-aware knob | **RECREATE** selectors (about 60 lines) plus the state machine, but select on **dollars** (time rate + tariff x energy), see 6.6 | `energy-opt` module in `energy-meter`; driven by harness job spec `power_cap_w: [..]` expanding to arms | S-M |
| 11 | Locked-clock controller (`FrequencyController`) | none | Needed by (10) variants and any DVFS arm | **RECREATE** (NVML `set_gpu_locked_clocks`, always reset on exit) | `energy-meter::control` (feature `control`, privileged) | S |
| 12 | Batch-size optimiser + server (pruning, Gaussian Thompson sampling, FastAPI/SQL) | none | Requires recurring jobs with a convergence target and many runs; our harness budgets are $15-scale with few seeds | **SKIP** the server; keep `zeus_cost` idea via item 10. Revisit only if a recurring training service appears | n/a | n/a |
| 13 | Perseus / pipeline frequency (client, server, `lowtime` solver) | none | Needs pipeline-parallel multi-GPU torch jobs; Peregrine/webtrainer clients are data-parallel over the internet, and we have no multi-GPU PP fleet | **SKIP** (idea-only: "slow the non-critical waiters" could inform straggler handling in the decentralised DP loop; unverified applicability [U]) | n/a | n/a |
| 14 | Carbon accounting (`CarbonEmissionMonitor`, `ElectrictyMapsClient`, hourly buckets x gCO2/kWh) | `EsgRates.kg_co2_per_kwh` is one static 0.10; FMEA says a stale factor "silently wrong ... ~30%" | No time-varying intensity, no provenance per interval | **RECREATE** `CarbonIntensityProvider` trait in `cost-esg` with providers: `Static` (today), `AemoTas` (monthly/5-min NEM feed, the source the FMEA already names), optional `ElectricityMaps`. Do not lift the Python (no auth header, `requests`, multiprocessing) | `hosting-runtime/crates/cost-esg/src/carbon.rs` (capability) | S-M |
| 15 | Electricity price / TOU (`EnergyCostMonitor`, `OpenEIClient`) | single blended 0.2389 AUD/kWh from Tariff 94 | Real tariff is time-of-use (peak/shoulder/off-peak figures are already in `launceston_tas.rs` comments) | **RECREATE** `TouTariff` (weekday/weekend schedule x rate), no OpenEI | `cost-esg/regions/launceston_tas.rs` | S |
| 16 | Distributed power streaming (SSE, `PowerStreamingClient`) | `runtime-metrics` Prometheus-text registry; harness `telemetry/` | Node power not exported | **RECREATE** as Prometheus gauges (`energy_device_power_watts`) and counters (`energy_device_joules_total`, reset-aware); **SKIP** SSE for tenants | `energyd` `/metrics`; Grafana panels in `observability/grafana-dashboards` | S |
| 17 | Device discovery (`GET /discover`: id, name, pci_address, `cumulative_energy_available`) | none | Need stable device identity and counter trust flag | **ADOPT** the concept (`DeviceInfo{uuid, pci, counter_trusted}`) | `energy-meter::device` | S |
| 18 | Temperature monitor (`monitor/temperature.py`) | `shared/metrics` already exports `peregrine_gpu_temp` | none | **SKIP** | n/a | n/a |
| 19 | Python callback layer, torch/jax sync, pandas/sklearn log analysis | `PTYK_METRICS` stdout protocol | n/a | **SKIP** | n/a | n/a |
| Beyond Zeus | Whole-node power (IPMI DCMI, Redfish, PDU) to ground-truth RAPL/model; per-VM attribution | FMEA row 5 asks for a PDU comparison; `config.rs` says a power meter is needed | Not in Zeus at all | **RECREATE** new sources behind the same `EnergySource` trait; attribution in `usage-collector` | `energy-meter::source::{ipmi,redfish,pdu}`; `usage-collector` | M-L |

---

## 5. Why not simply take everything: three judgement calls

1. **Zeus's optimisers assume recurring, well-instrumented training jobs** (NSDI'23: "recurring training jobs"). Our harness runs
   one-off paired comparisons (fold vs gradient) under a hard dollar budget. The part that transfers is *measure energy per
   arm and let the price book decide*, not the bandit.
2. **For rented GPU hosts, energy is already inside the hourly price.** RunPod/Verda/Modal rates in `pricing.rs` include power.
   Adding `kWh x tariff` on top would double-count. Energy is therefore a **shadow axis** (reported kWh and kgCO2e) for paid
   clouds and a **priced axis** only for `local` (owned) hardware where `local_usd_per_hour` is capex-only today.
3. **Zeus's tenant model is "trust the caller with a group scope".** That is fine for one operator talking to its own nodes
   and not fine for any path where a tenant can reach the daemon.

---

## 6. Concrete Rust design

### 6.1 Crate layout

```
hosting-runtime/crates/energy-meter/        (lib; std-only core, features: nvml, amdsmi, rapl, ipmi, control)
  src/lib.rs
  src/device.rs      DeviceInfo, DeviceKind{Gpu,CpuPackage,Dram,Soc,Node}, Scope{Gpu,Module,Package,Dram,Node}
  src/source.rs      trait EnergySource { fn devices(); fn read(&mut self, id) -> RawReading }
  src/nvml.rs        LIFT of zeusd NvmlGpu (nvml-wrapper) or std-only dlopen fallback (see 6.2)
  src/amdsmi/        LIFT of zeusd ffi.rs + ABI probe; self-test = counter vs power*dt ratio in (0.1, 10)
  src/rapl.rs        LIFT of zeusd rapl read path + wrap tests; container path /zeus_sys/...
  src/integrate.rs   trapezoid integration for power-only sources
  src/window.rs      Window{begin,end,cancel}, concurrent named windows, flags
  src/record.rs      EnergyRecord (6.3), canonical JSON writer (no serde in the std-only core)
  src/opt.rs         selectors + sweep planner (6.6)
  src/control.rs     (feature control) power cap / locked clocks with RAII reset
hosting-runtime/crates/energyd/             (bin; axum over UDS; lease-scoped; privileged)
hosting-runtime/crates/energy-bracket/      (bin; `energy-bracket [--json] -- cmd args...`, successor of modelfold energy_bracket)
```

Rationale: `webtrain-harness` is deliberately one-dependency (hashtrinity), std only (README, `Cargo.toml`). So the harness
should **not link** `energy-meter`. It should wrap the arm command with the `energy-bracket` binary, which prints one extra
final line `PTYK_ENERGY {...}` next to the arm's `PTYK_METRICS {...}` (same stdout protocol as `record.rs::METRICS_PREFIX`).
This works unchanged over `ssh` (copy the static binary to the GPU host, or build there), needs no privileges for NVML reads,
and keeps the arm binaries (fold or gradient) ignorant of energy.

### 6.2 NVML: `nvml-wrapper` or dlopen

- Use `nvml-wrapper` for `energyd` and the full library (zeusd uses `nvml-wrapper = "0.12"`; Peregrine's `shared/metrics` uses
  `0.11.0`; align to one version across the workspace). It loads `libnvidia-ml.so` at runtime and zeusd adds the fallback to
  `libnvidia-ml.so.1` when the unversioned symlink is missing (`init_nvml()`), which we should keep [R].
- For the std-only core used by `energy-bracket` on arbitrary rented hosts, keep the existing hand-rolled dlopen from
  `modelfold/src/gpu/vulkan.rs` (4 symbols, no crate dependency, "None = not present (honest skip)") but extend it to every
  device index and to `nvmlDeviceGetFieldValues`/`NVML_FI_DEV_POWER_INSTANT` for instantaneous power. Pick one at build time
  by feature; both implement `EnergySource`. [Whether `nvml-wrapper` is MIT/Apache-2.0 should be checked in `cargo deny`; U.]
- Always read **all** needed devices at the start and end of the window back to back, and record `raw_start`/`raw_end`.
  Treat `end < start` as a **driver reload / counter reset**: set flag `counter_reset`, mark the device sample invalid, fall back
  to `integrate` if a power series exists. Zeus's `end - start` has no such guard [R: `energy.py::end_window`].

### 6.3 `EnergyRecord` (joined into `RunRecord`)

```text
EnergyRecord (schema 1)
  method        "nvml_total_energy" | "nvml_power_integral" | "amdsmi_energy" | "rapl_energy_uj" | "ipmi_dcmi" | "model" | "none"
  coverage      list of scopes actually measured, e.g. ["gpu"], ["gpu","cpu_package","dram"]   // never claims wall-socket
  window        { start_unix_ns, end_unix_ns, wall_s }                                          // wall_s from monotonic clock
  devices[]     { id (uuid or pci), name, kind, scope, joules, raw_start, raw_end,
                  wraps, counter_reset, update_period_ms?, counter_trusted, flags[] }
  baseline_w    optional idle power sampled before the window (for the difference method)
  total_joules, total_kwh
  attribution   "exclusive_device" | "shared_unattributed" | "node_share(<method>)"
  pue           applied only to the derived wall-equivalent figure, recorded separately
  grid          { kg_co2e_per_kwh, source, as_of, basis: "average"|"marginal"|"lifecycle" }   // filled at join time, not at measure time
```

Join into `webtrainer-harness`:
- `record.rs`: add `energy: Option<EnergyRecord>` plus `kwh`, `kg_co2e`, `usd_energy: Option<f64>` to `RunRecord`; add them to
  `body()` so the content `id` covers them (tamper detection keeps working); bump `SCHEMA_VERSION`; `from_term` tolerates
  absence so old records still load.
- `main.rs::execute()`: if `arm.energy` (new spec key `energy: {meter: bracket|none, tariff_ref: ..}`) is set, wrap the argv
  with `energy-bracket --json --` before `runner::run`, and parse `PTYK_ENERGY` out of stdout next to `parse_metrics`.
- `spec.rs`: strict spec (unknown keys rejected) gains `energy` and, for optimiser arms, `power_cap_w`.

### 6.4 Privileged-daemon split so tenants cannot read other tenants' power

Three roles, three trust levels (mirrors Zeus's `ApiGroup` split but adds the missing dimension):

1. `energyd` (root or minimal capabilities; no network listener; UDS only; systemd unit derived from
   `zeusd/packaging/systemd/zeusd.service` with `CapabilityBoundingSet` reduced to what reads need: RAPL files need root-level
   read, NVML reads need none; control writes (`CAP_SYS_ADMIN`) are a **separate unit/socket** that is not installed on tenant-facing nodes).
2. **Operator-scope consumers** (`usage-collector`, Grafana scrape): get the raw per-device streams. Zeus-style group scopes are
   adequate here because the consumer is a first-party service on the same node/mesh.
3. **Tenant-scope consumers** (a customer-visible ESG number, a guest agent, a harness arm on a shared box): get only
   **lease-scoped, quantised, cumulative** energy. Differences from Zeus (verified gap, 2.4): claims carry
   `{tenant_id, lease_id, device_uuids[], nbf, exp, scope}`; the daemon resolves `lease_id -> devices` from the scheduler's
   lease table (the `fleet-lease`/saga lease concept) and **ignores any `gpu_ids` in the request** (tenant boundary enforced at
   the resolver, hard rule 6 in `tasmanian-cloud/CLAUDE.md`); responses are energy since lease start, rounded (for example to
   1 J and 1 s), never instantaneous watts, never other devices, never the node total.

Privacy side-channel rules baked into the daemon: no tenant read path for RAPL at all when more than one tenant shares the
package (PLATYPUS-class attacks use RAPL as a side channel; CVE-2020-8694 is why the files are 0400 [R] - exact attack scope
[U]); no tenant access to shared GPUs (MIG, MPS, time-slicing) because NVML cannot attribute those (Zeus itself refuses MIG [R]);
rate-limit and coarsen timestamps on any tenant endpoint; audit every read to the hash-chained audit trail
(`audit-chain-verifier` crate exists).

Deployment fit (from `tasmanian-cloud/CLAUDE.md`, RFC 0026): PVE hosts are Debian (systemd + Galvanize role, alongside
`pegaprox-hardening`); Talos workers have no shell, so the same binary ships as a privileged DaemonSet mounting
`/sys/class/powercap` read-only (Zeus's own Docker recipe mounts `/sys/devices/virtual/powercap` to `/zeus_sys/...`, and its Rust code
checks that path first, `rapl.rs::RAPL_DIR` [R]). No new orchestrator: `energyd` is a node service registered like
`fleet-daemon`; the saga/`workflow-worker` path asks for a lease and the lease table is the only source of authorisation.

### 6.5 How energy feeds cost, metering and the ledger

1. **Harness cost model** (`costmodel.rs`, `pricing.rs`):
   - `Rate` gains `usd_per_kwh: Option<f64>`, `pue: f64`, `kg_co2e_per_kwh: Option<f64>`, `energy_included_in_rate: bool`
     (true for paid clouds, false for `local`). Unknown tariff on a `local` arm with `energy.meter` on blocks the run, same
     "unknown stays unknown" rule as GPU rates.
   - `metered_usd` stays the time term; add `metered_energy_usd = kwh * pue * usd_per_kwh` **only when `!energy_included_in_rate`**.
     For paid clouds report kWh and kgCO2e but do not add dollars.
   - `ArmSummary` gains `kwh_per_run`, `kg_co2e_per_run`, `joules_per_quality_point`; `Cmp` gains `energy_ratio`, printed only
     when `matched_quality` (same discipline as `usd_ratio`/`time_ratio`: a cheaper-energy run at worse quality is a different product).
   - `plan`: extend the `HW` table with a nominal board-power column (TDP-class figures per GPU, to be sourced from vendor
     spec sheets and marked ESTIMATE until a metered run replaces them; do not copy numbers from memory) and print
     `est_kwh = est_seconds x nominal_W x utilisation / 3.6e6` beside the dollar estimate.
2. **Hosting metering** (`usage-collector`, `cost-esg`, `metering-ingest`):
   - Keep `meters::ENERGY_KWH` and `CARBON_KG_CO2` names. Add a node-level **measured** source: per window, node RAPL
     package+DRAM kWh from `energyd`, calibrated against a PDU/DCMI reading (the FMEA's row-5 check), apportioned to guests by
     measured CPU-seconds and allocation (idle split by allocation) instead of `PegaProx`'s 8/32 core share. Fall back to
     `compute_esg` and record `basis=modelled` when `unknown_nodes` or the daemon is down.
   - **Do not double-emit.** Measured and modelled values share the key `"{deployment_id}:{meter}:{window_start_unix}"`;
     `UsageEvent` has no dimension field, so the collector must choose one source per window deterministically and the
     choice must be logged. Adding a `source` attribute to `UsageEvent` is a small `metering-ingest` change (S) and is the right fix.
   - Measured RAPL is CPU+DRAM only; multiply by a documented `PUE` and a documented non-RAPL overhead factor, both from the region file with provenance, never invented.
3. **Margin ledger / spend rules** (`ptyktos-coding-agent/crates/margin`):
   - The ledger's currency enum is `USDC | EURC` and amounts are exact decimals; **kWh and kgCO2e are quantities, not money, and
     must not be posted as `amount`**. Quantities stay in OpenMeter meters and in the content-addressed `RunRecord`/`EnergyRecord`.
   - The **dollar value** of energy for a run is an expense: post `fee.paid` (`accounting_class: expense`, `realization: realized`) with
     `idempotency_key = "energy:" + RunRecord.id`, `source = {system: "ledger"|"manual" (schema enum has no "meter"; add one), reference:
     RunRecord.id}`, `evidence_ids` = UUIDv5 of the record id (the schema wants UUIDs). `Snapshot.expense` then carries energy
     cost into the existing A/B cost series. FX: `local` arms price in AUD (Aurora) while the ledger is USDC; convert at
     post time with a recorded rate, never in the ledger.
   - **Pre-call gating** reuses `margin-spend-rule`: `ToolCallCost{tenant_id, tool_name, cost_usd_micros, iso_week}` already folds
     "downstream cost". Feed `evaluate()` with the harness `plan` estimate (time + energy dollars) for tool `train.run`, fold the
     metered value afterwards. A carbon budget needs a second cap dimension (`co2e_grams` beside `cap_usd_micros`): a small additive
     change to `ToolSpendCap`/`RunningSpend` (S), unrelated to the ledger's money invariants.

### 6.6 Plugging an energy-aware optimiser into harness arms

The harness already compares **arms** with `seeds`. An energy sweep is just more arms:

- Job spec: `sweep: {power_cap_w: [200, 250, 300, 350, 400, 450], selector: min_usd | max_slowdown(1.1) | min_energy}`
  expands (in `spec.rs`) into one arm per cap, command wrapped by `energy-bracket --cap-w {cap}` (which sets the NVML limit
  before exec and resets it after, RAII, requires the control feature and root on the rented host; hosts that forbid it, for
  example some container pods, will report `control_denied` and the arm is marked unmeasurable [U which providers allow it]).
- Selection happens in `report`, not at run time: with measured `(seconds, joules)` per cap, pick
  `argmin( usd_per_s_total * seconds + usd_per_kwh * joules / 3.6e6 )`. This **replaces Zeus's `eta_knob`** (`zeus_cost = eta*E +
  (1-eta)*MaxPower*T`) with actual prices, so the trade-off is no longer a free parameter. `MaxSlowdownConstraint` and `Energy`
  selectors stay as named policies. Cost of the sweep itself is budgeted by the existing `check_budget` (6 caps x short
  profiling runs, not full training).
- Online variant (later): Zeus-style in-loop profiling needs the arm to expose step boundaries; start with offline sweeps.
- Batch-size tuning stays out of scope (item 12 above); a batch-size sweep can be expressed as arms in the same spec without a bandit.

### 6.7 Build order

1. **S, now**: `cargo install zeusd` on one PVE node with `--enable cpu-read`, UDS mode 0660 and `--socket-gid` for the collector; read
   `GET /cpu/get_cumulative_energy` and compare against a PDU or DCMI reading to see how wrong `cost-esg` is. (Does not run
   anywhere until someone decides; it is the cheapest experiment.)
2. **S-M**: `energy-meter` core (nvml dlopen + rapl read path + Window + EnergyRecord) and `energy-bracket`; wire `PTYK_ENERGY` into
   `webtrain-harness` (`record.rs`, `main.rs`, `costmodel.rs`, `pricing.rs`).
3. **M**: `cost-esg` TOU tariff and `CarbonIntensityProvider`; `usage-collector` measured-node path with the `source` field in `UsageEvent`.
4. **M**: AMD SMI; power-cap sweep arms.
5. **M-L**: `energyd` with lease-scoped tenant endpoints and audit trail, only when a tenant-visible energy product or a shared
   GPU product exists. (There is no NVIDIA fleet today, RFC 0026.)

---

## 7. Risks

| Risk | Detail | Mitigation |
|---|---|---|
| **No hardware access in VMs/containers** | RAPL is not available in most KVM guests and is hidden by Docker by default (Zeus mounts it under `/zeus_sys`, `rapl.rs::CONTAINER_RAPL_DIR`); BinaryLane VPS guests will almost certainly have none [U]. NVML in a container needs the NVIDIA container toolkit. With **VFIO GPU passthrough** the host driver is unbound, so only the guest can read NVML [U, standard behaviour] and the value is tenant-supplied. | `EnergyRecord.method = "model"` fallback with explicit flag; guest-reported energy tagged `source=guest_reported` and never used for billing without a host cross-check; micro-VMs (`wt-computers-microvm`, `lore-runner/executor-microvm`) meter at the host, not in the guest. |
| **Counter wrap and resets** | RAPL 32-bit-style counters wrap in minutes to tens of minutes under load (exact period depends on `max_energy_range_uj`, U). zeusd's 30 s keepalive protects against one missed wrap, but a stopped daemon loses energy during the gap. NVML counter resets on driver reload; Zeus `end-start` can go negative. AMD counter can be wrong by a factor (ROCm/amdsmi#38). | Keepalive reader at <= wrap/4, persisted last raw value, `counter_reset`/`wraps` fields, AMD self-test, drop device from a record rather than guess. |
| **Short windows and update period** | Window shorter than the counter tick returns 0 (Zeus warns); power fields update at ~10 Hz on many GPUs. | Minimum window rule in `energy-bracket` (flag, do not approximate silently); difference method (N vs 2N) for per-token energy; thermal cooldown option. |
| **Shared-GPU and node attribution** | NVML gives no per-process or per-MIG energy (Zeus refuses MIG). RAPL is per package, not per VM. MI250 reports two dies as one. Idle baseline dominates for small jobs. | Exclusive-device leases for measured billing; for shared devices only `shared_unattributed` plus a model split; always report idle baseline separately. |
| **Not wall-socket energy** | GPU board power plus RAPL excludes PSU loss, fans, storage, network; Grace-Hopper module scope includes CPU. | `coverage` field, PUE and overhead factors with provenance, PDU/DCMI ground-truth check (FMEA row 5). Never label a value "total facility energy". |
| **Privacy side channels from power telemetry** | High-rate power can leak workload activity (model/batch signatures) across tenants; RAPL is a known side channel (CVE-2020-8694). Zeus tokens do not restrict devices, and the UDS default is mode 666 [R]. | Lease-scoped claims, quantised cumulative energy for tenants, no raw RAPL to tenants, socket mode 0660 with explicit group, audit all reads. |
| **Double counting** | Paid-cloud rates already include energy; measured and modelled `energy_kwh` share one idempotency key. | `energy_included_in_rate` flag; one-source-per-window rule; add `source` to `UsageEvent`. |
| **Stale grid factors** | Single constant 0.10 kg/kWh drifts ~30% over years (FMEA); average versus marginal intensity changes conclusions (Basslink imports raise TAS intensity). | Time-varying provider with `as_of`/`basis`; refuse to price carbon from a provider whose data is older than a stated horizon. |
| **Supply chain and maintenance** | Lifted code is a snapshot; AMD SMI ABI changes per ROCm release; `nvml-wrapper` major bumps. | Pin ABI list, run the self-test at startup, `cargo deny` entry; we do not track upstream by decision. |
| **Zeus-specific code smells noticed** | Carbon client sends no auth header (ElectricityMaps normally requires a token, U); batch-size server needs a DB; Perseus needs an out-of-tree solver. | Not lifted. |

---

## 8. What was not verified

- No Zeus code was run; no accuracy numbers were reproduced. The blog posts (thermal stability, Perseus, Zeus) were not read beyond
  the pages named above; percentages quoted are from the arXiv/USENIX abstracts.
- The crates.io publication state of `zeusd`, licences of `nvml-wrapper`/`libloading`, and OpenEI geographic coverage were not checked.
- RAPL wrap period, NVML counter tick rate (modelfold comment says ~10-100 ms), VFIO/NVML visibility, provider policies on
  setting power limits, and non-RAPL overhead factors are assumptions flagged [U].
- `hosting-runtime` and `webtrainer` were not built or tested; their mentions come from reading source and docs.
