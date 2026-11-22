# SkyPilot: what to adopt, lift, recreate or skip for the training/compute cost platform

Research date 2026-10-24. Read-only on our repos. Upstream cloned shallow, read as untrusted text, never executed, then deleted.

## 1. Licence and provenance

* Upstream: https://github.com/skypilot-org/skypilot, shallow clone of default branch, commit `f73b735cb1c062f2d95531d9327803362a5ca084` (committed 2026-10-23), `sky/__init__.py` says `__version__ = '1.0.0-dev0'`.
* Licence file: `LICENSE` at the repo root is the unmodified Apache License 2.0 text (md5 `5428072c7be2b87602d957864f9d0e07`, 183 lines). The appendix boilerplate is left as `Copyright [yyyy] [name of copyright owner]`, so there is no named copyright holder in the file. Source files carry no per-file headers (not exhaustively checked). The same file also reproduces a second Apache-2.0 notice for `examples/docker/detectron2/` (Copyright 2019-2022 detectron2 developers, git revision `0cebda53...`); we would not touch that directory. There is no `NOTICE` file at the repo root (`ls` shows none).
* Decision: Apache-2.0 permits lifting code, modifying it, and shipping it in our product. Obligations are: keep the licence text, state changes, keep any NOTICE. We do not fork or follow upstream. Record provenance in each recreated module's header as: `Design adapted from SkyPilot (Apache-2.0) <file path> @ f73b735, 2026-10-23; reimplemented in Rust, no code copied` (or `portions copied` plus a THIRD-PARTY-NOTICES entry if any text is actually copied). lore-runner already has a `THIRD-PARTY-NOTICES.md` pattern (cirun-agent attribution) to follow.
* Catalog data is a separate matter. Prices live in a different repo, `skypilot-org/skypilot-catalog`, not in the code repo (`sky/skylet/constants.py:1009`: `HOSTED_CATALOG_DIR_URL = 'https://raw.githubusercontent.com/skypilot-org/skypilot-catalog/master/catalogs'`, `:1010` S3 mirror, `:1011` `CATALOG_SCHEMA_VERSION = 'v8'`). I fetched `.../skypilot-catalog/master/LICENSE` and got HTTP 404; the repo's visible file list is `.github`, `catalogs`, `.metadata.yml`, `README.md`, and the README says "Catalogs are updated every 7 hours" with AWS, GCP and Lambda refreshed by GitHub Actions. So the catalog repo has no licence file (verified for LICENSE path only; I did not check the GitHub licence sidebar). Decision: we do not copy or redistribute their CSVs. We generate our own catalog from the providers' own endpoints (section 4). We may read their CSV read-only as a cross-check oracle (diff, alert on drift), never stored in our repos. Prices are facts from providers, so our own fetch is clean.

## 2. SkyPilot inventory (what I read, with paths)

All paths are relative to the upstream repo root.

### 2.1 Catalog and price data
* `sky/catalog/README.md`: catalog = "instance type offerings, their pricing and data transfer costs"; `data_fetchers/fetch_*.py` are standalone scripts that produce the pricing CSVs. Its claim that GCP is produced by "crawling GCP websites" is stale: `fetch_gcp.py` calls the Cloud Billing Catalog API (`discovery.build('cloudbilling','v1')`, `get_skus`, `GCE_SERVICE_ID = '6F81-5844-456A'`).
* `sky/catalog/common.py`
  * `InstanceTypeInfo(NamedTuple)`: cloud, instance_type, accelerator_name, accelerator_count, cpu_count, device_memory, memory, price, spot_price, region. This is the row model.
  * `read_catalog(filename, pull_frequency_hours)`: reads `~/.sky/catalogs/v8/<cloud>/vms.csv`; if absent or older than `pull_frequency_hours` and the file has not been locally modified (md5 sidecar in `.meta/`, `is_catalog_modified`), downloads from the hosted URL, falls back to the S3 mirror on HTTP 429 (comment cites GitHub rate limits after 2025-05), on failure keeps the cached file and touches its mtime. Writes atomically (temp file then rename) under a filelock.
  * `get_hourly_cost_impl`: selects rows by instance type, region, zone; column `Price` or `SpotPrice`; takes `idxmin`; raises `ValueError` if all NaN. On-demand prices are asserted identical across zones in a region.
  * `get_instance_type_for_accelerator_impl`: filter by `AcceleratorName` (case-insensitive fullmatch) and `AcceleratorCount`, then cpus/memory/region/zone, then `max_hourly_cost`, then `sort_values(price, ascending=True)`. Fuzzy candidates when no match.
  * Config-priced "virtual" clouds (Kubernetes, Slurm): `resolve_pricing_config`, `get_hourly_cost_from_pricing` take `{cpu: $/vCPU/h, memory: $/GB/h, accelerators: {Name: $/accel/h}}` from the user config; accelerator instances cost `count * rate` and ignore cpu/memory rates; unlisted accelerator costs $0.00. This is the pattern for our owned/local hardware (`local_usd_per_hour` in our PriceBook).
* Row columns (from `fetch_runpod.py` `USEFUL_COLUMNS` and the live Verda CSV header I fetched): `InstanceType, AcceleratorName, AcceleratorCount, vCPUs, MemoryGiB, GpuInfo, Region, AvailabilityZone, Price, SpotPrice` (Verda's CSV: `InstanceType,UpstreamCloudId,vCPUs,MemoryGiB,AcceleratorName,AcceleratorCount,GpuInfo,Region,Price,SpotPrice`).
* How each CSV is produced (`sky/catalog/data_fetchers/`):
  * `fetch_aws.py`: public EC2 price list `https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/current/{region}/index.csv` (`PRICING_TABLE_URL_FMT`, no auth needed) joined with `describe_spot_price_history` via boto3 (needs credentials), `ALL_REGIONS` list, multiprocessing pool.
  * `fetch_gcp.py`: Cloud Billing Catalog API SKUs plus Compute API for machine types, GPUs, TPUs; has hand-maintained tables (`HIDDEN_TPU_DF`, `TPU_V4_ZONES`).
  * `fetch_verda.py`: OAuth client credentials (`VERDA_CLIENT_ID`, `VERDA_CLIENT_SECRET`, `~/.verda/config.json`), base `https://api.verda.com/v1`, endpoints `/instance-types` (fields `price_per_hour`, `spot_price` or `spot_price_per_hour`; if no spot price it falls back to on-demand price) and `/instance-availability?is_spot=true|false`. About 1 minute per run.
  * `fetch_runpod.py`: needs `RUNPOD_API_KEY`; GraphQL `gpuTypes` with `securePrice`, `communityPrice`, `secureSpotPrice`, `communitySpotPrice`, `lowestPrice(input:{gpuCount})`; region-to-zone tables hard-coded with a TODO ("currently there is little documentation or API"); CPU instances from `securePrice`, `SpotPrice` None.
  * Also: `fetch_azure.py` (359 lines), `fetch_nebius.py`, `fetch_lambda_cloud.py`, `fetch_vast.py`, `fetch_fluidstack.py`, `fetch_cudo.py`, `fetch_hyperbolic.py`, `fetch_ibm.py`, `fetch_seeweb.py`, `fetch_shadeform.py`, `fetch_mithril.py`, `fetch_vsphere.py` (not read in detail). No Modal fetcher exists in the clouds list.
* Refresh: hosted catalog says every 7 hours (catalog repo README, via fetch). Client pull frequency is a per-cloud argument to `read_catalog`.

### 2.2 Optimizer (`sky/optimizer.py`, 2040 lines)
* `Optimizer.optimize(dag, minimize=OptimizeTarget.COST, blocked_resources, quiet)`; target is COST or TIME.
* `_fill_in_launchable_resources`: for each requested `Resources`, calls `cloud.get_feasible_launchable_resources(r, n)` on each enabled cloud in parallel (`subprocess_utils.run_in_parallel`), assumes the list is price-sorted by the catalog, takes the cheapest instance type per cloud, then `resources_utils.make_launchables_for_valid_region_zones` fans out to region/zone launchables (on-demand batched per region, spot per zone because AWS spot prices vary by zone). Prints "Did you mean" fuzzy accelerator names and per-reason hints on failure; honors `blocked_resources` (the failover mechanism).
* `_estimate_nodes_cost_or_time`: runtime defaults to 1 hour (`estimated_runtime = 1 * 3600`) unless `task.time_estimator_func` is set; cost = `resources.get_cost(runtime) * max(num_nodes - reserved_available, 0)`.
* `Resources.get_cost(seconds)` (`sky/resources.py:1871`): `(instance hourly + accelerator hourly) * hours`, using the cheapest JOINT price over regions that offer both when no region is pinned (explicit bug-fix comment about GCP a2-megagpu). Nothing for startup, idle, disk, or egress inside the hourly price.
* Egress: `Optimizer._egress_cost(src, dst, gb)` is 0 within the same cloud, else `src_cloud.get_egress_cost(gb)`. AWS (`sky/clouds/aws.py:702`) hard-codes tiers from US-East-Ohio ($0.09/GB first, 0.085 over 10 TB, 0.07 over 50 TB, 0.05 over 150 TB; comment: "Not accurate as the pricing tier is based on cumulative monthly usage"). GCP (`gcp.py:409`) 0.12/0.11/0.08 per GB. RunPod, Verda, Lambda (`runpod.py:151`, `verda.py:172`, `lambda_cloud.py:136`) return 0.0. Egress time assumes 10 Gbps (`_egress_time`, "FIXME: estimate bandwidth between each cloud-region pair"). The DAG cost has a FIXME that multi-node egress is not accounted.
* Search: `_optimize_by_dp` for chains (dp over node x resources with `dp_point_backs`), `_optimize_by_ilp` for general DAGs using `pulp` + `networkx`.
* `Resources` fields relevant to us (`sky/utils/schemas.py` `_get_single_resources_schema`): `cloud, region, zone, infra, cpus, memory, accelerators, instance_type, use_spot, job_recovery, volumes, disk_size, disk_tier, network_tier, local_disk, max_hourly_cost, ports, labels, image_id, autostop, priority`, plus `any_of` and `ordered` candidate lists (`get_resources_schema`). `max_hourly_cost` is a per-hour price cap filter applied inside `get_instance_type_for_accelerator_impl`; it is not a job budget.

### 2.3 Spot and managed jobs (`sky/jobs/`)
* `README.md`: Task (unit of work), Job (a DAG; pipeline of tasks supported). A controller process per job runs the lifecycle; state machine `PENDING -> STARTING -> RUNNING -> RECOVERING -> RUNNING`, terminals `SUCCEEDED, FAILED, FAILED_SETUP, FAILED_NO_RESOURCE, FAILED_PRECHECKS, ...` (`state.py` `ManagedJobStatus`, line 768). Separate internal "schedule state" limits controller parallelism (`scheduler.py`).
* Preemption detection: `controller.py` polls job status every `JOB_STATUS_CHECK_GAP_SECONDS = 15` (`jobs/utils.py:92`); when the job status is unreadable it checks the cluster via `backend_utils.refresh_cluster_status_handle`, with a grace period before concluding "Cluster is preempted or failed" (around `controller.py:1659-1741`).
* `recovery_strategy.py`: `StrategyExecutor` (`RETRY_INIT_GAP_SECONDS = 60`, exponential `common_utils.Backoff`), `should_restart_on_failure` counts user-code failures against `max_restarts_on_errors` and bypasses the counter for `recover_on_exit_codes`. Registered strategies: `FAILOVER` (stay in the same region, fail over after timeout, `_MAX_RETRY_CNT = 240`, "Retry for 4 hours") and `EAGER_NEXT_REGION` (the registry default, `default=True`) class `EagerFailoverStrategyExecutor` (terminate, relaunch blocking the previous region first, then retry whole search space forever). `_launch(max_retry=...)` loops through the optimizer with a growing blocked set.
* The recovered job restarts its command; resumption relies on the user writing checkpoints to a bucket mounted with `MOUNT`, which survives preemption (design pattern, `sky/data/storage.py`).
* `sky/serve/spot_placer.py` (SpotHedge): `Location(cloud, region, zone)`, `DynamicFallbackSpotPlacer` registered as `dynamic_fallback`; `serve/autoscalers.py` `FallbackRequestRateAutoscaler` keeps `base_ondemand_fallback_replicas` and optional `dynamic_ondemand_fallback` on-demand replicas covering preempted spot ones.

### 2.4 Autostop and autodown
* `sky/skylet/autostop_lib.py`: `AutostopConfig(autostop_idle_minutes, boot_time, backend, wait_for, down, hook, hook_timeout)`; `AutostopWaitFor` = `jobs_and_ssh` (default `DEFAULT_AUTOSTOP_WAIT_FOR`), `jobs`, `none`.
* `sky/skylet/events.py` `StopEvent`: runs every 60 s (`EVENT_INTERVAL_SECONDS = 60`) on the cluster inside the `skylet` daemon (event loop every 20 s, `EVENT_CHECKING_INTERVAL_SECONDS`). Resets the idle clock when jobs/managed jobs/ssh sessions are active, otherwise fires stop (or down when `autostop.down`) once `minutes_since_last_active >= autostop_idle_minutes`. Lifecycle hooks (`hook`, `hook_timeout`) run before teardown (`docs/source/reference/lifecycle-hooks.rst`). The decision is made ON the node, which is why it survives a dead client.

### 2.5 Multi-cloud, Kubernetes, on-prem
* `sky/provision/__init__.py`: a provisioner interface routed by cloud name via `_route_to_cloud_impl`: `bootstrap_instances, run_instances, stop_instances, terminate_instances, wait_instances, get_cluster_info, query_instances, open_ports, cleanup_ports, apply_volume, ...`. One package per cloud under `sky/provision/` (aws, azure, gcp, kubernetes, runpod, verda, lambda_cloud, nebius, vast, slurm, ssh, ...).
* SSH node pools: `sky/ssh_node_pools/` (`constants.py` `DEFAULT_SSH_NODE_POOLS_PATH = ~/.sky/ssh_node_pools.yaml`) with `deploy/deploy.py` installing k3s (`INSTALL_K3S_EXEC='server --cluster-init ...'`, HA mode) on listed hosts; `sky/clouds/ssh.py` `class SSH(kubernetes.Kubernetes)`. I.e. "bring your own machines" = SkyPilot installs Kubernetes on them and then treats them as a k8s cloud. Pool YAML: `my-cluster: {hosts: [1.2.3.4, ...]}` plus ssh user/key options (`docs/source/reservations/existing-machines.rst`).
* Kubernetes and Slurm are priced by config (section 2.1), not by catalog.

### 2.6 Task spec (`sky/utils/schemas.py` `get_task_schema`, line 1269)
`additionalProperties: False`. Keys: `name, workdir (path or {url, ref}), event_callback, num_nodes, job, resources, file_mounts, service, pool, setup, run, envs, secrets`. `resources` is validated by a separate schema (above); `file_mounts` entries may be a path or a storage object. `ordered` and `any_of` express preference-ordered or equal-weight candidate infra. CLI: `sky launch`, `sky exec`, `sky jobs launch`, `sky serve up`. The strict `additionalProperties: False` is the same stance as our `spec.rs` `only(...)`.

### 2.7 Storage and file mounts (`sky/data/`)
`storage.py` (5983 lines): `StorageMode` = `MOUNT`, `COPY`, `MOUNT_CACHED` (rclone VFS cache, with `FileMountType.MODEL_CHECKPOINT_RO` tuned presets: 16 parallel streams, 32 MB chunks). Schema (`get_storage_schema`): `name, source, store, persistent, mode, config`. `mounting_utils.py` generates install-and-mount shell for gcsfuse, blobfuse2, goofys, rclone (`RCLONE_VERSION`). `cloud_stores.py` / `data_transfer.py` for cross-cloud copies.

### 2.8 Cost reports
`sky/core.py:435` `cost_report(days, ...)`: reads `cluster_history` (`global_user_state.py:222`, column `usage_intervals` = list of `(start, end)` pairs) and computes `total_cost = launched_resources.get_cost(duration) * launched_nodes`. The docstring itself says the estimate "may not be accurate for the cluster with autostop/use_spot set or terminated/stopped on the cloud console". So it is an estimate from a local ledger, not reconciled against invoices. Per-user and per-workspace filter via `workspaces_core.get_readable_workspace_names()`.

### 2.9 API server, workspaces, RBAC
* `sky/server/server.py:1324` `app = fastapi.FastAPI(...)` with routers for jobs, serve, users, workspaces, volumes, ssh_node_pools, recipes; long-running calls become async "requests" with ids (`sky/server/requests/`, about 6.2k lines); client SDK talks REST; Helm chart for deployment (`docs/source/reference/api-server/`).
* RBAC: `sky/users/permission.py` uses `casbin` with `sky/users/model.conf` (`r = sub, obj, act`, `keyMatch2` on the path), roles in `sky/users/rbac.py` (`RoleName` admin, user, viewer; `least_privileged_role` picks the most restrictive when a principal has several). Workspaces (`sky/workspaces/core.py`, `docs/source/admin/workspaces.rst`): config keys `private`, `allowed_users`, per-workspace cloud credentials; resources are tagged by workspace.

### 2.10 Serve autoscaling (`sky/serve/`)
`Autoscaler` base (`min_replicas`, `max_replicas`, `target_num_replicas`, `num_overprovision`); `RequestRateAutoscaler` with hysteresis, `InstanceAwareRequestRateAutoscaler`, `FallbackRequestRateAutoscaler`, `QueueLengthAutoscaler`; `load_balancer.py`, `load_balancing_policies.py`. Inference-serving oriented; not our training problem.

## 3. Mapping table

Our side, as read: `webtrainer/webtrainer-harness/src/` (`pricing.rs` PriceBook with `gpu_rate`/`cpu_rate`/`Rate{usd_per_s: Option<f64>, source, startup_s, idle_s}`; `costmodel.rs` `estimate_job`, `check_budget`, `SAFETY_FACTOR = 1.5`, `metered_usd`, `roofline_ceiling_seconds`; `spec.rs` strict YAML `Arm{provider, host, cloud, hardware{profile,gpu,count,vcpus,spot}, est_seconds|training, seeds, command, timeout_s, startup_s}`; `runner.rs` providers `Local`/`Ssh`/`Modal`(refused); `record.rs` content-addressed `RunRecord` with `rate_source`; `saga.rs` signed envelope, `PROVIDER_KIND = "compute-job"` placeholder). Platform: `hosting-runtime/crates/{cost-esg, metering-ingest, usage-collector, binarylane-provider, hosting-core, workflow-worker}`, `saga/crates/{saga-envelope, saga-planner, destination-selector, saga-executor}`, `lore-runner`, margin (`ptyktos-coding-agent/crates/margin/`).

| SkyPilot feature | What we already have | Gap | Verdict | Where it lives in OUR platform | Effort | Dependencies |
|---|---|---|---|---|---|---|
| Price catalog (`sky/catalog/common.py`, `data_fetchers/`) | Hard-coded Modal + Verda tables with source and read date (`pricing.rs` `MODAL_PER_S`, `VERDA_PER_H`); YAML override `jobs/prices.example.yaml`; `hosting-runtime/crates/binarylane-provider/src/types.rs` `Size.price_hourly/price_monthly`; `cost-esg` internal per-VM cost | No region, no instance type, no availability, no as-of staleness check, no refresh; only 2 clouds | RECREATE in Rust (schema and fetch methods adapted, data NOT copied) | New library crate `compute-catalog` (hashtrinity-only core) + fetcher bin in hosting-runtime as a backend service run on a schedule | M | hashtrinity; provider credentials in vault; section 4 |
| Cost-based choice across cloud/region/instance (`optimizer.py`) | Arm names one `cloud` and one `hardware`; `check_budget` prices exactly that | No candidate sets, no ranking, no "cheapest feasible", no hints | RECREATE (single-task ranker only; skip DAG/ILP) | Same `compute-catalog` crate (`rank`), called by harness `plan` and later by `saga-planner`/`destination-selector` as a pure function | M | catalog; spec change `candidates:` |
| Egress cost accounting (`Optimizer._egress_cost`, `clouds/*.get_egress_cost`) | None | Needed when dataset lives in one cloud and compute in another | RECREATE minimal: per-cloud `$/GB` table in the catalog with source/as-of; LIFT the AWS/GCP tier numbers only as a labelled sanity check (facts, re-verify from pricing pages) | `compute-catalog` `EgressRate` rows | S | catalog |
| Hourly joint price in a single region (`Resources.get_cost`) | `gpu_rate` cheapest by key only | Cross-region mixing bug is avoided upstream by pricing joint per region | RECREATE (adopt the idea: price one `Offer` row, never mix) | `compute-catalog` | S | none |
| `max_hourly_cost` cap | Budget guard is per job (`check_budget`) | No per-hour cap | RECREATE as `max_usd_per_hour` request field | harness spec `candidates` block | S | spec |
| Config-priced owned hardware (k8s/Slurm `pricing:` block) | `local_usd_per_hour` single scalar, `cpu_usd_per_vcpu_hour` map | No per-accelerator owned rate | RECREATE: add `owned/<host>` offers from the price file (`gpu_usd_per_hour` keys already do this) | existing price-file path | S | none |
| Spot-aware pricing (`SpotPrice` column, `use_spot`) | `spot: bool` in hardware, `:spot` keys | No preemption risk term, no on-demand fallback | RECREATE: expected-cost model with declared preemption assumption, plus worst case for the guard | `compute-catalog` `Quote` | S | catalog |
| Managed jobs + preemption recovery (`jobs/controller.py`, `recovery_strategy.py`) | Harness runs each seed once, kills on timeout (exit 124); saga has phases, `fleet-lease`, outcome-unknown handling (`saga-executor/tests/outcome_unknown.rs`) | No re-launch after preemption, no checkpoint contract, no failover across regions | RECREATE semantics, not code: arm contract `checkpoint_dir`, `recover_on_exit_codes`, `max_restarts`, strategy `failover`/`eager_next_region`; recovery loop belongs in saga `apply` phase | `saga-executor` job kind for compute jobs + a runner for it; harness stays a thin planner/reporter | L | catalog optimizer (blocked set); worker config change (below) |
| Autostop / autodown (`skylet/autostop_lib.py`, `events.py` `StopEvent`) | None; ssh arms leave the machine running | Idle cost is the main silent overrun on rented GPUs | RECREATE the on-node timer as a tiny shell/Rust watchdog installed by the ssh runner (`systemd-run` timer that calls the provider's destroy via a one-shot token) plus control-plane reaper in `usage-collector`-style lease expiry | harness `runner.rs` ssh provider (watchdog install) + hosting-runtime reaper | M | provider API creds; `fleet-lease` concept |
| Multi-cloud provisioning API (`provision/__init__.py`) | `HostingProvider` trait in `hosting-core/src/provider.rs`; providers: proxmox-client, cozystack, binarylane; `ProviderKind` enum has `Other(String)` | Rent-a-GPU providers (Verda, RunPod, Modal) have no provider impl; harness uses raw `ssh` | RECREATE per provider as `HostingProvider` impls on demand (Verda first, since we already price it) | `hosting-runtime/crates/verda-provider` etc. | M each | Verda OAuth client creds; vault |
| SSH node pools (`ssh_node_pools/`, installs k3s) | `ssh` provider runs one command on a host; Cozystack/Talos for k8s | SkyPilot's approach installs k3s on BYO machines, which duplicates Cozystack | SKIP | n/a | n/a | n/a |
| Task YAML (`schemas.py get_task_schema`) | `spec.rs` strict job YAML with arms | Missing: `num_nodes`, `file_mounts`, `envs`, `setup`, `workdir` | RECREATE only what arms need: `candidates`, `data` (size and location), `checkpoint`; keep argv-not-shell rule | `spec.rs` | S | none |
| `any_of` / `ordered` candidates | None | Needed for optimizer input | RECREATE (`candidates: [...]` with `order: cheapest|listed`) | `spec.rs` | S | none |
| Storage mounts (`data/storage.py`, `mounting_utils.py`) | None (arm commands fetch their own data) | Checkpoint persistence across preemption | SKIP FUSE mounting initially; use object-store sync commands in arm argv (`rclone`/S3 CLI) with credentials by reference; revisit MOUNT_CACHED only if reads are the bottleneck | n/a (arm command) | S | object store (R2/Wasabi/RustFS per CLAUDE.md, no MinIO) |
| Cost report (`core.cost_report`, `usage_intervals`) | `RunRecord` with `usd_metered`, `rate_source`, content id; `report` command compares arms at matched quality; `metering-ingest`/`usage-collector` for platform billing with idempotency keys | Records are per-run; no per-tenant/per-day roll-up; no reconciliation with provider invoice | LIFT the idea (usage intervals x joint rate) but ours is stronger (content-addressed); ADD reconciliation field `usd_invoiced` and a roll-up; margin ledger `EventType::FeePaid`/`PaymentSent` is the place compute spend lands as a ledger event | harness `record.rs` + margin ledger adapter | M | margin ledger API |
| Budget enforcement | `check_budget` with `SAFETY_FACTOR 1.5` and mid-run stop; margin `spend_rule` weekly per-tool cap in micro-USD (`crates/spend_rule/src/lib.rs` `ToolSpendCap`, `SpendAggregator::evaluate`); `services/policy` Cedar + ZEN | SkyPilot has nothing comparable beyond `max_hourly_cost`, so nothing to take | SKIP (ours is ahead); connect harness `run` to `spend_rule`-style per-tenant cap | margin `spend_rule` | S | none |
| API server (`server/server.py`, FastAPI) | Portal + `deploy-api` + `workflow-worker` queue (`tas:saga:pending`) | A "compute job" submission route | SKIP SkyPilot's; add a route to `deploy-api`/portal that enqueues a signed envelope | `deploy-api` | M | `ProviderKind` wiring |
| Workspaces / RBAC (casbin `model.conf`) | Tenant boundary at resolver (CLAUDE.md rule 6), `authz-broker` with SpiceDB/kleis | Nothing | SKIP | n/a | n/a | n/a |
| Serve autoscaling (`serve/autoscalers.py`) | None needed for training | Inference replicas | SKIP (revisit for inference products; `FallbackRequestRateAutoscaler` is a good reference) | n/a | n/a | n/a |
| SkyPilot as a tool (ADOPT as-is) | n/a | Python, pandas, FastAPI, its own controller VM and state DB | SKIP adopting it: it is a competing orchestrator, the harness is deliberately no-Python, and platform says saga/lore-runner/galvanize are the orchestration layer | n/a | n/a | n/a |

Nothing gets an "ADOPT as-is" verdict: SkyPilot is a Python application whose useful parts are small algorithms and data schemas, so the benefit is in recreating them. "LIFT code" is used only for facts (egress tier numbers, GPU name normalisation lists) that we re-verify against provider pages, because there is no Rust to lift.

Correction to our own README: `webtrainer-harness/README.md` and `src/saga.rs` say "`ProviderKind` has no compute-job variant". In `hosting-runtime/crates/hosting-core/src/provider.rs:20-29` the enum does have `Other(String)`, so `ProviderKind::Other("compute-job")` exists. The actual blocker is `hosting-runtime/crates/workflow-worker/src/config.rs:277` `parse_provider_kind`, which maps only 7 labels (`proxmox-ve, cozystack, binarylane, digitalocean, tascloud, hetzner, vultr`) and returns `None` (config error) for anything else, plus a runner binary entry in `WORKFLOW_WORKER_RUNNER_BINARIES`. I did not verify the saga-envelope verifier path end to end, only the config parser.

## 4. Design: Rust price catalog + optimizer for webtrainer-harness

### 4.1 Placement
* `compute-catalog` (library, std + hashtrinity only, `MIT OR Apache-2.0` like the harness): types, CSV reader/writer, filters, ranker, quote. Pure functions, no I/O in the core (same style as `saga/crates/destination-selector` and `hosting-core/src/placement.rs`). Lives in the webtrainer repo beside `webtrainer-harness` (own `[workspace]`, same single-dependency rule), so the harness stays buildable without hosting-runtime. hosting-runtime and saga may depend on it by git rev.
* `compute-catalog-fetch` (binary, needs HTTP + credentials) lives in `hosting-runtime/crates/`. It is a backend service/job, not an orchestrator: it is run on a schedule by the existing worker/runner layer (workflow-worker queue or lore-runner job), reads provider credentials via vault references, writes a signed catalog artifact (CSV + `.meta`), same HMAC style as `saga-envelope`.
* Harness changes (additive): `PriceBook::from_catalog(&Catalog)` fills the existing `gpu_per_s` keys (`cloud/gpu`, `cloud/gpu:spot`) from the cheapest offer, so `pricing.rs` tests still pass; `Rate.source` becomes `catalog sha256:<8> <cloud>/<region>/<instance> as_of <ts>`; `RunRecord` gains `catalog_sha256` and `catalog_as_of` (changes the record body, bump `SCHEMA_VERSION`).

### 4.2 Types (sketch; integers for money to avoid float drift, as margin's `Dec` does)
```rust
pub struct Offer {
    pub cloud: String,                 // "verda", "runpod", "modal", "binarylane", "owned/<host>"
    pub instance_type: String,         // provider SKU, e.g. "8H100.80S.176V"
    pub accel: Option<Accel>,          // { name: "H100", count: 8, mem_gib: Option<f64> }
    pub vcpus: f64, pub mem_gib: f64,
    pub region: String, pub zone: Option<String>,
    pub usd_per_hour_micro: Option<u64>,       // None = unknown, never guessed
    pub spot_usd_per_hour_micro: Option<u64>,
    pub billing: Billing,              // PerSecond | PerMinute | PerHour | MinSeconds(u32)
    pub startup_s: Option<f64>, pub idle_s: Option<f64>,
    pub egress_usd_per_gb_micro: Option<u64>,  // out of this cloud
    pub availability: Availability,    // Listed | Unlisted | Unknown (from availability endpoint)
    pub source: Source,                // Api{endpoint} | PricingPage{url} | Manual{who} | PriceFile
    pub as_of: String,                 // RFC3339, per row
}
pub struct Catalog { pub schema: u32, pub generated_at: String, pub offers: Vec<Offer>, pub sha256: String }

pub struct Request {
    pub accel: Option<(String, u32)>, pub min_vcpus: Option<f64>, pub min_mem_gib: Option<f64>,
    pub clouds: Vec<String>, pub regions: Vec<String>,      // allow lists (residency)
    pub spot: SpotPolicy,                                   // No | Yes | Either
    pub max_usd_per_hour: Option<f64>,
    pub est_seconds: f64,
    pub data: Option<DataLoc>,                               // { cloud, region, gb_in, gb_out }
    pub preemption: Option<PreemptionModel>,                 // { p_per_hour, restart_s, lost_work_s }
    pub max_age_days: u32,
}
pub struct Quote {
    pub offer: Offer, pub run_usd: f64, pub startup_usd: f64, pub idle_usd: f64,
    pub egress_usd: f64, pub expected_usd: f64, pub worst_case_usd: f64, pub notes: Vec<String>,
}
pub fn rank(cat: &Catalog, req: &Request, now: &str) -> Result<Vec<Quote>, Vec<Reject>>;
```
`rank` steps (adapted from `get_instance_type_for_accelerator_impl` + `_estimate_nodes_cost_or_time`): filter by accel name (case-insensitive, canonicalised) and count, cpus/mem, allow-lists, `max_usd_per_hour`, drop rows older than `max_age_days` (reported as a `Reject`, never silently priced), drop rows with unknown price (reported); cost each remaining row jointly (instance row already includes the accelerators, so no cross-region mixing); add startup/idle per the existing `Rate` rules; add egress if `data.cloud != offer.cloud`; compute expected cost with the preemption term and worst case (on-demand price, all restarts) for the guard; sort by expected then by listed order. Also return the rejects with reasons, mirroring the upstream "Did you mean" hint list.

### 4.3 Harness integration
* Spec (strict, additive): an arm may have `candidates:` (list of `{cloud, gpu, count, spot, region}`) or keep today's `cloud`+`hardware`. `plan` prints the ranked quotes and the chosen row; `run` pins the chosen offer into the record. Keep: argv commands, `est_seconds|training`, budget guard.
* `check_budget` uses the quote's `worst_case_usd` (not expected) times `SAFETY_FACTOR` 1.5; stale or unknown rows refuse the run as today (`cannot price arm(s)`). Add `--allow-stale` as the only override.
* Modal stays "named but refused" in `runner.rs`; the catalog can still price Modal for planning (per-second rates already in `pricing.rs`), which is useful because planning needs no SDK.
* Roofline stays as a sanity check on `est_seconds`; it should print the catalog GPU row's nominal figures if the GPU name is in `costmodel.rs` `HW`.

### 4.4 Data sources and cadence (our own fetchers; each row records `source` and `as_of`)
| Provider | Method | Auth | Cadence | Notes |
|---|---|---|---|---|
| Verda | `GET {base}/instance-types`, `GET /instance-availability?is_spot=` (as in `fetch_verda.py`; base `https://api.verda.com/v1`, OAuth client credentials) | yes (account) | every 6 h | spot price field is `spot_price` or `spot_price_per_hour`; upstream falls back to on-demand when absent, we must set spot to None instead |
| RunPod | GraphQL `gpuTypes` with `securePrice`, `secureSpotPrice`, `communityPrice` (as in `fetch_runpod.py`) | API key (read) | every 6 h | secure vs community are different products; keep both rows. Region/zone map is hard-coded upstream, do the same and mark `Manual` |
| Modal | pricing page only (no Rust SDK, no public price API found); keep `MODAL_PER_S` as `PricingPage` rows | none | manual, re-read monthly or on invoice mismatch | existing README rule "unknown stays unknown" applies |
| BinaryLane | existing `binarylane-provider` `Size.price_hourly/price_monthly` via `GET /v2/sizes` | account | daily | we already own this client |
| AWS | public price list `https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/current/{region}/index.csv` (no auth); spot history needs credentials | optional | daily | only if AWS capacity becomes a target |
| GCP | Cloud Billing Catalog API `services/6F81-5844-456A/skus` | key | daily | only if needed |
| Owned/local | price file keys `gpu_usd_per_hour: owned/<host>/<gpu>` | n/a | on change | amortisation stated in report (README rule) |
| Cross-check | read-only fetch of the matching `skypilot-catalog` `vms.csv`, diff, alert if > 15 % apart, never stored | none | daily | oracle only |

Refresh: SkyPilot's hosted catalog is 7 h. We use 6 h for API providers, with a freshness gate of 48 h for API rows and 35 days for manual rows before `rank` rejects them. Fetchers write atomically (temp + rename) and keep the previous good file on failure, as `read_catalog` does; add a sha256 of the whole file and sign it so a harness run can state exactly which catalog priced it.

Drift example that justifies this: the skypilot-catalog Verda row I fetched (`8H100.80S.176V`, region `FIN-02`, `Price` 36.12, `SpotPrice` 18.06 per hour for 8 GPUs = 4.515 and 2.2575 per GPU-hour) and the 1xA100-80GB row (`1A100.22V`, 2.128 / 1.064) differ from our `VERDA_PER_H` (H100 3.93 / 1.96, A100-80GB 1.89 / 0.9445, read 2026-10-10 from verda.com/pricing). I cannot say which is right (the fetch had no as-of, and the SKU shapes may differ from what the pricing page quotes); that is the point: per-row source and as-of, plus invoice reconciliation, are required. The ratio spot = 50 % of on-demand holds in both.

### 4.5 Testing (offline, deterministic, as in the harness today)
Golden catalog CSV fixture checked in (synthetic prices, labelled), tests for: joint price never mixes regions, stale row rejected, unknown price rejected not guessed, spot/on-demand fallback, egress added only across clouds, worst case >= expected, `PriceBook::from_catalog` reproduces today's `builtin_modal_and_verda_rates_match_the_sourced_table` values when fed the current tables, catalog sha256 round trip. Fetchers get recorded-response fixtures; no network in `cargo test`.

## 5. Risks

1. Catalog data licence: `skypilot-catalog` has no LICENSE file (404 on `/LICENSE`). Mitigation: we never copy or redistribute it; our CSVs come from provider endpoints; SkyPilot's is a diff oracle only. Our own catalog's licence is ours to set, but the underlying prices are the providers' publications.
2. Provider API terms: authenticated endpoints (Verda OAuth, RunPod key, AWS spot history, GCP billing) are used under our own account terms. I did not read any provider's ToS/rate-limit text; verify before shipping a fetcher, especially RunPod GraphQL and Verda polling frequency, and use the 6 h cadence and conditional requests to stay low. Scraping pricing pages (Modal) is the weakest option; keep it manual.
3. Drift and staleness: prices move within a day on spot markets; the catalog is a planning estimate. Mitigations: per-row `as_of`, freshness gate, `SAFETY_FACTOR`, worst-case in the guard, `usd_invoiced` reconciliation after the first paid run (README already requires this).
4. Spot price semantics differ per provider (RunPod bid vs secure spot, Verda fallback to on-demand upstream); a wrong spot figure under-prices the guard. Mitigation: spot is None unless the API gives a number.
5. Upstream hard-codes: egress tiers (AWS/GCP) are US-East-only and cumulative-month-blind, RunPod region/zone tables are manual, GCP TPU tables are hand-edited. Do not import these as truth.
6. Scope creep into a second orchestrator: recovery loops and autostop reapers must be saga/lore-runner capabilities, not a new daemon in the harness. The compute-job envelope kind is blocked on the `parse_provider_kind` mapping in `workflow-worker` and has not been tested end to end.
7. Hashtrinity-only constraint: no serde/clap/reqwest in `compute-catalog` core; the fetcher binary in hosting-runtime may use the workspace's HTTP stack. Keep that boundary or the harness loses its single-dependency property.
8. Not verified: ptyktos-gpumode `docs/COSTS.md` (not present locally; source of our Modal/Verda numbers), the saga-envelope verifier acceptance of `Other("compute-job")`, current Modal price API existence, GitHub licence sidebar of `skypilot-catalog`, the `fetch_*` scripts other than Verda, RunPod, AWS, GCP, and the serve/autoscaler internals beyond class docstrings.

## 6. Recommended order of work
1. `compute-catalog` core + `PriceBook::from_catalog` + golden tests (S/M, no network).
2. Verda and RunPod fetchers in hosting-runtime + signed artifact + freshness gate (M).
3. `candidates:` in the spec and `plan` ranking output; record gets `catalog_sha256` (S).
4. Autostop watchdog in the ssh runner (M); this is the cheapest protection against idle spend.
5. Compute-job saga kind (worker label mapping, runner, preemption recovery loop with `failover` strategy) (L).
6. Invoice reconciliation and margin-ledger posting of compute spend (M).

## 7. Implementation status: `placement` crate (2026-10-25)

`placement/` implements sections 3 to 6 as an Apache-2.0-only crate on top of `compute-catalog` and `cost-estimate`: task spec and strict YAML reader, DAG, per-task candidates priced through an injected time estimator, egress, the chain DP and an exact branch and bound (tested against exhaustive search) replacing the ILP, FAILOVER and EAGER_NEXT_REGION recovery with the expected-restart factor folded into `total_s`, the managed-job status machine and preemption detection, autostop/autodown, price-refresh records with source and as_of, and the `placement plan|refresh|audit` CLI. Deviations from the sketch in 4.2: the optimizer works on DAGs of tasks (the sketch only ranked one task); `Offer` is compute-catalog's `PriceRow`; there is no `PriceBook::from_catalog` (that is a harness change). Not verified: the AWS/GCP egress constants against provider pages (they are SkyPilot's, US-East-only, and keep an upstream quirk between 50 and 60 TiB), the preemption rate, checkpoint interval, launch time and same-region availability probability (labelled assumptions), and the compute-catalog tests in this sandbox (its private `tcofold` dependency is unreachable here; `placement` was built against a local stub that exists only in the scratchpad).
