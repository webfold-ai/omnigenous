# Providers: local, ssh, Slurm, Kubernetes, Prime Intellect, Modal

Six values of `provider` (the same list as the error in `src/spec.rs` and the sentence in README.md). `local` and `ssh` are described in README.md and `src/transport.rs`; this file covers the other four.

| `provider` | Runs the arm | Needs in the spec | Status |
|---|---|---|---|
| `local` | on the harness machine | nothing | runs real processes in tests; not a real fold or gradient arm |
| `ssh` | on any host reachable over ssh (in-process russh) | `host`, `cloud` | tested against an in-process ssh server; not against a real host |
| `slurm` | sbatch on a login node, over ssh | `host`, `cloud`, `slurm:` (a partition) | scripted fakes only |
| `k8s` | a batch/v1 Job via kubectl on an ssh host | `host`, `cloud`, `k8s:` (an image) | scripted fakes only |
| `primeintellect` | a pod created over the Prime Intellect REST API, run over ssh, always terminated | `primeintellect:` (an `api_key_env`); no `host`; `cloud` defaults to `primeintellect` | scripted fakes only; the HTTPS endpoint was probed without a key |
| `modal` | nothing: accepted by the spec, refused at run time (no Rust SDK, finding below) | `cloud` defaults to `modal` | no runner |

**None of them has run against a live account, cluster or paid host.**

Code: `src/providers/` (`mod.rs`: `HttpClient`, `CurlHttp`, `Clock`; `slurm.rs`; `k8s.rs`; `primeintellect.rs`). Remote commands go through
`transport::Transport` (russh, in-process), HTTPS goes through the `curl` binary behind `HttpClient`. No Python, no new dependency.
Tests use a fake `Transport`, a fake `HttpClient` and a fake clock: nothing here was run against a real Slurm cluster, a real Kubernetes cluster or a
real Prime Intellect account (there was no cluster and no API key). What was exercised live is stated per section.

## Spec

```yaml
- name: fold-mi300x
  kind: fold
  provider: slurm
  host: me@login.hpc.example          # the login node, [user@]host
  host_key_sha256: "SHA256:..."       # or insecure_accept_any_host_key: true (same rules as provider ssh)
  auth: {key_file: /home/me/.ssh/id}  # agent | {key_file, passphrase_env} | {password_env}
  cloud: hpc                          # who bills it: key into the price book
  hardware: {profile: rocm, gpu: MI300X, count: 1, vcpus: 16, mem_gb: 128}
  slurm: {partition: gpu, gres: "gpu:mi300x:1", time_limit: "02:00:00", cpus: 16, mem: 128G, account: proj, poll_s: 15}
  est_seconds: 600
  command: [./fold-arm, --seed, "{seed}"]

- name: lora-h100
  kind: gradient
  provider: primeintellect
  primeintellect:
    api_key_env: PRIME_API_KEY        # the NAME of the variable; the key is never in the spec or the record
    gpu_type: H100_80GB               # the API's spelling; default hardware.gpu
    image: ubuntu_22_cuda_12          # default: the first image the chosen offer lists
    disk_gb: 100                      # default: the offer's default; refused outside its min..max
    max_price_hr: 3.5                 # refuse a dearer offer
    insecure_accept_any_host_key: true  # a fresh pod's host key is unknown beforehand; or host_key_sha256 if you know it
    auth: {key_file: /home/me/.ssh/prime} # the key registered with your Prime Intellect account
  hardware: {profile: cuda, gpu: H100, count: 1}
  est_seconds: 300
  command: [./lora-arm, --seed, "{seed}"]
```

Strict like the rest of the spec: unknown keys are rejected inside `slurm:` and `primeintellect:`; `host`, `port`, `user`, `auth` and the
other ssh keys are rejected on a primeintellect arm (the pod's user, host and port come from the API); `slurm:` only on provider slurm,
`primeintellect:` only on provider primeintellect. The arm's `timeout_s` bounds the wait (Slurm) or the arm command (pod).
The binary named in `command` must already exist where it runs (the cluster, or the pod image); nothing is uploaded.

## Slurm (`slurm.rs`)

Flow: render the sbatch script, `printf '%s' '<script>' | sbatch --parsable` (the script is one single-quoted word, so the login shell
interprets none of it), then loop `squeue -h -j ID -o %T`; once the job is not in a non-terminal state, `sacct -j ID -n -P -X -o State,ExitCode,Elapsed`;
then `tail -c N ptyk-slurm-ID.log` (the script writes `--output=ptyk-slurm-%j.log`, relative to the login shell's home).

* Script: `#SBATCH` job-name, partition, gres, time, cpus-per-task, mem, account, output, open-mode; `export PTYK_SEED=N`; `exec` of the argv, each
  word POSIX-single-quoted. Values on `#SBATCH` lines are restricted to letters, digits and `_ . - : , =` (as far as each flag needs), so a value cannot
  start a new line. Default gres from `hardware` is `gpu:<gpu>:<count>`; the AMD form is just a gres string, `gpu:mi300x:1`.
* State to exit code: COMPLETED 0; FAILED the job's exit code (`N:0` is N; `0:S` is 128+S; `0:0` is 1); TIMEOUT and DEADLINE 124;
  CANCELLED 140; NODE_FAIL 141; OUT_OF_MEMORY 142; BOOT_FAIL 143; PREEMPTED 144; unknown state 145; lost (never a terminal state) 146;
  could not submit 127. A harness timeout (`timeout_s`) runs `scancel` once and reports 124.
* Billed seconds = sacct `Elapsed` (queue time excluded). If sacct has nothing, wall time since submission is used and stderr says so.
* sacct lag and `squeue: Invalid job id` (job aged out) are handled by retrying sacct for `lost_polls` polls; a login node that stays unreachable for more
  than `max_transport_errors` polls triggers a best-effort `scancel` and exit 146.
* Verified: only against scripted fakes (11 unit tests: quoting and injection refusal, state mapping, polling sequence and clock, sacct lag, lost job,
  harness timeout and single scancel, submit failures, dead login node). INFERRED from Slurm's documented behaviour, not run: the `sbatch --parsable`
  output format, `squeue -o %T` state names, `sacct -P -X -o` column format, the `N:S` exit code format, `Elapsed` as `[D-]HH:MM:SS`.

## Kubernetes (`k8s.rs`)

Any cluster the host's kubeconfig reaches: DigitalOcean DOKS, a bare cluster, an NVIDIA Run:ai or KAI-Scheduler cluster. The harness never talks to the API
server: it runs `kubectl` on the ssh host (or Warpgate `user:target`) through the same `Transport` as Slurm. No kube client crate, no curl, nothing local.
**None of this has run against a real cluster** (there was none, and no kubectl); the tests use a scripted fake transport and a fake clock.

```yaml
- name: fold-h100
  kind: fold
  provider: k8s
  host: me@bastion.example            # the host that has kubectl and a kubeconfig; same ssh keys as slurm (host_key_sha256, auth, warpgate_target)
  cloud: doks                         # who bills it: key into the price book
  hardware: {profile: cuda, gpu: H100, count: 1, vcpus: 8, mem_gb: 64}
  k8s:
    image: ghcr.io/acme/fold:1.2      # required
    namespace: ml                     # default: default
    gpu_vendor: nvidia                # nvidia (nvidia.com/gpu, the default) | amd (amd.com/gpu)
    gpus: 1                           # default 0: NOT taken from hardware.count
    cpu: 8                            # default hardware.vcpus; a Kubernetes quantity
    memory: 64Gi                      # default hardware.mem_gb as "<n>G"
    node_selector: {nvidia.com/gpu.product: NVIDIA-H100-80GB-HBM3}
    tolerations: [{key: nvidia.com/gpu, operator: Exists, effect: NoSchedule}]
    scheduler: kai                    # default | kai | any scheduler's own name (spec.schedulerName)
    queue: team-a                     # required with kai: label kai.scheduler/queue
    priority_class: train             # spec.priorityClassName
    preemptible: true                 # with kai and no priority_class: train (true) or build (false); always an annotation
    min_runtime_s: 300                # annotation only, see below
    backoff_limit: 0                  # default 0
    ttl_after_finished: 600           # seconds; keep it well above poll_s or the Job can vanish before the harness reads it
    poll_s: 15
  est_seconds: 600
  command: [./fold-arm, --seed, "{seed}"]
```

Strict like the rest of the spec: unknown keys are rejected inside `k8s:` and its tolerations; `k8s:` only on provider k8s, and it is required there;
`host` and `cloud` are required as for slurm; `gpu_vendor` is nvidia or amd. The arm's `timeout_s` is both the harness's wait (queue included) and the
Job's `spec.activeDeadlineSeconds`. The `command` is the container's `command` (it replaces the image entrypoint), each word its own JSON string.
The binary must exist in the image; nothing is uploaded. `PTYK_SEED` is a container env var.

Flow: render a `batch/v1` Job as compact one-line JSON, `printf '%s' '<json>' | kubectl apply -f -` (one single-quoted word, so the host shell interprets none of
it), then loop `kubectl get job NAME -n NS -o json` and `kubectl get pods -l job-name=NAME -n NS -o json`; on a terminal state, a harness timeout, a boot
failure or a lost Job: `kubectl logs POD -n NS -c arm | tail -c N` (before the delete, which removes the pods and their logs), then
`kubectl delete job NAME -n NS --ignore-not-found`, retried, and a `JobGuard` whose `Drop` deletes the Job if no one did. If the delete cannot be done,
stderr says the Job may still hold a GPU and how to delete it by hand. A refused `apply` (exit nonzero) is exit 127 and deletes nothing, because a refused
apply created nothing and the name might be someone else's Job; a transport failure during apply is ambiguous, so the delete is tried.
Job names are `<arm>-s<seed>` in DNS-1123 form, at most 52 characters.

* Manifest: Job `metadata.labels` and pod template labels `app.kubernetes.io/managed-by: webtrain-harness` (+ `kai.scheduler/queue`); `restartPolicy: Never`;
  one container `arm`; `resources.limits` for cpu, memory and the GPU key (only those given); `nodeSelector`, `tolerations`, `schedulerName`,
  `priorityClassName`, `backoffLimit`, `ttlSecondsAfterFinished`, `activeDeadlineSeconds` when set. Every value that reaches the manifest or an argv is
  checked against a strict character set (DNS-1123 for names, label syntax for labels, quantities for cpu and memory, a toleration's operator and effect
  against their enums); the manifest is JSON, so the argv words cannot become shell or YAML.
* State to exit code, slurm's constants where the meaning is the same: Complete 0; Failed with the container's exit code, that code (0 in a failed pod is 1);
  container reason OOMKilled 142; Job reason DeadlineExceeded (or pod reason DeadlineExceeded) 124; pod reason Evicted or Preempted, or a true
  `DisruptionTarget` condition, 144 (checked before the exit code, since a preempted container dies of SIGTERM and would read 143); ImagePullBackOff,
  ErrImagePull, CreateContainerConfigError or InvalidImageName on the newest pod for more than `boot_fail_polls` (4) polls in a row 143 (a poll that
  sees anything else resets the count); an unschedulable or otherwise pending pod runs until the harness timeout, then the Job is deleted and the exit
  is 124 (stderr names the pod's pending reason); a Job that stays NotFound for more than `lost_polls` (8) polls, or kubectl failing more than
  `max_transport_errors` (5) polls in a row, 146; a failure no pod explains 145; apply refused 127. No new codes.
* Billed seconds = the sum over the Job's pods of the container's `terminated.finishedAt - startedAt` (queue time and image pull are not in it). If no pod
  has both timestamps (never scheduled, evicted before it started, pod list unreadable) the wall time since apply is used and stderr says so, queue included.
* `scheduler: kai` sets `spec.schedulerName: kai-scheduler` and the label `kai.scheduler/queue: <queue>` on the Job and on the pod template; a queue is
  required with it and refused with any other scheduler. Any other scheduler name (a Volcano-style one) is set as given, with no queue label.
  `preemptible` picks KAI's `train` (preemptible) or `build` (non-preemptible) priority class when no `priority_class` is given, and is recorded as the
  annotation `webtrain-harness/preemptible`. `min_runtime_s` is recorded as the annotation `webtrain-harness/min-runtime-s` and nothing else:
  KAI's min-guaranteed-runtime ("a time period in which the scheduler must not preempt or reclaim a running workload, even if preemptible") is a KAI
  feature configured on the cluster side, and this harness does not enforce, configure or check it.
* Verified against sources (fetched 2026-10-25): from the KAI-Scheduler repo (github.com/NVIDIA/KAI-Scheduler, now github.com/kai-scheduler/KAI-Scheduler),
  `docs/quickstart/README.md`: "Set the scheduler name in the pod specification as `kai-scheduler`" and "Specify the queue name using the
  `kai.scheduler/queue: default-queue` label on the pod/workload"; `docs/priority/README.md`: priority is set by `priorityClassName`, a PriorityClass with a
  value of 100 or higher is non-preemptible, the predefined classes are `train` (50), `build-preemptible` (75), `build` (100), `inference` (125), and the
  README's wording on min-guaranteed-runtime above. From kubernetes.io and the kubernetes/website sources: Job pods carry the label
  `batch.kubernetes.io/job-name`; an exceeded `activeDeadlineSeconds` makes the Job `type: Failed` with `reason: DeadlineExceeded`; `ttlSecondsAfterFinished: 0`
  makes a finished Job eligible for deletion; pod phases Pending, Running, Succeeded, Failed, Unknown; container states Waiting, Running, Terminated with a
  reason, exit code and start and finish time; pod condition types include PodScheduled and DisruptionTarget; DisruptionTarget reasons
  PreemptionByScheduler, DeletionByTaintManager, EvictionByEvictionAPI, DeletionByPodGC, TerminationByKubelet.
* INFERRED, not confirmed from a page that could be read (the Kubernetes API reference pages were too long for the fetch tool, which returned headings only):
  the JSON field names `status.conditions[].type/status/reason`, `status.containerStatuses[].state.terminated.exitCode/reason/startedAt/finishedAt`,
  `state.waiting.reason`, `status.reason` (`Evicted`) and the `PodScheduled` condition with reason `Unschedulable` and its message (these are the API's
  long-standing Go JSON tags, recalled, and the fixtures in the tests were written from that recall, so the tests cannot catch a wrong name);
  the legacy `job-name` pod label used by the `-l job-name=NAME` selector (still set alongside `batch.kubernetes.io/job-name` as far as recalled; on a
  cluster that dropped it the pod query returns nothing and the run bills wall time with no log, so check it first); pod reason `Preempted` (no source
  seen; `Evicted` and the condition are the dependable signals); the `OOMKilled` terminated reason; the image-wait reasons; `kubectl` printing `NotFound` in
  its error for a missing Job (matched case-insensitively with "not found"); `kubectl delete --ignore-not-found` exiting 0 for a missing Job; `kubectl logs POD -c
  arm` for a pod whose container ran; KAI's `train` and `build` classes existing on a cluster that installed the default priority classes (a cluster can
  rename them; set `priority_class` then); that a non-KAI custom scheduler needs nothing besides `schedulerName`.
* Not done: a kubeconfig `context` option (the host's current context is used); log streaming (the log is read once at the end, so a Job TTL'd or deleted
  by someone else before the harness reads it has no log); multi-container or multi-node Jobs; any check that the queue, the priority class or the node
  labels exist.
* Tests, against scripted fakes (19 for k8s across `k8s.rs` and `spec.rs`): manifest shape, KAI and other schedulers, validation of every value, job names,
  command quoting, Job and pod JSON parsing and timestamps, state to exit code table, container-time billing, the happy path with its exact command
  sequence, OOM, deadline and eviction, unschedulable until the harness timeout, boot failure that persists vs flickers, vanished Job, dead control host,
  failing delete, the guard's `Drop`, refused apply, spec parsing and strictness, defaults from hardware and timeout.

## Prime Intellect (`primeintellect.rs`)

Source read: github.com/PrimeIntellect-ai/prime at commit cb493d52bc1189c8b49c7cc2218c1d3fc307cee3, `packages/prime/src/prime_cli/`
(`core/client.py`, `core/config.py`, `api/pods.py`, `api/availability.py`, `commands/pods.py`). The docs site (docs.primeintellect.ai) has no pod endpoint
page reachable by fetch (`/api-reference/pods/create-a-pod` is 404; the index links no OpenAPI spec), so the CLI source is the only reference.

VERIFIED FROM SOURCE (the CLI makes exactly these calls):
* Base URL `https://api.primeintellect.ai` (`core/config.py`), every path prefixed `/api/v1` (`core/client.py`), header `Authorization: Bearer <key>`.
* `GET /availability/gpus` with params `gpu_type`, `gpu_count`, `page`, `page_size`; response `{totalCount, items[]}`, each item with `cloudId`, `gpuType`, `socket`,
  `provider`, `dataCenter`, `gpuCount`, `disk{minCount,defaultCount,maxCount}`, `vcpu{...}`, `memory{...}`, `stockStatus`, `prices{onDemand,communityPrice,currency}`,
  `images[]`, `isSpot` (`api/availability.py`). The CLI's price is `communityPrice` if present, else `onDemand`; stock labels High, Medium, Low (`utils/display.py`).
* `POST /pods` with body `{pod:{name,cloudId,gpuType,socket,gpuCount,diskSize,vcpus,memory,image,dataCenterId,maxPrice,country,security,jupyterPassword,autoRestart,customTemplateId,envVars}, provider:{type}, disks, team}`
  (`commands/pods.py`); the response is a pod with `id`, `status`, `priceHr`, `sshConnection` (`api/pods.py`).
* `GET /pods/status?pod_ids=ID` returning `{data:[{podId,status,sshConnection,priceHr,installationProgress,installationFailure,...}]}`; `sshConnection` is a string or a list that may be
  `[null]`, in the form `user@host -p PORT` (the CLI splits on ` -p `); the CLI treats ACTIVE with `installationProgress < 100` as still installing; `ERROR` is a known status.
* `DELETE /pods/ID` is the terminate call (`prime pods terminate`).
* `GET /pods/history?offset&limit` returning `{data:[{id,priceHr,totalBilledPrice,terminatedAt,...}]}`.
* Errors: 401, 402 (payment required), 422 (validation, `detail` list) are meaningful statuses in the client.

VERIFIED LIVE (this session, no key): `https://api.primeintellect.ai` answers over HTTPS through the real `curl` argv built by `CurlHttp`; `GET /api/v1/pods/status` with a bogus
key gives 403 JSON; `GET /api/v1/pods` answers 307 to `/api/v1/pods/` (the redirect is why curl runs with `-L --proto-redir =https`). Test: `cargo test --lib live_ -- --ignored`.

INFERRED, not verified (no account, no key, nothing was created):
* That `POST /pods` accepts exactly the offer's `cloudId`, `socket`, `dataCenter`, `provider.type` and default vcpus/memory as the CLI does (the CLI does so interactively; this code reproduces the body).
* Which pod statuses besides ACTIVE, PENDING, ERROR exist. TERMINATED, STOPPED and FAILED are treated as dead (guess); an unknown status keeps waiting until the ready timeout.
* That billing starts at the create call (the clock starts just before `POST /pods`) and stops when `DELETE` returns, and that billing is per minute. The per-minute rule is the task statement's, not read from
  Prime Intellect. The `/pods/history` `totalBilledPrice` is printed after termination as a cross-check (best effort); compare it with the computed figure before trusting the rule.
* That the price returned by availability or `priceHr` is for the whole pod (the CLI prints it per pod config, `prime pods create` shows `$/hr` per selected configuration). If it were per GPU, cost would be low by the GPU count.
* That a 404 on DELETE means the pod is gone (treated as terminated).

Behaviour:
* Offer: cheapest in-stock (High/Medium/Low) offer with the exact `gpu_type`, `gpu_count`, spot flag (`hardware.spot`), optional `data_center` and `provider`, within `max_price_hr`.
* `PodGuard`: owns the pod after creation. `terminate()` retries `DELETE` (`terminate_retries`, backoff); `Drop` calls it if nobody did, so an `Err`, an early return or a panic cannot leave a pod. Tested, including a panicking
  transport and a panic inside a scope holding the guard. If every attempt fails the run reports `terminated: false` and stderr says the pod id is still billing and to terminate it by hand.
* Creation failure (no offer, 402, transport error, 2xx without an id) returns exit 127 with the reason and bills nothing; the two ambiguous cases (create request failed in transit, 2xx without an id) say a pod may exist and to check the dashboard.
* Not ready (ERROR status, installation failure, or `ready_timeout_s`): exit 150, pod terminated. SSH failure: 255; command timeout: 124; otherwise the command's own exit code.
* Billing: cost = `ceil(minutes) x hourly / 60` (at least one minute), micro-dollars rounded up; `hourly` is the `priceHr` of the pod, else the offer's price, and the source is returned as `rate_source`. The run's `seconds` is the billed seconds (whole minutes x 60), so seconds times rate is the bill.
  `pricing::primeintellect_row` builds a price-book row with `increment_s: 60`, `min_billed_s: 60`, `Unit::Instance` (priced per whole pod) from the API's exact decimal text.
* The API key: read by the runner from the variable the spec names, passed to curl on stdin as a config file (never on the argv, never in a record or in stderr: tested). Only `https://` URLs are accepted.
* Not done: multi-node clusters (`/availability/multi-node`), custom templates, attached disks, team sharing, reading the real pod host key (hence `insecure_accept_any_host_key`).

## Modal: finding

No client is implemented. Evidence from github.com/modal-labs/modal-client at commit dc7f1171235d6ef16e2e2a07417f74f74df99e75:

* `AGENTS.md`: the repo holds Python, JS and Go SDKs plus "the public gRPC API" definitions; there are `js/` and `go/` SDKs (so a non-Python route exists in Modal's own tree) but no Rust SDK and no REST description found in the tree.
* `modal_proto/api.proto` defines `service ModalClient` (line 5668). The relevant unary calls: `AppCreate`, `AppGetOrCreate`, `ImageGetOrCreate`, `SandboxCreate`/`SandboxCreateV2`, `SandboxGetTunnels`, `SandboxTerminate`, `SandboxWait`;
  the streaming ones: `ImageJoinStreaming` (wait for an image build), `SandboxGetLogs`, `ContainerExecGetOutput`.
* Transport and auth, from `go/client.go`: gRPC over TLS to `api.modal.com:443`, metadata `x-modal-client-type`, `x-modal-client-version`, `x-modal-token-id` and `x-modal-token-secret` (or the OAuth variants).
* A sandbox can expose ports: `Sandbox.open_ports` (`PortSpec{port, unencrypted}`) and `TunnelData{host, port, unencrypted_host, unencrypted_port}`; an unencrypted TCP port is a route to an sshd inside the sandbox,
  after which the existing `Transport` runs the arm.

Why not built here: (1) gRPC over HTTP/2 needs a protobuf codec and trailers handling; the `curl` binary can send one unary gRPC frame but this was not tried, the server-streaming image build and log calls are awkward through curl, and there is no
`tonic`/`prost` in the crate's dependency set (adding them is a heavy dependency, which the brief excludes). (2) Hand-encoding `Sandbox`, `Image` and `Resources` messages (the image needs an sshd and a registered public key, built via `ImageGetOrCreate` then `ImageJoinStreaming`) is
several hundred lines against a 5,900-line proto that Modal versions without notice (`x-modal-client-version` is checked server-side). (3) It could not be tested: `api.modal.com` was not reachable from this environment (a 503 from the egress proxy) and there is no Modal token.
An untested hand-written gRPC client would be a guess, so none is shipped; `provider: modal` stays refused with its reason.

Cheapest honest routes, in order: (a) run a small Go or JS program with Modal's own SDK (`go/sandbox.go` already has `EncryptedPorts`, `UnencryptedPorts`, `Tunnels()`) that starts a sandbox with sshd and prints host and port, then use `provider: ssh` against it
(works today with the russh transport, zero new Rust code, but needs the Go toolchain and is not Python); (b) a Modal-hosted container started elsewhere with sshd behind a tunnel, same `provider: ssh`; (c) a native client with `tonic` + `prost` generated from `api.proto`, behind the same `HttpClient`-style seam, which is real work and needs a Modal token to verify.

## What ran

`cargo test` in a private copy with hashtrinity and tcofold as local path dependencies: see the commit message and the final report for the counts. Everything above marked INFERRED has no test beyond the fakes that encode the assumption.
