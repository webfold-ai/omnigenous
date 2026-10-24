# Providers: Slurm, Prime Intellect, Modal

Code: `src/providers/` (`mod.rs`: `HttpClient`, `CurlHttp`, `Clock`; `slurm.rs`; `primeintellect.rs`). Remote commands go through
`transport::Transport` (russh, in-process), HTTPS goes through the `curl` binary behind `HttpClient`. No Python, no new dependency.
Tests use a fake `Transport`, a fake `HttpClient` and a fake clock: nothing here was run against a real Slurm cluster or against a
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
