# verdict-serve

Pttktos's System One decision service — `modelfold::auto`'s autofold engine (spectral embed +
closed-form ridge classifier + guard-based admit/deopt, `DualEngine` CountLM+ridge consensus)
exposed over HTTP, wired to voice, screen observation, and computer-use.

Standalone repo: own `Cargo.toml`, own build, isolated from the fold monorepo's own workspace
resolution. `hashtrinity` is NOT vendored from local disk at all — every local copy on this
machine was either mid-refactor (uncommitted, behind `origin/main`) or a symlink chasing that
same moving target, which is how an earlier version of this hit a private-GitLab auth failure
in Docker. It's a real, pinned `git`+`rev` Cargo dependency against
`github.com/Ptyktos/hashtrinity` instead — see `tools/vendor/src/main.rs`'s module doc and
`git_sources()` for the details.

## Build

Vendoring resolves and copies every local crate this needs — walking the FULL transitive
dependency graph across three separate top-level projects on this machine (the fold monorepo,
`pii-svc`, `tregex`) and patching each vendored `Cargo.toml`'s `workspace = true` inheritance
into concrete paths/versions, since none of them have their original workspace root above them
once vendored. It's a standalone Rust crate under `tools/`, not part of tim-serve's own build —
kept separate so its deps (`toml`, `regex`) never touch tim-serve's own `Cargo.lock`.

```sh
cargo run --release --manifest-path tools/vendor/Cargo.toml
                               # vendors modelfold, appfold, bedrock, and everything they
                               # transitively need (except hashtrinity, pinned via git — see
                               # above), into ./vendor
cargo build --release
```

Requires the source repos to exist locally at their expected paths (see `roots()` in
`tools/vendor/src/main.rs`) — this is a snapshot-vendor, not a git-dependency fetch, because
none of `modelfold`/`appfold`/`bedrock` are published or has a clean git remote with this exact
state pushed.

### Build status (checked 2026-10-30): does NOT build from the GitHub sources

An attempt was made to build against the real dependency graph, with no stubs.
Result: it does not build, and nothing here was compiled to completion.

What was done: `modelfold` (`Ptyktos/modelfold`), `appfold` (`Ptyktos/appfold`) and
`bedrock` (`Ptyktos/bedrock`) were vendored with `tools/vendor` (roots overridden by hand
to those checkouts), then `cargo build --all-targets` was run with
`CARGO_NET_GIT_FETCH_WITH_CLI=true` and private git `insteadOf` rewrites for
unreachable hosts (not committed).

What blocks it:

1. `Ptyktos/appfold`'s manifest depends on `hashtrinity`, `bedrock` and `webfold` at
   `gitlab.tas.twn.network`, which is unreachable from CI and from the check machine.
   The vendored `appfold/Cargo.toml` needs those three URLs rewritten (hashtrinity to the
   same GitHub rev as bedrock, bedrock to `../bedrock`, webfold to `webfold-ai/webfold`).
2. `Ptyktos/ruler`, `Ptyktos/transcode` (pinned by `webfold`) and `Ptyktos/apeiron.git`
   (pinned by hashtrinity 92a8863) are not readable with the credentials used; they only
   resolved by pointing them at `webfold-ai/ruler`, `webfold-ai/transcode` and the
   hashtrinity repository.
3. `Ptyktos/memoryfold` main (215391d, a dependency of bedrock) does not compile: its
   `trace_ontology.rs` uses `SyntaxTerm::Atom/Record/Array` and `Citation::new` that no
   `hashtrinity` revision on GitHub provides. Pinning memoryfold to 572409f (before
   `trace_ontology`) gets past it.
4. `Ptyktos/bedrock` main (d6ddc14) does not compile: 34 errors, because `src/` lacks the
   `http_helpers`, `httpsrv`, `sangdb`, `domain` and `countlm` modules that the rest of the
   crate (and `bedrock::http_helpers::query_param`, which `main.rs` calls) needs. Its own
   commit messages describe these as pre-existing breakage. The older copy in the archived
   `Ptyktos/fold` monorepo (`fold/bedrock`) has those modules but also fails (74 errors,
   including missing `transport::gossip` items and a `modelfold` `ModelCost::Seed` mismatch).

So `main.rs` has not been checked against the real `appfold`/`bedrock` APIs
(`Response::new`, `with_header`, `Router::fallback`, `bedrock::serve`,
`AgentBridge::consent()`, `http_helpers::query_param`), and the HTTP behaviour
(`/decide`, `/distill`, `/health`, `/voice/turn`, `/screen/decide`, concurrent `/distill`)
has not been run. A buildable `bedrock` is needed first.

## Run

```sh
cargo run --release -- serve --addr 127.0.0.1:4190
cargo run --release -- check           # probes all 6 planes once, does not bind a port
```

## Endpoints

- `GET /health` — engine metadata (witness count/provenance, holdout accuracy vs majority
  baseline, decision count/mean latency).
- `POST /decide {"text": "..."}` — the autofold consensus verdict (certain/flagged/deopt).
- `POST /distill {"witnesses": [{"text","class"}, ...], "names"?, "holdout_frac"?, "min_holdout_accuracy"?}`
  — retrain from a real witness set; reports the three-column record (holdout quality vs
  majority baseline, distill latency).
  - `names` (optional) is a JSON array of strings where index = class id, e.g.
    `["billing", "bug", "feature"]`. When present it sets the `class_name` returned by
    `/decide`, `/voice/turn` and `/screen/decide` for the new engine. It must cover every
    class id used in `witnesses` (length ≥ max class + 1); if it is too short the request
    gets HTTP 400 and the served engine and names are left unchanged.
  - When `names` is absent (or `null`), `class_name` is the class id as a string (`"0"`, `"1"`, ...).
- `POST /voice/turn` — diarize → ASR → decide → consent-gated dispatch. Text/synthetic-clip
  input works today; the ASR step is a documented stub (see `src/main.rs`'s module doc) —
  audio in is accepted (`pcm_b64`) but transcribed via a stub read closure, not a trained model.
- `GET /screen/state`, `POST /screen/decide` — reads screenpipe's SQLite timeline (copies
  db+WAL+SHM to a scratch dir first, since SQLite can't safely read a live WAL). Returns
  `capture_running: false` honestly when screenpipe isn't running — never fabricates
  observations.
- `POST /act {"command","args"}` — shells out to the `orca computer` CLI. Read-only
  subcommands (`capabilities`, `list-apps`, `list-windows`, `get-app-state`) are Granted by
  default; mutating ones (`click`, `type-text`, `scroll`, ...) are **Ask** and refused until a
  human calls `POST /consent {"tool","decision":"grant"|"deny"}`.

## Real-trace result (measured, not a synthetic number)

Trained on 394 real `(preceding user message → next tool called)` pairs extracted from this
machine's own Claude Code session transcripts (`~/.claude/projects/*.jsonl`), tested on 80 held
out:

| | accuracy |
|---|---|
| engine | 81.2% (65/80) |
| majority-class baseline (always "Bash") | **88.7%** (71/80) |

The engine currently loses to the trivial baseline on this task framing. Read: "which tool
comes next" doesn't correlate strongly with the literal wording of the preceding message alone
— tool choice tracks conversation/file state more than message text. This is a real, negative,
measured result, not hidden. A better real-trace task would carry more context per witness
(recent tool history, not just the last message) — not done in this pass.

## Docker

Build requires `./vendor` to already exist (the Dockerfile does not vendor — `tools/vendor`
needs a live checkout of three separate repos that aren't inside this one).

```sh
cargo run --release --manifest-path tools/vendor/Cargo.toml
docker build -t tim-serve .
docker run -p 4190:4190 tim-serve
# or: docker compose up --build
```

**Computer-use and screen observation are host-bound, not containerized.** `/act` shells out to
the `orca` CLI, which talks to a running Orca desktop app over a local socket that does not
exist inside a container — it fails closed (`orca_spawn_failed`), it does not silently no-op.
`/screen/state` needs a real screenpipe data directory mounted in (`docker-compose.yml` mounts
one as read-only, empty by default) — without it, `/screen/state` honestly reports
`capture_running: false` rather than fabricating output. `/decide`, `/distill`, `/voice/turn`
(text-in) work fully containerized with no host dependency.

## Kubernetes

```sh
kubectl apply -k k8s/
```

Deploys `tim-serve` as a 2-replica worker Deployment (labeled `role: worker`) behind a
ClusterIP Service, with an HPA (CPU-based, 2–10 replicas) for the "tunability" of scaling to
load. Same host-bound caveat as Docker: `/act` and full `/screen/state` need real access this
manifest does not provide — they're not wired to a node's Orca socket or screenpipe volume
here; only `/health`, `/decide`, `/distill`, `/voice/turn` (text-in) are meant to run this way.

## Reference products (context, not implemented parity)

- **TypeSafe AI's Tim** (typesafe.ai) — the real, just-launched "System One Model" this
  service's name and shape follow: typed decisions + probabilities, RLCD-trained, claimed
  200x faster / 400x cheaper than LLMs on classification. The "0.78 µs/decision" figure
  (1800-witness scale) that was attributed to a `BENCH_RESULTS.md` is not verifiable: there is
  no results file in this repo. Where it came from is unknown. If it is kept, it is the same
  class of claim, measured on a closed-form spectral+ridge classifier rather than RLCD.
- **Cactus** (cactuscompute.com) — on-device LLM inference, INT4/INT8 quantization tiers
  (CQ2/CQ3/CQ4, mixed-precision CQ2.54/CQ3.26), confidence-gated cloud fallback when on-device
  quality drops. Not implemented here — noted as a tunability shape to match, not done.
- **Needle** — enterprise RAG/context retrieval. Not implemented here.
