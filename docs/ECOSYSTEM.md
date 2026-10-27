# A closed research loop on the Ptyktos / webfold-ai stack

Written 2026-10-24. Maturity facts about repos come from shallow clones read by survey agents (nothing was built or run);
claims about outside projects come from their READMEs and source. Where something is a design and not code, it says so.

## The idea, and one warning about the source

The loop: corpus processing, then an evidence store, then hypothesis generation and ranking, then a typed decision on what
to run, then execution, then verified results (including negative ones) written back as evidence, with repeated successful
procedures compiled into cheaper guarded paths. The point that matters most is a **promotion policy** between
"suggested", "supported", "tested" and "established", and keeping agent memory ("the agent concluded X") apart from
evidence ("this source says X, in this context, at this time").

Source check (a research agent read the primary sources on 2026-10-24; quotes and URLs are in its report, summarised here). The pasted
write-up's citations were scrambled. Correct attributions: **Hakken** is arXiv 2609.04494 (Sony AI, cs.LG, September 2026), code release
github.com/SonyResearch/HakkenOSS (a reduced open version trained only on PubTator3, not the proprietary-data model). **Auto** is
github.com/RightNow-AI/auto and arXiv 2607.04542. arXiv 2609.04494 is not a Jev paper; no Jev paper was found, only
docs.typesafe.ai. datatrove is unrelated to Hakken and Auto.

Verified against the sources: Hakken's graph (254,806 entities, 7,127,960 triples, 23 relation types after cleaning); 1,543,297
above-threshold aging hypotheses over 1,386 expert-chosen genes, three advanced by biologists, two with confirmatory evidence (first
round); at the 2020 cutoff the LLM model has a slightly higher macro F1 (50.98 to 51.16) and lower weighted F1 (77.97 to 73.73) and mean
nDCG (92.19 to 90.30) than its predecessor; the authors state residual temporal leakage from LLM pretraining cannot be fully excluded.
Imprecise in the write-up: PHELInE is surrogate-based perturbation influence over multi-hop paths (not "support estimates"), and the
LLM text branch is combined with the graph branch in a label-wise ensemble. Auto: the record, compile (typed IR, extract, distill, verify
against a three-valued contract), guarded tier-1 with deopt to tier-0 pipeline is as described; its own README says the benchmarks are
"realistic but synthetic" and free-text generation is "the honest residue"; the 48.9 percent silently wrong tier-1 answers (133 of 272) was
a deliberately loose guard on a novelty stream; its guards are lexical (trigram Jaccard) with split-conformal calibration. Jev: state
plus typed questions (Choice, Score, and a true/false 'Noul'), results as typed values and distributions, confidence for some
question types; hosted, so nothing to reuse in code. Prime Agent and OpenResearch claims hold (OpenResearch lists Claude Code, Codex,
OpenCode, Cursor and Antigravity as native agents, not Prime Agent).

Hakken's temporal evaluation protocol, which `LinkIndex::evaluate` should follow (not yet done: the current `evaluate` is a plain
time split without these parts): each triple carries the publication year of its source; for a cutoff t, instances first observed on
or before t train, instances first observed after t are the evaluation positives (a triple seen before t is never a test positive);
the task is multi-label over relation types for each (subject, object) pair, with unobserved cells treated as negatives for metrics
but as unlabeled (positive-unlabeled) in training; metrics are macro and weighted F1 with per-label thresholds calibrated on a
validation sample, and mean nDCG over k in {1,3,5,10}; a back-test over disjoint windows (t, t+2], (t+2, t+4], ... reports recall per
window, with a null baseline that resamples the model's own score distribution; precision is declared ill-defined for this setting.
Its rule baselines include Common Neighbors plus Preferential Attachment.

## Mapping onto what exists

| Role in the loop | Component in the stack | What it really is today | Gap |
|---|---|---|---|
| Corpus processing (DataTrove's role) | `corpusforge` (PR webfold-ai/corpusforge#11), `webfold` | corpusforge: hash-set dedup, rank/world-size sharding with completion markers, MinHash clustering (library); webfold: real HTML/document to Markdown converter | quality filters, language ID, tokenized shard output; MinHash not wired into the CLI; the coreset is still quadratic |
| Evidence store (immutable, timestamped, provenance) | `memoryfold` (fsynced append-only journal with global ids, recorded ADD/SUPERSEDE/NOOP per record, session and turn coordinate, `source_id`, entities, metadata, replay of the recorded decision), `sangdb-core` (MVCC relational and key-value, changelog, workflow replay) | both real; this already is the evidence store and the supersession history. memoryfold's self-improvement loop (RRSI) has `unimplemented!()` at `src/auto/rrsi/driver.rs:388,549` | claim semantics on top: added as `src/claims.rs` (memoryfold PR Ptyktos/memoryfold#10) |
| Temporal knowledge graph (Graphiti's role) | memoryfold records (entities, session/turn time, supersede chain, `source_id`, metadata) plus the claim keys in `claims.rs`; hashtrinity's graph face; sangdb for queries | the minor form exists: timestamped, attributable assertions with history kept. What was missing was only the claim keys and the promotion rule, now added | no separate ingest-time versus valid-time index beyond `claim.valid_time` and the journal sequence; no graph query layer beyond entity postings |
| Hypothesis prediction (Hakken's role) | `LinkIndex` in `claims.rs`: exact count fold of `(subject, relation) -> object`, merge and unlearn exact, time-split `evaluate` against a relation-only baseline | the count baseline exists and is tested on synthetic planted structure only; it is not a learned temporal-graph predictor and nothing here shows it is competitive with one | run `evaluate` on a real timestamped triple set; only then decide whether a learned model is worth building |
| Typed decisions (route, rank, escalate) | `verdict` and `verdict-serve` over `modelfold::auto`, `caretaker` as policy gate | verdict: fixed-config classifier with Act/Review/Escalate; verdict-serve: HTTP `/decide` and `/distill`; caretaker: real merge-policy daemon | verdict-serve's quality number is the inner model's accuracy on a positional tail split, and its ridge is fit on in-sample features; no aggregate of Certain/Flagged/Deopt rates. Measure calibration on real triage before it gates anything expensive |
| Execution and agent harness | `ptyktos-coding-agent`, `agent-evals` (99-benchmark harness), `lore-runner` on sangdb workflows, `saga` | all partial: the agent CLI has memory and checkpoints, saga is deploy-only | no experiment runner that ties them together; webtrain-harness is the closest |
| Experiment runs, cost and quality records | `webtrain-harness` (webtrainer#1), modelfold `examples/fold_scale.rs` | real harness; the arms exist as code but have not run on a real host; every dollar is an estimate. Providers: `local`, `ssh`, `slurm`, `k8s`, `primeintellect` have runners and `modal` is named and refused; none has run against a live account or cluster (webtrainer-harness/docs/PROVIDERS.md) | metered runs |
| Compiled procedures (Auto's role) | `modelfold::auto` (autofold: tree model, ridge, DualEngine with guard and deopt), `corpusforge adapt` (Auto trace JSONL to witness rows) | real for classification-shaped procedures | no measured selective accuracy (accuracy of Certain-only answers) |
| Promotion gates and invariants | `ptyktos-evals` (PASS/DRIFT/FAIL thresholds, mostly config), harness matched-quality rule, Lean files | thresholds exist as config; proofs below | a claim ledger that enforces the policy |

Proofs available as of this writing (all core Lean, each builds clean): `FoldExact.lean` (modelfold#5: exact count merge, unlearn
and shard-boundary law), `IndexerCutoff.lean` and `KvIdentity.lean` (peregrine-ng#2: KV routing identity, ordered delivery with gap
recovery), `Quorum.lean` (webtrainer#1: quorum formation, generation monotonicity, heal-source choice). None proves anything about
model quality.

## Promotion policy, concretely

A claim record, stored in sangdb or memoryfold: `subject, relation, object, source_id, source_version, evidence_span,
publication_time, ingestion_time, context, status, extraction_confidence, supports[], contradicts[]`. `status` moves only one way
per gate:

1. suggested (a predictor or an agent proposed it) 
2. supported (a source passage says it, with context)
3. tested (an experiment ran with a stated baseline and controls)
4. established (reproduced independently, no unresolved contradiction)

An agent's conclusion never raises `status`; only a source or a recorded run does. The harness already enforces the same shape
for training claims: a cost ratio is printed only when quality is within tolerance, and a run record is rejected if its content id
no longer matches its content.

## Evaluation and tracking tools

What the survey of outside tools found (details and endpoints in the agents' reports; summarised):

| Tool | Fit for a cost-versus-quality training study | Integration, if any |
|---|---|---|
| MLflow | best fit: runs, params, metrics, comparison UI (dollars against bits per byte). Does not compute cost or matched-quality ratios | Rust POSTs `runs/create` then `runs/log-batch` to `/api/2.0/mlflow/...` (no SDK, no Python on our side; the server is one Python process). Keep the harness JSON as the source of truth and MLflow as a view |
| Latitude | not for training; good for tracing verdict-serve (`/decide` cost and outcomes) | OTLP/HTTP to `/v1/traces`, `Authorization: Bearer`, `X-Latitude-Project`, cost via `gen_ai.usage.total_cost` with `latitude.cost.source="user"`; heavy to self-host (Postgres, ClickHouse, Redis, Temporal) |
| LangWatch | same as Latitude; lighter self-host path claimed (`npx @langwatch/server`, not verified) | OTLP/HTTP to `/api/otel/v1/traces`, `langwatch.span.cost` |
| Harbor | built for agents solving containerized tasks, tracks token cost; does not fit fold-versus-gradient arms | only if the study later asks "does an agent using fold tools solve tasks cheaper" |
| DeepEval | LLM-judge metrics; bits per byte needs no judge; Python only | skip for now |
| Kitaru | replay of agent sessions; a training run is not a session; needs Postgres | skip |
| ZenML | needs a pre-existing pipeline snapshot to record a run; duplicates records and saga envelopes | skip |

Recommendation: MLflow first, as a viewer over harness records; Latitude or LangWatch only if verdict-serve is deployed and its
decisions need tracing. None of them replaces the harness's matched-quality rule, and none can show anything until arms run.

## What to build, in order

1. Metered runs of `fold_scale` (8M bytes first) against a competent gradient byte model on the same held-out text; the PR for
   `fold_scale` needs CI to build it first.
2. Done: the MLflow exporter (`webtrain-harness export-mlflow`, REST only, no SDK). Not yet run against a live MLflow server.
3. Done in minor form: `claims.rs` (promotion rule with an exhaustive test and a core-Lean check that an agent conclusion never raises a status). Remaining: make the writers call `promote` and nothing else, and wire `claim.*` metadata into the MCP tools.
4. verdict-serve: aggregate Certain/Flagged/Deopt rates, selective accuracy, DualEngine's own holdout, shuffled split, out-of-fold
   ridge features. Then decide whether its confidence may gate anything.
5. corpusforge: wire MinHash into the CLI, add quality filters and a tokenized shard writer.
6. Run `LinkIndex::evaluate` on a real timestamped triple set (frozen time split, unseen-triple subset reported separately), then decide on a learned predictor, with the
   LLM-pretraining leakage caveat stated.

Ablation to run once the pieces exist, measuring cost per independently validated finding, unsupported-claim rate, and
reproducibility rate: retrieval only; plus persistent evidence; plus typed routing; plus the predictor; plus compiled
procedures. Report each layer's effect on the next-experiment decision, not on paper throughput.

## Existing eval and bench repos, and the record format

Read by a survey agent (clones, nothing built). Most useful as provenance models: `webfold-bench` (commit shas, dirty counts, rustc,
CPU, fixture and binary hashes, CI95, published-versus-reproduced verdicts), `sangdb-bench` competitive lane (paired
`.provenance.json` with fixture sha256 and exact-parity checks), `ptyktos-qa` (claims graded MEASURED or ASSERTED, tests that guard the
wording), `agent-evals` (one binary, `METRICS_REPORT` JSON with phase timings, `cost_usd_micros` and peak RSS). Weak: `spbench` and
`ptyktos-experiments` do not build from a clean checkout; `sangdb-bench`'s first result family is hollow (null commit, memory 0, p95
and p99 copied from the mean); `hashtrinity-bench` writes stdout only; several READMEs cite result files that are not in the repo.

The harness `RunRecord` maps without loss from agent-evals, spbench, superdocuments-bench and the gpumode Modal log. It cannot hold, and
a schema v2 (bump `SCHEMA_VERSION`, since the content id covers the body) would need: per-item rows in a table keyed by record id; string
fields for grades, verdicts and signal classes (metrics are numeric only); a list of git shas instead of one (multi-repo provenance);
and an environment map (CPU, RAM, rustc, torch, input hashes) with `seed` nullable.
