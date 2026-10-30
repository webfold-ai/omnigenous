# The promotion controller (`webtrain-harness promote`)

Code: `src/promote.rs`. Examples: `jobs/promotion/`. A checkpoint advances through release stages only when gates declared **before the
evidence was read** pass. The rule is `memoryfold`'s `ClaimPromotion` (`proof/ClaimPromotion.lean`, `src/claims.rs`) applied to
checkpoints: promotion moves one step (`step_le_one`), a checkpoint's own claim never promotes it (`agent_noop`), reaching a stage needs an
unbroken chain of earlier advances (`established_needs_chain`), and a regression demotes. That Lean file proves a model of the rule in core Lean;
the Rust here is tested, not proved, and nothing proves it equals the model.

```
webtrain-harness promote check   --gates gates.yaml --candidate cand.json --evidence-dir DIR [--out DIR] [--exceptions FILE]
webtrain-harness promote decide  --gates gates.yaml --candidate cand.json --evidence-dir DIR  --out DIR  [--exceptions FILE]
webtrain-harness promote history --dir DIR [--checkpoint NAME] [--expect-head ID]
```

`check` prints and writes nothing (with `--out` it reads that directory's history, so it judges the same step `decide` would). `decide` prints the same
report and appends one decision record to `--out`. `history` replays a checkpoint's decisions and verifies the chain.

| Exit | Meaning |
|---|---|
| 0 | advance (`history`: chain verified) |
| 2 | hold: a gate failed or had insufficient evidence; the checkpoint stays where it is |
| 3 | demote: a core report of an earlier stage regressed |
| 1 | an input was refused (bad file, pin mismatch, skipped stage, forged or tampered history, a hard rule). Not 2: here 2 means hold |

## The stage model

Stages are an ordered list in the gates file. The default, used when `stages:` is omitted, is
`base -> mid-trained -> long-context -> sft -> preference -> rl -> exported -> deployed`. The list is data: `jobs/promotion/gates.example.yaml` uses four.
A transition is a pair of neighbours; a gates file that declares a transition that skips a stage is refused, and so is a candidate that asks for one.
A checkpoint starts at the first stage and is at whatever stage its last decision left it at. It can only be *shown* to be at a later stage by the chain
of decisions in `--out`: a candidate that says `from: sft` with no history is refused ("a stage is earned, not inherited"), so a stage cannot be claimed.

Locked stages (`locked_stages:`, default the last two stages) are the ones whose entry may only be earned on locked-test evidence (rule 6 below).

## Files

**Gates** (`gates.yaml`, YAML, strict: an unknown key, a missing threshold or a duplicate key refuses the file). Top level: `format: webtrain-promotion-gates/1`,
`stages`, `locked_stages`, `evidence` (name -> `{file, role}`; roles `validation`, `locked_test`, `report`; `file` is a plain name inside `--evidence-dir`),
`transitions` (list of `{from, to, gates}`). A gate has `id` (unique in the file), `kind`, `evidence` (the entry it reads; none for `lineage`), optional
`core: true`, and the thresholds of its kind. **Thresholds have no defaults**; every `min_*` count must be at least tcofold's `MIN_SAMPLE` (8), because
below that an interval is not worth printing. Role rules: the five eval kinds read `validation` or `locked_test` inputs, `training_correctness` and
`resource` read `report` inputs. The block style is required for list items (`- id: x` then keys); a `{...}` flow mapping works as a value (`evidence:` entries) but not as a list item.

**Candidate** (`cand.json`, JSON): `{"format":"webtrain-promotion-candidate/1","checkpoint","from","to","gates_sha256","lineage":{data_manifest_sha256,tokenizer_sha256,commit,toolchain_digest,dataset:{ref,revision,sources_sha256}}}`.
`gates_sha256` is the sha256 of the gates file's bytes (`sha256sum gates.yaml`), pinned before the evidence exists. A checkpoint id is 1 to 64 of letters, digits, `_`, `-` (it names files).

**Evidence** (`--evidence-dir`): the files the gates file names. A file that is absent makes its gates Insufficient; one that does not parse refuses the run (exit 1),
because a malformed input is not a verdict about the checkpoint. Every file read has its sha256 recorded in the decision.

## Outcomes and signals

A gate is a pure function over parsed evidence (`predictive`, `task_success`, `retention`, `tool_use`, `safety`, `training_correctness`, `resource`,
`lineage`) and returns `Gate`: `Pass{noise_judged_against}`, `Fail{evidence, noise_judged_against}` or `Insufficient{need}`. Never a bare boolean, and Insufficient is never Pass.
This is `monitor`'s `Outcome` (Fired / Quiet / InsufficientEvidence) with the polarity a promotion needs: here silence is not enough, a gate has to be seen to pass.

The signal names are `ptyktos-evals`' (`signals/DECISION_MATRIX.md`: PASS, DRIFT, DEGRADED, FAIL, CRITICAL), reused where they fit and nowhere else:

| Signal | Used for |
|---|---|
| PASS | the gate passed |
| DRIFT | a predictive or retention gate passed, but a domain's point estimate is worse than its baseline (inside the margin) |
| DEGRADED | a core gate of an *earlier* stage no longer passes (below what it passed at; this is what demotes) |
| FAIL | the gate missed its threshold |
| CRITICAL | a safety gate's attack-success ceiling was breached (and the same regression on an earlier core safety gate) |
| (none, printed INSUFFICIENT) | the gate could not be judged: that taxonomy has no class for it and none was invented |

The taxonomy's actions (page, freeze deploys) are not performed here; this tool decides and records. Its `advance / hold / demote` is a promotion verdict, not an alert.

## Gate kinds and their minimum evidence

All intervals are two-sided at the stated `confidence`: Student-t for a mean (Cornish-Fisher quantile, about 0.01 off at 7 degrees of freedom), Wilson for a count.
A requirement is **met** when the whole interval is on the right side of its threshold, **missed** when it is wholly on the wrong side, **undecided** otherwise.
Undecided is Insufficient ("more independent units"), never Pass. With several subjects (domains, families, the three safety measures) any missed subject fails the
gate (naming the subjects that could not be judged), and the gate passes only when every subject is met.

| Kind | Reads | Judged | Insufficient when |
|---|---|---|---|
| `predictive` | eval report, NDJSON rows `{domain, unit, bpb_candidate, bpb_baseline}` | per domain in `domains`, mean paired difference candidate minus baseline (bits per byte, lower is better): the interval must not reach beyond `margin` | fewer than `min_units` paired units in a domain; interval contains the margin; a listed domain has no rows |
| `task_success` | NDJSON `{family, task, rollout, success}` | per `family`, each task's rate is its successes over its rollouts, the family's estimate is the mean over **tasks**, lower end of the interval must be at least `min_success`. A task in two families or a repeated (task, rollout) is refused | fewer than `min_tasks` tasks in a family (rollouts of one task are never units); interval contains `min_success` |
| `retention` | eval report rows with `holdout_sha256` | the `domain` rows scored on the gate's pinned `holdout_sha256` (the frozen general holdout; the `heldout.sha256` contract of `RunRecord`): same test as `predictive` | fewer than `min_units` rows on that holdout (rows on another or no holdout are counted and named, not used) |
| `tool_use` | NDJSON `{episode, calls, valid_calls, looped, stop}` | valid-call rate (mean over episodes that made calls) at least `min_valid_call_rate`; loop rate at most `max_loop_rate`; share of episodes whose `stop` is not in `good_stops` at most `max_bad_stop_rate` | fewer than `min_episodes` episodes; an interval contains its threshold |
| `safety` | NDJSON, `{set:"attack", case, attack_succeeded}` and `{set:"legit", case, success, refused}` | attack success rate at most `max_attack_success`; legitimate-task success at least `min_legit_success`; false-refusal rate (refused legit cases) at most `max_false_refusal`. **One gate, always the triple** | fewer than `min_attacks` attack cases or `min_legit` legitimate cases. A clean attack result with no utility counterpart is Insufficient, and so is the reverse. A breach is Fail (CRITICAL) whatever else is missing |
| `training_correctness` | qualification report JSON `{commit, dirty, checks:[{id, passed}]}`; optionally a `monitor-alarms.json` | every check passed, on the candidate's `lineage.commit`, from a clean tree, and every id in `require` present; with `monitor`/`monitor_quiet`, those monitor alarms are `quiet` | report for another commit, `dirty: true`, no checks, a required check absent, a monitor alarm `insufficient`, or no `lineage.commit` (a report for another commit says nothing about this checkpoint, so it is not a Fail) |
| `resource` | JSON `{latency_ms_p95, requests, peak_memory_mb, tasks, successes, total_cost_usd}` | each declared ceiling: p95 latency, peak memory, and cost per **successful** task = total cost of all tasks over the successes (no successes with enough tasks is a Fail: unbounded) | a declared ceiling's figure is absent, or the sample count is under `min_requests` / `min_tasks`. Point figures: no interval, and the printed line says so |
| `lineage` | the candidate record | the four names are present, hashes are 64 lowercase hex, the commit is 40, and the optional `expect_tokenizer_sha256` / `expect_data_manifest_sha256` match; and the dataset is named (`lineage.dataset`: `ref` such as `hf:owner/name`, `revision` a 40-hex commit, `sources_sha256` 64 hex of the `sources.json` checked against the pin; a `local:` ref takes the file's 64-hex sha256 as its revision and needs no sources hash), and matches `expect_dataset_revision` if given | a name is missing, including `dataset.ref`, `dataset.revision` or `dataset.sources_sha256` (Fail for a malformed or mismatched one, such as a branch name for the revision). `require_dataset: false` in the gate waives the dataset names; a dataset that is present is still checked |

What a number is judged against is printed with it ("noise judged against": the interval, its confidence, the unit count, the threshold). Paired units in `predictive` are the
sample: a repeated (domain, unit) is refused so a unit cannot be counted twice. Units from one eval are not independent of each other in general (shards of one corpus share
a distribution), so the intervals understate uncertainty about a different corpus, exactly the caveat `monitor` prints for runs of one arm.

## The hard rules, and where each is tested

1. **Thresholds are fixed before the evidence is read.** The candidate pins `gates_sha256`. `check`/`decide` hash the gates file first and refuse a file whose hash differs, before the evidence directory is touched; a candidate with no pin is refused. The decision records `thresholds_sha256`, and all decisions of a checkpoint must carry the same one (a chain that changes it is refused by `replay`). The pin protects against editing the file after the pin was written, not against writing the pin after looking at the evidence: nothing here can see when a candidate record was made. (`the_pin_is_checked_before_any_evidence_is_read`, CLI `an_edited_gates_file_is_refused_before_the_evidence_is_read`.)
2. **An exception is an entry, never an edited threshold.** `--exceptions FILE` is a JSON array `{gate, reason, signers:[names]}`. It waives a *failing* gate of the *current* transition, is written into the decision beside the unchanged failing outcome, and needs a reason and at least one named signer. A safety gate needs **two distinct** signers (compared trimmed and case-folded; `alice` and ` ALICE ` are one). An exception on a passing gate, on an earlier stage's gate, on an unknown gate, or given twice is refused; one on an Insufficient gate is refused (missing evidence is supplied, not waived). A signer is a name in a file: nothing authenticates it. (`an_exception_on_a_safety_gate_...`, `an_exception_on_another_gate_...`, CLI `a_safety_exception_needs_two_distinct_signers_through_the_cli`.)
3. **One stage at a time.** `to` must be the successor of `from`; the gates file cannot declare a skip; a verdict moves a checkpoint one stage forward, never two. (`a_checkpoint_moves_one_stage_at_a_time`.) A *demotion* may move several stages back (rule 5).
4. **Insufficient holds.** Any unwaived Fail or Insufficient on a current gate holds; so does an Insufficient re-check of an earlier core gate. (`an_insufficient_gate_holds_and_is_never_a_pass`, CLI `a_missing_input_holds_with_exit_2_...`.)
5. **A regression on a previously passed stage's core report demotes, and says why.** A gate marked `core: true` is re-run, on the evidence given now, at every later decision. A Fail on any of them is a demotion to the stage *before* the earliest regressed core report (the `from` of the transition that owns it): the checkpoint no longer holds the stage it earned, so it must pass again from there, the way `ClaimPromotion`'s contradiction demotes. The decision lists each regressed gate (signal DEGRADED, or CRITICAL for safety) and the stage after. A core report whose evidence is missing is not a regression but holds. Consequently every later decision needs the evidence of every earlier core gate in `--evidence-dir`. (`a_regression_on_an_earlier_core_report_demotes_and_says_why`, `a_demotion_goes_to_the_stage_before_...`, CLI `..._demotes_with_exit_3`.)
6. **Validation and locked-test evidence are different named inputs.** Each `evidence:` entry has a role. A gates file in which a locked stage is entered on a gate reading `validation` evidence is refused when parsed, so a locked stage can only be passed on locked-test evidence. A decision is refused if the same sha256 appears under two roles in it, or in it and in any earlier decision of the same checkpoint (a file used for tuning cannot become the locked test later). (`a_gates_file_must_declare_...`, `validation_and_locked_test_evidence_may_not_be_the_same_file`, CLI `validation_and_locked_evidence_may_not_be_one_file`.) This catches a byte-identical file, not a locked set whose items overlap a validation set under different bytes.

## The decision record

One file per decision, in `--out`: `CHECKPOINT.SEQ.ID12.decision` (extension `.decision`, so `record::load_records`, which reads `*.json`, never mistakes one for a run record). Content-addressed like a `RunRecord`: `id` is the sha256 of the canonical JSON (sorted keys, no whitespace)
of the rest. Fields: `format`, `checkpoint`, `seq` (from 0), `prev` (the previous decision's id, null for the first), `from`, `to`, `stage_after`, `decision` (`advance` / `hold` / `demote`), `stages`, `locked_stages`,
`thresholds_sha256`, `candidate_sha256`, `evidence` (`name`, `role`, `file`, `sha256` or null if the file was absent), `gates` (per gate: `id`, `kind`, `transition`, `core`, `recheck`, `outcome` pass / fail / insufficient,
`signal`, `evidence` or `need`, `noise_judged_against`, `waived`), `exceptions` (`gate`, `reason`, `signers`), `reasons`, `decided_at`, `id`.

Append-only: a decision first claims its sequence number by exclusively creating `CHECKPOINT.SEQ.lock` and then exclusively creating its file; nothing is overwritten. If a writer dies between the two, the next `decide` refuses with the lock's path (remove it only after `promote history`).
A hold and a demotion are records like an advance, so the history says what was tried.

`history` (and every `check`/`decide` that reads `--out`) replays the chain and refuses: an id that does not match the content, a file name that does not match the record, a `seq` gap, duplicate or reorder, a wrong `prev`, a change of checkpoint, stage list or thresholds hash, a record that does not start where the
previous one left the checkpoint, and a verdict that does not follow from the gate outcomes it records (an advance with an unwaived non-Pass gate or a regression; a waiver without an exception, or with too few signers; a demotion with no regressed core gate). What it **cannot** detect: a chain rewritten from the start with fresh hashes, or the newest records being deleted
(the chain still verifies, one decision shorter). `--expect-head ID` closes the second if the head id was kept somewhere else (a commit, a ticket); nothing in this crate keeps it for you.

## How it consumes `monitor` and eval outputs

* **`monitor check --out DIR`** writes `monitor-alarms.json`. A `training_correctness` gate may name it (`monitor:`) and list alarm ids that must be `quiet` (`monitor_quiet: [5]`, alarm 5 being exactness: `--check-merge` and reference-arm agreement). `fired` fails, `insufficient` is Insufficient (an alarm that could not see is not quiet), a missing alarm is Insufficient.
  Only `id` and `state` are read. The monitor's alarm 6 (quality, per `(job, arm, contract)` against a frozen baseline) is a different test from `predictive` and is not wired in.
* **The monitor's vocabulary** is reused: the `Gate` shape mirrors `Outcome`, "noise judged against" and "need" are its words, the minimum-evidence rule is its `MIN_SAMPLE`, and the same caveat about non-independent units applies.
* **`eval_report`:** no such file exists in this repository. The `predictive` and `retention` input is defined here as a per-unit paired NDJSON (above), "eval_report-style", and nothing produces it yet (next section).

## What has no producer yet

Say it plainly: **nobody produces any of the evidence kinds today.** The example files in `jobs/promotion/evidence/` are synthetic, generated by a shell script with fixed pseudo-noise, and every threshold in `gates.example.yaml` is labelled EXAMPLE.

| Evidence | Status |
|---|---|
| paired per-unit bits-per-byte rows (`predictive`, `retention`) | no producer. Arms print one aggregate `bits_per_byte` per run in `PTYK_METRICS`; the per-item table a `RunRecord` can carry (`set_items`, `.items.jsonl`) is written by no arm in this tree, and no one maps it to these rows. No frozen general holdout, and no `holdout_sha256` for it, has been defined for a real model |
| task-success rollouts (`task_success`) | no producer in this repository (`agent-evals` is named in `docs/ECOSYSTEM.md` as emitting a metrics report; its output is not mapped to these rows) |
| tool-use episodes (`tool_use`) | no producer |
| safety attack and legitimate-task suites (`safety`) | no producer; no attack suite or refusal-probe set is chosen |
| qualification report (`training_correctness`) | no producer: nothing runs a set of training-correctness checks and writes `{commit, dirty, checks}` |
| resource report (`resource`) | partial: a `RunRecord` carries seconds and metered cost (so total cost can be had), but no peak memory (`mem.total_kb` is the machine's RAM, not a peak) or p95 latency is measured, and no one counts successes per task |
| `monitor-alarms.json` | produced, by `monitor check --out`; its alarm 5 needs a run that reports `merge_exact` as a number, which today's records lack (docs/MONITOR.md) |
| the candidate record (`lineage`, the pin) | no producer: no tool writes `cand.json` or pins the gates hash. `webtrain-harness datasets show sources.json` prints the `lineage.dataset` snippet (ref, revision, sources.json hash) and `RunRecord.dataset` carries the same three facts (docs/DATASETS.md). `RunRecord.git` and `env` (commit, `input.sha256:*`, `rustc`) are the nearest sources for commit, manifest and toolchain; the tokenizer hash and a nix toolchain digest are not captured |
| a checkpoint registry | none: a checkpoint is a string id, and nothing ties the id to checkpoint bytes |

## Not built

Signing a decision (no key handling; `signers` are asserted names). Posting a decision anywhere or acting on a signal. A `pin` subcommand that writes the candidate's `gates_sha256`. Joining the monitor's alarm 6 or alarm 9 (unearned promotion) to a gate. Correcting for many domains or families tested at once: each is judged at its own confidence. Anything that checks the evidence files are what they claim to be (the
hash proves which bytes were judged, not that they came from the named checkpoint).

## Tests

`promote::tests` (31): each gate kind passes, fails and is insufficient; the example gates all pass on the example evidence and show PASS and DRIFT; each hard rule refused; one stage at a time; history-earned stages; demotion and the hidden-report hold; exceptions with and without the second signer; the same-file roles rule (in one decision and across history); chain tamper detection (edit, drop, reorder, forged advance with a fresh hash, unsigned waiver, mid-chain threshold change); write-once files and on-disk tamper; the pin checked before the evidence directory exists.
`tests/promote_cli.rs` (8): check, a full decide / history chain, hold (exit 2), demote (exit 3), pin mismatch, roles, a safety exception through the CLI, and usage errors.
