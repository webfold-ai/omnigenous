# Datasets: pinning what a run read

A run is only reproducible if the data it read is named exactly. A job may carry a `dataset:` block (on the job, or on one arm, where it replaces the job's);
`plan` and `run` check it, `RunRecord` seals it, `compare` and the promotion lineage gate use it. The code is `src/dataset.rs`.

This crate **never touches the network for a dataset**. It does not depend on corpusforge. It reads the JSON that corpusforge wrote
(`corpusforge resolve ID --revision SHA --out sources.json`, the dataset record, schema 1) and compares it with what the job declares. `datasets verify` is local only.

## The block

```yaml
dataset:
  ref: "hf:gvlassis/ClimbMix"                  # the record id (source:owner/name), as corpusforge names it
  revision: "15905979e830dc1a9dc91ce2587a9c2b8fa62424"   # 40 lowercase hex: the commit. A branch or tag is refused at load
  files:                                        # optional: the files the job reads (all of the record's when absent)
    - data/shard_00.txt                         #   a path, or
    - {path: README.md, sha256: "7d8d8a31...", size: 19}   # a path with the sha256 and size the job expects
  sources: path/to/sources.json                 # optional: corpusforge's resolved record, relative to the working directory
  token_env: HF_TOKEN                           # optional: the NAME of the variable that holds an access token
  max_age_days: 30                              # optional, default 30: how old the record's retrieved_at may be before a warning
```

A dataset with no hub id (enwik8) is a local file named by its hash:

```yaml
dataset: {local: {file: data/enwik8, sha256: "2b49720ec4d78c3c9fabaee6e4179a5e997302b3a70029f30f2d582218c024a8"}}
```

`local` excludes every hub key. The block is strict: an unknown key, a duplicate key, a `revision` that is not 40 hex digits, a `token_env` that is not a
bare variable name, an empty or repeated `files` list are all errors at load, in every command. `revision` is lowercased.

## What refuses what

| situation | `plan` | `run` |
|---|---|---|
| `ref` with no `revision` | WARNING, exit unaffected | REFUSED (exit 2), nothing written |
| `revision` that is not a 40-hex sha (a branch, a tag) | refused at load (exit 2) | refused at load |
| `sources` file unreadable, not schema 1, or holding no record for `ref` | REFUSED (exit 2) | REFUSED |
| the record is not `kind: dataset`, or carries `revision: null` | REFUSED | REFUSED |
| record `revision` differs from the block's | REFUSED, both shas printed | REFUSED |
| a `files` entry absent from the record; its `sha256` or `size` differing; a `sha256` the record cannot confirm | REFUSED | REFUSED |
| `access.gated` is true, "auto" or "manual" (or `auth_required: true`) and the block has no `token_env` | REFUSED | REFUSED |
| the same, `token_env` declared but the variable is not set (empty counts as unset) | WARNING | REFUSED |
| `access.gated: null` (unknown) | WARNING | WARNING |
| `retrieved_at` older than `max_age_days`, missing, or not RFC 3339 UTC | WARNING | WARNING |
| licence class not `open`; `terms_acceptance`; record files with no sha256 | WARNING | WARNING |
| `local:` file present here with a different sha256 | not hashed in `plan` | REFUSED |
| `local:` file not readable here (an arm on a remote host reads it there) | silent | note, like `heldout.file` |

`plan` exits 2 when anything is REFUSED, after printing the cost table, so a pin that contradicts its record is visible before any money is considered.
`run` checks before it prices or writes anything: a refused run leaves the output directory untouched. A sources file given but a `revision` missing does not pin
anything: the warning names the sha the file resolved to, and you put it in the block.

The environment variable is only tested for being set. Its value is not read into a record, a message or a log (a test runs with a marker value and greps every
output and every record file for it).

## `sources.json` as consumed

A single schema-1 record object, `{"records":[...]}`, or a bare list of records; the one whose `id` equals `ref` is used. Fields read: `schema` (must be 1), `id`,
`kind`, `source`, `title`, `url`, `licence.{raw,spdx,class}`, `access.{gated,auth_required,terms_acceptance}`, `revision`, `size_bytes`,
`files[].{path,size,sha256}`, `retrieved_at`. Other keys (tags, downloads, `provenance`, ...) are ignored, so corpusforge may add keys. A file's `sha256` is 64 lowercase
hex or null. The hand-written fixture `tests/fixtures/sources-climbmix.json` shows the shape.

`datasets show sources.json` prints the summary (revision, licence raw -> spdx (class), access, size and how many files have a sha256, age of the record, the sha256 of the
file itself, and the `lineage.dataset` snippet a promotion candidate needs). `datasets verify sources.json --data-dir DIR` re-hashes each recorded file under DIR
(streamed, never held in memory) and reports `ok`, `MISSING`, `MISMATCH` (sha256 or size), `unverifiable` (no recorded sha256) or `REFUSED` (a recorded path that is
absolute or contains `..` is never joined under DIR). Exit 0 all verifiable files match, 2 any missing or wrong, 1 refused input. Unverifiable files do not fail it.

## The record

`RunRecord.dataset` (still schema 3: an additive optional field) is written for every arm whose dataset is pinned:

`{ref, revision, source, licence:{raw,class}, access, files_sha256, sources_sha256, retrieved_at}`, each null when unknown. `files_sha256` is the sha256 of the
`path TAB size TAB sha256` lines (`-` for an unknown value) of the files the job reads, in path order, prefixed by `webtrain-dataset-files:v1`. `sources_sha256` is the
sha256 of the `sources.json` bytes. For a `local:` dataset, `ref` is `local:FILE` and `revision` is the file's sha256.

**Old record ids do not change.** The body gains a `dataset` key only when the field is present, so a schema-3 record written before it keeps the id it had and verifies
(`a_schema_3_record_written_before_the_dataset_field_keeps_its_id_and_bytes` loads the golden v3 body and checks id and bytes). A record that has it is a different
record, and the id covers it: editing the revision afterwards breaks `verify`. Schema 1 and 2 bodies are re-encoded as they were written and never carry it. The schema
number stays 3. A build that predates this field reads a record that has it as a schema-3 record with an unknown key and fails its id check; it does not silently drop it.

## compare

`report` (and `compare`) refuse a fold-versus-baseline ratio when the two arms recorded different `ref@revision`, as they do for different held-out contracts: the line
reads `REFUSED, arms read different dataset revisions: 'fold' recorded hf:...@..., 'grad' recorded ...; no ratio reported`. One arm with provenance and one without
counts as different; an arm whose own runs disagree is refused too. Runs written before this field have none on either side and are not refused.

## Promotion

The `lineage` gate also reads `lineage.dataset` of the candidate: `{ref, revision, sources_sha256}` (see docs/PROMOTION.md). Missing is Insufficient, malformed is a Fail,
and the gates file may waive it (`require_dataset: false`) or pin one revision (`expect_dataset_revision`). `datasets show` prints the snippet to paste.

## Monitor

`monitor export` (Prometheus text and OTLP JSON) carries the dataset as an info gauge, `webtrain_run_dataset_info{...,dataset_ref,dataset_revision,licence_class,dataset_source,sources_sha256} 1`,
one sample per record that has one. The `usage` export is not changed: its meters are physical units and the usage-event type has no label slot.

## What the job files carry

`ladder_climbmix_{c3,c11,pooled}.yaml`: `hf:gvlassis/ClimbMix` at 15905979e830dc1a9dc91ce2587a9c2b8fa62424. `ladder_rust_ghcode.yaml`: `hf:codeparrot/github-code-clean` at
c48d40f9e70f0196f8236901ee35807f7d6c44c0. `ladder_enwik8.yaml`, `adapter_vs_gradient.yaml`, `bytes_vs_gradient.yaml`, `scaling_100m.yaml`: a `local:` enwik8 file with its sha256.
None names a `sources` file (none was resolved), so `plan` and `run` take those pins as declared and say so ("no sources file; the pin is declared, not checked").
`ladder_rust_own.yaml` (the repository's own source) and `scaling_1g.yaml` (a corpus whose composition the file does not name) have no block.

## Not verified, and limits

* No live resolve was run by this crate, and none was run to write the pins above: the two ClimbMix and github-code-clean shas are as given to this work, not looked up here.
  Nothing here checked that a hub still serves them. The fixture is hand-written in the shape of the schema, not the output of corpusforge; whether corpusforge's `resolve --out`
  writes exactly one bare record, a `records` list or a list is not confirmed (all three are read). If a field differs, `datasets show` fails with the field named.
* `revision` must be a 40-hex commit. Hubs that version by number (Kaggle) cannot be pinned in the block yet.
* The pin is a claim about what the run was entitled to read, checked against a record. Whether the arm's command actually read those files is not observed; `datasets verify` can
  re-hash the files on disk, and `input.sha256:*` in the record env covers the files named in an arm's argv, but nothing ties the two together.
* `files_sha256` covers the files the job lists, or all the record's files when it lists none. A record file without a sha256 enters the digest as `-`.
* `retrieved_at` is read as `YYYY-MM-DDTHH:MM:SS[.fraction]Z` only (the form the harness itself writes); other forms warn that the age was not checked.
* Gating is judged from the record's `access` and the NAME of the token variable; the token is never exercised, so a set but wrong token is not noticed.
* Licence classes are the record's own (`open`, `restricted`, `noncommercial`, `unknown`); this crate only warns on a non-open one and decides nothing about use.
