# Record schema, second generation (SCHEMA_VERSION 3)

The repository already had a schema 2 (integer minor-unit dollars, frozen prediction, operation id). This document is the next generation, written
as `"schema": 3`. This build reads schemas 1, 2 and 3 and writes 3. File name is `RECORD-V2` because it is the second generation of the design
described by the survey; the number in the file is 3.

## Fields added in schema 3

| field | form | why |
|---|---|---|
| `seed` | integer or `null` | a deterministic build has no seed. Schemas 1 and 2 always have an integer |
| `git` | list of `{repo, sha, dirty}` | the run can depend on more than one repository. v1/v2's single `{sha, dirty}` loads as one entry with repo `.` (an empty list when both were null) |
| `labels` | ordered list of `{name, value}` strings | grades, verdicts, signal classes: outcomes that are not numbers. Order is part of the sealed body |
| `env` | object of string values | cpu model, cores, RAM, kernel, rustc, harness version, input digests, the held-out contract |
| `items` | `{sha256, rows}` or `null` | digest and row count of the per-item table |

Everything else is schema 2's body. `usd_per_s` is not carried (schema 2 already dropped it).

## Per-item table

`ARM.seedN.ID12.items.jsonl` (`ARM.noseed.ID12...` without a seed), one canonical JSON object per line, written beside `ARM.seedN.ID12.json`. The
record seals its sha256 and row count, so the table cannot change without the record's id changing, and the table's file name carries the first 12 hex
digits of the record id. `load_records` verifies it: a missing table, a table whose sha256 differs, or a wrong row count is an error. A record
without `items` has no table. API: `RunRecord::set_items(jsonl)` before `seal`, then `write_items(dir, &rec, jsonl)`; `items_jsonl(rows)` builds the canonical lines.

## Reading old records

A v1 or v2 record is re-encoded with its own old body (v1: float dollars; v2: minor units) so its id verifies and the file re-encodes byte for byte
(tests: `a_schema_1_record_still_loads_...`, `a_schema_2_record_still_loads_...`). It loads into the current struct with `git` of one entry,
`seed` of `Some(n)`, empty `labels` and `env`, no `items`. `RunRecord::upgraded()` gives the same facts as schema 3 with a new id and v1's float
dollars converted to minor units (half to even, USD/6). Nothing rewrites files on load.

## env, captured at run time

`record::capture_env(argv)`: `cpu.model` and `cpu.cores` from /proc/cpuinfo, `mem.total_kb` from /proc/meminfo, `kernel` from
/proc/sys/kernel/osrelease, `rustc` from `rustc --version` when rustc runs, `harness.version`, and `input.sha256:<arg>` for each argument after
argv[0] that is an existing regular file of at most 256 MiB (larger: `skipped:<bytes> bytes`; missing paths are left out, not guessed). The digest
is taken before the run, from the expanded argv. An argument that is an output path from an earlier run is hashed like any other file. Keys that
cannot be read on the machine are absent. It reads the machine the harness runs on; an `ssh` arm runs elsewhere, and its cpu is not captured.

## Held-out contract

`quality: {..., heldout: {file, bytes_from_end, sha256}}` (also accepted as a top-level `heldout:`), recorded as `env` keys `heldout.file`,
`heldout.bytes_from_end`, `heldout.sha256`. `run` checks the file's sha256 and size when the file is readable on the harness machine. `compare`
(and so `report`) compares the contract recorded by the successful runs of the fold arm and the baseline arm: differing contracts, a contract
on only one arm, or runs of one arm that disagree make the comparison refused: `matched_quality` is false, no ratio is computed and the report says
why. Records with no contract on either arm (every v1/v2 record) are not refused: nothing is claimed either way.

## MLflow

Endpoints used, under `/api/2.0/mlflow/` (read from `service.proto`'s `rpc` option blocks at MLflow commit a22533b4): `GET experiments/get-by-name`
(query `experiment_name`), `POST experiments/create` (`name`), `POST runs/search` (`experiment_ids`, `filter`, `max_results`), `POST runs/create`
(`experiment_id`, `start_time` ms, `tags`), `POST runs/log-batch` (`run_id`, `metrics` of `{key, value, timestamp, step}`, `params` and `tags` of
`{key, value}`), `POST runs/update` (`run_id`, `status` `FINISHED`/`FAILED`, `end_time` ms).

Read from `handlers.py` / `validation.py`: a missing experiment is HTTP 404 with `error_code` `RESOURCE_DOES_NOT_EXIST`; a duplicate is 400
`RESOURCE_ALREADY_EXISTS`; `log-batch` takes at most 1000 metrics, 100 params, 100 tags, 1000 entities; `MAX_PARAM_VAL_LENGTH` 6000,
`MAX_TAG_VAL_LENGTH` 8000, key length 250; keys match `^[/\w.\- :]*$`; metrics require `key`, `value` and `timestamp`; the bearer token is the
`Authorization: Bearer` header. Inferred, not read from source: that the filter `tags.record_id = '..' and tags.webtrain_export = 'complete'`
matches on a real server's SQL and file stores (the grammar is documented in `SearchRuns.filter`, the test is a mock), and that a server answers an
empty search with `{}` (protobuf JSON omits empty repeated fields; the exporter also accepts `{"runs":[]}`).

## `dataset`, an additive field of schema 3

`dataset` is `{ref, revision, source, licence:{raw,class}, access, files_sha256, sources_sha256, retrieved_at}` and names the data a run was entitled to read (docs/DATASETS.md).
It is not a schema bump: the key is written into the sealed body only when the record has a dataset, so every schema-3 record written before it keeps its id and
re-encodes to the same bytes (tested against the golden v3 body); a record with a dataset is a different record and its id covers the field. Schemas 1 and 2 never carry it.
