# Retrospective shared-registry ingest package — item 120

**Prepared, not registered.** Original runs had no shared-registry declaration. The authoritative
shared iotaDB destination/custody is not verified yet; no writer invocation or actual run ID is
claimed. Operately, PRs, this directory, a docs example and a disposable database are not that
registry. Nexus is a read-only view; no Nexus deployment/configuration change is requested.

## Verified existing contract

Authoritative source revision:
[`webfold-ai/iotadb@e43484fc8d61b5b208fc1081e2b70c3e4d39ab57`](https://github.com/webfold-ai/iotadb/tree/e43484fc8d61b5b208fc1081e2b70c3e4d39ab57):
`src/bin/experiment_record.rs`, `src/experiment/schema.rs`,
`src/experiment/adapters/{experiments_bin,mod}.rs`. Source read through authenticated GitHub API.

Use the existing Rust `experiment_record` writer, format **`ptyktos-experiments`**. That is the
literal binary-report adapter name, not a claim that Ptyktos/Python trained this candidate.
Ingest **each selected `.txt` file**, not the directory (directory ingestion would also select
sidecars/manifest as reports). Its sibling `<stem>.meta.json` is the existing sidecar contract.

| Ingest field | Our value / provenance |
|---|---|
| report `family` → suite | `native-graph-attention-item120` |
| report `benchmark` → target | `pubmed` |
| sidecar `bin` | `spinor-qgat-experiment` |
| sidecar `model` | `native-qgat-5wire-2block` or `native-gatv2-1layer` |
| `binary_sha256` | Actual fitted executable: `af01f1997b1ea32463b4ece9300d546c90f1b6597ea8961e1cf735cf72e23ce3` |
| `source_sha256` | SHA256 of the retained native `source.sha256` manifest bytes, `c570d0c379dd18b8e2bd7b9e517690ec4b115b8e50be2426725dd755b6fd90af` |
| `argv` | Original command string from each independent `time -v` capture; not a reconstruction |
| `dataset` | Readable pinned archive file; writer hashes its bytes. Current sidecars target the approved fit host's owned mirror. |
| config digest **C** | Adapter's `sha256(binary_hex + NUL + source_hex + NUL + argv)` |
| dataset digest **DS** | `7e671409fd689d45ef0715b75be43cacbf416e14d4d84beadb5965ef2e5d028f` |

The original output directory remains in `argv`, so the three timing repeats have different
adapter configuration digests despite identical mathematical hyperparameters/seed. Do not
substitute a JSON-config-file digest for **C**. The query's `--dataset` takes **DS**, not a file path.

`reports/manifest.json` has all six exact `(suite,target,model,C,DS)` tuples, predicted fingerprint
keys and predicted content-derived IDs. They are **expectations only**, `actual_registry_run_id`
is null and `registry_write_attempted` is false. Only successful ingest **after seal** plus a fresh
`already-ran` readback can establish actual registration. Keep that later receipt separate from
this preparation snapshot.

## Inputs / original timestamps

`reports/{qgat,gatv2}-trial-{1,2,3}.{txt,meta.json}` are explicitly labeled **retrospective derived
reports**, not original stdout or new fits. Native Rust
`experiments/spinor-qgat/src/bin/registry_export.rs` verifies the archive pin, exact JSON agreement
between each unmodified native receipt and stdout capture, original successful process exit/RSS,
and fixed seed/split/update budget before exporting all numeric results and provenance.

Original captures/receipts/time-v histories, full split and native source/binary hashes remain in
`../receipts/pubmed/trial-*`. Reports retain original receipt/stdout/time-v hashes and selected
parameter digests. Single-seed and Lean-theorem-scope limits travel in every report. No new fit,
Python conversion, registry write or fabricated preregistration occurs in export.

Original UTC process start/finish were **not instrumented**. They remain unknown/null. Source
receipt filesystem mtimes were preserved by the box fetch and are recorded separately in
`../receipts/pubmed/timestamp-provenance.json`; these are not process start/finish measurements.
The pinned adapter leaves structured start/finish unset and does not promote metrics into a
headline `score`; `already-ran` may print `score -` even though numeric metrics and stdout artifact
were stored. Do not fill those fields with retrospective ingest time.

`../receipts/registry-export-final.log`: **3 exporter tests passed**, release export produced six
reports/sidecars, exit 0; 1.25 s / 194,360 KiB enclosing one-CPU finite stage. Tests check exact
non-exponent numeric roundtrip (the existing adapter does not parse scientific notation), numeric
versus hash/date handling, original command extraction and process exit/time/RSS parsing.
The exporter source/executable digests are in `reports/exporter.sha256` and manifest.

## Regenerate without fitting or writing the registry

On an approved host, with the archive available at a path the actual writer can also read:

```sh
ROOT=$PWD
cd experiments/spinor-qgat
cargo test --locked -j1 -p spinor-qgat-experiment --bin registry_export
cargo build --locked -j1 -p spinor-qgat-experiment --release --bin registry_export
"${CARGO_TARGET_DIR:-target}/release/registry_export" \
  "$ROOT/docs/research/spinor-qgat-120/receipts/pubmed" \
  "$WRITER_READABLE_PINNED_PUBMED_FILE" "$ROOT/retrospective-export"
```

The executable reads/hash-checks that file first; no dataset conversion occurs. If the actual writer
is on another host, re-export there using the same archived bytes. Changing the readable dataset
path does not change its digest, original fit argv, report ID or fingerprint. A missing dataset is
not acceptable: the adapter would otherwise silently use the `unknown` sentinel.
The actual bounded build/export is `scripts/spinor_qgat/registry-export-stage.sh` inside the existing
remote gate. The report package is independent of destination readiness.

## Single writer: ingest, then fresh readback (NOT executed yet)

Only after the custodian verifies the existing shared directory and executable, supply the actual
values. Do **not** create/guess a directory from examples or use a test/demo destination.
For one selected file, from this directory:

```sh
set -eu
: "${EXPERIMENT_RECORD:?verified official executable required}"
: "${VERIFIED_SHARED_DIRECTORY:?custodian-verified existing shared destination required}"
test -d "$VERIFIED_SHARED_DIRECTORY"
test -r "$(jq -r .dataset reports/qgat-trial-1.meta.json)"
"$EXPERIMENT_RECORD" ingest --data-dir "$VERIFIED_SHARED_DIRECTORY" \
  --format ptyktos-experiments --path "$PWD/reports/qgat-trial-1.txt"
# Require exit 0: CLI prints IDs BEFORE seal, so printed IDs alone do not prove a sealed write.
C=$(jq -r '.runs[] | select(.report=="qgat-trial-1.txt") | .config_digest' reports/manifest.json)
"$EXPERIMENT_RECORD" already-ran --data-dir "$VERIFIED_SHARED_DIRECTORY" \
  --suite native-graph-attention-item120 --target pubmed --model native-qgat-5wire-2block \
  --config "$C" --dataset 7e671409fd689d45ef0715b75be43cacbf416e14d4d84beadb5965ef2e5d028f
```

Repeat as the **same single writer** for the other five explicit `.txt` files using their own
manifest tuples. Preserve invocation UTC, destination, executable identity, raw ingest exit after
seal, actual IDs and fresh readback fingerprint/IDs in committed readback receipts. Compare the
observed values with manifest expectations. No second writer, directory-wide ingest, fabricated
readback, Nexus config change or additional fit is needed.
