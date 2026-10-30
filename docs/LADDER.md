# The corpus ladder and the CountLM side of it

Question: does CountLM's advantage survive outside enwik8? This file is the data (six slices, each with nested train rungs and one
fixed held-out file), how it was built, and the CountLM half of the measurement. The transformer half is not here: another agent is
adding strided scoring and per-byte loss dumps to the transformer side, and nothing in this file was run on a transformer.
Everything below was measured on this box unless it says "not run".

Box: 4 vCPU, 15 GB RAM, no GPU, shared with other agents. The CountLM runs below used `examples/fold_scale` from modelfold, the binary
built with `RUSTFLAGS='-C target-cpu=x86-64-v3'` (`gb-target-v3/release/examples/fold_scale`), `--path stream` (the default), one
process at a time under `flock measure.lock`. Other agents' untimed work still shared the CPU: the 1-minute load average read just
before and after each run is in the table (4.3 at the start of the first slice, 1.1 to 2.8 afterwards). No other timed job ran
during a run (one lock hold covered a whole slice, runs back to back), but timings carry that background load, so read the seconds
as "this box on this day", not as a benchmark of the model.

## The slices

All files are under `/tmp/claude-0/-home-user/c6108ccd-8ce0-5334-a965-7df057175be9/scratchpad/ladder/<slice>/` (about 1.5 GB; not committed).
Rungs are decimal: 1 MB = 1,000,000 bytes. Every train file is a byte prefix of the next, and of `combined.bin`.

| slice | source (id @ revision) | gated / licence field | split unit | rungs built (bytes) | held-out bytes |
|---|---|---|---|---|---|
| `enwik8` | enwik8, sha256 2b49720e...c024a8 | n/a / Wikipedia text (CC BY-SA 3.0, GFDL) | byte offset (existing split) | 1M, 8M, 32M, 96M | 4,000,000 (the last 4,000,000 bytes of the file) |
| `climbmix_pooled` | `gvlassis/ClimbMix` @ 15905979e830dc1a9dc91ce2587a9c2b8fa62424 | gated:false / none in the card; upstream `nvidia/Nemotron-ClimbMix` says cc-by-nc-4.0 | document | 1M, 8M, 32M, 128M | 4,000,000 |
| `climbmix_c3` | same, cluster_id=3 | same | document | 1M, 8M, 32M, 128M | 4,000,000 |
| `climbmix_c11` | same, cluster_id=11 | same | document | 1M, 8M, 32M, 128M | 4,000,000 |
| `rust_ghcode` | `codeparrot/github-code-clean` @ c48d40f9e70f0196f8236901ee35807f7d6c44c0 | gated:false / apache-2.0 (card), each file keeps its own licence, only permissive ones kept | repository (`repo_name`) | 1M, 8M, 32M, 128M | 4,000,000 |
| `rust_own` | our repos' Rust source, `data/rust_split.txt` (sha256 14a89f39...e3c6d, built 2026-10-25) | own code | repository (train repos vs webtrainer + verdict) | 1M, 8M, 32M, 43,665,484 (all of train) | 3,080,333 (existing split kept) |

`enwik8` has no 128 MB rung (96 MB is all that fits next to the 4 MB tail) and `rust_own` has only 43.7 MB of train, so each has a
"full" rung instead. `combined.bin` per slice is the largest rung followed by the held-out file; its sha256 is the whole-file hash the
harness job files carry:

| slice | combined.bin sha256 | held-out sha256 |
|---|---|---|
| enwik8 | 2b49720ec4d78c3c9fabaee6e4179a5e997302b3a70029f30f2d582218c024a8 | 780f2fff9e6be85c1e6bd62da687494a0555c86c92b4e56fbf4e4bfe502c0e46 |
| climbmix_pooled | 093b41e9709754ad655c982a05276e34ddd2239dfe9b8e714192b45bf13c775e | 8ce2654f6f8b27905dbf5a63a09461fa769a11719d33a7ada2f79b599dc1197b |
| climbmix_c3 | eda6520249011ac3d05b4150921176ac1d417dea1501e53eb4dca45ffc26554d | 9dd9e0ccade2ad904805063496cc837191dacd51cb2b87a0e45cf0352313a15b |
| climbmix_c11 | a5424b988defd5bbd68ff8fb63ca9807caef60de1c2e969014020390c6bde9ca | 7fdf16f844e92946f53b8fb3438a29bce769a2778d7e1fe2f18fdaddc89ff61e |
| rust_ghcode | 27d80d065d4471a1b737e28825fe957c7239ef8d263a3a77b0b3df69e9538ce1 | 5a144eb75b5384962ca373558ba0203d02bcf1d5a01c313ed4ed018e945f814d |
| rust_own | 14a89f399a36c8b860d87d518559021300e12bc57c7a0ab24409f237df4e3c6d | 85bbdb726675af992d3f14fb115fe367532c46ef5227d911ad6b8de5a727ddc8 |

The jobs are `webtrainer-harness/jobs/ladder_<slice>.yaml`: a `heldout:` block (file `data/ladder/<slice>/combined.bin`,
`bytes_from_end` = the held-out size, `sha256` = the combined file's) and one order-6 CountLM arm per rung with the measured
`est_seconds`. `tests/jobs.rs` counts the shipped job files, so its expected count went from 7 to 13 with them (the only non-doc,
non-job edit in this change; the test passes in a private build with those 13 files: 3 passed).

## How the slices were built

Tool: `corpusforge slice` (`src/slice.rs` in corpusforge, behind `--features slice`, which pulls the `parquet` crate 60.1; crates.io
resolved). Subcommands: `inspect`, `extract`, `build`, `fixed`, `neardup`, `divergence`. The module has six unit tests (nested prefixes
and the combined tail, reproducibility under input reordering, repository disjointness plus exact-copy collapse, near-dup detection,
chunking); they pass in a standalone driver. The full corpusforge crate does not build on this box (webfold dependency), so the
`main.rs` dispatch line and the cargo feature were not compiled with it. No Python was used anywhere.

1. **Inspect.** `gvlassis/ClimbMix` is parquet with one `text` column (strings, not GPT-2 token ids), partitioned by directory
   `cluster_id=1..20`, so the cluster label is the directory (the files carry no label column). Shards are about 275 MB, 8 to 718 per
   cluster, shuffled within a cluster. `nvidia/Nemotron-ClimbMix` (what `nvidia/ClimbMix` redirects to) is GPT-2 token ids with no cluster
   labels in the parquet, which is why the re-upload was used. The SHA-256 of every downloaded shard equals the LFS oid the hub lists (20 of 20 ClimbMix shards, 73 of 73 code shards, compared from the hub's tree listing).
2. **Extract.** One parquet shard per use, downloaded with curl pinned to the revision, read with the `parquet` crate, turned into a
   doc store (one record per unique document, key = first 128 bits of SHA-256 of the text), then deleted. Exact duplicates inside a shard were
   dropped (1,828 across the 20 pooled shards).
   * pooled: shard 0 of each of the 20 clusters, the lowest-key documents of each, 56,000 documents in total, per cluster in proportion to
     the card's document counts (cluster 12 is 25.7%, cluster 15 is 0.23%). The label of a document is its cluster id.
   * cluster slices: shard 0 of the cluster, lowest-key documents up to 150 MB.
3. **Build.** Documents are sorted by key and exact copies collapsed; groups (a document, or a repository) are ordered by
   `splitmix64(group ^ constant)`; the first groups fill the held-out file (a group above 20% of its size is never held out and stays
   available to train), the rest feed the train stream in that order, documents joined by two newlines. Rungs cut the stream at exact byte
   counts (the last document of a rung can be cut; this only removes train bytes). The held-out file is cut at exactly 4,000,000 bytes.
   The tool re-checks that no group and no key is on both sides (0 and 0 in every manifest). Rebuilding from the stores gave the same sha256
   for every file (`--manifest-only` recomputes and the files on disk were compared), and the unit test shows the output does not depend
   on input order.
4. **Check the layout fold_scale relies on.** `fold_scale` trains on the first `--bytes` bytes of a file and scores the last
   `--held-bytes` of the same file. For every slice `verify.sh` checked: each train rung is byte-identical to the first N bytes of
   `combined.bin`, the held-out file is byte-identical to its last H bytes, the largest rung plus H equals the file size (so train bytes
   end before the scored tail starts), and the sha256 of every file equals the manifest's. All six passed.
5. **Near duplicates.** corpusforge's own MinHash (`src/minhash.rs`: word 5-shingles, 14 bands x 8 rows) between each held-out unit and the train
   units that lie inside each rung (a unit cut by the rung boundary counts as inside, the conservative side). Table below.

### Why these two clusters

The card's topic labels are a guess by the dataset author's GPT-4.1-mini pass, so content was measured instead: the 400 lowest-key
documents of shard 0 of every cluster (about 1 MB each, `probe.docs`), the byte-bigram distribution of each cluster, and the
Jensen-Shannon divergence between every pair (`corpusforge slice divergence`). The most different pair is **cluster 3 (Medieval History, Music
History, Art and Culture) and cluster 11 (Programming, WebDesign)**, 0.0401 bits; the next pairs were 11 with 15 (0.0349), 1 with 15 (0.0340),
3 with 18 (0.0316). Cluster 11 had the largest mean divergence to the others (0.0271) and cluster 3 the second (0.0242). Caveats: one probe
of about 1 MB per cluster from one shard; byte bigrams are a crude content measure (they separate code-like text from prose well and say
little about subject matter inside prose); the divergences are all small in absolute terms, because all 20 clusters are English web text.

### Why this code corpus

The Stack (`bigcode/the-stack-smol`, `-dedup`, `-v2-dedup`, `-v2`) is `gated: auto` and was not touched. Ungated re-uploads of Stack data exist
(for example `ammarnasr/the-stack-rust-clean`, `gated:false`, licence field `openrail`; `bigcode/the-stack-smol-xs`, `gated:false`, no licence field), but
they carry data whose source is gated, so using them would be a way round the gate; they were not used. Candidates checked through
`https://huggingface.co/api/datasets`:

| id | gated | licence field | note |
|---|---|---|---|
| `codeparrot/github-code-clean` | false | apache-2.0 | **chosen.** Columns `code, repo_name, path, language, license, size`; 880 parquet shards of about 355 MB; filtered for line length, alphanumeric fraction and auto-generated files |
| `codeparrot/github-code` | false | other | the unfiltered parent; same columns |
| `hasankursun/github-code-2025-language-split` | false | other | a Rust directory exists (676 shards, columns `repo_id, size, file_path, content`), but no per-file licence column and the card says the content belongs to the original authors |
| `nick007x/github-code-2025` | false | none | parent of the previous one |
| `PrometheanStudio/promethean-rust-corpus` | false | other | 100K to 1M rows, small |
| `Tesslate/Rust_Dataset` | false | apache-2.0 | instruction style data, not a code corpus |
| `bigcode/the-stack-smol`, `-dedup`, `-v2-dedup` | **auto** | other | not used |

`codeparrot/github-code-clean` was chosen because it is ungated, has an explicit card licence, carries a per-file `license` column (so the slice
can be limited to permissive licences: mit, apache-2.0, bsd-3-clause, bsd-2-clause, isc, unlicense, cc0-1.0, which became labels 1 to 7), and has the
repository name for a repository-level split. The price: Rust is about 0.3% of its rows (0.2% with a permissive licence), so 73 of the 880 shards (stride 7: index k*7 mod 880) had to be
downloaded and filtered, 9,265,484 rows scanned and 20,574 Rust files kept (files over 500 KB dropped: 8), to get 150 MB. "Apache-2.0" on the card is the
dataset's licence; the files inside keep their own, and a permissive filter does not remove attribution duties if the text were redistributed (it is not).

## Manifest fields (`manifest.json` per slice)

| field | meaning |
|---|---|
| `slice`, `kind`, `tool` | name; `documents` (built from doc stores) or `fixed-split` (a byte file with an existing split) |
| `source` | `dataset` id, `revision` (hub sha), `licence` string as found, `gated` flag, `note` |
| `source_shards` | per parquet shard read: file name, byte size, SHA-256, rows, rows filtered out, exact duplicates dropped, unique documents, documents kept |
| `separator_hex` | the bytes between documents (0a0a) |
| `split` | the unit (document or repository), the ordering rule, the key definition, the group-size cap, the requested held-out size (for `fixed-split`: the byte ranges of train and held-out in the source file) |
| `rungs_requested`, `rungs_built`, `rungs_skipped_*` | what was asked for, what fit, what did not (and the unique train bytes available) |
| `docs` | documents read, exact duplicates dropped, unique documents, units (groups), groups skipped for being too large to hold out, held-out and train units |
| `counts` | for the held-out file and every rung: documents and bytes, and per label (cluster id; licence id for code) documents and bytes |
| `disjoint_check` | train documents whose group / whose key is also in the held-out file (0 and 0 in all slices) |
| `neardup` | the MinHash report below, per rung |
| `files` | exact byte count and SHA-256 of every `train_<N>.bin`, `heldout.bin` and `combined.bin`. (`docs.tsv`, next to the manifest in the document slices, is the per-document index: split, label, key, group, offset, length) |

## Near duplicates between train and held-out (measured, MinHash)

"cand" = held-out units sharing at least one LSH band with a train unit inside the rung; the others are the estimated Jaccard of the best
candidate (fraction of equal signature slots out of 112). Units are documents for ClimbMix and code files for `rust_ghcode`; for `enwik8` and `rust_own`
(no document boundaries) they are newline-ended chunks of at least 8,192 bytes. Positive control: the held-out side replaced by 400 KB of the 1 MB rung
gave 47 of 48 chunks identical-signature (the 48th is the cut tail).

| slice | held units | rung | cand | J>=0.5 | J>=0.8 | J>=0.95 | identical | held bytes in cand units |
|---|---|---|---|---|---|---|---|---|
| enwik8 | 474 chunks | 1M / 8M / 32M / 96M | 0 / 0 / 0 / 0 | 0 | 0 | 0 | 0 | 0 |
| climbmix_pooled | 1,363 docs | 1M / 8M / 32M / 128M | 0 / 0 / 0 / 0 | 0 | 0 | 0 | 0 | 0 |
| climbmix_c3 | 1,274 docs | 1M / 8M / 32M / 128M | 0 / 1 / 1 / 1 | 0 | 0 | 0 | 0 | 783 (from 8M) |
| climbmix_c11 | 1,498 docs | 1M / 8M / 32M / 128M | 0 / 0 / 0 / 4 | 0 / 0 / 0 / 4 | 0 / 0 / 0 / 1 | 0 | 0 | 5,039 at 128M (3,377 in the J>=0.8 doc) |
| rust_ghcode | 462 files (180 repos) | 1M | 2 | 2 | 0 | 0 | 0 | 1,209 |
| | | 8M | 7 | 7 | 2 | 0 | 0 | 80,617 (70,025 at J>=0.8) |
| | | 32M | 14 | 14 | 6 | 4 | 1 | 260,181 (247,115) |
| | | 128M | 40 | 40 | 22 | 9 | 2 | 861,890 (728,891), of 3,999,078 held text bytes |
| rust_own | 375 chunks | 1M / 8M / 32M / 43.7M | 0 / 1 / 1 / 1 | 0 / 1 / 1 / 1 | 0 | 0 | 0 | 8,204 (from 8M) |

So ClimbMix is clean at this resolution (the CLIMB pipeline deduplicated it), enwik8 is clean at 8 KB chunks, and the code slice is not: at the 128 MB
rung 40 of 462 held-out files (about 21.6% of the held-out text bytes) have a train file in a shared LSH band and 22 files (about 18.2% of the bytes) have an
estimated Jaccard of at least 0.8, 9 at least 0.95. These are forks, vendored copies and near-identical files across repositories. They were reported, not removed,
so the code slice's larger rungs are scored partly on text that has a near copy in train.

## CountLM results (measured)

One `fold_scale` run per row: `--data <slice>/combined.bin --bytes <rung> --order <k> --held-bytes <H> --path stream`; held-out scoring is on the last H
bytes of the file. bits/byte is the held-out cross-entropy in bits per byte; train s = parallel fold seconds, freeze s = freeze seconds (as reported in the
`PTYK_METRICS` line; held-out scoring time, 7 to 50 s per run, is not in either); peak RSS = `VmHWM` at the end of the process; table = frozen table bytes;
conflicts = `link_conflicts` (context-hash collisions the model counted, reported not resolved); load = 1-minute load average before -> after. Each run is
one seed (the counting is deterministic; there is no seed to vary), so no spread is shown. The order-6 train + freeze values are the `est_seconds` in the job files.

| slice | rung (train bytes) | order | bits/byte | train s | freeze s | peak RSS MB | table MB | conflicts | load |
|---|---|---|---|---|---|---|---|---|---|
| enwik8 | 1000000 | 4 | 2.5315 | 0.1 | 0.1 | 78 | 5 | 0 | 4.33 -> 3.82 |
| enwik8 | 1000000 | 6 | 2.4364 | 0.3 | 0.3 | 139 | 17 | 0 | 3.82 -> 3.19 |
| enwik8 | 1000000 | 8 | 2.4416 | 0.4 | 0.8 | 214 | 40 | 3 | 3.19 -> 2.62 |
| enwik8 | 8000000 | 4 | 2.3003 | 0.9 | 0.4 | 153 | 15 | 0 | 2.62 -> 2.16 |
| enwik8 | 8000000 | 6 | 2.1293 | 2.7 | 1.6 | 466 | 74 | 6 | 2.16 -> 1.76 |
| enwik8 | 8000000 | 8 | 2.1134 | 4.7 | 5.1 | 685 | 200 | 71 | 1.76 -> 1.48 |
| enwik8 | 32000000 | 4 | 2.1627 | 4.3 | 0.9 | 220 | 33 | 0 | 1.48 -> 1.49 |
| enwik8 | 32000000 | 6 | 1.9248 | 13.5 | 5.5 | 829 | 182 | 174 | 1.49 -> 1.62 |
| enwik8 | 32000000 | 8 | 1.8851 | 34.1 | 18.1 | 2029 | 542 | 976 | 1.62 -> 1.56 |
| enwik8 | 96000000 | 4 | 2.1101 | 14.5 | 2.0 | 404 | 59 | 0 | 1.56 -> 1.47 |
| enwik8 | 96000000 | 6 | 1.8332 | 43.5 | 11.8 | 1386 | 364 | 1456 | 1.47 -> 1.81 |
| enwik8 | 96000000 | 8 | 1.7634 | 136.0 | 57.2 | 3995 | 1159 | 6759 | 1.81 -> 1.49 |
| climbmix_pooled | 1000000 | 4 | 2.3100 | 0.2 | 0.0 | 78 | 3 | 0 | 1.30 -> 1.25 |
| climbmix_pooled | 1000000 | 6 | 2.2203 | 0.3 | 0.2 | 120 | 14 | 0 | 1.25 -> 1.18 |
| climbmix_pooled | 1000000 | 8 | 2.2438 | 0.4 | 0.7 | 213 | 36 | 2 | 1.18 -> 1.12 |
| climbmix_pooled | 8000000 | 4 | 2.1576 | 1.0 | 0.3 | 125 | 10 | 0 | 1.12 -> 1.09 |
| climbmix_pooled | 8000000 | 6 | 1.9882 | 2.2 | 1.2 | 285 | 55 | 18 | 1.09 -> 1.06 |
| climbmix_pooled | 8000000 | 8 | 1.9827 | 4.1 | 3.9 | 636 | 165 | 116 | 1.06 -> 1.24 |
| climbmix_pooled | 32000000 | 4 | 2.1122 | 3.9 | 0.5 | 196 | 22 | 0 | 1.24 -> 1.33 |
| climbmix_pooled | 32000000 | 6 | 1.8974 | 13.0 | 4.0 | 756 | 132 | 350 | 1.33 -> 1.29 |
| climbmix_pooled | 32000000 | 8 | 1.8593 | 24.4 | 11.7 | 1318 | 430 | 1550 | 1.29 -> 1.52 |
| climbmix_pooled | 128000000 | 4 | 2.0864 | 16.5 | 1.3 | 349 | 46 | 0 | 1.52 -> 1.87 |
| climbmix_pooled | 128000000 | 6 | 1.8395 | 61.5 | 9.5 | 1422 | 310 | 3717 | 1.87 -> 1.89 |
| climbmix_pooled | 128000000 | 8 | 1.7691 | 139.9 | 51.8 | 3940 | 1089 | 13602 | 1.89 -> 1.42 |
| climbmix_c3 | 1000000 | 4 | 2.3634 | 0.2 | 0.1 | 78 | 4 | 0 | 1.14 -> 1.27 |
| climbmix_c3 | 1000000 | 6 | 2.2602 | 0.4 | 0.3 | 135 | 16 | 0 | 1.27 -> 1.43 |
| climbmix_c3 | 1000000 | 8 | 2.2802 | 0.6 | 0.7 | 202 | 40 | 0 | 1.43 -> 1.63 |
| climbmix_c3 | 8000000 | 4 | 2.1987 | 1.2 | 0.2 | 127 | 11 | 0 | 1.63 -> 1.79 |
| climbmix_c3 | 8000000 | 6 | 2.0078 | 3.0 | 1.4 | 431 | 61 | 52 | 1.79 -> 1.92 |
| climbmix_c3 | 8000000 | 8 | 2.0000 | 6.2 | 5.0 | 624 | 178 | 190 | 1.92 -> 2.09 |
| climbmix_c3 | 32000000 | 4 | 2.1482 | 5.1 | 0.5 | 217 | 23 | 0 | 2.09 -> 2.23 |
| climbmix_c3 | 32000000 | 6 | 1.9081 | 13.4 | 3.5 | 767 | 143 | 321 | 2.23 -> 2.41 |
| climbmix_c3 | 32000000 | 8 | 1.8684 | 30.1 | 13.1 | 1558 | 464 | 1372 | 2.41 -> 2.77 |
| climbmix_c3 | 128000000 | 4 | 2.1195 | 21.5 | 1.2 | 354 | 46 | 0 | 2.77 -> 2.78 |
| climbmix_c3 | 128000000 | 6 | 1.8431 | 71.7 | 10.1 | 1392 | 332 | 5071 | 2.78 -> 2.72 |
| climbmix_c3 | 128000000 | 8 | 1.7712 | 212.0 | 54.8 | 4054 | 1182 | 13355 | 2.72 -> 2.50 |
| climbmix_c11 | 1000000 | 4 | 2.2494 | 0.2 | 0.1 | 78 | 4 | 0 | 2.50 -> 2.42 |
| climbmix_c11 | 1000000 | 6 | 2.1686 | 0.4 | 0.3 | 121 | 15 | 0 | 2.42 -> 2.30 |
| climbmix_c11 | 1000000 | 8 | 2.1857 | 0.7 | 0.6 | 212 | 36 | 0 | 2.30 -> 2.20 |
| climbmix_c11 | 8000000 | 4 | 2.1031 | 1.2 | 0.2 | 152 | 13 | 0 | 2.20 -> 2.33 |
| climbmix_c11 | 8000000 | 6 | 1.9540 | 3.0 | 1.4 | 441 | 60 | 2 | 2.33 -> 2.36 |
| climbmix_c11 | 8000000 | 8 | 1.9392 | 5.7 | 4.0 | 617 | 164 | 277 | 2.36 -> 2.29 |
| climbmix_c11 | 32000000 | 4 | 2.0517 | 5.1 | 0.8 | 228 | 31 | 0 | 2.29 -> 2.17 |
| climbmix_c11 | 32000000 | 6 | 1.8658 | 16.3 | 3.6 | 672 | 154 | 62 | 2.17 -> 2.27 |
| climbmix_c11 | 32000000 | 8 | 1.8224 | 33.0 | 12.8 | 1339 | 444 | 1808 | 2.27 -> 2.43 |
| climbmix_c11 | 128000000 | 4 | 2.0190 | 25.6 | 2.2 | 476 | 72 | 0 | 2.43 -> 2.66 |
| climbmix_c11 | 128000000 | 6 | 1.8067 | 80.4 | 13.4 | 1645 | 400 | 1628 | 2.66 -> 2.78 |
| climbmix_c11 | 128000000 | 8 | 1.7375 | 215.0 | 57.2 | 4054 | 1209 | 12127 | 2.78 -> 1.38 |
| rust_ghcode | 1000000 | 4 | 2.5146 | 0.2 | 0.1 | 77 | 3 | 0 | 1.38 -> 1.32 |
| rust_ghcode | 1000000 | 6 | 2.4724 | 0.3 | 0.2 | 96 | 11 | 0 | 1.32 -> 1.25 |
| rust_ghcode | 1000000 | 8 | 2.4783 | 0.4 | 0.4 | 151 | 23 | 0 | 1.25 -> 1.18 |
| rust_ghcode | 8000000 | 4 | 2.0291 | 1.0 | 0.2 | 131 | 12 | 0 | 1.18 -> 1.14 |
| rust_ghcode | 8000000 | 6 | 1.9080 | 2.3 | 1.0 | 284 | 51 | 0 | 1.14 -> 1.09 |
| rust_ghcode | 8000000 | 8 | 1.8855 | 3.1 | 2.5 | 519 | 123 | 41 | 1.09 -> 1.05 |
| rust_ghcode | 32000000 | 4 | 1.8857 | 4.2 | 0.6 | 224 | 26 | 0 | 1.05 -> 1.03 |
| rust_ghcode | 32000000 | 6 | 1.7037 | 10.2 | 3.1 | 754 | 127 | 374 | 1.03 -> 1.17 |
| rust_ghcode | 32000000 | 8 | 1.6416 | 18.0 | 9.8 | 1299 | 334 | 761 | 1.17 -> 1.49 |
| rust_ghcode | 128000000 | 4 | 1.7945 | 18.2 | 1.5 | 384 | 52 | 0 | 1.49 -> 1.74 |
| rust_ghcode | 128000000 | 6 | 1.5538 | 50.1 | 8.0 | 1569 | 290 | 7388 | 1.74 -> 1.80 |
| rust_ghcode | 128000000 | 8 | 1.4417 | 115.0 | 29.8 | 2502 | 832 | 12388 | 1.80 -> 1.84 |
| rust_own | 1000000 | 4 | 2.5581 | 0.2 | 0.1 | 77 | 4 | 0 | 1.84 -> 1.71 |
| rust_own | 1000000 | 6 | 2.5317 | 0.3 | 0.3 | 108 | 15 | 0 | 1.71 -> 1.60 |
| rust_own | 1000000 | 8 | 2.5205 | 0.4 | 0.8 | 174 | 33 | 1 | 1.60 -> 1.46 |
| rust_own | 8000000 | 4 | 2.0560 | 1.0 | 0.3 | 151 | 13 | 0 | 1.46 -> 1.56 |
| rust_own | 8000000 | 6 | 1.9881 | 2.4 | 1.5 | 319 | 56 | 81 | 1.56 -> 1.40 |
| rust_own | 8000000 | 8 | 1.9810 | 3.7 | 3.2 | 689 | 138 | 118 | 1.40 -> 1.44 |
| rust_own | 32000000 | 4 | 1.9754 | 3.7 | 0.7 | 236 | 27 | 0 | 1.44 -> 1.50 |
| rust_own | 32000000 | 6 | 1.8935 | 10.7 | 3.5 | 872 | 138 | 399 | 1.50 -> 1.63 |
| rust_own | 32000000 | 8 | 1.8712 | 18.3 | 12.0 | 1290 | 376 | 807 | 1.63 -> 1.73 |
| rust_own | 43665484 | 4 | 1.9757 | 5.3 | 0.7 | 227 | 29 | 0 | 1.73 -> 1.71 |
| rust_own | 43665484 | 6 | 1.9090 | 14.9 | 3.9 | 899 | 154 | 588 | 1.71 -> 1.87 |
| rust_own | 43665484 | 8 | 1.9219 | 27.9 | 11.1 | 1382 | 425 | 1250 | 1.87 -> 1.95 |

Reading it, with only what the table shows:

* At the largest rung and order 8: enwik8 (96 MB) 1.7634, climbmix_pooled 1.7691, climbmix_c3 1.7712, climbmix_c11 1.7375, rust_ghcode 1.4417,
  rust_own (43.7 MB) 1.9219. At order 6: 1.8332, 1.8395, 1.8431, 1.8067, 1.5538, 1.9090. These are different texts, so the levels are not a
  difficulty ranking, only the CountLM side of the ladder.
* Every slice improves with every rung at all three orders, with one exception: the `rust_own` full rung (43,665,484 bytes) is no better than its 32 MB rung (order 4: 1.9757 against 1.9754; order 6: 1.9090 against 1.8935; order 8: 1.9219 against 1.8712). The train stream is in alphabetical repository order and its last 11.7 MB come from the alphabetically last repositories (file boundaries are not recorded, so exactly which files is not known); the repo-ordered prefix is the likely cause, not noise, but no run isolates it. From 1 MB to the largest rung, order 6 falls
  from 2.4364 to 1.8332 (enwik8), 2.2203 to 1.8395 (pooled), 2.2602 to 1.8431 (c3), 2.1686 to 1.8067 (c11), 2.4724 to 1.5538 (rust_ghcode), 2.5317 to 1.9090 (rust_own).
* Order 8 is worse than order 6 at 1 MB in five slices (the exception is rust_own: 2.5205 against 2.5317) and better from 8 MB up in five slices; in rust_own it is better at 8 MB and 32 MB and worse at 43.7 MB (1.9219
  against 1.9090). Memory grows with order and data: order 8 at 128 MB peaks at 3.9 to 4.1 GB RSS (2.5 GB for the code slice), order 6 at 1.4 to 1.6 GB.
* The `rust_ghcode` scores at the 8, 32 and 128 MB rungs may be helped by the near-copies counted above; how much was not measured.
* The 1 MB and 8 MB rungs of `rust_own` are the first files in alphabetical repository order (bedrock, then biota, ...): the train stream is in repository order and the file boundaries are not recoverable, so they are
  not mixed samples of the train repos.

## What leaks, or could leak

* **Exact:** nothing between train and held-out in the document slices (checked by key and by group, 0 and 0, and by the byte layout check above). Exact copies are collapsed
  before the split (one copy survives, in whichever group sorts first), so a held-out document never has an exact twin in train.
  Not checked for `enwik8` and `rust_own`: no document boundaries, so no exact-duplicate pass; only the chunk-level MinHash above, which found nothing identical for
  `enwik8` and one chunk at Jaccard of at least 0.5 (but under 0.8) for `rust_own`.
* **Near copies:** measured above and not removed: none to speak of in ClimbMix and enwik8, substantial in the code slice. MinHash with 14 bands of 8 rows finds a pair with
  Jaccard `s` with probability `1 - (1 - s^8)^14` (about 0.05 at s=0.5, 0.56 at s=0.7, 0.93 at s=0.8, 0.9996 at s=0.9), so pairs below about 0.6 are mostly invisible to it: short shared boilerplate and
  license headers in code, shared phrasing in web text, are not counted. A held-out unit with several train units each sharing a part is seen only through its best candidate.
* **Same source, different documents:** ClimbMix documents come from the same crawl; train and held-out share domains, authors, templates and topics. That is the point of a
  document-level split but it is not a "new domain" test. The pooled slice and the cluster slices were drawn from the same shards, so their held-out files can share
  documents with other slices' train files (not an issue inside a slice, but do not train on one slice and score on another's held-out file).
* **Repository level is not author level** for the code: the same author's repos, forks and vendored crates land on both sides. For `rust_own` the held-out repos (webtrainer, verdict) are written by the
  same people and agents, in the same style, as the train repos, and copy shared helper code; one chunk shares an LSH band.
* **Truncation:** the last document of a rung, and of the held-out file, is cut at the byte count. The cut tail of a held-out document is dropped from both sides.
* **Selection:** pooled and cluster documents are the lowest-hash documents of one shard each (a uniform sample of that shard, not of the whole cluster); clusters other than 3 and 11 were chosen by
  a 1 MB probe. The code shards are 73 of 880 at a fixed stride; Rust files from the largest repositories are over-represented in bytes relative to repository counts.
* **The score:** `fold_scale` scores the held-out bytes as one stream with the model frozen; the train bytes never include any of them (layout check). The pooled held-out file mixes clusters at
  the card's proportions, so its score is dominated by clusters 12, 6 and 7.

## Not run

* No transformer or any gradient arm on these slices (another agent's work); no CountLM-versus-transformer comparison, so no claim about "advantage" is made, only the CountLM curves.
* No 128 MB rung for `enwik8` (96 MB is the most that exists) or `rust_own` (43.7 MB); orders other than 4, 6, 8; `--check-merge`; other `--path` values; other seeds (there is no seed for counting).
* Only two clusters beyond the pooled slice; the cluster pair was chosen by byte-bigram divergence of 1 MB probes, not by a downstream score. Clusters 6, 7 and 12 (the large ones) have no slice of their own.
* No second shard of any cluster, no check that the result is stable across shards or across sampled lowest-hash subsets.
* No re-score of `rust_ghcode` with the near-copy held-out files removed, so the size of that leak's effect is unmeasured; no removal of near duplicates anywhere.
* The `corpusforge` crate as a whole was not built (its webfold dependency fails here); `slice` was built and tested through a standalone driver that includes `slice.rs` and `minhash.rs`.
* The Stack (gated) was not accessed, and neither were its ungated re-uploads.
* Peak RSS and seconds were measured once per row on a shared box (load column); no repeat runs.

## Reproduce

The commands that were run, verbatim (paths are this session's scratchpad). Stores were made one parquet shard at a time:

```sh
# pooled, per cluster c (1..20), N=56000, take = round(N * docs_c / 553315056), docs_c from the dataset card:
corpusforge slice extract --parquet cluster_id=C__train-00000-of-NNNNN.parquet --out stores/pool.docs --probe-out stores/probe.docs \
    --probe-docs 400 --take TAKE --label C --max-doc-bytes 1000000
# single clusters (3 and 11):
corpusforge slice extract --parquet cluster_id=C__train-00000-of-NNNNN.parquet --out stores/cC.docs --take-bytes 150000000 --label C --max-doc-bytes 1000000
# code, shards train-%05d-of-00880 for index = (k*7) mod 880, k = 0..72:
corpusforge slice extract --parquet gcc__SHARD.parquet --out stores/rust.docs --text-col code --group-col repo_name --filter-col license \
    --filter-in mit,apache-2.0,bsd-3-clause,bsd-2-clause,isc,unlicense,cc0-1.0 --label-from-filter --and-col language --and-eq Rust --max-doc-bytes 500000
```

Slices (`build_all.sh`; `--manifest-only` recomputes the manifests and hashes without rewriting the data files):

```sh
MO=            # or --manifest-only
R=1000000,8000000,32000000,128000000
REV=15905979e830dc1a9dc91ce2587a9c2b8fa62424
LIC="gvlassis/ClimbMix card has no licence field or licence text; upstream nvidia/Nemotron-ClimbMix (nvidia/ClimbMix redirects to it) declares cc-by-nc-4.0 (CC BY-NC 4.0, non-commercial); Common Crawl-derived text, so per-page copyright is not cleared by that string"
corpusforge slice fixed --data data/enwik8 --held-bytes 4000000 --rungs 1000000,8000000,32000000,96000000 --out-dir ladder/enwik8 --name enwik8 $MO --source-id "enwik8 (Matt Mahoney, mattmahoney.net/dc/enwik8.zip; first 10^8 bytes of the enwik Wikipedia dump)" --source-rev "sha256 2b49720ec4d78c3c9fabaee6e4179a5e997302b3a70029f30f2d582218c024a8" --licence "Wikipedia text, CC BY-SA 3.0 / GFDL (per Wikipedia terms)" --unit "byte offset (existing split: train = first N bytes of the file, held-out = last 4,000,000)" --note "existing split kept; not deduplicated; XML markup included"
corpusforge slice fixed --data data/rust_split.txt --train-end 43665484 --rungs 1000000,8000000,32000000,43665484 --out-dir ladder/rust_own --name rust_own $MO --source-id "own repos Rust source: bedrock, biota, corpusforge, fold, galvanize, hashtrinity, memoryfold, modelfold, peregrine-ng, research, transcode (train); webtrainer + verdict (held-out)" --source-rev "snapshot of data/rust_split.txt (sha256 14a89f399a36c8b860d87d518559021300e12bc57c7a0ab24409f237df4e3c6d), built 2026-10-25 from the working trees of the repos at that time; files have changed since" --licence "own repositories; per-repo licence files govern, not restated here" --unit "repository (train repos vs webtrainer + verdict paths); files concatenated without a delimiter, file boundaries not recorded" --note "existing repo-level split kept (train = first 43,665,484 bytes, held-out = last 3,080,333 bytes); not deduplicated; prefix rungs follow repo order (bedrock first, then biota, ...), so the 1 MB and 8 MB rungs hold only the first repos"
for spec in "climbmix_pooled:pool.docs:pooled sample of all 20 clusters, shard 0 of each, cluster mix proportional to the card's document counts (56000 docs total, lowest content keys per cluster); label = cluster_id" "climbmix_c3:c3.docs:cluster_id=3 (Medieval History, Music History, Art and Culture per the card), shard 0, lowest-key docs to 150 MB" "climbmix_c11:c11.docs:cluster_id=11 (Programming, WebDesign per the card), shard 0, lowest-key docs to 150 MB"; do
  n=${spec%%:*}; r=${spec#*:}; st=${r%%:*}; note=${r#*:}
  corpusforge slice build --store stores/$st --out-dir ladder/$n --name $n $MO --held-bytes 4000000 --rungs $R --neardup --unit document --source-id "gvlassis/ClimbMix" --source-rev "$REV" --licence "$LIC" --note "$note; upstream paper arXiv 2504.13161 (CLIMB)" > ladder/$n.build.log
done
corpusforge slice build --store stores/rust.docs --out-dir ladder/rust_ghcode --name rust_ghcode $MO --held-bytes 4000000 --rungs $R --neardup --unit repository --source-id "codeparrot/github-code-clean (language=Rust, per-file licence in mit/apache-2.0/bsd-3-clause/bsd-2-clause/isc/unlicense/cc0-1.0)" --source-rev c48d40f9e70f0196f8236901ee35807f7d6c44c0 --licence "dataset card: apache-2.0; each file carries its own licence (column license); only permissive ones kept; labels 1..7 = mit, apache-2.0, bsd-3-clause, bsd-2-clause, isc, unlicense, cc0-1.0" --note "ungated (gated:false) GitHub code; 73 of the 880 parquet shards visited at stride 7 (shard index k*7 mod 880, k=0..72); Rust files only, files over 500 KB dropped; split at repository level (repo_name); not the Stack (bigcode/the-stack* is gated)"
```

Layout check (`verify.sh SLICE`) and the CountLM batch (`batch.sh`, one `flock measure.lock` per slice):

```sh
# verify.sh SLICE: the train rungs are byte-prefixes of combined.bin, and the held-out file is its exact tail
D=ladder/$1
H=$(stat -c %s $D/heldout.bin); T=$(stat -c %s $D/combined.bin)
ok=1
tail -c $H $D/combined.bin | cmp -s - $D/heldout.bin || { echo "FAIL tail != heldout"; ok=0; }
for f in $D/train_*.bin; do n=$(stat -c %s $f); head -c $n $D/combined.bin | cmp -s - $f || { echo "FAIL prefix $f"; ok=0; }; done
# the train bytes of the largest rung end before the held-out region starts
big=$(ls $D/train_*.bin | sed 's/.*train_//; s/.bin//' | sort -n | tail -1)
[ $((big + H)) -eq $T ] || { echo "FAIL size: $big + $H != $T"; ok=0; }
# manifest hashes
for f in $D/*.bin; do b=$(basename $f); s=$(sha256sum $f | cut -c1-64); grep -q "\"$b\":{\"bytes\":$(stat -c %s $f),\"sha256\":\"$s\"}" $D/manifest.json || { echo "FAIL manifest hash $b"; ok=0; }; done
[ $ok = 1 ] && echo "OK $1 (largest rung $big + held $H = combined $T)"
# ---
# runs under measure.lock: every rung x order of one slice (env: BIN D SL H RUNG_LIST)
for f in $RUNG_LIST; do
  for o in 4 6 8; do
    echo "## slice=$SL rung=$f order=$o held=$H"
    echo "loadavg_before $(cut -d' ' -f1-3 /proc/loadavg)"
    "$BIN" --data "$D/combined.bin" --bytes "$f" --order "$o" --held-bytes "$H" --path stream
    echo "exit $?"
    echo "loadavg_after $(cut -d' ' -f1-3 /proc/loadavg)"
  done
done
```
