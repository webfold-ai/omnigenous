# Native Bonsai 2.5-27B (PrismML GGUF) on peregrine — state, controls, measured rows

Orca item 523 (owner correction e13665). The checkpoint is the official
`Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf` (7,492,338,944 B, sha256
`ededc9fc0a8a6a8dd30914d107b2d2ce7674d789f1d05a1a481f240609aa6c23`), verified before every load.
`PTQ1_0` has no loader in this crate and is not relabelled. Heavy work runs one job at a time
under `scripts/item523-lease.sh`; every host path comes from the environment.

## What this slice changes

| piece | where | what |
|---|---|---|
| the PQ2_0 reader | `src/serve/gguf.rs` (`pq2_0_codes`) | the code order is FIXED: weight `4m + l` takes bits `2l..2l+2` of byte `m` (`Q2_0`'s order). It had been read in upstream `TQ2_0`'s plane order (`l*32 + m`), a bijection of the truth that no reader statistic can see. |
| the PrismML fold, un-applied at load | `src/serve/model/hadamard.rs`, hook in `load_model_qwen35_gguf` | `prism.hadamard.*` is read off the GGUF and every folded tensor is un-rotated right after its dequant, before the carrier packs: `w = s ⊙ (H·w')` per 1024-block (signs AFTER the transform), the grouped-GDN `ssm_out` un-folded in its stored order and scattered to the tiled order the forward reads, the embedding inverse after the lookup by the same law. An unrotated GGUF takes the byte-identical path. The manifest is validated the way the fork validates it — version 1 with an untied head, foldable tensor names only, no duplicate name or sign width, every width a multiple of the block — and anything else, including the tied head of version 2, is refused by name (this loader serves `output.weight` only). |
| the bench | `examples/bonsai25_bench.rs` | one load serves every row: load accounting per role, the teacher-forced control (`--nll`), the scored prompts twice each (determinism), the ~256 / ~2K post-template rows with first-token and decode timed separately, `--parity` for the reference control. |
| the control | `examples/pq2_perm.rs` | recovers a block's code order from ground truth by voting each position across blocks against a reference-dequantized copy of the same file. |
| runners | `scripts/item523-bonsai-{build,bench,parity,refnll,refspeed}.sh` | build + tests; the leased bench with the pin check and the fit decision; the reference text parity, perplexity and speed rows. The requant runner (`item523-bonsai-requant.sh`, which re-expressed PQ2_0 as Q8_0 with the reference quantizer) existed for the single A/B of step 2 below and is retired by owner order e14423. |

## How the defect was found and settled

1. With the un-fold in place the native path still emitted word salad: teacher-forced on prose it
   scored **20.09 bits/token (PPL 1.1M)** — worse than a uniform model — at the q4 carrier (the q2
   carrier's 2-bit affine requantization is lossy on its own account, but q4 showed the load was
   broken, not the carrier).
2. **A/B against the reference runtime's own dequantization.** `llama-quantize --allow-requantize
   … Q8_0` (the PrismML reference binary) re-expressed the same weights in a type the reader reads
   without dispute. On that file the same un-fold and forward scored **3.07 bits/token (PPL 8.41)**
   and answered `{"answer": 42}`: the un-fold, the `qwen35` forward and the carrier were right; the
   PQ2_0 reader was the one step no forward pass had settled.
3. **The vote.** `pq2_perm` compares the reader's decode of a block with the reference's values,
   position by position, over 20,000 / 19,968 / 20,000 blocks of three tensors (`ffn_gate`, `ssm_out`,
   `token_embd`): one bijection at every one of the 128 positions, `4m + l`, the same in all three.
   apeiron's own `dequant_pq2_0_row` reads the same order; the plane order belongs to `TQ2_0`'s
   256-weight, scale-last block. After the fix the vote is the identity at agreement 1.0000.
4. **The un-fold against the contract.** Upstream llama.cpp's graph applies `D` then `H` to the
   input of a folded matmul (`W_f = W·D·H`, so `W·x = W_f·(H·(D·x)))`), permutes the GDN value heads
   from tiled `[hd, nk, rep]` to grouped `[hd, rep, nk]` under `gdn_v_grouped`
   (`hd = n_in/n_v = 128`, `nk = 16`, `rep = 3`), and restores the latent embedding after the lookup.
   The laws in `hadamard.rs` pin the butterfly to the dense Sylvester matrix, its involution,
   `unfold ∘ fold = id`, the grouped un-fold as the adjoint of the fold and Parseval.

## Controls on the official file (q4 carrier, native)

- **Teacher-forced**: 954-token prose, native **2.657 bits/token (PPL 6.31)** at full context;
  the reference runtime's perplexity on the same text at ctx 384: **PPL 7.27**. The two were taken
  at different contexts (full causal context against 384-token windows), so they are two readings
  on one text, not a like-for-like comparison; the like-for-like control is the text parity below.
- **Text parity** with the reference runtime (its non-server completion tool, greedy, a fresh
  process per prompt, the same GGUF): the greedy continuations are **identical on all five
  prompts** — arithmetic `{"answer": 42}` (8 ids), format `{"answer": "CBA"}` (13), coding (28),
  the ~256 fixture (12), the ~2K fixture (12).
- **Determinism**: every scored prompt generated the same ids twice.

## Measured rows — native, CPU, q4 carrier (8 threads, nice 5)

Greedy, one slot, thinking off, a fresh state per request, no prompt reuse, MTP OFF (the draft
block is skipped by the loader; speculation is not wired natively). One load per bench.

| | value |
|---|---|
| load | 105.4 s / 106.3 s (two benches); the q2 carrier's packer makes a load 851.5 s |
| RSS after load / HWM | 21,017 MiB / 30,669 MiB (CPU face 20,880 MiB) |
| scored (post-template tokens) | arithmetic 32 → `{"answer": 42}` exact, 8 out, EOS; format 29 → `{"answer": "CBA"}` exact, 13 out, EOS; coding 53 → the correct `add(a, b)` in a `json` fence, 28 out, EOS (strict by the fence rule only) |
| TTFT on the scored prompts | 16.6–18.6 s (arithmetic, format), 30.2–30.5 s (coding) — prefill 1.7–1.8 tok/s |
| ~256 (264 post-template tokens), 3 repeats | decode **1.8 / 1.8 / 1.9 tok/s**, decode step median 600 / 623 / 595 ms; TTFT 154.5 / 155.1 / 155.0 s; 12 out (EOS); wall 161 s |
| ~2K (2,062 post-template tokens), 1 repeat | decode **1.3 tok/s**, step median 887 ms; TTFT 1,469 s; 12 out (EOS); wall 1,479 s |
| limiter | host memory bandwidth: the 20.9 GiB CPU face is read once per token (≈ 0.6 s/step at ~35–42 GB/s), prefill included |

Below the owner's 20–40 decode tok/s band by an order of magnitude; stated as measured.

## Reference rows (labelled — the PrismML llama.cpp reference, not native, not a denominator)

Runtime build `0.7.0-dev (build 12368, commit cefef7c9d)`, `llama-completion -no-cnv`, greedy,
the same post-template prompts, a fresh process per request, ctx 2560, layers chosen by the
runtime's own fit: **57–58 of 65 repeating layers on the GPU** (device target 6,675–6,702 MiB;
sampler peak 6,875 MiB used, min free 965 MiB, max 59 °C), the rest on the CPU; the GPU otherwise
idle.

| | prefill | decode | out |
|---|---|---|---|
| MTP OFF, ~256 (264 tokens) | 385.5 / 396.4 tok/s | 13.0 / 16.6 tok/s (76.7 / 60.1 ms per token) | 11 + EOS |
| MTP OFF, ~2K (2,062 tokens) | 438.7 / 452.2 tok/s | 15.3 / 12.0 tok/s (65.3 / 83.3 ms per token) | 11 + EOS |
| MTP ON | no row: this build's non-server tool rejects `--spec-type`, and its server — the only path that carries the MTP draft — exits about four seconds after start with status 143 (SIGTERM) on this benchmark host, on CPU or GPU, in or out of the item lease; the cause was not established and is not worked around | | |

## Fit: why the native device chain cannot serve this model on an 8 GiB card

`bonsai25_bench --info` under `SERVEFOLD_GPU_FACE=1` builds the device face and counts it (no
context): at the q4 carrier with the default keep set the device face is **16,029.7 MiB**
(`ffn.gateup` 6,800, `ffn.down` 3,400, `dn.qkv` 1,500, `dn.z` 900, `dn.out` 900, `attn.qkv`
700, `attn.o` 300, `embed` 757.8, `lm` 757.8) against **7,839 MiB free** — `FIT-REFUSED`, nothing
launched (that load: 240.8 s, RSS 43.5 GiB, HWM 53.1 GiB). The device decode uploads the whole
face or none of it and reads only the q8/q4/q2 charts of the un-folded weights, each larger than
the next; the smallest of them, q2, held a CPU face of 11,794 MiB for the trunk alone on the load
above (measured), and its device face is 0.375 bytes per weight by the chart's own layout —
about 8.5 GiB for the trunk before the head (arithmetic, not a measurement). No carrier of the
UN-FOLDED weights fits.

The fitting path is the ternary weights **as stored** — 2.125 bpw in the file; about 7.4 GB
(6.9 GiB) for the trunk, head and embedding once laid out for the gemv with one scale word per 128
weights (arithmetic) — behind a device-side Hadamard activation transform (an FWHT-1024 with the sign
vector, the GDN grouped permutation, the embedding inverse) and a gemv that reads the PQ2_0 block
directly (modelfold already carries a superblock ternary gemv and its activation quantizer of the
same family). That is new kernel and chain work, not a dispatch: it is the owner's scope decision
and is not in this change.

## Receipts

Under `$ITEM523_WORK/bonsai-native/` and, when `ITEM523_DURABLE` names one, its `bonsai-native/`:
the bench JSONL rows, the samplers, the parity files, the vote, the reference perplexity and
speed rows, the job records of the lease. The host's name, addresses and private paths are not
recorded here.
