# The dial-zero bisect: the first bad commit is `9fca0698` (Orca item 709)

The oracle: the dial-zero arm's greedy continuation of the five scored prompts and the 264-token
prompt, against the continuations the branch recorded (`3090ti/rows-chunk-20261220T054433Z.jsonl`).
Every comparison is like-for-like on one split, split=ededc9fc0a8a, the artifact
`Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf` sha256 beginning `ededc9fc0a8a` [real ededc9fc0a8a]. The
device: the owner desktop's RTX 3090 Ti, one hold per pass under the shared lease, never forced.

## The first bad commit

**`9fca0698`** - "feat(peregrine): the GDN tail's host carrier dial and the item 748 quality row"
(the chain, `yokoszn/item709-coopmat`). Its parent **`638b60ee` is GREEN** with the same override.

**File:line**: `serving/peregrine/src/serve/model/bonsai/gpu.rs`, the row-batched tail block of
`prefill_prompt` (in `9fca0698`'s tree around lines 2859-2895; at the branch head
`2f9e3566` the same block).

**The mechanism.** At the parent the tail submits ONE dispatch list:
`[conv_rows, l2q_rows, l2k_rows, gk_rows, rule_rows, gn_rows]`. `9fca0698` splits the list to make
room for its host carrier and moves the gated-norm dispatch INSIDE `if gdn_dial != 0`:

```rust
if self.chunk.gdn_dial == 0 { l.push(rule_rows); }
*par ^= 1;
run_dd(&self.gpu, &l);
if self.chunk.gdn_dial != 0 {
    ... gdn_host_tail ...
    run_dd(&self.gpu, &[gn_rows]);
}
```

So at dial 0 - the default, the device per-token rule - `deltanet_gate_norm_rows` never runs after
`deltanet_rule_rows`: the readout is ungated and the continuation collapses to one repeated token
(`6844`, "BABABABA..."). The per-token path routes through
`nous::gpu::nn::deltanet_rule_rows`, fed by `deltanet_conv_silu_rows`, `deltanet_l2_heads_rows` and
`deltanet_gk_rows`, with `deltanet_gate_norm_rows` the missing stage.

## The steps

| step | the override | the oracle |
|---|---|---|
| the old override (main 16c65413 + item 720 79934414 + item 723 ab69de5d), the old chain | GREEN |
| main `dff97093` (suspect 1) | GREEN |
| main `b02aecfa` | GREEN |
| main `b72d952f` | GREEN |
| main `2e0ad197` | GREEN |
| chain `638b60ee` + the 9bb057b1 override (9fca0698's parent) | GREEN |
| chain `9fca0698` + the same override | **RED** |
| chain `2fb6e46d` + the same override | **RED** |

`cb4df1e6` (suspect 2) was not built on its own: the chain needs item 720's rows kernels, merged
after it. It is exonerated transitively - `dff97093` contains it and is GREEN, and no commit between
them reverts a regression - and the bisect's answer (`9fca0698`) is in the chain, not in apeiron.

## The count

**Eight builds** decided it (five apeiron overrides on the old chain binary, three chain commits on
the fixed override), plus two failed attempts (the chain at `638b60ee` against the b72d952f
override, which does not carry the item 748 host functions, and the box's contended holds).

## The receipts

Under `bench/results/item709/receipts/bisect-dial0/`: `main-old-override.jsonl` (the GREEN
reference), `main-{dff97093,b02aecfa,b72d952f,2e0ad197}.jsonl` (GREEN), `chain-638b60ee.jsonl`
(GREEN), `chain-9fca0698.jsonl` and `chain-2fb6e46d.jsonl` (RED). Each file is one
`bonsai25_device --bench --repeat 1 --chunk 32 --ctx 256 --n 32` run at its step, and the pin
`the_dial_zero_continuation_is_the_recorded_one` (committed with the fixture) is the durable form.
