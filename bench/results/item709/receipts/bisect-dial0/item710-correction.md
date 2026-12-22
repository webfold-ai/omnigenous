# Item 710: correction to the dial-zero note - the defect is the chain's own

The earlier note on this item recorded a dial-zero degeneracy and suggested the post-split basis.
The bisect (Orca item 709, eight builds, like-for-like on one split, split=ededc9fc0a8a
[real ededc9fc0a8a]) corrects that: **every apeiron main commit tested from `16c65413` to
`b72d952f` is GREEN** with the same chain binary (`dff97093`, `b02aecfa`, `b72d952f`, `2e0ad197`),
so the post-split basis is exonerated.

The first bad commit is the chain's own `9fca0698` ("feat(peregrine): the GDN tail's host carrier
dial and the item 748 quality row", omnigenous `yokoszn/item709-coopmat`), with its parent
`638b60ee` GREEN on the same override. It split the tail's one dispatch list and moved the
gated-norm rows dispatch inside the `gdn_dial != 0` branch, so the dial-zero arm ran
`nous::gpu::nn::deltanet_rule_rows` and lost `nous::gpu::nn::deltanet_gate_norm_rows` after it -
the readout ungated, the continuation collapsed to one repeated token.

The fix is `5ff1a6ea`: the gate-norm rows dispatch is submitted on the dial-zero arm again, in the
same list as the rule. The pin `the_dial_zero_continuation_is_the_recorded_one` is GREEN at it and
RED at its parent `665df33e`; the receipts and the short table are under
`bench/results/item709/receipts/bisect-dial0/` (README) and `.../fix/`.
