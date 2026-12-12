#!/usr/bin/env python3
"""Unit tests for sim.py: each policy on hand-checked fixtures, the record roundtrip, and an
end-to-end run over a synthetic trace — including a case where Belady beats LRU and cases
where it cannot. sim.py's tests are pure stdlib; the predict.load test imports predict
(numpy); run on the box:

    python3 tools/route-sim/test_sim.py
"""

import os
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import predict  # noqa: E402
import sim  # noqa: E402


def rec(ti, layer, ids, weights=None):
    """One trace record's fields as tokens_of/read_trace see them: ids zero-padded to 8, the
    weights zero past the top-k (the padding rule)."""
    n = len(ids)
    ids = tuple(ids) + (0,) * (8 - n)
    if weights is None:
        weights = (1.0,) * n + (0.0,) * (8 - n)
    return (ti, ti, 7, layer, ids, weights)


def pack(ti, layer, ids, weights=None, token_id=7):
    """One record as the serving router writes it (moe.rs's table): 14-byte header, 8
    INTERLEAVED (u16 expert id, f32 weight) slots from offset 14, 256 f32 logits at 62."""
    n = len(ids)
    if weights is None:
        weights = (1.0,) * n + (0.0,) * (8 - n)
    ids = tuple(ids) + (0,) * (8 - n)
    b = struct.pack("<IIIH", ti, ti, token_id, layer)
    for s in range(8):
        b += struct.pack("<Hf", ids[s], weights[s])
    b += struct.pack("<256f", *range(256))
    return b


def one(layer, ids):
    """A single-record token at `layer`."""
    return [(layer, tuple(ids))]


class TokenGrouping(unittest.TestCase):
    def test_layer_restart_starts_a_token(self):
        tokens = sim.tokens_of(
            iter([rec(0, 0, (1, 2)), rec(0, 1, (3,)), rec(0, 2, (4,)), rec(0, 39, (5,)),
                  rec(1, 0, (6,)), rec(1, 1, (7,))])
        )
        self.assertEqual(tokens, [
            [(0, (1, 2)), (1, (3,)), (2, (4,)), (39, (5,))],
            [(0, (6,)), (1, (7,))],
        ])

    def test_same_layer_repeats_are_new_tokens(self):
        tokens = sim.tokens_of(iter([rec(0, 0, (1,)), rec(1, 0, (2,))]))
        self.assertEqual(tokens, [[(0, (1,))], [(0, (2,))]])

    def test_zero_weight_padding_is_dropped(self):
        tokens = sim.tokens_of(iter([rec(0, 0, (9, 3), (0.5, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))]))
        self.assertEqual(tokens, [[(0, (9, 3))]])

    def test_stored_ordinal_mismatch_warns_but_derives(self):
        tokens = sim.tokens_of(iter([rec(0, 0, (1,)), rec(1, 1, (2,)), rec(9, 0, (3,)), rec(9, 1, (4,))]))
        self.assertEqual(len(tokens), 2)  # the warning path must not change the grouping


class Policies(unittest.TestCase):
    def test_oracle_counts_first_touches(self):
        tokens = [one(0, (1, 2)), one(0, (2, 3))]
        uses, distinct, _ = sim.oracle(tokens)
        self.assertEqual((uses, distinct), (4, 3))  # 1, 2, 3 — every miss a first touch

    def test_lru_respects_capacity(self):
        tokens = [one(0, (1, 2)), one(0, (2, 3)), one(0, (1, 3)), one(0, (1,))]
        self.assertEqual(sim.sim_lru(tokens, 2, False), (7, 4))  # A B | B h C m | A m C h | A h

    def test_belady_beats_lru_on_a_lookahead(self):
        tokens = [one(0, (1, 2)), one(0, (2, 3)), one(0, (1, 3)), one(0, (1,))]
        keys, nu = sim.flatten(tokens), sim.next_uses(sim.flatten(tokens))
        self.assertEqual(sim.sim_lru(tokens, 2, False)[1], 4)
        self.assertEqual(sim.sim_belady(keys, nu, 2, False), (7, 3))  # keeps 1 for token 3

    def test_belady_cannot_beat_lru_on_a_cycle(self):
        tokens = [one(0, (1, 2))] * 4
        keys, nu = sim.flatten(tokens), sim.next_uses(sim.flatten(tokens))
        self.assertEqual(sim.sim_lru(tokens, 2, False)[1], 2)
        self.assertEqual(sim.sim_belady(keys, nu, 2, False)[1], 2)

    def test_belady_cannot_beat_lru_on_a_stream_of_fresh_experts(self):
        tokens = [one(0, (i,)) for i in range(10)]
        keys, nu = sim.flatten(tokens), sim.next_uses(sim.flatten(tokens))
        self.assertEqual(sim.sim_lru(tokens, 2, False)[1], 10)
        self.assertEqual(sim.sim_belady(keys, nu, 2, False)[1], 10)

    def test_belady_evicts_never_used_again_first(self):
        # Three fresh experts, capacity 2: the never-again expert (the lower layer's (0,7))
        # goes first, the packed key int orders that; with two never-again keys a count-level
        # tie is unobservable by construction (neither tied key is used again), which is why
        # the assignment's layer-then-expert tie rule pins determinism, not totals.
        tokens = [one(1, (5,)), one(0, (7,)), one(0, (9,)), one(1, (5,))]
        keys, nu = sim.flatten(tokens), sim.next_uses(sim.flatten(tokens))
        self.assertEqual(sim.sim_belady(keys, nu, 2, False), (4, 3))  # (0,7) evicted, (1,5) kept

    def test_key_packing_orders_layer_then_expert(self):
        # the packed key int IS the Belady tie rule: lower layer first, then lower expert id
        self.assertEqual(sim.flatten([one(3, (9,))]), [(3 << 20) | 9])
        self.assertLess((0 << 20) | 7, (1 << 20) | 5)
        self.assertLess((1 << 20) | 5, (1 << 20) | 6)

    def test_belady_per_layer_mode(self):
        tokens = [one(0, (1,)), one(1, (2,)), one(0, (1,))]
        keys, nu = sim.flatten(tokens), sim.next_uses(sim.flatten(tokens))
        self.assertEqual(sim.sim_belady(keys, nu, 1, True), (3, 2))  # each layer its own cache

    def test_belady_per_layer_cannot_steal_from_other_layers(self):
        # Regression: a SHARED Belady heap let layer 0's eviction pop the globally farthest
        # next use — here layer 1's (1,9) — evict it from layer 1's cache and let layer 0
        # grow past its cap, which showed as impossible per-layer hit rates on a real trace.
        # The per-layer misses must equal the sum of each layer's own optimal misses.
        tokens = [
            [(0, (1,)), (1, (9,))],
            [(0, (2,))],
            [(0, (1,))],
            [(0, (3,))],
            [(1, (9,))],
            [(0, (2,))],
        ]
        keys, nu = sim.flatten(tokens), sim.next_uses(sim.flatten(tokens))
        misses = sim.sim_belady(keys, nu, 1, True)[1]
        ref = 0
        for layer in (0, 1):
            seq = [e for records in tokens for l, ids in records if l == layer for e in ids]
            ref += sim.sim_belady(seq, sim.next_uses(seq), 1, False)[1]
        self.assertEqual(misses, ref)
        self.assertEqual(misses, 6)  # layer 0 misses all five, layer 1 its first pick

    def test_carried_overlap_denominator_counts_every_pick(self):
        # A layer-0 pick can never carry: it stays in the denominator as a certain miss, so
        # the figure is comparable across traces (sim2's per-record 24.7 / 8 = 3.1%).
        tokens = [[(0, (1, 2)), (1, (1, 3))]]  # one token: layer 0 then layer 1
        self.assertAlmostEqual(sim.carried_overlap(tokens), 0.25)  # 1 hit of 4 picks

    def test_carried_prefetch_is_free_and_predicts(self):
        # ONE token visiting layer 0 then layer 1 — the carry is the same token's ride. The
        # prefetch of (1,5) and (1,9) is a REAL fetch (neither was resident), the demand for
        # (1,5) then hits, (1,11) still misses.
        tokens = [[(0, (5, 9)), (1, (5, 11))]]
        carried = sim.sim_carried(tokens, 8, True)
        lru = sim.sim_lru(tokens, 8, True)
        self.assertEqual(carried, (4, 3, 2))  # demands, demand misses, prefetch reads
        self.assertEqual(lru, (4, 4))
        # the carry hits 1 of ALL 4 picks (a layer-0 pick cannot carry), 1 of the 2 carryable
        self.assertAlmostEqual(sim.carried_overlap(tokens), 0.25)

    def test_carried_trades_bytes_for_latency_in_the_global_pool(self):
        tokens = [[(0, (5, 9)), (1, (5, 11))]]
        carried = sim.sim_carried(tokens, 8, False)
        lru = sim.sim_lru(tokens, 8, False)
        self.assertEqual(carried, (4, 3, 2))
        self.assertEqual(lru, (4, 4))
        # the trade: fewer demand waits, but the wrong half of the prediction costs real bytes
        self.assertLess(carried[1], lru[1])
        self.assertGreater(carried[1] + carried[2], lru[1])


class TraceStats(unittest.TestCase):
    def test_repeat_rate_counts_same_layer_next_token(self):
        tokens = [one(0, (1, 2)), one(0, (2, 9))]  # expert 2 repeated: 1 of 4 picks
        self.assertAlmostEqual(sim.repeat_rate(tokens), 0.25)

    def test_static_coverage_takes_the_best_experts(self):
        tokens = [one(0, (1, 2)), one(0, (1, 3)), one(0, (1, 4)), one(1, (5, 6))]
        uses, cov = sim.static_coverage(tokens, tops=(1, 2))
        self.assertEqual(uses, 8)
        by_n = dict(cov)
        self.assertAlmostEqual(by_n[1], 4 / 8)  # layer 0's best (expert 1, x3) + layer 1's best (5)
        self.assertAlmostEqual(by_n[2], 6 / 8)  # + 2 and 6, the second-best of each layer


class Record(unittest.TestCase):
    def test_record_size_constant(self):
        self.assertEqual(sim.RECORD_BYTES, 1086)
        self.assertEqual(sim.HEADER.size, 14)
        self.assertEqual(sim.SLOTS.size, 48)  # 8 interleaved (u16 id, f32 weight) slots

    def test_record_roundtrip(self):
        # The ids sit at 14+6s and the weights at 16+6s: a reader that took the ids as one
        # <8H block at 14 (or the weights as one <8f block at 30) would read the OTHER
        # field's bytes and fail this. Distinct weights pin every slot offset.
        weights = (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0078125)
        blob = pack(5, 3, tuple(range(8)), weights, token_id=77)
        self.assertEqual(len(blob), sim.RECORD_BYTES)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "t.bin")
            with open(path, "wb") as fh:
                fh.write(blob * 2)  # two records
            out = list(sim.read_trace(path))
        self.assertEqual(len(out), 2)
        self.assertEqual(out[1][:4], (5, 5, 77, 3))
        self.assertEqual(out[0][4], tuple(range(8)))
        self.assertEqual(out[0][5], weights)
        self.assertEqual(out[1][5][3], 0.125)

    def test_padding_slots_read_back_zero_weight(self):
        blob = pack(0, 0, (9, 3))
        self.assertEqual(len(blob), sim.RECORD_BYTES)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "t.bin")
            with open(path, "wb") as fh:
                fh.write(blob)
            ti, _pos, tid, layer, ids, weights = list(sim.read_trace(path))[0]
        self.assertEqual((ti, tid, layer), (0, 7, 0))
        self.assertEqual(ids, (9, 3, 0, 0, 0, 0, 0, 0))
        self.assertEqual(weights, (1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))

    def test_truncated_record_refuses(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "t.bin")
            with open(path, "wb") as fh:
                fh.write(b"\0" * 100)
            with self.assertRaises(SystemExit):
                list(sim.read_trace(path))


class PredictLoader(unittest.TestCase):
    def test_load_reads_the_moe_slot_layout(self):
        # predict.load must read the bytes moe.rs's route_trace_record writes: u16 expert
        # @14+6s, f32 weight @16+6s (ROUTE_TRACE_RECORD_BYTES, serving/peregrine/src/serve/
        # model/moe.rs:492, the slot loop at :578), 256 f32 logits @62. The loader returns
        # (token, layer, ids, logits), so the weights surface through k, the nonzero-weight
        # count that truncates the ids. The crafted fields bite an 18+6s reader (which takes
        # the weight's high half plus the NEXT slot's id) both ways: 1e-45 weights have zero
        # high bytes, so the last used slot reads ZERO there and is dropped, and expert 256
        # (a slot id whose low byte is zero) pins the u16 id read. The logits stay small
        # exact integers with a zero low half, so slot 7's read cannot pick up a phantom
        # pick from logits[0] and muddy the count.
        tiny = struct.unpack("<f", struct.pack("<I", 1))[0]  # 1.4e-45: nonzero, high bytes 0
        logits = [float(i + 1) for i in range(256)]
        recs = [
            (5, 3, 77, ((11, 0.5), (256, tiny), (13, tiny))),
            (6, 4, 77, ((21, 0.75), (256, tiny), (14, tiny))),
        ]
        blob = b""
        for ti, layer, tid, slots in recs:
            blob += struct.pack("<IIIH", ti, ti, tid, layer)
            for s in range(8):
                e, w = slots[s] if s < len(slots) else (0, 0.0)
                blob += struct.pack("<Hf", e, w)
            blob += struct.pack("<256f", *logits)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "t.bin")
            with open(path, "wb") as fh:
                fh.write(blob)
            tok, layer, ids, lg = predict.load(path)
        self.assertEqual(list(tok), [5, 6])
        self.assertEqual(list(layer), [3, 4])
        self.assertEqual(ids.shape, (2, 3))  # k = the 3 nonzero weights, nothing else
        self.assertEqual(ids.tolist(), [[11, 256, 13], [21, 256, 14]])
        self.assertEqual(lg.tolist(), [logits, logits])


class EndToEnd(unittest.TestCase):
    def test_policies_and_report_on_a_written_trace(self):
        # two tokens: layers 0..2 each, ids repeating across tokens so every policy bites
        blobs = [pack(ti, layer, ids, token_id=42)
                 for ti, ids in ((0, (1, 2)), (1, (2, 3)))
                 for layer in range(3)]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "t.bin")
            with open(path, "wb") as fh:
                fh.write(b"".join(blobs))
            tokens = sim.tokens_of(sim.read_trace(path))
        self.assertEqual(len(tokens), 2)
        uses, distinct, _ = sim.oracle(tokens)
        self.assertEqual((uses, distinct), (12, 9))  # 3 layers x {1,2,3}, every first touch
        keys, nu = sim.flatten(tokens), sim.next_uses(sim.flatten(tokens))
        lru = sim.sim_lru(tokens, 6, False)[1]
        bel = sim.sim_belady(keys, nu, 6, False)[1]
        self.assertLessEqual(distinct, bel)  # the floor no policy beats
        self.assertLessEqual(bel, lru)  # the optimum no policy beats
        self.assertLessEqual(lru, uses)
        text = sim.report(tokens, "synthetic", [2, 4], [8], sim.EXPERT_BYTES_DEFAULT, [1.6e9], 8)
        for needle in ("static placement", "oracle", "lru", "carried", "belady",
                       "perfect predictor", "per-layer spread"):
            self.assertIn(needle, text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
