#!/usr/bin/env python3
"""Unit tests for sim.py: each policy on hand-checked fixtures, the record roundtrip, and an
end-to-end run over a synthetic trace — including a case where Belady beats LRU and cases
where it cannot. Pure stdlib; run on the box:

    python3 tools/route-sim/test_sim.py
"""

import os
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim  # noqa: E402


def rec(ti, layer, ids, weights=None):
    """One trace record's fields as tokens_of/read_trace see them: ids zero-padded to 8, the
    weights zero past the top-k (the padding rule)."""
    n = len(ids)
    ids = tuple(ids) + (0,) * (8 - n)
    if weights is None:
        weights = (1.0,) * n + (0.0,) * (8 - n)
    return (ti, ti, 7, layer, ids, weights)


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

    def test_carried_prefetch_is_free_and_predicts(self):
        # ONE token visiting layer 0 then layer 1 — the carry is the same token's ride. The
        # prefetch of (1,5) and (1,9) is a REAL fetch (neither was resident), the demand for
        # (1,5) then hits, (1,11) still misses.
        tokens = [[(0, (5, 9)), (1, (5, 11))]]
        carried = sim.sim_carried(tokens, 8, True)
        lru = sim.sim_lru(tokens, 8, True)
        self.assertEqual(carried, (4, 3, 2))  # demands, demand misses, prefetch reads
        self.assertEqual(lru, (4, 4))
        self.assertAlmostEqual(sim.carried_overlap(tokens), 0.5)

    def test_carried_trades_bytes_for_latency_in_the_global_pool(self):
        tokens = [[(0, (5, 9)), (1, (5, 11))]]
        carried = sim.sim_carried(tokens, 8, False)
        lru = sim.sim_lru(tokens, 8, False)
        self.assertEqual(carried, (4, 3, 2))
        self.assertEqual(lru, (4, 4))
        # the trade: fewer demand waits, but the wrong half of the prediction costs real bytes
        self.assertLess(carried[1], lru[1])
        self.assertGreater(carried[1] + carried[2], lru[1])


class Record(unittest.TestCase):
    def test_record_size_constant(self):
        self.assertEqual(sim.RECORD_BYTES, 1086)

    def test_record_roundtrip(self):
        blob = struct.pack("<IIIH", 5, 5, 77, 3)
        blob += struct.pack("<8H", *range(8))
        blob += struct.pack("<8f", 1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        blob += struct.pack("<256f", *[_ for _ in range(256)])
        self.assertEqual(len(blob), sim.RECORD_BYTES)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "t.bin")
            with open(path, "wb") as fh:
                fh.write(blob * 2)  # two records
            out = list(sim.read_trace(path))
        self.assertEqual(len(out), 2)
        self.assertEqual(out[1][:4], (5, 5, 77, 3))
        self.assertEqual(out[0][4][:2], (0, 1))
        self.assertEqual(out[0][5][:2], (1.0, 0.5))

    def test_truncated_record_refuses(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "t.bin")
            with open(path, "wb") as fh:
                fh.write(b"\0" * 100)
            with self.assertRaises(SystemExit):
                list(sim.read_trace(path))


class EndToEnd(unittest.TestCase):
    def test_policies_and_report_on_a_written_trace(self):
        # two tokens: layers 0..2 each, ids repeating across tokens so every policy bites
        blobs = []
        for ti, ids in ((0, (1, 2)), (1, (2, 3))):
            for layer in range(3):
                b = struct.pack("<IIIH", ti, ti, 42, layer)
                b += struct.pack("<8H", *list(ids) + [0] * (8 - len(ids)))
                b += struct.pack("<8f", *([1.0] * len(ids) + [0.0] * (8 - len(ids))))
                b += struct.pack("<256f", *[_ for _ in range(256)])
                blobs.append(b)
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
        text = sim.report(tokens, "synthetic", [2.0], sim.EXPERT_BYTES_DEFAULT, [1.6e9], 6.0)
        for needle in ("oracle", "lru", "carried", "belady", "perfect predictor", "per-layer spread"):
            self.assertIn(needle, text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
