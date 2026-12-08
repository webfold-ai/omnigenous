#!/usr/bin/env python3
"""Route-trace simulator: replays a SERVEFOLD_ROUTE_TRACE_FILE through cache policies.

Input: one or more trace files, each the fixed 1086-byte records the serving router appends
(the layout is documented in serving/peregrine/src/serve/model/moe.rs). One file is one
prompt set, one sequence, routed layer by layer — so a record whose layer index does not
strictly ascend past the previous record's begins a new token, the same rule the logger used
to derive token_index. sim.py re-derives the grouping and warns once when the stored ordinal
disagrees. The selected expert ids are read with their weights (the zero-weight slots past the
top-k are padding and dropped); the 256 logits are the predictor's fields and unused here.

Per prompt set — and over all sets joined into one continuous run, which is the deployment
truth that the server's caches persist across requests — it prints, for budgets of 2/6/10 GiB
held either as that many experts' bytes PER LAYER or as ONE GLOBAL POOL across layers
(expert = 1,966,080 B, the checkpoint's expert size):

  * the hit rate of each policy at each budget — the oracle lower bound (infinite capacity;
    every miss is a first touch), LRU, the carried selection, and Belady's optimal;
  * the bytes a token misses at 1.9 MB an expert, and the tok/s ceiling that implies at
    1.6 GB/s (the idle desktop's measured reads) and at 7 GB/s (what the queue probe hopes
    the drive serves at depth);
  * the per-layer spread at the mid budget: uses, distinct experts, LRU and Belady hit rates;
  * what a perfect predictor for the next token's misses would need: the misses a token
    Belady leaves at each budget.

Policies:
  oracle   capacity-independent floor: uses - distinct (layer, expert) pairs.
  lru      exact LRU, per layer or one global pool.
  carried  LRU plus the carried prediction: before a token's layer L is served, its previous
           layer's picks (same token, layer L-1) are fetched into the cache — expert e at
           layer L is a different tensor from e at layer L-1, so that fetch is a REAL read
           (issued early, overlapped with the previous layer's compute, but bytes are bytes).
           The row's hit% is the demand hit rate; its MB/tok includes the prefetch reads, so
           a wrong prediction shows its price: carried trades bytes for latency, Belady
           trades prediction for bytes.
  belady   optimal: evict the key whose next use is the farthest; never-used-again first,
           ties to the lower layer, then the lower expert id (the packed key int orders
           exactly that way).

The adjacent-layer overlap — the share of a token's layer-L picks present in its layer-(L-1)
picks, mean over tokens — prints with the set summary; it is the carried selection's accuracy
as a predictor, independent of any budget.

Pure Python 3, standard library only. A run over a few thousand tokens (a few million routed
uses) takes minutes; unit tests live in test_sim.py next to this file.

Usage:
  python3 sim.py TRACE [TRACE ...] [--expert-bytes B] [--budgets 2,6,10]
                  [--bandwidths 1.6e9,7e9] [--spread-budget 6]
"""

from __future__ import annotations

import argparse
import os
import struct
import sys
from collections import OrderedDict, defaultdict
from heapq import heappop, heappush

# The record: 14-byte header, 8 selected (u16 id, f32 weight), 256 f32 logits — moe.rs's table.
RECORD_BYTES = 14 + 8 * 6 + 256 * 4
HEADER = struct.Struct("<IIIH")  # token_index, position, token_id, layer — 14 bytes
IDS = struct.Struct("<8H")        # selected expert ids, offset 14
WEIGHTS = struct.Struct("<8f")    # their router weights, offset 30

EXPERT_BYTES_DEFAULT = 1_966_080
GIB = 1024**3
BUDGETS_DEFAULT = (2.0, 6.0, 10.0)
BANDWIDTHS_DEFAULT = (1.6e9, 7.0e9)
NEVER = 1 << 62  # next use "never"; the top of the Belady heap, ties by the key int


# ── reading ────────────────────────────────────────────────────────────────────────────────────


def read_trace(path):
    """Yields (token_index, position, token_id, layer, ids, weights) per record, in order."""
    size = os.path.getsize(path)
    if size % RECORD_BYTES:
        raise SystemExit(
            f"sim: {path}: {size} B is not a multiple of the {RECORD_BYTES}-byte record"
        )
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(RECORD_BYTES * 4096)
            if not chunk:
                break
            for off in range(0, len(chunk), RECORD_BYTES):
                ti, pos, tid, layer = HEADER.unpack_from(chunk, off)
                ids = IDS.unpack_from(chunk, off + 14)
                weights = WEIGHTS.unpack_from(chunk, off + 30)
                yield ti, pos, tid, layer, ids, weights


def tokens_of(records):
    """Groups records into tokens: a token is [(layer, ids)] in order.

    The grouping re-derives the logger's rule — a layer index that does not strictly ascend
    past the previous record's begins a token (the super-chunk's same-layer row repeats and
    the layer wrap are both new tokens). The zero-weight slots past the top-k are padding and
    dropped. The stored token_index is checked against the derived ordinal; a disagreement
    warns once and the derived ordinal wins.
    """
    tokens, cur, prev, expect, warned = [], [], -1, 0, False
    for ti, _pos, _tid, layer, ids, weights in records:
        if layer <= prev:
            tokens.append(cur)
            cur = []
            expect += 1
        prev = layer
        if not warned and ti != expect:
            print(
                f"sim: warning: stored token_index {ti} != derived ordinal {expect} "
                f"(layer {layer}) — the derived grouping wins",
                file=sys.stderr,
            )
            warned = True
        k = len(ids)
        while k and weights[k - 1] == 0.0:
            k -= 1
        cur.append((layer, tuple(ids[:k])))
    if cur:
        tokens.append(cur)
    return tokens


# ── policies ───────────────────────────────────────────────────────────────────────────────────


def oracle(tokens):
    """The lower bound: (uses, distinct pairs, per-layer [uses, distinct-set])."""
    uses = 0
    distinct = set()
    per = defaultdict(lambda: [0, set()])
    for records in tokens:
        for layer, ids in records:
            uses += len(ids)
            row = per[layer]
            row[0] += len(ids)
            row[1].update(ids)
            for e in ids:
                distinct.add((layer, e))
    return uses, len(distinct), per


def sim_lru(tokens, cap, per_layer, perlayer=None):
    """Exact LRU. `cap` is in experts; per-layer mode gives every layer its own cache."""
    pool = OrderedDict()
    caches = {}
    stats = [0, 0]  # uses, misses

    def touch(c, key, layer):
        stats[0] += 1
        if key in c:
            c.move_to_end(key)
            if perlayer is not None:
                perlayer[layer][0] += 1
        else:
            stats[1] += 1
            c[key] = True
            if len(c) > cap:
                c.popitem(last=False)
            if perlayer is not None:
                perlayer[layer][1] += 1

    for records in tokens:
        for layer, ids in records:
            c = caches.setdefault(layer, OrderedDict()) if per_layer else pool
            for e in ids:
                touch(c, (layer, e), layer)
    return tuple(stats)


def sim_carried(tokens, cap, per_layer):
    """LRU plus the carried prediction (the docstring states the price): before a record's
    demands, the same token's previous-layer picks are fetched into the cache — a first fetch
    of (layer, e) is a REAL miss counted as a prefetch read, and the demand then hits.
    Returns (demands, demand_misses, prefetch_misses); hit% divides the first two, MB/tok
    counts demand + prefetch reads."""
    pool = OrderedDict()
    caches = {}
    demands = demand_misses = prefetch_misses = 0

    def fetch(c, key):
        nonlocal prefetch_misses
        if key in c:
            c.move_to_end(key)
        else:
            prefetch_misses += 1
            c[key] = True
            if len(c) > cap:
                c.popitem(last=False)

    def touch(c, key):
        nonlocal demands, demand_misses
        demands += 1
        if key in c:
            c.move_to_end(key)
        else:
            demand_misses += 1
            c[key] = True
            if len(c) > cap:
                c.popitem(last=False)

    for records in tokens:
        prev = None
        for layer, ids in records:
            c = caches.setdefault(layer, OrderedDict()) if per_layer else pool
            if prev is not None:
                for e in prev:
                    fetch(c, (layer, e))
            for e in ids:
                touch(c, (layer, e))
            prev = ids
    return demands, demand_misses, prefetch_misses


def flatten(tokens):
    """The access stream as packed ints: (layer << 20) | expert. The int order IS the Belady
    tie rule: lower layer, then lower expert id."""
    keys = []
    for records in tokens:
        for layer, ids in records:
            base = layer << 20
            for e in ids:
                keys.append(base | e)
    return keys


def next_uses(keys):
    """nu[i] = index of the next access of keys[i], or NEVER."""
    nu = [0] * len(keys)
    last = {}
    for i in range(len(keys) - 1, -1, -1):
        nu[i] = last.get(keys[i], NEVER)
        last[keys[i]] = i
    return nu


def sim_belady(keys, nu, cap, per_layer, perlayer=None):
    """Belady's optimal over a pre-flattened stream. Lazy-deletion heap keyed by (-next_use,
    key): never-used-again evicts first, ties to the lower layer then expert id."""
    pool = {}
    caches = {}
    misses = 0
    heap = []

    def c_of(k):
        return caches.setdefault(k >> 20, {}) if per_layer else pool

    for i, k in enumerate(keys):
        c = c_of(k)
        if k in c:
            c[k] = nu[i]
            heappush(heap, (-nu[i], k))
            if perlayer is not None:
                perlayer[k >> 20][0] += 1
            continue
        misses += 1
        if perlayer is not None:
            perlayer[k >> 20][1] += 1
        if len(c) >= cap:
            while True:
                neg, victim = heappop(heap)
                vc = c_of(victim)
                if vc.get(victim) == -neg:
                    del vc[victim]
                    break
        c[k] = nu[i]
        heappush(heap, (-nu[i], k))
    return len(keys), misses


def carried_overlap(tokens):
    """Mean share of a token's layer-L picks present in its layer-(L-1) picks — the carried
    selection's accuracy as a predictor, budget-independent. Tokens without a previous layer
    record (the first record) are skipped."""
    hits = picks = 0
    for records in tokens:
        prev = None
        for _layer, ids in records:
            if prev is not None and ids:
                hits += sum(1 for e in ids if e in prev)
                picks += len(ids)
            prev = ids
    return (hits / picks) if picks else 0.0


# ── reporting ──────────────────────────────────────────────────────────────────────────────────


def _pct(hits, uses):
    return f"{(100.0 * (uses - hits) / uses):5.1f}%" if uses else "  n/a"


def _ceilings(miss_per_tok, expert_bytes, bandwidths):
    cells = []
    for bw in bandwidths:
        cells.append(f"{bw / (miss_per_tok * expert_bytes):6.2f}" if miss_per_tok > 0 else "   inf")
    return cells


def report(tokens, name, budgets, expert_bytes, bandwidths, spread_budget):
    """The full block for one token stream (a set, or all sets joined)."""
    uses, distinct, per = oracle(tokens)
    keys = flatten(tokens)
    nu = next_uses(keys)
    n_tok = len(tokens)
    lines = []
    lines.append(f"== {name}: {n_tok} tokens, {uses} routed uses, {distinct} distinct experts")
    lines.append(
        f"   carried-selection overlap (share of layer-L picks the token's layer-(L-1) picks hold): "
        f"{100.0 * carried_overlap(tokens):.1f}%"
    )
    lines.append(
        f"   expert {expert_bytes} B · budgets {', '.join(f'{b:g} GiB' for b in budgets)} "
        f"as experts-per-layer and as one global pool"
    )
    for per_layer in (True, False):
        mode = "per-layer" if per_layer else "global pool"
        lines.append(f"  -- {mode} --")
        lines.append(
            "   budget      cap    policy       hit%   miss/tok   MB/tok   tok/s "
            + "  tok/s ".join(f"@{bw / 1e9:g}GB" for bw in bandwidths)
        )
        for b in budgets:
            cap = max(int(b * GIB // expert_bytes), 1)
            carried = sim_carried(tokens, cap, per_layer)
            runs = [
                ("oracle", distinct, 0),  # every miss a first touch; no prefetch bill
                ("lru", sim_lru(tokens, cap, per_layer)[1], 0),
                ("carried", carried[1], carried[2]),
                ("belady", sim_belady(keys, nu, cap, per_layer)[1], 0),
            ]
            for policy, misses, prefetch in runs:
                mpt = misses / n_tok if n_tok else 0.0
                if policy == "carried":
                    mpt = (misses + prefetch) / n_tok if n_tok else 0.0
                lines.append(
                    f"   {b:4g} GiB  {cap:6d}  {policy:>7}  {_pct(misses, uses)}"
                    f"  {mpt:8.3f}  {mpt * expert_bytes / 1e6:8.2f}   "
                    + "     ".join(_ceilings(mpt, expert_bytes, bandwidths))
                )
        lines.append(
            "   (carried: hit% is demands only; its MB/tok adds the prefetch reads — the prediction's price)"
        )
    # THE PER-LAYER SPREAD at the mid budget (global pool): uses, distinct, LRU and Belady.
    spread_cap = max(int(spread_budget * GIB // expert_bytes), 1)
    lru_per = defaultdict(lambda: [0, 0])
    bela_per = defaultdict(lambda: [0, 0])
    sim_lru(tokens, spread_cap, False, lru_per)
    sim_belady(keys, nu, spread_cap, False, bela_per)
    lines.append(f"  -- per-layer spread, global pool at {spread_budget:g} GiB ({spread_cap} experts) --")
    lines.append("   layer   uses  distinct  lru hit  belady hit")
    for layer in sorted(per):
        row = per[layer]
        lh = lru_per.get(layer, [row[0], 0])
        bh = bela_per.get(layer, [row[0], 0])
        lines.append(
            f"   {layer:5d} {row[0]:6d}  {len(row[1]):8d}  {_pct(lh[1], row[0])}  {_pct(bh[1], row[0])}"
        )
    # WHAT A PERFECT PREDICTOR FOR THE NEXT TOKEN'S MISSES WOULD NEED: Belady's bill per token.
    lines.append("  -- perfect predictor target: misses a token Belady leaves --")
    for per_layer in (True, False):
        mode = "per-layer" if per_layer else "global pool"
        cells = []
        for b in budgets:
            cap = max(int(b * GIB // expert_bytes), 1)
            misses = sim_belady(keys, nu, cap, per_layer)[1]
            mpt = misses / n_tok if n_tok else 0.0
            cells.append(f"{b:g} GiB {mpt:5.2f} miss/tok ({mpt * expert_bytes / 1e6:5.1f} MB)")
        lines.append(f"   {mode:>12}: " + " · ".join(cells))
    lines.append("")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description="replay route traces through cache policies")
    ap.add_argument("traces", nargs="+", help="trace files, one prompt set each")
    ap.add_argument("--expert-bytes", type=int, default=EXPERT_BYTES_DEFAULT)
    ap.add_argument("--budgets", default=",".join(f"{b:g}" for b in BUDGETS_DEFAULT))
    ap.add_argument("--bandwidths", default=",".join(f"{bw:g}" for bw in BANDWIDTHS_DEFAULT))
    ap.add_argument("--spread-budget", type=float, default=6.0)
    args = ap.parse_args(argv)
    budgets = [float(x) for x in args.budgets.split(",")]
    bandwidths = [float(x) for x in args.bandwidths.split(",")]
    sets = []
    for path in args.traces:
        tokens = tokens_of(read_trace(path))
        print(report(tokens, path, budgets, args.expert_bytes, bandwidths, args.spread_budget), flush=True)
        sets.append(tokens)
    if len(sets) > 1:
        joined = [tok for tokens in sets for tok in tokens]
        print(report(joined, "ALL SETS (one continuous run)", budgets, args.expert_bytes, bandwidths, args.spread_budget))
    return 0


if __name__ == "__main__":
    sys.exit(main())
