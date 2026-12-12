#!/usr/bin/env python3
"""Route-trace predictors over the logger's real record layout (moe.rs; the loader mirrors
sim2.py's validated one): train on the first --train tokens, test on the rest.

Two heads, each the cheapest that works — one ridge (linear least squares with L2) from 256
standardized router logits to 256 predicted logits per step, the top-8 of the prediction the
pick prediction. The picks themselves are NOT inputs: they are the top-8 of the logits (a
deterministic function, checked at startup and printed), so they add no information beyond
the logits. Head size: 256x256 + bias = 65,792 parameters.

  token-ahead  SAME layer L, tokens (t-1, t): logits_L[t-1] -> logits_L[t]. Same reports; the
               recency floor — the previous token's picks as the prediction, no model — is
               printed beside every column. THE HEADLINE: temporal reuse is the strong signal
               (~37% of a layer's picks repeat from the previous token), while the carried
               selection across layers is weak (~3% of picks), so layer-ahead below is
               secondary and must beat its ~3% floor by a wide margin to matter.
  layer-ahead  pair (L, L+1) of the SAME token: logits_L -> logits_L+1. One head per pair
               plus one pooled head over all pairs; recall of the true 8 picks inside the
               predicted top-8/16/32, per pair and pooled.

Cache simulation on the test window, per-layer LRU at --caps experts a layer, all caches
cold at the window start, predictions from the trained heads only (trace logits replayed):

  lru              plain LRU, demand only
  belady           exact optimal over the window (the floor)
  lru+token-ahead  at record (t, L), prefetch the head's top-8 for (t+1, L)
  lru+recency      prefetch the previous token's actual picks for (t, L) — token-ahead's floor
  lru+layer-ahead  at record (t, L-1), prefetch the head's top-8 for (t, L) — one read a
                   layer ahead for each predicted expert not resident

Each predicted expert not resident is one prefetch read; the table counts demand misses and
the prefetch bill apart. numpy >= 1.26, nothing else.

Usage:
  python3 predict.py --trace chat.bin --train 1000 [--caps 26,64] [--lam auto]
  python3 predict.py --trace chat.bin,chatx.bin --export-heads heads.f32 [--test-tokens 400]

--export-heads trains one ridge head per layer pair on EVERY trace given (--trace, a
comma-separated list) and holds out the last --test-tokens tokens of the LAST trace; it
writes the f32 binary the server parses for `SERVEFOLD_ROUTE_HEADS` and prints the recall
the file carries. The file's layout, little-endian:

  offset  size      field
  0       8         magic "SFHEAD01"
  8       4         u32 n_heads — one per layer pair, head i scores layer i+1 from layer i
  12      4         u32 n — the logits width in and out (the model's expert count)
  16      ...       n_heads records, each:
                      u32 layer (== the record's index)
                      f32[n]    mean  — the input standardisation mean
                      f32[n]    scale — the input standardisation sd (floored at 1e-8)
                      f32[n]    bias  — the fit's target mean (per-expert: dropping it
                                        would reorder the top-k)
                      f32[n·n]  w     — row-major, w[o·n + i] weights input i to output o
                                        (ridge_fit's W is (n_in, n_out), so the exporter
                                        writes its transpose)
"""

from __future__ import annotations

import argparse
import heapq
import sys
from collections import OrderedDict

import numpy as np

R = 1086
KS = (8, 16, 32)
EXPERT_BYTES_DEFAULT = 1_966_080
LAMS = (0.1, 1.0, 10.0)
XREC = 8192
XD = 2048


def load(path):
    """The route-trace record loader (sim.py's read_trace, vectorized): u32 token @0, u32
    position @4, u32 token_id @8, u16 layer @12, 8 x (u16 expert @14+6s, f32 weight @16+6s)
    interleaved from 14, 256 f32 logits at 62 — the layout serving/peregrine/src/serve/model/
    moe.rs's ROUTE_TRACE_RECORD_BYTES defines and route_trace_record writes."""
    d = np.fromfile(path, dtype=np.uint8)
    assert d.size % R == 0, (path, d.size)
    rec = d.reshape(-1, R)
    tok = rec[:, 0:4].copy().view("<u4").ravel()
    layer = rec[:, 12:14].copy().view("<u2").ravel()
    k_slots = 8
    ids = np.stack([rec[:, 14 + 6 * s:16 + 6 * s].copy().view("<u2").ravel()
                    for s in range(k_slots)], 1)
    w = np.stack([rec[:, 16 + 6 * s:20 + 6 * s].copy().view("<f4").ravel()
                  for s in range(k_slots)], 1)
    logits = rec[:, 62:].copy().view("<f4")
    k = (w != 0).sum(1)
    assert k.min() == k.max(), "top-k varies"
    return tok, layer, ids[:, : k[0]], logits


# ── ridge head ────────────────────────────────────────────────────────────────────────────────


def ridge_fit(X, Y, lam):
    """Least squares with L2 on standardized inputs, centered targets. X n x p, Y n x q."""
    X = np.asarray(X, np.float64)
    Y = np.asarray(Y, np.float64)
    mu = X.mean(0)
    sd = X.std(0)
    sd[sd < 1e-8] = 1e-8
    yb = Y.mean(0)
    Xs = (X - mu) / sd
    G = Xs.T @ Xs
    G[np.diag_indices_from(G)] += lam
    W = np.linalg.solve(G, Xs.T @ (Y - yb))
    return mu, sd, yb, W


def ridge_apply(head, X):
    mu, sd, yb, W = head
    return (np.asarray(X, np.float64) - mu) / sd @ W + yb


def topk(scores, k):
    """Top-k column indices per row (ties arbitrary; f32 logits rarely tie)."""
    return np.argpartition(-scores, k - 1, axis=1)[:, :k]


def recall_at(scores, true, ks=KS):
    """Share of the 8 true picks found in the predicted top-k, over test rows, in %."""
    out = []
    for k in ks:
        t = topk(scores, k)
        h = sum(np.intersect1d(t[r], true[r], assume_unique=True).size for r in range(t.shape[0]))
        out.append(100.0 * h / true.size)
    return out


def recency_recall(prev_picks, true):
    """The recency floor: how many of the true picks the previous picks hold, in %."""
    return 100.0 * sum(np.intersect1d(prev_picks[i], true[i], assume_unique=True).size
                       for i in range(len(prev_picks))) / true.size


def pred_rows(scores, k):
    """Per-row top-k expert-id lists (python ints, so dict keys match the pick ids)."""
    return [topk(scores[j:j + 1], k)[0].tolist() for j in range(scores.shape[0])]


# ── cache simulation ──────────────────────────────────────────────────────────────────────────


def lru_seq(seq, cap):
    cache = OrderedDict()
    hits = 0
    for key in seq:
        if key in cache:
            hits += 1
            cache.move_to_end(key)
        else:
            if len(cache) >= cap:
                cache.popitem(last=False)
            cache[key] = 1
    return hits


def belady_seq(seq, cap):
    """Exact Belady with a heap keyed by next use (sim2.py's, the validated reference)."""
    n = len(seq)
    nxt = [0] * n
    last = {}
    for i in range(n - 1, -1, -1):
        nxt[i] = last.get(seq[i], n)
        last[seq[i]] = i
    inpool = {}
    heap = []
    hits = 0
    for i, key in enumerate(seq):
        at = inpool.get(key)
        if at is not None:
            hits += 1
            inpool[key] = -nxt[i]
        else:
            if len(inpool) >= cap:
                while True:
                    neg, old = heapq.heappop(heap)
                    if inpool.get(old) == neg:
                        del inpool[old]
                        break
            inpool[key] = -nxt[i]
        heapq.heappush(heap, (-nxt[i], key))
    return hits


def sim_prefetch(rows_picks, rows_pf, cap):
    """One per-layer cache: before each row's demand, fetch its predicted experts (a first
    fetch is a REAL prefetch read); then demand. rows_pf entries are lists (empty = none).
    Returns (demands, demand_misses, pf_reads)."""
    c = OrderedDict()
    demands = misses = pf = 0
    for j, picks in enumerate(rows_picks):
        if rows_pf is not None and rows_pf[j]:
            for e in rows_pf[j]:
                if e in c:
                    c.move_to_end(e)
                else:
                    pf += 1
                    c[e] = 1
                    if len(c) > cap:
                        c.popitem(last=False)
        for e in picks:
            demands += 1
            if e in c:
                c.move_to_end(e)
            else:
                misses += 1
                c[e] = 1
                if len(c) > cap:
                    c.popitem(last=False)
    return demands, misses, pf


# ── the heads export (--export-heads) and the cross-trace mode ────────────────────────────────


def load_many(paths):
    """load() per path, token ordinals continuing across traces (one trace = whole tokens).
    Returns (tok, layer, ids, logits, counts) — counts[i] is trace i's derived token count."""
    tok, layer, ids, logits, counts = [], [], [], [], []
    base = 0
    for p in paths:
        t, l, i, g = load(p)
        restart = np.empty(len(t), bool)
        restart[0] = False
        restart[1:] = l[1:] <= l[:-1]
        dtok = np.cumsum(restart)
        ntok = int(dtok[-1]) + 1
        tok.append(dtok + base)
        layer.append(l)
        ids.append(i)
        logits.append(g)
        counts.append(ntok)
        base += ntok
    return (np.concatenate(tok), np.concatenate(layer), np.concatenate(ids),
            np.concatenate(logits), counts)


def export_heads(a):
    """--export-heads: train one ridge head per layer pair on EVERY trace given (--trace, a
    comma-separated list — token ordinals continue across traces, one trace = whole tokens),
    hold out the last --test-tokens tokens of the LAST trace, write the f32 binary the server
    parses for `SERVEFOLD_ROUTE_HEADS`, and print the recall the file carries."""
    paths = [p.strip() for p in a.trace.split(",") if p.strip()]
    tok, layer, ids, logits, counts = load_many(paths)
    base = int(tok[-1]) + 1
    layers = np.unique(layer)
    k = ids.shape[1]
    print(f"== export: {len(paths)} traces, {base} derived tokens, {len(tok)} records, k={k}, "
          f"layers {layers[0]}..{layers[-1]}", flush=True)
    nte = a.test_tokens
    train_cut = base - nte
    print(f"   train tokens 0..{train_cut}, held out {train_cut}..{base} "
          f"(the last {nte} tokens of {paths[-1]})", flush=True)

    # the picks must be the top-k of the logits for the heads to be lossless in their input
    probe = min(200, len(tok))
    ok = all(set(np.argsort(-logits[i])[:k]) == set(ids[i]) for i in range(probe))
    print(f"   picks == top-{k} of logits (first {probe} records): {ok}")
    if not ok:
        print("   WARNING: picks are not the logits' top-k; heads see less than the router did")

    pos = {int(L): np.flatnonzero(layer == L) for L in layers}
    tokl = {int(L): tok[pos[int(L)]] for L in layers}

    # ridge lambda: holdout sweep on the first pair, TRAIN rows only
    L0, L1 = int(layers[0]), int(layers[1])
    n = min(len(pos[L0]), len(pos[L1]))
    same = tokl[L0][:n] == tokl[L1][:n]
    Xa, Ya = logits[pos[L0]][:n][same], logits[pos[L1]][:n][same]
    ta = tokl[L0][:n][same]
    tr = ta < train_cut
    ntr = int(tr.sum())
    hold = min(100, ntr // 4)
    rows = np.flatnonzero(tr)
    fit_idx, eval_idx = rows[: ntr - hold], rows[ntr - hold:]
    sweep = {}
    for cand in LAMS:
        h = ridge_fit(Xa[fit_idx], Ya[fit_idx], cand)
        sweep[cand] = recall_at(ridge_apply(h, Xa[eval_idx]), ids[pos[L1]][:n][same][eval_idx])[0]
    lam = max(sweep, key=sweep.get)
    print(f"   ridge lambda (holdout {hold} train rows on pair {L0}->{L1}, recall@8): "
          + ", ".join(f"{c}: {v:.1f}%" for c, v in sweep.items()) + f" -> {lam}", flush=True)

    # one head per pair, trained on the train window, tested on the held-out window
    print(f"-- layer-ahead heads for export: ridge {logits.shape[1]}x{logits.shape[1]} per "
          f"pair, lam={lam} --", flush=True)
    print("  pair     @8    @16    @32")
    heads = []
    recs = []
    for L, Lp in zip(layers[:-1], layers[1:]):
        L, Lp = int(L), int(Lp)
        n = min(len(pos[L]), len(pos[Lp]))
        same = tokl[L][:n] == tokl[Lp][:n]
        X, Y = logits[pos[L]][:n][same], logits[pos[Lp]][:n][same]
        te = tokl[L][:n][same] >= train_cut
        true_te = ids[pos[Lp]][:n][same][te]
        if int(te.sum()) == 0:
            print(f"  {L:3d}->{Lp:<3d}  (no held-out rows)")
            continue
        head = ridge_fit(X[~te], Y[~te], lam)
        r = recall_at(ridge_apply(head, X[te]), true_te)
        heads.append((L, head))
        recs.append(r)
        print(f"  {L:3d}->{Lp:<3d}  {r[0]:5.1f}  {r[1]:6.1f}  {r[2]:6.1f}", flush=True)
    mean = [float(np.mean([r[i] for r in recs])) for i in range(3)]
    print(f"  layer-ahead mean recall@8/16/32 over {len(recs)} pairs: "
          f"{mean[0]:.1f}% / {mean[1]:.1f}% / {mean[2]:.1f}%  (held out: last {nte} tokens)",
          flush=True)

    # the file: ridge_fit's W is (n_in, n_out) — the layout wants w[o·n + i], the transpose
    n = logits.shape[1]
    buf = bytearray()
    buf += b"SFHEAD01"
    buf += np.array(len(heads), dtype="<u4").tobytes()
    buf += np.array(n, dtype="<u4").tobytes()
    for L, (mu, sd, yb, W) in heads:
        buf += np.array(L, dtype="<u4").tobytes()
        buf += mu.astype("<f4").tobytes()
        buf += sd.astype("<f4").tobytes()
        buf += yb.astype("<f4").tobytes()
        buf += W.T.astype("<f4").tobytes()
    with open(a.export_heads, "wb") as f:
        f.write(buf)
    print(f"== exported {len(heads)} heads of {n}x{n} f32 to {a.export_heads} ({len(buf)} bytes)",
          flush=True)
    return 0


# ── the cross-trace mode (--fit-traces + --score-trace) ───────────────────────────────────────


def hits_at(scores, true, ks=KS):
    """Hit COUNTS of the true picks inside the predicted top-k, over test rows (recall_at's
    numerator, so the pooled-over-pairs aggregate is exact)."""
    out = []
    for k in ks:
        t = topk(scores, k)
        out.append(sum(np.intersect1d(t[r], true[r], assume_unique=True).size
                       for r in range(t.shape[0])))
    return out


def cross_trace(a):
    """--fit-traces a.bin b.bin ... --score-trace c.bin: one layer-ahead head per layer pair,
    fitted on EVERY token of the fit traces (lambda swept on a small holdout of the first
    pair), scored on EVERY token of the score trace — recall@8/16/32 per pair, the mean and
    the hits-weighted pool over the separate heads, beside the carried floor (this layer's
    picks carried to the next layer, same token) and the recency floor (the same layer's
    previous token's picks) — then the score trace's decode window (--decode-window-from)
    replayed through the per-layer LRU cache sim with those heads: plain LRU, Belady's
    optimum, and lru+layer-ahead."""
    tok, layer, ids, logits, counts = load_many(a.fit_traces)
    layers = np.unique(layer)
    k = ids.shape[1]
    ntok_fit = int(tok[-1]) + 1
    print(f"== fit {', '.join(a.fit_traces)}: {ntok_fit} tokens {counts}", flush=True)
    pos = {int(L): np.flatnonzero(layer == L) for L in layers}
    tokl = {int(L): tok[pos[int(L)]] for L in layers}

    # ridge lambda: a small holdout carved off the first pair's tail, so the final heads still
    # see every token
    L0, L1 = int(layers[0]), int(layers[1])
    n = min(len(pos[L0]), len(pos[L1]))
    same = tokl[L0][:n] == tokl[L1][:n]
    Xa, Ya = logits[pos[L0]][:n][same], logits[pos[L1]][:n][same]
    true_a = ids[pos[L1]][:n][same]
    hold = min(100, len(Xa) // 10)
    sweep = {}
    for cand in LAMS:
        h = ridge_fit(Xa[:-hold], Ya[:-hold], cand)
        sweep[cand] = recall_at(ridge_apply(h, Xa[-hold:]), true_a[-hold:])[0]
    lam = max(sweep, key=sweep.get)
    print(f"   ridge lambda (holdout {hold} rows of pair {L0}->{L1}, recall@8): "
          + ", ".join(f"{c}: {v:.1f}%" for c, v in sweep.items()) + f" -> {lam}", flush=True)

    heads = {}
    for L, Lp in zip(layers[:-1], layers[1:]):
        L, Lp = int(L), int(Lp)
        n = min(len(pos[L]), len(pos[Lp]))
        same = tokl[L][:n] == tokl[Lp][:n]
        heads[(L, Lp)] = ridge_fit(logits[pos[L]][:n][same], logits[pos[Lp]][:n][same], lam)

    # the score trace
    stok, slayer, sids, slogits, _ = load_many([a.score_trace])
    slayers = np.unique(slayer)
    assert list(slayers) == list(layers), (
        f"the score trace's layers {slayers[0]}..{slayers[-1]} do not match the fit traces'"
    )
    spos = {int(L): np.flatnonzero(slayer == L) for L in slayers}
    stokl = {int(L): stok[spos[int(L)]] for L in slayers}
    sk = sids.shape[1]
    ntok_score = int(stok[-1]) + 1
    widx = np.flatnonzero(stok >= a.decode_window_from)
    nte = int(np.unique(stok[widx]).size)
    print(f"== score {a.score_trace}: {ntok_score} tokens, k={sk}; decode window from "
          f"{a.decode_window_from}: {nte} tokens", flush=True)

    print("  pair     @8    @16    @32   carried  recency")
    pairs = 0
    h_tot = [0, 0, 0]
    r_sum = [0.0, 0.0, 0.0]
    uses_tot = 0
    car_tot = 0
    rec_tot = 0
    rec_uses_tot = 0
    for L, Lp in zip(layers[:-1], layers[1:]):
        L, Lp = int(L), int(Lp)
        n = min(len(spos[L]), len(spos[Lp]))
        same = stokl[L][:n] == stokl[Lp][:n]
        X = slogits[spos[L]][:n][same]
        true = sids[spos[Lp]][:n][same]
        picks_L = sids[spos[L]][:n][same]
        if len(X) == 0:
            print(f"  {L:3d}->{Lp:<3d}  (no aligned rows)")
            continue
        h = hits_at(ridge_apply(heads[(L, Lp)], X), true)
        r = [100.0 * c / true.size for c in h]
        carried = sum(np.intersect1d(picks_L[i], true[i], assume_unique=True).size
                      for i in range(len(picks_L)))
        rows = spos[Lp]
        tt = stokl[Lp]
        rec_h = rec_u = 0
        for j in range(1, len(rows)):
            if tt[j] == tt[j - 1] + 1:
                rec_h += np.intersect1d(sids[rows[j - 1]], sids[rows[j]],
                                        assume_unique=True).size
                rec_u += sk
        pairs += 1
        uses = true.size
        for i in range(3):
            h_tot[i] += h[i]
            r_sum[i] += r[i]
        uses_tot += uses
        car_tot += carried
        rec_tot += rec_h
        rec_uses_tot += rec_u
        print(f"  {L:3d}->{Lp:<3d}  {r[0]:5.1f}  {r[1]:6.1f}  {r[2]:6.1f}   "
              f"{100.0 * carried / uses:7.1f}  {100.0 * rec_h / rec_u:7.1f}", flush=True)
    mean_r = [r_sum[i] / pairs for i in range(3)]
    pool_r = [100.0 * h_tot[i] / uses_tot for i in range(3)]
    print(f"  mean over {pairs} pairs      @8 {mean_r[0]:5.1f}  @16 {mean_r[1]:5.1f}  "
          f"@32 {mean_r[2]:5.1f}   carried {100.0 * car_tot / uses_tot:5.1f}  "
          f"recency {100.0 * rec_tot / rec_uses_tot:5.1f}")
    print(f"  pooled (hits over uses) @8 {pool_r[0]:5.1f}  @16 {pool_r[1]:5.1f}  "
          f"@32 {pool_r[2]:5.1f}   carried {100.0 * car_tot / uses_tot:5.1f}  "
          f"recency {100.0 * rec_tot / rec_uses_tot:5.1f}", flush=True)

    # the decode window's cache replay, with the fitted heads
    print(f"-- cache replay on the decode window ({nte} tokens, per-layer LRU cold at "
          "window start) --")
    print("  cap   policy             hit%   miss/tok   pf reads/tok")
    wtok, wlayer, wids, wlog = stok[widx], slayer[widx], sids[widx], slogits[widx]
    wpos = {int(L): np.flatnonzero(wlayer == L) for L in slayers}
    wtokl = {int(L): wtok[wpos[int(L)]] for L in slayers}
    for cap in (26, 64):
        lru_miss = bel_miss = 0
        for L in slayers:
            seq = wids[wpos[int(L)]].ravel().tolist()
            lru_miss += len(seq) - lru_seq(seq, cap)
            bel_miss += len(seq) - belady_seq(seq, cap)
        la_m = (0, 0, 0)
        for L in slayers:
            L = int(L)
            rows = wpos[L]
            picks = wids[rows]
            pf = None
            if (L - 1, L) in heads:
                assert (wtokl[L] == wtokl[L - 1]).all(), "layer records misaligned"
                pf = pred_rows(ridge_apply(heads[(L - 1, L)], wlog[wpos[L - 1]]), sk)
            la_m = tuple(x + y for x, y in zip(la_m, sim_prefetch(picks, pf, cap)))
        total_demands = la_m[0]
        for name, misses, pfr in (
            ("lru", lru_miss, 0),
            ("belady", bel_miss, 0),
            ("lru+layer-ahead", la_m[1], la_m[2]),
        ):
            mpt = misses / nte
            print(f"  {cap:4d}  {name:17s} {100.0 * (1 - misses / total_demands):5.1f}  "
                  f"{mpt:8.2f}   {pfr / nte:10.2f}")
    return 0


# ── the hidden-input arm (ridge_fit_refit.rs's estimator, ported unchanged) ──────────────────


def load_x(path):
    """The hidden-state export (ridge_fit_refit.rs's `.x`): XREC-byte records of f32[D]
    little-endian hidden states, one per .bin record, same order. The record counts are the
    caller's assertion against the .bin it aligns with."""
    d = np.fromfile(path, dtype=np.uint8)
    assert d.size % XREC == 0, (path, d.size, f"not whole {XREC}-byte records")
    return d.reshape(-1, XREC).copy().view("<f4").astype(np.float64)


def gram_ridge_fit(X, Y):
    """ridge_fit_refit.rs's estimator, unchanged: no standardization, no target centering;
    `lambda = 1e-3 * tr(X^T X) / n_in`, one Cholesky solve of `(U + lam I) W = X^T Y`, the
    lambda times-10 restart on a bad pivot. Returns (W, lam, restarts)."""
    X = np.asarray(X, np.float64)
    Y = np.asarray(Y, np.float64)
    U = X.T @ X
    C = X.T @ Y
    d = U.shape[0]
    lam = 1e-3 * float(np.trace(U)) / d
    for restarts in range(9):
        try:
            L = np.linalg.cholesky(U + lam * np.eye(d))
            W = np.linalg.solve(L.T, np.linalg.solve(L, C))
            return W, lam, restarts
        except np.linalg.LinAlgError:
            lam *= 10.0
    raise np.linalg.LinAlgError("gram ridge: pivots stayed bad after 8 lambda restarts")


def f16_grid_quantize(W):
    """ridge_fit_refit.rs's head quantization: the f64 weights rounded onto the f16 grid.
    numpy's f32->f16 conversion is round-to-nearest-even, byte for byte the Rust encoder's
    `f32_to_f16_rne`; the f16 values read back through the engine's f16->Q32.32 fixed load
    boundary are these exact reals, so the staged head is this matrix."""
    return np.asarray(np.asarray(W, np.float32), np.float16).astype(np.float64)


def hidden_cross_trace(a):
    """--fit-traces a.bin b.bin ... --score-trace c.bin --x-traces a.x b.x ... c.x: the
    layer-ahead ridge head reads the layer-L hidden state instead of the stored router
    logits. Each .x aligns 1:1 with the same-position .bin (last .x is the score trace's).
    The estimator is gram_ridge_fit's — lambda = 1e-3 tr(U)/d, no standardization — and the
    fitted head is quantized onto the f16 grid before scoring, the two facts the lane's
    receipts state. The receipt table is cross_trace's own: recall@8/16/32 per pair, the
    mean and hits-weighted pool, the carried and recency floors beside every row."""
    assert len(a.x_traces) == len(a.fit_traces) + 1, (
        "--x-traces takes one .x per fit trace plus the score trace's, in the same order")
    fit_x = [load_x(p) for p in a.x_traces[:-1]]
    tok, layer, ids, logits, counts = load_many(a.fit_traces)
    hid = np.concatenate(fit_x) if len(fit_x) > 1 else fit_x[0]
    assert len(hid) == len(tok), f".x records {len(hid)} vs .bin records {len(tok)}"
    layers = np.unique(layer)
    k = ids.shape[1]
    ntok_fit = int(tok[-1]) + 1
    print(f"== fit (hidden input) {', '.join(a.fit_traces)}: {ntok_fit} tokens {counts}",
          flush=True)
    pos = {int(L): np.flatnonzero(layer == L) for L in layers}
    tokl = {int(L): tok[pos[int(L)]] for L in layers}

    heads = {}
    lams = []
    for L, Lp in zip(layers[:-1], layers[1:]):
        L, Lp = int(L), int(Lp)
        n = min(len(pos[L]), len(pos[Lp]))
        same = tokl[L][:n] == tokl[Lp][:n]
        W, lam, restarts = gram_ridge_fit(hid[pos[L]][:n][same], logits[pos[Lp]][:n][same])
        heads[(L, Lp)] = f16_grid_quantize(W)
        lams.append((lam, restarts))
    if lams:
        lam0, r0 = lams[0]
        print(f"   gram ridge lambda (fit pair {layers[0]:.0f}->{layers[1]:.0f}): "
              f"1e-3 tr(U)/d = {lam0:.4g}, {r0} restarts; heads quantized onto the f16 grid",
              flush=True)

    # the score trace, with its own .x
    stok, slayer, sids, slogits, _ = load_many([a.score_trace])
    shid = load_x(a.x_traces[-1])
    assert len(shid) == len(stok), f".x records {len(shid)} vs .bin records {len(stok)}"
    slayers = np.unique(slayer)
    assert list(slayers) == list(layers), (
        f"the score trace's layers {slayers[0]}..{slayers[-1]} do not match the fit traces'"
    )
    spos = {int(L): np.flatnonzero(slayer == L) for L in slayers}
    stokl = {int(L): stok[spos[int(L)]] for L in slayers}
    sk = sids.shape[1]
    ntok_score = int(stok[-1]) + 1
    print(f"== score {a.score_trace}: {ntok_score} tokens, k={sk} (hidden input, "
          f"{XD}-wide states)", flush=True)

    print("  pair     @8    @16    @32   carried  recency")
    pairs = 0
    h_tot = [0, 0, 0]
    r_sum = [0.0, 0.0, 0.0]
    uses_tot = 0
    car_tot = 0
    rec_tot = 0
    rec_uses_tot = 0
    for L, Lp in zip(layers[:-1], layers[1:]):
        L, Lp = int(L), int(Lp)
        n = min(len(spos[L]), len(spos[Lp]))
        same = stokl[L][:n] == stokl[Lp][:n]
        X = shid[spos[L]][:n][same]
        true = sids[spos[Lp]][:n][same]
        picks_L = sids[spos[L]][:n][same]
        if len(X) == 0:
            print(f"  {L:3d}->{Lp:<3d}  (no aligned rows)")
            continue
        h = hits_at(X @ heads[(L, Lp)], true)
        r = [100.0 * c / true.size for c in h]
        carried = sum(np.intersect1d(picks_L[i], true[i], assume_unique=True).size
                      for i in range(len(picks_L)))
        rows = spos[Lp]
        tt = stokl[Lp]
        rec_h = rec_u = 0
        for j in range(1, len(rows)):
            if tt[j] == tt[j - 1] + 1:
                rec_h += np.intersect1d(sids[rows[j - 1]], sids[rows[j]],
                                        assume_unique=True).size
                rec_u += sk
        pairs += 1
        uses = true.size
        for i in range(3):
            h_tot[i] += h[i]
            r_sum[i] += r[i]
        uses_tot += uses
        car_tot += carried
        rec_tot += rec_h
        rec_uses_tot += rec_u
        print(f"  {L:3d}->{Lp:<3d}  {r[0]:5.1f}  {r[1]:6.1f}  {r[2]:6.1f}   "
              f"{100.0 * carried / uses:7.1f}  {100.0 * rec_h / rec_u:7.1f}", flush=True)
    if pairs == 0:
        print("  no aligned pairs — nothing scored")
        return 0
    mean_r = [r_sum[i] / pairs for i in range(3)]
    pool_r = [100.0 * h_tot[i] / uses_tot for i in range(3)]
    print(f"  mean over {pairs} pairs      @8 {mean_r[0]:5.1f}  @16 {mean_r[1]:5.1f}  "
          f"@32 {mean_r[2]:5.1f}   carried {100.0 * car_tot / uses_tot:5.1f}  "
          f"recency {100.0 * rec_tot / rec_uses_tot:5.1f}")
    print(f"  pooled (hits over uses) @8 {pool_r[0]:5.1f}  @16 {pool_r[1]:5.1f}  "
          f"@32 {pool_r[2]:5.1f}   carried {100.0 * car_tot / uses_tot:5.1f}  "
          f"recency {100.0 * rec_tot / rec_uses_tot:5.1f}", flush=True)
    return 0


# ── main ──────────────────────────────────────────────────────────────────────────────────────


def main(argv=None):
    ap = argparse.ArgumentParser(description="train and test route predictors on a trace")
    ap.add_argument("--trace", required=False,
                    help="the single-trace mode's trace (required unless --fit-traces is given)")
    ap.add_argument("--train", type=int, default=1000, help="train tokens; the rest are test")
    ap.add_argument("--caps", default="26,64", help="per-layer experts for the cache sim")
    ap.add_argument("--expert-bytes", type=int, default=EXPERT_BYTES_DEFAULT)
    ap.add_argument("--lam", default="auto", help="ridge lambda, or 'auto' (holdout sweep)")
    ap.add_argument(
        "--export-heads",
        default=None,
        help="train one ridge head per layer pair on EVERY trace given (--trace, a "
        "comma-separated list) and write the f32 layout moe.rs parses "
        "(SERVEFOLD_ROUTE_HEADS); --train is ignored and the test window is the last "
        "--test-tokens tokens",
    )
    ap.add_argument(
        "--test-tokens",
        type=int,
        default=400,
        help="held-out tokens for --export-heads, taken from the last trace (default 400)",
    )
    ap.add_argument(
        "--fit-traces",
        nargs="+",
        default=None,
        help="cross-trace mode: fit one layer-ahead head per layer pair on EVERY token of "
        "these traces",
    )
    ap.add_argument(
        "--score-trace",
        default=None,
        help="cross-trace mode: score recall@8/16/32 on every token of this trace, then "
        "replay its decode window through the cache sim with the fitted heads",
    )
    ap.add_argument(
        "--decode-window-from",
        type=int,
        default=0,
        help="the score trace's decode-window start, in derived token ordinals (default 0: "
        "the whole trace is the window)",
    )
    ap.add_argument(
        "--x-traces",
        nargs="+",
        default=None,
        help="the hidden-input arm: one .x hidden-state export per --fit-traces trace plus "
        "the --score-trace trace's own, same order; the layer-ahead head then reads the "
        "layer-L hidden state (gram_ridge_fit's estimator: lambda = 1e-3 tr(U)/d, one "
        "Cholesky solve, lambda restarts, the head quantized onto the f16 grid) instead of "
        "the stored router logits, and the receipt table is cross_trace's own",
    )
    a = ap.parse_args(argv)
    if a.x_traces:
        if not (a.fit_traces and a.score_trace):
            ap.error("--x-traces goes with --fit-traces and --score-trace")
        return hidden_cross_trace(a)
    if a.fit_traces or a.score_trace:
        if not (a.fit_traces and a.score_trace):
            ap.error("--fit-traces and --score-trace go together")
        return cross_trace(a)
    if not a.trace:
        ap.error("--trace is required (or --fit-traces + --score-trace)")
    if a.export_heads:
        return export_heads(a)
    caps = [int(x) for x in a.caps.split(",")]

    tok, layer, ids, logits = load(a.trace)
    nrec = len(tok)
    k = ids.shape[1]
    uses = nrec * k
    layers = np.unique(layer)
    # stored token_index is the logger's own counter (in chat.bin it is shifted by one after
    # the first record), so derive the token ordinal from the grouping rule itself: a record
    # whose layer does not strictly ascend begins a token — the same rule sim.py re-derives.
    restart = np.empty(nrec, bool)
    restart[0] = False
    restart[1:] = layer[1:] <= layer[:-1]
    dtok = np.cumsum(restart)
    ntok = int(dtok[-1]) + 1
    tok = dtok  # every split and alignment below runs on the derived ordinals
    print(f"== {a.trace}: {ntok} derived tokens, {nrec} records, {uses} uses, k={k}, "
          f"layers {layers[0]}..{layers[-1]}; train {a.train} / test {ntok - a.train} tokens",
          flush=True)

    # picks must be the top-k of the logits for the heads to be lossless in their input
    probe = min(200, nrec)
    ok = all(set(np.argsort(-logits[i])[:k]) == set(ids[i]) for i in range(probe))
    print(f"   picks == top-{k} of logits (first {probe} records): {ok}")
    if not ok:
        print("   WARNING: picks are not the logits' top-k; heads see less than the router did")

    # per-layer record indices (file order = token order)
    pos = {int(L): np.flatnonzero(layer == L) for L in layers}
    tokl = {int(L): tok[pos[int(L)]] for L in layers}
    heads_la = {}  # (L, L+1) -> layer-ahead head
    heads_ta = {}  # L -> token-ahead head

    # ── ridge lambda: holdout sweep on the first layer-ahead pair ──
    L0, L1 = int(layers[0]), int(layers[1])
    n = min(len(pos[L0]), len(pos[L1]))
    same = tokl[L0][:n] == tokl[L1][:n]
    Xa, Ya = logits[pos[L0]][:n][same], logits[pos[L1]][:n][same]
    ta = tokl[L0][:n][same]
    tr = ta < a.train
    ntr = int(tr.sum())
    hold = min(100, ntr // 4)
    rows = np.flatnonzero(tr)
    fit_idx, eval_idx = rows[: ntr - hold], rows[ntr - hold:]
    if a.lam == "auto":
        sweep = {}
        for cand in LAMS:
            h = ridge_fit(Xa[fit_idx], Ya[fit_idx], cand)
            sweep[cand] = recall_at(ridge_apply(h, Xa[eval_idx]), ids[pos[L1]][:n][same][eval_idx])[0]
        lam = max(sweep, key=sweep.get)
        print(f"   ridge lambda (holdout {hold} train rows on pair {L0}->{L1}, recall@8): "
              + ", ".join(f"{c}: {v:.1f}%" for c, v in sweep.items()) + f" -> {lam}")
    else:
        lam = float(a.lam)
        print(f"   ridge lambda: {lam}")

    # ── token-ahead: logits_L[t-1] -> logits_L[t]; ridge, pooled, recency floor ──
    print(f"-- token-ahead: ridge per layer, lam={lam}; recency = previous token's picks --",
          flush=True)
    Xtr_all, Ytr_all, ta_rows = [], [], []
    for L in layers:
        L = int(L)
        p = pos[L]
        X, Y = logits[p][:-1], logits[p][1:]
        te = tokl[L][1:] >= a.train
        true_te = ids[p][1:][te]
        head = ridge_fit(X[~te], Y[~te], lam)
        heads_ta[L] = head
        Xtr_all.append(X[~te])
        Ytr_all.append(Y[~te])
        rec = recency_recall(ids[p][:-1][te], true_te)
        ta_rows.append((L, recall_at(ridge_apply(head, X[te]), true_te), rec, true_te, X[te]))
    pool_ta = ridge_fit(np.vstack(Xtr_all), np.vstack(Ytr_all), lam)
    print("  layer  ridge@8  ridge@16  ridge@32   recency@8   pool@8")
    for L, r, rec, true, X in ta_rows:
        p8 = recall_at(ridge_apply(pool_ta, X), true)[0]
        print(f"  {L:5d}  {r[0]:6.1f}  {r[1]:8.1f}  {r[2]:8.1f}   {rec:8.1f}   {p8:6.1f}", flush=True)
    sep_mean = float(np.mean([r[0] for _l, r, _c, _t, _x in ta_rows]))
    pool_mean = float(np.mean([recall_at(ridge_apply(pool_ta, X), true)[0]
                               for _l, _r, _c, true, X in ta_rows]))
    rec_mean = float(np.mean([c for _l, _r, c, _t, _x in ta_rows]))
    win = "POOLED wins" if pool_mean > sep_mean else "SEPARATE heads win"
    print(f"  token-ahead mean recall@8: ridge {sep_mean:.1f}%  pooled {pool_mean:.1f}%  "
          f"recency {rec_mean:.1f}%  -> {win}", flush=True)

    # ── layer-ahead: logits_L -> logits_L+1, same token; per pair and pooled. Secondary: the
    # carried floor is only ~3.1% of picks, so this head must beat that by a wide margin. ──
    print(f"-- layer-ahead: ridge {logits.shape[1]}x{logits.shape[1]} per pair, lam={lam} --",
          flush=True)
    Xtr_all, Ytr_all, la_rows = [], [], []
    for L, Lp in zip(layers[:-1], layers[1:]):
        L, Lp = int(L), int(Lp)
        n = min(len(pos[L]), len(pos[Lp]))
        same = tokl[L][:n] == tokl[Lp][:n]
        X, Y = logits[pos[L]][:n][same], logits[pos[Lp]][:n][same]
        te = tokl[L][:n][same] >= a.train
        true_te = ids[pos[Lp]][:n][same][te]
        head = ridge_fit(X[~te], Y[~te], lam)
        heads_la[(L, Lp)] = head
        Xtr_all.append(X[~te])
        Ytr_all.append(Y[~te])
        la_rows.append((L, Lp, recall_at(ridge_apply(head, X[te]), true_te), true_te, X[te]))
    pool_la = ridge_fit(np.vstack(Xtr_all), np.vstack(Ytr_all), lam)
    print("  pair   sep@8  sep@16  sep@32   pool@8")
    for L, Lp, r, true, X in la_rows:
        p8 = recall_at(ridge_apply(pool_la, X), true)[0]
        print(f"  {L:3d}->{Lp:<3d}  {r[0]:5.1f}  {r[1]:6.1f}  {r[2]:6.1f}   {p8:6.1f}", flush=True)
    sep_mean = float(np.mean([r[0] for _l, _lp, r, _t, _x in la_rows]))
    pool_mean = float(np.mean([recall_at(ridge_apply(pool_la, X), true)[0]
                               for _l, _lp, _r, true, X in la_rows]))
    win = "POOLED wins" if pool_mean > sep_mean else "SEPARATE heads win"
    print(f"  layer-ahead mean recall@8: separate {sep_mean:.1f}%  pooled {pool_mean:.1f}%  "
          f"(carried floor ~3.1% of picks)  -> {win}", flush=True)

    # ── cache simulation on the test window ──
    widx = np.flatnonzero(tok >= a.train)
    nte = int(np.unique(tok[widx]).size)
    expert_bytes = a.expert_bytes
    print(f"-- cache sim: test window {nte} tokens, per-layer LRU, cold at window start --")
    print("  cap   policy             hit%   miss/tok   MB/tok   pf reads/tok   pf MB/tok")
    wtok, wlayer, wids, wlog = tok[widx], layer[widx], ids[widx], logits[widx]
    wpos = {int(L): np.flatnonzero(wlayer == L) for L in layers}
    wtokl = {int(L): wtok[wpos[int(L)]] for L in layers}
    for cap in caps:
        # plain lru + belady (demand only, per layer)
        lru_miss = bel_miss = 0
        for L in layers:
            seq = wids[wpos[int(L)]].ravel().tolist()
            lru_miss += len(seq) - lru_seq(seq, cap)
            bel_miss += len(seq) - belady_seq(seq, cap)
        # layer-ahead: at (t, L-1) prefetch the head's top-8 for (t, L)
        # token-ahead: at (t-1, L) prefetch the head's top-8 for (t, L)
        # recency: the previous token's actual picks
        la_m = ta_m = rec_m = (0, 0, 0)
        for L in layers:
            L = int(L)
            rows = wpos[L]
            picks = wids[rows]
            pf = None
            if (L - 1, L) in heads_la:
                assert (wtokl[L] == wtokl[L - 1]).all(), "layer records misaligned"
                pf = pred_rows(ridge_apply(heads_la[(L - 1, L)], wlog[wpos[L - 1]]), k)
            la_m = tuple(x + y for x, y in zip(la_m, sim_prefetch(picks, pf, cap)))
            pf = None
            if L in heads_ta and len(rows) > 1:
                scores = ridge_apply(heads_ta[L], wlog[rows][:-1])
                pf = [[]] + pred_rows(scores, k)
            ta_m = tuple(x + y for x, y in zip(ta_m, sim_prefetch(picks, pf, cap)))
            pf = None if len(rows) < 2 else [[]] + [picks[j - 1].tolist()
                                                    for j in range(1, len(rows))]
            rec_m = tuple(x + y for x, y in zip(rec_m, sim_prefetch(picks, pf, cap)))
        total_demands = la_m[0]
        for name, misses, pfr in (
            ("lru", lru_miss, 0),
            ("belady", bel_miss, 0),
            ("lru+token-ahead", ta_m[1], ta_m[2]),
            ("lru+recency", rec_m[1], rec_m[2]),
            ("lru+layer-ahead", la_m[1], la_m[2]),
        ):
            mpt = misses / nte
            print(f"  {cap:4d}  {name:17s} {100.0 * (1 - misses / total_demands):5.1f}  "
                  f"{mpt:8.2f}  {mpt * expert_bytes / 1e6:8.1f}   "
                  f"{pfr / nte:10.2f}   {pfr * expert_bytes / nte / 1e6:8.1f}")
    # full-trace plain LRU for continuity with the simulator's numbers (all tokens, cold)
    print("-- plain LRU over the FULL trace (all tokens, cold), for reference --")
    for cap in caps:
        miss = 0
        for L in layers:
            seq = ids[pos[int(L)]].ravel().tolist()
            miss += len(seq) - lru_seq(seq, cap)
        mpt = miss / ntok
        print(f"  {cap:4d}  lru(full {ntok} tok)      "
              f"{100.0 * (1 - miss / uses):5.1f}  {mpt:8.2f}  {mpt * expert_bytes / 1e6:8.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
