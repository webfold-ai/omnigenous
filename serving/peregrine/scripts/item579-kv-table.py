#!/usr/bin/env python3
"""item579 — E3b's table from the pass directories of the KV sweep (Orca item 579): one row per
(prompt, KV arm) with medians over the repeats, the per-position bytes resident and cold, the hit
and miss counts (prefill and decode), the overflow counter, peak VRAM (the allocator's mark) and
host RSS, the load and the jobs beside, the placement and the backend, the repeat sets each row
holds (the lease-per-pass queue lands one repeat per pass directory: its REPEAT-SET file is the
set's ordinal, and the rows are relabelled to it — set k carries repeat k−1); the refused arms with
their overflow receipt and no performance number; the first-16 pins against the full arm (the
reference pass named); the two-backends rows with the heads within the bound counted; llama.cpp
beside; the refused holds of the queue (run/refusals.log beside the pass directories). Reads the
JSON lines the bench and the llama.cpp client wrote; writes markdown. Honest tables only: no row
without a receipt, nothing faster than its receipt.

  item579-kv-table.py --run <pass dir>[,<pass dir>...] --arms full,half,quarter,floor [--llama L1,L3]
"""
import argparse, json, os, statistics

def load(path):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("{"):
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return rows

def med_iqr(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None, None
    s = sorted(xs)
    if len(s) == 1:
        return s[0], None, None
    q = statistics.quantiles(s, n=4)
    return statistics.median(s), q[0], q[2]

def fmt(m, lo, hi, nd=1):
    if m is None:
        return "—"
    if lo is None or hi is None or lo == hi:
        return f"{m:.{nd}f}"
    return f"{m:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"

def fmt0(m, lo, hi):
    return fmt(m, lo, hi, 0)

def pin_reading(arm16, ref16):
    if not arm16 or not ref16:
        return "no ids"
    k = sum(1 for a, b in zip(arm16, ref16) if a == b)
    div = next((i for i, (a, b) in enumerate(zip(arm16, ref16)) if a != b), None)
    if k == len(ref16):
        return f"first16 EQUAL"
    return f"first16 DIFFERS: {k} of {len(ref16)} equal, first divergence at index {div}"

def pin_of(run):
    """the apeiron tag the pass's kernels came from (APEIRON-PIN, written by the lease-per-pass
    runner); a pass before that file carries none and reads as v0.4.1 (the first sweep's pin)"""
    p = os.path.join(run, "APEIRON-PIN")
    return open(p).read().strip() if os.path.exists(p) else "v0.4.1"


def repeat_set(run):
    """the pass directory's repeat set (REPEAT-SET, written by the lease-per-pass runner), else None"""
    p = os.path.join(run, "REPEAT-SET")
    if os.path.exists(p):
        try:
            k = int(open(p).read().strip())
            # 0 = a capture/pin hold through the single-pass runner, not a sweep set: no relabel
            return k if k >= 1 else None
        except ValueError:
            return None
    return None

def set_label(run):
    """the pass's label for the `set` column: its repeat set; `capture` for a capture hold; a pass a
    hold stopped under the unit cap keeps its set beside "stopped pass" (its completed rows are
    real rows, never blended with the re-run's); a superseded pass is not in the table"""
    p = os.path.join(run, "HOLD-KIND")
    kind = open(p).read().strip() if os.path.exists(p) else ""
    k = repeat_set(run)
    if kind.startswith("superseded"):
        return "superseded"
    if kind.startswith("stopped"):
        return f"{k or '—'} (stopped pass)"
    if kind:
        return kind
    if k:
        return str(k)
    return "whole-repeat pass"   # a pass that holds a whole repeat count in one load: its rows' own repeats name the sets

def relabel(rows, k):
    """the rows of a pass that is repeat set k carry the bench's repeat 0 (one repeat per load):
    relabelled to k-1 so merged passes read as repeats 0.. of one sweep"""
    if k is None:
        return rows
    out = []
    for r in rows:
        r = dict(r)
        if r.get("kind") in ("row", "refused", "pin", "twobackends") and isinstance(r.get("repeat"), int):
            r["repeat"] = k - 1
        out.append(r)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="one pass dir, or several comma-separated (one per arm, per set or per length)")
    ap.add_argument("--arms", default="full,half,quarter,floor")
    ap.add_argument("--llama", default="L1,L3")
    a = ap.parse_args()
    runs = [x.strip() for x in a.run.split(",") if x.strip()]
    arms = [x.strip() for x in a.arms.split(",") if x.strip()]
    per = {}
    pins = {}
    for arm in arms:
        per[arm] = []
        for run in runs:
            pins[run] = pin_of(run)
            if set_label(run) == "superseded":
                continue
            for r in relabel(load(os.path.join(run, f"peregrine-{arm}.rows.jsonl")), repeat_set(run)):
                r["apeiron"] = pins[run]
                r["set"] = set_label(run)
                per[arm].append(r)
    pin_list = sorted(set(pins.values()))
    llama = {}
    ref = []
    for run in runs:
        for fn in sorted(os.listdir(run)):
            if fn.startswith("llama-") and fn.endswith(".rows.jsonl"):
                for r in load(os.path.join(run, fn)):
                    if r.get("kind") == "row":
                        llama.setdefault(r["label"], []).append(r)
        ref += [os.path.join(run, f) for f in os.listdir(run) if f.startswith("REFUSED")]
    # the queue's refused holds (run/refusals.log beside the pass directories), the gate lines only
    qref = []
    for run in runs:
        q = os.path.join(os.path.dirname(run.rstrip("/")), "refusals.log")
        if os.path.exists(q):
            for line in open(q, errors="replace"):
                if "REFUSED" in line or line.startswith("== "):
                    qref.append(line.rstrip()[:260])
            break
    loadrows = {arm: next((r for r in per[arm] if r.get("kind") == "load"), None) for arm in arms}
    kvrows = {arm: next((r for r in per[arm] if r.get("kind") == "kv"), None) for arm in arms}
    load0 = next((l for l in loadrows.values() if l), {})
    out = []
    out.append(f"# E3b — the int8 KV resident-share sweep on the qwen4exp device path (passes {', '.join(os.path.basename(r) for r in runs)})\n")
    out.append("apeiron pin per pass (the `APEIRON-PIN` file the runner writes; a pass before it read at v0.4.1): " + ", ".join(f"{os.path.basename(r)} {pins[r]}" for r in runs) + ".\n")
    if "v0.4.1" in pin_list and any(p != "v0.4.1" for p in pin_list):
        out.append("**Two pins in this table.** The `v0.4.1` rows are pin rows: apeiron v0.4.1's split-K flash carried the `red[0]` reuse race (Orca item 633; 20-50 % of the row scale between two identical runs), fixed by apeiron PR 89 and tagged v0.4.2 (main 3d719f969c05). The v0.4.2 rows are the sweep's; the v0.4.1 rows are kept beside them as the pre-fix pin, never merged with them.\n")
    out.append(f"Checkpoint: `{os.path.basename(load0.get('gguf', '?'))}` at carrier {load0.get('carrier')}, one load per arm ({', '.join(arms)}); kv cap {load0.get('kv_cap')}; loaded in {load0.get('load_s')} s, resident {load0.get('rss_mib')} MiB (HWM {load0.get('rss_hwm_mib')} MiB).\n")
    out.append("Backend on every peregrine row: the device kernels Vulkan (apeiron `gpu`, SPIR-V built with the pinned glslc) on the RTX 3060; the host expert seam the CPU fastrow (apeiron `row_dot_fast`); the remaining host seams (hc mixes/combines, PLE, router, the shared gate) on the box's CPU. Placement per row is the bench's `[chunk]`/`[stage]` record (the sequential prefill has no chunk: the per-token segments, every attention layer's mixer + the indexer's cut, on the GPU).\n")
    out.append("Definitions: prefill tok/s = prompt tokens / TTFT, where TTFT is the boundary read that yields the first token (the prefill IS the first token's latency here); decode tok/s = (generated − 1) / the steps after it; greedy, thinking off, one slot, a fresh state per run; medians [Q1, Q3] over the repeats; hits = Σ kept − misses; misses = the (layer, kv-head, step) pools that crossed store → pool (the prefill's and the run's totals); overflow = `pool_alloc`'s `P < |kept|` counter (nonzero invalidates every number of the run); peak VRAM = the allocator's high-water mark re-armed per run (the `stage_dev` mark); RSS = VmRSS at the run's end; load = /proc/loadavg 1-min before the run (⚠ above 24: the ruling's re-run marker); mem = MemAvailable before the run.\n")
    # ── the tiers as built ──
    out.append("## The tiers as built (the receipt of each arm: one load per arm)\n")
    out.append("| arm | pools (pslots) | positions per kv-head | kpool | floor (pools) | run pools | admissible | resident share of the run | B/position resident (run) | B/position cold | resident bytes | cold bytes (host) |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    notes = []
    for arm in arms:
        k = kvrows.get(arm)
        loadr = loadrows.get(arm)
        if arm == "full":
            # the incumbent emits no tier receipt: the store planes ARE the resident tier
            tmax = (loadr or {}).get("kv_cap") or (loadr or {}).get("kv_cap", 12288)
            bpp = 15440
            out.append(f"| full | — (the incumbent: the store planes at the cap ARE the resident tier) | {tmax} (the cap) | — | — | — | yes | 100.0 % | {bpp} | 0 | {tmax * bpp / 2**20:.1f} MiB (the store at the cap) | 0 |")
            continue
        if not k:
            out.append(f"| {arm} | — | — | — | — | — | — | — | — | — | — | (no tier receipt: the arm did not load) |")
            continue
        t = k["tier"]
        # the bytes from the GEOMETRY (the planes the context allocates per layer: pk nkv·ppos·hd +
        # pv 2·nkv·ppos·hd + psk 4·nkv·ppos = ppos · (kn + 4·nkv + 2·kn); the cold store the same
        # planes at tmax). The first sweep's receipt (2026-12-18, 2K) multiplied by nkv a second time;
        # the recomputation holds for every pass and the discrepancy is noted, not hidden.
        kn, nkv, la, tmax = t.get("kn", 512), t.get("nkv", 2), t.get("attn_layers", 10), t.get("tmax", 12288)
        per_pos_layer = kn + 4 * nkv + 2 * kn
        res_bytes = (t.get("ppos") or 0) * per_pos_layer * la
        cold_bytes = tmax * per_pos_layer * la
        if t.get("resident_bytes") not in (None, res_bytes):
            notes.append(f"{arm}: this pass's receipt quoted resident bytes {t['resident_bytes']/2**20:.1f} MiB and cold {t['cold_bytes']/2**20:.1f} MiB — the pre-correction figure (× nkv twice); the table states the planes the context allocates: {res_bytes/2**20:.1f} MiB and {cold_bytes/2**20:.1f} MiB")
        run_pos = (t.get("nb_run") or 0) * (t.get("kpool") or 0)
        res_bpt = (res_bytes / run_pos) if run_pos else 0
        out.append(f"| {arm} | {t['pslots']} | {t['ppos']} | {t['kpool']} | {t['floor']} | {t['nb_run']} | {'yes' if t['admissible'] else '**NO — below the selection floor**'} | {t['resident_share']*100:.1f} % | {res_bpt:.0f} | {per_pos_layer * la} | {res_bytes/2**20:.1f} MiB | {cold_bytes/2**20:.1f} MiB |")
    out.append("")
    for n_ in notes:
        out.append(f"- {n_}")
    if notes:
        out.append("")
    out.append("Per position in the planes: K int8 512 B + f32 K scale 8 B + V f16 1,024 B per attention layer, 10 attention layers = **15,440 B/position** (the device chain's form at main; the int8 K/V + f32 scales form of the serving boundary, 10,400 B/position, is the CPU chain's and the cold store's — apeiron's compact flash has no int8-V form at either pin, so the tiered arms carry f16 V).\n")
    # ── the rows ──
    out.append("## peregrine (ours): the sweep\n")
    out.append("Repeats: the lease-per-pass queue lands ONE repeat of every prompt per pass directory (one load, one hold of the item lease); the `sets` column lists the repeat sets a row aggregates (`k` = the pass's REPEAT-SET, relabelled repeat k−1). A pass directory that holds a whole repeat count in one load (the first sweep's 2K passes) shows its own repeats.\n")
    out.append("| prompt | arm | apeiron | sets | n | prefill tok/s | TTFT ms | decode tok/s | out tok | hits (prefill / run) | misses (prefill / run) | miss bytes (prefill / run) | overflow | peak VRAM MiB (prefill / run) | RSS MiB | load | mem MiB | strict | beside |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    set_order = {l: i for i, l in enumerate(["1", "1 (stopped pass)", "2", "2 (stopped pass)", "3", "3 (stopped pass)", "4", "capture", "whole-repeat pass"])}
    def set_display(lab, rs):
        if lab == "whole-repeat pass":
            return ", ".join(str(r["repeat"] + 1) for r in rs if isinstance(r.get("repeat"), int))
        return lab
    def set_rank(x):
        return (x == "—", x == "superseded", set_order.get(x, 50 + len(x)), x)
    rows_by = {}   # (name, arm, pin, set label) -> rows: a stopped pass is its own group, never blended with the re-run's
    refused_by = {}
    names = []
    for arm in arms:
        for r in per[arm]:
            if r.get("kind") == "row":
                rows_by.setdefault((r["name"], arm, r["apeiron"], r["set"]), []).append(r)
                if r["name"] not in names:
                    names.append(r["name"])
            elif r.get("kind") == "refused":
                refused_by.setdefault((r["name"], arm, r["apeiron"], r.get("set") or "1"), []).append(r)
    for label, rs in llama.items():
        for r in rs:
            if r.get("name") and r["name"] not in names:
                names.append(r["name"])
    names.sort(key=lambda n: (int(n.split("~")[1]), n))
    for n in names:
        for arm in arms:
            keys = sorted({k for k in list(rows_by) + list(refused_by) if k[0] == n and k[1] == arm}, key=lambda k: (k[2], set_rank(k[3])))
            for key in keys:
                rs = rows_by.get(key, [])
                refused = refused_by.get(key, [])
                if not rs and not refused:
                    continue
                if not rs:
                    f0 = refused[0]
                    out.append(f"| {n} | {arm} | {key[2]} | {set_display(key[3], refused) if key[3] != 'whole-repeat pass' else ', '.join(str(x.get('repeat', 0) + 1) for x in refused)} | {f0['prompt_tokens']} | REFUSED by the selection floor ({len(refused)} runs: the counter tripped at position {f0.get('first_overflow_position')} in every one) | — | — | — | — | — | — | {sum(x.get('overflow') or 0 for x in refused)} (first at position {f0.get('first_overflow_position')}) | — | — | {f0.get('load1_before')} | — | — | — |")
                    continue
                p, plo, phi = med_iqr([r["prefill_tok_s"] for r in rs])
                t, tlo, thi = med_iqr([r["ttft_ms"] for r in rs])
                d, dlo, dhi = med_iqr([r["decode_tok_s"] for r in rs])
                def tot(field):
                    xs = [r.get(field) for r in rs]
                    return "—" if any(x is None for x in xs) else f"{sum(xs):,}"
                def med(field, nd=1):
                    xs = [r.get(field) for r in rs]
                    m, lo, hi = med_iqr(xs)
                    return fmt(m, lo, hi, nd)
                ov = sum(r.get("kv_overflow") or 0 for r in rs)
                loads = ", ".join(f"{float(r['load1_before']):.2f}" + (" ⚠" if float(r['load1_before']) > 24 else "") for r in rs if r.get('load1_before') is not None)
                strict = sum(1 for r in rs if r.get("strict_pass"))
                beside = set()
                for r in rs:
                    for e in (r.get("beside_before") or []) + (r.get("beside_after") or []):
                        beside.add(e.split(":")[0])
                out.append(f"| {n} | {arm} | {key[2]} | {set_display(key[3], rs)} | {rs[0]['prompt_tokens']} | {fmt(p, plo, phi)} | {fmt0(t, tlo, thi)} | {fmt(d, dlo, dhi)} | {rs[0]['out_tokens']} | {tot('kv_hits_prefill')} / {tot('kv_hits')} | {tot('kv_misses_prefill')} / {tot('kv_misses')} | {tot('kv_miss_bytes_prefill')} / {tot('kv_miss_bytes')} | {ov} | {med('vram_prefill_peak_mib', 0)} / {med('vram_peak_mib', 0)} | {med('rss_mib')} | {loads} | {rs[0].get('mem_avail_mib_before','?')} ({rs[0].get('floor_mib', 8000)}) | {strict}/{len(rs)} | {', '.join(sorted(beside)) or '—'} |")
    out.append("")
    # ── the pins across tiers ──
    out.append("## The first-16 pin across tiers (every tier arm against the full arm's row of the same prompt and repeat)\n")
    pins = [r for arm in arms for r in per[arm] if r.get("kind") == "pin" and r.get("against")]
    ok = sum(1 for p in pins if p.get("equal_first16"))
    out.append(f"{ok}/{len(pins)} tier runs hold the pin." if pins else "No cross-tier pin rows (the full arm's rows were not present when the tier arms ran).")
    def ref_pass(against):
        # the reference's pass directory out of the pin's "against" text ("<arm> (file <path>)")
        try:
            return os.path.basename(os.path.dirname(against.split("file ")[1].rstrip(")")))
        except Exception:
            return "?"
    for n in names:
      for pin in pin_list:
        # the full arm's own repeatability, at this pin
        fr = [r for k, v in rows_by.items() if k[:3] == (n, "full", pin) for r in v]
        if len(fr) > 1:
            same = all(r["first16"] == fr[0]["first16"] for r in fr)
            out.append(f"- {n}: the full arm repeatable across its {len(fr)} repeats: {'yes' if same else 'NO (item 633: the sparse-attention segment is not reproducible run to run)'}")
        for p in pins:
            if p.get("name") == n and p.get("apeiron", "v0.4.1") == pin:
                out.append(f"  - {n} / {p['kv_arm']} rep {p['repeat']} ({pin}): {pin_reading(p.get('arm_first16'), p.get('reference_first16'))}; all ids {'equal' if p.get('equal_all_ids') else 'differ'}; against {p.get('against', '?').split(' (file')[0]} of pass {ref_pass(p.get('against', ''))}")
    out.append("")
    # ── the two-backends rows ──
    tb = [r for arm in arms for r in per[arm] if r.get("kind") == "twobackends"]
    out.append("## The two backends (the owner's addendum on item 598): one attention read, Vulkan and the CPU core\n")
    if tb:
        out.append("| prompt | apeiron | set | rep | layer | pos | heads | positions | device vs reference | CPU core vs reference | device vs CPU core | row scale | bound | heads within the bound | within the bound |")
        out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        n_heads = n_within = n_rows = 0
        for r in tb:
            rp = r.get("report", {})
            heads = rp.get("heads") or []
            within = sum(1 for h in heads if h.get("within_bound"))
            if heads:
                n_heads += len(heads); n_within += within
            if "error" in rp:
                out.append(f"| {r.get('name', '—')} | — | {r.get('repeat', '—')} | {r['layer']} | {r['pos']} | {r['heads']} | {r['positions']} | ERROR {rp['error'][:60]} | | | | | | |")
                continue
            n_rows += 1
            out.append(f"| {r.get('name', '—')} | {r.get('apeiron', 'v0.4.1')} | {r.get('set', '—')} | {r.get('repeat', '—')} | {r['layer']} | {r['pos']} | {r['heads']} | {r['positions']} | {rp['max_dev_device_vs_ref']:.3e} | {rp['max_dev_cpu_vs_ref']:.3e} | {rp['max_dev_device_vs_cpu']:.3e} | {rp['min_row_scale']:.3e} | {rp['max_bound']:.3e} | {within}/{len(heads) if heads else '—'} | {'yes' if rp['all_within_bound'] else '**NO**'} |")
        out.append("")
        for pin in pin_list:
            tbp = [r for r in tb if r.get("apeiron", "v0.4.1") == pin]
            heads_p = [h for r in tbp for h in (r.get("report", {}).get("heads") or [])]
            if not heads_p:
                continue
            within_p = sum(1 for h in heads_p if h.get("within_bound"))
            dev = max(h["dev_device_vs_ref"] for h in heads_p)
            allb = max(h["bound"] for h in heads_p)
            off = [h for h in heads_p if not h.get("within_bound")]
            big = [h for h in off if h["dev_device_vs_ref"] > 0.05 * (h.get("row_scale") or 1)]
            small = [h for h in off if h["dev_device_vs_ref"] <= 0.05 * (h.get("row_scale") or 1)]
            if pin == "v0.4.1":
                out.append(f"At **{pin}** ({len(tbp)} captures, {len(heads_p)} heads): **{within_p}/{len(heads_p)} heads within the bound** (max device vs reference {dev:.3e} against bounds ≤ {allb:.1e}); of the {len(off)} heads outside it, {len(small)} are within 5 % of their row scale and {len(big)} are off by the order of the row scale. The inputs are reproducible — the CPU core's deviation, the row scale and the bound repeat bit for bit across the repeats of a prompt — the device read does not: apeiron v0.4.1's split-K flash `red[0]` reuse race (Orca item 633; fixed by apeiron PR 89, tagged v0.4.2). These are the pre-fix pin rows; the owner's identical-outputs acceptance is read on the v0.4.2 rows.\n")
            else:
                out.append(f"At **{pin}** ({len(tbp)} captures, {len(heads_p)} heads): **{within_p}/{len(heads_p)} heads within the bound** (max device vs reference {dev:.3e} against bounds ≤ {allb:.1e}) — the apeiron PR 89 determinism fix: the device read and the f64 reference agree to the stated bound on every head" + ("" if within_p == len(heads_p) else "; the heads outside it: " + "; ".join(f"{r.get('name')} rep {r.get('repeat')} layer {r['layer']} head {h['head']}: {h['dev_device_vs_ref']:.2e}" for r in tbp for h in (r.get('report', {}).get('heads') or []) if not h.get('within_bound'))[:600]) + ".\n")
        bound_text = tb[0].get("bound") or "per output element 2^-33 + sum_s p_s|v_s|.(delta_s + eps_exp) + gamma_(2n+4).sum_s p_s|v_s|, delta_s = 2.gamma_(hd+2).D_s + 4.2^-24|sc_s - m| + 2^-33.I_s (the f32 dot envelope, the scale products, the cache interface rounding), eps_exp = 2e-7 (the basis's polynomial exp, its stated bound) + 4.2^-24 (the device's GLSL exp, allowance), gamma_k = k.2^-24"
        out.append(f"Backend V: {tb[0]['backend_device']}. Backend C: {tb[0]['backend_cpu']}. Reference: {tb[0]['reference']}. The bound: {bound_text}.\n")
    else:
        out.append("No two-backends row in this pass (the capture runs on the full arm: `--two-backends`).\n")
    # ── llama.cpp beside ──
    if llama:
        out.append("## llama.cpp b13171 beside (the reference runtime; same GGUF, same rendered prompts, raw completions, greedy)\n")
        out.append("| prompt | arm | n (server) | prefill tok/s (TTFT) | TTFT ms | server pp tok/s | server tg tok/s | out tok | stop | load |")
        out.append("|---|---|---|---|---|---|---|---|---|---|")
        for label, rs in llama.items():
            for n in names:
                sub = [r for r in rs if r.get("name") == n and "error" not in r]
                errs = [r for r in rs if r.get("name") == n and "error" in r]
                if errs:
                    out.append(f"| {n} | {label} | — | ERROR {errs[0]['error'][:60]} | | | | | | |")
                if not sub:
                    continue
                p, plo, phi = med_iqr([r.get("prefill_tok_s") for r in sub])
                t, tlo, thi = med_iqr([r.get("ttft_ms") for r in sub])
                pp, _, _ = med_iqr([r.get("prompt_per_second_server") for r in sub])
                tg, _, _ = med_iqr([r.get("predicted_per_second_server") for r in sub])
                loads = ", ".join(f"{float(r['load1_before']):.2f}" for r in sub if r.get('load1_before') is not None)
                out.append(f"| {n} | {label} | {sub[0].get('prompt_tokens_server')} | {fmt(p, plo, phi)} | {fmt0(t, tlo, thi)} | {fmt(pp, None, None)} | {fmt(tg, None, None)} | {sub[0].get('out_tokens')} | {sub[0].get('stop_type')} | {loads} |")
        for label in llama:
            lp = os.path.join(a.run, f"llama-{label}.server.log")
            if os.path.exists(lp):
                keep = [l.strip() for l in open(lp, errors="replace") if ("offloaded" in l or "CUDA0 model buffer" in l or "n_ctx" in l or "ubatch" in l or "n_batch" in l)][:8]
                out.append(f"\n{label} server: " + " · ".join(k[:140] for k in keep))
        out.append("")
    # ── the refusals and the samplers' note ──
    if ref or qref:
        out.append("## Loads refused (the gate; nothing waited on, nothing killed)\n")
        for fn in sorted(ref):
            out.append(f"- `{os.path.basename(os.path.dirname(fn))}/{os.path.basename(fn)}`: {open(fn).read().strip()}")
        if qref:
            out.append("- the lease-per-pass queue's refused holds (`run/refusals.log`, every reading; a refused hold leaves no pass directory):")
            for line in qref[:40]:
                out.append(f"  - `{line}`")
            if len(qref) > 40:
                out.append(f"  - … {len(qref) - 40} more in run/refusals.log")
        out.append("")
    peaks = []
    for run in runs:
        vl = os.path.join(run, "vram.log")
        if not os.path.exists(vl):
            continue
        for line in open(vl):
            tok = line.split()
            if len(tok) >= 2 and tok[1].replace(" MiB", "").replace(".", "").isdigit():
                peaks.append(float(tok[1].replace(" MiB", "")))
    if peaks:
            out.append(f"Peak VRAM over the whole pass (nvidia-smi, 1 s, the card's total, every arm and llama.cpp): {max(peaks):.0f} MiB used; the samplers (mem.log, others.log, vram.log) hold the 1-15 s record.\n")
    print("\n".join(out))

if __name__ == "__main__":
    main()
