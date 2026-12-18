#!/usr/bin/env python3
"""item578 — E3a's table from one pass directory (Orca item 578): medians and IQRs over the repeats
per prompt and arm, the load average beside each row, the pin summary, and the pre-registered
adoption arithmetic for the auto arm at 8K against the sequential prefill. Reads the JSON lines the
bench and the llama.cpp client wrote; writes markdown.

  item578-e3a-table.py --run <pass dir>
"""
import argparse, calendar, json, os, statistics, sys, time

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
    """median and quartiles over the repeats; one repeat has no interval, two or three take
    statistics.quantiles' inclusive cut points"""
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None, None
    s = sorted(xs)
    if len(s) == 1:
        return s[0], None, None
    q = statistics.quantiles(s, n=4)
    return statistics.median(s), q[0], q[2]

def pool_desc(loadrow):
    p = loadrow.get("pool")
    if not p:
        return "off (every routed expert on the host)"
    return (f"on, budget {p.get('bytes') or 'the policy default (8 GB)'}, upload share "
            f"{p.get('upload_share') or 'the policy default (1 %)'}, static profile {p.get('profile') or 'none'}")


def fmt(m, lo, hi, nd=1):
    if m is None:
        return "—"
    if lo is None or hi is None or lo == hi:
        return f"{m:.{nd}f}"
    return f"{m:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"

def pin_reading(arm16, ref16, equal):
    """`first16 EQUAL` or `DIFFERS: k of 16 equal, first divergence at index i` from the two id
    arrays the bench records with every pin (index 0 = the boundary token)."""
    if not arm16 or not ref16:
        return f"first16 {'EQUAL' if equal else 'DIFFERS'}"
    k = sum(1 for a, b in zip(arm16, ref16) if a == b)
    div = next((i for i, (a, b) in enumerate(zip(arm16, ref16)) if a != b), None)
    if equal or div is None:
        return f"first16 EQUAL ({k} of 16)"
    return f"first16 DIFFERS: {k} of 16 equal, first divergence at index {div}"


def own_repeat_reading(rows, name, p):
    """The same reading against the sequential run of the chunked run's own repeat, when the pass
    has one (the pre-registered pin's comparator: the sequential prefill of the same prompt)."""
    rep = p.get("repeat")
    seq = next((r for r in rows if r.get("kind") == "row" and r.get("name") == name
                and r.get("arm") == "seq" and r.get("repeat") == rep), None)
    if not seq or seq.get("first16") == p.get("reference_first16"):
        return ""
    return "; against the sequential run of its own repeat: " + pin_reading(
        p.get("arm_first16"), seq["first16"], p.get("arm_first16") == seq["first16"]).replace("first16 ", "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    a = ap.parse_args()
    per = load(os.path.join(a.run, "peregrine.rows.jsonl"))
    rows = [r for r in per if r.get("kind") == "row"]
    pins = [r for r in per if r.get("kind") == "pin"]
    out_note = ""
    if not pins and rows:
        # the bench writes its pin rows at the end; a pass stopped before that keeps its rows, so
        # the pins are derived here from the same fields the bench compares
        names_ = sorted({r["name"] for r in rows})
        for n in names_:
            seq = [r for r in rows if r["name"] == n and r["arm"] == "seq"]
            if not seq:
                continue
            ref = seq[0]
            pins.append({"kind": "pin", "name": n, "arm": "seq", "repeat": "all",
                         "identical_first16_across_repeats": all(r["first16"] == ref["first16"] for r in seq),
                         "reference_first16": ref["first16"], "derived": True})
            for r in rows:
                if r["name"] == n and r["arm"] != "seq":
                    pins.append({"kind": "pin", "name": n, "arm": r["arm"], "chunk": r.get("chunk"),
                                 "repeat": r.get("repeat"), "equal_first16": r["first16"] == ref["first16"],
                                 "equal_all_ids": r["out_ids"] == ref["out_ids"],
                                 "reference_first16": ref["first16"], "arm_first16": r["first16"], "derived": True})
        if pins:
            out_note = "(pins derived from the rows: the pass was stopped before the bench's own pin stage)"
    loadrow = next((r for r in per if r.get("kind") == "load"), {})
    llama = {}
    for fn in sorted(os.listdir(a.run)):
        if fn.startswith("llama-") and fn.endswith(".rows.jsonl"):
            for r in load(os.path.join(a.run, fn)):
                if r.get("kind") == "row":
                    llama.setdefault(r["label"], []).append(r)
    # the card: peak used over the peregrine phase and over each llama arm
    def vram_series(logpath):
        """(epoch s, MiB used) per nvidia-smi sample ('<ts> <used> MiB, <free> MiB, ...')"""
        out = []
        if not os.path.exists(logpath):
            return out
        for line in open(logpath):
            tok = line.split()
            if len(tok) < 3 or not tok[0].startswith("20"):
                continue
            try:
                ts = calendar.timegm(time.strptime(tok[0][:19], "%Y-%m-%dT%H:%M:%S"))
                used = float(tok[1])
            except ValueError:
                continue
            out.append((ts, used))
        return out
    vram = vram_series(os.path.join(a.run, "vram.log"))
    def vram_peak(a0, a1):
        xs = [u for ts, u in vram if a0 - 5 <= ts <= a1 + 5]
        return max(xs) if xs else None
    names = sorted({r["name"] for r in rows}, key=lambda n: (int(n.split("~")[1]), n))

    def beside_names(r):
        out = []
        for e in (r.get("beside_before") or []) + (r.get("beside_after") or []):
            n = e.split(":")[0]
            if n and n not in out:
                out.append(n)
        return ", ".join(out)

    # the others.log the runner wrote: "<ts> name:pid:rssMiB ..." every 15 s
    others_log = []
    ol = os.path.join(a.run, "others.log")
    if os.path.exists(ol):
        for line in open(ol):
            parts = line.split()
            if not parts or not parts[0].startswith("20"):
                continue
            try:
                t0 = time.strptime(parts[0][:19], "%Y-%m-%dT%H:%M:%S")
                ts = time.mktime(time.gmtime(0)) + calendar.timegm(t0)
            except ValueError:
                continue
            for e in parts[1:]:
                f = e.split(":")
                if len(f) == 3:
                    others_log.append((ts, f[0], f[1], int(f[2].replace("MiB", "") or 0)))
    def beside_in_window(a0, a1):
        by = {}
        for ts, n, pid, rss in others_log:
            if a0 - 15 <= ts <= a1 + 15:
                if rss > by.get(n, (None, 0))[1]:
                    by[n] = (pid, rss)
        return ", ".join(f"{n} (pid {p}, {r} MiB)" for n, (p, r) in sorted(by.items()))
    union = {}
    for ts, n, pid, rss in others_log:
        union[n] = max(union.get(n, 0), rss)
    arms = []
    for r in rows:
        if r["arm"] not in arms:
            arms.append(r["arm"])
    out = []
    chains = sorted({r.get("chain", "cpu") for r in rows})
    chain_label = " + ".join(chains)
    out.append(f"# E3a — the prefill chunk dial on the as-stored qwen4exp path, {chain_label} chain (pass {os.path.basename(a.run)})\n")
    out.append(f"Checkpoint: `{os.path.basename(loadrow.get('gguf', '?'))}` at carrier {loadrow.get('carrier')}, loaded in {loadrow.get('load_s')} s, resident {loadrow.get('rss_mib')} MiB (HWM {loadrow.get('rss_hwm_mib')} MiB); kv cap {loadrow.get('kv_cap')}; VRAM expert pool: {pool_desc(loadrow)}.\n")
    out.append(f"Auto rule (written before the run): `{loadrow.get('auto_rule')}` → auto arm at C = {loadrow.get('auto_chunk_width')}.\n")
    if union:
        out.append("The pass ran BESIDE the other lanes (owner ruling: the build box is a dedicated test machine): " + ", ".join(f"{n} (peak RSS {r} MiB)" for n, r in sorted(union.items())) + " — the samplers (mem.log, others.log, vram.log in the run directory) hold the 1-15 s record.\n")
    out.append("Definitions: prefill tok/s = prompt tokens / TTFT, where TTFT is the boundary read that yields the first token (the prefill IS the first token's latency here); decode tok/s = (generated − 1) / the steps after it; greedy, thinking off, one slot, a fresh state per run; medians [Q1, Q3] over the repeats; load = /proc/loadavg 1-min before the run (⚠ = above 24: the ruling's re-run marker — re-run once when it reads lower, the re-run labelled as such); mem MiB = MemAvailable before the run, the floor it was admitted at in brackets (the CPU lane's 8,000, or ITEM578_FLOOR_MIB for a pass run beside other lanes; SwapFree at least 2,000 for every run).\n")
    out.append("## peregrine (ours)\n")
    out.append("| prompt | chain | arm | C | n | prefill tok/s | TTFT ms | decode tok/s | out tok | strict | load | mem MiB (floor) | placement | beside |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    by = {}
    for r in rows:
        by.setdefault((r["name"], r["arm"]), []).append(r)
    for n in names:
        for arm in arms:
            rs = by.get((n, arm), [])
            if not rs:
                continue
            p, plo, phi = med_iqr([r["prefill_tok_s"] for r in rs])
            t, tlo, thi = med_iqr([r["ttft_ms"] for r in rs])
            d, dlo, dhi = med_iqr([r["decode_tok_s"] for r in rs])
            loads = ", ".join(
                f"{float(r['load1_before']):.2f}" + (" ⚠(>24: re-run once when lower)" if float(r['load1_before']) > 24 else "")
                for r in rs if r.get('load1_before') is not None
            )
            strict = sum(1 for r in rs if r.get("strict_pass"))
            placement = (rs[0].get("placement") or "—").replace("|", "/")
            out.append(f"| {n} | {rs[0].get('chain', 'cpu')} | {arm} | {rs[0]['chunk']} | {rs[0]['prompt_tokens']} | {fmt(p, plo, phi)} | {fmt(t, tlo, thi, 0)} | {fmt(d, dlo, dhi)} | {rs[0]['out_tokens']} | {strict}/{len(rs)} | {loads} | {rs[0].get('mem_avail_mib_before','?')} ({rs[0].get('floor_mib', 8000)}) | {placement} | {' / '.join(sorted({beside_names(r) for r in rs if beside_names(r)})) or '—'} |")
    out.append("")
    prow = [r for r in rows if r.get("at_start") and r.get("at_end")]
    if prow:
        vpk = vram_peak(min(r['at_start'] for r in prow), max(r['at_end'] for r in prow))
        if chains == ["cpu"]:
            out.append(f"Peak VRAM over the peregrine rows' window (nvidia-smi, 1 s): {vpk} MiB used — the chunked read is a CPU path; what the card held was the other lanes'.\n")
        else:
            out.append(f"Peak VRAM over the peregrine rows' window (nvidia-smi, 1 s, the card's total): {vpk} MiB used — the device chain's share is the allocator's mark (`[chunk]`/`[stage]` lines in peregrine.stderr). Peak host RSS (VmHWM) is in MiB.\n")
    # the pins
    out.append("## The equality pin (first 16 greedy tokens after a chunked prefill = the sequential ones)\n")
    poks = [p for p in pins if p.get("arm") != "seq"]
    ok = sum(1 for p in poks if p.get("equal_first16"))
    out.append(f"{ok}/{len(poks)} chunked runs hold the pin." + (f" {out_note}" if pins and pins[0].get("derived") else ""))
    for n in names:
        seq = [p for p in pins if p.get("arm") == "seq" and p.get("name") == n]
        if seq:
            out.append(f"- {n}: sequential arm repeatable across its repeats: {seq[0].get('identical_first16_across_repeats')}")
        for p in poks:
            if p.get("name") == n:
                # the pin as the receipts hold it: the count of equal ids and the first divergence,
                # against the bench's reference (the sequential run of repeat 0) AND against the
                # sequential run of the chunked run's OWN repeat — never "all ids differ", which
                # read as every id differing where the bench's `equal_all_ids` meant "not all equal"
                # (Orca item 578: the v0.4.1 receipts share the first 10-13 ids on every run)
                out.append(f"  - {n} / {p['arm']} (C={p.get('chunk')}) rep {p.get('repeat')}: "
                          + pin_reading(p.get("arm_first16"), p.get("reference_first16"),
                                        equal=p.get("equal_first16"))
                          + own_repeat_reading(rows, n, p))
    # the adoption arithmetic at 8K for the auto arm
    out.append("## The pre-registered gate at 8K (auto vs sequential)\n")
    planned = [a["name"] for a in (loadrow.get("arms") or []) if isinstance(a, dict)] or arms
    auto_arm = "auto" if "auto" in planned else None
    for n in names:
        if not n.split("~")[1].startswith("8"):
            continue
        s_ = by.get((n, "seq"), [])
        if not s_:
            out.append(f"- {n}: no sequential row — the gate cannot be read")
            continue
        sp, _, _ = med_iqr([r["prefill_tok_s"] for r in s_]); st, _, _ = med_iqr([r["ttft_ms"] for r in s_]); sd, _, _ = med_iqr([r["decode_tok_s"] for r in s_])
        pin_all = [p for p in poks if p.get("name") == n]
        for arm in arms:
            if arm == "seq":
                continue
            z = by.get((n, arm), [])
            if not z:
                continue
            zp, _, _ = med_iqr([r["prefill_tok_s"] for r in z]); zt, _, _ = med_iqr([r["ttft_ms"] for r in z]); zd, _, _ = med_iqr([r["decode_tok_s"] for r in z])
            dp = (zp / sp - 1) * 100; dt = (zt / st - 1) * 100; dd = (zd / sd - 1) * 100
            pin = all(p.get("equal_first16") for p in pin_all if p.get("arm") == arm)
            verdict = "PASS" if (dp >= 15 and dt <= -15 and dd >= -3 and pin) else "FAIL"
            label = f"{arm}" + (" (= the auto rule's C on this box)" if arm == "64" and auto_arm == "auto" else "")
            out.append(f"- {n} / {label}: prefill {sp:.1f} → {zp:.1f} tok/s ({dp:+.1f} %; needs ≥ +15), TTFT {st:.0f} → {zt:.0f} ms ({dt:+.1f} %; needs ≤ −15), decode {sd:.1f} → {zd:.1f} tok/s ({dd:+.1f} %; needs ≥ −3), pin {'holds' if pin else 'FAILS'} → {verdict}")
        if auto_arm and not by.get((n, auto_arm)):
            out.append(f"- {n} / auto: NOT RUN (the pass was stopped before the auto arm; the rule resolves to C = {loadrow.get('auto_chunk_width')} on this box, so its row would be the C = {loadrow.get('auto_chunk_width')} row's)")
        if len([a for a in planned if a != "seq" and by.get((n, a))]) < len([a for a in planned if a != "seq"]):
            missing = [a for a in planned if a != "seq" and not by.get((n, a))]
            out.append(f"- {n}: arms without a row at this length: {', '.join(missing)} (the pass was stopped; the rows that exist are the record)")
    out.append("")
    # llama.cpp beside
    if llama:
        out.append("## llama.cpp beside (the reference runtime; same GGUF files, same rendered prompts, raw completions)\n")
        out.append("| prompt | arm | n (server) | prefill tok/s (TTFT) | TTFT ms | server pp tok/s | server tg tok/s | out tok | stop | load | beside (sampler window) |")
        out.append("|---|---|---|---|---|---|---|---|---|---|---|")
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
                wins = [beside_in_window(r.get("at_start", 0), r.get("at_end", 0)) for r in sub if r.get("at_start")]
                out.append(f"| {n} | {label} | {sub[0].get('prompt_tokens_server')} | {fmt(p, plo, phi)} | {fmt(t, tlo, thi, 0)} | {fmt(pp, None, None)} | {fmt(tg, None, None)} | {sub[0].get('out_tokens')} | {sub[0].get('stop_type')} | {loads} | {' / '.join(sorted(set(w for w in wins if w))) or '—'} |")
        for label in llama:
            lp = os.path.join(a.run, f"llama-{label}.server.log")
            if os.path.exists(lp):
                keep = [l.strip() for l in open(lp, errors="replace") if ("offloaded" in l or "CUDA0 model buffer" in l or "n_ctx" in l or "ubatch" in l or "n_batch" in l)][:8]
                out.append(f"\n{label} server: " + " · ".join(k[:140] for k in keep))
        out.append("")
    print("\n".join(out))

if __name__ == "__main__":
    main()
