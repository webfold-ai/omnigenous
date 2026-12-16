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

def fmt(m, lo, hi, nd=1):
    if m is None:
        return "—"
    if lo is None or hi is None or lo == hi:
        return f"{m:.{nd}f}"
    return f"{m:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    a = ap.parse_args()
    per = load(os.path.join(a.run, "peregrine.rows.jsonl"))
    rows = [r for r in per if r.get("kind") == "row"]
    pins = [r for r in per if r.get("kind") == "pin"]
    loadrow = next((r for r in per if r.get("kind") == "load"), {})
    llama = {}
    for fn in sorted(os.listdir(a.run)):
        if fn.startswith("llama-") and fn.endswith(".rows.jsonl"):
            for r in load(os.path.join(a.run, fn)):
                if r.get("kind") == "row":
                    llama.setdefault(r["label"], []).append(r)
    # the card: peak used over the peregrine phase and over each llama arm
    def vram_peak(logpath, t0=None, t1=None):
        if not os.path.exists(logpath):
            return None
        peak = 0
        for line in open(logpath):
            parts = [p.strip() for p in line.split(",")]
            try:
                used = float(parts[1].split()[0]) if len(parts) > 1 and "MiB" in parts[1] else None
            except ValueError:
                used = None
            if line.startswith("20") and used is None:
                # format: <ts> <used> MiB, <free> MiB, ...
                tok = line.split()
                try:
                    used = float(tok[1])
                except (ValueError, IndexError):
                    used = None
            if used is not None and used > peak:
                peak = used
        return peak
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
    out.append(f"# E3a — the prefill chunk dial on the as-stored qwen4exp path (pass {os.path.basename(a.run)})\n")
    out.append(f"Checkpoint: `{os.path.basename(loadrow.get('gguf', '?'))}` at carrier {loadrow.get('carrier')}, loaded in {loadrow.get('load_s')} s, resident {loadrow.get('rss_mib')} MiB (HWM {loadrow.get('rss_hwm_mib')} MiB); kv cap {loadrow.get('kv_cap')}.\n")
    out.append(f"Auto rule (written before the run): `{loadrow.get('auto_rule')}` → auto arm at C = {loadrow.get('auto_chunk_width')}.\n")
    if union:
        out.append("The pass ran BESIDE the other lanes (owner ruling: the build box is a dedicated test machine): " + ", ".join(f"{n} (peak RSS {r} MiB)" for n, r in sorted(union.items())) + " — the samplers (mem.log, others.log, vram.log in the run directory) hold the 1-15 s record.\n")
    out.append("Definitions: prefill tok/s = prompt tokens / TTFT, where TTFT is the boundary read that yields the first token (the prefill IS the first token's latency here); decode tok/s = (generated − 1) / the steps after it; greedy, thinking off, one slot, a fresh state per run; medians [Q1, Q3] over the repeats; load = /proc/loadavg 1-min before the run.\n")
    out.append("## peregrine (ours)\n")
    out.append("| prompt | arm | C | n | prefill tok/s | TTFT ms | decode tok/s | out tok | strict | load | mem MiB | beside |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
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
            loads = ", ".join(f"{r['load1_before']:.2f}" for r in rs)
            strict = sum(1 for r in rs if r.get("strict_pass"))
            out.append(f"| {n} | {arm} | {rs[0]['chunk']} | {rs[0]['prompt_tokens']} | {fmt(p, plo, phi)} | {fmt(t, tlo, thi, 0)} | {fmt(d, dlo, dhi)} | {rs[0]['out_tokens']} | {strict}/{len(rs)} | {loads} | {rs[0].get('mem_avail_mib_before','?')} | {' / '.join(sorted({beside_names(r) for r in rs if beside_names(r)})) or '—'} |")
    out.append("")
    out.append(f"Peak VRAM over the peregrine phase (nvidia-smi, 1 s): {vram_peak(os.path.join(a.run, 'vram.log'))} MiB used — the chunked read is a CPU path; the card is idle beside it.\n")
    # the pins
    out.append("## The equality pin (first 16 greedy tokens after a chunked prefill = the sequential ones)\n")
    poks = [p for p in pins if p.get("arm") != "seq"]
    ok = sum(1 for p in poks if p.get("equal_first16"))
    out.append(f"{ok}/{len(poks)} chunked runs hold the pin.")
    for n in names:
        seq = [p for p in pins if p.get("arm") == "seq" and p.get("name") == n]
        if seq:
            out.append(f"- {n}: sequential arm repeatable across its repeats: {seq[0].get('identical_first16_across_repeats')}")
        for p in poks:
            if p.get("name") == n:
                out.append(f"  - {n} / {p['arm']} (C={p.get('chunk')}) rep {p.get('repeat')}: first16 {'EQUAL' if p.get('equal_first16') else 'DIFFERS'}; all ids {'equal' if p.get('equal_all_ids') else 'differ'}")
    # the adoption arithmetic at 8K for the auto arm
    out.append("## The pre-registered gate at 8K (auto vs sequential)\n")
    auto_arm = "auto" if "auto" in arms else None
    for n in names:
        if "~8" not in n.split("~")[1][:1] and not n.endswith("~8192") and not n.split("~")[1].startswith("8"):
            continue
        s = by.get((n, "seq"), [])
        z = by.get((n, auto_arm), []) if auto_arm else []
        if not s or not z:
            continue
        sp, _, _ = med_iqr([r["prefill_tok_s"] for r in s]); zp, _, _ = med_iqr([r["prefill_tok_s"] for r in z])
        st, _, _ = med_iqr([r["ttft_ms"] for r in s]); zt, _, _ = med_iqr([r["ttft_ms"] for r in z])
        sd, _, _ = med_iqr([r["decode_tok_s"] for r in s]); zd, _, _ = med_iqr([r["decode_tok_s"] for r in z])
        dp = (zp / sp - 1) * 100 if sp and zp else float("nan")
        dt = (zt / st - 1) * 100 if st and zt else float("nan")
        dd = (zd / sd - 1) * 100 if sd and zd else float("nan")
        pin = all(p.get("equal_first16") for p in poks if p.get("name") == n and p.get("arm") == auto_arm)
        out.append(f"- {n}: prefill {sp:.1f} → {zp:.1f} tok/s ({dp:+.1f} %; needs ≥ +15), TTFT {st:.0f} → {zt:.0f} ms ({dt:+.1f} %; needs ≤ −15), decode {sd:.1f} → {zd:.1f} tok/s ({dd:+.1f} %; needs ≥ −3), pin {'holds' if pin else 'FAILS'} → {'PASS' if (dp >= 15 and dt <= -15 and dd >= -3 and pin) else 'FAIL'}")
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
                loads = ", ".join(f"{r['load1_before']:.2f}" for r in sub)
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
