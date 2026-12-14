#!/usr/bin/env python3
"""item523 — summarize the ZAYA1 native bench receipts (JSONL rows + samplers) into one JSON.
Operately benchmark-qwen4-gsq-rco-2-GHqEBlVnjBQifCMXRHEP5Y (Orca item 523). Read-only except for
the summary it writes next to the receipts. ITEM523_WORK names the private work directory."""
import glob, json, os, statistics, sys

if not os.environ.get("ITEM523_WORK"):
    sys.exit("ITEM523_WORK must name the private work directory")
R = os.path.join(os.environ["ITEM523_WORK"], "zaya-native")
out = {"operately": "benchmark-qwen4-gsq-rco-2-GHqEBlVnjBQifCMXRHEP5Y", "runs": {}}
for mode in ("gpu", "cpu"):
    jl = [f for f in sorted(glob.glob(f"{R}/bench-{mode}-2*.jsonl")) if "selftest" not in f]
    if not jl:
        continue
    rows = [json.loads(l) for l in open(jl[-1]) if l.strip()]
    tag = jl[-1][:-6]
    run = {"receipt": jl[-1], "rows": [], "by_fixture": {}}
    fixtures = {}
    for r in rows:
        if r.get("kind"):
            row = {k: r.get(k) for k in ("kind", "name", "repeat", "prompt_tokens", "out_tokens",
                                          "decode_steps", "stopped_eos", "prefill_chunk", "prefill_s",
                                          "decode_s", "ttft_ms", "first_visible_ms", "decode_step_ms_median",
                                          "decode_step_ms_max", "strict_pass", "strict_diag", "answer_visible")}
            row["prefill_tok_s"] = r.get("prefill_tok_s")
            row["decode_tok_s"] = r.get("decode_tok_s")
            row["answer_visible"] = (row["answer_visible"] or "")[:160]
            run["rows"].append(row)
            fixtures.setdefault(f'{r["kind"]}:{r["name"]}', []).append(r)
        elif r.get("stage") == "done":
            run["done"] = {k: r.get(k) for k in ("backend", "repeats", "strict_passes", "max_new", "chunk",
                                                 "hwm_kib", "rss_kib", "cache_bytes", "round_trips_total")}
    for name, rs in fixtures.items():
        dec = [x["decode_tok_s"] for x in rs if x.get("decode_tok_s")]
        pp = [x["prefill_tok_s"] for x in rs if x.get("prefill_tok_s")]
        run["by_fixture"][name] = {
            "prompt_tokens": [x["prompt_tokens"] for x in rs],
            "out_tokens": [x["out_tokens"] for x in rs],
            "early_eos": [x["stopped_eos"] for x in rs],
            "decode_tok_s": dec, "decode_tok_s_median": statistics.median(dec) if dec else None,
            "prefill_tok_s": pp, "prefill_tok_s_median": statistics.median(pp) if pp else None,
            "ttft_ms": [x["ttft_ms"] for x in rs],
            "first_visible_ms": [x["first_visible_ms"] for x in rs],
            "decode_step_ms_median": [x["decode_step_ms_median"] for x in rs],
            "strict_pass": [x["strict_pass"] for x in rs],
        }
    # samplers
    try:
        used, free, temp, power, reasons = [], [], [], [], set()
        for line in open(tag + ".vram"):
            parts = [p.strip() for p in line.strip().split(",")]
            if len(parts) < 8:
                continue
            used.append(int(parts[1].split()[0])); free.append(int(parts[2].split()[0]))
            temp.append(int(parts[3])); power.append(float(parts[4].split()[0])); reasons.add(parts[7])
        run["vram"] = {"peak_used_mib": max(used), "min_free_mib": min(free), "max_temp_c": max(temp),
                       "max_power_w": max(power), "throttle_reasons_seen": sorted(reasons), "samples": len(used)}
    except Exception as e:
        run["vram"] = {"error": str(e)}
    try:
        mem, root, load = [], [], []
        for line in open(tag + ".mem"):
            kv = dict(p.split("=") for p in line.split()[1:] if "=" in p)
            mem.append(int(kv["mem_mib"])); root.append(int(kv["root_mib"])); load.append(float(kv["load"]))
        run["host"] = {"min_mem_available_mib": min(mem), "min_root_free_mib": min(root), "max_load1": max(load), "samples": len(mem)}
    except Exception as e:
        run["host"] = {"error": str(e)}
    for st in ("selftest-cpu", "selftest-gpu"):
        try:
            run[st] = [json.loads(l) for l in open(f"{tag}.{st}.jsonl") if l.strip()]
        except Exception:
            pass
    out["runs"][mode] = run
# the artifact
st = json.load(open(glob.glob(os.path.join(R, "artifact", "*.state.json"))[0]))
m = st["manifest"]
out["artifact"] = {
    "path": os.path.join(R, "artifact", "zaya1-8B-67d34da515b30409ee8daa67c3605c4402d03f6f-q4.zq4"),
    "sha256_file": "00647f3c88cbbe5c9d06a7ee41270c615731f474f75f957c672fde1c981a3deb",
    "bytes": st["data_end"], "base": f'{m["base"]["repo"]}@{m["base"]["revision"]}',
    "converter": m["converter"], "totals": m["totals"],
    "q4_bits_per_weight": 8 * m["totals"]["bytes_q4"] / m["totals"]["params_q4"],
    "tensors": len(m["tensors"]),
    "charts": sum(1 for t in m["tensors"] if t["kind"] == "q4"),
    "layout_check": {"all_rows": all(t["check"]["rows"] == t["shape"][0] for t in m["tensors"] if t.get("check")),
                     "max_abs_err": max(t["check"]["max_abs_err"] for t in m["tensors"] if t.get("check")),
                     "max_rel_rms": max(t["check"]["rel_rms"] for t in m["tensors"] if t.get("check")),
                     "flat_blocks": sum(t["check"]["flat_blocks"] for t in m["tensors"] if t.get("check"))},
}
json.dump(out, open(f"{R}/zaya-native-summary.json", "w"), indent=1)
print(json.dumps({"gpu": out["runs"].get("gpu", {}).get("by_fixture"), "cpu": out["runs"].get("cpu", {}).get("by_fixture"),
                  "gpu_vram": out["runs"].get("gpu", {}).get("vram"), "gpu_host": out["runs"].get("gpu", {}).get("host"),
                  "cpu_host": out["runs"].get("cpu", {}).get("host"), "gpu_done": out["runs"].get("gpu", {}).get("done"),
                  "cpu_done": out["runs"].get("cpu", {}).get("done")}, indent=1)[:6000])
