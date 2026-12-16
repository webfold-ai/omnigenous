#!/usr/bin/env python3
"""Per-stage peak table for the prompt path on the qwen4exp DEVICE chain (Orca item 580, the
device rows), in the cross-hardware study's protocol (arXiv:2612.01766v1, "Measured Once", p.4):
medians and interquartile ranges, never means; failed runs are kept and recorded with the stage
they reached.

It drives `prompt_stage_peaks --device`, the prompt-only example in this repository, which
loads the checkpoint with the device context (`SERVEFOLD_GPU=1`), prefills exactly `<n>` tokens
through `Engine::prefill_qwen4_device_chunked_state`, generates zero, and prints one line per
prompt-path stage and — with `SERVEFOLD_STAGE_LINES=1` — one per kernel boundary inside every
chunk:

    [stage] <name> wall_ms=<n> peak_MiB=<n> dev_peak_MiB=<n> card_MiB=<n>

`peak_MiB` is the process's resident high-water mark (VmHWM) at the end of the stage;
`dev_peak_MiB` is THIS process's share of the card — the Vulkan runtime's allocation high-water
mark (apeiron `Vk::allocation_peak_bytes`), re-armed at each stage boundary — where `card_MiB`
is the card's total from `nvidia-smi`, kept as the sample it always was. A `dev_peak_MiB` that
equals the level at the end of the stage is the runtime's meaning of peak: it never frees, so
the first chunk of a width (the graph build) is where the mark moves.

This script parses those lines (it does not sample the card itself), repeats each context
three times, keeps a failed run as a row with `failed=1` and the stage it reached, writes every
run's rows to the CSV AS THE RUN ENDS (a killed pass keeps what it measured), and reports
median and IQR per (context, stage) as a markdown table.

    SERVEFOLD_GPU=1 SERVEFOLD_STAGE_LINES=1 python3 item580-device-stage-peaks.py \
        --bin <prompt_stage_peaks binary> --gguf <first shard.gguf> \
        --contexts 2048,8192,32768 --repeats 3 --out peaks-device.csv
"""

import argparse
import csv
import os
import re
import statistics
import subprocess
import sys

FIELDS = ["chain", "context", "run", "stage", "wall_ms", "peak_mib", "dev_peak_mib", "card_mib",
          "failed", "reached"]
KERNEL_FIELDS = ["context", "run", "kernel", "wall_ms", "peak_mib", "dev_peak_mib"]


def iqr(xs):
    if len(xs) < 2:
        return 0.0
    q = statistics.quantiles(xs, n=4, method="inclusive")
    return q[2] - q[0]


def parse(line, rx):
    m = rx.match(line)
    if not m:
        return None
    fields = dict(re.findall(r"(\w+)=([\d.]+)", line))

    def num(key):
        return float(fields[key]) if key in fields else ""

    return dict(stage=m.group(1), wall_ms=num("wall_ms"), peak_mib=num("peak_MiB"),
                dev_peak_mib=num("dev_peak_MiB"), card_mib=num("card_MiB"))


def append_csv(path, fieldnames, rows):
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if new:
            w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--contexts", default="2048,8192,32768")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--chunk", type=int, default=0, help="passed through; 0 = the dial's default")
    ap.add_argument("--bin", required=True, help="the prompt_stage_peaks binary (gpu feature)")
    # (no `\b` after the group: `]` followed by a space is not a word boundary)
    ap.add_argument("--stage-re", default=r"^\[stage\]\s+(load|prefill\[[^\]]+\]|head|total)(?:\s|$)")
    ap.add_argument("--kernel-re", default=r"^\[stage\]\s+(chunk\[[^\]]+\]\.L\d+\.\S+)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--from-log", default="",
                    help="parse this saved stderr log as ONE run instead of running (the context is read from the driver's [prompt] line)")
    ap.add_argument("--from-log-run", type=int, default=0,
                    help="the run index the --from-log rows carry")
    ap.add_argument("--kernel-out", default="", help="also collect the kernel-boundary rows here")
    a = ap.parse_args()

    stage_rx = re.compile(a.stage_re)
    kernel_rx = re.compile(a.kernel_re)
    env = dict(os.environ, SERVEFOLD_GPU="1", SERVEFOLD_STAGE_LINES="1" if a.kernel_out else "0")
    rows = []
    kernel_rows = []
    runs = []
    if a.from_log:
        # one saved log: its context is read from the driver's own `[prompt]` line
        text = open(a.from_log, encoding="utf-8", errors="replace").read()
        m = re.search(r"^\[prompt\] (\d+) tokens", text, re.M)
        runs.append((int(m.group(1)) if m else 0, a.from_log_run, 0, text))
    else:
        for context in [int(c) for c in a.contexts.split(",") if c.strip()]:
            for run in range(a.repeats):
                cmd = [a.bin, "--gguf", a.gguf, "--context", str(context), "--device"]
                if a.chunk:
                    cmd += ["--chunk", str(a.chunk)]
                proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
                runs.append((context, run, proc.returncode, proc.stderr))
    for context, run, returncode, stderr in runs:
        stages = [s for s in (parse(l, stage_rx) for l in stderr.splitlines()) if s]
        kernels = [k for k in (parse(l, kernel_rx) for l in stderr.splitlines()) if k]
        failed = returncode != 0
        reached = stages[-1]["stage"] if stages else "start"
        run_rows = []
        if not stages:
            run_rows.append(dict(chain="device", context=context, run=run, stage="start",
                                 wall_ms="", peak_mib="", dev_peak_mib="", card_mib="",
                                 failed=1, reached=reached))
        else:
            for s in stages:
                run_rows.append(dict(chain="device", context=context, run=run, **s,
                                     failed=int(failed), reached=reached if failed else ""))
        rows += run_rows
        append_csv(a.out, FIELDS, run_rows)          # AS THE RUN ENDS
        if a.kernel_out:
            kr = [dict(context=context, run=run, kernel=k["stage"], wall_ms=k["wall_ms"],
                       peak_mib=k["peak_mib"], dev_peak_mib=k["dev_peak_mib"]) for k in kernels]
            kernel_rows += kr
            append_csv(a.kernel_out, KERNEL_FIELDS, kr)
        print(f"[run] context {context:>6} run {run} returned {returncode} "
              f"stages {len(stages)} kernels {len(kernels)} reached {reached}", file=sys.stderr)
        if failed:
            print("  " + " | ".join(stderr.strip().splitlines()[-3:]), file=sys.stderr)

    print(f"# Item 580 — the prompt path's per-stage peaks on the qwen4exp DEVICE chain "
          f"({os.path.basename(a.out)})\n")
    print("Checkpoint: `" + os.path.basename(a.gguf) + "`; `peak_MiB` = VmHWM at the stage's end; "
          "`dev_peak_MiB` = the Vulkan runtime's allocation high-water mark, THIS process's share "
          "of the card, re-armed at each stage boundary; `card_MiB` = the card's total "
          "(nvidia-smi) at the same boundary. Medians [IQR] over the repeats; a failed run is a "
          "row with the stage it reached.\n")
    print("| context | stage | runs | failed | wall ms | host peak MiB | device peak MiB | card MiB |")
    print("|---|---|---|---|---|---|---|---|")
    keys = sorted({(r["context"], r["stage"]) for r in rows},
                  key=lambda k: (k[0], k[1] if k[1] in ("load", "head", "total") else "prefill"))
    for context, stage in keys:
        cell = [r for r in rows if r["context"] == context and r["stage"] == stage]
        fails = sum(r["failed"] for r in cell)
        cols = []
        for key in ("wall_ms", "peak_mib", "dev_peak_mib", "card_mib"):
            vals = [r[key] for r in cell if r[key] != ""]
            cols.append(f"{statistics.median(vals):.0f} [{iqr(vals):.0f}]" if vals else "—")
        print(f"| {context} | {stage} | {len(cell)} | {fails} | " + " | ".join(cols) + " |")
    if a.kernel_out:
        print(f"\nKernel boundaries inside the chunks: {len(kernel_rows)} rows in `{a.kernel_out}` "
              "(per layer and segment per chunk; the `[stage]` lines the chain prints under "
              "`SERVEFOLD_STAGE_LINES=1`).")


if __name__ == "__main__":
    main()
