#!/usr/bin/env python3
"""The bench's chunk instrument over one prompt's prefill (Orca item 710): every `[chunk] pos a..b`
line of a bench stderr file from position `--from` on, and the min / max over them of the wall,
the device submits, the device share (percent of the wall) and the routed experts' host time.
Usage: chunk_ranges.py <rows.err> [--from N]"""
import re
import sys

args = sys.argv[1:]
start = 64
if "--from" in args:
    i = args.index("--from")
    start = int(args[i + 1])
    del args[i : i + 2]
path = args[0]
LINE = re.compile(
    r"\[chunk\] pos (\d+)\.\.(\d+) rows (\d+): wall ([\d.]+) ms, device submits \d+ \(([\d.]+) ms\), "
    r"host seams ([\d.]+) ms \(routed experts ([\d.]+) ms over (\d+) rows on the device"
)
wall, dev, host, exp, rows = [], [], [], [], []
print(f"== {path.rsplit('/', 1)[-1]}: chunk lines from position {start}")
for line in open(path):
    m = LINE.search(line)
    if m and int(m.group(1)) >= start:
        a, b, n = int(m.group(1)), int(m.group(2)), int(m.group(3))
        w, d, h, e = (float(m.group(k)) for k in (4, 5, 6, 7))
        r = int(m.group(8))
        wall.append(w)
        dev.append(d)
        host.append(h)
        exp.append(e)
        rows.append(r)
        share = 100.0 * d / w
        print(f"pos {a}..{b} rows {n}: wall {w} ms, device submits {d} ms ({share:.1f} percent), host seams {h} ms, routed experts {e} ms over {r} rows on the device")
if not wall:
    sys.exit("no chunk lines at or after the start position")
share = [100.0 * d / w for d, w in zip(dev, wall)]
print(f"over {len(wall)} chunk lines: wall {min(wall)} to {max(wall)} ms; device submits {min(dev)} to {max(dev)} ms = {min(share):.1f} to {max(share):.1f} percent of the wall; host seams {min(host)} to {max(host)} ms; routed experts {min(exp)} to {max(exp)} ms over {sorted(set(rows))} rows on the device")
