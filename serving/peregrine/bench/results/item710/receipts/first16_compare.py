#!/usr/bin/env python3
"""The seq arm against the auto arm on the first 16 greedy tokens, per prompt, from a bench rows
file (Orca item 710). Prints `<prompt>: <agree> of 16 agree; first differing index <i>` and the two
arrays' first four ids. Usage: first16_compare.py <rows.jsonl> [...]"""
import json
import sys

for path in sys.argv[1:]:
    print(f"== {path.rsplit('/', 1)[-1]}")
    by = {}
    for line in open(path):
        r = json.loads(line)
        if r.get("kind") == "row" and r.get("first16"):
            by.setdefault(r["name"], {})[r["arm"]] = r["first16"]
    for name, arms in by.items():
        if "seq" in arms and "auto" in arms:
            a, b = arms["seq"][:16], arms["auto"][:16]
            agree = sum(x == y for x, y in zip(a, b))
            diff = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
            print(f"{name}: {agree} of 16 agree; first differing index {diff}; seq[:4] {a[:4]}; auto[:4] {b[:4]}")
        else:
            arms_have = ",".join(sorted(arms))
            print(f"{name}: arms {arms_have} - no seq/auto pair to compare")
