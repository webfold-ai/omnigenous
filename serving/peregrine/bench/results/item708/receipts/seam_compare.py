#!/usr/bin/env python3
"""The item 708 rows, compared and tabulated from the bench's rows files (Orca item 708).

Per prompt and arm: prefill tok/s, TTFT ms, decode tok/s, the first 16 greedy ids of the device
chain with the experts ON the device (B), with the experts on the host (C), and of the as-stored
HOST chain; the agreement counts B against C (the seam) and B against the host chain (the whole
chain - the device chain's dense faces are item 831's); llama.cpp's own prompt/eval rates and
answer from its logs; the VRAM maximum of each pass from its sampler file. Prints Markdown.

    seam_compare.py <rows-dir>
"""
import json
import pathlib
import re
import sys

root = pathlib.Path(sys.argv[1])


def rows(tag):
    p = root / f"{tag}.rows.jsonl"
    out = {}
    if not p.exists():
        return out
    for line in p.read_text(errors="replace").splitlines():
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get("kind") in ("row", "load", "nll", "floor"):
            out.setdefault(r["kind"], []).append(r)
    return out


def first(r):
    return r.get("first16") or []


def agree(a, b):
    return sum(x == y for x, y in zip(a[:16], b[:16]))


def vr(tag):
    p = root / f"{tag}.vram"
    if not p.exists():
        return None
    vals = [int(v) for v in p.read_text().split() if v.strip().isdigit()]
    return max(vals) if vals else None


def load_mib(tag):
    rs = rows(tag).get("load", [])
    return rs[0] if rs else {}


tags = ["B-32", "C-32", "HOST-32", "B-2k-seq", "C-2k-seq", "HOST-2k", "B-2k-format", "B-2k-coding", "B-8k-seq"]
data = {t: rows(t) for t in tags}
print("| pass | prompt | arm | prompt tokens | TTFT ms | prefill tok/s | decode tok/s | out tokens | EOS | strict | VRAM used max MiB | first16[:8] | answer |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for t in tags:
    v = vr(t)
    for r in data[t].get("row", []):
        f = first(r)
        print(f"| {t} | {r['name']} | {r['arm']} | {r['prompt_tokens']} | {r['ttft_ms']} | {r['prefill_tok_s']} | {r['decode_tok_s']} | {r['out_tokens']} | {r['stopped_eos']} | {r['strict_pass']} | {v if v is not None else ''} | {f[:8]} | {r['answer_visible'][:60]} |")
print()
print("| pass | load s | RSS MiB | vram free after load MiB | pool |")
print("|---|---|---|---|---|")
for t in tags:
    l = load_mib(t)
    if l:
        print(f"| {t} | {l.get('load_s')} | {l.get('rss_mib')} | {l.get('vram_free_mib_after_load')} | {json.dumps(l.get('pool'))} |")
print()
print("| prompt | B first16 | C first16 | host first16 | B=C (of 16) | B=host (of 16) | first differing B/C | first differing B/host |")
print("|---|---|---|---|---|---|---|---|")
by_prompt = {}
for t in tags:
    for r in data[t].get("row", []):
        if r["arm"] == "seq":
            by_prompt.setdefault(r["name"], {})[t] = r
for name, d in by_prompt.items():
    b = d.get("B-" + name.split("~")[1].replace("2048", "2k-seq").replace("8192", "8k-seq") if "~" in name else "", None)
    # explicit pairing by prompt length
    n = name.split("~")[1]
    bt = {"32": "B-32", "2048": "B-2k-seq", "8192": "B-8k-seq"}[n]
    ct = {"32": "C-32", "2048": "C-2k-seq"}.get(n)
    ht = {"32": "HOST-32", "2048": "HOST-2k"}.get(n)
    b = d.get(bt)
    c = d.get(ct) if ct else None
    h = d.get(ht) if ht else None
    if not b:
        continue
    fb, fc, fh = first(b), first(c or {}), first(h or {})
    dbc = next((i for i, (x, y) in enumerate(zip(fb, fc)) if x != y), None) if fc else ""
    dbh = next((i for i, (x, y) in enumerate(zip(fb, fh)) if x != y), None) if fh else ""
    print(f"| {name} | {fb[:8]} | {fc[:8] if fc else 'not run'} | {fh[:8] if fh else 'not run'} | {agree(fb, fc) if fc else ''} | {agree(fb, fh) if fh else ''} | {dbc} | {dbh} |")
print()
print("| prompt | nll bits/token (B) | perplexity (B) | nll bits/token (C) | perplexity (C) | nll bits/token (host) | perplexity (host) |")
print("|---|---|---|---|---|---|---|")
nl = {}
for t in ("B-32", "C-32", "HOST-32"):
    for r in data[t].get("nll", []):
        nl.setdefault(r["name"], {})[t] = r
for name, d in nl.items():
    cells = []
    for t in ("B-32", "C-32", "HOST-32"):
        r = d.get(t)
        cells += [str(r["bits_per_token"]) if r else "", str(r["perplexity"]) if r else ""]
    print(f"| {name} | " + " | ".join(cells) + " |")
print()
for log in sorted(root.glob("llama-b13171-*.out")):
    text = log.read_text(errors="replace")
    m = re.search(r"\[ Prompt:\s*([\d.]+)\s*t/s \| Generation:\s*([\d.]+)\s*t/s \]", text)
    lines = text.splitlines()
    ans = ""
    for i, l in enumerate(lines):
        # llama-cli echoes the conversation: the user turn line, the prompt text, then the answer
        if l.startswith("> <|im_start|>") and i + 2 < len(lines):
            ans = lines[i + 2].strip()
            break
    v = vr(log.stem)
    print(f"| {log.stem} | prompt {m.group(1) if m else '?'} t/s | generation {m.group(2) if m else '?'} t/s | VRAM used max {v if v is not None else ''} MiB | answer: {ans[:80]} |")
