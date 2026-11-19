#!/usr/bin/env python3
"""Capture the student's readout inputs on our harness's traffic (the activation side of
the harness adapter).

For every (context, teacher continuation) pair from the harness's own session log, this
runs the STUDENT model teacher-forced over `context + teacher tokens` and writes, for
each position whose next token is a teacher token:

  * the student's final hidden state (the input to its readout), quantised to i8 with one
    global scale (the same grid the rest of the fold-native lift uses), and
  * the teacher token id that the readout should have produced.

The FIT itself is not here: it is the fold's job (an exact-integer Gram and a Q32.32
Cholesky, in Rust, in apeiron). This script only produces the data.

Usage: python3 scripts/capture_readout_inputs.py --student DIR --pairs teacher_pairs.tsv \
           --out DIR [--max-rows 300] [--max-ctx 192] [--max-tgt 64] [--vocab-top 2048]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_pairs(path: str, limit: int):
    rows = []
    with open(path, errors="ignore") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t", 2)
            if len(parts) < 2:
                continue
            rows.append((parts[0].replace("\\n", "\n").replace("\\t", "\t"),
                         parts[1].replace("\\n", "\n").replace("\\t", "\t")))
            if len(rows) >= limit:
                break
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-rows", type=int, default=300)
    ap.add_argument("--max-ctx", type=int, default=192)
    ap.add_argument("--max-tgt", type=int, default=64)
    ap.add_argument("--vocab-top", type=int, default=2048)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.student)
    model = AutoModelForCausalLM.from_pretrained(args.student, torch_dtype=torch.bfloat16)
    model.eval()
    hidden = model.config.hidden_size
    print(f"student hidden size {hidden}, vocab {model.config.vocab_size}")

    pairs = load_pairs(args.pairs, args.max_rows)
    acts = []          # i8 rows
    targets = []       # u32 token ids
    scale = 0.0
    with torch.inference_mode():
        for i, (context, target) in enumerate(pairs):
            ctx = tok(context, return_tensors="pt").input_ids[0]
            if ctx.numel() > args.max_ctx:
                ctx = ctx[-args.max_ctx:]
            tgt = tok(target, return_tensors="pt", add_special_tokens=False).input_ids[0]
            tgt = tgt[: args.max_tgt]
            if tgt.numel() == 0 or ctx.numel() == 0:
                continue
            ids = torch.cat([ctx, tgt]).unsqueeze(0)
            out = model(ids, output_hidden_states=True)
            h = out.hidden_states[-1][0].float()      # (ctx+tgt, D)
            start = ctx.numel() - 1                    # the position predicting the first target
            rows = h[start : start + tgt.numel()]
            scale = max(scale, float(rows.abs().max()))
            acts.append(rows)
            targets.append(tgt)
            if (i + 1) % 25 == 0:
                print(f"  {i + 1}/{len(pairs)} segments", flush=True)

    if not acts:
        print("no rows captured")
        return 1
    a = torch.cat(acts, dim=0)
    t = torch.cat(targets, dim=0)
    q = torch.round(a / scale * 127.0).clamp(-127, 127).to(torch.int8)
    q.numpy().tofile(os.path.join(args.out, "acts.i8"))
    t.to(torch.int32).numpy().tofile(os.path.join(args.out, "targets.i32"))

    # The vocabulary subset: the tokens the harness's traffic actually uses. The readout
    # is adapted on those columns only (the full vocabulary would make the Q32.32 solve
    # overflow, which is a measured boundary, not a guess).
    counts = torch.bincount(t.to(torch.int64), minlength=model.config.vocab_size)
    top = torch.topk(counts, min(args.vocab_top, int((counts > 0).sum().item()))).indices
    top_sorted = torch.sort(top).values
    top_sorted.numpy().tofile(os.path.join(args.out, "vocab_top.i32"))

    # The base readout rows for those tokens, so the fit can use the residual form
    # (RHS = X^T Y - G W).
    w = model.get_output_embeddings().weight.detach().float()
    w[top_sorted].numpy().tofile(os.path.join(args.out, "base_rows.f32"))

    meta = {
        "student": args.student,
        "hidden": hidden,
        "rows": int(q.shape[0]),
        "dim": hidden,
        "scale": scale,
        "vocab_top": int(top_sorted.numel()),
        "pairs": len(pairs),
        "dtype": "i8",
    }
    with open(os.path.join(args.out, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    print(json.dumps(meta, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
