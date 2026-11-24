#!/usr/bin/env python3
"""How much headroom does a harness adapter have? (the measurement that decides it)

The upstream artefact (harness-hub/Qwen3.8-27B-pi-adapted) is a harness adapter: a
rank-32 LoRA fitted to make a general model good at ONE agent harness. Before we build
the fold-native version of that, measure the PRIZE: how far is our small student from
the teacher on our harness's own traffic?

The corpus is the harness's own session log. A "teacher segment" is a stretch of a
session in which the harness ran a large model: the context is what the user said (and
what came before), the continuation is what the large model actually answered. That
continuation is the target a harness adapter would have to reproduce.

For a student model this script reports, teacher-forced:

  nll      the mean negative log-likelihood of the teacher's tokens under the student
  acc      the fraction of positions where the student's argmax IS the teacher's token
  ppl      exp(nll)

A student already at the teacher's accuracy has no headroom and the adapter is
pointless; a student far from it has a prize worth chasing. The same measurement is
run on a GENERIC corpus (public benchmark prompts and their reference answers) as the
control: an adapter that helps everywhere is not a harness adapter.

Usage: python3 scripts/measure_headroom.py --student DIR --pairs teacher_pairs.tsv \
           [--generic examples/data/generic_requests.tsv] [--max-rows 64] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import math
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
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            rows.append((parts[0], parts[1]))
            if len(rows) >= limit:
                break
    return rows


@torch.inference_mode()
def measure(model, tok, pairs, max_ctx: int, max_tgt: int):
    """Teacher-forced NLL and token accuracy of the teacher tokens under the student."""
    tot_nll = 0.0
    tot_tok = 0
    hit = 0
    per_row = []
    for context, target in pairs:
        ctx_ids = tok(context, return_tensors="pt").input_ids[0]
        if ctx_ids.numel() > max_ctx:
            ctx_ids = ctx_ids[-max_ctx:]
        tgt_ids = tok(target, return_tensors="pt", add_special_tokens=False).input_ids[0]
        tgt_ids = tgt_ids[:max_tgt]
        if tgt_ids.numel() == 0:
            continue
        ids = torch.cat([ctx_ids, tgt_ids]).unsqueeze(0)
        logits = model(ids).logits[0].float()
        # the logits at position i predict token i+1
        start = ctx_ids.numel() - 1
        sl = logits[start : start + tgt_ids.numel()]
        lp = torch.log_softmax(sl, dim=-1)
        tgt = tgt_ids
        nll = -lp.gather(1, tgt.unsqueeze(1)).squeeze(1)
        tot_nll += float(nll.sum())
        tot_tok += int(tgt.numel())
        hit += int((sl.argmax(-1) == tgt).sum())
        per_row.append(float(nll.mean()))
    n = max(tot_tok, 1)
    return {
        "tokens": tot_tok,
        "nll": tot_nll / n,
        "acc": hit / n,
        "ppl": math.exp(tot_nll / n),
        "rows": len(per_row),
        "per_row_nll": per_row,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--generic", default="")
    ap.add_argument("--max-rows", type=int, default=300)
    ap.add_argument("--max-ctx", type=int, default=192)
    ap.add_argument("--max-tgt", type=int, default=64)
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.student)
    model = AutoModelForCausalLM.from_pretrained(args.student, torch_dtype=torch.float32)
    model.eval()

    out = {"student": args.student}

    pairs = load_pairs(args.pairs, args.max_rows)
    ours = measure(model, tok, pairs, args.max_ctx, args.max_tgt)
    out["harness"] = {k: v for k, v in ours.items() if k != "per_row_nll"}
    print(
        "our harness's traffic (the teacher's continuations): "
        f"{ours['rows']} segments, {ours['tokens']} tokens, "
        f"nll {ours['nll']:.4f} nats/token, ppl {ours['ppl']:.3f}, acc {ours['acc']:.4f}"
    )

    if args.generic and os.path.exists(args.generic):
        gpairs = load_pairs(args.generic, args.max_rows)
        gen = measure(model, tok, gpairs, args.max_ctx, args.max_tgt)
        out["generic"] = {k: v for k, v in gen.items() if k != "per_row_nll"}
        print(
            "generic corpus (the control): "
            f"{gen['rows']} rows, {gen['tokens']} tokens, "
            f"nll {gen['nll']:.4f} nats/token, ppl {gen['ppl']:.3f}, acc {gen['acc']:.4f}"
        )

    print(json.dumps(out, indent=1))
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(out, fh, indent=1)
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
