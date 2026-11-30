"""Frozen route grading on native bytes. A dev gate precedes opening the sealed family."""

import argparse
import importlib
import itertools
import json
import re
from pathlib import Path
import subprocess
import sys
import tempfile

from report import interval
from study import ARMS, SEEDS, digest, predictions, save

PIN = "6fd5350ced4ad938367f25b5830b2ef253e2021c"
PREFIX = "evidence/X-spinor-001/open-reasoning/"
FILES = {
    "cases.py": "d882eb8df84c85a1ee6839fd233482e01627e8aab8453f88531f27237dbd1804",
    "score.py": "51369ee18f0e009bb604bca46c1c99f6c5d2e5433555673586a9ff5fddd1b344",
    "fixed.py": "43ba5f40b09fe02ad8af4e7121ad3cb7ce16fb7b935670d94474dbbe4114cb54",
    "run.py": "b0753e8bd03ee003ebea1a13f7da6dff7117946b3fca48e518cd985483c0df1b",
}


def load_scorer(repo, tmp):
    for file, sha in FILES.items():
        raw = subprocess.check_output(
            ["git", "-C", repo, "show", f"{PIN}:{PREFIX}{file}"]
        )
        if digest(raw) != sha:
            raise ValueError("scorer or import mismatch")
        (Path(tmp) / file).write_bytes(raw)
    sys.path.insert(0, tmp)
    return importlib.import_module("score")


def routes(g):
    """Enumerate legal simple routes under the frozen validator's answer semantics."""
    frontier = [(g["start"],)]
    out = set()
    while frontier:
        p = frontier.pop()
        if p[-1] == g["target"]:
            out.add(tuple(x.lower() for x in p))
            continue
        for a, b, _ in g["edges"]:
            if a == p[-1] and b != g["closed"] and b not in p:
                frontier.append(p + (b,))
    return out


def dev_cases():
    # Fresh alphabetic names. All worlds admit alternatives before a relevant closure.
    for w in range(16):
        names = ["Dev" + chr(65 + w) + s for s in "ABCDE"]
        a, b, c, d, e = names
        edges = [(a, b, "F1"), (a, c, "F1"), (b, d, "F2"), (c, d, "F3"), (e, d, "F4")]
        for var, closed, extra in [
            ("base", b, e),
            ("change", c, e),
            ("irrelevant", b, a),
        ]:
            body = (
                f"[F1] {a} sends to {b}, {c}. [F2] {b} sends to {d}. [F3] {c} sends to {d}. "
                f"[F4] {e} sends to {d}. [F5] {closed} is closed to all traffic. [F6] {extra} is painted red."
            )
            for q, start in enumerate((a, e)):
                yield dict(
                    world=w,
                    variant=var,
                    q=q,
                    body=body,
                    question=f"Give a route from {start} to {d}.",
                    gold=dict(
                        names=names,
                        edges=edges,
                        start=start,
                        target=d,
                        closed=closed,
                        closure_id="F5",
                    ),
                )


def evaluate(scorer, bench, path, arm, cases):
    prompts = [
        (
            c["body"]
            + "\n"
            + c["question"]
            + "\nUse two lines. Give only the route names separated by > on line one. "
            "Give only the supporting fact IDs on line two.\n"
        ).encode()
        for c in cases
    ]
    # The registered validator accepts a bare first line and searches later lines for IDs.
    out, usage = predictions(bench, arm, path, prompts, 96)
    rows = []
    for c, p, prompt in zip(cases, out, prompts, strict=True):
        ok, grounded, _ = scorer.validate(p["text"], c["gold"], c["q"])
        solver = scorer.tool(c["body"], c["question"])
        so, sg, _ = scorer.validate(solver, c["gold"], c["q"])
        allowed = routes(c["gold"])
        bare = tuple(x.strip().lower() for x in scorer.ansline(p["text"]).split(">"))
        edge_ids = {(a.lower(), b.lower()): fid for a, b, fid in c["gold"]["edges"]}
        supports = [
            sorted(
                {edge_ids[a, b] for a, b in zip(route, route[1:])}
                | ({c["gold"]["closure_id"]} if c["q"] == 0 else set())
            )
            for route in sorted(allowed)
        ]
        ids_seen = set(re.findall(r"\[(F[1-7])\]", c["body"]))
        rows.append(
            dict(
                p,
                bare_exact=int(bare in allowed),
                support_options=supports,
                delivered_ids=sorted(ids_seen),
                complete_support_delivered=any(
                    set(ids) <= ids_seen for ids in supports
                ),
                full_input_fits=len(prompt) + 95 <= 2048,
                prompt_bytes=len(prompt),
                source_bytes_read=len(c["body"].encode()),
                second_visit_new_source_bytes=0,
                world=c["world"],
                variant=c["variant"],
                q=c["q"],
                correct=ok,
                grounded=grounded,
                solver_correct=so,
                solver_grounded=sg,
                names=sorted(x.lower() for x in c["gold"]["names"]),
                admissible=sorted(routes(c["gold"])),
            )
        )
    by = {(r["world"], r["q"], r["variant"]): r for r in rows}
    pairs = []
    for (w, q, v), base in by.items():
        if v != "base":
            continue
        for var in ("change", "irrelevant"):
            other = by[w, q, var]
            x = {tuple(p) for p in base["admissible"]}
            y = {tuple(p) for p in other["admissible"]}
            collision = base["persistent_hash"] == other["persistent_hash"]
            pairs.append(
                dict(
                    world=w,
                    q=q,
                    variant=var,
                    nonempty_disjoint=bool(x and y and x.isdisjoint(y)),
                    head_collision=base["state"] == other["state"],
                    persistent_collision=collision,
                    impossible=bool(
                        collision
                        and base["names"] == other["names"]
                        and x
                        and y
                        and x.isdisjoint(y)
                    ),
                    both_valid=base["correct"] * other["correct"],
                    both_bare=base["bare_exact"] * other["bare_exact"],
                    both_grounded=base["grounded"] * other["grounded"],
                )
            )
    return dict(usage, rows=rows, pairs=pairs)


def run(args):
    with tempfile.TemporaryDirectory() as temp:
        score = load_scorer(args.research, temp)
        if args.phase == "dev":
            if not json.loads((args.out / "report.json").read_bytes())["advance"]:
                raise ValueError("primary development screen closed")
            rows = list(dev_cases())
            result = evaluate(
                score,
                args.bench,
                args.out / "41-steps-attention.seed",
                "attention",
                rows,
            )
            eligible = [
                p
                for p in result["pairs"]
                if p["variant"] == "change" and p["nonempty_disjoint"]
            ]
            result["advance"] = (
                len(eligible) == 16
                and sum(p["both_bare"] for p in eligible) >= 12
                and all(r["solver_correct"] for r in result["rows"])
            )
            save(args.out / "route-dev.json", result)
            return
        if not json.loads((args.screen / "route-dev.json").read_text())["advance"]:
            raise ValueError("development full-input reader cannot solve routes")
        if not json.loads((args.screen / "report.json").read_text())["advance"]:
            raise ValueError("screen closed")
        if not (args.out / "report.json").is_file():
            raise ValueError("finish confirmation before transfer")
        # Only the final, separately admitted phase calls the owner's sealed generator.
        cases = [dict(c, body=score.render(c["blocks"])) for c in score.graph_cases()]
        if len(cases) != 48:
            raise ValueError("registered graph denominator changed")
        for seed, arm in itertools.product(SEEDS, ARMS):
            stem = f"{seed}-flops-{arm}"
            save(
                args.out / (stem + ".transfer.json"),
                evaluate(score, args.bench, args.out / (stem + ".seed"), arm, cases),
            )

        summary = {}
        for arm in ARMS:
            diffs = {}
            for seed in SEEDS:

                def paired(name):
                    rs = json.loads(
                        (args.out / f"{seed}-flops-{name}.transfer.json").read_bytes()
                    )
                    return {
                        (p["world"], p["q"]): p
                        for p in rs["pairs"]
                        if p["variant"] == "change" and p["nonempty_disjoint"]
                    }

                c = paired("C")
                other = paired(arm)
                if c.keys() != other.keys():
                    raise ValueError("unpaired route family")
                fixes = []
                regress = []
                for key in c:
                    delta = c[key]["both_valid"] - other[key]["both_valid"]
                    if delta > 0:
                        fixes.append(key)
                    if delta < 0:
                        regress.append(key)
                    diffs.setdefault(key[0], []).append(delta)
                summary[f"{seed}-C-minus-{arm}"] = dict(
                    n=len(c), fixes=fixes, regressions=regress
                )
            summary[arm] = (
                interval([(sum(v), len(v)) for v in diffs.values()]) if diffs else None
            )
        save(args.out / "transfer-summary.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["dev", "transfer"])
    p.add_argument("research", type=Path)
    p.add_argument("bench", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--screen", type=Path)
    run(p.parse_args())
