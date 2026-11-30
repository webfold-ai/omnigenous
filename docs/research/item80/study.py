"""Item 80 data framing and paired scoring. All model math and fitting run in bench."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import tempfile
import subprocess
import time

ARMS = ("A", "B", "C", "D", "attention")
SEEDS = (41, 52, 63)
MANIFEST = "705192dde39063c34bb96981403de53288d1b57d0516130f5be2475c8b79c3f9"
MAX = 2**62


def digest(b):
    return hashlib.sha256(b).hexdigest()


def save(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, sort_keys=True, allow_nan=False)


def documents(root, split):
    raw = (root / "manifest.json").read_bytes()
    if digest(raw) != MANIFEST:
        raise ValueError("wrong scale-confirmation selection manifest")
    spec = json.loads(raw)["splits"][split]
    raw = (root / f"{split}.docs.json").read_bytes()
    data = (root / f"{split}.bin").read_bytes()
    if digest(raw) != spec["doc_manifest_sha256"] or digest(data) != spec["sha256"]:
        raise ValueError(f"wrong {split} data or document order")
    pos = 0
    for doc in json.loads(raw):
        end = pos + doc["bytes"]
        body = data[pos:end]
        if digest(body) != doc["sha256"] or data[end : end + 1] != b"\n":
            raise ValueError("document boundary mismatch")
        yield doc["sha256"], body
        pos = end + 1
    if pos != len(data):
        raise ValueError("trailing data")


def world(partition, index):
    # Domain separation is part of the prompt and the generator seed. No PR67 data.
    ident = f"{partition}/{index:05d}"
    rng = random.Random(int(digest(ident.encode()), 16))
    a, b, c, alias = rng.sample("abcdefghijklmnopqrstuvwxyz", 4)
    x, y, z, spare = rng.sample("0123", 4)
    order = list(range(4))
    rng.shuffle(order)
    rows = []
    for var in ("base", "change", "irrelevant"):
        v = [x, y, z]
        if var == "change":
            v[index % 2] = spare
        if var == "irrelevant":
            v[2] = spare
        facts = [a + "=" + v[0], b + "=" + v[1], c + "=" + v[2], alias + ">" + b]
        passage = ident + " " + " ".join(facts[i] for i in order)
        for q, key in enumerate((a, alias)):
            prompt = passage + " One digit only. ?" + key + "="
            rows.append(
                dict(
                    world=ident,
                    variant=var,
                    q=q,
                    passage=passage,
                    key=key,
                    prompt=prompt,
                    gold=v[q],
                    support=[facts[0]] if q == 0 else [facts[3], facts[1]],
                    replay=passage + " " + prompt,
                )
            )
    return rows


def oracle(row):
    # Independent full-input parser. Does not get the gold or the generator's arrays.
    fields = row["passage"].split()[1:]
    values = dict(s.split("=") for s in fields if "=" in s)
    aliases = dict(s.split(">") for s in fields if ">" in s)
    return values[aliases.get(row["key"], row["key"])]


def records(docs, updates):
    rng = random.Random(8041)
    for i in range(updates):
        if i % 4 == 0:
            _, body = docs[rng.randrange(len(docs))]
            while len(body) < 33:
                _, body = docs[rng.randrange(len(docs))]
            pos = rng.randrange(len(body) - 32)
            yield "1\t" + body[pos : pos + 33].hex()
        else:
            # Balanced question and variant choice, independent of parameter seed.
            r = world("train", i)[rng.randrange(6)]
            b = r["prompt"].encode()
            yield f"{len(b)}\t" + (b + r["gold"].encode()).hex()


def rapl():
    # Top-level packages only, read access granted by the host. One wrap per invocation.
    meters = {}
    for path in Path("/sys/class/powercap").glob("intel-rapl:[0-9]*"):
        if path.name.count(":") != 1:
            continue
        try:
            meters[path.name] = (
                int((path / "energy_uj").read_text()),
                int((path / "max_energy_range_uj").read_text()),
            )
        except OSError:
            continue
    return meters


def invoke(bench, args, lines, timeout):
    payload = "".join(s + "\n" for s in lines).encode()
    start = time.monotonic()
    before = rapl()
    with tempfile.TemporaryDirectory() as tmp:
        metrics = Path(tmp) / "time"
        cmd = [
            "timeout",
            "-k",
            "2s",
            str(timeout) + "s",
            "/usr/bin/time",
            "-o",
            str(metrics),
            "-f",
            "%U %S %M",
            bench,
            "depth",
            *map(str, args),
        ]
        # The admitted outer cgroup owns the process tree, including cancellation.
        p = subprocess.run(cmd, input=payload, stdout=subprocess.PIPE, check=True)
        user, system, peak = metrics.read_text().split()
    elapsed = time.monotonic() - start
    after = rapl()
    joules = {
        k: ((after[k][0] - v[0]) % v[1]) / 1e6
        for k, v in before.items()
        if k in after and v[1]
    }
    return p.stdout.decode().splitlines(), dict(
        elapsed=elapsed,
        user_s=float(user),
        sys_s=float(system),
        peak_rss_kib=int(peak),
        input_sha256=digest(payload),
        package_joules=joules or None,
    )


def fits(args):
    if (
        args.phase == "confirm"
        and not json.loads((args.screen / "report.json").read_bytes())["advance"]
    ):
        raise ValueError("development screen did not advance")
    docs = list(documents(args.data, "train"))
    args.out.mkdir()
    if args.phase == "screen":
        seeds, updates, endpoints = (41,), 128, ["steps"]
    else:
        seeds, updates, endpoints = SEEDS, 512, ["steps", "flops", "time"]
    for i, seed in enumerate(seeds):
        order = ARMS[i:] + ARMS[:i]
        for endpoint in endpoints:
            caps = (MAX, MAX)
            if endpoint != "steps":
                # Only unscored training telemetry determines the common budgets.
                c = json.loads((args.out / f"{seed}-steps-C.fit.json").read_text())
                caps = (
                    (c["flops"], MAX) if endpoint == "flops" else (MAX, c["train_ns"])
                )
            for arm in order:
                name = f"{seed}-{endpoint}-{arm}"
                limit = updates if endpoint == "steps" else 2048
                lines, usage = invoke(
                    args.bench,
                    ["fit", arm, seed, limit, args.out / (name + ".seed"), *caps],
                    records(docs, limit),
                    120,
                )
                _, steps, tokens, labels, fwd, back, opt, ns, size = lines[0].split(
                    "\t"
                )
                totals = list(map(int, (fwd, back, opt)))
                save(
                    args.out / (name + ".fit.json"),
                    dict(
                        usage,
                        seed=seed,
                        arm=arm,
                        endpoint=endpoint,
                        updates=int(steps),
                        consumed_stream_sha256=digest(
                            "".join(
                                line + "\n" for line in records(docs, int(steps))
                            ).encode()
                        ),
                        tokens=int(tokens),
                        labels=int(labels),
                        flops=sum(totals),
                        forward=totals[0],
                        backward=totals[1],
                        optimizer=totals[2],
                        train_ns=int(ns),
                        parameter_bytes=int(size),
                        visits=lines[1:],
                        caps=caps,
                        checkpoint=digest((args.out / (name + ".seed")).read_bytes()),
                    ),
                )


def predictions(bench, arm, path, prompts, limit):
    lines, usage = invoke(
        bench, ["eval", arm, path], [f"{limit}\t" + p.hex() for p in prompts], 120
    )
    out = []
    for line in lines:
        tag, raw, state, pre, dec, pf, total, sb, kv, persist, resident = line.split(
            "\t"
        )
        if tag != "answer":
            raise ValueError("malformed native answer")
        out.append(
            dict(
                text=bytes.fromhex(raw).decode(errors="replace"),
                state=state,
                persistent_hash=persist,
                resident_bytes=int(resident),
                prefill_ns=int(pre),
                decode_ns=int(dec),
                prefill_flops=int(pf),
                answer_flops=int(total),
                state_bytes=int(sb),
                kv_bytes=int(kv),
                output_bytes=len(bytes.fromhex(raw)),
            )
        )
    if len(out) != len(prompts):
        raise ValueError("incomplete predictions")
    return out, usage


def score(args):
    screen = args.phase == "screen"
    split, count = ("val", 32) if screen else ("test", 128)
    plans = [
        (s, e, a)
        for s in ((41,) if screen else SEEDS)
        for e in (("steps",) if screen else ("steps", "flops", "time"))
        for a in ARMS
    ]
    # Verify the entire unscored cohort before asking for any outcomes.
    for seed, end, arm in plans:
        stem = f"{seed}-{end}-{arm}"
        r = json.loads((args.out / (stem + ".fit.json")).read_text())
        if digest((args.out / (stem + ".seed")).read_bytes()) != r["checkpoint"]:
            raise ValueError(stem + " checkpoint mismatch")
    docs = [(h, b[:33]) for h, b in documents(args.data, split) if len(b) >= 2]
    cases = [r for w in range(count) for r in world(split, w)]
    if any(oracle(r) != r["gold"] for r in cases):
        raise ValueError("full-input parser failed on separate worlds")
    for seed, end, arm in plans:
        stem = f"{seed}-{end}-{arm}"
        path = args.out / (stem + ".seed")
        raw, usage = invoke(
            args.bench, ["eval", arm, path], ["nll\t" + b.hex() for _, b in docs], 120
        )
        scored = []
        for (h, b), line in zip(docs, raw, strict=True):
            tag, n, nats, work = line.split("\t")
            if tag != "nll" or int(n) != len(b) - 1:
                raise ValueError("byte denominator mismatch")
            scored.append(
                dict(
                    doc=h, bytes=int(n), bits=float(nats) / math.log(2), flops=int(work)
                )
            )
        save(args.out / (stem + ".bpb.json"), dict(usage, docs=scored))
        for replay in (False, True) if arm == "A" else (False,):
            key = "replay" if replay else "prompt"
            prompts = [r[key].encode() for r in cases]
            preds, usage = predictions(args.bench, arm, path, prompts, 1)
            rows = []
            for r, p, b in zip(cases, preds, prompts, strict=True):
                rows.append(
                    dict(
                        p,
                        world=r["world"],
                        variant=r["variant"],
                        q=r["q"],
                        gold=r["gold"],
                        correct=int(p["text"] == r["gold"]),
                        prompt_bytes=len(b),
                        source_bytes_read=(1 + int(replay))
                        * len(r["passage"].encode()),
                        second_visit_new_source_bytes=0,
                        required_facts=r["support"],
                        facts_delivered=sum(f.encode() in b for f in r["support"]),
                        support_fits=len(b) <= 2048,
                        prompt=b.decode(),
                    )
                )
            name = stem + ("-replay" if replay else "")
            save(args.out / (name + ".answers.json"), dict(usage, rows=rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["fit", "score"])
    parser.add_argument("phase", choices=["screen", "confirm"])
    parser.add_argument("bench", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--screen", type=Path, help="required for confirm fit")
    args = parser.parse_args()
    if args.action == "fit" and args.phase == "confirm" and args.screen is None:
        parser.error("confirm fit requires --screen")
    args.bench = args.bench.resolve(strict=True)
    (fits if args.action == "fit" else score)(args)


if __name__ == "__main__":
    main()
