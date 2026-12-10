#!/usr/bin/env python3
"""Prepare the calibration and held-out corpora for the one-pass fold profile (Orca item 298).

Two public corpora, both pinned by revision, both downloaded with their SHA-256 recorded:

* C1 — ON-POLICY, MIT: ``akhilaaa3/qwen4-35b-looped-vs-stock-eval`` at
  ``a508dfeb056c0e4ef220e650eeb233dc67c92819``. Only the ``stock_t1`` arm is used (the stock
  model's own trajectories, so the calibration is on-policy for Qwen4-35B-A3B). Each row's
  ``prompt`` + ``response`` is ONE whole trajectory; trajectories are de-duplicated on
  ``(suite, question_id)`` (the shortest response kept), sorted by token count and dealt
  alternately into ``c1_cal`` (even) and ``c1_heldout`` (odd) — a whole-trajectory split, so no
  held-out trajectory shares a question with a calibration one.
* C2 — PUBLIC DOMAIN, CC0-1.0: ``biglam/gutenberg-poetry-corpus`` (Allison Parrish's Gutenberg
  Poetry Corpus, "originally published under the CC0 license") at
  ``fcd42e249fed48dbd1d3b9b969528ef9298d3464``. Lines are grouped by ``gutenberg_id`` and joined
  into consecutive passages of about ``--passage-chars`` characters — one passage is one whole
  trajectory; books are dealt alternately into calibration and held-out so the held-out passages
  come from books the calibration never saw.

Outputs (under ``--out``, default the box data directory): ``c1_cal.jsonl``, ``c1_heldout.jsonl``,
``c2_cal.jsonl``, ``c2_heldout.jsonl``, ``probe.jsonl`` (the shortest calibration trajectory, for a
smoke pass) and ``SOURCES.md`` (the receipt: ids, revisions, sha256s, licences, counts).

Usage (on the build box; needs pyarrow for the parquet):

    python3 bench/results/fold-profile/prepare_corpora.py \
        --out /home/ctown-admin/factory/omnigenous-fold-298/data
"""

import argparse
import hashlib
import json
import os
import sys
import urllib.request
from collections import defaultdict

AK_ID = "akhilaaa3/qwen4-35b-looped-vs-stock-eval"
AK_REV = "a508dfeb056c0e4ef220e650eeb233dc67c92819"
AK_FILE = "data/traces.jsonl"
AK_LICENSE = "mit"
GP_ID = "biglam/gutenberg-poetry-corpus"
GP_REV = "fcd42e249fed48dbd1d3b9b969528ef9298d3464"
GP_FILE = "data/train-00000-of-00001-fa9fb9e1f16eed7e.parquet"
GP_SHA256 = "c7117a3c7e613162679cc1fbca4b0ac4a1f105c7f6d00cebb9ec35d6788d64d2"
GP_LICENSE = "cc0-1.0"


def url_for(dataset, rev, path):
    return f"https://huggingface.co/datasets/{dataset}/resolve/{rev}/{path}"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url, dst, expect_sha256=None):
    if os.path.exists(dst) and os.path.getsize(dst) > 1000:
        digest = sha256_file(dst)
        print(f"cached {dst}: {os.path.getsize(dst)} bytes sha256={digest}")
    else:
        print(f"downloading {url} -> {dst}")
        urllib.request.urlretrieve(url, dst + ".part")
        os.replace(dst + ".part", dst)
        digest = sha256_file(dst)
        print(f"downloaded {dst}: {os.path.getsize(dst)} bytes sha256={digest}")
    if expect_sha256 is not None and digest != expect_sha256:
        sys.exit(f"REFUSING: {dst} sha256 {digest} != pinned LFS oid {expect_sha256}")
    return digest


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=True) + "\n")
    print(f"wrote {path}: {len(rows)} whole trajectories")


def tok_len(r):
    return r.get("prompt_tokens", 0) + r.get("completion_tokens", 0)


def prepare_c1(raw, out, probe=True):
    by_q = defaultdict(list)
    total = stock = 0
    with open(raw, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            total += 1
            row = json.loads(line)
            if row.get("arm") != "stock_t1":
                continue
            stock += 1
            key = (str(row.get("suite", "")), str(row.get("question_id", "")))
            prompt = str(row.get("prompt", ""))
            resp = str(row.get("response_text", "")) or str(row.get("extracted_output", ""))
            by_q[key].append(
                {
                    "suite": row.get("suite"),
                    "question_id": row.get("question_id"),
                    "seed": row.get("seed"),
                    "prompt_tokens": row.get("prompt_tokens", 0),
                    "completion_tokens": row.get("completion_tokens", 0),
                    "prompt": prompt,
                    "response": resp,
                    "full_text": prompt + "\n" + resp,
                    "corpus": "c1_onpolicy",
                }
            )
    print(f"{AK_ID}: rows={total} stock_t1={stock} distinct (suite, question_id)={len(by_q)}")
    by_suite = defaultdict(list)
    for (suite, qid), items in sorted(by_q.items()):
        items_sorted = sorted(items, key=lambda x: (len(x["full_text"]), x["seed"]))
        by_suite[suite].append((qid, items_sorted[0]))
    for suite, lst in sorted(by_suite.items()):
        lens = [len(rec["full_text"]) for _, rec in lst]
        print(
            f"  suite={suite}: distinct_q={len(lst)} chars min={min(lens)} median={lens[len(lens) // 2]} max={max(lens)}"
        )
    dealt = sorted(
        (rec for lst in by_suite.values() for _, rec in lst),
        key=lambda r: (tok_len(r), r["suite"], str(r["question_id"])),
    )
    cal, held = dealt[0::2], dealt[1::2]
    write_jsonl(os.path.join(out, "c1_cal.jsonl"), cal)
    write_jsonl(os.path.join(out, "c1_heldout.jsonl"), held)
    stats = {
        "rows": total,
        "stock_t1_rows": stock,
        "distinct_questions": len(by_q),
        "cal": len(cal),
        "heldout": len(held),
        "cal_tokens_reported": sum(tok_len(r) for r in cal),
        "heldout_tokens_reported": sum(tok_len(r) for r in held),
    }
    if probe and cal:
        probe_item = min(cal, key=lambda r: len(r["full_text"]))
        write_jsonl(os.path.join(out, "probe.jsonl"), [probe_item])
        print(f"probe.jsonl: suite={probe_item['suite']} qid={probe_item['question_id']} chars={len(probe_item['full_text'])}")
    return stats


def prepare_c2(parquet, out, passage_chars, n_passages):
    import pyarrow.parquet as pq

    table = pq.read_table(parquet, columns=["gutenberg_id", "line"])
    ids = table.column("gutenberg_id").to_pylist()
    lines = table.column("line").to_pylist()
    books = defaultdict(list)
    for gid, ln in zip(ids, lines):
        books[int(gid)].append(ln)
    print(f"{GP_ID}: lines={len(lines)} books={len(books)}")
    passages = []
    for gid in sorted(books):
        buf, size = [], 0
        for ln in books[gid]:
            s = ln.rstrip("\n")
            buf.append(s)
            size += len(s) + 1
            if size >= passage_chars:
                passages.append((gid, "\n".join(buf)))
                buf, size = [], 0
        if buf and size >= passage_chars // 2:
            passages.append((gid, "\n".join(buf)))
    # deal BOOKS alternately into cal / held-out, then cap the counts at n_passages each
    book_ids = sorted(books)
    cal_books = set(book_ids[0::2])
    held_books = set(book_ids[1::2])

    def rows(book_set, cap):
        out_rows = [
            {"gutenberg_id": gid, "full_text": txt, "prompt": "", "response": txt, "corpus": "c2_public_domain_gutenberg_poetry"}
            for gid, txt in passages
            if gid in book_set
        ]
        out_rows.sort(key=lambda r: (len(r["full_text"]), r["gutenberg_id"]))
        # spread the cap over the length-sorted list so both short and long passages appear
        if cap and len(out_rows) > cap:
            step = len(out_rows) / cap
            out_rows = [out_rows[int(i * step)] for i in range(cap)]
        return out_rows

    cal = rows(cal_books, n_passages)
    held = rows(held_books, n_passages)
    write_jsonl(os.path.join(out, "c2_cal.jsonl"), cal)
    write_jsonl(os.path.join(out, "c2_heldout.jsonl"), held)
    return {
        "lines": len(lines),
        "books": len(books),
        "passages_total": len(passages),
        "passage_chars": passage_chars,
        "cal": len(cal),
        "heldout": len(held),
        "cal_chars": sum(len(r["full_text"]) for r in cal),
        "heldout_chars": sum(len(r["full_text"]) for r in held),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/ctown-admin/factory/omnigenous-fold-298/data")
    ap.add_argument("--passage-chars", type=int, default=3000)
    ap.add_argument("--n-passages", type=int, default=0, help="0 = as many as C1 calibration trajectories")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    ak_raw = os.path.join(args.out, "akhilaaa3_traces.jsonl")
    gp_raw = os.path.join(args.out, "gutenberg_poetry.parquet")
    ak_sha = download(url_for(AK_ID, AK_REV, AK_FILE), ak_raw)
    gp_sha = download(url_for(GP_ID, GP_REV, GP_FILE), gp_raw, expect_sha256=GP_SHA256)

    c1 = prepare_c1(ak_raw, args.out)
    n = args.n_passages or c1["cal"]
    c2 = prepare_c2(gp_raw, args.out, args.passage_chars, n)

    receipt = f"""# Corpus sources (Orca item 298, one-pass fold profile)

| corpus | dataset | revision | file | sha256 | licence | role |
|---|---|---|---|---|---|---|
| C1 on-policy | `{AK_ID}` | `{AK_REV}` | `{AK_FILE}` | `{ak_sha}` | {AK_LICENSE} (dataset card) | stock_t1 arm: whole trajectories, dealt alternately into calibration / held-out by (suite, question_id) |
| C2 public domain | `{GP_ID}` | `{GP_REV}` | `{GP_FILE}` | `{gp_sha}` (pinned LFS oid, verified) | {GP_LICENSE} — "originally published under the CC0 license" (Allison Parrish) | consecutive passages of ~{c2['passage_chars']} chars per book; books dealt alternately into calibration / held-out |

C1: rows={c1['rows']} stock_t1={c1['stock_t1_rows']} distinct questions={c1['distinct_questions']} cal={c1['cal']} heldout={c1['heldout']} (reported tokens: cal={c1['cal_tokens_reported']} heldout={c1['heldout_tokens_reported']}).

C2: lines={c2['lines']} books={c2['books']} passages={c2['passages_total']} cal={c2['cal']} heldout={c2['heldout']} (chars: cal={c2['cal_chars']} heldout={c2['heldout_chars']}).

Whole-trajectory splits: no held-out trajectory shares a question (C1) or a book (C2) with a calibration one.
Prepared by `bench/results/fold-profile/prepare_corpora.py` (Orca item 298; dispatch task_341093f8ea4a).
"""
    with open(os.path.join(args.out, "SOURCES.md"), "w", encoding="utf-8") as f:
        f.write(receipt)
    print(receipt)


if __name__ == "__main__":
    main()
