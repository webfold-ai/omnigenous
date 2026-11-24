#!/usr/bin/env python3
"""Extract OUR harness's request corpus from the pi session log.

The pi harness (`webfold-ai/webfold-coding-agent`, a Ptyktos-native rebase of pi) writes
every session to `~/.pi/agent/sessions/<workspace>/<timestamp>_<uuid>.jsonl`. Each line is a
session event; the messages carry roles (`user`, `assistant`, `toolResult`), the assistant
messages carry the tool calls, and a `model_change` event records which model the session
runs on.

This script turns that into a labelled routing corpus:

  text     the request (the user's message), newlines and tabs escaped so the file is TSV
  is_large the harness served this request with a paid/large model (the tier label)
  needs_search  the trajectory that answered it fetched an external URL (the search label)
  session  the session id (the split key, so the held-out split cannot leak)

Both labels are objective and come from the harness's own history: the tier label is the
model the harness chose, the search label is whether the answer had to reach the network.
Nothing here is hand-labelled, and the tier list is explicit below so it can be argued with.

Usage: python3 scripts/extract_harness_corpus.py [--sessions DIR] [--out FILE]
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import sys

# The models that count as the "large" tier. The free tier is the harness's free model;
# the flash models are small-but-not-free. Everything else is a paid frontier tier.
LARGE_MODELS = (
    "minimax-m3",
    "k3",
    "gpt-6",
    "gpt-5",
    "claude-opus",
    "claude-sonnet",
    "kimi-for-coding",
    "qwen",
    "deepseek",
    "grok",
    "glm-5.3",
)


def is_large(model: str) -> bool:
    m = (model or "").lower()
    if m.startswith("space-bunny-free"):
        return False
    return any(k in m for k in LARGE_MODELS)


def escape(text: str) -> str:
    return (
        text.replace("\\", "\\\\")
        .replace("\t", "\\t")
        .replace("\r", "\\r")
        .replace("\n", "\\n")
    )


def unescape(text: str) -> str:
    out = []
    i = 0
    while i < len(text):
        c = text[i]
        if c == "\\" and i + 1 < len(text):
            n = text[i + 1]
            out.append({"n": "\n", "t": "\t", "r": "\r", "\\": "\\"}.get(n, n))
            i += 2
            continue
        out.append(c)
        i += 1
    return "".join(out)


def session_rows(path: str):
    """Yield (request_text, is_large, needs_search, session_id) for one session file."""
    model = ""
    msgs: list[dict] = []
    with open(path, errors="ignore") as fh:
        for line in fh:
            try:
                d = json.loads(line)
            except Exception:
                continue
            kind = d.get("type")
            if kind == "model_change":
                model = d.get("modelId") or model
                continue
            if kind != "message":
                continue
            m = d.get("message", {})
            role = m.get("role")
            content = m.get("content")
            if role == "user":
                if isinstance(content, str):
                    text = content
                elif isinstance(content, list):
                    text = " ".join(
                        x.get("text", "") for x in content if isinstance(x, dict)
                    )
                else:
                    text = ""
                msgs.append({"text": text, "turns": 0, "fetched": False})
            elif role == "assistant" and msgs:
                calls = []
                if isinstance(content, list):
                    calls = [
                        x
                        for x in content
                        if isinstance(x, dict) and x.get("type") == "toolCall"
                    ]
                msgs[-1]["turns"] += 1
                for c in calls:
                    args = json.dumps(c.get("arguments", ""))[:600]
                    if "http://" in args or "https://" in args:
                        msgs[-1]["fetched"] = True
    big = is_large(model)
    sid = os.path.basename(path).rsplit(".", 1)[0]
    for m in msgs:
        yield m["text"].strip(), big, m["fetched"], sid, model


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", default=os.path.expanduser("~/.pi/agent/sessions"))
    ap.add_argument("--out", default="examples/data/harness_requests.tsv")
    ap.add_argument("--min-chars", type=int, default=15)
    args = ap.parse_args()

    rows = []
    models = collections.Counter()
    for path in sorted(glob.glob(os.path.join(args.sessions, "*", "*.jsonl"))):
        for text, big, fetched, sid, model in session_rows(path):
            if len(text) < args.min_chars:
                continue
            rows.append((sid, model, big, fetched, text))
            models[model] += 1

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        fh.write("# session\tmodel\tis_large\tneeds_search\ttext\n")
        for sid, model, big, fetched, text in rows:
            fh.write(
                f"{escape(sid)}\t{escape(model)}\t{int(big)}\t{int(fetched)}\t{escape(text)}\n"
            )
    print(f"wrote {args.out}: {len(rows)} requests from {len(set(r[0] for r in rows))} sessions")
    print("models:", models.most_common(10))
    print(
        "labels: large=%d fetched=%d"
        % (sum(1 for r in rows if r[2]), sum(1 for r in rows if r[3]))
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
