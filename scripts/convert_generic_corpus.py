#!/usr/bin/env python3
"""Convert the generic routing corpus into the harness-adapter corpus format.

The source is `model-plane/eval/decisions_train.tsv` (`label<TAB>text`, two rows per task:
the instruction and its reference answer). The output is the same escaped TSV the harness
corpus uses, with:

  group          one group per task, so the prompt and its answer cannot leak across a split
  is_large       the label, unchanged
  needs_search   the keyword heuristic the decider example already uses (the source corpus
                 carries no search label)

Usage: python3 scripts/convert_generic_corpus.py <in.tsv> <out.tsv>
"""

from __future__ import annotations

import sys

SEARCH_HINTS = ("current", "latest", "2025", "2026")


def escape(text: str) -> str:
    return (
        text.replace("\\", "\\\\")
        .replace("\t", "\\t")
        .replace("\r", "\\r")
        .replace("\n", "\\n")
    )


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    src, dst = sys.argv[1], sys.argv[2]
    rows = []
    with open(src, errors="ignore") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            parts = line.split("\t", 1)
            if len(parts) != 2:
                continue
            label, text = parts[0].strip(), parts[1]
            if label not in ("0", "1"):
                continue
            rows.append((label, text))
    with open(dst, "w") as fh:
        fh.write("# group\tis_large\tneeds_search\ttext\n")
        for i, (label, text) in enumerate(rows):
            # Two rows per task: the instruction and its reference answer share a group.
            group = f"task-{i // 2:04d}"
            needs = int(any(h in text.lower() for h in SEARCH_HINTS))
            fh.write(f"{group}\t{label}\t{needs}\t{escape(text)}\n")
    print(f"wrote {dst}: {len(rows)} rows from {len(rows) // 2 + len(rows) % 2} tasks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
