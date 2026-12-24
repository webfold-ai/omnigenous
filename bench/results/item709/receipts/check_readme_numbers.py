#!/usr/bin/env python3
"""The README's numbers, checked against the committed receipts (the item 710 check, G2 - reused for item 709 at the v0.5.0 rebase).

Every number in README.md must be found in a committed receipt file under this directory - any
file but README.md, this script and its own output. A number is a run of digits with optional
thousand separators or a decimal part, not inside a longer word (commit shas, identifiers); the
comparison ignores thousand separators. Every miss is printed; the exit is 1 when there is one.

    python3 check_readme_numbers.py            # prints the misses, exits 1 on any
    python3 check_readme_numbers.py --list     # also prints every number with its first witness
"""
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent
README = ROOT / "README.md"
OUTPUT = ROOT / "check-output.txt"
SELF = pathlib.Path(__file__).resolve().name
NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")
# Numbers that are names, not measurements, with the reason each is not looked for in a receipt.
ALLOW = {
    "3090": "the RTX 3090 Ti product name - the owner's desktop host, whose lease the item 709 lane owns",
    "3060": "the RTX 3060 product name - the build box's card, under the item lease",
    "20261219": "the date part of a receipt file name's hold stamp - a name, not a measurement",
    "20261220": "the date part of a receipt file name's hold stamp - a name, not a measurement",
    "20261221": "the date part of a receipt file name's hold stamp - a name, not a measurement",
    "20261222": "the date part of a receipt file name's hold stamp - a name, not a measurement",
    "20261224": "the date part of a receipt file name's hold stamp - a name, not a measurement",
    "688": "the Orca item number of the record the Prism fork row is quoted from - a name",
    "1838": "the Prism fork's prefill figure, QUOTED from the item 688 record and not re-run here: that record is its receipt, named on the row",
    "93.33": "the Prism fork's decode figure, QUOTED from the item 688 record and not re-run here: that record is its receipt, named on the row",
    "2562048": "the bench's --ctx argument (the two context lengths it runs) - a command, not a measurement",
    "1464": "the --vs-cpu limits argument (the layer depths it probes) - a command, not a measurement",
    "3264": "the brace-expanded chunk widths in receipt file names (dev-chunk{32,64}) - names, not measurements",
    "054539": "the time part of a receipt file name's hold stamp - a name, not a measurement",
    "060207": "the time part of a receipt file name's hold stamp - a name, not a measurement",
    "8098": "the leading digits of the stacked head commit 8098ce1f named in a section title - a name",
}


def corpus():
    files = sorted(
        p
        for p in ROOT.rglob("*")
        if p.is_file()
        and p.name not in (README.name, SELF, OUTPUT.name)
        and p.suffix != ".py"
    )
    return files, "\n".join(p.read_text(errors="replace").replace(",", "") for p in files)


def main():
    list_all = "--list" in sys.argv[1:]
    readme = README.read_text()
    files, text = corpus()
    misses, seen = [], {}
    for m in NUMBER.finditer(readme):
        raw = m.group(0)
        tok = raw.replace(",", "")
        line = readme.count("\n", 0, m.start()) + 1
        if tok in ALLOW:
            print(f"  allowed  {tok}  (README.md:{line}): {ALLOW[tok]}")
            continue
        if tok in text:
            seen.setdefault(tok, line)
            continue
        misses.append((line, raw))
    print(f"README.md: {len(seen) + len(set(r.replace(',', '') for _, r in misses))} distinct numbers; "
          f"{len(files)} receipt files searched; {len(misses)} occurrence(s) in no receipt")
    for line, raw in misses:
        print(f"  README.md:{line}: {raw}")
    if list_all:
        for tok in sorted(seen, key=lambda t: (len(t), t)):
            print(f"  ok  {tok}  (README.md:{seen[tok]})")
    return 1 if misses else 0


if __name__ == "__main__":
    sys.exit(main())
