#!/usr/bin/env python3
"""The three-column table, read out of the AlgoPerf harness's own result files.

Nothing here computes a measurement. Every number is read from a file the harness wrote:

* `scoring_results/<arm>_summary.csv` — the harness's own summary: the validation target, the
  best metric value on val, whether the target was reached, and the time to target.
* `scoring_results/scores.csv` — the harness's own performance-profile scores.
* `<arm>/mnist_pytorch/trial_*/eval_measurements.csv` — the harness's own per-eval measurements.

The table is: **quality** (the best validation metric the arm reached), **speed** (the harness's
own time to the validation target, in the submission's accumulated time, which is what the ruleset
scores), and **the incumbent** (the same three columns for the harness's own reference arms, on the
same workload, the same data, the same ruleset and the same tuning budget). The `REG-4` reservoir
floor is a row of its own: the closed-form read over a *random* projection of the same rank.

    python3 summarise.py --evidence_dir <the fetched harness output> --out <table.md>
"""

from __future__ import annotations

import argparse
import csv
import os
import pathlib
import sys

ARMS = [
    'closed_form_fold',
    'closed_form_fold_lift_spectral',
    'closed_form_fold_lift_random',
    'closed_form_fold_lift_none',
    'adamw',
    'momentum',
    'nesterov',
    'nadamw',
    'adafactor',
    'lamb',
    'sam',
]


def read_summary(path: pathlib.Path) -> dict:
    """The harness's own summary row for one arm."""
    if not path.exists():
        return {}
    rows = list(csv.DictReader(path.open()))
    if not rows:
        return {}
    return rows[0]


def read_trials(evidence_dir: pathlib.Path, arm: str) -> list[dict]:
    """The harness's own per-eval measurements for one arm, across its trials."""
    out = []
    trial_root = evidence_dir / arm / 'mnist_pytorch'
    if not trial_root.is_dir():
        return out
    for trial in sorted(trial_root.glob('trial_*')):
        csv_path = trial / 'eval_measurements.csv'
        if not csv_path.exists():
            continue
        with csv_path.open() as handle:
            for row in csv.DictReader(handle):
                row['_trial'] = trial.name
                out.append(row)
    return out


def fmt(value: str) -> str:
    if value is None or value == '':
        return '—'
    if value in ('inf', 'Infinity', '-inf'):
        return 'never'
    try:
        f = float(value)
    except ValueError:
        return value
    if abs(f) >= 1e4:
        return f'{f:.0f}'
    return f'{f:.4g}'


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence_dir', required=True)
    parser.add_argument('--out', default=None)
    args = parser.parse_args()
    evidence = pathlib.Path(args.evidence_dir)
    scoring = evidence / 'scoring_results'

    lines: list[str] = []
    lines.append('| arm | quality: best validation accuracy | speed: time to the 0.97 target (s) |')
    lines.append('|---|---|---|')
    rows_out = []
    for arm in ARMS:
        summary = read_summary(scoring / f'{arm}_summary.csv')
        if not summary:
            continue
        trials = read_trials(evidence, arm)
        accs = []
        times = []
        for row in trials:
            for key, value in row.items():
                if key.endswith('validation/accuracy') and value not in ('', None):
                    accs.append(float(value))
                if key == 'accumulated_submission_time' and value not in ('', None):
                    times.append(float(value))
        quality = max(accs) if accs else None
        target_time = summary.get('time to target on val (s)', '')
        reached = summary.get('val target reached', '')
        total = max(times) if times else None
        kind = 'ours' if arm.startswith('closed_form_fold') else 'incumbent'
        note = ''
        if reached not in ('True', 'true'):
            note = ' (target not reached)'
        lines.append(
            f'| {arm} ({kind}) | {fmt(str(quality)) if quality is not None else "—"} | '
            f'{fmt(target_time)}{note} |'
        )
        rows_out.append(
            {
                'arm': arm,
                'kind': kind,
                'best_validation_accuracy': quality,
                'time_to_target_s': target_time,
                'target_reached': reached,
                'total_submission_time_s': total,
                'source': f'scoring_results/{arm}_summary.csv',
            }
        )

    if (scoring / 'scores.csv').exists():
        lines.append('')
        lines.append("The harness's own performance-profile scores (`scoring_results/scores.csv`):")
        lines.append('')
        lines.append('```')
        lines.append((scoring / 'scores.csv').read_text().strip())
        lines.append('```')

    text = '\n'.join(lines) + '\n'
    if args.out:
        pathlib.Path(args.out).write_text(text)
        print(f'== wrote {args.out}')
    else:
        print(text)
    if args.out:
        import json

        pathlib.Path(str(args.out).replace('.md', '.json')).write_text(
            json.dumps(rows_out, indent=2) + '\n'
        )
        print(f"== wrote {str(args.out).replace('.md', '.json')}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
