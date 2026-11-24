#!/usr/bin/env python3
"""The three-column table, read out of the AlgoPerf harness's own result files.

Nothing here computes a measurement. Every number is read from a file the harness wrote:

* `scoring_results/<arm>_summary.csv` — the harness's own summary, one row per tuning trial: the
  validation target, whether the target was reached, the best metric value on val, the time to
  that best eval, and the time to the target.
* `scoring_results/time_to_targets.csv` — the harness's own time-to-target table.
* `<arm>/study_0/mnist_pytorch/trial_*/eval_measurements.csv` — the harness's own per-eval
  measurements, and `<arm>/study_0/mnist_pytorch/trial_*/hparams.json` — the harness's own tuned
  hyperparameters.

The table is: **quality** (the best validation metric the arm reached), **speed** (the harness's
own time to the validation target, in the submission's accumulated time, which is what the ruleset
scores; and, because no arm reached the target on this hardware, the time at which the arm reached
its own best), and **the incumbent** (the same three columns for the harness's own reference arms,
on the same workload, the same data, the same ruleset and the same tuning budget). The `REG-4`
reservoir floor is a row of its own: the closed-form read over a *random* projection of the same
rank.

    python3 summarise.py --evidence_dir <the fetched harness output> --out <table.md>
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib

ARMS = [
    'closed_form_fold',
    'closed_form_fold_lift_spectral',
    'closed_form_fold_lift_random',
    'closed_form_fold_lift_none',
    'adamw',
    'momentum',
    'nesterov',
    'nadamw',
    'sam',
]

KIND = {
    'closed_form_fold': 'ours (the arm)',
    'closed_form_fold_lift_spectral': 'ours — the solved lift',
    'closed_form_fold_lift_random': 'ours — REG-4 reservoir floor',
    'closed_form_fold_lift_none': 'ours — no lift (control)',
}


def read_summary(path: pathlib.Path) -> list[dict]:
    """The harness's own summary rows for one arm (one per tuning trial)."""
    if not path.exists():
        return []
    with path.open() as handle:
        return list(csv.DictReader(handle))


def trial_root(evidence_dir: pathlib.Path, arm: str) -> pathlib.Path | None:
    for candidate in (
        evidence_dir / arm / 'study_0' / 'mnist_pytorch',
        evidence_dir / arm / 'mnist_pytorch',
    ):
        if candidate.is_dir():
            return candidate
    return None


def read_trials(evidence_dir: pathlib.Path, arm: str) -> list[dict]:
    """The harness's own per-eval measurements and tuned hyperparameters for one arm."""
    out: list[dict] = []
    root = trial_root(evidence_dir, arm)
    if root is None:
        return out
    for trial in sorted(root.glob('trial_*')):
        csv_path = trial / 'eval_measurements.csv'
        if not csv_path.exists():
            continue
        with csv_path.open() as handle:
            rows = list(csv.DictReader(handle))
        hparams_path = trial / 'hparams.json'
        hparams = {}
        if hparams_path.exists():
            try:
                hparams = json.loads(hparams_path.read_text())
            except json.JSONDecodeError:
                hparams = {}
        accs = [
            float(r['validation/accuracy'])
            for r in rows
            if r.get('validation/accuracy') not in ('', None)
        ]
        times = [
            float(r['accumulated_submission_time'])
            for r in rows
            if r.get('accumulated_submission_time') not in ('', None)
        ]
        out.append(
            {
                'trial': trial.name,
                'best_validation_accuracy_from_measurements': max(accs) if accs else None,
                'last_submission_time_s': max(times) if times else None,
                'hparams': hparams,
            }
        )
    return out


def fmt(value) -> str:
    if value is None or value == '':
        return '—'
    text = str(value)
    if text in ('inf', 'Infinity', '-inf'):
        return 'never'
    try:
        f = float(text)
    except ValueError:
        return text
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
    lines.append('| arm | quality: best validation accuracy (target 0.97) | speed: time to the target (s) | speed: time to its own best (s) |')
    lines.append('|---|---|---|---|')
    rows_out = []
    for arm in ARMS:
        summary = read_summary(scoring / f'{arm}_summary.csv')
        if not summary:
            continue
        trials = read_trials(evidence, arm)
        best = max(float(r['best metric value on val']) for r in summary)
        reached = any(str(r['val target reached']).lower() == 'true' for r in summary)
        target_times = [r['time to target on val (s)'] for r in summary]
        best_times = [float(r['time to best eval on val (s)']) for r in summary]
        target_time = 'never' if not reached else f'{min(float(t) for t in target_times):.4g}'
        kind = KIND.get(arm, 'incumbent (the harness\'s own)')
        lines.append(
            f'| {kind} — `{arm}` | {best:.4f} | {target_time} | {min(best_times):.4g} |'
        )
        rows_out.append(
            {
                'arm': arm,
                'kind': kind,
                'best_validation_accuracy': best,
                'target_reached': reached,
                'time_to_target_s': target_time,
                'time_to_best_eval_s': min(best_times),
                'per_trial_from_the_harness_summary': summary,
                'per_trial_measurements': trials,
                'source': f'scoring_results/{arm}_summary.csv',
            }
        )

    if (scoring / 'time_to_targets.csv').exists():
        lines.append('')
        lines.append("The harness's own time-to-target table (`scoring_results/time_to_targets.csv`):")
        lines.append('')
        lines.append('```')
        lines.append((scoring / 'time_to_targets.csv').read_text().strip())
        lines.append('```')
        lines.append('')
        lines.append(
            'The harness\'s own performance-profile step (`scores.csv`) could not be produced: '
            '`scoring/performance_profile.py` indexes the nine *base* workloads, and MNIST is not '
            'one of them (`KeyError: "None of [Index([...criteo1tb...wmt])] are in the '
            '[columns]"`). The per-arm summaries above are the harness\'s own output and do not '
            'depend on that step.'
        )

    text = '\n'.join(lines) + '\n'
    if args.out:
        pathlib.Path(args.out).write_text(text)
        print(f'== wrote {args.out}')
        json_path = str(args.out).replace('.md', '.json')
        pathlib.Path(json_path).write_text(json.dumps(rows_out, indent=2) + '\n')
        print(f'== wrote {json_path}')
    else:
        print(text)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
