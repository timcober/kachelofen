#!/usr/bin/env python3
"""Summarise step or kernel times per arm, and compare two arms.

    python3 timing_summary.py times.json --baseline old --candidate new \
        [--baseline-after old2] [--bimodal 0.02]

times.json maps each arm to a list of processes, each a list of times
(one process = one repetition; steps inside a process are autocorrelated):
    {"old": [[t, t, ...], [t, ...]], "new": [[...], ...], "old2": [[...]]}

Rules it applies:
- The summary is the mean over all samples of an arm, with the spread
  across processes (min and max of the per-process means) and the sample
  standard deviation. The median is printed only as a note.
- BIMODAL warning when mean and median differ by more than --bimodal
  (default 2 %): the median then flatters or hides a change; read the mean
  and look at the distribution.
- The ratio candidate/baseline is formed from the means, never as a mean
  of per-process ratios.
- With --baseline-after (the old arm run again after the new one), the
  change counts only if |ratio - 1| exceeds the old-to-old drift.
Exit 0 = summary printed and (if given) the change is outside the drift;
1 = the change is inside the drift or an arm has < 2 processes.
"""
import argparse
import json
import sys

import numpy as np


def summarise(processes):
    flat = np.concatenate([np.asarray(p, float) for p in processes])
    per_proc = [float(np.mean(p)) for p in processes]
    mean, median = float(flat.mean()), float(np.median(flat))
    return {'n_processes': len(processes), 'n': int(flat.size), 'mean': mean,
            'std': float(flat.std(ddof=1)) if flat.size > 1 else 0.0,
            'proc_min': min(per_proc), 'proc_max': max(per_proc), 'median': median,
            'mean_median_gap': abs(mean - median) / mean}


def compare(times, baseline, candidate, baseline_after=None, bimodal=0.02):
    out = {a: summarise(times[a]) for a in [baseline, candidate, baseline_after] if a}
    problems = [f'{a}: only {s["n_processes"]} process(es); use at least 3 for a gate'
                for a, s in out.items() if s['n_processes'] < 2]
    warnings = [f'BIMODAL {a}: mean and median differ by {s["mean_median_gap"]:.1%}; '
                'report the mean, look at the distribution' for a, s in out.items()
                if s['mean_median_gap'] > bimodal]
    ratio = out[candidate]['mean'] / out[baseline]['mean']
    res = {'summary': out, 'ratio': ratio,
           'ratio_median_note': out[candidate]['median'] / out[baseline]['median'],
           'warnings': warnings, 'problems': problems}
    if baseline_after:
        drift = abs(out[baseline_after]['mean'] / out[baseline]['mean'] - 1)
        res['drift'] = drift
        if abs(ratio - 1) <= drift:
            problems.append(f'change {ratio - 1:+.2%} is inside the old-to-old drift '
                            f'{drift:.2%}: not a measured change')
    return res


def main(argv=None):
    p = argparse.ArgumentParser(description='timing summary')
    p.add_argument('times')
    p.add_argument('--baseline', required=True)
    p.add_argument('--candidate', required=True)
    p.add_argument('--baseline-after')
    p.add_argument('--bimodal', type=float, default=0.02)
    a = p.parse_args(argv)
    with open(a.times) as f:
        times = json.load(f)
    r = compare(times, a.baseline, a.candidate, a.baseline_after, a.bimodal)
    for arm, s in r['summary'].items():
        print(f'{arm:10} mean {s["mean"]:.6g}  std {s["std"]:.3g}  per-process '
              f'{s["proc_min"]:.6g}..{s["proc_max"]:.6g}  ({s["n_processes"]} proc, {s["n"]} '
              f'samples)  note: median {s["median"]:.6g}')
    print(f'ratio {a.candidate}/{a.baseline} from means: {r["ratio"]:.4f} '
          f'(median ratio, note only: {r["ratio_median_note"]:.4f})')
    if 'drift' in r:
        print(f'old-to-old drift: {r["drift"]:.2%}')
    for w in r['warnings']:
        print(w)
    for x in r['problems']:
        print('FAIL', x)
    print('PASS' if not r['problems'] else f'{len(r["problems"])} problem(s)')
    return 1 if r['problems'] else 0


if __name__ == '__main__':
    sys.exit(main())
