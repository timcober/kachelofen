#!/usr/bin/env python3
"""Compare a device (or candidate) output with an expected one.

Usage as a library:
    from compare import report, check
    r = report(actual, expected, reference=ref64, sentinel=3.0, bf16=True)
    check(r, max_abs=..., max_rel_l2=..., max_abs_bias=..., max_ulp=...)

Usage from the shell (arrays saved with numpy.save):
    python3 compare.py actual.npy expected.npy [--reference ref.npy]
        [--sentinel 3.0] [--bf16] [--max-rel-l2 1e-3] [--max-ulp 1]
        [--max-abs-bias 1e-6] [--max-scale-bias 1e-3]

`expected` is what you gate against (usually the emulation). `reference`
(float64) is optional and gives the error and the mean bias against the
exact answer, for both actual and expected. The gate is frozen before the
run; this script only reports and checks it.
"""
import argparse
import json
import sys

import numpy as np


def _bf16_ordinal(x):
    """Monotone integer for BF16 values stored as float32 (for ulp counts)."""
    bits = (np.asarray(x, np.float32).view(np.uint32) >> 16).astype(np.int64)
    return np.where(bits & 0x8000, -(bits & 0x7FFF), bits)


class ShapeMismatch(ValueError):
    """The arrays cannot be compared element by element."""


def report(actual, expected, reference=None, sentinel=None, bf16=False):
    a = np.asarray(actual, np.float64)
    e = np.asarray(expected, np.float64)
    if a.shape != e.shape:
        raise ShapeMismatch(f'actual shape {a.shape}, expected {e.shape}')
    if reference is not None and np.shape(reference) != e.shape:
        raise ShapeMismatch(f'reference shape {np.shape(reference)}, expected {e.shape}')
    a, e = a.ravel(), e.ravel()
    r = {'n': int(a.size)}
    r['nan_actual'] = int(np.isnan(a).sum())
    r['nan_expected'] = int(np.isnan(e).sum())
    r['posinf_actual'], r['posinf_expected'] = int((a == np.inf).sum()), int((e == np.inf).sum())
    r['neginf_actual'], r['neginf_expected'] = int((a == -np.inf).sum()), int((e == -np.inf).sum())
    # Count each position once, including opposite infinities and NaN vs infinity.
    finite = np.isfinite(a) & np.isfinite(e)
    same = finite | (a == e) | (np.isnan(a) & np.isnan(e))
    r['nonfinite_mismatch'] = int(np.count_nonzero(~same))
    if sentinel is not None:
        r['sentinel_left'] = int((a == sentinel).sum() - (e == sentinel).sum())
    af, ef = (a, e) if finite.all() else (a[finite], e[finite])
    d = af - ef
    r['max_abs'] = float(np.abs(d).max()) if d.size else 0.0
    r['mean_abs'] = float(np.abs(d).mean()) if d.size else 0.0
    r['mean_bias'] = float(d.mean()) if d.size else 0.0
    # A scale error (actual = (1+s) * expected) cancels in mean_bias on
    # zero-mean data; the least-squares slope minus 1 shows it.
    den = float(np.dot(ef, ef))
    r['scale_bias'] = float(np.dot(ef, d) / den) if den else 0.0
    norm = float(np.linalg.norm(ef))
    r['rel_l2'] = float(np.linalg.norm(d) / norm) if norm else float(np.linalg.norm(d))
    r['bit_equal'] = bool(np.array_equal(np.asarray(actual, np.float32).view(np.uint32),
                                         np.asarray(expected, np.float32).view(np.uint32)))
    if bf16:
        ulp = np.abs(_bf16_ordinal(actual).ravel() - _bf16_ordinal(expected).ravel())
        r['ulp_hist'] = {str(k): int((ulp == k).sum()) for k in range(4)}
        r['ulp_hist']['>3'] = int((ulp > 3).sum())
        r['ulp_max'] = int(ulp.max()) if ulp.size else 0
    if reference is not None:
        ref = np.asarray(reference, np.float64).ravel()
        scale = float(np.linalg.norm(ref)) or 1.0
        for name, x in (('actual', a), ('expected', e)):
            err = x - ref
            r[f'{name}_vs_ref_rel_l2'] = float(np.linalg.norm(err) / scale)
            r[f'{name}_vs_ref_mean_bias'] = float(err.mean())
        ea, ee = r['actual_vs_ref_rel_l2'], r['expected_vs_ref_rel_l2']
        r['error_ratio'] = float(ea / ee) if ee else (0.0 if ea == 0 else float('inf'))
    return r


def check(r, max_abs=None, max_rel_l2=None, max_abs_bias=None, max_ulp=None,
          max_error_ratio=None, max_scale_bias=None):
    """Return a list of failed gate items (empty list: pass)."""
    fails = []
    if r['nan_actual'] != r['nan_expected']:
        fails.append(f"NaN count {r['nan_actual']} vs {r['nan_expected']}")
    for s in ('posinf', 'neginf'):
        if r.get(f'{s}_actual', 0) != r.get(f'{s}_expected', 0):
            fails.append(f"{s} count {r[f'{s}_actual']} vs {r[f'{s}_expected']}")
    if r.get('nonfinite_mismatch', 0):
        fails.append(f"{r['nonfinite_mismatch']} positions differ in nonfinite category")
    if r.get('sentinel_left', 0) > 0:
        fails.append(f"{r['sentinel_left']} elements still hold the sentinel")
    limits = (('max_abs', max_abs), ('rel_l2', max_rel_l2), ('ulp_max', max_ulp),
              ('error_ratio', max_error_ratio))
    for key, limit in limits:
        if limit is not None and r.get(key) is not None and r[key] > limit:
            fails.append(f'{key} {r[key]:.6g} > {limit:.6g}')
    if max_abs_bias is not None and abs(r['mean_bias']) > max_abs_bias:
        fails.append(f"|mean_bias| {abs(r['mean_bias']):.6g} > {max_abs_bias:.6g}")
    if max_scale_bias is not None and abs(r['scale_bias']) > max_scale_bias:
        fails.append(f"|scale_bias| {abs(r['scale_bias']):.6g} > {max_scale_bias:.6g}")
    return fails


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    p.add_argument('actual')
    p.add_argument('expected')
    p.add_argument('--reference')
    p.add_argument('--sentinel', type=float)
    p.add_argument('--bf16', action='store_true')
    p.add_argument('--max-abs', type=float)
    p.add_argument('--max-rel-l2', type=float)
    p.add_argument('--max-abs-bias', type=float)
    p.add_argument('--max-ulp', type=int)
    p.add_argument('--max-error-ratio', type=float)
    p.add_argument('--max-scale-bias', type=float)
    args = p.parse_args(argv)
    ref = np.load(args.reference) if args.reference else None
    try:
        r = report(np.load(args.actual), np.load(args.expected), ref, args.sentinel, args.bf16)
    except ShapeMismatch as exc:
        print(json.dumps({'gate': 'FAIL', 'failures': [str(exc)]}))
        return 1
    fails = check(r, args.max_abs, args.max_rel_l2, args.max_abs_bias, args.max_ulp,
                  args.max_error_ratio, args.max_scale_bias)
    r['gate'] = 'PASS' if not fails else 'FAIL'
    r['failures'] = fails
    print(json.dumps(r, indent=2))
    return 0 if not fails else 1


if __name__ == '__main__':
    sys.exit(main())
