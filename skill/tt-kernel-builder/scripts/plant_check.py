#!/usr/bin/env python3
"""Planted-fault check: every plant must make its named test fail.

A plant is a text substitution in one file. For each plant, this script
copies the project to a scratch directory, applies the substitution
(the anchor must occur exactly once), runs the named test command there,
and records whether it failed. It also runs a control (no plant) that must
pass. The original files are never modified.

Plants file (JSON):
[
  {"name": "skip-last-block",
   "file": "my_kernel.py",
   "old": "for t in range(0, n, block):",
   "new": "for t in range(0, n - block, block):",
   "test": "python3 -m pytest -q tests/test_my_kernel.py::test_emulation_matches_reference"}
]

Usage:
    python3 plant_check.py PROJECT_DIR plants.json [--control "pytest -q tests"]

Exit code 0 only if the control passes and every plant fails its test.
PYTHONDONTWRITEBYTECODE=1 is set for every run: a same-size edit can
otherwise run a stale .pyc.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

IGNORE = shutil.ignore_patterns('.git', '__pycache__', '*.pyc', '.pytest_cache')


def run(cmd, cwd, timeout):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    try:
        p = subprocess.run(cmd, shell=True, cwd=cwd, env=env, timeout=timeout,
                           capture_output=True, text=True)
        return p.returncode, (p.stdout + p.stderr)[-2000:]
    except subprocess.TimeoutExpired:
        return 'timeout', ''


def apply_plant(root, plant):
    path = os.path.join(root, plant['file'])
    with open(path) as f:
        text = f.read()
    count = text.count(plant['old'])
    if count != 1:
        raise ValueError(f"plant {plant['name']}: anchor occurs {count} times in {plant['file']}")
    with open(path, 'w') as f:
        f.write(text.replace(plant['old'], plant['new']))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('project')
    p.add_argument('plants')
    p.add_argument('--control', help='command that must pass on the unplanted copy')
    p.add_argument('--timeout', type=int, default=600)
    args = p.parse_args(argv)
    with open(args.plants) as f:
        plants = json.load(f)
    if not plants:
        print('no plants given: nothing is checked')
        return 1
    results, ok = [], True
    with tempfile.TemporaryDirectory() as tmp:
        control_cmds = [args.control] if args.control else sorted({pl['test'] for pl in plants})
        base = os.path.join(tmp, 'control')
        shutil.copytree(args.project, base, ignore=IGNORE)
        for cmd in control_cmds:
            code, tail = run(cmd, base, args.timeout)
            passed = code == 0
            ok &= passed
            results.append({'name': 'control', 'test': cmd, 'exit': code,
                            'verdict': 'PASS' if passed else 'CONTROL FAILED', 'tail': '' if passed else tail})
        for i, plant in enumerate(plants):
            work = os.path.join(tmp, f'plant{i}')
            shutil.copytree(args.project, work, ignore=IGNORE)
            try:
                apply_plant(work, plant)
            except ValueError as e:
                ok = False
                results.append({'name': plant['name'], 'verdict': 'BAD ANCHOR', 'error': str(e)})
                continue
            code, tail = run(plant['test'], work, args.timeout)
            caught = code not in (0,)
            ok &= caught
            results.append({'name': plant['name'], 'test': plant['test'], 'exit': code,
                            'verdict': 'CAUGHT' if caught else 'MISSED', 'tail': '' if caught else tail})
    for r in results:
        print(f"{r['verdict']:15} {r['name']}  {r.get('test', r.get('error', ''))}")
    caught = sum(r['verdict'] == 'CAUGHT' for r in results)
    print(f'plants caught: {caught} of {len(plants)}; overall: {"PASS" if ok else "FAIL"}')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
