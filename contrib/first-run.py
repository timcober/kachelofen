"""Check the installed CLI on a correct square and a deliberately wrong copy."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

TASK = Path(__file__).resolve().parents[1] / 'tasks' / 'square-eltwise'


def check(folder, name, expected):
    report = folder / f'{name}.json'
    run = subprocess.run([sys.executable, '-m', 'kachelofen', 'check', str(folder / 'task'), '--stages', 'static,host',
                          '--out', str(report)], cwd=TASK.parents[1], capture_output=True, text=True)
    if not report.is_file():
        raise SystemExit(run.stderr or run.stdout or 'Missing judge report')
    evidence = json.loads(report.read_text())
    stages = [(s['stage'], s['status']) for s in evidence['stages']]
    failures = {f['class'] for f in evidence['failures']}
    if (run.returncode != int(expected == 'fail') or evidence['verdict'] != expected
            or stages != [('static', 'pass'), ('host', expected)]
            or (expected == 'fail' and 'host:gate' not in failures)):
        raise SystemExit(f'Unexpected result for {name}\n{run.stdout}{run.stderr}')
    print(f'{name}: static pass, host {expected}' +
          (' (expected host:gate)' if expected == 'fail' else ''))


def main():
    with tempfile.TemporaryDirectory(prefix='kachelofen-first-run-') as tmp:
        folder = Path(tmp)
        task = folder / 'task'
        shutil.copytree(TASK, task, ignore=shutil.ignore_patterns('fixed', '__pycache__', '.pytest_cache'))
        check(folder, 'square', 'pass')
        (task / 'candidate' / 'emulate.py').write_text(
            "def emulate(x):\n    return {'y': x + x}\n")
        check(folder, 'double instead of square', 'fail')
    print('Host checks complete. Device correctness and speed remain untested.')


if __name__ == '__main__':
    main()
