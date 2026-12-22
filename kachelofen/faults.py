"""Measure detection of declared emulator mistakes in a trusted host fixture."""
import argparse
import json
import platform
import tempfile
from pathlib import Path

import numpy as np

from . import check


def evaluate(task):
    task = Path(task).resolve()
    spec = json.loads((task / 'task.json').read_text())
    plants = spec['host_faults']
    if not plants:
        raise ValueError('host_faults must contain at least one fault')
    control = check.check(task, stages=['host'])
    report = dict(task=spec['name'], seeds=spec['seeds'], kachelofen=control['kachelofen'],
                  python=platform.python_version(), numpy=np.__version__, files=control['files'],
                  control=control['verdict'], trials=[])
    if control['verification'] != 'HOST_VERIFIED':
        report['control_failures'] = sorted({f['class'] for f in control['failures']})
        return report
    source = (task / 'candidate/emulate.py').read_text()
    for plant in plants:
        old, new = plant['replace'], plant['with_text']
        if source.count(old) != 1 or old == new:
            raise ValueError(f"{plant['name']}: expected one changed site")
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            check.build_clean(task, task, work)
            path = work / 'candidate/emulate.py'
            path.write_text(source.replace(old, new))
            ev = check.check(work, frozen=task, stages=['host'])
        observed = sorted({f['class'] for f in ev['failures']})
        expected = sorted(plant['expect'])
        result = 'wrong reason'
        if ev['verdict'] == 'pass':
            result = 'escaped'
        elif ev['verdict'] == 'fail' and observed and observed == expected:
            result = 'caught'
        report['trials'].append(dict(name=plant['name'], expected=expected, observed=observed,
                                     result=result, sha256=ev['files']['candidate/emulate.py']))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', type=Path)
    report = evaluate(parser.parse_args().task)
    print(json.dumps(report, indent=2))
    return int(report['control'] != 'pass' or any(t['result'] != 'caught' for t in report['trials']))


if __name__ == '__main__':
    raise SystemExit(main())
