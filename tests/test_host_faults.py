import json
import shutil

from kachelofen import check, faults

SOURCE = check.ROOT / 'examples/host-faults'


def test_plants_and_control():
    report = faults.evaluate(SOURCE)
    assert report['control'] == 'pass'
    assert len(report['trials']) == 5
    assert all(t['result'] == 'caught' for t in report['trials'])
    assert len({t['sha256'] for t in report['trials']}) == 5


def test_false_success_and_wrong_reason(tmp_path):
    task = tmp_path / 'work'
    shutil.copytree(SOURCE, task)
    spec = json.loads((task / 'task.json').read_text())
    spec['host_faults'] = [
        dict(name='no effect', replace='return {', with_text='pass\n    return {', expect=['host:bits']),
        dict(name='wrong failure', replace='return {', with_text='raise ValueError()\n    return {',
             expect=['host:bits'])]
    (task / 'task.json').write_text(json.dumps(spec))
    report = faults.evaluate(task)
    assert [t['result'] for t in report['trials']] == ['escaped', 'wrong reason']
    (task / 'candidate/emulate.py').write_text('raise RuntimeError()')
    report = faults.evaluate(task)
    assert report['control'] == 'fail' and report['trials'] == []
