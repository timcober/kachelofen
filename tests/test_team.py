"""Team mode: plan, claim, submit, batch, run and collect, with a fake chip judge."""
import json
import os
import shutil
import sys
import tarfile
import threading
from pathlib import Path

import pytest

from kachelofen import check, loop, team
from kachelofen.__main__ import main
from test_check import EMULATE, KERNEL, make_task

# A judge command for the chip machine. VERDICTS maps a kernel folder to the
# classes of each call in turn; [] is a pass, None writes no evidence.
JUDGE = '''#!{py}
import json, sys
from pathlib import Path
sys.path.insert(0, {root!r})
from kachelofen import team
a = sys.argv
work, frozen = Path(a[2]), Path(a[a.index("--frozen") + 1])
stages, out = a[a.index("--stages") + 1].split(","), Path(a[a.index("--out") + 1])
plan = json.loads(Path({plan!r}).read_text())
seen = Path({plan!r} + ".seen")
calls = json.loads(seen.read_text()) if seen.exists() else []
name = work.parent.name
todo = plan.get(name, [["device:gate"]] if name == "control-wrong" else [[]])
got = todo[min(calls.count(name), len(todo) - 1)]
seen.write_text(json.dumps(calls + [name]))
SPEED = {{"speedup": 0.93, "sustained": {{"speedup": 1.16, "speedup_cycles": 1.26,
          "candidate": {{"joule_per_call": 0.339}}, "baseline": {{"joule_per_call": 0.414}}}}}}
if got is not None:
    bad = {{c.split(":")[0] for c in got}}
    ev = {{"verdict": "fail" if got else "pass", "files": team.judged_files(work, frozen),
          "failures": [{{"class": c, "message": ""}} for c in got],
          "stages": [{{"stage": s, "status": "fail" if s in bad else "pass",
                      "metrics": SPEED if s == "speed" else {{}}}} for s in stages]}}
    out.write_text(json.dumps(ev))
'''


@pytest.fixture
def task(tmp_path):
    t = make_task(tmp_path)
    (t / 'baseline.py').write_text('def run(device, inputs):\n    return {}\n')
    return t


@pytest.fixture
def tm(tmp_path):
    team.init(tmp_path / 'team', 'MFU %', 'max', 50)
    return tmp_path / 'team'


def finished_run(root, task, name, kernel=KERNEL, stages=('static', 'host', 'sim')):
    """A loop run as loop.loop leaves it, with a simulator pass."""
    run = root / 'runs' / name
    loop.freeze(task, run / 'frozen')
    shutil.copytree(task / 'candidate', run / 'work' / 'candidate')
    (run / 'work' / 'candidate' / 'kernel.py').write_text(kernel)
    (run / 'rounds' / '01').mkdir(parents=True)
    ev = {'verdict': 'pass', 'files': team.judged_files(run / 'work', run / 'frozen'),
          'failures': [], 'stages': [{'stage': s, 'status': 'pass', 'metrics': {}} for s in stages]}
    (run / 'rounds' / '01' / 'evidence.json').write_text(json.dumps(ev))
    return run


def handed_in(tm, tmp_path, task, *names):
    for i, n in enumerate(names):
        team.add(tm, n, task, gain=len(names) - i)
        team.claim(tm, 'a', n)
        team.submit(tm, 'a', n, finished_run(tmp_path, task, n, KERNEL + f'# {n}\n'))


def on_chip(tm, tmp_path, plan=None):
    """Pack, unpack in another folder, run with the fake judge."""
    b = team.batch(tm, tmp_path / 'b.tar.gz')
    with tarfile.open(b['tar']) as t:
        t.extractall(tmp_path / 'box', filter='data')
    (tmp_path / 'plan.json').write_text(json.dumps(plan or {}))
    j = tmp_path / 'judge'
    j.write_text(JUDGE.format(py=sys.executable, root=str(check.ROOT), plan=str(tmp_path / 'plan.json')))
    j.chmod(0o755)
    d = next((tmp_path / 'box').iterdir())
    return d, team.run(d, j, say=lambda s: None)


def states(tm):
    return {r['name']: r['state'] for r in team.status(tm)['kernels']}


def test_each_session_takes_the_largest_open_gain(tm, task):
    for n, g in (('small', 1), ('large', 9), ('middle', 3)):
        team.add(tm, n, task, g)
    assert [team.claim(tm, f's{i}')['name'] for i in range(3)] == ['large', 'middle', 'small']
    owners = {r['name']: r['owner'] for r in team.status(tm)['kernels']}
    assert owners == {'large': 's0', 'middle': 's1', 'small': 's2'}
    assert team.claim(tm, 's3') is None


def test_sessions_at_the_same_time_never_share_a_kernel(tm, task):
    for i in range(20):
        team.add(tm, f'k{i}', task, 1)
    got, start = [], threading.Barrier(8)

    def session(i):
        start.wait()
        while (p := team.claim(tm, f's{i}')):
            got.append(p['name'])
    ts = [threading.Thread(target=session, args=(i,)) for i in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(got) == 20 and len(set(got)) == 20


def test_a_claimed_kernel_is_refused_and_can_be_released(tm, task):
    team.add(tm, 'k', task, 1)
    team.claim(tm, 'a', 'k')
    with pytest.raises(team.Refused, match='belongs to a'):
        team.claim(tm, 'b', 'k')
    with pytest.raises(team.Refused, match='not claimed by b'):
        team.release(tm, 'b', 'k')
    team.release(tm, 'a', 'k')
    assert states(tm) == {'k': 'open'}


def test_submit_wants_a_simulator_pass(tm, tmp_path, task):
    team.add(tm, 'k', task, 1)
    team.claim(tm, 'a', 'k')
    with pytest.raises(team.Refused, match='no pass'):
        team.submit(tm, 'a', 'k', finished_run(tmp_path, task, 'r', stages=('static', 'host')))


def test_submit_refuses_files_changed_after_the_pass(tm, tmp_path, task):
    team.add(tm, 'k', task, 1)
    team.claim(tm, 'a', 'k')
    run = finished_run(tmp_path, task, 'r')
    (run / 'work' / 'candidate' / 'kernel.py').write_text(KERNEL + '# later\n')
    with pytest.raises(team.Refused, match='changed after.*kernel.py'):
        team.submit(tm, 'a', 'k', run)


def test_submit_refuses_another_task_and_another_owner(tm, tmp_path, task):
    team.add(tm, 'k', task, 1)
    team.claim(tm, 'a', 'k')
    run = finished_run(tmp_path, task, 'r')
    with pytest.raises(team.Refused, match='not claimed by b'):
        team.submit(tm, 'b', 'k', run)
    (task / 'reference.py').write_text('# another reference\n')
    with pytest.raises(team.Refused, match='other task files'):
        team.submit(tm, 'a', 'k', run)


def test_submit_takes_a_real_loop_run(tm, tmp_path, task, monkeypatch):
    """The real loop and judge; only the simulator's result is added by hand."""
    (task / 'candidate/emulate.py').unlink()
    agent = tmp_path / 'agent.py'
    agent.write_text(f'import pathlib\npathlib.Path("candidate/emulate.py").write_text({EMULATE!r})\n')
    r = loop.loop(task, f'{sys.executable} {agent}', rounds=1, stages=['static', 'host'],
                  runs=tmp_path / 'runs')
    assert r['stop'] == 'pass', r
    ev = Path(r['run']) / 'rounds' / '01' / 'evidence.json'
    d = json.loads(ev.read_text())
    d['stages'].append({'stage': 'sim', 'status': 'pass', 'metrics': {}})
    ev.write_text(json.dumps(d))
    team.add(tm, 'k', task, 1)
    team.claim(tm, 'a', 'k')
    team.submit(tm, 'a', 'k', r['run'])
    assert states(tm) == {'k': 'waiting'}


def test_one_bad_kernel_does_not_stop_the_others(tm, tmp_path, task):
    handed_in(tm, tmp_path, task, 'right', 'false', 'crawls', 'hangs', 'after')
    d, ok = on_chip(tm, tmp_path, {'false-01': [['device:gate']], 'crawls-01': [['speed:slower']],
                                   'hangs-01': [['device:timeout']]})
    assert ok and set(states(tm).values()) == {'on-chip'}
    team.collect(tm, d)
    assert states(tm) == {'right': 'accepted', 'false': 'wrong', 'crawls': 'slow',
                          'hangs': 'wrong', 'after': 'accepted'}
    ran = [o['id'] for o in json.loads((d / 'results' / 'order.json').read_text())['runs']]
    assert ran[ran.index('hangs-01') + 1] == 'control-right'  # the chip is checked again



def test_the_table_shows_the_sustained_speed_up_and_the_energy(tm, tmp_path, task):
    """A chip run: the table showed the unloaded speed-up (0.93x) of an accepted kernel."""
    handed_in(tm, tmp_path, task, 'k')
    d, ok = on_chip(tm, tmp_path)
    team.collect(tm, d)
    r = json.loads(next((tm / 'kernels' / 'k' / 'submissions').iterdir()).joinpath('result.json').read_text())
    assert (r['speedup'], r['speedup_unloaded'], r['speedup_cycles']) == (1.16, 0.93, 1.26)
    assert (round(r['mj_candidate'], 6), round(r['mj_baseline'], 6)) == (339.0, 414.0)
    assert abs(r['energy_ratio'] - 339 / 414) < 1e-12
    row = [x for x in team.table(team.status(tm)).splitlines() if x.startswith('k ')][0]
    assert '1.16x' in row and '339.0/414.0' in row and '0.93' not in row


def test_more_energy_per_call_is_slow_not_wrong(tm, tmp_path, task):
    handed_in(tm, tmp_path, task, 'hot', 'both')
    d, _ = on_chip(tm, tmp_path, {'hot-01': [['speed:energy']],
                                  'both-01': [['speed:energy', 'speed:slower']]})
    team.collect(tm, d)
    assert states(tm) == {'hot': 'slow', 'both': 'slow'}


def test_a_damaged_chip_judges_nobody(tm, tmp_path, task):
    """After the hang the right control fails: the hanging kernel and the later
    one get no verdict, the earlier one has no good control behind it."""
    handed_in(tm, tmp_path, task, 'first', 'hangs', 'after')
    d, ok = on_chip(tm, tmp_path, {'hangs-01': [None], 'control-right': [[], ['device:gate']]})
    assert not ok
    team.collect(tm, d)
    assert set(states(tm).values()) == {'waiting'}
    assert 'after-01' not in json.loads((tmp_path / 'plan.json.seen').read_text())


@pytest.mark.parametrize('plan', [
    {'control-wrong': [[]]},                    # the judge passes a wrong kernel
    {'control-wrong': [['env:missing']]},       # it failed, but not for its fault
    {'control-right': [['device:gate']]},       # the judge fails a right kernel
])
def test_no_verdict_without_both_controls(tm, tmp_path, task, plan):
    handed_in(tm, tmp_path, task, 'k')
    d, ok = on_chip(tm, tmp_path, plan)
    team.collect(tm, d)
    assert not ok and states(tm) == {'k': 'waiting'}
    assert 'k-01' not in json.loads((tmp_path / 'plan.json.seen').read_text())


def test_collect_refuses_evidence_for_other_files(tm, tmp_path, task):
    handed_in(tm, tmp_path, task, 'k')
    d, _ = on_chip(tm, tmp_path)
    p = d / 'results' / 'k-01' / 'evidence.json'
    ev = json.loads(p.read_text())
    ev['files']['candidate/kernel.py'] = '0' * 64
    p.write_text(json.dumps(ev))
    with pytest.raises(team.Refused, match='other files'):
        team.collect(tm, d)
    assert states(tm) == {'k': 'on-chip'}


def test_a_pass_without_the_speed_stage_is_not_accepted(tm, tmp_path, task):
    handed_in(tm, tmp_path, task, 'k')
    d, _ = on_chip(tm, tmp_path)
    p = d / 'results' / 'k-01' / 'evidence.json'
    ev = json.loads(p.read_text())
    ev['stages'] = [s for s in ev['stages'] if s['stage'] != 'speed']
    p.write_text(json.dumps(ev))
    team.collect(tm, d)
    assert states(tm) == {'k': 'wrong'}


def test_a_slow_kernel_goes_back_and_comes_again(tm, tmp_path, task):
    handed_in(tm, tmp_path, task, 'k')
    d, _ = on_chip(tm, tmp_path, {'k-01': [['speed:slower']]})
    team.collect(tm, d)
    with pytest.raises(team.Refused, match='no kernel is waiting'):
        team.batch(tm, tmp_path / 'c.tar.gz')
    team.submit(tm, 'a', 'k', finished_run(tmp_path, task, 'second', KERNEL + '# faster\n'))
    r = team.status(tm)['kernels'][0]
    assert (r['state'], r['submissions']) == ('waiting', 2)


def test_batch_refuses_a_submission_changed_in_the_team_folder(tm, tmp_path, task):
    handed_in(tm, tmp_path, task, 'k')
    (team.last(tm / 'kernels' / 'k') / 'work' / 'candidate' / 'kernel.py').write_text('x = 1\n')
    with pytest.raises(team.Refused, match='changed after it was submitted'):
        team.batch(tm, tmp_path / 'b.tar.gz')


def test_the_packed_judge_is_complete(tm, tmp_path, task):
    """The chip machine has no checkout: the packed copy must start on its own."""
    import subprocess
    handed_in(tm, tmp_path, task, 'k')
    d, _ = on_chip(tm, tmp_path)
    env = {'PATH': os.environ['PATH'], 'PYTHONPATH': str(d / 'judge')}
    r = subprocess.run([sys.executable, '-B', '-m', 'kachelofen', 'team', 'run', str(d)],
                       env=env, cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode == 2 and 'one run per unpacked batch' in r.stdout, r
    for name in ('control-right', 'control-wrong', 'k-01'):
        r = subprocess.run([sys.executable, '-B', '-m', 'kachelofen', 'check',
                            str(d / 'kernels' / name / 'work'), '--frozen',
                            str(d / 'kernels' / name / 'frozen'), '--stages', 'static,host',
                            '--out', str(tmp_path / 'ev.json')],
                           env=env, cwd=tmp_path, capture_output=True, text=True)
        assert r.returncode == 0, name + r.stdout + r.stderr


@pytest.mark.parametrize('want,target,values,best,reached', [
    ('max', 50, [40, 51, 45], 51, True), ('max', 50, [40], 40, False), ('max', 50, [], None, False),
    ('min', 35, [43, 34.8], 34.8, True), ('min', 35, [43], 43, False), ('max', None, [60], 60, None)])
def test_goal_is_a_threshold_or_as_far_as_possible(tmp_path, want, target, values, best, reached):
    team.init(tmp_path / 't', 'step s' if want == 'min' else 'MFU %', want, target)
    for v in values:
        team.measure(tmp_path / 't', v, 'run')
    s = team.status(tmp_path / 't')
    assert (s['best'] and s['best']['value']) == best and s['reached'] == reached
    assert ('REACHED' in team.table(s)) == bool(reached)


def test_command_line(tmp_path, task, capsys):
    t = str(tmp_path / 't')
    assert main(['team', 'init', t, '--metric', 'MFU %', '--target', '50']) == 0
    assert main(['team', 'add', t, 'k', '--task', str(task), '--gain', '3']) == 0
    assert main(['team', 'claim', t, '--owner', 'a']) == 0
    assert main(['team', 'claim', t, '--owner', 'b']) == 1
    assert main(['team', 'submit', t, 'k', str(tmp_path), '--owner', 'a']) == 2
    assert main(['team', 'measure', t, '41.5', '--note', 'step run 1']) == 0
    assert main(['team', 'status', t]) == 0
    out = capsys.readouterr().out
    assert 'target 50; best: 41.5 (step run 1)' in out and 'refused:' in out
    assert main(['team', 'init', t, '--metric', 'x']) == 2
