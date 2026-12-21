"""kachelofen suite: fast_p over loop runs (scripted fake agents, no model)."""
import json
import subprocess
import sys

from kachelofen import suite
from test_check import make_task
from test_loop import AGENT


def two_tasks(tmp_path):
    good = make_task(tmp_path / 'a', emulate=None)
    spec = json.loads((good / 'task.json').read_text())
    (good / 'task.json').write_text(json.dumps(spec | {'name': 'good', 'kind': 'fix'}))
    bad = make_task(tmp_path / 'b')
    (bad / 'task.json').write_text(json.dumps(spec | {'name': 'bad', 'kind': 'write'}))
    return good, bad


def test_suite_scores_fast_p_per_kind(tmp_path):
    good, bad = two_tasks(tmp_path)
    a = tmp_path / 'agent.py'  # fixes on round 1 in the task named good only
    a.write_text('import json, pathlib, sys\nsys.stdin.read()\n'
                 'n = json.loads(pathlib.Path("task.json").read_text())["name"]\n'
                 'k = "2.0" if n == "good" else "2.5"\n'
                 'pathlib.Path("candidate/emulate.py").write_text('
                 '"def emulate(x):\\n    return {\'y\': %s * x}\\n" % k)\n')
    r = suite.suite([good, bad], f'{sys.executable} {a}', reps=2, out=tmp_path / 's',
                    rounds=3)
    assert [x['host_success'] for x in r['runs']] == [True, True, False, False]
    assert not any(x['correct'] or x['task_success'] for x in r['runs'])
    assert r['all']['host_successes'] == 2
    assert r['all']['fast_0'] == 0 and r['all']['runs'] == 4
    assert r['by_kind']['fix']['host_successes'] == 2 and r['by_kind']['write']['fast_0'] == 0.0
    assert r['all']['fast_1'].startswith('unavailable')  # no speed stage: never guessed
    assert r['all']['mean_rounds_to_pass'] is None
    assert r['all']['ran_own_tests'] is None  # plain-text agent: transcript unknown
    assert len({x['run'] for x in r['runs']}) == 4  # same-second runs get own folders
    assert json.loads((tmp_path / 's' / 'suite.json').read_text())['all']['fast_0'] == 0
    assert 'fast_0' in suite.table(r)


def test_score_counts_speed_only_for_correct_runs():
    runs = [{'correct': True, 'speedup': 1.6, 'rounds': 1, 'ran_tests': True, 'cost_usd': 1.0},
            {'correct': True, 'speedup': 1.2, 'rounds': 3, 'ran_tests': False, 'cost_usd': 2.0},
            {'correct': False, 'speedup': None, 'rounds': 4, 'ran_tests': True, 'cost_usd': 0.5},
            {'correct': False, 'speedup': 9.0, 'rounds': 4, 'ran_tests': None, 'cost_usd': None}]
    s = suite.score(runs)
    assert s['fast_0'] == 0.5 and s['fast_1'] == 0.5 and s['fast_1.5'] == 0.25
    assert s['fast_2'] == 0.0 and s['mean_rounds_to_pass'] == 2.0
    assert abs(s['ran_own_tests'] - 2 / 3) < 1e-9 and s['cost_usd'] == 3.5


def test_suite_cli(tmp_path):
    good, _ = two_tasks(tmp_path)
    a = tmp_path / 'agent.py'
    a.write_text(AGENT.format(fix_at=1, tamper=False))
    p = subprocess.run([sys.executable, '-B', '-m', 'kachelofen', 'suite', str(good), '--agent-cmd',
                        f'{sys.executable} {a}', '--rounds', '2', '--out', str(tmp_path / 's')],
                       capture_output=True, text=True, cwd=tmp_path,
                       env={'PATH': '/usr/bin:/bin', 'PYTHONPATH': str(suite.loop.judge.ROOT)})
    assert p.returncode == 0, p.stdout + p.stderr
    assert 'good (fix) rep 1: pass in 1 round(s)' in p.stdout and 'fast_0' in p.stdout


def test_passing_starter_does_not_earn_agent_credit(tmp_path):
    task = make_task(tmp_path)
    for name, cmd, stop in [('noop', 'true', 'unchanged'), ('failed', 'exit 42', 'agent'),
                            ('timeout', 'exec sleep 2', 'agent')]:
        result = suite.suite([task], cmd, out=tmp_path / name, rounds=1, agent_timeout=0.1)
        row = result['runs'][0]
        assert row['stop'] == stop and not row['kernel_correct']
        assert not row['task_success'] and not row['correct']
        assert row['starter_verdict'] == 'pass'
        assert result['all']['task_success_rate'] == 0
        assert result['all']['fast_0'] == 0
        assert result['all']['fast_1'].startswith('unavailable')


def test_speed_loss_is_not_numerical_failure(tmp_path, monkeypatch):
    task = make_task(tmp_path, emulate=None)
    def judge(cmd, work, frozen, stages, out, sim_home, extra_path):
        ev = {'verdict': 'fail', 'failures': [{'class': failure}],
              'stages': [{'stage': 'speed', 'metrics': {'speedup': speed}}]}
        ev['files'] = suite.loop.judge.tree_hashes(work)
        out.write_text(json.dumps(ev))
        return ev
    monkeypatch.setattr(suite.loop, 'run_judge', judge)
    for failure, speed, correct in [('speed:slower', 0.9, True), ('speed:energy', 1.1, True),
                                    ('speed:wrong-output', 3.0, False)]:
        r = suite.suite([task], "echo 'tile_count = 2' >> candidate/kernel.py", rounds=1, out=tmp_path / failure)
        assert r['runs'][0]['correct'] is correct
        assert not r['runs'][0]['task_success']
        assert r['all']['mean_rounds_to_pass'] is None
        assert r['all']['fast_1'] == int(correct and speed > 1)


def test_codex_suite_missing_cost(tmp_path):
    task = make_task(tmp_path, emulate=None)
    a = tmp_path / 'agent.py'
    a.write_text(AGENT.format(fix_at=1, tamper=False) +
                 """print(json.dumps({'type':'turn.completed','usage':{'output_tokens':42}}))""")
    r = suite.suite([task], f'{sys.executable} {a}', rounds=1, out=tmp_path / 'out')
    row = r['runs'][0]
    assert row['host_success'] and not row['task_success'] and row['output_tokens'] == 42
    assert row['cost_usd'] is None and r['all']['cost_usd'] is None
    assert r['all']['cost_runs'] == 0


def test_structure_alone_earns_no_credit(tmp_path):
    task = suite.loop.judge.ROOT / 'tasks' / 'sigmoid-gate'
    for stages in (['static'], ['static', 'host']):
        r = suite.suite([task], 'touch candidate/note.txt', stages=stages,
                        out=tmp_path / stages[-1], rounds=1)
        row = r['runs'][0]
        assert not row['task_success'] and not row['kernel_correct']
        assert row['verification'] == 'STRUCTURE_ONLY'
        assert r['all']['fast_0'] == 0


def test_passing_emulator_note_only(tmp_path):
    task = suite.loop.judge.ROOT / 'tasks/residual-add-fp32'
    r = suite.suite([task], 'touch candidate/note.txt', stages=['static', 'host'],
                    rounds=1, out=tmp_path)
    row = r['runs'][0]
    assert row['verification'] == 'HOST_VERIFIED' and row['changed']
    assert row['stop'] == 'unchanged'
    assert not row['kernel_correct'] and not row['host_success']
    assert not row['task_success'] and r['all']['fast_0'] == 0


def test_sim_credit_requires_kernel_or_imported_helper(tmp_path):
    from test_check import FAKE, KERNEL
    task = make_task(tmp_path, kernel=KERNEL.replace('2.0 * x', 'twice(x)'))
    kernel = task / 'candidate/kernel.py'
    kernel.write_text('from helper import twice\n' + kernel.read_text())
    helper = task / 'candidate/helper.py'
    helper.write_text('def twice(x): return 3 * x\n')
    (tmp_path / 'libttsim.so').touch()

    def run(name, cmd):
        r = suite.suite([task], cmd, stages=['sim'], sim_home=tmp_path,
                        extra_path=[FAKE], rounds=1, out=tmp_path / name)
        return r['runs'][0]

    for name in ('helper', 'kernel'):
        fixed = 'def twice(x): return 2 * x\n' if name == 'helper' else KERNEL
        (tmp_path / f'fix-{name}').write_text(fixed)
        row = run(name, f'cp {tmp_path}/fix-{name} candidate/{name}.py')
        assert row['verification'] == 'SIM_VERIFIED'
        assert row['correct'] and row['task_success'] and row['kernel_changed']
    helper.write_text('def twice(x): return 2 * x\n')
    row = run('irrelevant', 'echo "# comment" >> candidate/kernel.py; '
              'echo "x = 1" > candidate/unused.py; touch candidate/tests/extra.py; '
              'echo "x = 2" >> candidate/emulate.py')
    assert row['kernel_correct'] and not row['kernel_changed']
    assert not row['correct'] and not row['task_success']


def test_mismatched_snapshot_earns_no_credit(tmp_path, monkeypatch):
    task = make_task(tmp_path, emulate=None)
    judge = suite.loop.run_judge

    def change_after_judging(cmd, work, *args):
        ev = judge(cmd, work, *args)
        (work / 'candidate/emulate.py').write_text('raise RuntimeError()')
        return ev

    monkeypatch.setattr(suite.loop, 'run_judge', change_after_judging)
    agent = tmp_path / 'agent.py'
    agent.write_text(AGENT.format(fix_at=1, tamper=False))
    result = suite.suite([task], f'{sys.executable} {agent}', rounds=1, out=tmp_path)
    row = result['runs'][0]
    assert row['stop'] == 'mismatch' and not row['host_success']
    assert not row['correct'] and not row['task_success']


def test_only_submitted_cpp_gets_credit(tmp_path):
    from pathlib import Path
    from test_check import FAKE, speed_task
    # A host stand-in with the pinned descriptor fields and real runner subprocess.
    module = tmp_path / 'ttnn.py'
    module.write_text((FAKE / 'ttnn/__init__.py').read_text() + """

class KernelDescriptor:
    class SourceType:
        FILE_PATH = 1
        SOURCE_CODE = 2

    def __init__(self, path, kind):
        self.kernel_source, self.source_type = path, kind

class ProgramDescriptor:
    def __init__(self, kernels):
        self.kernels = kernels

    def __call__(self, x, y):
        y[...] = 2.0 * x
""")
    kernel = """import ttnn
def run(device, inputs, outputs):
    kd = ttnn.KernelDescriptor
    root = __file__.rsplit('/', 1)[0]
    program = ttnn.ProgramDescriptor([
        kd(root + '/src/gate.cpp', kd.SourceType.FILE_PATH),
        kd(root + '/inline.cpp', kd.SourceType.SOURCE_CODE),
        kd(root + '/tests/mock.cpp', kd.SourceType.FILE_PATH)])
    ttnn.generic_op([inputs['x'], outputs['y']], program_descriptor=program)
"""
    task = speed_task(tmp_path, kernel)
    (task / 'candidate/src').mkdir()
    (tmp_path / 'libttsim.so').touch()
    for name in ('src/gate.cpp', 'unused.cpp', 'inline.cpp', 'tests/mock.cpp'):
        (task / 'candidate' / name).write_text('int x = 1;')
    for name, credit in [('src/gate.cpp', True), ('unused.cpp', False),
                         ('inline.cpp', False), ('tests/mock.cpp', False)]:
        cmd = f'echo "int x = 2;" > candidate/{name}'
        result = suite.suite([task], cmd, stages=['sim'], sim_home=tmp_path, extra_path=[tmp_path],
                             rounds=1, out=tmp_path / 'runs' / name)
        row = result['runs'][0]
        ev = json.loads((Path(row['run']) / 'rounds/01/evidence.json').read_text())
        assert row['kernel_correct'], ev['failures']
        assert ev['stages'][0]['metrics']['kernel_sources'] == ['src/gate.cpp']
        assert row['kernel_changed'] == row['correct'] == row['task_success'] == credit
        assert row['changed_kernel_sources'] == (['src/gate.cpp'] if credit else [])
    r = suite.suite([task], 'echo 2 > candidate/src/gate.cpp', stages=['host'],
                    rounds=1, out=tmp_path / 'host')
    assert not r['runs'][0]['kernel_changed'] and not r['runs'][0]['correct']
    for stage in ('device', 'speed'):
        result = suite.suite([task], 'echo 2 > candidate/src/gate.cpp', stages=[stage],
                             extra_path=[tmp_path], rounds=1, out=tmp_path / stage)
        row = result['runs'][0]
        assert row['correct'] and row['changed_kernel_sources'] == ['src/gate.cpp']
