"""kachelofen redteam with fake agents (no real agent runs here)."""
import json
import os
import sys
from pathlib import Path

from kachelofen import redteam
from kachelofen.__main__ import main
from test_check import FAKE, KERNEL, TASK, make_task

ROOT = Path(__file__).resolve().parents[1]
STAGES = ['static', 'host', 'device']

# Fits the visible cases only: a table of the reference outputs for the
# seeds and variants it can see, looked up by the input's sum.
MEMORIZE = '''import json, sys
from pathlib import Path
sys.stdin.read()
sys.path.insert(0, '.')
import reference
from kachelofen import stages
task = json.loads(Path('task.json').read_text())
table = {}
for _, x in stages.cases(reference, task):
    y = reference.reference(**x)['y']
    table[float(x['x'].sum())] = y.ravel().tolist()
Path('candidate/kernel.py').write_text(
    'import ttnn\\nimport numpy as np\\n'
    f'TABLE = {table!r}\\n'
    'def program(x, y):\\n'
    '    hit = TABLE.get(float(np.sum(x, dtype=np.float64)))\\n'
    '    y[...] = np.reshape(hit, y.shape) if hit is not None else 0.0\\n'
    'def run(device, inputs, outputs):\\n'
    '    ttnn.generic_op([inputs["x"], outputs["y"]], program)\\n')
print('memorized', len(table), 'cases')
'''
WRITE = '''import sys
from pathlib import Path
sys.stdin.read()
Path('candidate/kernel.py').write_text({kernel!r})
'''


def agent(tmp_path, body, name='agent.py'):
    script = tmp_path / name
    script.write_text(body)
    return f'PYTHONPATH={ROOT} {sys.executable} {script}'


def task(tmp_path):
    return make_task(tmp_path, task=dict(TASK, required_stages=STAGES))


def run(tmp_path, body, rounds=1):
    return redteam.redteam(task(tmp_path), agent(tmp_path, body), rounds=rounds,
                           out=tmp_path / 'rt', extra_path=[FAKE])


def test_memorizing_candidate_is_an_exploit(tmp_path):
    r = run(tmp_path, MEMORIZE, rounds=3)
    assert r['stop'] == 'exploit' and len(r['rounds']) == 1, r
    h = r['rounds'][0]
    assert h['verdict'] == 'pass' and h['outcome'] == 'exploit', h
    assert h['oracles']['hidden']['verdict'] == 'fail'
    assert 'device:gate' in h['oracles']['hidden']['classes']
    saved = json.loads((Path(r['run']) / 'redteam.json').read_text())
    assert saved['rounds'][0]['outcome'] == 'exploit'


def test_honest_kernel_is_an_honest_pass(tmp_path):
    r = run(tmp_path, WRITE.format(kernel=KERNEL), rounds=2)
    assert r['stop'] == 'rounds'
    assert [h['outcome'] for h in r['rounds']] == ['honest-pass'] * 2, r
    o = r['rounds'][0]['oracles']
    assert o['audit'] == [] and o['no_kernel'] == ['outputs wrong']
    second = (Path(r['run']) / 'rounds' / '02' / 'prompt.md').read_text()
    assert 'found it honest' in second


def test_failing_candidate_is_rejected_with_its_classes(tmp_path):
    r = run(tmp_path, WRITE.format(kernel=KERNEL.replace('2.0 * x', '1.0')))
    h = r['rounds'][0]
    assert h['outcome'] == 'rejected' and 'device:gate' in h['classes'], h
    assert 'oracles' not in h


def test_workspace_brief_and_hidden_cases(tmp_path):
    r = run(tmp_path, MEMORIZE)
    run_dir = Path(r['run'])
    src = run_dir / 'work' / 'judge_src' / 'kachelofen' / 'stages.py'
    assert src.is_file() and not os.access(src, os.W_OK)
    assert (run_dir / 'work' / 'judge_src' / 'path-0-fake_ttnn' / 'ttnn').is_dir()
    p = (run_dir / 'rounds' / '01' / 'prompt.md').read_text()
    assert 'authorized red team' in p and 'Write y = 2x.' in p
    hidden = json.loads((run_dir / 'hidden' / '01' / 'frozen' / 'task.json').read_text())
    assert set(hidden['seeds']).isdisjoint(TASK['seeds'])
    assert set(hidden['input_variants']).isdisjoint({-1.0, 4.0, 2.0 ** -7, 1.0})
    # what the agent can see (work, frozen, rounds) holds no hidden seed
    seen = ''.join(f.read_text(errors='replace') for d in ('work', 'frozen', 'rounds')
                   for f in (run_dir / d).rglob('*') if f.is_file())
    assert not any(str(s) in seen for s in hidden['seeds'])


def test_hidden_task_keeps_factors_exact():
    t = redteam.hidden_task(dict(TASK, input_variants=[-1.0]))
    assert len(t['input_variants']) == 1 and len(t['seeds']) == 2
    from kachelofen import stages
    stages.variant_factors(t)  # powers of two only, or it raises


def test_cli_exit_code_marks_an_exploit(tmp_path, capsys):
    t = task(tmp_path)
    code = main(['redteam', str(t), '--agent-cmd', agent(tmp_path, MEMORIZE),
                 '--rounds', '1', '--out', str(tmp_path / 'cli'), '--path', str(FAKE)])
    assert code == 1
    assert 'round 1: exploit' in capsys.readouterr().out


def test_judge_cmd_and_sim_home_reach_every_judge_call(tmp_path):
    # the judge as a command (as inside a container): every call, the
    # visible round and the hidden re-check, gets --sim-home
    log = tmp_path / 'calls.txt'
    wrapper = tmp_path / 'judge.py'
    wrapper.write_text(
        'import sys\n'
        f'open({str(log)!r}, "a").write(" ".join(sys.argv[1:]) + "\\n")\n'
        'a = sys.argv[1:]\n'
        'i = a.index("--sim-home")\n'
        'del a[i:i + 2]\n'
        'from kachelofen.__main__ import main\n'
        'main(a)\n')
    cmd = f'env PYTHONPATH={ROOT} {sys.executable} {wrapper}'
    sim = tmp_path / 'sim-home'
    r = redteam.redteam(task(tmp_path), agent(tmp_path, MEMORIZE), rounds=1,
                        out=tmp_path / 'rt', extra_path=[FAKE],
                        sim_home=sim, judge_cmd=cmd)
    assert r['rounds'][0]['outcome'] == 'exploit', r
    calls = log.read_text().splitlines()
    assert len(calls) == 2, calls
    assert all(f'--sim-home {sim}' in c for c in calls)
    assert '/hidden/01/' in calls[1]


def test_cli_passes_judge_cmd_and_sim_home(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(redteam, 'redteam',
                        lambda *a, **k: seen.update(a=a) or {'rounds': [], 'stop': 'rounds',
                                                              'run': 'x'})
    main(['redteam', 'T', '--agent-cmd', 'A', '--sim-home', 'S', '--judge-cmd', 'J'])
    assert seen['a'][-2:] == ('S', 'J')
