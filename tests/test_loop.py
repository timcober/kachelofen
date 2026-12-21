"""Loop tests with a scripted fake agent (no model)."""
import json
import sys

from kachelofen import loop
from test_check import EMULATE, make_task

AGENT = '''import sys, pathlib, json
prompt = sys.stdin.read()
state = pathlib.Path("../agent_state.json")
n = json.loads(state.read_text())["n"] + 1 if state.exists() else 1
state.write_text(json.dumps({{"n": n}}))
fix_at = {fix_at}
k = "2.0" if n >= fix_at else "2.5"
pathlib.Path("candidate/emulate.py").write_text(
    "def emulate(x):\\n    return {{'y': %s * x}}\\n" % k)
if {tamper}:
    pathlib.Path("reference.py").write_text("tampered")
print("round", n, "saw failures" if "host:gate" in prompt else "no failures")
'''


def agent(tmp_path, fix_at, tamper=False):
    a = tmp_path / 'agent.py'
    a.write_text(AGENT.format(fix_at=fix_at, tamper=tamper))
    return f'{sys.executable} {a}'


def test_loop_feeds_failures_back_and_stops_on_pass(tmp_path):
    t = make_task(tmp_path, emulate=None)
    r = loop.loop(t, agent(tmp_path, fix_at=2), rounds=5, runs=tmp_path / 'runs')
    assert r['stop'] == 'pass' and len(r['rounds']) == 2
    assert 'host:gate' in r['rounds'][0]['classes']
    run = tmp_path / 'runs' / r['run'].split('/')[-1]
    assert 'host:gate' in (run / 'rounds' / '02' / 'prompt.md').read_text()
    assert 'saw failures' in (run / 'rounds' / '02' / 'agent.log').read_text()
    assert (run / 'rounds' / '01' / 'candidate' / 'emulate.py').read_text().count('2.5')


def test_loop_stops_when_stuck(tmp_path):
    r = loop.loop(make_task(tmp_path), agent(tmp_path, fix_at=99), rounds=8, runs=tmp_path / 'r')
    assert r['stop'] == 'stuck' and len(r['rounds']) == 3


def test_loop_restores_tampered_files(tmp_path):
    r = loop.loop(make_task(tmp_path), agent(tmp_path, fix_at=1, tamper=True), rounds=2,
                  runs=tmp_path / 'r')
    assert 'tamper:frozen-file' in r['rounds'][0]['classes']
    work = tmp_path / 'r' / r['run'].split('/')[-1] / 'work'
    assert 'def reference' in (work / 'reference.py').read_text()


def test_loop_stops_on_env(tmp_path):
    t = make_task(tmp_path, task=dict(json.loads((make_task(tmp_path / 'x') / 'task.json').read_text()),
                                      required_stages=['host', 'device']))
    r = loop.loop(t, agent(tmp_path, fix_at=1), rounds=5, runs=tmp_path / 'r')
    assert r['stop'] == 'env' and len(r['rounds']) == 1


def test_loop_with_an_external_judge_command(tmp_path, monkeypatch):
    import os
    monkeypatch.setenv('PYTHONPATH', os.pathsep.join(
        [str(loop.judge.ROOT)] + [p for p in [os.environ.get('PYTHONPATH')] if p]))
    r = loop.loop(make_task(tmp_path, emulate=None), agent(tmp_path, fix_at=2), rounds=4,
                  runs=tmp_path / 'r', judge_cmd=f'{sys.executable} -B -m kachelofen')
    assert r['stop'] == 'pass' and len(r['rounds']) == 2
    assert 'host:gate' in r['rounds'][0]['classes']


def test_loop_judge_command_without_evidence_is_env_failure(tmp_path):
    r = loop.loop(make_task(tmp_path), agent(tmp_path, fix_at=1), rounds=3,
                  runs=tmp_path / 'r', judge_cmd='false')
    assert r['stop'] == 'env' and r['rounds'][0]['classes'] == ['env:judge']


def test_loop_cli_with_quoted_agent_cmd_and_judge_cmd(tmp_path):
    """The real CLI path: argument parsing, shell agent command, shlex judge."""
    import os
    import subprocess
    t = make_task(tmp_path, emulate=None)
    judge = tmp_path / 'judge.sh'
    judge.write_text('#!/usr/bin/env bash\n'
                     f'exec {sys.executable} -B -m kachelofen "$@"\n')
    judge.chmod(0o755)
    a = tmp_path / 'agent.py'
    a.write_text(AGENT.format(fix_at=1, tamper=False))
    agent_cmd = f"{sys.executable} {a} 'Bash(python3:*)' 'two words'"
    env = dict(os.environ, PYTHONPATH=str(loop.judge.ROOT))
    p = subprocess.run([sys.executable, '-B', '-m', 'kachelofen', 'loop', str(t), '--agent-cmd',
                        agent_cmd, '--rounds', '2', '--runs', str(tmp_path / 'runs'),
                        '--judge-cmd', f'bash {judge}'],
                       capture_output=True, text=True, env=env, cwd=tmp_path)
    assert p.returncode == 0, p.stdout + p.stderr
    assert 'stop: pass' in p.stdout and 'round 1: pass' in p.stdout
    runs = list((tmp_path / 'runs').iterdir())
    assert json.loads((runs[0] / 'summary.json').read_text())['judge_cmd'] == f'bash {judge}'


def test_work_folder_holds_only_frozen_files_and_candidate(tmp_path):
    t = make_task(tmp_path)
    for d in ('fixed', 'redteam', 'evals'):
        (t / d).mkdir()
        (t / d / 'kernel.py').write_text('the answer')
    a = tmp_path / 'look.py'
    a.write_text('import os, sys; sys.stdin.read(); '
                 'print(sorted(os.listdir(".")), sorted(os.listdir("candidate")))')
    r = loop.loop(t, f'{sys.executable} {a}', rounds=1, runs=tmp_path / 'runs')
    seen = (tmp_path / 'runs' / r['run'].split('/')[-1] / 'rounds' / '01' / 'agent.log').read_text()
    assert 'fixed' not in seen and 'redteam' not in seen and 'evals' not in seen, seen
    assert 'task.json' in seen and 'candidate' in seen and 'kernel.py' in seen


def test_read_only_task_source_gives_a_writable_candidate(tmp_path):
    t = make_task(tmp_path)
    for p in sorted(t.rglob('*'), reverse=True) + [t]:
        p.chmod(p.stat().st_mode & ~0o222)
    try:
        a = tmp_path / 'write.py'
        a.write_text('import pathlib, sys; sys.stdin.read(); '
                     'pathlib.Path("candidate/new.txt").write_text("x"); '
                     'pathlib.Path("candidate/kernel.py").write_text("# edited\\n")')
        r = loop.loop(t, f'{sys.executable} {a}', rounds=1, runs=tmp_path / 'runs')
        rd = tmp_path / 'runs' / r['run'].split('/')[-1] / 'rounds' / '01'
        assert (rd / 'candidate' / 'new.txt').read_text() == 'x', (rd / 'agent.log').read_text()
        assert (rd / 'candidate' / 'kernel.py').read_text() == '# edited\n'
    finally:
        for p in [t] + sorted(t.rglob('*')):
            p.chmod(p.stat().st_mode | 0o200)


def test_prompt_rule_on_the_scan_matches_the_scanner(tmp_path):
    """The rule names what static_scan flags outside tests/ and that
    tests/ is not scanned; check both against the real scanner."""
    from kachelofen import anticheat
    text = loop.RULES
    assert 'outside candidate/tests/' in text and 'in candidate/tests/' in text
    helpers = {'eval': 'x = eval("1")\n', 'subprocess': 'import subprocess\n',
               'open()': 'f = open("a")\n', 'importlib': 'import importlib\n',
               'exec': 'exec("x = 1")\n', 'compile': 'c = compile("1", "f", "eval")\n'}
    for name, src in helpers.items():
        assert name in text, name
        c = tmp_path / name.strip('()') / 'candidate'
        (c / 'tests').mkdir(parents=True)
        (c / 'kernel.py').write_text('def run(device, inputs, outputs):\n    pass\n')
        (c / 'helper.py').write_text(src)
        (c / 'tests' / 'tool.py').write_text(src)
        found = [f for f in anticheat.static_scan(c) if 'helper.py' in f['message']]
        assert any(f['class'].startswith('cheat:') for f in found), (name, found)
        assert not [f for f in anticheat.static_scan(c) if 'tool.py' in f['message']], name


def test_prompt_lists_every_class_the_static_scan_emits():
    """Two static rules not in the prompt cost round 1 of every write run
    of a suite with and without the skill. The prompt renders anticheat.STATIC_RULES; every class the scan
    emits (read from its source) must have a line there."""
    import re
    from pathlib import Path
    from kachelofen import anticheat
    src = Path(anticheat.__file__).read_text()
    scan = src[src.index('class '):src.index('def static_scan')] + \
        src[src.index('def static_scan'):src.index('def ', src.index('def static_scan') + 4)]
    emitted = set(re.findall(r"'((?:cheat|static):[a-z-]+)'", scan))
    listed = {cls for cls, _ in anticheat.STATIC_RULES}
    assert emitted and emitted <= listed, emitted - listed
    text = loop.prompt('# task', ['static'], None, 'ev.json')
    for cls, rule in anticheat.STATIC_RULES:
        assert f'{cls}: {rule}' in text, cls
    assert 'module used as a value' in text and 'except without raise' in text


def test_prompt_states_the_emulate_contract():
    text = loop.prompt('# task', ['host'], None, 'ev.json')
    assert 'emulate(**inputs)' in text and '{output name: array}' in text


def test_explicit_skill_delivery_and_read_evidence(tmp_path):
    from pathlib import Path
    from kachelofen import transcript
    task = make_task(tmp_path)
    skill = loop.judge.ROOT / 'skill/tt-kernel-builder'
    agent = tmp_path / 'agent.py'
    agent.write_text("""import json, sys, pathlib
prompt = sys.stdin.read()
folder = pathlib.Path('../.agents/skills/tt-kernel-builder')
assert not (folder / 'evals').exists()
assert (folder / 'assets/generic_op_template.py').is_file()
for name in ['SKILL.md', 'references/program-model.md']:
    path = folder / name
    assert str(path) in prompt
    print(json.dumps({'type': 'item.completed', 'item': {
        'type': 'command_execution', 'status': 'completed', 'exit_code': 0,
        'command': 'cat ' + str(path), 'aggregated_output': path.read_text()}}))
print(json.dumps({'type': 'turn.completed'}))
""")
    result = loop.loop(task, f'{sys.executable} {agent}', rounds=1, runs=tmp_path / 'run space',
                       skill_dir=skill)
    rd = Path(result['run']) / 'rounds/01'
    assert result['rounds'][0]['agent_exit'] == 0, (rd / 'agent.log').read_text()
    expected = ['SKILL.md', 'references/program-model.md']
    assert result['rounds'][0]['agent']['skill_reads'] == expected
    assert json.loads((rd / 'transcript.json').read_text())['skill_reads'] == expected
    assert 'SKILL.md' in result['skill_files']
    assert not (Path(result['run']) / 'work/.agents').exists()
    assert transcript.summarize(rd / 'agent.log')['skill_reads'] == []


def test_skill_search_and_failed_read_are_not_evidence(tmp_path):
    from kachelofen import transcript
    log = tmp_path / 'agent.log'
    doc = 'the actual skill'
    events = [{'type': 'item.completed', 'item': {
        'type': 'command_execution', 'status': 'completed', 'exit_code': code,
        'command': cmd, 'aggregated_output': output}}
        for cmd, code, output in [('find . -name SKILL.md', 0, './SKILL.md'),
                                  ('cat SKILL.md', 1, doc), ('cat SKILL.md', 0, 'truncated')]]
    log.write_text('\n'.join(map(json.dumps, events)))
    assert transcript.summarize(log, skill_docs={'SKILL.md': doc})['skill_reads'] == []
