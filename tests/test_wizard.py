"""Guided mode with scripted answers (no terminal, no model)."""
import json
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from kachelofen import wizard

AGENT = '''import pathlib, sys
sys.stdin.read()
pathlib.Path("candidate/note.txt").write_text("agent was here")
'''


def scripted(answers):
    it = iter(answers)
    asked, said = [], []

    def ask(q):
        asked.append(q)
        return next(it)
    return ask, said.append, asked, said


@pytest.fixture
def plain(monkeypatch):
    """No simulator, no claude, no sandbox: the questions are deterministic."""
    monkeypatch.setattr(wizard, 'find_sim', lambda: None)
    monkeypatch.setattr(wizard, 'bwrap_works', lambda: False)
    monkeypatch.setattr(wizard.shutil, 'which', lambda name: None)


def test_write_task_end_to_end(tmp_path, monkeypatch, plain):
    monkeypatch.chdir(tmp_path)
    a = tmp_path / 'agent.py'
    a.write_text(AGENT + """pathlib.Path('candidate/emulate.py').write_text(
    "import numpy as np\\ndef emulate(x, g): return {'y': x / (1 + np.exp(-g))}")
""")
    answers = ['1', 'gate', '', 'y = x times sigmoid of g',
               'x bfloat16 2,3,32', 'x bfloat16 2,3,32,32', 'g bfloat16 2,3,32,32', '',
               'y float32', '',
               'x / (1 + np.exp(-h))',        # wrong name: asked again
               'x / (1 + np.exp(-g))',
               '', '',                        # tolerance default, no baseline
               '',                            # no judge wrapper
               f'{sys.executable} {a}', '1', 'y']
    ask, say, asked, said = scripted(answers)
    rc = wizard.run(ask=ask, say=say)
    out = '\n'.join(said)
    assert rc == 0, out
    assert 'last two dims must be multiples of 32' in out
    assert "That does not run: NameError" in out and 'reference runs on seed 0' in out
    t = tmp_path / 'tasks' / 'gate'
    spec = json.loads((t / 'task.json').read_text())
    assert spec['kind'] == 'write' and spec['gate']['max_rel_l2'] == 1e-4
    assert spec['gate']['max_error_ratio'] is None and not (t / 'baseline.py').exists()
    assert 'NotImplementedError' in (t / 'candidate' / 'kernel.py').read_text()
    assert 'x times sigmoid of g' in (t / 'task.md').read_text()
    # the generated reference: exact BF16 inputs, float64 result
    ns = {}
    exec((t / 'reference.py').read_text(), ns)
    ins = ns['make_inputs'](0)
    import numpy as np
    assert ins['x'].shape == (2, 3, 32, 32)
    assert np.all(ins['x'].view(np.uint32) & 0xFFFF == 0)
    assert ns['reference'](**ins)['y'].dtype == np.float64
    # the printed command reproduces the run
    cmd = [l for l in said if l.strip().startswith('kachelofen loop')][0]
    argv = shlex.split(cmd)
    assert argv[:3] == ['kachelofen', 'loop', 'tasks/gate'] and '--stages' in argv
    assert argv[argv.index('--stages') + 1] == 'static,host'
    from kachelofen.__main__ import main
    assert main(argv[1:] + ['--runs', 'runs2']) == 0
    note = list((tmp_path / 'runs2').glob('gate-*/rounds/01/candidate/note.txt'))
    assert note and note[0].read_text() == 'agent was here'


def test_fix_task_copies_the_kernel_and_the_symptom(tmp_path, monkeypatch, plain):
    monkeypatch.chdir(tmp_path)
    k = tmp_path / 'mine.py'
    k.write_text('def run(device, inputs, outputs):\n    pass  # my buggy kernel\n')
    answers = ['2', 'acc', 'here/acc', 'running sum over T', 'x float32 1,4,32,32', '',
               'y float32', '', 'np.cumsum(x, axis=1)', '1e-5',
               'ttnn.add(x, x)',              # baseline given
               'nope.py', str(k), 'values drift after 1000 tiles',
               '', 'cat', '2', 'n']
    ask, say, asked, said = scripted(answers)
    assert wizard.run(ask=ask, say=say) is None
    t = tmp_path / 'here' / 'acc'
    assert '# my buggy kernel' in (t / 'candidate' / 'kernel.py').read_text()
    assert 'values drift after 1000 tiles' in (t / 'task.md').read_text()
    spec = json.loads((t / 'task.json').read_text())
    assert spec['kind'] == 'fix' and spec['gate']['max_error_ratio'] == 10.0
    assert "'y': ttnn.add(x, x)" in (t / 'baseline.py').read_text()
    assert 'no such file' in '\n'.join(said) and 'Nothing started' in '\n'.join(said)


def test_claude_default_is_sandboxed_when_bwrap_works(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(wizard, 'find_sim', lambda: '/sim')
    monkeypatch.setattr(wizard, 'bwrap_works', lambda: True)
    monkeypatch.setattr(wizard.shutil, 'which', lambda n: '/bin/' + n)
    monkeypatch.setattr(wizard.importlib.util, 'find_spec', lambda n: None)
    t = tmp_path / 'tasks' / 't'
    t.mkdir(parents=True)
    (t / 'task.json').write_text('{}')
    ask, say, asked, said = scripted(['4', str(t), 'y', '', 'bash judge.sh', '', '', 'n'])
    wizard.run(ask=ask, say=say)
    argv = shlex.split([l for l in said if 'kachelofen loop' in l][0])
    agent = argv[argv.index('--agent-cmd') + 1]
    assert agent.startswith('KACHELOFEN_SKILL=') and 'bwrap-agent.sh claude -p' in agent
    # the prompt comes on stdin: --allowedTools is last and lists python
    assert agent.split('--allowedTools')[1].split() [-1] == "'Bash(cd:*)'"
    assert "'Bash(python:*)'" in agent
    assert '1) Claude Code in a bubblewrap sandbox' in '\n'.join(said)
    assert argv[argv.index('--stages') + 1] == 'static,host,sim'
    assert argv[argv.index('--sim-home') + 1] == '/sim'
    assert argv[argv.index('--judge-cmd') + 1] == 'bash judge.sh'
    assert 'without a wrapper the sim stage cannot run here' in '\n'.join(said)


def test_input_ends_writes_nothing(tmp_path, monkeypatch, plain):
    monkeypatch.chdir(tmp_path)

    def ask(q):
        raise EOFError
    with pytest.raises(SystemExit, match='no run started'):
        wizard.run(ask=ask, say=lambda s: None)
    assert list(tmp_path.iterdir()) == []


def test_bare_command_starts_guided_mode():
    p = subprocess.run([sys.executable, '-m', 'kachelofen'], input='', text=True,
                       capture_output=True, cwd=Path(__file__).parents[1])
    assert 'Tiles in, heat out' in p.stdout and 'no run started' in p.stderr


def test_speed_task_insists_on_a_baseline(tmp_path, monkeypatch, plain):
    monkeypatch.chdir(tmp_path)
    k = tmp_path / 'slow.py'
    k.write_text('def run(device, inputs, outputs):\n    pass\n')
    answers = ['3', 'sq', '', 'y = x squared', 'x bfloat16 1,1,32,32', '', 'y float32', '',
               'x * x', '', '', 'ttnn.multiply(x, x)', str(k), '', 'cat', '1', 'n']
    ask, say, asked, said = scripted(answers)
    wizard.run(ask=ask, say=say)
    assert 'a speed task needs a baseline to beat' in '\n'.join(said)
    assert json.loads((tmp_path / 'tasks' / 'sq' / 'task.json').read_text())['kind'] == 'speed'


def test_shapes_take_commas_spaces_x_or_brackets():
    from kachelofen.wizard import parse_tensor
    for s in ('x bfloat16 64,64', 'x bfloat16 64 64', 'x bfloat16 64x64',
              'x bfloat16 (64, 64)', 'x bfloat16 [64,64]'):
        assert parse_tensor(s) == ('x', 'bfloat16', (64, 64)), s


def test_rejections_name_the_reason():
    import pytest
    from kachelofen.wizard import parse_output, parse_tensor
    with pytest.raises(ValueError, match='multiples of 32'):
        parse_tensor('x bfloat16 64,48')
    with pytest.raises(ValueError, match="'bf16' is not a dtype"):
        parse_tensor('x bf16 64,64')
    with pytest.raises(ValueError, match='not a shape'):
        parse_tensor('x bfloat16 64,a')
    with pytest.raises(ValueError, match='takes no shape'):
        parse_output('y float32 64,64', {'x'})
    with pytest.raises(ValueError, match='already an input'):
        parse_output('x float32', {'x'})
    assert parse_output('y float32', {'x'}) == ('y', 'float32')


def test_help_names_the_guided_dialog(capsys):
    import pytest
    from kachelofen.__main__ import main
    with pytest.raises(SystemExit):
        main(['--help'])
    assert 'no arguments' in capsys.readouterr().out


def test_weak_task_is_linted_before_anything_starts(tmp_path, monkeypatch, plain):
    monkeypatch.chdir(tmp_path)
    answers = ['1', 'flat', '', 'y = a constant',
               'x bfloat16 1,1,32,32', '', 'y float32', '',
               '0 * x + 3.0',                 # the output ignores x
               '', '',                        # tolerance default, no baseline
               '']                            # go on anyway: default no
    ask, say, asked, said = scripted(answers)
    assert wizard.run(ask=ask, say=say) is None
    out = '\n'.join(said)
    assert 'task lint found problems' in out and 'constant' in out, out
    assert asked[-1].startswith('Go on anyway')
    assert (tmp_path / 'tasks' / 'flat' / 'task.json').is_file()


def test_codex_option(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(wizard, 'find_sim', lambda: '/sim')
    monkeypatch.setattr(wizard.shutil, 'which', lambda n: '/bin/codex' if n == 'codex' else None)
    monkeypatch.setattr(wizard.importlib.util, 'find_spec', lambda n: None)
    (tmp_path / 'task.json').write_text('{}')
    ask, say, asked, said = scripted(['4', str(tmp_path), 'y', '', 'bash judge.sh', '', '', 'n'])
    wizard.run(ask=ask, say=say)
    argv = shlex.split(next(l for l in said if 'kachelofen loop' in l))
    cmd = shlex.split(argv[argv.index('--agent-cmd') + 1])
    assert Path(argv[argv.index('--skill-dir') + 1]) == wizard.ROOT / 'skill/tt-kernel-builder'
    assert cmd[:2] == ['codex', 'exec'] and cmd[-1] == '-'
    assert '--json' in cmd and '--ephemeral' in cmd and '--skip-git-repo-check' in cmd
    assert cmd[cmd.index('--sandbox') + 1] == 'workspace-write'
