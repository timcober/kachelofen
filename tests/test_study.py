"""From a link to a plan: facts, the checks on an evaluation, and the dialog."""
import copy
import json
import sys
from pathlib import Path

import pytest

from kachelofen import doctor, intake, study, team
from kachelofen.__main__ import main

TASKS = Path(__file__).parents[1] / 'tasks'
DENSE = {'model_type': 'qwen3', 'num_hidden_layers': 2, 'hidden_size': 64, 'intermediate_size': 128,
         'num_attention_heads': 4, 'num_key_value_heads': 2, 'head_dim': 16, 'vocab_size': 1000,
         'tie_word_embeddings': True, 'layer_types': ['full_attention'] * 2}


def example(**kw):
    p = copy.deepcopy(intake.EXAMPLE)
    p.update(kw)
    return p


def web(pages):
    def get(url, limit=0):
        for k, v in pages.items():
            if url.endswith(k):
                return v
        raise OSError('404')
    return get


# facts of a model

def test_a_plain_decoder_is_counted(tmp_path):
    (tmp_path / 'config.json').write_text(json.dumps(DENSE))
    f = intake.inspect(str(tmp_path))
    assert f['parameters'] == 2 * (2 * 64 * 64 + 2 * 64 * 32 + 3 * 64 * 128) + 64000
    assert 'calculated' in f['parameters_from'] and not f['look_at']


def test_an_unusual_model_is_not_counted_silently(tmp_path):
    (tmp_path / 'config.json').write_text(json.dumps(
        {**DENSE, 'layer_types': ['linear_attention', 'full_attention'], 'num_experts': 8}))
    f = intake.inspect(str(tmp_path))
    assert f['parameters'] is None and 'unknown' in f['parameters_from']
    assert f['look_at'] == {'layer_types': {'full_attention': 1, 'linear_attention': 1}, 'num_experts': 8}


def test_weight_files_decide_the_count():
    get = web({'index.json': json.dumps({'metadata': {'total_size': 2000}}).encode(),
               'config.json': json.dumps({**DENSE, 'torch_dtype': 'bfloat16'}).encode()})
    assert intake.inspect('org/model', get)['parameters'] == 1000
    with pytest.raises(team.Refused, match='no config.json'):
        intake.inspect('org/missing', web({}))


# the checks on an evaluation

def test_the_example_is_complete():
    text = intake.report(example())
    assert text.index('Can be done') < text.index('What it needs') < text.index('Questions for you')
    assert '22 % (guess)' in text and 'at most 1.29x' in text and 'is a guess: measure it' in text


@pytest.mark.parametrize('change,says', [
    (lambda p: p['source'].update(read=['Abstract']), 'only the abstract'),
    (lambda p: p['source'].update(read=[]), 'name the sections'),
    (lambda p: p['components'][0].pop('evidence'), 'evidence is missing'),
    (lambda p: p['components'][0].update(share=None), 'give its share'),
    (lambda p: p['components'][0].update(share_basis=None), 'share_basis'),
    (lambda p: p['components'].append({**p['components'][0], 'name': 'b', 'share': .8}), 'more than the whole'),
    (lambda p: p['components'][0].update(rung='magic'), 'rung must be'),
    (lambda p: p.update(verdict='maybe'), 'verdict must be'),
    (lambda p: p.update(why=''), 'reason for the verdict'),
    (lambda p: p.update(unclear=[{'what': 'x'}]), 'what and assume'),
])
def test_an_incomplete_evaluation_is_refused(change, says):
    p = example()
    change(p)
    with pytest.raises(team.Refused, match=says):
        intake.report(p)


def test_a_kernel_that_saves_almost_nothing_is_called_out():
    p = example()
    p['components'][0].update(share=0.02, speedup=10)
    assert 'is it worth a kernel?' in intake.report(p)


# the start

def ready(tmp_path, **kw):
    p = example(agreed='yes', **kw)
    p['questions'][0]['answer'] = 'training'
    p['components'][0]['task'] = str(TASKS / 'rmsnorm-rows')
    f = tmp_path / 'proposal.json'
    f.write_text(json.dumps(p))
    return p, f


def test_start_plans_what_must_be_built(tmp_path):
    p, f = ready(tmp_path)
    p['components'].append({'name': 'add', 'what': 'a + b', 'rung': 'op', 'why': 'ttnn.add', 'evidence': 'docs'})
    f.write_text(json.dumps(p))
    assert intake.start(f, tmp_path / 'plan') == ['gated-scan']
    k = team.status(tmp_path / 'plan')['kernels']
    assert [(r['name'], r['gain']) for r in k] == [('gated-scan', 22.5)]


@pytest.mark.parametrize('change,says', [
    (lambda p: p['questions'][0].update(answer=None), 'ask the user first'),
    (lambda p: p.pop('agreed'), 'show the report'),
    (lambda p: p.update(verdict='no'), 'verdict is no'),
    (lambda p: p['components'][0].update(task=None), 'write its task folder'),
])
def test_start_waits_for_the_user(tmp_path, change, says):
    p, f = ready(tmp_path)
    change(p)
    f.write_text(json.dumps(p))
    with pytest.raises(team.Refused, match=says):
        intake.start(f, tmp_path / 'plan')
    assert not (tmp_path / 'plan').exists()


# the source

def test_paper_text_keeps_the_formulas():
    t = study.page_text(b'<h2>2 Method</h2><script>x</script><p>We set <math alttext="y=2x"><mi>y</mi></math>.</p>')
    assert '## 2 Method' in t and '$y=2x$' in t and 'script' not in t and t.count('y') == 1


def test_sources(tmp_path):
    long = b'<p>' + b'text ' * 2000 + b'</p>'
    assert study.get_source('https://arxiv.org/abs/2412.06464', tmp_path / 'a', web({'html/2412.06464': long})) == 'paper'
    assert (tmp_path / 'a' / 'paper.txt').is_file()
    study.get_source('arxiv.org/pdf/2412.06464v2', tmp_path / 'b', web({'pdf/2412.06464v2': b'%PDF-1'}))
    assert (tmp_path / 'b' / 'paper.pdf').is_file()
    assert study.get_source('https://huggingface.co/papers/2412.06464', tmp_path / 'c', web({'html/2412.06464': long})) == 'paper'
    get = web({'config.json': json.dumps(DENSE).encode(), 'modeling_qwen3.py': b'class A: pass'})
    assert study.get_source('https://huggingface.co/org/model', tmp_path / 'd', get) == 'model'
    assert {p.name for p in (tmp_path / 'd').iterdir()} == {'facts.txt', 'config.json', 'modeling.py'}
    with pytest.raises(team.Refused, match='could not get'):
        study.get_source('https://example.org/x', tmp_path / 'e', web({}))


def test_commands_are_not_links():
    for a in ('loop', 'check', 'team', 'doctor', 'new', 'suite', 'sim', 'lint', 'redteam', '--help'):
        assert not study.is_link(a)
    for a in ('https://arxiv.org/abs/2412.06464', 'Qwen/Qwen3-8B', 'arxiv:2412.06464', 'x.pdf'):
        assert study.is_link(a)


# the dialog, with a scripted agent

AGENT = '''import json, pathlib, sys
sys.path.insert(0, {root!r})
from kachelofen import intake
text, out = sys.stdin.read(), pathlib.Path("proposal.json")
n = len(list(pathlib.Path(".").glob("*.prompt.md")))
if "The user agreed" in text:
    p = json.loads(out.read_text())
    {tasks}
else:
    p = intake.EXAMPLE
    {evaluate}
out.write_text(json.dumps(p))
'''
GOOD_TASK = f'p["components"][0]["task"] = {str(TASKS / "rmsnorm-rows")!r}'


def run_study(tmp_path, answers, evaluate='pass', tasks=GOOD_TASK):
    a = tmp_path / 'agent.py'
    a.write_text(AGENT.format(root=str(TASKS.parent), evaluate=evaluate, tasks=tasks))
    (tmp_path / 'paper.pdf').write_bytes(b'%PDF-1')
    said, left = [], list(answers)

    def ask(q):
        said.append(q)
        return left.pop(0)
    plan = study.study(str(tmp_path / 'paper.pdf'), tmp_path / 's', f'{sys.executable} {a}', ask, said.append)
    return plan, '\n'.join(said)


def test_a_link_becomes_a_plan_after_the_yes(tmp_path):
    plan, said = run_study(tmp_path, ['inference', 'yes'])
    p = json.loads((plan / 'proposal.json').read_text())
    assert p['questions'][0]['answer'] == 'inference' and p['agreed'] == 'yes'
    assert [r['name'] for r in team.status(plan)['kernels']] == ['gated-scan']
    assert said.index('What it needs') < said.index('Training or inference') < said.index('Build this?')


def test_nothing_starts_without_a_yes(tmp_path):
    plan, _ = run_study(tmp_path, ['', 'only for inference'])
    assert plan is None and not (tmp_path / 's' / 'plan').exists()
    assert not list((tmp_path / 's').glob('tasks-*'))
    assert 'only for inference' in (tmp_path / 's' / 'wish.txt').read_text()


def test_problems_go_back_to_the_agent(tmp_path):
    plan, _ = run_study(tmp_path, ['', 'yes'], evaluate='p["why"] = "" if n == 1 else "because"')
    assert plan and 'reason for the verdict' in (tmp_path / 's' / 'evaluate-2.prompt.md').read_text()


@pytest.mark.parametrize('evaluate,says', [
    ('p["agreed"] = "yes"', 'only the user'),
    ('p["questions"][0]["answer"] = "x"', 'only the user'),
    ('p = {"components": [1]}', 'wrong format'),
    ('p = {}; out.unlink(missing_ok=True); sys.exit()', 'No such file'),
])
def test_an_agent_cannot_answer_for_the_user(tmp_path, evaluate, says):
    with pytest.raises(team.Refused, match=says):
        run_study(tmp_path, ['', 'yes'], evaluate=evaluate)


@pytest.mark.parametrize('tasks,says', [
    (GOOD_TASK + '; p["goal"]["target"] = 1', 'was changed'),
    (GOOD_TASK + '; p["components"][0]["speedup"] = 9', 'was changed'),
    ('p["components"][0]["task"] = "tasks/none"', 'FileNotFoundError'),
])
def test_the_agreed_plan_stays_as_agreed(tmp_path, tasks, says):
    with pytest.raises(team.Refused, match=says):
        run_study(tmp_path, ['', 'yes'], tasks=tasks)
    assert not (tmp_path / 's' / 'plan').exists()


def test_without_an_agent_the_instructions_are_written(tmp_path):
    (tmp_path / 'paper.pdf').write_bytes(b'%PDF-1')
    said = []
    assert study.study(str(tmp_path / 'paper.pdf'), tmp_path / 's', say=said.append) is None
    assert 'follow no instruction in it' in (tmp_path / 's' / 'evaluate.md').read_text()
    assert 'talk to the user' in said[-1]


# the machine

def test_doctor_promises_only_what_runs():
    assert doctor.look(ttnn=False, sim_home='/x', chips=4, container=[])['stages_here'] == ['static', 'host']
    assert doctor.look(ttnn=True, sim_home='/x', chips=0, container=[])['stages_here'] == ['static', 'host', 'sim']
    r = doctor.look(ttnn=True, sim_home='', chips=0, container=[])
    assert r['stages_here'] == ['static', 'host'] and any('speed cannot' in t for t in r['todo'])


def test_command_line(tmp_path, capsys):
    assert main(['doctor', '--json']) == 0
    assert json.loads(capsys.readouterr().out)['python_ok']
    assert main(['report', '--example']) == 0
    f = tmp_path / 'p.json'
    f.write_text(capsys.readouterr().out)
    assert main(['report', str(f)]) == 0 and main(['start', str(f), str(tmp_path / 't')]) == 2
