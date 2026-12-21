"""In-place outputs and host inputs, on the task embedding-grad-inplace: the
judge passes a right kernel and catches each planted one. Fake device: the
kernels here are numpy stand-ins, not device kernels."""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from kachelofen import check, stages, tasklint

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / 'tasks' / 'embedding-grad-inplace'
FAKE = Path(__file__).parent / 'fake_ttnn'

KERNEL = """import numpy as np
import ttnn


def rne(a):
    u = np.ascontiguousarray(a, np.float32).view(np.uint32).astype(np.uint64)
    return (((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16).astype(np.uint32).view(np.float32).reshape(a.shape)


def away(a):
    u = np.ascontiguousarray(a, np.float32).view(np.uint32).astype(np.uint64)
    return (((u + 0x8000) >> 16) << 16).astype(np.uint32).view(np.float32).reshape(a.shape)


first = []


def run(device, inputs, outputs, upload):
    assert set(inputs) == {'ids', 'de'} and isinstance(inputs['ids'], np.ndarray)
    ids = inputs['ids'].ravel().astype(np.int64)
    order = list(range(len(ids)))
    #IDS

    def program(de, schedule, y):
        ids = schedule[0, 0, 0].astype(np.int64)
        for r in sorted(set(ids // 32)):
            total = np.zeros((32, y.shape[-1]), np.float32)
            for i in order:
                if ids[i] // 32 == r:
                    total[ids[i] % 32] += de[0, 0, i]
            y[0, 0, 32 * r:32 * r + 32] = rne(y[0, 0, 32 * r:32 * r + 32] + rne(total))
        #END

    ttnn.generic_op([inputs['de'], upload(ids[None]), outputs['y']], program)
"""
SUM = 'rne(y[0, 0, 32 * r:32 * r + 32] + rne(total))'
LOOP = "                if ids[i] // 32 == r:\n"
PLANTS = {
    'an id that repeats counts once': (LOOP, LOOP.replace(' == r:', ' == r and ids[i] not in ids[:i]:')),
    'the whole table is written': ('#END', 'y += 0.0'),
    'one tile row without a token is written': ('#END', 'y[0, 0, 64:96] += 0.0'),
    'the first row is missed': (LOOP, LOOP.replace(' == r:', ' == r and ids[i] != 0:')),
    'the last row is missed': (LOOP, LOOP.replace(' == r:', ' == r and ids[i] != y.shape[2] - 1:')),
    'one rounding': (SUM, SUM.replace('rne(total)', 'total')),
    'the sum is rounded away from zero': (SUM, SUM.replace('rne(total)', 'away(total)')),
    'the second group of a tile row is lost': (LOOP, LOOP.replace(
        ' == r:', ' == r and i // 32 == min(j // 32 for j in order if ids[j] // 32 == r):')),
    'the tokens in reverse order': ('#IDS', 'order = order[::-1]'),
    'the token groups in descending order': ('#IDS', 'order.sort(key=lambda i: (-(i // 32), i))'),
    'every token is rounded into the table': (
        "total[ids[i] % 32] += de[0, 0, i]", "total[ids[i] % 32] = rne(total[ids[i] % 32] + de[0, 0, i])"),
    'the old values are lost': (SUM, 'rne(total)'),
    'the schedule of the first call': ('#IDS', 'first.append(ids); ids = first[0] if len(first[0]) == len(ids) else ids'),
    'only the rows with a token are written': (  # -0 + 0 is +0 in stock
        'y[0, 0, 32 * r:32 * r + 32] = ' + SUM,
        'hit = np.unique(ids[ids // 32 == r]); y[0, 0, hit] = rne(y[0, 0, hit] + rne(total[hit % 32]))'),
}


def judge(tmp_path, kernel, stage='device', **task):
    t = tmp_path / 'task'
    shutil.copytree(TASK, t, ignore=shutil.ignore_patterns('__pycache__'))
    spec = dict(json.loads((t / 'task.json').read_text()), required_stages=[stage], **task)
    (t / 'task.json').write_text(json.dumps(spec))
    (t / 'candidate' / 'kernel.py').write_text(kernel)
    return check.check(t, extra_path=[FAKE])


def test_the_right_kernel_passes(tmp_path):
    ev = judge(tmp_path, KERNEL)
    assert ev['verdict'] == 'pass', check.summary(ev)
    m = ev['stages'][0]['metrics']
    assert m['no_kernel_replay'] == 'outputs wrong'
    assert all(v['bits_differ_from_baseline'] == 0 for v in m.values() if isinstance(v, dict))
    assert {'y/0', 'y/3', 'y/0x-1', 'y/0x4'} <= set(m)


@pytest.mark.parametrize('plant', sorted(PLANTS))
def test_a_planted_kernel_fails(tmp_path, plant):
    old, new = PLANTS[plant]
    assert KERNEL.count(old) == 1
    ev = judge(tmp_path, KERNEL.replace(old, new))
    classes = {f['class'] for f in ev['failures']}
    assert 'device:bits' in classes and classes <= {'device:bits', 'device:gate'}, check.summary(ev)


def test_a_needless_write_is_named(tmp_path):
    ev = judge(tmp_path, KERNEL.replace(*PLANTS['one tile row without a token is written']))
    said = [f['message'] for f in ev['failures'] if f['class'] == 'device:bits']
    n = int(said[0].split()[0])
    assert n > 0 and f'{n} of them in tiles that the kernel must not write' in said[0]


def test_a_kernel_that_does_nothing_fails(tmp_path):
    ev = judge(tmp_path, KERNEL.replace('ttnn.generic_op([', 'program = lambda *a: None\n    ttnn.generic_op(['))
    assert {'device:bits', 'device:gate'} <= {f['class'] for f in ev['failures']}


def test_device_data_cannot_come_back_to_the_host(tmp_path):
    ev = judge(tmp_path, KERNEL.replace("    order = list", "    ttnn.to_torch(outputs['y'])\n    order = list"))
    assert 'cheat:host-transfer' in {f['class'] for f in ev['failures']}


@pytest.mark.parametrize('plant', [None, 'one rounding', 'the whole table is written'])
def test_the_speed_stage(tmp_path, plant):
    kernel = KERNEL.replace(*PLANTS[plant]) if plant else KERNEL
    t = dict(speed={'min_speedup': 0.0, 'warmup': 1, 'repeats': 2, 'sustained_s': 1.0})
    ref = TASK / 'reference.py'
    ev = judge_small(tmp_path, kernel, ref, t)
    assert (ev['verdict'] == 'pass') == (plant is None), check.summary(ev)
    assert 'sustained' not in ev['stages'][0]['metrics']
    assert ev['stages'][0]['metrics']['reported']['zipf']['output_checks']['candidate']['checked']
    if plant:
        assert {f['class'] for f in ev['failures']} == {'speed:bits'}


def judge_small(tmp_path, kernel, ref, task):
    """The speed stage at the small shapes: the real table needs 2.5 GB."""
    t = tmp_path / 'task'
    shutil.copytree(TASK, t, ignore=shutil.ignore_patterns('__pycache__'))
    spec = dict(json.loads((t / 'task.json').read_text()), required_stages=['speed'], **task)
    (t / 'task.json').write_text(json.dumps(spec))
    text = ref.read_text().replace('(4748, 128, 2048)', '(64, 4, 96)')
    (t / 'reference.py').write_text(text + '\n\nmake_speed_inputs = make_zipf_inputs  # the fixed workload needs the full table\n')
    (t / 'candidate' / 'kernel.py').write_text(kernel)
    return check.check(t, extra_path=[FAKE])


def test_a_baseline_that_changes_the_kept_elements_is_the_tasks_fault(tmp_path):
    t = tmp_path / 'task'
    shutil.copytree(TASK, t, ignore=shutil.ignore_patterns('__pycache__'))
    spec = dict(json.loads((t / 'task.json').read_text()), required_stages=['device'])
    (t / 'task.json').write_text(json.dumps(spec))
    (t / 'candidate' / 'kernel.py').write_text(KERNEL)
    b = (t / 'baseline.py').read_text()
    new = b.replace("inputs['held'], ttnn.embedding_bw", "inputs['de'] if False else ttnn.add(inputs['held'], inputs['held']), ttnn.embedding_bw")
    assert new != b
    (t / 'baseline.py').write_text(new)
    assert 'env:task' in {f['class'] for f in check.check(t, extra_path=[FAKE])['failures']}


def test_a_fault_in_a_reported_case_fails(tmp_path):
    ref = tmp_path / 'reference.py'  # the fault needs the largest id, which only the reported case has
    ref.write_text((TASK / 'reference.py').read_text() + '''

def _with_last(seed):
    x = make_zipf_inputs(seed)
    x['ids'][0, 0, 0, 0] = REAL[0] * TILE - 1
    return x


def make_zipf_inputs(seed, old=make_zipf_inputs):
    x = old(seed)
    x['ids'] = np.minimum(x['ids'], REAL[0] * TILE - 2)
    return x


REPORT_SPEED = {'last': _with_last}
''')
    plant = PLANTS['the last row is missed']
    speed = {'min_speedup': 0.0, 'warmup': 1, 'repeats': 2}
    assert judge_small(tmp_path / 'a', KERNEL, ref, {'speed': speed})['verdict'] == 'pass'
    ev = judge_small(tmp_path / 'b', KERNEL.replace(*plant), ref, {'speed': speed})
    assert ev['failures'] and all('last' in f['message'] for f in ev['failures']), check.summary(ev)


def test_synthetic_speed_ids():
    ref = stages.load(TASK / 'reference.py', 'egi_reference')
    ref._held[0] = np.zeros((1, 1, 1, 1), np.float32)  # without the 2.5 GB
    first = ref.make_speed_inputs(0)['ids']
    assert np.array_equal(first, ref.make_speed_inputs(1)['ids'])
    assert len(set.intersection(*(set(g) for g in first.reshape(-1, 32)))) == 1
    for make, rows, pairs in ((ref.make_speed_inputs, (300, 300), (1158, 1158)), (ref.make_zipf_inputs, (950, 1150), (1700, 1950))):
        ids = make(0)['ids'].ravel().astype(np.int64)
        assert len(ids) == 2048 and ids.max() < 4748 * 32
        assert rows[0] <= len(np.unique(ids // 32)) <= rows[1]
        assert pairs[0] <= len(np.unique(ids // 32 * 64 + np.arange(2048) // 32)) <= pairs[1]


def test_the_ids_are_not_multiplied():
    sys.path.insert(0, str(TASK))
    ref = stages.load(TASK / 'reference.py', 'egi_reference')
    sys.path.remove(str(TASK))
    runs = stages.cases(ref, json.loads((TASK / 'task.json').read_text()))
    assert len(runs) == 7
    for label, x in runs[4:]:
        assert np.array_equal(x['ids'], runs[0][1]['ids']) and not np.array_equal(x['de'], runs[0][1]['de'])


def test_lint(tmp_path):
    assert tasklint.lint(TASK) == []
    t = tmp_path / 'task'
    shutil.copytree(TASK, t, ignore=shutil.ignore_patterns('__pycache__'))
    good = json.loads((t / 'task.json').read_text())
    for change, said in (
            ({'outputs': {'y': {'dtype': 'float32', 'inplace': 'held'}}}, 'same dtype'),
            ({'gate': {'max_rel_l2': 1e6}}, 'does nothing'),
            ({'speed': {'min_sustained_speedup': 1.0}}, 'under load')):
        (t / 'task.json').write_text(json.dumps(dict(good, **change)))
        assert any(said in p for p in tasklint.lint(t)), said
    (t / 'task.json').write_text(json.dumps(good))
    r = (t / 'reference.py').read_text()
    (t / 'reference.py').write_text(r.replace('mask[0, 0, r * TILE', 'mask[0, 0, 0 * r * TILE'))
    assert any('keep()' in p for p in tasklint.lint(t))
