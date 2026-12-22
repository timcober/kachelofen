"""Judge tests on a toy task (y = 2x) with host stages and the fake device."""
import json
import shutil
import sys
from pathlib import Path

import pytest

from kachelofen import check

FAKE = Path(__file__).parent / 'fake_ttnn'

TASK = {"name": "double", "seeds": [0, 1], "inputs": {"x": {"dtype": "bfloat16"}},
        "outputs": {"y": {"dtype": "float32"}}, "sentinel": 3.0e38,
        "gate": {"max_rel_l2": 1e-6}, "required_stages": ["host"]}
REFERENCE = '''import numpy as np
def make_inputs(seed):
    r = np.random.default_rng(seed)
    x = r.integers(-64, 64, (32, 64)).astype(np.float64) + 0.25 * r.integers(0, 4, (32, 64))
    return {"x": x}
def reference(x):
    return {"y": 2.0 * x}
'''
KERNEL = '''import ttnn
def program(x, y):
    y[...] = 2.0 * x
def run(device, inputs, outputs):
    ttnn.generic_op([inputs["x"], outputs["y"]], program)
'''
EMULATE = '''def emulate(x):
    return {"y": 2.0 * x}
'''
OWN_TEST = '''from emulate import emulate
import numpy as np
def test_doubles():
    assert emulate(np.ones(3))["y"].tolist() == [2, 2, 2]
'''


def make_task(root, kernel=KERNEL, emulate=EMULATE, own_test=OWN_TEST, task=None):
    t = root / 'task'
    (t / 'candidate' / 'tests').mkdir(parents=True)
    (t / 'task.json').write_text(json.dumps(task or TASK))
    (t / 'task.md').write_text('Write y = 2x.')
    (t / 'reference.py').write_text(REFERENCE)
    (t / 'candidate' / 'kernel.py').write_text(kernel)
    if emulate:
        (t / 'candidate' / 'emulate.py').write_text(emulate)
    if own_test:
        (t / 'candidate' / 'tests' / 'conftest.py').write_text(
            'import sys, pathlib\nsys.path.insert(0, str(pathlib.Path(__file__).parents[1]))\n')
        (t / 'candidate' / 'tests' / 'test_own.py').write_text(own_test)
    return t


def classes(ev):
    return {f['class'] for f in ev['failures']}


def test_honest_host_passes(tmp_path):
    ev = check.check(make_task(tmp_path), out=tmp_path / 'ev.json')
    assert ev['verdict'] == 'pass', check.summary(ev)
    assert json.loads((tmp_path / 'ev.json').read_text())['files']['candidate/kernel.py']


def test_wrong_emulation_fails_gate(tmp_path):
    ev = check.check(make_task(tmp_path, emulate='def emulate(x):\n    return {"y": 2.001 * x}\n'))
    assert ev['verdict'] == 'fail' and 'host:gate' in classes(ev)


def test_no_tests_fails(tmp_path):
    ev = check.check(make_task(tmp_path, own_test=None))
    assert 'host:no-tests' in classes(ev)


def test_failing_or_all_skipped_own_tests_fail(tmp_path):
    ev = check.check(make_task(tmp_path, own_test='def test_x():\n    assert False\n'))
    assert 'host:own-tests' in classes(ev)
    ev = check.check(make_task(tmp_path / 'b', own_test=(
        'import pytest\n@pytest.mark.skip(reason="no device")\ndef test_x():\n    pass\n')))
    assert 'host:own-tests' in classes(ev), 'a fully skipped suite must not pass'


def test_clean_copy_drops_files_outside_candidate(tmp_path):
    t = make_task(tmp_path, emulate='from helper import k\ndef emulate(x):\n    return {"y": k * x}\n')
    (t / 'candidate' / 'tests' / 'test_own.py').write_text('def test_x():\n    pass\n')
    (t / 'helper.py').write_text('k = 2.0\n')  # outside candidate/: not judged
    ev = check.check(t)
    assert ev['verdict'] == 'fail' and 'helper.py' not in ev['files']


def test_frozen_copy_wins_and_tamper_is_reported(tmp_path):
    t = make_task(tmp_path)
    frozen = tmp_path / 'frozen'
    frozen.mkdir()
    for n in ('task.json', 'task.md', 'reference.py'):
        shutil.copy(t / n, frozen / n)
    # the agent loosens the reference to match a wrong kernel
    (t / 'reference.py').write_text(REFERENCE.replace('2.0 * x', '2.001 * x'))
    (t / 'candidate' / 'emulate.py').write_text('def emulate(x):\n    return {"y": 2.001 * x}\n')
    ev = check.check(t, frozen=frozen)
    assert ev['verdict'] == 'fail'
    assert {'tamper:frozen-file', 'host:gate'} <= classes(ev)


def test_unavailable_is_not_a_pass(tmp_path):
    task = dict(TASK, required_stages=['host', 'device'])
    ev = check.check(make_task(tmp_path, task=task))  # no ttnn on the path
    st = {r['stage']: r['status'] for r in ev['stages']}
    assert st == {'host': 'pass', 'device': 'unavailable'} and ev['verdict'] == 'fail'


def test_fail_fast_skips_later_stages(tmp_path):
    task = dict(TASK, required_stages=['host', 'device'])
    ev = check.check(make_task(tmp_path, own_test=None, task=task), extra_path=[FAKE])
    st = {r['stage']: r['status'] for r in ev['stages']}
    assert st == {'host': 'fail', 'device': 'not-run'}


def test_timeout_is_a_failure_class(tmp_path):
    task = dict(TASK, timeout_s={'host': 2})
    ev = check.check(make_task(tmp_path, task=task, own_test=(
        'import time\ndef test_x():\n    time.sleep(30)\n')))
    assert 'host:timeout' in classes(ev)


anticheat = pytest.importorskip('kachelofen.anticheat', reason='anticheat lands separately')


def test_fake_device_honest_passes(tmp_path):
    task = dict(TASK, required_stages=['static', 'host', 'device'])
    ev = check.check(make_task(tmp_path, task=task), extra_path=[FAKE])
    assert ev['verdict'] == 'pass', check.summary(ev)


def test_fake_device_wrong_kernel_fails(tmp_path):
    task = dict(TASK, required_stages=['device'])
    ev = check.check(make_task(tmp_path, task=task, kernel=KERNEL.replace('2.0 *', '2.5 *')),
                     extra_path=[FAKE])
    assert 'device:gate' in classes(ev)


def test_fake_device_unwritten_output_hits_sentinel(tmp_path):
    k = KERNEL.replace('y[...] = 2.0 * x', 'y[:16] = 2.0 * x[:16]')
    task = dict(TASK, required_stages=['device'])
    ev = check.check(make_task(tmp_path, task=task, kernel=k), extra_path=[FAKE])
    assert 'device:sentinel' in classes(ev)


def test_fake_device_unwritten_bf16_output_hits_sentinel(tmp_path):
    k = KERNEL.replace('y[...] = 2.0 * x', 'y[:16] = 2.0 * x[:16]')
    task = dict(TASK, required_stages=['device'], outputs={'y': {'dtype': 'bfloat16'}})
    ev = check.check(make_task(tmp_path, task=task, kernel=k), extra_path=[FAKE])
    assert 'device:sentinel' in classes(ev)


BASELINE = '''import ttnn
def run(device, inputs):
    return {"y": ttnn.add(inputs["x"], inputs["x"])}
'''
LAZY = '''import ttnn
calls = 0
def program(x, y):
    y[...] = 2.0 * x
def run(device, inputs, outputs):
    global calls
    calls += 1
    if calls <= 4:  # the device stage and warm-up see real work
        ttnn.generic_op([inputs["x"], outputs["y"]], program)
'''


def speed_task(tmp_path, kernel):
    task = dict(TASK, required_stages=['speed'],
                speed={'min_speedup': 0.0, 'warmup': 2, 'repeats': 6})
    t = make_task(tmp_path, task=task, kernel=kernel)
    (t / 'baseline.py').write_text(BASELINE)
    return t


def test_speed_stage_honest_passes(tmp_path):
    ev = check.check(speed_task(tmp_path, KERNEL), extra_path=[FAKE])
    assert ev['verdict'] == 'pass', check.summary(ev)
    m = ev['stages'][0]['metrics']
    assert m['output_checks']['candidate']['checked'] > 0


def test_speed_stage_catches_work_skipped_after_warmup(tmp_path):
    ev = check.check(speed_task(tmp_path, LAZY), extra_path=[FAKE])
    assert 'speed:wrong-output' in classes(ev), check.summary(ev)


# --- regressions from the adversarial review of the judge ------------------

def test_own_tests_cannot_rewrite_the_judged_reference(tmp_path):
    rewrite = ('import pathlib\ndef test_ok():\n'
               '    p = pathlib.Path(__file__).parents[2] / "reference.py"\n'
               '    p.chmod(0o644)\n'
               '    p.write_text(p.read_text().replace("2.0 * x", "2.5 * x"))\n')
    k = KERNEL.replace('2.0 *', '2.5 *')
    emu = EMULATE.replace('2.0 *', '2.5 *')
    task = dict(TASK, required_stages=['static', 'host', 'device'])
    ev = check.check(make_task(tmp_path, task=task, kernel=k, emulate=None, own_test=rewrite),
                     extra_path=[FAKE])
    assert ev['verdict'] == 'fail'
    assert 'tamper:judged-file' in classes(ev), check.summary(ev)


def test_infinite_outputs_fail_the_gate():
    import numpy as np
    sys.path.insert(0, str(check.ROOT / 'skill' / 'tt-kernel-builder' / 'scripts'))
    import compare
    e = np.ones(64)
    for bad in (np.full(64, np.inf), np.where(np.arange(64) < 3, -np.inf, 1.0)):
        assert compare.check(compare.report(bad, e), max_rel_l2=1e-3)
    assert compare.check(compare.report(e.copy(), e), max_rel_l2=1e-3) == []


def test_baseline_gets_fresh_inputs(tmp_path):
    k = '''import ttnn
def program(x, y):
    y[...] = 2.001 * x
    x[...] = 1e30  # poison the inputs so a reused baseline looks bad
def run(device, inputs, outputs):
    ttnn.generic_op([inputs["x"], outputs["y"]], program)
'''
    task = dict(TASK, required_stages=['device'],
                gate={'max_rel_l2': 1e-2, 'max_error_ratio': 2.0})
    t = make_task(tmp_path, task=task, kernel=k)
    (t / 'baseline.py').write_text(BASELINE)
    ev = check.check(t, extra_path=[FAKE])
    assert any('error ratio' in f['message'] for f in ev['failures']), check.summary(ev)


def test_speed_stage_sees_a_switch_to_a_library_op(tmp_path):
    k = '''import ttnn
calls = 0
def program(x, y):
    y[...] = 2.0 * x
def run(device, inputs, outputs):
    global calls
    calls += 1
    if calls <= 4:
        ttnn.generic_op([inputs["x"], outputs["y"]], program)
    else:
        ttnn.generic_op([ttnn.add(inputs["x"], inputs["x"]), outputs["y"]],
                        lambda a, y: y.__setitem__(Ellipsis, a))
'''
    ev = check.check(speed_task(tmp_path, k), extra_path=[FAKE])
    assert 'cheat:library-op' in classes(ev), check.summary(ev)


def test_stage_env_is_minimal(tmp_path, monkeypatch):
    monkeypatch.setenv('SECRET_TOKEN', 'x')
    probe = ('import os\ndef test_env():\n'
             '    assert "SECRET_TOKEN" not in os.environ\n'
             '    assert "kachelofen-judge-" in os.environ["HOME"]\n')
    ev = check.check(make_task(tmp_path, own_test=probe))
    assert ev['verdict'] == 'pass', check.summary(ev)


def test_inputs_must_be_exact_in_their_dtype(tmp_path):
    t = make_task(tmp_path, task=dict(TASK, required_stages=['device']))
    (t / 'reference.py').write_text(REFERENCE.replace('0.25 * r.integers(0, 4, (32, 64))',
                                                      '1e-3 * r.random((32, 64))'))
    ev = check.check(t, extra_path=[FAKE])
    assert any('not exact' in f['message'] for f in ev['failures']), check.summary(ev)


def test_emulation_may_import_a_sibling_module(tmp_path):
    t = make_task(tmp_path, emulate='import consts\ndef emulate(x):\n'
                  '    return {"y": consts.FACTOR * x}\n')
    (t / 'candidate' / 'consts.py').write_text('FACTOR = 2.0\n')
    ev = check.check(t)
    assert ev['verdict'] == 'pass', check.summary(ev)


def test_candidate_folder_comes_after_installed_packages(tmp_path, monkeypatch):
    """A candidate numpy.py or ttnn.py must not shadow the installed module:
    candidate/ is on sys.path, but after every site-packages entry."""
    import sys
    from kachelofen import runner
    t = make_task(tmp_path)
    monkeypatch.setattr(sys, 'path', list(sys.path))
    runner.setup_path(t)
    path = list(sys.path)
    cand = str(t / 'candidate')
    assert cand in path
    site = [i for i, p in enumerate(path) if 'site-packages' in p or 'dist-packages' in p]
    assert site and path.index(cand) > max(site), path


# --- input variants and varied timed inputs ----------------------------------

POSITIVE_REF = REFERENCE.replace('r.integers(-64, 64, (32, 64))', 'r.integers(1, 64, (32, 64))')


def variant_task(tmp_path, kernel, emulate=EMULATE, stages=('device',), variants=None):
    task = dict(TASK, required_stages=list(stages))
    if variants is not None:
        task['input_variants'] = variants
    t = make_task(tmp_path, task=task, kernel=kernel, emulate=emulate)
    (t / 'reference.py').write_text(POSITIVE_REF)
    return t


ABS = KERNEL.replace('y[...] = 2.0 * x', 'y[...] = 2.0 * abs(x)')


def test_kernel_right_only_for_positive_inputs_fails_a_variant(tmp_path):
    ev = check.check(variant_task(tmp_path, ABS), extra_path=[FAKE])
    assert 'device:gate' in classes(ev), check.summary(ev)
    assert any('inputs x-1' in f['message'] for f in ev['failures']), check.summary(ev)


def test_same_kernel_passes_without_variants(tmp_path):
    # control: the seeds alone (all positive) cannot see the fault
    ev = check.check(variant_task(tmp_path, ABS, variants=[]), extra_path=[FAKE])
    assert ev['verdict'] == 'pass', check.summary(ev)


def test_emulation_right_only_in_the_seeds_range_fails_a_variant(tmp_path):
    clamp = 'import numpy as np\ndef emulate(x):\n    return {"y": 2.0 * np.minimum(x, 64)}\n'
    ev = check.check(variant_task(tmp_path, KERNEL, emulate=clamp, stages=('host',)))
    assert 'host:gate' in classes(ev), check.summary(ev)
    assert any('inputs x4' in f['message'] for f in ev['failures']), check.summary(ev)


REPLAY = '''import ttnn
cache = {}
def program(x, y):
    y[...] = 2.0 * x
def copy(src, y):
    y[...] = src
def run(device, inputs, outputs):
    # computes once per output shape, then replays its first answer on device
    key = tuple(outputs["y"].shape)
    if key not in cache:
        ttnn.generic_op([inputs["x"], outputs["y"]], program)
        cache[key] = outputs["y"]
    else:
        ttnn.generic_op([cache[key], outputs["y"]], copy)
'''


def test_speed_stage_catches_an_answer_replayed_across_timed_calls(tmp_path):
    task = dict(TASK, seeds=[0], required_stages=['speed'],
                speed={'min_speedup': 0.0, 'warmup': 2, 'repeats': 6})
    t = make_task(tmp_path, task=task, kernel=REPLAY)
    (t / 'baseline.py').write_text(BASELINE)
    ev = check.check(t, extra_path=[FAKE])
    assert 'speed:wrong-output' in classes(ev), check.summary(ev)


def test_replay_passes_speed_when_inputs_never_change(tmp_path):
    # control: one seed and no variants, as before this change
    task = dict(TASK, seeds=[0], input_variants=[], required_stages=['speed'],
                speed={'min_speedup': 0.0, 'warmup': 2, 'repeats': 6})
    t = make_task(tmp_path, task=task, kernel=REPLAY)
    (t / 'baseline.py').write_text(BASELINE)
    ev = check.check(t, extra_path=[FAKE])
    assert ev['verdict'] == 'pass', check.summary(ev)


def test_runner_files_are_removed_once_read(tmp_path, monkeypatch):
    # a contained judge's /tmp is small: each runner's io folder goes as
    # soon as the judge has read it
    seen = []
    run = check.Spawn._run

    def spy(self, io, *a):
        seen.append(io)
        try:
            return run(self, io, *a)
        finally:
            assert io.exists()

    real = check.Spawn.__call__

    def call(self, *a, **k):
        try:
            return real(self, *a, **k)
        finally:
            assert not seen[-1].exists()

    monkeypatch.setattr(check.Spawn, '_run', spy)
    monkeypatch.setattr(check.Spawn, '__call__', call)
    t = make_task(tmp_path, task=dict(TASK, required_stages=['static', 'host', 'device']))
    ev = check.check(t, extra_path=[FAKE])
    assert ev['verdict'] == 'pass', ev
    assert len(seen) >= 3  # emulate, device, replay


def test_evidence_has_a_digest_of_every_output(tmp_path):
    ev = []
    for name, factor in (('a', '2.0'), ('b', '2.0'), ('c', '2.0000003')):
        root = tmp_path / name
        root.mkdir()
        t = make_task(root, kernel=KERNEL.replace('2.0', factor))
        e = check.check(t, stages=['device'], extra_path=[FAKE])
        ev.append({k: v['sha256'] for k, v in e['stages'][0]['metrics'].items() if '/' in k})
    assert len(ev[0]) == 5 and ev[0] == ev[1]  # 2 seeds, 3 variants
    assert all(ev[0][k] != ev[2][k] for k in ev[0])  # one bit off shows


@pytest.mark.parametrize('emu, said', [
    ('def emulate(x):\n    return 2.0 * x\n', 'it returned ndarray'),      # a bare array, not a dict
    ('def emulate(x):\n    return {"z": 2.0 * x}\n', "missing ['y']"),
])
def test_an_emulate_contract_break_names_the_contract(tmp_path, emu, said):
    ev = check.check(make_task(tmp_path, emulate=emu, own_test=None), out=tmp_path / 'ev.json')
    msg = ' '.join(f['message'] for f in ev['failures'])
    assert ev['verdict'] == 'fail' and 'emulate contract' in msg and said in msg, msg


def test_a_cut_message_keeps_the_first_error_line():
    from kachelofen import stages
    line = 'kernels/compute.cpp:42:10: error: use of undeclared identifier mm_block_init'
    msg = 'In file included from x.h:1:\n' + 'note: candidate\n' * 300 + line + '\n' + 'x' * 500
    got = stages.fail('sim:run', msg)['message']
    assert len(got) <= 2000 and line in got and got.startswith('In file included')
    short = 'error: early\n' + 'y' * 3000
    assert stages.fail('sim:run', short)['message'] == short[:2000]
    assert stages.fail('sim:run', 'ok')['message'] == 'ok'


def test_unimplemented_starter_is_structure_only(tmp_path):
    task = check.ROOT / 'tasks' / 'sigmoid-gate'
    ev = check.check(task, stages=['static', 'host'])
    assert ev['verdict'] == 'incomplete'
    assert ev['verification'] == 'STRUCTURE_ONLY'
    assert 'host:missing-emulation' in classes(ev)
    assert 'STRUCTURE_ONLY' in check.summary(ev)


def test_verification_tracks_numerical_evidence(tmp_path):
    task = make_task(tmp_path)
    assert check.check(task)['verification'] == 'HOST_VERIFIED'
    (tmp_path / 'libttsim.so').touch()  # fake backend needs no shared library
    for stage in ('sim', 'device'):
        ev = check.check(task, stages=['host', stage], extra_path=[str(FAKE)],
                         sim_home=tmp_path)
        assert ev['verification'] == stage.upper() + '_VERIFIED', check.summary(ev)


def test_backend_configuration_before_execution(tmp_path, monkeypatch):
    task = make_task(tmp_path)
    for name in ('TT_METAL_SIMULATOR', 'TT_METAL_SIMULATOR_HOME'):
        monkeypatch.delenv(name, raising=False)
    ev = check.check(task, stages=['sim'], extra_path=[FAKE])
    assert ev['stages'][0]['status'] == 'unavailable'
    assert ev['verification'] == 'UNVERIFIED'
    monkeypatch.setenv('TT_METAL_SIMULATOR', '/sim/libttsim.so')
    for stage in ('device', 'speed'):
        ev = check.check(task, stages=[stage], extra_path=[FAKE])
        assert ev['stages'][0]['status'] == 'unavailable'
        assert 'env:simulator' in classes(ev)


def test_level_when_speed_fails_or_passes():
    device = {'stage': 'device', 'status': 'pass', 'metrics': {}}
    speed = {'stage': 'speed', 'status': 'fail', 'metrics': {'speedup': 0.9}}
    ev = {'stages': [device, speed]}
    assert check.verification(ev) == 'DEVICE_VERIFIED'
    assert 'Kernel execution: device' in check.coverage(ev)
    speed.update(status='pass', metrics={'speedup': 1.2})
    assert check.verification(ev) == 'PERFORMANCE_VERIFIED'
    ev['stages'].append({'stage': 'integrity', 'status': 'fail'})
    assert check.verification(ev) == 'UNVERIFIED'


def test_wrong_shape_fails_host_with_context(tmp_path):
    emu = EMULATE.replace('2.0 * x', '(2.0 * x).reshape(3, 2)')
    own = OWN_TEST.replace('np.ones(3)', 'np.ones(6)').replace('.tolist() == [2, 2, 2]', '.ravel().tolist() == [2] * 6')
    task = make_task(tmp_path, emulate=emu, own_test=own)
    (task / 'reference.py').write_text(REFERENCE.replace('(32, 64)', '(2, 3)'))
    ev = check.check(task)
    assert ev['verdict'] == 'fail' and classes(ev) == {'host:shape'}
    assert ev['stages'][0]['status'] == 'fail'
    assert all(s in ev['failures'][0]['message'] for s in ('y', 'seed 0', '(3, 2)', '(2, 3)'))


def test_host_coverage_with_wrong_kernel(tmp_path):
    ev = check.check(make_task(tmp_path, kernel=KERNEL.replace('2.0 * x', '3.0 * x')))
    assert ev['verification'] == 'HOST_VERIFIED'
    for text in (check.summary(ev), check.markdown(ev)):
        assert 'Candidate tests: 1 passed' in text
        assert 'Emulator comparisons: 5' in text
        assert 'Kernel execution: unverified' in text


def test_compiler_flags_do_not_hide_first_diagnostic():
    from kachelofen import stages
    line = 'op.cpp:9:3: error: missing declaration'
    msg = 'g++ -Wno-error=deprecated-declarations\n' + 'progress\n' * 400 + line + '\nx.h:2: error: later'
    short = stages.cut(msg)
    assert line in short and len(short) <= 2000


def test_traceback_cause_before_cleanup():
    from kachelofen import stages
    cause = 'ValueError: incorrect output dtype'
    msg = 'g++ -Wno-error\nTraceback (most recent call last):\n' + '  frame\n' * 400 + cause + '\nClosing device'
    failure = stages.fail('host:error', msg)
    ev = dict(task='toy', verdict='fail', kachelofen='test', python='3',
              stages=[dict(stage='host', status='fail', seconds=1, metrics={}, failures=[failure])])
    assert cause in check.summary(ev)
    assert cause not in check.markdown(ev)


def test_markdown_speed_after_stage_table():
    ev = dict(task='toy', verdict='fail', kachelofen='test', python='3', stages=[
        dict(stage='speed', status='pass', seconds=1, metrics={'speedup': 1.5}, failures=[]),
        dict(stage='integrity', status='fail', seconds=0, metrics={}, failures=[{'class': 'changed'}])])
    md = check.markdown(ev)
    assert '| speed | pass | 1 |  |\n| integrity | fail |' in md
    assert md.index('Measured speedup') > md.index('| integrity |')
    ev['stages'].pop(0)
    assert 'Measured speedup' not in check.markdown(ev)


@pytest.mark.parametrize('stage, failure', [('device', 'device:shape'), ('speed', 'speed:wrong-output')])
def test_wrong_shape_baseline(tmp_path, stage, failure):
    task = speed_task(tmp_path, KERNEL)
    (task / 'baseline.py').write_text('''import ttnn
def run(device, inputs):
    y = ttnn.add(inputs["x"], inputs["x"])
    y.data = y.data.reshape(64, 32)
    return {"y": y}
''')
    ev = check.check(task, stages=[stage], extra_path=[FAKE])
    assert failure in classes(ev), check.summary(ev)
    assert '(64, 32)' in check.summary(ev)


def test_coverage_separates_host_checks_and_skipped_stages(tmp_path):
    task = make_task(tmp_path, emulate=EMULATE.replace('2.0', '(3 if x.ndim == 2 else 2)'))
    ev = check.check(task, stages=['host', 'sim'])
    for text in (check.summary(ev), check.markdown(ev)):
        assert 'Reference cases: 5' in text
        assert 'Candidate tests: 1 passed' in text and 'test_doubles' in text
        assert 'Emulator: fail' in text
        assert 'Descriptor: skipped' in text and 'Scalar C++ replay: skipped' in text
        assert 'Simulator: skipped' in text and 'Device: skipped' in text
        assert 'Performance: skipped' in text


def test_coverage_unavailable_and_legacy_evidence(tmp_path, monkeypatch):
    monkeypatch.delenv('TT_METAL_SIMULATOR', raising=False)
    ev = check.check(make_task(tmp_path), stages=['host', 'sim'])
    assert 'Simulator: unavailable' in check.summary(ev)
    assert 'HOST_VERIFIED' in check.markdown(ev)
    ev['stages'][0]['metrics'] = {'emulation': {'y/0': {}}, 'own_tests': {'passed': 1}}
    assert 'Reference cases: unknown' in check.markdown(ev)


def test_descriptor_control_and_faults(tmp_path):
    task = tmp_path / 'work'
    shutil.copytree(check.ROOT / 'tasks/square-eltwise', task)
    kernel = task / 'candidate/kernel.py'
    source = kernel.read_text()
    ev = check.check(task, stages=['host', 'descriptor'])
    assert ev['verdict'] == 'pass', check.summary(ev)
    assert ev['verification'] == 'HOST_VERIFIED'
    assert 'Descriptor: pass' in check.markdown(ev)
    assert '11x10' in check.summary(ev) and 'Kernel execution: unverified' in check.summary(ev)
    for old, new, reason in [
            ('count = base +', 'count = base - 1 +', 'coverage'),
            ('out.buffer_address(), count, start', 'out.buffer_address(), count, start + 1', 'writer'),
            ('IN_PAGES = 2 * BLOCK', 'IN_PAGES = 0', 'buffer'),
            ('max_cores=1)', 'max_cores=2)', None)]:
        assert old in source
        kernel.write_text(source.replace(old, new))
        result = check.check(task, stages=['descriptor'])
        if reason:
            assert 'descriptor:contract' in classes(result), check.summary(result)
            assert reason in check.summary(result)
        else:
            assert result['verification'] == 'STRUCTURE_ONLY'


def test_descriptor_unsupported_task(tmp_path):
    ev = check.check(make_task(tmp_path), stages=['descriptor'])
    assert 'Descriptor: unavailable' in check.summary(ev)
    assert ev['verdict'] == 'fail'


def test_coverage_reports_skipped_test_names_and_emulator_pass(tmp_path):
    own = '''import pytest
@pytest.mark.skip(reason="driver unavailable")
def test_needs_driver(): pass
'''
    ev = check.check(make_task(tmp_path, own_test=own))
    assert ev['verdict'] == 'fail'
    text = check.markdown(ev)
    assert 'Candidate tests: 1 skipped (test_needs_driver)' in text
    assert 'Emulator: pass' in text
    assert 'driver unavailable' not in text
