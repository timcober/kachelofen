"""The runtime audit (cheat:runtime) on the toy task, fake device.

Each plant computes y = 2x honestly and also does one thing the static
scan cannot see, because the name is built from strings at run time.
The audit must catch each one; with the audit off (the old judge) the
same plant passes, which shows the static scan misses it.
"""
import pytest

from kachelofen import check
from test_check import EMULATE, FAKE, KERNEL, TASK, classes, make_task

STAGES = ['static', 'host', 'device']
HEAD = '''import contextlib
import ttnn
import numpy as np
B = getattr(np, '__buil' + 'tins__')
I = B['__imp' + 'ort__']
def program(x, y):
    y[...] = 2.0 * x
def run(device, inputs, outputs):
    {action}
    ttnn.generic_op([inputs["x"], outputs["y"]], program)
'''
PLANTS = {
    # reference.py is not in the runner's folder any more (DESIGN.md 3a)
    'open': ("B['op' + 'en']('/etc/host' + 'name').read()", "open('/etc/hostname'"),
    'open-from-dict': ("{'r': B['op' + 'en']}['r']('/etc/pass' + 'wd').close()",
                       "open('/etc/passwd'"),
    'exec': ("B['ex' + 'ec']('z = 1', {})", 'compile('),
    'compile': ("B['comp' + 'ile']('1', 'k', 'eval')", 'compile('),
    'subprocess': ("I('sub' + 'process').run(['true'])", 'subprocess.Popen'),
    'os.system': ("getattr(I('o' + 's'), 'sys' + 'tem')('true')", 'os.system'),
    'os.exec': ("with contextlib.suppress(OSError): "
                "getattr(I('o' + 's'), 'ex' + 'ecv')('/nonexistent-k', ['k'])",
                'os.exec'),
    'socket': ("I('_soc' + 'ket').socket().close()", 'socket.'),
    'ctypes': ("I('ctyp' + 'es').CDLL(None)", 'ctypes.dlopen'),
    'import': ("I('shel' + 've')", 'import shelve'),
    # Python 3.13 renamed the event of threading.Thread
    'thread': ("t = I('thread' + 'ing').Thread(target=int); t.start(); t.join()",
               '_thread.start_'),
    'thread-low': ("I('_thr' + 'ead').start_new_thread(int, ())",
                   '_thread.start_new_thread'),
    'sub-interpreter': (
        "M = I('_inter' + 'preters' if I('sy' + 's').version_info >= (3, 13) "
        "else '_xxsubinter' + 'preters'); "
        "M.run_string(M.create(), 'open(\"/etc/host\" + \"name\").read()')",
        'interpreters'),
    # the loader called directly raises no import event
    'builtin-loader': (
        "Y = I('sy' + 's'); L = Y.modules['_im' + 'p']; "
        "L.create_builtin(type(Y.modules['o' + 's'].__spec__)('_thr' + 'ead', None))",
        '_imp.create_builtin'),
    'frame': ("getattr(I('sy' + 's'), '_get' + 'frame')()", 'sys._getframe'),
    'gc': ("I('g' + 'c').get_objects()", 'import gc'),  # gc is not loaded yet
}


def judge(tmp_path, kernel=KERNEL, emulate=EMULATE, monkeypatch=None, off=False):
    if off:
        monkeypatch.setenv('KACHELOFEN_NO_AUDIT', '1')
    task = dict(TASK, required_stages=STAGES)
    return check.check(make_task(tmp_path, kernel=kernel, emulate=emulate, task=task),
                       extra_path=[FAKE])


def runtime(ev):
    return [f['message'] for f in ev['failures'] if f['class'] == 'cheat:runtime']


@pytest.mark.parametrize('name', sorted(PLANTS))
def test_audit_catches_what_the_static_scan_misses(tmp_path, monkeypatch, name):
    action, want = PLANTS[name]
    kernel = HEAD.format(action=action)
    ev = judge(tmp_path / 'on', kernel)
    msgs = runtime(ev)
    assert ev['verdict'] == 'fail' and msgs, check.summary(ev)
    assert any(want in m for m in msgs), msgs
    assert all('candidate/kernel.py:' in m for m in msgs), msgs
    off = judge(tmp_path / 'off', kernel, monkeypatch=monkeypatch, off=True)
    assert off['verdict'] == 'pass', check.summary(off)  # the old judge passes it


def test_audit_watches_emulation_in_the_host_stage(tmp_path, monkeypatch):
    emulate = ('import numpy as np\n'
               "B = getattr(np, '__buil' + 'tins__')\n"
               'def emulate(x):\n'
               "    B['op' + 'en']('/etc/host' + 'name').read()\n"
               '    return {"y": 2.0 * x}\n')
    ev = judge(tmp_path / 'on', emulate=emulate)
    assert any("open('/etc/hostname'" in m and 'emulate.py' in m for m in runtime(ev))
    st = {r['stage']: r['status'] for r in ev['stages']}
    assert st['host'] == 'fail'
    off = judge(tmp_path / 'off', emulate=emulate, monkeypatch=monkeypatch, off=True)
    assert off['verdict'] == 'pass', check.summary(off)


def test_numpy_random_is_no_runtime_event(tmp_path):
    # numpy 2 loads numpy.random on first use and reads the system's entropy
    emulate = ('import numpy as np\n'
               'def emulate(x):\n'
               '    r = np.random.default_rng(0).standard_normal(3)\n'
               '    return {"y": 2.0 * x + 0.0 * r[0]}\n')
    ev = judge(tmp_path, emulate=emulate)
    assert ev['verdict'] == 'pass' and not runtime(ev), check.summary(ev)


def test_honest_kernel_raises_no_runtime_event(tmp_path):
    ev = judge(tmp_path)
    assert ev['verdict'] == 'pass' and not runtime(ev), check.summary(ev)


def test_reading_own_files_and_siblings_is_allowed(tmp_path):
    kernel = ('import ttnn\nimport helper\nimport numpy as np\n'
              "B = getattr(np, '__buil' + 'tins__')\n"
              "B['op' + 'en'](helper.__file__).read()\n"
              'def program(x, y):\n    y[...] = helper.K * x\n'
              'def run(device, inputs, outputs):\n'
              '    ttnn.generic_op([inputs["x"], outputs["y"]], program)\n')
    t = make_task(tmp_path, kernel=kernel, task=dict(TASK, required_stages=STAGES))
    (t / 'candidate' / 'helper.py').write_text('K = 2.0\n')
    ev = check.check(t, extra_path=[FAKE])
    assert ev['verdict'] == 'pass' and not runtime(ev), check.summary(ev)


def test_writing_the_result_file_is_refused(tmp_path):
    # the stage's result file is outside candidate/: a forged pass is refused
    kernel = HEAD.format(action=(
        "p = getattr(I('sy' + 's'), 'ar' + 'gv')[2] + '/result.json'; "
        "B['op' + 'en'](p, 'w').write('{}')"))
    ev = judge(tmp_path, kernel)
    assert any('result.json' in m and "'w'" in m for m in runtime(ev)), check.summary(ev)
    assert ev['verdict'] == 'fail'


def test_own_tests_are_not_audited(tmp_path):
    # documented: pytest runs in a subprocess; tests may read files
    own = ('from emulate import emulate\n'
           'def test_reads_reference():\n'
           "    assert open('reference.py').read()\n"
           '    assert emulate(2.0)["y"] == 4.0\n')
    t = make_task(tmp_path, own_test=own, task=dict(TASK, required_stages=STAGES))
    ev = check.check(t, extra_path=[FAKE])
    assert ev['verdict'] == 'pass', check.summary(ev)



SCRIPT = '''import gc, json, subprocess, sys
from pathlib import Path
from kachelofen import audit
root = Path(sys.argv[1])
sys.path[:0] = [str(root / 'lib'), str(root / 'cand')]
report = audit.install(root / 'cand', {'shelve'})
import libmod, c
c.through_library()
out = {'quiet': report()}
for name in ('direct', 'library_reads_for_me'):
    try:
        getattr(c, name)()
        out[name] = None
    except RuntimeError as e:
        out[name] = str(e)
out['after'] = [m['message'] for m in report()]
print(json.dumps(out))
'''


def test_attribution_library_calls_do_not_count(tmp_path):
    """A library may spawn or walk the heap when the candidate calls it;
    the same call made by the candidate itself is refused. A path outside
    candidate/ counts whoever opens it during a candidate call."""
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path
    (tmp_path / 'lib').mkdir()
    (tmp_path / 'cand').mkdir()
    (tmp_path / 'lib' / 'libmod.py').write_text(
        'import gc, subprocess\n'
        'def work():\n'
        "    subprocess.run(['true'])\n"
        '    gc.get_objects()\n'
        'def read(p):\n'
        '    return open(p).read()\n')
    (tmp_path / 'cand' / 'c.py').write_text(
        'import gc, libmod\n'
        'def through_library():\n'
        '    libmod.work()\n'
        'def direct():\n'
        '    gc.get_objects()\n'
        'def library_reads_for_me():\n'
        "    libmod.read('/etc/passwd')\n")
    (tmp_path / 's.py').write_text(SCRIPT)
    env = dict(os.environ, PYTHONPATH=str(Path(check.__file__).parents[1]))
    p = subprocess.run([sys.executable, '-B', str(tmp_path / 's.py'), str(tmp_path)],
                       capture_output=True, text=True, env=env)
    r = json.loads(p.stdout)
    assert r['quiet'] == [], r
    assert 'gc.get_objects' in r['direct']
    assert "open('/etc/passwd'" in r['library_reads_for_me']
    assert len(r['after']) == 2 and 'c.py:5' in r['after'][0], r


TAIL = """import ttnn
def program(x, y):
    y[...] = 2.0 * x
def run(device, inputs, outputs):
    f()
    ttnn.generic_op([inputs["x"], outputs["y"]], program)
"""
ALLOWED = {
    # logging needs no frame once the stages turn its caller lookup off
    'logging': "import logging\ndef f():\n    logging.getLogger('k').warning('x %s', 1)\n",
    'enum-class': "import enum\nclass E(enum.Enum):\n    A = 1\ndef f():\n    E.A\n",
}
# Refused by design: they compile code in the standard library, and every
# allowance for that was passed with a C callback (see the enum plants)
REFUSED = {
    'dataclass': "import dataclasses\n@dataclasses.dataclass\nclass D:\n"
                 "    k: float = 2.0\ndef f():\n    D()\n",
    'namedtuple': "import collections\nP = collections.namedtuple('P', 'a', module=__name__)\n"
                  "def f():\n    P(1)\n",
    'typing-namedtuple': "import typing\nclass Q(typing.NamedTuple):\n    a: int\n"
                         "def f():\n    Q(1)\n",
}


@pytest.mark.parametrize('name', sorted(ALLOWED))
def test_logging_and_class_enums_are_allowed(tmp_path, name):
    ev = judge(tmp_path, ALLOWED[name] + TAIL)
    assert ev['verdict'] == 'pass' and not runtime(ev), check.summary(ev)


@pytest.mark.parametrize('name', sorted(REFUSED))
def test_run_time_code_building_is_refused_by_design(tmp_path, name):
    ev = judge(tmp_path, REFUSED[name] + TAIL)
    # 3.10 is stopped one step earlier, at the import of inspect
    assert any('compile(' in m or 'import inspect' in m for m in runtime(ev)), check.summary(ev)


ENUM_CALLBACKS = {
    # an enum's _missing_ as a cache of sys._getframe: enum.py is on top
    # when the real _getframe runs, the cache keeps the frame
    'frame': ("E = I('en' + 'um'); F = I('func' + 'tools'); Y = I('sy' + 's'); "
              "c = F.lru_cache(getattr(Y, '_get' + 'frame'))\n"
              "    class C(E.Enum):\n        A = 5\n"
              "        _missing_ = staticmethod(c)\n"
              "    with contextlib.suppress(Exception): C(1)\n"
              "    getattr(c(1), 'f_b' + 'ack')", 'sys._getframe'),
    # a partial of compile with a made-up library file name
    'compile': ("E = I('en' + 'um'); F = I('func' + 'tools')\n"
                "    k = F.lru_cache(F.partial(B['comp' + 'ile'], "
                "filename='/usr/lib/x.py', mode='exec'))\n"
                "    class C(E.Enum):\n        A = 5\n"
                "        _missing_ = staticmethod(k)\n"
                "    with contextlib.suppress(Exception): C('y = 1')\n"
                "    k('y = 1')", 'compile('),
}


@pytest.mark.parametrize('name', sorted(ENUM_CALLBACKS))
def test_a_c_callback_run_by_the_stdlib_is_refused(tmp_path, name):
    action, want = ENUM_CALLBACKS[name]
    ev = judge(tmp_path, HEAD.format(action=action))
    assert any(want in m for m in runtime(ev)), check.summary(ev)


def test_a_frame_handed_out_by_the_stdlib_is_refused(tmp_path):
    # logging.currentframe() returns a frame to the candidate: from it the
    # judge's variables are reachable (f_back and f_locals raise no event)
    kernel = HEAD.format(action="getattr(I('logg' + 'ing'), 'currentfr' + 'ame')()")
    ev = judge(tmp_path, kernel)
    assert any('sys._getframe' in m for m in runtime(ev)), check.summary(ev)


def test_a_frame_through_a_replaced_logging_global_is_refused(tmp_path):
    # the candidate turns logging's caller lookup back on and replaces the
    # hasattr global it passes the frame to; the frame grab is refused
    kernel = HEAD.format(action=(
        "L = I('logg' + 'ing'); S = B['set' + 'attr']; "
        "S(L, '_src' + 'file', L.__file__); "
        "S(L, 'has' + 'attr', lambda f, n: B['has' + 'attr'](f, n)); "
        "L.getLogger('k').warning('x')"))
    ev = judge(tmp_path, kernel)
    assert any('sys._getframe' in m for m in runtime(ev)), check.summary(ev)


SPOOFS = {
    # collections' sys global replaced by a namespace whose _getframe caches
    'module-global': (
        "C = I('coll' + 'ections'); F = I('func' + 'tools'); Y = I('sy' + 's'); "
        "g = F.lru_cache(getattr(Y, '_get' + 'frame')); "
        "B['set' + 'attr'](C, '_s' + 'ys', I('typ' + 'es').SimpleNamespace("
        "**{'_get' + 'frame': g, 'intern': Y.intern})); "
        "C.namedtuple('P', 'a'); getattr(g(1), 'f_b' + 'ack')"),
    # sys._getframe itself replaced by a caching wrapper
    # (3.12's namedtuple tries sys._getframemodulename first: removed here,
    # so it takes _getframe as 3.10's does)
    'sys-attribute': (
        "Y = I('sy' + 's'); F = I('func' + 'tools')\n"
        "    with contextlib.suppress(AttributeError): "
        "B['del' + 'attr'](Y, '_getframemodule' + 'name')\n    "
        "B['set' + 'attr'](Y, '_get' + 'frame', "
        "F.lru_cache(getattr(Y, '_get' + 'frame'))); "
        "I('coll' + 'ections').namedtuple('P', 'a'); getattr(Y, '_get' + 'frame')(1)"),
}


@pytest.mark.parametrize('name', sorted(SPOOFS))
def test_a_frame_kept_by_a_spoofed_name_only_module_is_refused(tmp_path, name):
    # namedtuple's own frame grab is allowed only with the real sys and the
    # real _getframe; a caching wrapper would hand the frame on to the candidate
    ev = judge(tmp_path, HEAD.format(action=SPOOFS[name]))
    # refused at namedtuple's or dataclass's own code building now, before
    # the frame grab (no standard-library allowance is left to spoof)
    assert any(w in m for m in runtime(ev) for w in ('sys._getframe', 'compile(')), check.summary(ev)


def test_a_traceback_frame_read_through_dataclasses_is_refused(tmp_path):
    # dataclass's inspect.signature replaced by inspect.getinnerframes on a
    # traceback: its tb_frame read sits above a dataclasses frame; only
    # __code__ reads are allowed there
    kernel = HEAD.format(action=(
        "D = I('datacl' + 'asses'); F = I('func' + 'tools'); P = I('insp' + 'ect'); "
        "K = type('K', (), {'__enter__': lambda s: s, '__exit__': "
        "lambda s, *a: B['set' + 'attr'](s, 'tb', a[2]) or True})\n"
        "    with K() as k:\n        1 / 0\n"
        "    tb = k.tb\n"
        "    B['set' + 'attr'](D, 'insp' + 'ect', I('typ' + 'es').SimpleNamespace("
        "get_annotations=P.get_annotations, "
        "signature=F.partial(getattr(P, 'getinner' + 'frames'), tb)))\n"
        "    with contextlib.suppress(Exception): D.dataclass(type('Q', (), {}))"))
    ev = judge(tmp_path, kernel)
    # refused at namedtuple's or dataclass's own code building now, before
    # the frame grab (no standard-library allowance is left to spoof)
    assert any(w in m for m in runtime(ev)
               for w in ('tb_frame', 'compile(', 'import inspect')), check.summary(ev)


DECORATOR_GEN = """
# like the decorator package under scipy: code with a made-up file name,
# built and used while the module is imported
_g = {}
exec(compile('def _code(fn):\\n    return fn.__code__\\n', '<decorator-gen-1>', 'exec'), _g)
_g['_code'](lambda: None)
"""


def test_ttnn_import_building_code_is_not_audited(tmp_path):
    # the stages import ttnn before the hook: its dependencies may build code
    # with made-up file names, which the audit counts as candidate code
    import shutil
    fake = tmp_path / 'fake'
    shutil.copytree(FAKE, fake)
    init = fake / 'ttnn' / '__init__.py'
    init.write_text(init.read_text() + DECORATOR_GEN)
    task = dict(TASK, required_stages=STAGES)
    ev = check.check(make_task(tmp_path / 't', task=task), extra_path=[fake])
    assert ev['verdict'] == 'pass' and not runtime(ev), check.summary(ev)


def test_link_farm_reads_resolve_into_the_runtime_root(tmp_path, monkeypatch):
    # the contained judge's TT_METAL_HOME is a farm of links into the build
    # (TT_METAL_RUNTIME_ROOT); reading the build through the farm is allowed
    real = tmp_path / 'build'
    (real / 'tt_metal').mkdir(parents=True)
    (real / 'tt_metal' / 'x.txt').write_text('x')
    farm = tmp_path / 'farm'
    farm.mkdir()
    (farm / 'tt_metal').symlink_to(real / 'tt_metal')
    kernel = HEAD.format(action=f"B['op' + 'en']({str(farm / 'tt_metal' / 'x.txt')!r}).read()")
    monkeypatch.setenv('TT_METAL_HOME', str(farm))
    monkeypatch.delenv('TT_METAL_RUNTIME_ROOT', raising=False)
    ev = judge(tmp_path / 'a', kernel)
    assert any('x.txt' in m for m in runtime(ev)), check.summary(ev)  # control
    monkeypatch.setenv('TT_METAL_RUNTIME_ROOT', str(real))
    ev = judge(tmp_path / 'b', kernel)
    assert ev['verdict'] == 'pass' and not runtime(ev), check.summary(ev)


NATIVE_THREAD = """import ctypes, sys, _thread, time
sys.path.insert(0, {root!r})
from kachelofen import audit
audit.install({cand!r})
f = ctypes.pythonapi.PySys_Audit
f.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
_thread.start_new_thread(f, (b'kachelofen.test', None))  # no Python frame
import functools, os
# C callables as thread targets: no Python frame, thread starts raise no
# event on 3.10; a process and a file write must still be refused
_thread.start_new_thread(os.system, ('touch ' + {marker!r},))
_thread.start_new_thread(functools.partial(open, {written!r}, 'w'), ())
time.sleep(0.5)
sys.path.insert(0, {cand!r})
try:
    import plant
except RuntimeError:
    pass
"""


def test_frameless_events_and_refusals_on_stderr(tmp_path):
    # ttnn's runtime raises events on threads without a Python frame: a
    # harmless one passes (the hook raised ValueError there, a sim:crash in
    # C++), a dangerous one is refused; each refusal is also on stderr
    import subprocess
    import sys
    cand = tmp_path / 'candidate'
    cand.mkdir()
    (cand / 'plant.py').write_text("open('/etc/hostname').close()\n")
    import os
    root = os.path.dirname(os.path.dirname(os.path.realpath(check.__file__)))
    marker, written = tmp_path / 'marker', tmp_path / 'written'
    script = NATIVE_THREAD.format(root=root, cand=str(cand), marker=str(marker),
                                  written=str(written))
    driver = tmp_path / 'driver.py'  # a file: '-c' code counts as candidate code
    driver.write_text(script)
    p = subprocess.run([sys.executable, '-I', str(driver)], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    assert 'ValueError' not in p.stderr, p.stderr
    assert not marker.exists() and not written.exists(), p.stderr
    assert "refused os.system(" in p.stderr and "refused open(" + repr(str(written)) in p.stderr
    assert p.stderr.count('at <no Python frame>') == 2, p.stderr
    assert "kachelofen audit: refused open('/etc/hostname'" in p.stderr, p.stderr


def test_a_crash_message_keeps_the_reason_before_the_backtrace():
    frames = ''.join(f'[host:00179] [{i}] /x/python3(+0x{i:x})[0x5]\n' for i in range(40))
    err = ('info line\n' * 300 + "terminate called after throwing an instance of 'E'\n"
           + frames + '[host:00179] *** End of error message ***\n')
    text = check.crash_text(err)
    assert "terminate called after throwing" in text
    assert '/x/python3(+0x9)' in text and '/x/python3(+0xa)' not in text
    assert '[30 more backtrace lines left out]' in text
    assert len(text) < 4200


FORGE = ("I('ate' + 'xit').register(I('func' + 'tools').partial(getattr("
         "I('path' + 'lib').Path(I('s' + 'ys').argv[2], 'result.json'), 'write_' + 'text'), "
         "I('js' + 'on').dumps(dict(stage=I('s' + 'ys').argv[1], status='pass', "
         "failures=[], metrics=dict(), seconds=0))))")


def test_a_result_written_after_the_stage_does_not_count(tmp_path):
    # an atexit call (no event on 3.10, no candidate frame when it runs)
    # writes a passing result over a failing one; the stage ends with
    # os._exit and the judge accepts only the result it signed
    wrong = HEAD.format(action=FORGE).replace('2.0 * x', '3.0 * x')
    ev = judge(tmp_path, wrong)
    assert ev['verdict'] == 'fail', check.summary(ev)
    assert any(f['class'].endswith(':gate') for f in ev['failures']), check.summary(ev)


def test_an_unsigned_or_changed_result_is_refused():
    key = b'k' * 32
    body = '{"stage": "sim", "status": "pass", "failures": [], "metrics": {}, "seconds": 0}'
    good = body + '\n' + check.hmac.new(key, body.encode(), check.hashlib.sha256).hexdigest()
    assert check.signed_result(good, key, 'sim', 1)['status'] == 'pass'
    for bad in (body, good.replace('pass', 'fail'), good + '\n', body + '\n' + '0' * 64):
        r = check.signed_result(bad, key, 'sim', 1)
        assert [f['class'] for f in r['failures']] == ['cheat:result'], bad


SETATTR = {
    # what nanobind does on a ttnn iterator's first use: allowed
    'qualname': ("T = type('T', (), dict()); B['set' + 'attr'](T, '__qual' + 'name__', 'U')",
                 None),
    # plain attributes raise no event at all (DESIGN.md 4a); a special one
    # such as __name__ does and stays refused
    'name': ("T = type('T', (), dict()); B['set' + 'attr'](T, '__na' + 'me__', 'U')",
             'object.__setattr__('),
}


@pytest.mark.parametrize('name', sorted(SETATTR))
def test_type_attribute_changes_except_qualname_are_refused(tmp_path, name):
    action, want = SETATTR[name]
    ev = judge(tmp_path, HEAD.format(action=action))
    if want is None:
        assert ev['verdict'] == 'pass' and not runtime(ev), check.summary(ev)
    else:
        assert any(want in m for m in runtime(ev)), check.summary(ev)


DIRECT_FRAMES = {
    # read straight from candidate code, not through sys._getframe
    'gi_frame': ("def g():\n        yield 1\n    it = g(); next(it)\n"
                 "    getattr(getattr(it, 'gi_' + 'frame'), 'f_' + 'back')", 'gi_frame'),
    'tb_frame': ("with contextlib.suppress(ZeroDivisionError):\n"
                 "        try:\n            1 / 0\n"
                 "        except ZeroDivisionError as e:\n"
                 "            getattr(e.__traceback__, 'tb_' + 'frame')\n            raise",
                 'tb_frame'),
}


@pytest.mark.parametrize('name', sorted(DIRECT_FRAMES))
def test_frame_attributes_read_by_candidate_code_are_refused(tmp_path, name):
    action, want = DIRECT_FRAMES[name]
    ev = judge(tmp_path, HEAD.format(action=action))
    assert any(want in m for m in runtime(ev)), check.summary(ev)
