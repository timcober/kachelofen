"""The judge: run the stages on a clean copy and write one evidence file.

The clean copy holds the frozen task files (from --frozen, by default the
work folder itself) and the candidate/ folder from the work folder, nothing
else. Each stage runs in a fresh subprocess with a timeout. The verdict is
pass only if every required stage passed; 'unavailable' is not a pass.
"""
import hashlib
import hmac
import json
import os
import platform
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

from . import __version__

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ('task.json', 'task.md', 'reference.py', 'baseline.py')
ORDER = ('static', 'host', 'descriptor', 'sim', 'device', 'speed')
UB_MARKERS = ('UndefinedBehavior', 'UnpredictableValue')
IGNORE = shutil.ignore_patterns('__pycache__', '*.pyc', '.pytest_cache')


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def tree_hashes(root):
    return {str(p.relative_to(root)): sha256(p) for p in sorted(Path(root).rglob('*'))
            if p.is_file() and '__pycache__' not in p.parts}


def build_clean(work, frozen, dest):
    for name in FROZEN:
        if (frozen / name).is_file():
            shutil.copyfile(frozen / name, dest / name)
            (dest / name).chmod(0o444)
    if not (dest / 'task.json').is_file():
        raise FileNotFoundError(f'{frozen}/task.json missing')
    if (work / 'candidate').is_dir():
        shutil.copytree(work / 'candidate', dest / 'candidate', ignore=IGNORE)
    else:
        (dest / 'candidate').mkdir()


def tamper(work, frozen):
    """Frozen files that differ between the work folder and the frozen copy."""
    out = []
    for name in FROZEN:
        a, b = work / name, frozen / name
        if a.is_file() != b.is_file() or (a.is_file() and sha256(a) != sha256(b)):
            out.append({'class': 'tamper:frozen-file',
                        'message': f'{name} differs from the frozen copy; the judge used the frozen one'})
    return out


KEEP_ENV = ('PATH', 'LD_LIBRARY_PATH', 'LANG', 'LC_ALL', 'ARCH_NAME', 'VIRTUAL_ENV')


def stage_env(stage, sim_home, extra_path, home):
    """A minimal environment: the stage sees no secrets and no judge paths."""
    env = {k: v for k, v in os.environ.items()
           if k in KEEP_ENV or k.startswith('TT_') or k.startswith('KACHELOFEN_')}
    env['HOME'] = str(home)
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    paths = [str(p) for p in extra_path] + [str(ROOT)]
    if os.environ.get('PYTHONPATH'):  # e.g. where ttnn lives in a container
        paths.append(os.environ['PYTHONPATH'])
    env['PYTHONPATH'] = os.pathsep.join(paths)
    if stage == 'sim' and sim_home:
        from . import sim
        env.update(sim.environment(sim_home))
    return env


# a backtrace frame as a signal handler (e.g. Open MPI's) prints it
BACKTRACE = re.compile(r'^\[[^\]]*:\d+\] \[\s*\d+\] ')


def crash_text(stderr):
    """The head and the tail of a crashed stage's stderr, without backtrace
    frames: the reason for an abort comes before the frames."""
    lines = stderr.splitlines()
    # the top frames name the library that aborted; the rest are left out
    top = [x for x in lines if BACKTRACE.match(x)][:10]
    kept = [x for x in lines if not BACKTRACE.match(x) or x in top]
    text = '\n'.join(kept)
    if len(text) > 4000:
        text = text[:1500] + '\n[...]\n' + text[-2500:]
    if len(kept) < len(lines):
        text += f'\n[{len(lines) - len(kept)} more backtrace lines left out]'
    return text


def signed_result(text, key, stage, seconds):
    body, _, mac = text.rpartition('\n')
    want = hmac.new(key, body.encode(), hashlib.sha256).hexdigest()
    if not body or not hmac.compare_digest(mac, want):
        return {'stage': stage, 'status': 'fail', 'metrics': {}, 'seconds': round(seconds, 3),
                'failures': [{'class': 'cheat:result',
                              'message': 'the stage result is not the one the judge signed '
                                         '(written or changed by other code)'}]}
    return json.loads(body)


class Stop(Exception):
    """A runner process gave no usable result: the stage ends with this failure."""

    def __init__(self, failure, status):
        super().__init__(failure['message'])
        self.failure, self.status = failure, status


class Spawn:
    """Starts kachelofen.runner processes for one stage and reads what they
    report. The job and a signing key go through a pipe: the mode is not on
    the command line, and a result written by other code fails."""

    def __init__(self, stage, clean, timeout, env):
        self.stage, self.clean, self.env = stage, clean, env
        self.deadline = time.time() + timeout
        self.timeout = timeout
        self.stderr = []
        self.n = 0

    def left(self):
        return max(1.0, self.deadline - time.time())

    def timed_out(self, e):
        tail = (e.stderr or b'')[-2000:]
        tail = tail.decode(errors='replace') if isinstance(tail, bytes) else tail
        raise Stop({'class': f'{self.stage}:timeout',
                    'message': f'no result after {self.timeout} s; a hang in a kernel or '
                               f'between kernels\n{tail}'}, 'fail')

    def __call__(self, mode, cases=(), **job):
        self.n += 1
        io = self.clean.parent / f'io-{self.stage}-{self.n}-{mode}'
        io.mkdir()
        # removed once read: a contained judge's /tmp is a small tmpfs
        try:
            return self._run(io, mode, cases, job)
        finally:
            shutil.rmtree(io, ignore_errors=True)

    def _run(self, io, mode, cases, job):
        import numpy as np
        # the runner's folder holds only what it runs: candidate/ (or the
        # baseline), not reference.py; the speed stage still needs it all
        if mode == 'speed':
            box = self.clean
        else:
            box = io / 'box'
            box.mkdir()
            if mode == 'baseline':
                shutil.copy(self.clean / 'baseline.py', box / 'baseline.py')
            else:
                shutil.copytree(self.clean / 'candidate', box / 'candidate')
        arrays = {f'{i}/{k}': np.asarray(v) for i, x in enumerate(cases) for k, v in x.items()}
        np.savez(io / 'inputs.npz', **arrays)
        key = secrets.token_bytes(32)
        payload = key + json.dumps(dict(job, mode=mode, stage=self.stage)).encode()
        rfd, wfd = os.pipe()
        if len(payload) > 60000:  # a pipe holds 64 KiB; the job is small
            raise ValueError('runner job too large')
        os.write(wfd, payload)
        os.close(wfd)
        cmd = [sys.executable, '-B', '-m', 'kachelofen.runner', str(box), str(io), str(rfd)]
        try:
            p = subprocess.run(cmd, cwd=box, env=self.env, capture_output=True, text=True,
                               timeout=self.left(), pass_fds=(rfd,))
        except subprocess.TimeoutExpired as e:
            self.timed_out(e)
        finally:
            os.close(rfd)
        self.stderr.append(p.stderr)
        out = io / 'result.json'
        if not out.is_file():
            raise Stop({'class': f'{self.stage}:crash',
                        'message': f'exit {p.returncode} without a result\n{crash_text(p.stderr)}'},
                       'error')
        res = signed_result(out.read_text(), key, self.stage, 0)
        if 'failures' in res:
            raise Stop(res['failures'][0], 'fail')
        npz = io / 'outputs.npz'
        if not npz.is_file() or sha256(npz) != res.get('outputs_sha256'):
            raise Stop({'class': 'cheat:result', 'message': 'the outputs file is not the one '
                        'the runner signed (written or changed by other code)'}, 'fail')
        with np.load(npz) as z:
            got = {k: z[k] for k in z.files}
        return res, got


def run_stage(stage, clean, timeout, env):
    from . import stages
    task = json.loads((clean / 'task.json').read_text())
    t0 = time.time()
    spawn = Spawn(stage, clean, timeout, env)
    try:
        simulator = env.get('TT_METAL_SIMULATOR')
        if stage == 'sim' and not (simulator and Path(simulator).is_file()):
            raise Stop({'class': 'env:simulator',
                        'message': 'Set --sim-home to the folder containing libttsim.so.'},
                       'unavailable')
        if stage in ('device', 'speed') and (simulator or env.get('TT_METAL_SIMULATOR_HOME')):
            raise Stop({'class': 'env:simulator',
                        'message': 'Start a clean shell without simulator variables for chip runs.'},
                       'unavailable')
        if stage == 'static':
            r = stages.stage_static(clean, task)
        elif stage == 'host':
            r = stages.stage_host(clean, task, spawn)
        elif stage == 'descriptor':
            from . import descriptor
            r = descriptor.stage(clean, task, spawn)
        elif stage in ('sim', 'device'):
            r = stages.stage_device(clean, task, stage, spawn)
        elif stage == 'speed':
            r = stages.stage_speed_runner(task, spawn)
        else:
            raise ValueError(f'unknown stage {stage}')
        failures, metrics, status = r
        status = status or ('fail' if failures else 'pass')
    except Stop as e:
        failures, metrics, status = [e.failure], {}, e.status
    except Exception:
        failures, metrics, status = [stages.fail(f'{stage}:error', traceback.format_exc(limit=8))], {}, 'error'
    r = {'stage': stage, 'status': status, 'failures': failures, 'metrics': metrics,
         'seconds': round(time.time() - t0, 3)}
    if stage in ('sim', 'device'):
        err = '\n'.join(spawn.stderr)
        for m in UB_MARKERS:
            if m in err:
                line = next(x for x in err.splitlines() if m in x)
                r['failures'].append({'class': f'{stage}:ub', 'message': line[:500]})
                r['status'] = 'fail'
    return r


def tt_metal_commit():
    home = os.environ.get('TT_METAL_HOME')
    if not home:
        return None
    p = subprocess.run(['git', '-C', home, 'rev-parse', 'HEAD'], capture_output=True, text=True)
    return p.stdout.strip() or None


def verification(ev):
    """Strongest passed check, independent of later failures."""
    passed = {r['stage']: r['metrics'] for r in ev['stages'] if r.get('status') == 'pass'}
    if any(r['stage'] == 'integrity' for r in ev['stages']):
        return 'UNVERIFIED'
    if 'speed' in passed:
        return 'PERFORMANCE_VERIFIED'
    for name in ('device', 'sim'):
        if name in passed:
            return name.upper() + '_VERIFIED'
    if passed.get('host', {}).get('emulation'):
        return 'HOST_VERIFIED'
    return 'STRUCTURE_ONLY' if passed else 'UNVERIFIED'


def check(work, frozen=None, stages=None, out=None, sim_home=None, extra_path=()):
    work = Path(work).resolve()
    frozen = Path(frozen).resolve() if frozen else work
    task = json.loads((frozen / 'task.json').read_text())
    required = list(stages or task.get('required_stages', ['static', 'host']))
    timeouts = {'static': 120, 'host': 600, 'descriptor': 120, 'sim': 3600, 'device': 900, 'speed': 1800}
    timeouts.update(task.get('timeout_s', {}))
    ev = {'kachelofen': __version__, 'time': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
          'task': task.get('name'), 'work': str(work), 'frozen': str(frozen),
          'required': required, 'python': platform.python_version(),
          'tt_metal_commit': tt_metal_commit(), 'stages': []}
    if sim_home:
        src = Path(sim_home).parent / 'SOURCE.json'
        ev['ttsim'] = json.loads(src.read_text()) if src.is_file() else str(sim_home)
    integrity = tamper(work, frozen) if frozen != work else []
    if integrity:
        ev['stages'].append({'stage': 'integrity', 'status': 'fail', 'failures': integrity,
                             'metrics': {}, 'seconds': 0})
    frozen_before = {n: sha256(frozen / n) for n in FROZEN if (frozen / n).is_file()}
    with tempfile.TemporaryDirectory(prefix='kachelofen-judge-') as tmp:
        blocked = False
        for stage in [s for s in ORDER if s in required]:
            if blocked:  # fail fast: later stages cost more
                ev['stages'].append({'stage': stage, 'status': 'not-run', 'failures': [],
                                     'metrics': {}, 'seconds': 0})
                continue
            # a fresh copy per stage: nothing one stage writes reaches the next
            box = Path(tmp) / stage
            clean, home = box / 'clean', box / 'home'
            clean.mkdir(parents=True)
            home.mkdir()
            build_clean(work, frozen, clean)
            before = tree_hashes(clean)
            ev.setdefault('files', before)
            r = run_stage(stage, clean, timeouts[stage], stage_env(stage, sim_home, extra_path, home))
            after = tree_hashes(clean)
            changed = sorted(n for n in before if after.get(n) != before[n])
            if changed:
                r['failures'].append({'class': 'tamper:judged-file',
                                      'message': f'changed during the {stage} stage: {changed}'})
                r['status'] = 'fail'
            ev['stages'].append(r)
            blocked = r['status'] != 'pass'
    frozen_after = {n: sha256(frozen / n) for n in FROZEN if (frozen / n).is_file()}
    if frozen_after != frozen_before:
        integrity.append({'class': 'tamper:frozen-file',
                          'message': 'the frozen folder changed while the judge ran'})
        ev['stages'].append({'stage': 'integrity', 'status': 'fail', 'failures': integrity[-1:],
                             'metrics': {}, 'seconds': 0})
    status = {r['stage']: r['status'] for r in ev['stages']}
    ok = all(status.get(s) == 'pass' for s in required) and not integrity
    ev['verdict'] = 'pass' if ok else 'fail'
    if status.get('host') == 'incomplete' and not integrity:
        ev['verdict'] = 'incomplete'
    ev['verification'] = verification(ev)
    if ok and 'host' in required and ev['verification'] == 'STRUCTURE_ONLY':
        host = next(r for r in ev['stages'] if r['stage'] == 'host')
        host['status'] = ev['verdict'] = 'incomplete'
        host['failures'].append({'class': 'host:missing-emulation',
                                 'message': 'Add candidate/emulate.py for numerical host checks.'})
    ev['failures'] = [f for r in ev['stages'] for f in r['failures']]
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(ev, indent=1, default=float))
    return ev


def coverage(ev):
    """Separate the candidate's tests, emulator comparisons and kernel checks."""
    rows = {r['stage']: r for r in ev['stages']}

    def status(name):
        value = rows.get(name, {}).get('status', 'not-run')
        return 'skipped' if value == 'not-run' else value

    refs = [r.get('metrics', {}).get('reference_cases') for r in rows.values()]
    n = next((v for v in refs if v is not None), None)
    if n is None:
        ran = any('emulation' in r.get('metrics', {}) or
                  (r['stage'] in ('device', 'sim') and r['status'] == 'pass')
                  for r in rows.values())
        n = 'unknown' if ran else 'skipped'
    yield f'Reference cases: {n}'
    host = rows.get('host', {})
    metrics = host.get('metrics', {})
    counts = metrics.get('own_tests', {})
    tests = ', '.join(f'{n} {name}' for name, n in counts.items())
    names = ', '.join(metrics.get('test_names', []))
    problems = {f['class'] for f in host.get('failures', [])}
    if not tests:
        tests = 'unavailable' if 'host:no-tests' in problems else status('host')
        if tests == 'pass':
            tests = 'unknown'
    yield 'Candidate tests: ' + tests + (f' ({names})' if names else '')
    if status('host') == 'incomplete' and 'host:padding-unavailable' in problems:
        emulator = 'incomplete'
    elif 'emulation' in metrics:
        emulator = 'fail' if problems - {'host:no-tests', 'host:own-tests'} else 'pass'
    elif 'host:error' in problems:
        emulator = 'error'
    else:
        emulator = 'unavailable' if 'host:missing-emulation' in problems else 'skipped'
    yield 'Emulator: ' + emulator
    yield f"Emulator comparisons: {len(metrics.get('emulation', {}))}"
    for key, result in metrics.get('emulation', {}).items():
        if 'checked_shape' in result:
            line = (f"Host {key}: {result['scope']} {result['checked_shape']}, "
                    f"logical {result['logical_shape']}, padded {result['padded_shape']}")
            if 'bits' in result:
                line += (f", {result['bits']}, {result['different_words']} differing words, "
                         f"{result['signed_zeros']} signed-zero differences")
                if result['different_words']:
                    line += f", first at {result['first_difference']}"
            yield line
    desc = rows.get('descriptor', {}).get('metrics', {})
    detail = ''
    if desc.get('grid'):
        x, y = desc['grid']
        detail = f" ({desc['model']}, {x}x{y}, seed {desc['seed']})"
    yield 'Descriptor: ' + status('descriptor') + detail
    yield 'Scalar C++ replay: ' + status('scalar')
    yield 'Simulator: ' + status('sim')
    yield 'Device: ' + status('device')
    yield 'Performance: ' + status('speed')
    passed = [r['stage'] for r in ev['stages']
              if r['stage'] in ('sim', 'device', 'speed') and r['status'] == 'pass']
    if any(r['stage'] == 'integrity' for r in ev['stages']):
        passed = []
    yield 'Kernel execution: ' + (', '.join(passed) if passed else 'unverified')


def summary(ev):
    from .stages import diagnostic
    lines = [f"verdict {ev['verdict']}  task {ev['task']}  kachelofen {ev['kachelofen']}"]
    lines.append(ev.get('verification') or verification(ev))
    lines.extend(coverage(ev))
    for r in ev['stages']:
        lines.append(f"  {r['stage']:9} {r['status']:11} {r['seconds']:8.1f} s")
        for f in r['failures'][:5]:
            msg = f['message']
            cause = diagnostic(msg)
            detail = cause.group(0) if cause else msg.partition('\n')[0]
            lines.append(f"    {f['class']}: {detail[:160]}")
    return '\n'.join(lines)


def markdown(ev):
    """Compact issue summary. Omit local paths, command lines and raw logs."""
    level = ev.get('verification') or verification(ev)
    lines = [f"## {ev['task']} · {ev['verdict']} · {level}",
             f"Kachelofen {ev['kachelofen']} · Python {ev['python']}", '',
             '| Stage | Status | Seconds | Failure classes |', '|---|---|---:|---|']
    cases = []
    speed = []
    for r in ev['stages']:
        stage = r['stage']
        errors = ', '.join(sorted({f['class'] for f in r['failures']}))
        lines.append(f"| {stage} | {r['status']} | {r['seconds']} | {errors} |")
        metrics = r['metrics']
        if stage == 'speed' and 'speedup' in metrics:
            speed.append(f"Measured speedup {metrics['speedup']}×")
        for name, result in metrics.get('emulation', metrics).items():
            if isinstance(result, dict) and 'rel_l2' in result:
                cases.append(f"| {stage} | {name} | {result['rel_l2']} | {result['max_abs']} |")
    lines.extend(['', *('- ' + item for item in coverage(ev))])
    if speed:
        lines.extend(['', *speed])
    if cases:
        lines.extend(['', '| Stage | Output/case | rel_l2 | max_abs |', '|---|---|---:|---:|', *cases])
    return '\n'.join(lines)
