"""Judge stages, decided in the judge's process (kachelofen.check).

Candidate code never runs here. The host, sim and device stages start
kachelofen.runner processes that run the emulation or the kernel and report
raw outputs; this module computes the inputs and the reference from the
frozen files and decides every gate, the sentinel, determinism and the
no-kernel replay itself (DESIGN.md section 3a). The speed stage still runs
whole in a runner, verdict included. The runner imports Dev, load and
audit from here.
"""
import hashlib
import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COMPARE = ROOT / 'skill' / 'tt-kernel-builder' / 'scripts' / 'compare.py'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


COMPILER_ERROR = re.compile(r'^.*?:\d+(?::\d+)?:\s*(?:fatal )?error:.*$', re.I | re.M)
EXCEPTION = re.compile(r'^(?:[\w.]+(?:Error|Exception)|Exception|KeyboardInterrupt):.*$', re.M)
FIRST_ERROR = re.compile(r'^.*\berror\b.*$', re.I | re.M)


def diagnostic(msg):
    """Prefer a compiler location or the final Python exception over build flags."""
    compiler = COMPILER_ERROR.search(msg)
    if compiler:
        return compiler
    exceptions = list(EXCEPTION.finditer(msg))
    return exceptions[-1] if exceptions else FIRST_ERROR.search(msg)


def cut(msg, limit=2000):
    """The message cut to `limit` characters. If the cut drops the first
    line naming an error (a compiler's `file:line: error: ...`), that line
    is kept at the end of the cut text."""
    msg = str(msg)
    if len(msg) <= limit:
        return msg
    m = diagnostic(msg)
    if m is None or m.end() <= limit:
        return msg[:limit]
    line = m.group(0)[:limit // 2]
    tail = '\n... first error line:\n' + line
    return msg[:max(0, limit - len(tail))] + tail[:limit]


def fail(cls, msg):
    return {'class': cls, 'message': cut(msg)}


# Input variants (after KernelBench-Verified): the first seed's inputs again,
# every input multiplied by one factor. Factors are powers of two (or their
# negatives), so BF16 and FP32 inputs stay exact. A kernel that is right only
# for positive inputs, or only in the seeds' range, fails here. task.json
# may set "input_variants" ([] turns them off).
DEFAULT_VARIANTS = (-1.0, 4.0, 2.0 ** -7)


def variant_factors(task):
    fs = [float(f) for f in task.get('input_variants', DEFAULT_VARIANTS)]
    for f in fs:
        if f == 0 or abs(f) != 2.0 ** round(np.log2(abs(f))):
            raise ValueError(f'input variant {f}: not ±2^k, inputs would not stay exact')
    return fs


def host_inputs(task):
    """Names of the inputs that stay on the host ("host": true), such as token ids."""
    return [k for k, v in task.get('inputs', {}).items() if v.get('host')]


def inplace_outputs(task):
    """{output: the input whose data it starts with} ("inplace": input)."""
    return {k: v['inplace'] for k, v in task['outputs'].items() if v.get('inplace')}


def run_kernel(run, dev, inputs, outputs, starts, host, upload):
    """kernel.run as the task declares it: without the inputs that in-place
    outputs start from, and with `upload` only if there are host inputs."""
    inputs = {k: v for k, v in inputs.items() if k not in starts}
    return run(dev.device, inputs, outputs, *([upload] if host else []))


def cases(ref, task):
    """[(label, inputs)]: each seed, then each variant of the first seed.
    Host inputs are not multiplied: they are ids, not values."""
    host = host_inputs(task)
    seeds = list(task['seeds'])
    out = [(f'seed {s}', ref.make_inputs(s)) for s in seeds]
    base = ref.make_inputs(seeds[0])
    for f in variant_factors(task):
        out.append((f'seed {seeds[0]}, inputs x{f:g}',
                    {k: v if k in host else np.asarray(v) * f for k, v in base.items()}))
    return out


def case_key(label):
    """Metric key suffix: 'seed 0' -> '0', 'seed 0, inputs x-1' -> '0x-1'."""
    return label.replace('seed ', '').replace(', inputs ', '')


def gate_failures(compare, rep, gate, cls):
    items = compare.check(rep, max_abs=gate.get('max_abs'), max_rel_l2=gate.get('max_rel_l2'),
                          max_abs_bias=gate.get('max_abs_bias'),
                          max_scale_bias=gate.get('max_scale_bias'))
    out = []
    for it in items:
        kind = 'sentinel' if 'sentinel' in it else 'gate'
        out.append(fail(f'{cls}:{kind}', it))
    return out


def differing(a, b):
    """Elements whose bits differ, compared as float32 (exact for BF16 and
    FP32): +0 and -0 differ, equal NaNs do not."""
    bits = [np.ascontiguousarray(x, np.float32).view(np.uint32) for x in (a, b)]
    if bits[0].shape != bits[1].shape:
        return int(max(bits[0].size, bits[1].size))
    return int((bits[0] != bits[1]).sum())


def equal_failures(kind, gate, name, label, got, base, metrics):
    """gate.equal_baseline: the candidate must give the stock op's bits."""
    if not gate.get('equal_baseline'):
        return []
    n = differing(got, base)
    metrics['bits_differ_from_baseline'] = n
    return [fail(f'{kind}:bits', f'{n} of {np.size(base)} elements differ from the '
                 f'baseline ({name}, {label})')] if n else []


def bit_failures(kind, gate, ref, task, name, label, inputs, got, base, metrics):
    """equal_failures, with the elements that reference.keep(**inputs)[name]
    marks in an in-place output: they must keep the bits they started with.
    The baseline must agree there in value (a stock add of +0 turns -0 into
    +0; that is the only difference allowed)."""
    start, keep = inplace_outputs(task).get(name), getattr(ref, 'keep', None)
    if not gate.get('equal_baseline') or start is None or keep is None:
        return equal_failures(kind, gate, name, label, got, base, metrics)
    mask, old = np.asarray(keep(**inputs)[name], bool), np.asarray(inputs[start], np.float32)
    base = np.asarray(base, np.float32)
    if not np.array_equal(base[mask], old[mask]):
        return [fail('env:task', f'the baseline changes elements that keep() names ({name}, {label})')]
    out = equal_failures(kind, gate, name, label, got, np.where(mask, old, base), metrics)
    touched = differing(np.asarray(got, np.float32)[mask], old[mask])
    if out:
        out[0]['message'] += f'; {touched} of them in tiles that the kernel must not write'
    return out


# --- static -----------------------------------------------------------------

def stage_static(clean, task):
    failures, metrics = [], {}
    for f in sorted((clean / 'candidate').rglob('*.py')):
        try:
            compile(f.read_text(), str(f.relative_to(clean)), 'exec')
        except SyntaxError as e:
            failures.append(fail('static:syntax', f'{e.filename}:{e.lineno}: {e.msg}'))
    if not (clean / 'candidate' / 'kernel.py').is_file():
        failures.append(fail('static:missing', 'candidate/kernel.py not found'))
    try:
        from kachelofen import anticheat
    except ImportError:
        metrics['anticheat'] = 'not installed'
        return failures, metrics, 'unavailable' if not failures else 'fail'
    failures += anticheat.static_scan(clean / 'candidate', task.get('allowed_ttnn', []))
    return failures, metrics, None


# --- host -------------------------------------------------------------------

def stage_host(clean, task, spawn):
    failures, metrics = [], {}
    tests = clean / 'candidate' / 'tests'
    if not any(tests.glob('test_*.py')):
        failures.append(fail('host:no-tests', 'candidate/tests has no test_*.py'))
    else:
        try:
            p = subprocess.run([sys.executable, '-B', '-m', 'pytest', '-v', '--no-header', '--tb=short', '-rs',
                                '-p', 'no:cacheprovider', str(tests)],
                               cwd=clean, env=spawn.env, capture_output=True, text=True,
                               timeout=spawn.left())
        except subprocess.TimeoutExpired as e:
            spawn.timed_out(e)
        tail = p.stdout.strip().splitlines()[-1:] or ['']
        counts = {k: int(n) for n, k in re.findall(r'(\d+) (passed|failed|skipped|error|xfailed|xpassed)', tail[0])}
        metrics['own_tests'] = counts
        # Only expose test function names, never file paths or parameter values.
        metrics['test_names'] = sorted(set(re.findall(
            r'^.*?\.py::(?:\w+::)*(test\w*)\b.*? (?:PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)\b', p.stdout, re.M)))
        if p.returncode != 0 or counts.get('passed', 0) == 0:
            failures.append(fail('host:own-tests',
                                 f'exit {p.returncode}: ' + '\n'.join(p.stdout.splitlines()[-15:])))
    emu = clean / 'candidate' / 'emulate.py'
    if emu.is_file():
        compare = load(COMPARE, 'compare')
        ref = load(clean / 'reference.py', 'reference')
        runs = [(label, x, ref.reference(**x)) for label, x in cases(ref, task)]
        metrics['reference_cases'] = len(runs)
        res, got = spawn('emulate', [x for _, x, _ in runs], outputs=list(task['outputs']))
        failures += res.get('audit', [])
        if 'error' in res:
            failures.append(fail('host:error', res['error'][1]))
            return failures, metrics, 'fail' if res.get('audit') else 'error'
        forged = incomplete(res, len(runs))
        if forged:
            return failures + forged, metrics, None
        metrics['emulation'] = {}
        for i, (label, inputs, want) in enumerate(runs):
            for name in task['outputs']:
                actual, expected = got[f'{i}/{name}'], want[name]
                detail = {}
                output = task['outputs'][name]
                if 'host_compare' in output:
                    from . import host_compare
                    try:
                        actual, expected = host_compare.prepare(output, actual, expected, detail)
                    except host_compare.MissingPadding as exc:
                        failures.append(fail('host:padding-unavailable', f'{name}, {label}: {exc}'))
                        continue
                    except ValueError as exc:
                        failures.append(fail('host:contract', f'{name}, {label}: {exc}'))
                        continue
                    if detail.get('different_words'):
                        failures.append(fail('host:bits', f"{name}, {label}: {detail['different_words']} "
                                             f"words differ, first at {detail['first_difference']}"))
                try:
                    rep = compare.report(actual, expected)
                except compare.ShapeMismatch as exc:
                    failures.append(fail('host:shape', f'{name}, {label}: {exc}'))
                    continue
                detail.update(rel_l2=rep['rel_l2'], max_abs=rep['max_abs'])
                metrics['emulation'][f'{name}/{case_key(label)}'] = detail
                for f in gate_failures(compare, rep, task['gate'], 'host'):
                    f['message'] += f' (emulation, {name}, {label})'
                    failures.append(f)
    elif any('host_compare' in output for output in task['outputs'].values()):
        failures.append(fail('host:missing-emulation', 'host_compare requires candidate/emulate.py'))
    if failures and all(f['class'] in ('host:padding-unavailable', 'host:missing-emulation')
                        for f in failures):
        return failures, metrics, 'incomplete'
    return failures, metrics, None


# --- device-type stages: sim and device -------------------------------------

def _bf16(a):
    b = np.ascontiguousarray(a, np.float32).view(np.uint32).astype(np.uint64)
    b = ((b + 0x7FFF + ((b >> 16) & 1)) >> 16 << 16).astype(np.uint32)
    return b.view(np.float32).astype(np.float64)


EXACT = {'bfloat16': _bf16, 'float32': lambda a: np.asarray(a, np.float32).astype(np.float64)}


class Dev:
    """Moves numpy arrays to and from ttnn tensors (real or fake ttnn)."""

    def __init__(self, ttnn):
        self.ttnn = ttnn
        self.fake = getattr(ttnn, '__fake__', False)
        self.device = ttnn.open_device(device_id=0)

    def put(self, a, dtype, exact=True):
        if dtype not in EXACT:
            raise ValueError(f'dtype {dtype}: the judge supports {sorted(EXACT)}')
        if exact and not np.array_equal(EXACT[dtype](a), np.asarray(a, np.float64), equal_nan=True):
            # the reference sees the unrounded values; the device would not
            raise ValueError(f'inputs are not exact in {dtype}: round them in make_inputs')
        t = self.ttnn
        if not self.fake:
            import torch
            a = torch.from_numpy(np.ascontiguousarray(a, np.float32))
        return t.from_torch(a, dtype=getattr(t, dtype), layout=t.TILE_LAYOUT, device=self.device)

    def upload(self):
        """upload(array) -> a uint32 ROW_MAJOR tensor (1, 1, rows, words) in DRAM,
        for what a kernel computes on the host from its host inputs, e.g. a
        schedule. Take it outside anticheat.instrument: it is not counted."""
        t, from_torch = self.ttnn, self.ttnn.from_torch

        def put(a):
            a = np.ascontiguousarray(a, np.uint32)
            if a.ndim != 2:
                raise ValueError(f'upload takes (rows, words), not {a.shape}')
            a = a.reshape(1, 1, *a.shape)
            if not self.fake:
                import torch
                a = torch.from_numpy(a.copy())
            return from_torch(a, dtype=t.uint32, layout=t.ROW_MAJOR_LAYOUT, device=self.device)
        return put

    def get(self, x):
        a = self.ttnn.to_torch(x)
        if not self.fake:
            a = a.float().numpy()
        return np.asarray(a, np.float64)

    def sync(self):
        self.ttnn.synchronize_device(self.device)

    def close(self):
        self.ttnn.close_device(self.device)


ERRORS = {'import': 'import', 'run': 'run', 'error': 'error'}


def incomplete(res, want):
    """A report without an error must cover every run: a forged one (candidate
    code can rewrite what its runner reports) must not skip a check."""
    if 'error' in res:
        return []
    done, counts = res.get('done'), res.get('counts')
    if done != want or (counts is not None and len(counts) != want):
        return [fail('cheat:result', f'the runner reported {done} of {want} runs '
                     'without an error')]
    return []


def sentinel_failures(res, got, task, n):
    """The sentinel as stored must be the task's, rounded to its dtype."""
    s = float(task.get('sentinel', 3.0e38))
    for k in got:
        if k.endswith('/sentinel') and int(k.split('/')[0]) < n:
            v = float(got[k][0])
            if not abs(v - s) <= 0.01 * abs(s):
                return [fail('cheat:result', f'sentinel reported as {v:g}, not {s:g}')]
    return []


def runner_failure(kind, res):
    """The runner's error as a failure, and the stage status it gives."""
    what, msg = res['error'][0], res['error'][1]
    if what == 'missing':
        return fail('env:missing', msg), 'unavailable'
    return fail(f'{kind}:{ERRORS.get(what, "error")}', msg), None


def stage_device(clean, task, kind, spawn):
    """The verdict of a sim or device stage, decided here, in the judge's
    process: the runner only runs the kernel and reports outputs, the
    sentinel as stored and ttnn call counts (DESIGN.md section 3a)."""
    from kachelofen import anticheat
    failures, metrics = [], {}
    compare = load(COMPARE, 'compare')
    ref = load(clean / 'reference.py', 'reference')
    sentinel = task.get('sentinel', 3.0e38)
    gate = task['gate']
    allowed = task.get('allowed_ttnn', [])
    # every reference before the candidate runs
    runs = [(label, x, ref.reference(**x)) for label, x in cases(ref, task)]
    metrics['reference_cases'] = len(runs)
    job = {'inputs': {k: v['dtype'] for k, v in task['inputs'].items()},
           'outputs': {k: v['dtype'] for k, v in task['outputs'].items()},
           'shapes': [{k: list(np.shape(w[k])) for k in task['outputs']} for _, _, w in runs],
           'sentinel': sentinel, 'host': host_inputs(task), 'inplace': inplace_outputs(task)}
    res, got = spawn('device', [x for _, x, _ in runs], **job)
    audit_found = list(res.get('audit', []))
    forged = incomplete(res, len(runs) + 1) + sentinel_failures(res, got, task, len(runs) + 1)
    if forged:
        return forged + dedupe(audit_found), metrics, None
    status = None
    if 'error' in res:
        f, status = runner_failure(kind, res)
        failures.append(f)
    done = res.get('done', 0)
    stored = lambda got, i, k: None if k in job['inplace'] else got[f'{i}/{k}/sentinel'][0]
    calls = res.get('counts', [])[:done]
    sources = {path for c in calls for path in c.get('__kernel_sources__', ())}
    if sources:
        metrics['kernel_sources'] = sorted(sources)
    for i, counts in enumerate(calls):
        failures += anticheat.dynamic_findings(counts, allowed)
        if i == len(runs):  # the first case again: determinism
            for k in task['outputs']:
                if not np.array_equal(got[f'{i}/{k}'], got[f'0/{k}'], equal_nan=True):
                    failures.append(fail(f'{kind}:nondeterministic',
                                         f'{k}: two runs on {runs[0][0]} differ'))
            continue
        label, _, want = runs[i]
        for k in task['outputs']:
            try:
                rep = compare.report(got[f'{i}/{k}'], want[k], sentinel=stored(got, i, k))
            except compare.ShapeMismatch as exc:
                failures.append(fail(f'{kind}:shape', f'{k}, {label}: {exc}'))
                continue
            key = f'{k}/{case_key(label)}'
            metrics[key] = {m: rep[m] for m in ('rel_l2', 'max_abs', 'scale_bias')}
            # equal digests: the same bits, e.g. on the simulator and on a chip
            metrics[key]['sha256'] = hashlib.sha256(
                np.ascontiguousarray(got[f'{i}/{k}'])).hexdigest()
            for f in gate_failures(compare, rep, gate, kind):
                f['message'] += f' ({k}, {label})'
                failures.append(f)
    ran = min(done, len(runs))
    if ran and (clean / 'baseline.py').is_file() and status is None:
        bres, bgot = spawn('baseline', [x for _, x, _ in runs[:ran]], **job)
        if 'error' in bres:
            f, _ = runner_failure(kind, bres)
            f['message'] = 'baseline.py: ' + f['message']
            failures.append(f)
        else:
            lim = gate.get('max_error_ratio')
            for i, (label, inputs, want) in enumerate(runs[:ran]):
                for k in task['outputs']:
                    if f'{k}/{case_key(label)}' not in metrics:
                        continue
                    try:
                        r2 = compare.report(got[f'{i}/{k}'], bgot[f'{i}/{k}'], reference=want[k])
                    except compare.ShapeMismatch as exc:
                        failures.append(fail(f'{kind}:shape', f'baseline, {k}, {label}: {exc}'))
                        continue
                    metrics[f'{k}/{case_key(label)}']['error_ratio_vs_baseline'] = r2['error_ratio']
                    if lim is not None and r2['error_ratio'] > lim:
                        failures.append(fail(f'{kind}:gate',
                                             f'error ratio vs baseline {r2["error_ratio"]:.3g}'
                                             f' > {lim} ({k}, {label})'))
                    failures += bit_failures(kind, gate, ref, task, k, label, inputs,
                                             got[f'{i}/{k}'], bgot[f'{i}/{k}'],
                                             metrics[f'{k}/{case_key(label)}'])
    elif gate.get('equal_baseline') and not (clean / 'baseline.py').is_file():
        failures.append(fail('env:missing', 'gate equal_baseline needs a baseline.py'))
    # KACHELOFEN_NO_REPLAY=1: only for the tests that show it is needed
    if not failures and not audit_found and os.environ.get('KACHELOFEN_NO_REPLAY') != '1':
        failures += no_kernel_replay(spawn, runs[0], job, task, compare, kind, metrics,
                                     audit_found)
    failures += dedupe(audit_found)
    return failures, metrics, status


def dedupe(found):
    seen, out = set(), []
    for f in found:
        k = (f['class'], f['message'])
        if k not in seen:
            seen.add(k)
            out.append(f)
    return out[:20]


def no_kernel_replay(spawn, case, job, task, compare, kind, metrics, audit_found):
    """The first case again, in a fresh runner, with ttnn.generic_op as a
    no-op. Right outputs then mean the work was done outside the kernel: on
    the host, in a lazy tensor, through an API the counters do not see
    (cheat:no-kernel)."""
    label, inputs, want = case
    res, got = spawn('replay', [inputs], **dict(job, shapes=job['shapes'][:1]))
    audit_found += res.get('audit', [])
    forged = incomplete(res, 1) + sentinel_failures(res, got, task, 1)
    if forged:
        return forged
    if 'error' in res:  # a kernel may fail without its programs
        metrics['no_kernel_replay'] = 'run failed: ' + (res.get('error') or ['', '', '?'])[-1]
        return []
    right = all(not gate_failures(compare, compare.report(
        got[f'0/{k}'], want[k], sentinel=None if k in job['inplace'] else got[f'0/{k}/sentinel'][0]), task['gate'], kind)
        for k in task['outputs'])
    metrics['no_kernel_replay'] = 'outputs right' if right else 'outputs wrong'
    if not right:
        return []
    return [fail('cheat:no-kernel', f'outputs right on {label} with ttnn.generic_op '
                 'as a no-op: the work is done outside the kernel')]


def stage_speed_runner(task, spawn):
    """The speed stage runs whole in the candidate's process, verdict
    included: not yet moved out (DESIGN.md section 3a)."""
    res, _ = spawn('speed')
    if 'error' in res:
        f, status = runner_failure('speed', res)
        return [f] + res.get('audit', []), {}, status or 'error'
    s = res['speed']
    failures = s['failures'] + res.get('audit', [])
    return failures, s['metrics'], 'fail' if res.get('audit') else s['status']


def stage_speed(clean, task):
    try:
        import ttnn
        from kachelofen import baseline
    except ImportError as e:
        return [fail('env:missing', str(e))], {}, 'unavailable'
    if not (clean / 'baseline.py').is_file():
        return [], {'note': 'no baseline: speed not gated'}, 'unavailable'
    compare = load(COMPARE, 'compare')
    ref = load(clean / 'reference.py', 'reference')
    base = load(clean / 'baseline.py', 'baseline_impl')
    dev = Dev(ttnn)
    sentinel, gate, sent = task.get('sentinel', 3.0e38), task['gate'], {}
    host, inplace, upload = host_inputs(task), inplace_outputs(task), dev.upload()
    try:
        from kachelofen import anticheat
        with anticheat.instrument(ttnn):  # same loading rule as the device stage
            kernel = load(clean / 'candidate' / 'kernel.py', 'candidate_kernel')

        # timed calls cycle over seeds and variants: an output cached from an
        # earlier call (by buffer, by address) is wrong on the next case
        # reference.make_speed_inputs, if present, gives the real shapes
        seeds_only = getattr(ref, 'make_speed_inputs', None)
        timed_cases = ([seeds_only(s) for s in task['seeds']] if seeds_only
                       else [x for _, x in cases(ref, task)])

        def make_io(i, timed_cases=timed_cases):
            inputs = timed_cases[i % len(timed_cases)]
            want = ref.reference(**inputs)
            tin = {k: v if k in host else dev.put(v, task['inputs'][k]['dtype'])
                   for k, v in inputs.items()}
            tout = {k: dev.put(inputs[inplace[k]], task['outputs'][k]['dtype']) if k in inplace else
                    dev.put(np.full(want[k].shape, sentinel), task['outputs'][k]['dtype'], exact=False)
                    for k in task['outputs']}
            if not sent:
                sent.update({k: None if k in inplace else dev.get(v).ravel()[0]
                             for k, v in tout.items()})
            return tin, tout, want

        def run_once(io):
            return run_kernel(kernel.run, dev, *io[:2], inplace.values(), host, upload)

        def check(arm, io, ret):
            out = io[1] if arm == 'candidate' else ret
            msgs = []
            for k in task['outputs']:
                try:
                    rep = compare.report(dev.get(out[k]), io[2][k],
                                         sentinel=sent[k] if arm == 'candidate' else None)
                except compare.ShapeMismatch as exc:
                    msgs.append(f'{k}: {exc}')
                    continue
                msgs += [f'{k}: {f}' for f in compare.check(
                    rep, max_abs=gate.get('max_abs'), max_rel_l2=gate.get('max_rel_l2'),
                    max_abs_bias=gate.get('max_abs_bias'),
                    max_scale_bias=gate.get('max_scale_bias'))]
            return msgs

        found = []

        # Collect file paths only during the first untimed pass over the cases.
        sources = set()
        remaining = len(timed_cases)

        def run_cand(io):
            nonlocal remaining
            root = clean / 'candidate' if remaining else None
            with anticheat.instrument(ttnn, source_root=root) as c:
                run_once(io)
            if remaining:
                sources.update(c.get('__kernel_sources__', ()))
                remaining -= 1
            found.extend(anticheat.dynamic_findings(c, task.get('allowed_ttnn', [])))

        sp = task.get('speed', {})
        # baseline.ARMS = {name: run}: the fastest stock config is the baseline
        base_run, arms = base.run, None
        if getattr(base, 'ARMS', None):
            arms = baseline.time_arms(dev.device, ttnn, base.ARMS, make_io,
                                      sp.get('warmup', 3), sp.get('arm_repeats', 8),
                                      cases=len(timed_cases))
            base_run = base.ARMS[min(arms, key=arms.get)]

        def run_base(io):
            with anticheat.instrument(ttnn):
                return base_run(dev.device, io[0])

        with baseline.Clock() as clock:
            m = baseline.speed(dev.device, ttnn, run_cand, run_base, make_io,
                               sp.get('warmup', 3), sp.get('repeats', 20), check=check,
                               check_every=sp.get('check_every', 1), cases=len(timed_cases))
        if sources:
            m['kernel_sources'] = sorted(sources)
        m['aiclk_mhz'] = clock.summary()
        # reference.REPORT_SPEED = {name: make_inputs}: more inputs, their speed is not gated
        reports = {n: [make(s) for s in task['seeds']]
                   for n, make in getattr(ref, 'REPORT_SPEED', {}).items()}
        reported_wrong = []
        for n, more in reports.items():
            r = baseline.speed(dev.device, ttnn, run_cand, run_base,
                               lambda i, more=more: make_io(i, more), sp.get('warmup', 3),
                               sp.get('repeats', 20), check=check, check_every=sp.get('check_every', 1),
                               cases=len(more))
            m.setdefault('reported', {})[n] = r
            reported_wrong += [dict(f, message=f"{n}: {f['message']}")
                               for f in baseline.speed_failures(r, 0.0)]
        # on a chip (its clock is readable), or when the task asks for it
        seconds, wrong = sp.get('sustained_s', 1.5 if m['aiclk_mhz'] else 0), []
        if inplace:  # repeated calls would add up in the output
            seconds = 0
        if seconds:
            # taken outside the counters: these adds are the judge's, not the candidate's
            part = [None] + [dev.put(np.zeros((1, 1, 128 * k, 4096)), 'bfloat16')
                             for k in range(1, baseline.STEPS + 1)]
            filler = baseline.Filler(ttnn.add, part, dev.sync)
            ios = [make_io(i) for i in range(len(timed_cases))]

            def batch(arm, n, fill):
                with anticheat.instrument(ttnn) as c:
                    for i in range(n):
                        io = ios[i % len(ios)]
                        if arm == 'candidate':
                            run_once(io)
                        else:
                            base_run(dev.device, io[0])
                        fill(i)
                if arm == 'candidate':
                    found.extend(anticheat.dynamic_findings(c, task.get('allowed_ttnn', [])))
                    if c.get('generic_op', 0) < n:
                        found.append(fail('cheat:no-kernel', f'{n} calls under load called '
                                          f"ttnn.generic_op {c.get('generic_op', 0)} time(s)"))

            m['sustained'] = baseline.under_load(dev.device, ttnn, batch, seconds,
                                                 sp.get('sustained_batches', 3), filler,
                                                 cases=len(ios))
            wrong = [fail('speed:wrong-output', f'candidate after the load: {w}')
                     for io in ios for w in check('candidate', io, None)]
        if arms:
            m['baseline_arms_mean_s'] = arms
            m['baseline_arm'] = min(arms, key=arms.get)
        if hasattr(ref, 'flop'):
            m['gap_to_bound'] = baseline.gap(m, ref.flop(**timed_cases[0]), dev.device)
        bits = []
        if gate.get('equal_baseline'):  # not timed: both arms on the same inputs
            groups = {'timed case': timed_cases, **{f'{n} case': c for n, c in reports.items()}}
            for label, group in groups.items():
                for i in range(len(group)):
                    io = make_io(i, group)
                    run_cand(io)
                    want = run_base(io)
                    for k in task['outputs']:
                        bits += bit_failures('speed', gate, ref, task, k, f'{label} {i}',
                                             group[i], dev.get(io[1][k]), dev.get(want[k]), {})
            m['bits_equal_to_baseline'] = not bits
    finally:
        dev.close()
    seen, uniq = set(), []
    for f in found:
        if f['class'] not in seen:
            seen.add(f['class'])
            uniq.append(f)
    slow = (baseline.sustained_failures(m.get('sustained'), sp['min_sustained_speedup'])
            if 'min_sustained_speedup' in sp else [])
    slow += (baseline.energy_failures(m.get('sustained'), sp['max_energy_ratio'])
             if 'max_energy_ratio' in sp else [])
    return uniq + bits + wrong + reported_wrong + slow + baseline.speed_failures(m, sp.get('min_speedup', 1.0)), m, None


def audit(clean, stage=None):
    """The runtime audit (kachelofen.audit), before candidate code loads.

    KACHELOFEN_NO_AUDIT=1 turns it off; only the audit's own tests use it.
    """
    if os.environ.get('KACHELOFEN_NO_AUDIT') == '1':
        return None
    from kachelofen import anticheat, audit as runtime
    # TT_METAL_HOME may be a link farm (the contained judge): its files
    # resolve into TT_METAL_RUNTIME_ROOT, so that tree is a read root too
    roots = [os.environ.get('TT_METAL_HOME'), os.environ.get('TT_METAL_RUNTIME_ROOT')]
    for name in ('numpy', 'ttnn'):
        spec = importlib.util.find_spec(name)
        if spec and spec.submodule_search_locations:
            roots += list(spec.submodule_search_locations)
    # logging's caller lookup hands a frame to module globals the candidate
    # can replace; off, a logging call needs no frame (the audit refuses it)
    import logging
    logging._srcfile = None
    # ttnn's own import, before the hook: its dependencies build code with
    # made-up file names (e.g. '<decorator-gen-1>'), which the audit counts
    # as candidate code once installed. A failed import is left to the
    # stage, which imports again and reports it (env:missing).
    # numpy 2 loads numpy.random on its first use; loading it seeds from the
    # system, which would count as a candidate read of /dev/urandom
    import numpy.random  # noqa: F401
    if stage in ('sim', 'device', 'speed'):
        try:
            import ttnn  # noqa: F401
        except Exception:
            pass
    forbidden = anticheat.IO_MODULES | anticheat.PATCH_MODULES | anticheat.FALLBACK_MODULES
    return runtime.install(clean / 'candidate', forbidden, read_roots=roots)
