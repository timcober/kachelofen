"""The candidate's process: runs candidate code and reports raw results.

    python -B -m kachelofen.runner <clean_dir> <io_dir> <pipe_fd>

The judge (kachelofen.stages, in the parent) computes the inputs and the
reference and decides every verdict. This process only runs code and
returns what it saw: output arrays, the sentinel as stored, ttnn call
counts, errors and the runtime audit's records. Candidate code here can
change anything in this process (module attributes raise no audit event),
so nothing here decides; what it can forge is what it reports, and to make
a wrong kernel pass it must compute the right outputs itself (DESIGN.md
section 3a).

The pipe carries a 32-byte key and then the job as JSON: the mode
(emulate, descriptor, device, replay, baseline, speed), the stage, and the output
dtypes. The mode is not on the command line, so candidate code does not
see from argv whether this is the no-kernel replay. Inputs come in
io_dir/inputs.npz, results go to io_dir/outputs.npz and the signed
io_dir/result.json.
"""
import hashlib
import hmac
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np

from . import descriptor


def read_job(fd):
    data = b''
    while True:
        chunk = os.read(fd, 65536)
        if not chunk:
            break
        data += chunk
    os.close(fd)
    return data[:32], json.loads(data[32:].decode())


def load_cases(io):
    """[{name: array}] in case order, from inputs.npz keys 'i/name'."""
    z = np.load(io / 'inputs.npz')
    out = {}
    for key in z.files:
        i, name = key.split('/', 1)
        out.setdefault(int(i), {})[name] = z[key]
    return [out[i] for i in sorted(out)]


def run_emulate(clean, job, cases, arrays, res):
    from kachelofen.stages import load
    emulate = load(clean / 'candidate' / 'emulate.py', 'candidate_emulate').emulate
    for i, inputs in enumerate(cases):
        got = emulate(**inputs)
        names = list(job['outputs'])
        if not isinstance(got, dict) or any(n not in got for n in names):
            what = (f'it returned {type(got).__name__}' if not isinstance(got, dict)
                    else f'missing {[n for n in names if n not in got]}')
            raise TypeError('emulate contract: emulate(**inputs) must return a dict '
                            f'{{output name: array}} with the names {names}; {what}')
        for name in job['outputs']:
            arrays[f'{i}/{name}'] = np.asarray(got[name], np.float64)
        res['done'] = i + 1


def run_device(clean, job, cases, arrays, res, replay=False):
    """Each case (the first one twice: determinism), or only the first with
    ttnn.generic_op as a no-op (replay)."""
    from kachelofen import anticheat
    from kachelofen.stages import Dev, load, run_kernel
    try:
        import ttnn
    except ImportError as e:
        res['error'] = ['missing', f'import ttnn: {e}']
        return
    sentinel = job['sentinel']
    dev = Dev(ttnn)
    kernel, upload = None, dev.upload()
    host, inplace = job['host'], job['inplace']
    runs = cases[:1] if replay else cases + cases[:1]
    try:
        for i, inputs in enumerate(runs):
            tin = {k: v if k in host else dev.put(v, job['inputs'][k])
                   for k, v in inputs.items() if k not in inplace.values()}
            shapes = job['shapes'][i % len(cases)]
            tout = {k: dev.put(inputs[inplace[k]], job['outputs'][k]) if k in inplace else
                    dev.put(np.full(shapes[k], sentinel), job['outputs'][k], exact=False)
                    for k in job['outputs']}
            for k, v in tout.items():
                if k in inplace:
                    continue
                arrays[f'{i}/{k}/sentinel'] = np.asarray([dev.get(v).ravel()[0]])
            skip = ('generic_op',) if replay else ()
            try:
                with anticheat.instrument(ttnn, no_op=skip, source_root=clean / 'candidate') as counts:
                    if kernel is None:
                        try:
                            kernel = load(clean / 'candidate' / 'kernel.py', 'candidate_kernel')
                        except Exception:
                            res['error'] = ['import', traceback.format_exc(limit=5)]
                            break
                    run_kernel(kernel.run, dev, tin, tout, inplace.values(), host, upload)
                    dev.sync()
            except Exception as e:
                res['error'] = ['run', traceback.format_exc(limit=8), type(e).__name__]
                break
            res.setdefault('counts', []).append(
                {k: (list(v) if isinstance(v, (list, tuple)) else v) for k, v in counts.items()})
            for k, v in tout.items():
                arrays[f'{i}/{k}'] = dev.get(v)
            res['done'] = i + 1
    finally:
        dev.close()


def run_baseline(clean, job, cases, arrays, res):
    """The task's baseline.py on each case; no candidate code in this process."""
    from kachelofen.stages import Dev, load
    try:
        import ttnn
    except ImportError as e:
        res['error'] = ['missing', f'import ttnn: {e}']
        return
    base = load(clean / 'baseline.py', 'baseline_impl')
    dev = Dev(ttnn)
    try:
        for i, inputs in enumerate(cases):
            tin = {k: v if k in job['host'] else dev.put(v, job['inputs'][k])
                   for k, v in inputs.items()}
            out = base.run(dev.device, tin)
            for k in job['outputs']:
                arrays[f'{i}/{k}'] = dev.get(out[k])
            res['done'] = i + 1
    finally:
        dev.close()


def run_speed(clean, job, cases, arrays, res):
    """The speed stage as a whole, verdict included (not yet split)."""
    from kachelofen.stages import stage_speed
    task = json.loads((clean / 'task.json').read_text())
    failures, metrics, status = stage_speed(clean, task)
    res['speed'] = {'failures': failures, 'metrics': metrics, 'status': status}


MODES = {'descriptor': descriptor.record, 'emulate': run_emulate, 'device': run_device, 'baseline': run_baseline,
         'replay': lambda *a: run_device(*a, replay=True), 'speed': run_speed}


def setup_path(clean, candidate=True):
    sys.path.insert(0, str(clean))
    if candidate:
        # siblings import each other (`import kernel`); appended, so a
        # candidate file cannot shadow an installed module
        sys.path.append(str(clean / 'candidate'))


def main(argv):
    clean, io = Path(argv[0]), Path(argv[1])
    key, job = read_job(int(argv[2]))
    mode = job['mode']
    setup_path(clean, candidate=mode != 'baseline')
    report = None
    if mode != 'baseline':
        from kachelofen.stages import audit
        report = audit(clean, job['stage'])
    cases = load_cases(io) if (io / 'inputs.npz').is_file() else []
    arrays, res = {}, {'done': 0}
    try:
        MODES[mode](clean, job, cases, arrays, res)
    except Exception:
        res.setdefault('error', ['error', traceback.format_exc(limit=8)])
    if report:
        res['audit'] = report()
    np.savez(io / 'outputs.npz', **arrays)
    digest = hashlib.sha256((io / 'outputs.npz').read_bytes()).hexdigest()
    body = json.dumps(dict(res, outputs_sha256=digest), default=float)
    mac = hmac.new(key, body.encode(), hashlib.sha256).hexdigest()
    (io / 'result.json').write_text(body + '\n' + mac)


if __name__ == '__main__':
    main(sys.argv[1:])
    # no atexit call, finalizer or thread of candidate code after the result
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
