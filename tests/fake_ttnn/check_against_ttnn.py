"""Compare the fake ttnn with a real one. Run it where the real ttnn
imports (inside the build's container); it opens no device:

    python tests/fake_ttnn/check_against_ttnn.py

1. Signatures: each argument of a fake function must exist in one overload
   of the real function, at the same position or keyword-only there too.
2. Probes: host-only calls that the real ttnn refuses must be refused by
   the fake, and calls that it takes must be taken. Some host calls of the
   real ttnn ask the cluster first; without a chip they are "not checked".
Exit code 0: no difference. 1: a difference. 2: the check itself failed or
could not read a signature, so it says nothing about the rest.
"""
import importlib.util
import inspect
import re
import sys
import traceback
from pathlib import Path

import numpy as np

FUNCTIONS = ('open_device', 'close_device', 'synchronize_device',
             'open_mesh_device', 'close_mesh_device', 'from_torch',
             'to_torch', 'generic_op', 'add', 'embedding_bw', 'sum')
A = np.ones((1, 1, 32, 64), np.float32)
PROBES = {
    'Shape slice': lambda t: t.Shape([1, 1, 32, 64])[-2:],
    'Shape index': lambda t: t.Shape([1, 1, 32, 64])[-1],
    'Shape index in the padding': lambda t: t.Shape([32, 64])[-4],
    'Shape index too large': lambda t: t.Shape([32, 64])[2],
    'Shape index too small': lambda t: t.Shape([32, 64])[-5],
    'Shape float index': lambda t: t.Shape([32, 64])[1.0],
    'Shape == tuple': lambda t: _true(t.Shape([32, 64]) == (32, 64)),
    'Tensor.device()': lambda t: t.from_torch(A).device(),
    'from_torch a list': lambda t: t.from_torch([1.0, 2.0]),
    'from_torch None': lambda t: t.from_torch(None),
    'from_torch dtype str': lambda t: t.from_torch(A, dtype='bfloat16'),
    'from_torch layout str': lambda t: t.from_torch(A, layout='TILE'),
    'from_torch device int': lambda t: t.from_torch(A, device=0),
    'from_torch unknown name': lambda t: t.from_torch(A, devcie=None),
    'from_torch TILE on the host': lambda t: t.from_torch(
        A, dtype=t.bfloat16, layout=t.TILE_LAYOUT),
    'open_device positional': lambda t: t.open_device(None),
    'synchronize_device int': lambda t: t.synchronize_device(0),
    'open_mesh_device tuple': lambda t: t.open_mesh_device((2, None)),
}


NO_CHIP = 'No chips detected in the cluster'  # tt-metal's TT_FATAL


def _true(value):
    if not value:
        raise ValueError('false')


def real_signatures(function):
    """Every overload of a nanobind function, an op object or a Python
    function as inspect.Signature. ttnn wraps each op in a FastOperation:
    its `function` is a Python function or an object of a nanobind class
    whose `__call__` holds the overloads, with `self` (bind_function.hpp)."""
    function = getattr(function, 'function', function)
    if inspect.isfunction(function):
        return [inspect.signature(function)]
    texts = getattr(function, '__nb_signature__', None)
    if texts:
        return [parse(text[0]) for text in texts]
    call = getattr(type(function), '__call__', None)
    texts = getattr(call, '__nb_signature__', None)
    if texts:
        found = [parse(text[0]) for text in texts]
        return [s.replace(parameters=list(s.parameters.values())[1:])
                for s in found]
    raise LookupError(f'no signature of {function!r}')


def parse(text):
    """nanobind writes `def f(a: int, *, b: T = \\0) -> R`; a default is an
    index into a table, a type can be no valid Python. tt-metal writes the
    text of open_device by hand: `\\*` for `*`, without the defaults and
    without num_command_queues (ttnn-nanobind/device.cpp)."""
    inner, depth, parts = text[text.index('(') + 1:], 0, ['']
    for c in inner:
        if c == ')' and depth == 0:
            break
        depth += (c in '([{') - (c in ')]}')
        if c == ',' and depth == 0:
            parts.append('')
        else:
            parts[-1] += c
    names = []
    for part in (p.strip() for p in parts):
        if part:
            name = re.match(r'[*/]*\w*', part.lstrip('\\')).group()
            if not name:
                raise ValueError(f'argument {part!r} in {text!r}')
            names.append(name + ('=None' if '=' in part else ''))
    scope = {}
    exec(f'def f({", ".join(names)}): pass', scope)
    return inspect.signature(scope['f'])


def signature_faults(name, fake, reals):
    """No fault if one overload has every argument of the fake."""
    best = None
    for real in reals:
        out, order = [], list(real.parameters)
        for i, (key, p) in enumerate(inspect.signature(fake).parameters.items()):
            q = real.parameters.get(key)
            if p.kind in (p.VAR_KEYWORD, p.VAR_POSITIONAL):
                out.append(f'{name}: the fake takes any argument ({p})')
            elif q is None:
                out.append(f'{name}: ttnn has no argument {key}')
            elif p.kind != p.KEYWORD_ONLY and q.kind == q.KEYWORD_ONLY:
                out.append(f'{name}: {key} is keyword-only in ttnn')
            elif p.kind != p.KEYWORD_ONLY and order.index(key) != i:
                out.append(f'{name}: {key} has another position in ttnn')
            elif p.default is not p.empty and q.default is q.empty:
                out.append(f'{name}: {key} is required in ttnn')
        if best is None or len(out) < len(best):
            best = out
    return best


def refused(call, module):
    try:
        call(module)
    except Exception as e:  # any refusal counts; the type is printed
        return NO_CHIP if NO_CHIP in str(e) else type(e).__name__
    return None


def compare(fake, real, broken=None, skipped=None):
    """The differences. What the check could not read goes to `broken`, the
    probes that need a chip go to `skipped`."""
    faults = []
    for name in FUNCTIONS:
        try:
            reals = real_signatures(getattr(real, name))
        except AttributeError as e:
            faults.append(f'{name}: {e}')
            continue
        except (LookupError, SyntaxError, ValueError) as e:
            if broken is None:
                raise
            broken.append(f'CHECK FAILED {name}: {type(e).__name__}: {e}')
            continue
        faults += signature_faults(name, getattr(fake, name), reals)
    for name, call in PROBES.items():
        a, b = refused(call, fake), refused(call, real)
        if b == NO_CHIP:
            print(f'{name}: not checked, ttnn needs a chip here')
            if skipped is not None:
                skipped.append(name)
            continue
        print(f'{name}: fake {a or "takes it"}, ttnn {b or "takes it"}')
        if (a is None) != (b is None):
            faults.append(f'probe {name}: fake {a or "takes it"}, ttnn '
                          f'{b or "takes it"}')
    return faults


def load_fake():
    path = Path(__file__).resolve().parent / 'ttnn' / '__init__.py'
    spec = importlib.util.spec_from_file_location('fake_ttnn_checked', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    import ttnn
    if getattr(ttnn, '__fake__', False):
        print('STOP: `import ttnn` gave the fake')
        return 2
    print('ttnn:', ttnn.__file__)
    broken, skipped = [], []
    faults = compare(load_fake(), ttnn, broken, skipped)
    if broken:
        print('\n'.join(faults + broken))
        return 2
    print('\n'.join(faults) or 'the fake refuses what ttnn refuses '
          f'({len(FUNCTIONS)} signatures, {len(PROBES) - len(skipped)} probes '
          f'checked, {len(skipped)} not checked)')
    return int(bool(faults))


if __name__ == '__main__':
    here = str(Path(__file__).resolve().parent)
    sys.path[:] = [p for p in sys.path if p != here]  # `ttnn/` sits here
    try:
        code = main()
    except Exception:  # an import or a fault of this script: no difference
        traceback.print_exc()
        print('CHECK FAILED')
        code = 2
    sys.exit(code)
