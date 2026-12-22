"""Recording TT-NN subset for dense elementwise tile programs. No C++ runs."""
import math
import sys
import types
from collections import defaultdict

GRID = (11, 10)           # libttsim_bh grid (skill reference simulator.md)


class Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def mock_ttnn():
    t = types.ModuleType('ttnn')
    t.bfloat16, t.float32, t.TILE_LAYOUT = 'bfloat16', 'float32', 'TILE'
    t.CoreCoord = lambda x, y: (x, y)
    t.CoreRange = lambda a, b: (a, b)
    t.CoreRangeSet = lambda ranges: list(ranges)
    t.CBFormatDescriptor = lambda **kw: Obj(**kw)
    t.CBDescriptor = lambda **kw: Obj(**kw)
    t.MathFidelity = Obj(HiFi4='HiFi4')
    t.UnpackToDestMode = Obj(Default='Default', UnpackToDestFp32='UnpackToDestFp32')
    t.ComputeConfigDescriptor = lambda **kw: Obj(kind='compute', **kw)
    t.ReaderConfigDescriptor = lambda: Obj(kind='reader')
    t.WriterConfigDescriptor = lambda: Obj(kind='writer')
    t.RuntimeArgs = lambda: defaultdict(dict)
    kd = lambda **kw: Obj(**kw)  # noqa: E731
    kd.SourceType = Obj(SOURCE_CODE='SOURCE_CODE')
    t.KernelDescriptor = kd
    t.ProgramDescriptor = lambda **kw: Obj(**kw)

    class TAA:
        def __init__(self, tensor):
            self.tensor = tensor

        def get_compile_time_args(self):
            return [f'acc:{self.tensor.name}:0', f'acc:{self.tensor.name}:1']
    t.TensorAccessorArgs = TAA
    t.calls = []

    def generic_op(io, program):
        t.calls.append((io, program))
        return io[-1]
    t.generic_op = generic_op
    return t


def tensor(name, dtype, shape, addr):
    return Obj(name=name, dtype=dtype, layout='TILE', padded_shape=list(shape),
               buffer_address=lambda: addr)


def device():
    return Obj(compute_with_storage_grid_size=lambda: Obj(x=GRID[0], y=GRID[1]))


def record(clean, job, cases, arrays, res):
    """Runner only. Return the recorded arguments for the judge to check."""
    from .stages import load
    t = mock_ttnn()
    sys.modules['ttnn'] = t
    kernel = load(clean / 'candidate/kernel.py', 'candidate_kernel')
    inputs = {n: tensor(n, dtype, job['shape'], 1000 * (i + 1))
              for i, (n, dtype) in enumerate(job['inputs'].items())}
    out = tensor('y', 'float32', job['shape'], 99000)
    kernel.run(device(), inputs, {'y': out})
    if len(t.calls) != 1:
        raise ValueError('expected one generic_op call')
    io, prog = t.calls[0]
    res['io'] = [v.name for v in io]
    res['kernels'] = [
        dict(kind=k.config.kind, cores=k.core_ranges, ct=k.compile_time_args,
             args=[[x, y, args] for x, row in k.runtime_args.items() for y, args in row.items()],
             fp32=getattr(k.config, 'fp32_dest_acc_en', None),
             modes=getattr(k.config, 'unpack_to_dest_mode', []))
        for k in prog.kernels]
    res['buffers'] = [dict(size=c.total_size, cores=c.core_ranges,
                           formats=[vars(f) for f in c.format_descriptors]) for c in prog.cbs]
    res['done'] = 1


def validate(res, inputs, tiles):
    """Judge only. The model uses unit tile strides and one start/count per core."""
    def require(ok, reason):
        if not ok:
            raise ValueError(reason)

    require(res['io'] == [*inputs, 'y'], 'generic_op tensor order')
    reader, writer, compute = res['kernels']
    require([k['kind'] for k in res['kernels']] == ['reader', 'writer', 'compute'], 'kernel order')
    block = reader['ct'][0]
    require(type(block) is int and block > 0, 'reader block')
    accessors = [f'acc:{name}:{i}' for name in inputs for i in range(2)]
    require(reader['ct'] == [block, *accessors] and writer['ct'] == ['acc:y:0', 'acc:y:1']
            and not compute['ct'], 'compile arguments')
    cores = set()
    for a, b in reader['cores']:
        x, y = a
        require(a == b and 0 <= x < GRID[0] and 0 <= y < GRID[1], 'core outside model')
        cores.add((x, y))
    for obj in res['kernels'] + res['buffers']:
        require(len(obj['cores']) == len(cores) and
                {tuple(a) for a, b in obj['cores'] if a == b} == cores, 'inconsistent core ranges')

    def runtime(k):
        rows = {(x, y): args for x, y, args in k['args']}
        require(rows.keys() == cores and len(rows) == len(k['args']), 'runtime core coverage')
        return rows

    rr, wr, cr = map(runtime, res['kernels'])
    spans = []
    for core, args in rr.items():
        *addresses, count, start = args
        require(addresses == [1000 * (i + 1) for i in range(len(inputs))], 'reader addresses')
        require(type(count) is int and type(start) is int and count > 0, 'tile count or offset')
        require(wr[core] == [99000, count, start], 'writer address, count or offset')
        require(cr[core] == [count], 'compute count')
        spans.append((start, count))
    cursor = 0
    for start, count in sorted(spans):
        require(start == cursor, 'tile coverage gap or overlap')
        cursor += count
    require(cursor == tiles, 'incomplete tile coverage')
    require(compute['fp32'] is True, 'FP32 destination required')
    expected = dict(enumerate(inputs.values()))
    expected[16] = 'float32'
    for cb in res['buffers']:
        fmt, = cb['formats']
        i = fmt['buffer_index']
        dtype = expected.pop(i, None)
        page = 2048 if dtype == 'bfloat16' else 4096
        require(dtype and fmt['data_format'] == dtype and fmt['page_size'] == page,
                'buffer index, format or page size')
        require(cb['size'] > 0 and cb['size'] % (page if i == 16 else page * block) == 0,
                'buffer size or block divisibility')
        if i != 16:
            mode = 'Default' if dtype == 'bfloat16' else 'UnpackToDestFp32'
            require(compute['modes'][i] == mode, 'input unpack mode')
    require(not expected and sum(c['size'] for c in res['buffers']) < 1427 * 1024,
            'missing buffer or buffer budget exceeded')
    return len(cores)


def stage(clean, task, spawn):
    from .stages import fail, load
    ref = load(clean / 'reference.py', 'reference')
    seed = task['seeds'][0]
    x = ref.make_inputs(seed)
    inputs = {n: d['dtype'] for n, d in task['inputs'].items()}
    shape = getattr(next(iter(x.values()), None), 'shape', ())
    metrics = dict(grid=list(GRID), seed=seed, model='dense elementwise generic_op')
    if not (1 <= len(inputs) <= 2 and set(inputs.values()) <= {'bfloat16', 'float32'}
            and list(task['outputs']) == ['y'] and task['outputs']['y']['dtype'] == 'float32'
            and shape[-2:] == (32, 32) and all(v.shape == shape for v in x.values())
            and ref.reference(**x)['y'].shape == shape):
        return [fail('descriptor:unsupported', 'requires equal tiled inputs and FP32 y')], metrics, 'unavailable'
    metrics['tiles'] = math.prod(shape[:-2])
    res, _ = spawn('descriptor', inputs=inputs, shape=shape)
    failures = res.get('audit', [])
    if 'error' in res:
        failures.append(fail('descriptor:build', res['error'][1]))
    else:
        try:
            metrics['cores'] = validate(res, inputs, metrics['tiles'])
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            failures.append(fail('descriptor:contract', str(exc)))
    return failures, metrics, None
