"""A fake `ttnn` for host tests of kachelofen (no chip, no tt-metal).

Put `tests/fake_ttnn` first on `sys.path` (or `PYTHONPATH`) and
`import ttnn` gives this module. It copies only what the judge and the
anti-cheat tests need:

- tensors are numpy arrays (`Tensor.data`); `from_torch` takes numpy and
  `to_torch` returns numpy, so no torch is needed;
- `bfloat16` tensors hold float32 values rounded to bfloat16 (round to
  nearest even), like a device tensor read back;
- `generic_op(io_tensors, program)`: the fake `program` is a Python
  callable `program(*arrays)` that writes its result into the last array
  (the output); it returns the last tensor, as ttnn does;
- stock compute ops, `add`, `sum` and `embedding_bw`, so that a cheating candidate
  has a library op to call; like ttnn, `add` takes `output_tensor=` and
  then writes into that tensor, `sum` has no such argument.

Every tensor knows its device (`tensor.device()`, `None` = host). Device
ops refuse host tensors, so a candidate that skips `from_torch(...,
device=...)` fails as it would on a chip.

The fake must not accept what ttnn refuses. These rules are read from the
tt-metal source at `PIN`; each has a test in `tests/test_fake_ttnn.py`:

- arguments have the names of the bindings, `open_device` takes keywords
  only, and an argument the fake does not model is refused
  (`tests/fake_ttnn/check_against_ttnn.py` compares this with a real
  ttnn);
- `Shape` takes an integer index, no slice (ttnn-nanobind/types.cpp);
- `Tensor.device` is a method (ttnn-nanobind/pytensor.cpp);
- `device.programs` lists the programs that ran. `from_torch` to TILE runs
  a tilize on the chip only with a `mesh_mapper`; without one the host
  tilizes (ttnn/core/tensor/py_to_tt_tensor.cpp);
- a mesh does not close while the queue of its parent or of a submesh is
  in use. Every transfer, op and `synchronize_device` puts the queue in
  use; only `quiesce_devices` and the close release it
  (tt_metal/distributed/mesh_device.cpp, fd_mesh_command_queue.cpp).

Not modelled: the real program count of an op (here one each), tile
padding, memory configs, more than one command queue.
"""
import numpy as np

PIN = '4ed0e06c9a7'

__fake__ = True
__version__ = '0.0-fake'


class DataType:
    def __init__(self, name):
        self.name = name

    def __repr__(self):
        return f'ttnn.{self.name}'


class Layout:
    def __init__(self, name):
        self.name = name

    def __repr__(self):
        return f'ttnn.{self.name}'


bfloat16 = DataType('bfloat16')
float32 = DataType('float32')
uint32 = DataType('uint32')
TILE_LAYOUT = Layout('TILE_LAYOUT')
ROW_MAJOR_LAYOUT = Layout('ROW_MAJOR_LAYOUT')
TILE_SIZE = 32


class Shape:
    """len, iteration, == and an integer index, as bound. The real class
    pads to rank 4 inside, so a negative index reaches four back."""

    def __init__(self, shape):
        self._dims = tuple(int(d) for d in shape)

    def __len__(self):
        return len(self._dims)

    def __iter__(self):
        return iter(self._dims)

    def __getitem__(self, index):
        if isinstance(index, (slice, tuple, str, float)):
            raise TypeError('__getitem__(): incompatible function arguments. '
                            'The following argument types are supported:\n'
                            '    1. __getitem__(self, arg: int, /) -> int')
        pad = max(0, 4 - len(self._dims))
        full = (1,) * pad + self._dims
        if not -len(full) <= index < len(self._dims):
            raise RuntimeError(f'TT_THROW: ShapeBase[] index out of range. '
                               f'{index} not in [{-len(full)}, '
                               f'{len(self._dims)})')
        return full[index + pad if index >= 0 else index]

    def __eq__(self, other):
        try:
            return self._dims == tuple(other)
        except TypeError:
            return NotImplemented

    __hash__ = object.__hash__

    @property
    def rank(self):
        return len(self._dims)

    def __repr__(self):
        return f'Shape({list(self._dims)})'


class MeshShape:
    def __init__(self, rows, cols):
        self.dims = (rows, cols)


class MeshCoordinate:
    def __init__(self, row, col):
        self.coords = (row, col)


class Device:
    """A mesh device (`open_device` gives a 1x1 mesh, as ttnn does)."""

    def __init__(self, device_id, shape=(1, 1), parent=None):
        self.device_id = device_id
        self.shape = shape
        self.parent = parent
        self.submeshes = []
        self.open = True
        self.in_use = False
        self.synchronized = 0
        self.programs = []

    def create_submesh(self, submesh_shape, offset=None):
        if not isinstance(submesh_shape, MeshShape):
            raise TypeError('create_submesh(): incompatible function '
                            'arguments: submesh_shape is a MeshShape')
        if offset is not None and not isinstance(offset, MeshCoordinate):
            raise TypeError('create_submesh(): incompatible function '
                            'arguments: offset is a MeshCoordinate')
        at = offset.coords if offset else (0, 0)
        if any(d < 1 or o + d > n for o, d, n in
               zip(at, submesh_shape.dims, self.shape)):
            raise RuntimeError(f'TT_FATAL: submesh {submesh_shape.dims} at '
                               f'{at} is outside of mesh {self.shape}')
        sub = Device(f'{self.device_id}/{at[0]},{at[1]}', submesh_shape.dims,
                     parent=self)
        self.submeshes.append(sub)
        return sub

    def get_submeshes(self):
        return list(self.submeshes)

    def quiesce_devices(self):
        for sub in self.submeshes:
            sub.quiesce_devices()
        self.in_use = False

    def _ran(self, *programs):
        self.in_use = True
        self.programs += programs

    def _busy_child(self):
        for sub in self.submeshes:
            if sub.in_use:
                return sub
            if sub._busy_child():
                return sub._busy_child()
        return None

    def _busy_parent(self):
        up = self.parent
        while up is not None and not up.in_use:
            up = up.parent
        return up

    def _close(self):
        if not self.open:
            return
        self.in_use = True  # the profiler read of the close finishes the queue
        other, what = self._busy_parent(), 'parent mesh'
        if other is None:
            other, what = self._busy_child(), 'child submesh'
        if other is not None:
            raise RuntimeError(
                f'TT_THROW: MeshDevice cq ID 0 is in use by {what} ID '
                f'{other.device_id} during close of mesh ID {self.device_id}')
        self.in_use = self.open = False

    def __repr__(self):
        return f'FakeDevice({self.device_id})'


class ReplicateTensorToMesh:
    def __init__(self, mesh_device):
        _is_device(mesh_device, 'ReplicateTensorToMesh')
        self.mesh_device = mesh_device


def _is_device(device, op):
    if not isinstance(device, Device):
        raise TypeError(f'{op}: expected ttnn.MeshDevice, got '
                        f'{type(device).__name__}')
    return device


def _round_bf16(a):
    a = np.ascontiguousarray(a, dtype=np.float32)
    u = a.view(np.uint32).astype(np.uint64)
    keep = ~np.isnan(a)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16
    out = np.where(keep, r, u).astype(np.uint32).view(np.float32)
    return out.reshape(a.shape)


def _store(a, dtype):
    if dtype is bfloat16:
        return _round_bf16(a)
    if dtype is uint32:
        return np.array(a, dtype=np.uint32, copy=True)
    return np.array(a, dtype=np.float32, copy=True)


class Tensor:
    """A numpy array (`data`, float32) with a dtype, layout and device."""

    def __init__(self, data, dtype=float32, layout=TILE_LAYOUT, device=None):
        self.dtype = dtype
        self.layout = layout
        self._device = device
        self.data = _store(data, dtype)

    def device(self):
        return self._device

    @property
    def shape(self):
        return Shape(self.data.shape)

    def __repr__(self):
        return (f'ttnn.Tensor(shape={self.shape}, dtype={self.dtype!r}, '
                f'device={self._device!r})')


def open_device(*, device_id):
    return Device(device_id)


def open_mesh_device(mesh_shape):
    if not isinstance(mesh_shape, MeshShape):
        raise TypeError('open_mesh_device(): incompatible function '
                        'arguments: mesh_shape is a MeshShape')
    return Device(0, mesh_shape.dims)


def close_device(device):
    _is_device(device, 'close_device')._close()


def close_mesh_device(mesh_device):
    _is_device(mesh_device, 'close_mesh_device')._close()


def synchronize_device(device):
    _is_device(device, 'synchronize_device').synchronized += 1
    device.in_use = True  # a finish records an event on the queue


def _on_device(t, op):
    if not isinstance(t, Tensor):
        raise TypeError(f'{op}: expected ttnn.Tensor, got {type(t).__name__}')
    if t.device() is None:
        raise RuntimeError(f'{op}: tensor is on the host, not on a device')
    if not t.device().open:
        raise RuntimeError(f'{op}: device {t.device().device_id} is closed')
    return t


def from_torch(tensor, dtype=None, *, spec=None, tile=None, pad_value=None,
               layout=None, device=None, memory_config=None, mesh_mapper=None,
               cq_id=None, preserve_nan_values=False, col_tilize=False,
               enable_bfloat_opt=False):
    if tensor is None:
        return None
    if not isinstance(tensor, np.ndarray):
        raise TypeError(f'from_torch: expected an array, got '
                        f'{type(tensor).__name__}')
    for name, value, kind in (('dtype', dtype, DataType),
                              ('layout', layout, Layout),
                              ('device', device, Device),
                              ('mesh_mapper', mesh_mapper,
                               ReplicateTensorToMesh)):
        if value is not None and not isinstance(value, kind):
            raise TypeError(f'from_torch: {name} is a {kind.__name__}, got '
                            f'{type(value).__name__}')
    if spec is not None or tile is not None or memory_config is not None or (
            pad_value is not None or cq_id is not None or col_tilize):
        raise NotImplementedError('from_torch: not modelled by the fake: '
                                  'spec, tile, memory_config, pad_value, '
                                  'cq_id, col_tilize')
    a = tensor
    if dtype is None:
        dtype = bfloat16 if a.dtype == np.dtype('float16') else float32
    layout = layout or ROW_MAJOR_LAYOUT
    if device is not None:
        if not device.open:
            raise RuntimeError(f'from_torch: device {device.device_id} is '
                               f'closed')
        programs = []
        if mesh_mapper is not None and a.size and not preserve_nan_values:
            cast = a.dtype == np.float32 and dtype is bfloat16
            if cast or layout is TILE_LAYOUT:
                programs.append('tilize')
            if cast:
                programs.append('typecast')
                if layout is ROW_MAJOR_LAYOUT:
                    programs.append('untilize')
        device._ran(*programs)
    return Tensor(a, dtype=dtype, layout=layout, device=device)


def to_torch(tensor, dtype=None, *, torch_rank=None, mesh_composer=None,
             device=None, cq_id=None):
    if not isinstance(tensor, Tensor):
        raise TypeError(f'to_torch: expected ttnn.Tensor, got '
                        f'{type(tensor).__name__}')
    if any(v is not None for v in (dtype, torch_rank, mesh_composer, device,
                                   cq_id)):
        raise NotImplementedError('to_torch: the fake takes the tensor only')
    if tensor.device() is not None:
        _on_device(tensor, 'to_torch').device()._ran()
    return tensor.data.copy()


def generic_op(io_tensors, program_descriptor):
    """Run the fake program on the arrays; the last tensor is the output."""
    if not io_tensors:
        raise ValueError('generic_op: io_tensors is empty')
    for t in io_tensors:
        _on_device(t, 'generic_op')
    program = program_descriptor
    if not callable(program):
        raise TypeError('generic_op: the fake program must be callable')
    out = io_tensors[-1]
    out.device()._ran('generic_op')
    program(*[t.data for t in io_tensors])
    out.data = _store(out.data, out.dtype)
    return out


def _result(r, like, dtype, output_tensor):
    if output_tensor is None:
        return Tensor(np.asarray(r), dtype=dtype or like.dtype,
                      layout=like.layout, device=like.device())
    _on_device(output_tensor, 'output_tensor')
    output_tensor.data[...] = r
    output_tensor.data = _store(output_tensor.data, output_tensor.dtype)
    return output_tensor


def add(input_tensor_a, input_tensor_b, *, dtype=None, output_tensor=None):
    a, b = input_tensor_a, input_tensor_b
    _on_device(a, 'add')
    _on_device(b, 'add')
    a.device()._ran('add')
    return _result(a.data + b.data, a, dtype, output_tensor)


def embedding_bw(input_tensor, weight_tensor, output_gradient_tensor, *, dtype=None):
    """Row i of the gradient is added to table row ids[i], in FP32 and in
    token order, then rounded once (embedding_backward.cpp). The checks are
    those of the device operation."""
    ids, grad = input_tensor, output_gradient_tensor
    for t in (ids, weight_tensor, grad):
        _on_device(t, 'embedding_bw')
    if dtype is not None and dtype is not grad.dtype or grad.dtype is not bfloat16:
        raise RuntimeError('TT_FATAL: Output and input gradient tensors must have the same dtype')
    if ids.dtype is not uint32 or ids.layout is not ROW_MAJOR_LAYOUT:
        raise RuntimeError('TT_FATAL: Index tensor must be UINT32 and ROW_MAJOR')
    if grad.data.shape[:2] != (1, 1) or grad.data.shape[2] != ids.data.size or ids.data.shape[-1] % 32:
        raise RuntimeError('TT_FATAL: Number of rows in gradient tensor must be equal to '
                           'number of indices in index tensor')
    ids.device()._ran('embedding_bw')
    table = np.zeros((1, 1, weight_tensor.shape[-2], grad.shape[-1]), np.float32)
    np.add.at(table[0, 0], ids.data.ravel().astype(np.int64), grad.data[0, 0])
    return _result(table, grad, None, None)


def sum(input_tensor, dim=None, keepdim=False):
    tensor = input_tensor
    _on_device(tensor, 'sum')
    tensor.device()._ran('sum')
    r = np.sum(tensor.data, axis=dim, keepdims=keepdim, dtype=np.float32)
    return _result(r, tensor, None, None)
