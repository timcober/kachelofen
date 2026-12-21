"""The fake ttnn refuses what ttnn refuses. Each test fails on a tolerant fake:
three of these tolerances hid faults that then ended a run on the chips."""
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

FAKE = Path(__file__).resolve().parent / 'fake_ttnn' / 'ttnn' / '__init__.py'
_spec = importlib.util.spec_from_file_location('strict_fake_ttnn', FAKE)
ttnn = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ttnn)

A = np.ones((1, 1, 32, 64), np.float32)


@pytest.fixture
def mesh():
    return ttnn.open_mesh_device(ttnn.MeshShape(2, 1))


def subs(mesh):
    return [mesh.create_submesh(ttnn.MeshShape(1, 1),
                                ttnn.MeshCoordinate(row, 0))
            for row in range(2)]


def test_a_shape_takes_no_slice():
    shape = ttnn.from_torch(A).shape
    with pytest.raises(TypeError):
        shape[-2:]
    assert list(shape)[-2:] == [32, 64] and shape[-1] == 64 and shape[2] == 32
    assert shape == (1, 1, 32, 64) and len(shape) == shape.rank == 4


def test_a_shape_index_out_of_range():
    shape = ttnn.from_torch(A[0, 0]).shape
    assert shape[-4] == 1  # ttnn pads to rank 4 inside
    for index in (2, -5):
        with pytest.raises(RuntimeError):
            shape[index]


def test_a_tensors_device_is_a_method(mesh):
    assert ttnn.from_torch(A, device=mesh).device() is mesh
    assert ttnn.from_torch(A).device() is None


@pytest.mark.parametrize('dtype, layout, want', [
    ('float32', 'TILE_LAYOUT', ['tilize']),
    ('bfloat16', 'TILE_LAYOUT', ['tilize', 'typecast']),
    ('bfloat16', 'ROW_MAJOR_LAYOUT', ['tilize', 'typecast', 'untilize']),
    ('float32', 'ROW_MAJOR_LAYOUT', [])])
def test_an_upload_with_a_mesh_mapper_runs_programs(mesh, dtype, layout, want):
    kw = dict(dtype=getattr(ttnn, dtype), layout=getattr(ttnn, layout),
              device=mesh)
    ttnn.from_torch(A, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh), **kw)
    assert mesh.programs == want
    ttnn.from_torch(A, **kw)  # no mapper: the host converts
    assert mesh.programs == want


def test_ops_count_as_programs(mesh):
    t = ttnn.from_torch(A, device=mesh)
    ttnn.generic_op([t], lambda a: None)
    ttnn.add(t, t)
    assert mesh.programs == ['generic_op', 'add']


def test_a_mesh_does_not_close_while_a_submesh_queue_is_in_use(mesh):
    a, b = subs(mesh)
    ttnn.from_torch(A, device=b)
    with pytest.raises(RuntimeError, match='in use by child submesh'):
        ttnn.close_mesh_device(mesh)
    ttnn.synchronize_device(b)  # a synchronize does not release the queue
    with pytest.raises(RuntimeError, match='in use by child submesh'):
        ttnn.close_mesh_device(mesh)


def test_a_submesh_does_not_close_while_the_parents_queue_is_in_use(mesh):
    a, _ = subs(mesh)
    ttnn.from_torch(A, device=mesh)
    with pytest.raises(RuntimeError, match='in use by parent mesh'):
        ttnn.close_mesh_device(a)


def test_quiesce_then_submeshes_then_the_parent_closes(mesh):
    sub = subs(mesh)
    for device in (*sub, mesh):
        ttnn.from_torch(A, device=device)
    mesh.quiesce_devices()
    for device in (*sub, mesh):
        ttnn.close_mesh_device(device)
        assert not device.open


def test_after_a_refused_close_the_submesh_is_refused_too(mesh):
    """The refused close left the parent's own queue in use."""
    a, b = subs(mesh)
    ttnn.from_torch(A, device=b)
    with pytest.raises(RuntimeError, match='in use by child submesh'):
        ttnn.close_mesh_device(mesh)
    with pytest.raises(RuntimeError, match='in use by parent mesh'):
        ttnn.close_mesh_device(b)


def test_quiesce_releases_the_submeshes_too(mesh):
    """Open submeshes do not stop the close, queues in use do."""
    for device in subs(mesh):
        ttnn.from_torch(A, device=device)
    mesh.quiesce_devices()
    ttnn.close_mesh_device(mesh)
    assert not mesh.open


def test_a_closed_device_takes_no_upload_and_no_read(mesh):
    t = ttnn.from_torch(A, device=mesh)
    ttnn.close_mesh_device(mesh)
    with pytest.raises(RuntimeError):
        ttnn.from_torch(A, device=mesh)
    with pytest.raises(RuntimeError):
        ttnn.to_torch(t)


@pytest.mark.parametrize('call', [
    lambda m: ttnn.from_torch([1.0, 2.0]),
    lambda m: ttnn.from_torch(A, dtype='bfloat16'),
    lambda m: ttnn.from_torch(A, layout='TILE'),
    lambda m: ttnn.from_torch(A, device=0),
    lambda m: ttnn.from_torch(A, devcie=m),
    lambda m: ttnn.to_torch(ttnn.from_torch(A), rank=4),
    lambda m: ttnn.open_device(0),
    lambda m: ttnn.open_device(device_id=0, l1_smal_size=1),
    lambda m: ttnn.sum(ttnn.from_torch(A, device=m),
                       output_tensor=ttnn.from_torch(A, device=m)),
    lambda m: ttnn.add(ttnn.from_torch(A, device=m),
                       ttnn.from_torch(A, device=m), out=None),
    lambda m: ttnn.synchronize_device(0),
    lambda m: ttnn.close_device(0),
    lambda m: ttnn.open_mesh_device((2, 1)),
    lambda m: m.create_submesh((1, 1)),
    lambda m: m.create_submesh(ttnn.MeshShape(1, 1), (0, 0))])
def test_wrong_argument_types_and_names_are_refused(mesh, call):
    with pytest.raises(TypeError):
        call(mesh)


# --- check_against_ttnn.py, on signature texts as nanobind writes them --------

_spec = importlib.util.spec_from_file_location(
    'check_against_ttnn', FAKE.parents[1] / 'check_against_ttnn.py')
check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check)


class Bound:
    def __init__(self, *texts):
        self.__nb_signature__ = tuple((t, None) for t in texts)


ADD = Bound('def add(input_tensor_a: ttnn._ttnn.tensor.Tensor, input_tensor_b:'
            ' float, *, dtype: ttnn.DataType | None = None) -> Tensor',
            'def add(input_tensor_a: ttnn._ttnn.tensor.Tensor, input_tensor_b:'
            ' Tensor, *, dtype: DataType | None = \\0, output_tensor: '
            'Optional[Tensor] = \\1, f: Callable[[int, int], int] = \\2) -> T')
SUM = Bound('def sum(input_tensor: Tensor, dim: int | Sequence[int] | None = '
            'None, keepdim: bool = False, *, scalar: float = 1.0) -> Tensor')
OPEN = Bound('def open_device(*, device_id: int, l1_small_size: int = \\0) -> '
             'MeshDevice')


# device.cpp:72 at 4ed0e06c9a7, as C++ passes it to nanobind
OPEN_BY_HAND = Bound(
    'def open_device(\\*, device_id: int, l1_small_size: int, '
    'trace_region_size: int, dispatch_core_config: '
    'ttnn.device.DispatchCoreConfig, worker_l1_size: int)')


def wrapped(function):
    """ttnn.decorators.FastOperation holds the op in `function`."""
    class FastOperation:
        def __call__(self, *args, **kwargs):
            return self.function(*args, **kwargs)
    operation = FastOperation()
    operation.function = function
    return operation


def op_object(*texts):
    """An op of bind_function.hpp: the overloads sit on the class."""
    class add_t:
        __call__ = Bound(*texts)
    return add_t()


def test_a_wrapped_operation_is_unwrapped():
    texts = [t[0].replace('def add(', 'def __call__(self, ')
             for t in ADD.__nb_signature__]
    for real in (op_object(*texts), wrapped(op_object(*texts))):
        found = check.real_signatures(real)
        assert [list(s.parameters)[:2] for s in found] == [
            ['input_tensor_a', 'input_tensor_b']] * 2
        assert check.signature_faults('add', ttnn.add, found) == []
        assert 'position' in check.signature_faults(
            'add', lambda input_tensor_b, input_tensor_a: 0, found)[0]
    found = check.real_signatures(wrapped(ttnn.from_torch))
    assert check.signature_faults('from_torch', ttnn.from_torch, found) == []
    with pytest.raises(LookupError):
        check.real_signatures(wrapped(object()))


def test_a_call_that_needs_a_chip_is_not_a_difference(capsys):
    class NoChip:
        def __init__(self, message):
            def from_torch(tensor, dtype=None, *, layout=None, **kwargs):
                if layout is ttnn.TILE_LAYOUT:
                    raise RuntimeError(message)
                return ttnn.from_torch(tensor, dtype, layout=layout, **kwargs)
            self.from_torch = from_torch

        def __getattr__(self, name):
            return getattr(ttnn, name)
    name = 'from_torch TILE on the host'
    for message, differs in ((f'TT_FATAL: {check.NO_CHIP} (x.hpp:1)', False),
                             ('TT_FATAL: another rule', True)):
        faults = check.compare(ttnn, NoChip(message))
        assert any(name in f for f in faults) == differs
        assert (f'{name}: not checked' in capsys.readouterr().out) != differs


def test_the_fake_has_the_arguments_of_the_bindings():
    for name, real in (('add', ADD), ('sum', SUM), ('open_device', OPEN),
                       ('open_device', OPEN_BY_HAND)):
        assert check.signature_faults(
            name, getattr(ttnn, name), check.real_signatures(real)) == []


@pytest.mark.parametrize('name, real, fake, word', [
    ('open_device', OPEN, lambda device_id: 0, 'keyword-only'),
    ('open_device', OPEN_BY_HAND, lambda device_id: 0, 'keyword-only'),
    ('open_device', OPEN, lambda *, device_id=0: 0, 'required'),
    ('open_device', OPEN, lambda *, device_id, **kw: 0, 'any argument'),
    ('sum', SUM, lambda input_tensor, *, output_tensor: 0, 'no argument'),
    ('sum', SUM, lambda input_tensor, keepdim, dim: 0, 'position')])
def test_a_tolerant_signature_is_reported(name, real, fake, word):
    faults = check.signature_faults(name, fake, check.real_signatures(real))
    assert faults and word in faults[0]


def test_the_probes_tell_a_tolerant_module_from_a_strict_one(capsys):
    class Tolerant:
        def __getattr__(self, name):
            return getattr(ttnn, name)

        @staticmethod
        def Shape(dims):
            return tuple(dims)
    faults = check.compare(Tolerant(), ttnn)
    assert any(f.startswith('probe Shape slice: fake takes it') for f in faults)
    assert not [f for f in check.compare(ttnn, ttnn) if f.startswith('probe')]


@pytest.mark.parametrize('body, code, word', [
    ('', 0, f'{len(check.PROBES)} probes checked, 0 not checked'),
    ('def open_mesh_device(mesh_shape):\n'
     f'    raise RuntimeError("{check.NO_CHIP}")', 0,
     f'{len(check.PROBES) - 1} probes checked, 1 not checked'),
    ('def add(a): pass', 1, 'add: ttnn has no argument'),
    ('class _F:\n    __nb_signature__ = (("def add(<x>: int)", None),)\n'
     'add = _F()', 2, 'CHECK FAILED add'),
    ('add = object()', 2, 'CHECK FAILED add'),
    ('raise ImportError("no library")', 2, 'CHECK FAILED')])
def test_a_failed_check_has_its_own_exit_code(tmp_path, body, code, word):
    """The script as a process, on a copy of the fake as the real ttnn."""
    real = tmp_path / 'ttnn' / '__init__.py'
    real.parent.mkdir()
    real.write_text(FAKE.read_text().replace('__fake__', '__was_fake__')
                    + '\n' + body + '\n')
    got = subprocess.run(
        [sys.executable, str(FAKE.parents[1] / 'check_against_ttnn.py')],
        env={**os.environ, 'PYTHONPATH': str(tmp_path)},
        capture_output=True, text=True)
    assert (got.returncode, word in got.stdout) == (code, True), (
        got.stdout + got.stderr)
