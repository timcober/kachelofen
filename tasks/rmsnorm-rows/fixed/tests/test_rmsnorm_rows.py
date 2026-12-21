"""Host tests of the rmsnorm-rows solution (no device)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import emulate  # noqa: E402
import kernel  # noqa: E402

EPS = 1e-6


def bf16(a):
    u = np.ascontiguousarray(a, np.float32).view(np.uint32).astype(np.uint64)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16
    return r.astype(np.uint32).view(np.float32).reshape(np.shape(a))


def data(seed=0, rows=64, d=256):
    r = np.random.default_rng(seed)
    scale = np.exp2(r.uniform(-3, 3, size=(rows, 1)))
    scale[5] = 2.0 ** -10
    x = bf16((r.standard_normal((rows, d)) * scale).astype(np.float32))
    g = bf16((1 + 0.25 * r.standard_normal((1, d))).astype(np.float32))
    return x, g


def ref(x, g, eps=EPS):
    x, g = x.astype(np.float64), g.astype(np.float64)
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * g


def rel(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


def test_emulation_is_close_to_float64_but_not_exact():
    x, g = data()
    y = emulate.emulate(x, g)['y']
    assert y.dtype == np.float32 and y.shape == x.shape
    e = rel(y, ref(x, g))
    assert 1e-6 < e < 2e-4      # the TF32 row sum is the error; it is not zero


def test_tf32_truncates_ten_mantissa_bits():
    v = np.array([1 + 2.0 ** -10, 1 + 2.0 ** -11, -(1 + 2.0 ** -11)], np.float32)
    assert list(emulate.tf32(v)) == [1 + 2.0 ** -10, 1.0, -1.0]


def test_emulation_catches_a_missing_eps():
    x, g = data()
    want = ref(x, g)
    assert rel(ref(x, g, eps=0.0), want) > 1e-2


def test_emulation_catches_a_bf16_output():
    x, g = data()
    want = ref(x, g)
    assert rel(bf16(emulate.emulate(x, g)['y']), want) > 1e-3


def test_row0_replication_fills_every_row():
    r = np.random.default_rng(3)
    tile = np.full((32, 32), np.nan, np.float32)
    tile[0] = r.standard_normal(32)
    out = emulate.from_faces(emulate.replicate_row0(emulate.to_faces(tile)))
    assert np.array_equal(out, np.broadcast_to(tile[0], (32, 32)))


def test_face_order_round_trips():
    t = np.arange(1024, dtype=np.float32).reshape(32, 32)
    f = emulate.to_faces(t)
    assert list(f[:16]) == list(range(16))            # face 0, row 0
    assert f[256] == 16 and f[512] == 16 * 32         # faces 1 and 2 start
    assert np.array_equal(emulate.from_faces(f), t)


def test_reader_loop_constants_match_the_model():
    src = kernel.READER
    assert 'FACE_WORDS = 128' in src and 'ROW_WORDS = 8' in src
    assert 'r = (f < 2 ? 1 : 0)' in src and '(f & 1) * FACE_WORDS' in src


@pytest.mark.parametrize('rows', [1, 8, 109, 110, 111, 250])
def test_rows_cover_every_tile_row_once(rows):
    runs = kernel.split_rows(11, 10, rows)
    got = [s + i for _, s, n in runs for i in range(n)]
    assert got == list(range(rows))
    assert len({c for c, _, _ in runs}) == len(runs)
    counts = [n for _, _, n in runs]
    assert max(counts) - min(counts) <= 1


@pytest.mark.parametrize('wt', [1, 2, 3, 5, 6, 32])
def test_reader_block_divides_wt(wt):
    b = kernel.block_for(wt)
    assert 1 <= b <= kernel.BLOCK and wt % b == 0


def test_scalar_bits():
    assert kernel.f32_bits(1.0 / 1024) == 0x3A800000
    assert kernel.f32_bits(1.0) == 0x3F800000
