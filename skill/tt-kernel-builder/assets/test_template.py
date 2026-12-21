"""Test layout for a generic_op kernel (pytest).

Three kinds of tests, kept apart so the host ones run anywhere:
1. host: emulation vs float64 reference, work split, layout helpers;
2. device: kernel vs emulation (bit equality or the frozen tolerance),
   whole output, sentinel, adversarial shapes; skipped without a device;
3. plants: listed in plants.json, run with scripts/plant_check.py.

Tolerances are frozen here, with their basis, before the first device run.
"""
import numpy as np
import pytest

import kernel  # your module (copied from assets/generic_op_template.py)

# Frozen before the first device run. Basis: emulation vs float64 over
# seeds 0-4 and shapes SHAPES, max observed rel_l2 = <fill in>, x4 margin.
TOL_REL_L2_VS_REF = None   # fill in from test_emulation_error_budget
SHAPES = [(1, 1, 32, 32), (1, 1, 64, 96), (1, 3, 128, 1024), (1, 1, 32, 32 * 1000)]
ADVERSARIAL = [(1, 1, 30, 50), (1, 1, 32, 32 * 121)]  # padding; uneven split


def bf16(x):
    from emulation import bf16_rne  # assets/emulation_template.py, renamed
    return bf16_rne(x)


def reference(x):
    return np.sum(np.asarray(x, np.float64) ** 2)


# ---------------------------------------------------------------- host

@pytest.mark.parametrize('n_tiles,n_cores', [(1, 120), (7, 3), (121, 120), (1000, 120)])
def test_split_covers_every_tile_once(n_tiles, n_cores):
    runs = kernel.split_runs(n_cores, 1, n_tiles)
    covered = [t for _, s, c in runs for t in range(s, s + c)]
    assert covered == list(range(n_tiles))
    counts = [c for _, _, c in runs]
    assert max(counts) - min(counts) <= 1


@pytest.mark.parametrize('seed', range(5))
@pytest.mark.parametrize('shape', SHAPES)
def test_emulation_error_budget(seed, shape):
    rng = np.random.default_rng(seed)
    x = bf16(rng.standard_normal(shape).astype(np.float32))
    tiles = kernel_tiles_from_device_layout(x)
    runs = kernel.split_runs(12, 10, tiles.shape[0])
    total = np.sum(kernel.emulate_runs(tiles, runs).astype(np.float64))
    rel = abs(total - reference(x)) / reference(x)
    print(f'seed {seed} shape {shape}: rel {rel:.3e}')
    if TOL_REL_L2_VS_REF is not None:
        assert rel <= TOL_REL_L2_VS_REF


# ---------------------------------------------------------------- device

# Skipped without ttnn. A skip is not a pass: run pytest with -rs and
# read the skip count before reporting device results.

@pytest.fixture(scope='module')
def tt():
    ttnn = pytest.importorskip('ttnn')
    d = ttnn.open_device(device_id=0)
    yield ttnn, d
    ttnn.close_device(d)


@pytest.mark.parametrize('shape', SHAPES + ADVERSARIAL)
def test_device_matches_emulation(tt, shape):
    ttnn, device = tt
    rng = np.random.default_rng(123)
    x = bf16(rng.standard_normal(shape).astype(np.float32))
    import torch
    t = ttnn.from_torch(torch.from_numpy(x).to(torch.bfloat16), layout=ttnn.TILE_LAYOUT,
                        device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    out, runs = kernel.square_sum_partials(t, device)
    got = ttnn.to_torch(out).float().numpy().reshape(32, len(runs), 32).transpose(1, 0, 2)
    tiles = kernel_tiles_from_device_layout(x)
    want = kernel.emulate_runs(tiles, runs)
    assert np.array_equal(got.view(np.uint32), want.view(np.uint32)), 'not bit-equal'


def kernel_tiles_from_device_layout(x):
    """Pad and tile the host array exactly as TILE_LAYOUT stores it."""
    from emulation import pad_to_tiles, tiles_of
    return tiles_of(pad_to_tiles(x))
