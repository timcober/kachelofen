"""Host tests of the corrected multi-core matmul kernel (no device).

Each device fault has a host test that fails on the faulty form:
- a Dst protocol model of the compute kernel: which K tiles reach each
  packed output tile (the faulty kernel released Dst, which clears it,
  inside the K loop, so only the last K tile survived);
- a coverage check of the work split: every output tile in exactly one
  run (the faulty split dropped tiles % cores tiles).
The emulation models the matrix unit's lane arithmetic, so its error
against float64 is the device's, not FP32 round-off.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import emulate  # noqa: E402
import kernel  # noqa: E402

GATE, SCALE_GATE = 3e-3, 5e-4   # max_rel_l2, max_scale_bias in task.json


def bf16(a):
    u = np.ascontiguousarray(a, np.float32).view(np.uint32).astype(np.uint64)
    return (((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16).astype(np.uint32).view(np.float32)


def data(m, k, n, seed=0):
    r = np.random.default_rng(seed)
    a = bf16(r.standard_normal((m, k), dtype=np.float32))
    b = bf16(r.standard_normal((k, n), dtype=np.float32))
    return a, b, a.astype(np.float64) @ b.astype(np.float64)


def errors(y, ref):
    d = y.astype(np.float64) - ref
    return (np.linalg.norm(d) / np.linalg.norm(ref),
            float(np.dot(ref.ravel(), d.ravel()) / np.dot(ref.ravel(), ref.ravel())))


# ------------------------------------------------------------- emulation

@pytest.mark.parametrize('shape', [(256, 32, 256), (320, 256, 384)])
def test_emulation_passes_the_gate(shape):
    a, b, ref = data(*shape)
    y = emulate.emulate(a, b)['y']
    assert y.shape == ref.shape and y.dtype == np.float32
    rel, scale = errors(y, ref)
    assert rel < GATE / 5 and abs(scale) < SCALE_GATE / 5


def test_emulation_is_not_an_fp32_sum():
    # The lane alignment loses bits: about 3e-4 at K = 256, against 6e-8
    # for exact products summed in FP32.
    a, b, ref = data(64, 256, 64)
    rel, _ = errors(emulate.emulate(a, b)['y'], ref)
    assert 5e-5 < rel < 1e-3


def test_lane_model_is_exact_for_one_product_per_lane():
    a = np.zeros((32, 32), np.float32)
    b = np.zeros((32, 32), np.float32)
    v = bf16(np.array([1.7, -2.3, 0.011, 9.5], np.float32))
    a[3, 5], b[5, 7], a[3, 21], b[21, 7] = v
    y = emulate.emulate(a, b)['y']
    want = np.float32(np.float64(a[3, 5]) * b[5, 7] + np.float64(a[3, 21]) * b[21, 7])
    assert y[3, 7] == want and np.count_nonzero(y) == 1


# ------------------------------------------------------------- Dst protocol

CALL = re.compile(r'^(tile_regs_acquire|tile_regs_commit|tile_regs_wait|tile_regs_release|'
                  r'matmul_tiles|pack_tile|cb_wait_front|cb_pop_front|cb_reserve_back|'
                  r'cb_push_back)\((.*)\);$')
FOR = re.compile(r'^for \(uint32_t (\w+) = 0; \1 < (\w+); \+\+\1\) \{$')
IF = re.compile(r'^if \((.+)\) \{$')


def parse(src):
    """The kernel_main body as nested ('for'|'if'|'call', ...) nodes."""
    body = src[src.index('void kernel_main() {'):].splitlines()[1:]
    lines = [ln.split('//')[0].strip() for ln in body]
    lines = [ln for ln in lines if ln]

    def block(i):
        nodes = []
        while i < len(lines):
            ln = lines[i]
            if ln == '}':
                return nodes, i + 1
            m = FOR.match(ln)
            if m:
                sub, i = block(i + 1)
                nodes.append(('for', m[1], m[2], sub))
                continue
            m = IF.match(ln)
            if m:
                sub, i = block(i + 1)
                nodes.append(('if', m[1], sub))
                continue
            m = CALL.match(ln)
            if m:
                nodes.append(('call', m[1], m[2]))
            i += 1
        return nodes, i
    return block(0)[0]


def dst_trace(src, num_tiles, kt_dim):
    """Runs the compute kernel's control flow. Returns (the K tiles in Dst
    at each pack_tile, CB op counts). tile_regs_release clears the Dst
    section (llk_pack_dest_section_done: ZEROACC)."""
    st = {'state': 'free', 'dst': [], 'packed': [], 'cb': {}}

    def run(nodes, env):
        for n in nodes:
            if n[0] == 'for':
                for v in range(env[n[2]]):
                    run(n[3], {**env, n[1]: v})
            elif n[0] == 'if':
                if eval(n[1], {}, dict(env)):
                    run(n[2], env)
            else:
                op, args = n[1], n[2]
                if op == 'tile_regs_acquire':
                    assert st['state'] == 'free', 'acquire while Dst is held'
                    st['state'] = 'math'
                elif op == 'matmul_tiles':
                    assert st['state'] == 'math', 'matmul outside acquire/commit'
                    st['dst'].append(env['k'])
                elif op == 'tile_regs_commit':
                    assert st['state'] == 'math'
                    st['state'] = 'committed'
                elif op == 'tile_regs_wait':
                    assert st['state'] == 'committed'
                    st['state'] = 'pack'
                elif op == 'pack_tile':
                    assert st['state'] == 'pack', 'pack outside wait/release'
                    st['packed'].append(list(st['dst']))
                elif op == 'tile_regs_release':
                    assert st['state'] == 'pack'
                    st['state'], st['dst'] = 'free', []
                else:
                    cb = args.split(',')[0].strip()
                    st['cb'][(op, cb)] = st['cb'].get((op, cb), 0) + 1
    run(parse(src), {'num_tiles': num_tiles, 'kt_dim': kt_dim})
    assert st['state'] == 'free'
    return st['packed'], st['cb']


@pytest.mark.parametrize('num_tiles,kt', [(1, 1), (2, 1), (1, 8), (2, 8), (3, 5)])
def test_every_k_tile_reaches_every_output_tile(num_tiles, kt):
    packed, cb = dst_trace(kernel.COMPUTE, num_tiles, kt)
    assert packed == [list(range(kt))] * num_tiles


@pytest.mark.parametrize('num_tiles,kt', [(1, 1), (2, 8)])
def test_cb_counts_match_reader_and_writer(num_tiles, kt):
    _, cb = dst_trace(kernel.COMPUTE, num_tiles, kt)
    for c in ('tt::CBIndex::c_0', 'tt::CBIndex::c_1'):
        assert cb[('cb_wait_front', c)] == cb[('cb_pop_front', c)] == num_tiles * kt
    c = 'tt::CBIndex::c_16'
    assert cb[('cb_reserve_back', c)] == cb[('cb_push_back', c)] == num_tiles
    # the reader pushes one pair per (tile, k); the writer pops one per tile
    assert kernel.READER.count('cb_push_back(tt::CBIndex::c_0, 1)') == 1
    assert kernel.WRITER.count('cb_pop_front(tt::CBIndex::c_16, 1)') == 1


RELEASE_PER_K = '''
void kernel_main() {
    for (uint32_t t = 0; t < num_tiles; ++t) {
        for (uint32_t k = 0; k < kt_dim; ++k) {
            tile_regs_acquire();
            matmul_tiles(tt::CBIndex::c_0, tt::CBIndex::c_1, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            if (k + 1 == kt_dim) {
                pack_tile(0, tt::CBIndex::c_16);
            }
            tile_regs_release();
        }
    }
}
'''


def test_dst_model_catches_a_release_inside_the_k_loop():
    packed, _ = dst_trace(RELEASE_PER_K, 2, 8)
    assert packed == [[7], [7]]
    assert dst_trace(RELEASE_PER_K, 2, 1)[0] == [[0], [0]]   # hidden with Kt = 1


# ------------------------------------------------------------- work split

def covered(runs):
    return [t for _, s, n in runs for t in range(s, s + n)]


@pytest.mark.parametrize('tiles', [1, 64, 109, 110, 111, 120, 220, 221, 1000])
def test_split_writes_every_output_tile_once(tiles):
    runs = kernel.split_runs(11, 10, tiles)
    assert covered(runs) == list(range(tiles))
    counts = [n for _, _, n in runs]
    assert max(counts) - min(counts) <= 1 and min(counts) >= 1
    assert len({c for c, _, _ in runs}) == len(runs) <= 110


def equal_split(grid_x, grid_y, tiles):
    cores = [(x, y) for y in range(grid_y) for x in range(grid_x)]
    used = min(len(cores), tiles)
    per = tiles // used
    return [(cores[i], i * per, per) for i in range(used)]


def test_coverage_check_catches_a_dropped_remainder():
    assert covered(equal_split(11, 10, 64)) == list(range(64))     # hidden
    assert covered(equal_split(11, 10, 220)) == list(range(220))   # hidden
    assert covered(equal_split(11, 10, 120)) == list(range(110))   # 10 tiles lost


def test_judged_split_has_two_tile_cores():
    runs = kernel.split_runs(11, 10, 10 * 12)
    assert [n for _, _, n in runs] == [2] * 10 + [1] * 100
