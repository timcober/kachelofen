"""Host tests of the in-place embedding gradient (no device)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import emulate  # noqa: E402
import kernel  # noqa: E402


def data(vocab, hidden, tokens, seed=0):
    r = np.random.default_rng(seed)
    ids = (vocab * r.random(tokens) ** 3).astype(np.uint32)
    bf16 = lambda v: emulate.to_bf16(v.astype(np.float32), 'even')
    held = bf16(r.standard_normal((vocab, hidden)))
    held[::3, ::5] = -0.0
    return ids, bf16(r.standard_normal((tokens, hidden)) * 0.3), held


def stock(ids, de, held):
    """embedding_bw in token order, one rounding; then the add over the whole table."""
    total = np.zeros(held.shape, np.float32)
    for i, t in enumerate(ids.tolist()):
        total[t] += de[i]
    return emulate.to_bf16(held + emulate.to_bf16(total, 'even'), 'away')


@pytest.mark.parametrize('vocab,hidden,tokens', [(320, 128, 96), (320, 128, 64), (2048, 256, 256)])
def test_touched_rows_have_the_stock_bits_and_others_keep_theirs(vocab, hidden, tokens):
    for seed in range(3):
        ids, de, held = data(vocab, hidden, tokens, seed)
        ids += 32 * (ids // 32 % 3 == 1).astype(np.uint32)  # tile rows 1, 4, 7, ... get no token
        y = emulate.emulate(ids, de, held)['y'].view(np.uint32)
        touched = np.isin(np.arange(vocab) >> 5, ids >> 5)
        assert vocab / 5 < touched.sum() <= vocab * 0.7
        assert (y[touched] == stock(ids, de, held).view(np.uint32)[touched]).all()
        assert (y[~touched] == held.view(np.uint32)[~touched]).all()
        assert not (stock(ids, de, held).view(np.uint32)[~touched] == held.view(np.uint32)[~touched]).all()


def test_the_two_roundings():
    one = np.float32(1)
    tie = np.array([one + 2 ** -8, one + 3 * 2 ** -8], np.float32)
    assert emulate.to_bf16(tie, 'even').tolist() == [1.0, 1 + 2 ** -6]
    assert emulate.to_bf16(tie, 'away').tolist() == [1 + 2 ** -7, 1 + 2 ** -6]


@pytest.mark.parametrize('splits', [1, 5, 27])
def test_schedule_holds_every_token_once_in_order(splits):
    ids, _, _ = data(151936, 32, 2048)
    pages, plan = kernel.schedule(ids, splits)
    assert pages.shape[1] == 16 and len(plan) == splits
    seen, owner = [], {}
    for s, p in enumerate(plan):
        rows = pages[p['rows_page']:].reshape(-1)[:2 * p['n_rows']].reshape(-1, 2)
        groups = pages[p['groups_page']:].reshape(-1)[:p['n_pairs']].tolist()
        masks = pages[p['mask_page']:].copy().view(np.uint8).reshape(-1, 32)
        assert rows[:, 1].sum() == p['n_pairs']
        q = 0
        for r, n in rows.tolist():
            assert owner.setdefault(r, s) == s
            assert groups[q:q + n] == sorted(set(groups[q:q + n]))
            for j in range(q, q + n):
                seen += [(32 * groups[j] + i, 32 * r + int(m)) for i, m in enumerate(masks[j]) if m != 255]
            q += n
    assert sorted(seen) == list(enumerate(ids.tolist()))


def test_work_is_level_at_the_real_size():
    ids, _, _ = data(151936, 32, 2048)
    units, splits = kernel.layout(110, 128)
    _, plan = kernel.schedule(ids, splits)
    work = [kernel.ROW_COST * p['n_rows'] + p['n_pairs'] for p in plan]
    assert units * splits == 108 and min(work) > 0
    assert max(work) < 1.1 * np.mean(work)


@pytest.mark.parametrize('cores,width', [(110, 128), (130, 128), (110, 4), (110, 8), (110, 3), (1, 4), (3, 2)])
def test_every_row_and_column_has_one_core(cores, width):
    ids, _, _ = data(2048, 32, 256)
    units, splits = kernel.layout(cores, width)
    pages, plan = kernel.schedule(ids, splits)
    work = kernel.core_args(plan, units, width // units, 1, 2, 3)
    assert units * (width // units) == width and len({i for i, *_ in work}) == len(work)
    assert max(i for i, *_ in work) < cores
    seen = []
    for _, reader, compute, writer in work:
        assert reader[3:6] == writer[2:5] and compute == [reader[5], reader[8]]
        rows = pages[reader[4]:].reshape(-1)[:2 * reader[5]:2].tolist()
        seen += [(r, h) for r in rows for h in range(reader[3], reader[3] + width // units)]
    assert sorted(seen) == [(r, h) for r in np.unique(ids >> 5).tolist() for h in range(width)]


def test_buffers_hold_the_largest_schedule():
    sizes = kernel.cb_sizes(2048)
    assert all(total % page == 0 for total, page in sizes.values())
    assert sum(total for total, _ in sizes.values()) < kernel.L1_LIMIT
    ids = np.arange(2048, dtype=np.uint32) * 32           # every token has its own tile row
    _, (p,) = kernel.schedule(ids, 1)
    assert p['n_rows'] == p['n_pairs'] == 2048
    assert p['n_rows'] * 8 <= sizes[kernel.CB_ROWS][0] and p['n_pairs'] * 32 <= sizes[kernel.CB_MASK][0]
    assert p['n_pairs'] * 4 <= sizes[kernel.CB_GROUPS][0]
