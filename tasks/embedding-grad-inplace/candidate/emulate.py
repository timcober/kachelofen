"""Host model of the kernel: it walks the kernel's own schedule, one split at a
time, and rounds where the kernel rounds."""
import numpy as np

import kernel


def _flush(bits16):
    """BF16 bit patterns with exponent 0 become a zero of the same sign."""
    return np.where((bits16 >> 7) & 0xFF == 0, bits16 & 0x8000, bits16)


def to_bf16(v, ties):
    """FP32 to BF16, nearest. ties: 'even' (SFPU typecast) or 'away' (packer)."""
    u = np.ascontiguousarray(v, np.float32).view(np.uint32).astype(np.uint64)
    low, high = u & 0xFFFF, u >> 16
    up = low > 0x8000 if ties == 'even' else low >= 0x8000
    tie = (low == 0x8000) & (high & 1 == 1) if ties == 'even' else False
    return (_flush(high + (up | tie)) << 16).astype(np.uint32).view(np.float32).reshape(np.shape(v))


def emulate(ids, de, held, splits=27):
    ids = np.asarray(ids).reshape(-1)
    de = np.asarray(de, np.float32)
    y = np.array(held, np.float32)
    table, grad = y.reshape(-1, y.shape[-1]), de.reshape(-1, de.shape[-1])
    pages, plan = kernel.schedule(ids, splits)
    for p in plan:
        rows = pages[p['rows_page']:].reshape(-1)[:2 * p['n_rows']].reshape(-1, 2)
        groups = pages[p['groups_page']:].reshape(-1)[:p['n_pairs']]
        masks = np.ascontiguousarray(pages[p['mask_page']:]).view(np.uint8).reshape(-1, 32)[:p['n_pairs']]
        q = 0
        for r, n in rows.tolist():
            total = np.zeros((32, table.shape[1]), np.float32)
            for j in range(q, q + n):
                for lane, target in enumerate(masks[j].tolist()):
                    if target != 255:
                        total[target] += grad[32 * int(groups[j]) + lane]
            q += n
            part = table[32 * r:32 * r + 32]
            part[:] = to_bf16(part + to_bf16(total, 'even'), 'away')
    return {'y': y}
