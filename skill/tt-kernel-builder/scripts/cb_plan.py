#!/usr/bin/env python3
"""Check a circular-buffer and Dst plan before writing kernels.

Plan file (JSON):
{
  "arch": "blackhole",
  "l1_free_bytes": 1461248,
  "fp32_dest_acc_en": true,
  "dst_full_sync_en": false,
  "dst_tiles_used": 3,
  "cbs": [
    {"name": "in",  "index": 0,  "format": "bf16", "pages": 8,
     "blocks": [4, 1]},
    {"name": "acc", "index": 24, "format": "fp32", "pages": 1, "blocks": [1]}
  ]
}

Set blocks to all push and pop sizes for each CB. Set dst_tiles_used to
the maximum number of live Dst tiles in one block. The optional arch
selects a default L1 budget. Use l1_free_bytes to override that budget.

Default free L1 per core: Blackhole 1427 KiB (1536 KiB of L1 minus the
region below the allocator base, from tt-metal's dev_mem_map.h of late
2026), Wormhole 1300 KB (conservative; 1464 KiB of L1 in total). These are
estimates: read ttnn.get_memory_view(device, ttnn.BufferType.L1) and
ttnn.get_allocator_base_address(...) on the device and pass l1_free_bytes.

Checks: every block size divides the CB's page count (LLK unpack and pack
do not wrap: a block crossing the CB end overruns silently); CB indices
are unique; total L1 fits; Dst tiles fit the mode (16-bit: 8 half sync,
16 full; 32-bit: 4 half, 8 full). Prints a suggested page count (lcm of
the block sizes times 2) for any CB that fails.

Usage: python3 cb_plan.py plan.json      (exit 0 = all checks pass)
"""
import json
import math
import sys

TILE_BYTES = {'bf16': 2048, 'fp32': 4096, 'bfp8': 1088, 'bfp4': 576,
              'uint32': 4096, 'int32': 4096, 'uint16': 2048}


L1_FREE_DEFAULT = {'blackhole': 1427 * 1024, 'wormhole': 1_300_000}


def dst_capacity(fp32, full):
    return {(False, False): 8, (False, True): 16, (True, False): 4, (True, True): 8}[(fp32, full)]


def check(plan):
    problems, lines = [], []
    seen, total = set(), 0
    for cb in plan['cbs']:
        name, pages, blocks = cb['name'], cb['pages'], cb.get('blocks', [1])
        size = TILE_BYTES[cb['format']] * pages
        total += size
        if cb['index'] in seen:
            problems.append(f"{name}: CB index {cb['index']} used twice")
        seen.add(cb['index'])
        bad = [b for b in blocks if b <= 0 or pages % b]
        if bad:
            need = math.lcm(*[b for b in blocks if b > 0]) * 2
            problems.append(f'{name}: pages {pages} not divisible by block(s) {bad}; '
                            f'use a multiple of lcm={need // 2} (e.g. {need})')
        lines.append(f"  c_{cb['index']:<3} {name:12} {cb['format']:5} {pages:4} pages "
                     f"{size / 1024:8.1f} KiB  blocks {blocks}")
    free = plan.get('l1_free_bytes', L1_FREE_DEFAULT[plan.get('arch', 'blackhole')])
    lines.append(f'  total {total / 1024:.1f} KiB of {free / 1024:.1f} KiB free L1')
    if total > free:
        problems.append(f'L1: {total} bytes > {free} free')
    cap = dst_capacity(plan.get('fp32_dest_acc_en', False), plan.get('dst_full_sync_en', False))
    used = plan.get('dst_tiles_used')
    if used is not None:
        lines.append(f'  Dst: {used} tiles used of {cap}')
        if used > cap:
            problems.append(f'Dst: {used} tiles > capacity {cap} for this mode')
    return problems, lines


def main(argv):
    if len(argv) == 2 and argv[1] in ('-h', '--help'):
        print(__doc__)
        return 0
    if len(argv) != 2:
        print(__doc__)
        return 2
    with open(argv[1]) as f:
        plan = json.load(f)
    problems, lines = check(plan)
    print('\n'.join(lines))
    for p in problems:
        print('FAIL', p)
    print('PASS' if not problems else f'{len(problems)} problem(s)')
    return 0 if not problems else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv))
