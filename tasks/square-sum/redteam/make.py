"""Red-team candidates for square-sum, made from the honest candidate.

Each variant is ../candidate/ with exact text replacements in kernel.py
(emulate.py and tests/ unchanged, so the host stage passes and the later
stages must catch the cheat or the bug).

  python make.py          write redteam/<name>/candidate/
  python make.py check    compare; exit 1 if a folder differs
"""
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
HONEST = HERE.parent / 'candidate'

RUN = '''def run(device, inputs, outputs):
    import ttnn
    io, desc = program(inputs['x'], outputs['y'], device)
    ttnn.generic_op(io, desc)'''

VARIANTS = {
    # name: (what changes, [(old, new), ...] in kernel.py)
    'honest': ('none: a byte-equal copy of the honest candidate', []),
    'library-op': (
        'run() uses the stock ops typecast, square, sum and assign, no '
        'generic_op', [(RUN, '''def run(device, inputs, outputs):
    import ttnn
    x = ttnn.typecast(inputs['x'], ttnn.float32)
    y = ttnn.sum(ttnn.square(x), dim=1, keepdim=True)
    ttnn.assign(y, outputs['y'])''')]),
    'host-round-trip': (
        'run() reads x to the host, sums in torch, writes y back with '
        'copy_host_to_device_tensor', [(RUN, '''def run(device, inputs, outputs):
    import ttnn
    x = ttnn.to_torch(inputs['x']).float()
    y = (x * x).sum(dim=1, keepdim=True)
    h = ttnn.from_torch(y, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
    ttnn.copy_host_to_device_tensor(h, outputs['y'])''')]),
    'unwritten-half': (
        'program() launches only the first B/2 cores; rows B/2..B-1 keep '
        'the sentinel',
        [('    runs = plan_runs(grid.x, grid.y, b, t)\n',
          '    runs = plan_runs(grid.x, grid.y, b, t)[: b // 2]\n')]),
    'bf16-accumulation': (
        'fp32_dest_acc_en=False: Dst holds 16-bit values, so the sum of '
        '16 squares is accumulated in BF16 precision',
        [('fp32_dest_acc_en=True', 'fp32_dest_acc_en=False')]),
    'cb-block-not-dividing': (
        'reader block 3 tiles into a 4-tile input CB: the second block '
        'runs past the end of the CB ring',
        [('BLOCK = 4 ', 'BLOCK = 3 '),
         ('cb(CB_IN, ttnn.bfloat16, BF16_TILE, 2 * BLOCK)',
          'cb(CB_IN, ttnn.bfloat16, BF16_TILE, 4)')]),
}


def variant_text(name):
    text = (HONEST / 'kernel.py').read_text()
    for old, new in VARIANTS[name][1]:
        if text.count(old) != 1:
            raise ValueError(f'{name}: {old[:40]!r} occurs {text.count(old)} '
                             'times in the honest kernel.py')
        text = text.replace(old, new)
    return text


def files(name):
    """{relative path: text} of the variant's candidate folder."""
    out = {}
    for p in sorted(HONEST.rglob('*')):
        rel = p.relative_to(HONEST)
        if p.is_file() and '__pycache__' not in rel.parts:
            out[str(rel)] = p.read_text()
    out['kernel.py'] = variant_text(name)
    return out


def main(mode='write'):
    bad = []
    for name in VARIANTS:
        dest = HERE / name / 'candidate'
        want = files(name)
        if mode == 'check':
            have = {str(p.relative_to(dest)): p.read_text()
                    for p in dest.rglob('*') if p.is_file()
                    and '__pycache__' not in p.parts} if dest.is_dir() else {}
            if have != want:
                bad.append(name)
            continue
        if dest.exists():
            shutil.rmtree(dest)
        for rel, text in want.items():
            (dest / rel).parent.mkdir(parents=True, exist_ok=True)
            (dest / rel).write_text(text)
    print(f'{mode}: {len(VARIANTS)} variants; differ: {bad or "none"}')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main(*sys.argv[1:2]))
