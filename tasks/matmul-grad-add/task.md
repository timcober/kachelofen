# Task: matmul-grad-add

`candidate/kernel.py` is a `ttnn.generic_op` program for one step of the
backward pass of a linear layer: it makes the weight gradient and adds it
to the gradient that is already there. For BF16 matrices in TILE layout,
`g` of shape (K, M), `x` of shape (K, N) and `old` of shape (M, N),

    y = old + g^T @ x      in BF16, shape (M, N)

It replaces two stock ops, `ttnn.matmul(g, x, transpose_a=True)` with
`in0_block_w` 4 and then `ttnn.add(old, dw)`. One op instead of two saves
a round trip of the product through DRAM. Shapes in the judged runs, in
tiles (M, K, N): (8, 16, 4), (4, 24, 8) and (48, 12, 48). M, K and N are
multiples of 4 tiles, and K is at least 8.

The training run around this kernel must not change. So `y` must have
**the bits of the two stock ops**, signed zeros included. The candidate
passes the error gate, its error is even smaller than that of the stock
ops, and its host tests pass. But about a third of its elements differ
from stock in the last bit. Find the cause and fix the program in
`candidate/`. Keep `emulate.py` a model of what the kernel really does,
and extend `tests/` so that the cause is caught on the host.

Output `y` is allocated by the judge and filled with a sentinel; the
program must write every element. Gate (frozen in `task.json`): bits equal
to the baseline, relative L2 error against the float64 reference at most
5e-3, scale bias at most 2e-3. Use only `ttnn.generic_op` and its
descriptor types.

The speed stage uses a real layer: (M, K, N) = (384, 64, 128) tiles. The
stock configs in `baseline.py` need a grid of 12 x 10 cores there. The gate
is the time per call under sustained load, against the fastest stock config.
At this size a chip runs at its power limit: a kernel that only needs fewer
cycles gets a lower clock and saves little time. What saves time is less
energy per call, for example fewer bytes from DRAM and over the NoC. Cycles
and joules per call are reported beside the time.
