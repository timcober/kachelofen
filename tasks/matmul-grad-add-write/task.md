# Task: matmul-grad-add-write

Write `candidate/kernel.py`: a `ttnn.generic_op` program for one step of the
backward pass of a linear layer. It makes the weight gradient and adds it to
the gradient that is already there. For BF16 matrices in TILE layout,
`g` of shape (K, M), `x` of shape (K, N) and `old` of shape (M, N),

    y = old + g^T @ x      in BF16, shape (M, N)

It replaces the two stock ops in `baseline.py`: `ttnn.matmul(g, x,
transpose_a=True)` and then `ttnn.add(old, dw)`. One op instead of two saves
a round trip of the product through DRAM.

The training run around this kernel must not change. So `y` must have
**the bits of the two stock ops**, signed zeros included. A program with a
smaller error than the stock ops does not pass, if its bits differ.

Shapes in the judged runs, in tiles (M, K, N): (8, 16, 4), (4, 24, 8),
(48, 12, 48) and (64, 12, 24). M, K and N are multiples of 4 tiles, and K is
at least 8. The third shape has more output tiles than one core can hold, so
the work must be cut over several cores.

Output `y` is allocated by the judge and filled with a sentinel; the program
must write every element. Gate (frozen in `task.json`): bits equal to the
baseline, relative L2 error against the float64 reference at most 5e-3, scale
bias at most 2e-3. Use only `ttnn.generic_op` and its descriptor types.

Write `candidate/emulate.py` as a model of what your kernel really does: the
order of its sums and of its roundings. Add host tests in `candidate/tests/`
for the emulation and for how the work is cut: every output tile is made
once, and the buffers of a core fit into 1,400 KiB of L1. Speed is not judged
in this task.
