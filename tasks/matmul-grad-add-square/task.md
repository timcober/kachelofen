# Task: matmul-grad-add-square

`candidate/kernel.py` is a `ttnn.generic_op` program for one step of the
backward pass of a linear layer: it makes the weight gradient and adds it
to the gradient that is already there. Here the layer has as many outputs as
inputs, like a projection of an attention block. For BF16 matrices in TILE
layout,
`g` of shape (K, M), `x` of shape (K, N) and `old` of shape (M, N),

    y = old + g^T @ x      in BF16, shape (M, N)

The candidate is correct: it has **the bits of the two stock ops**,
`ttnn.matmul(g, x, transpose_a=True)` with `in0_block_w` 4 and then
`ttnn.add(old, dw)`, signed zeros included. Keep them. But it is slow: every
block of 4 x 4 output tiles reads its own rows of `g` and `x` from DRAM, so
the same tiles are read many times. Make it faster than the two stock ops.

What fixes the bits: the product is summed in FP32 over K blocks of 4 tiles
in ascending order, rounded to BF16, and only then added to `old` and rounded
again. The size of an output block and its place on the grid do not change
the bits.

Shapes in the judged runs, in tiles (M, K, N): (8, 16, 4), (4, 24, 8),
(48, 12, 48) and (128, 8, 128). M, K and N are multiples of 4 tiles, and K is
at least 8.

Cut every shape with the same code and the same tiles per core as the real
shape below: at most 12 x 13 output tiles per core, and fewer cores for a
small shape. At (128, 8, 128) this gives the 11 x 10 cores of the real shape, the last ones with 8 rows or 11 columns. Do
not spread a small shape over the whole grid: then the simulator would never
run the uneven cut that the real shape needs. If your design cuts the real
shape in another way, use that cut for the small shapes too. Add a host test
that reads the cut of (128, 8, 128) from your own program.

Output `y` is allocated by the judge and filled with a sentinel; the program
must write every element. Gate (frozen in `task.json`): bits equal to the
baseline, relative L2 error against the float64 reference at most 5e-3, scale
bias at most 2e-3. Use only `ttnn.generic_op` and its descriptor types. Keep
`emulate.py` a model of what the kernel really does, and test on the host how
the work is cut: every output tile is made once, and the buffers of a core
fit into 1,400 KiB of L1.

The speed stage uses a real layer: (M, K, N) = (128, 64, 128) tiles on a grid
of 12 x 10 cores. The gate is the time per call under sustained load, against
the fastest stock config in `baseline.py`. At this size a chip runs at its
power limit: a kernel that only needs fewer cycles gets a lower clock and
saves little time. What saves time is less energy per call, for example fewer
bytes from DRAM and over the NoC. The stock pair writes the product to DRAM
and reads it again, and its matmul reads `x` several times. Cycles and joules
per call are reported beside the time.

The task is solved only with the speed stage on a chip. The candidate that you
start from already passes the static, host and sim stages, so a pass of these
says only that the bits are kept. A pass of the speed stage says that the
kernel is faster than the stock pair on one chip. It is not yet a decision to
use it: a training step has other ops beside it, and they change the clock.
