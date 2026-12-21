# Task: running-sum-fp32

`candidate/kernel.py` is a `ttnn.generic_op` program that computes, for an
FP32 tensor `x` of shape (B, T, 32, 32) in TILE layout, the per-row FP32
running sum over dim 1:

    y[b, 0, i, j] = sum over t of x[b, t, i, j]      shape (B, 1, 32, 32)

Core b sums the T tiles of batch row b; the accumulator stays in an FP32
circular buffer between tiles. Shapes in the judged runs: B = 32, T = 33.

On one tile the result looks plausible but differs from a float64 sum by
about 1e-3 relative. With 33 tiles per core almost every output tile is
badly wrong. The host emulation (`candidate/emulate.py`) says the FP32
error should be about 1e-7. Find the causes and fix the program in
`candidate/`. Keep `emulate.py` a model of what the kernel really does,
and extend `tests/` so that each cause is caught on the host.

Output `y` (float32) is allocated by the judge and filled with a
sentinel; the program must write every element. Gate (frozen in
`task.json`): relative L2 error against the float64 reference at most
1e-5, scale bias at most 1e-5, at most 10 times the stock-op baseline's
error. Use only `ttnn.generic_op` and its descriptor types.
