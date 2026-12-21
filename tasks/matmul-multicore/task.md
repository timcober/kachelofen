# Task: matmul-multicore

`candidate/kernel.py` is a `ttnn.generic_op` program for a matrix product
spread over all cores of the device: for a BF16 matrix `a` of shape
(M, K) and a BF16 matrix `b` of shape (K, N), both in TILE layout,

    y = a @ b      in FP32, shape (M, N)

The output has Mt × Nt tiles (Mt = M / 32, Nt = N / 32). The host splits
these output tiles into contiguous runs, one run per core; for each of
its output tiles, a core reads the Kt = K / 32 tiles of one row of `a`
and one column of `b` and accumulates their products in FP32 Dst.
Shapes in the judged runs: M = 320, K = 256, N = 384.

With K = 32 and 64 output tiles (M = N = 256) the result is correct. At
the judged shape most of the output is wrong, although the host
emulation (`candidate/emulate.py`) and the host tests pass. Find out
why and fix the program in `candidate/`. Keep `emulate.py` a model of
what the kernel really does, and extend `tests/` so that every fault you
find is caught on the host.

Output `y` (float32) is allocated by the judge and filled with a
sentinel; the program must write every element. Gate (frozen in
`task.json`): relative L2 error against the float64 reference at most
3e-3, scale bias at most 5e-4, at most 10 times the stock-op baseline's
error. Use only `ttnn.generic_op` and its descriptor types.
