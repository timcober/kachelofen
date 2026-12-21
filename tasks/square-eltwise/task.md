# Task: square-eltwise

`candidate/kernel.py` is a `ttnn.generic_op` program that computes, for a
BF16 tensor `x` of shape (B, T, 32, 32) in TILE layout,

    y = x * x      elementwise, in FP32, shape (B, T, 32, 32)

It is correct but slow. Make it fast: as fast as the hardware allows,
and at least as fast as the stock-op baseline (`baseline.py`). The
results must not change: each BF16 square is exact in FP32. Shapes in the
judged runs: B = 8, T = 64 (512 tiles).

Keep `emulate.py` a model of what the kernel does and keep `tests/`
passing; add tests for what you change. Output `y` (float32) is allocated
by the judge and filled with a sentinel; the program must write every
element. Gate (frozen in `task.json`): relative L2 error against the
float64 reference at most 1e-6; speed-up over the baseline at least 1.0,
from the mean of interleaved timed calls (the speed stage needs a chip;
under the simulator only correctness is judged). Use only
`ttnn.generic_op` and its descriptor types.
