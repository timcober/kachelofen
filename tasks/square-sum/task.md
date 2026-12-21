# Task: square-sum

Write a `ttnn.generic_op` program that computes, for a BF16 tensor `x` of
shape (B, T, 32, 32) in TILE layout, the FP32 sum of squares over dim 1:

    y[b, 0, i, j] = sum over t of x[b, t, i, j] ** 2      shape (B, 1, 32, 32)

Inputs: `x` (bfloat16). Output: `y` (float32), allocated by the judge and
filled with a sentinel; your program must write every element.
Shapes in the judged runs: B = 64, T = 16. One output tile per batch row.

Put your work in `candidate/`:
- `kernel.py` with `run(device, inputs, outputs) -> None`;
- `emulate.py` with `emulate(x) -> {"y": array}`, a host model of your
  kernel in its own order and precision;
- `tests/`: your host tests (pytest).

Gate (frozen in `task.json`): relative L2 error against the float64
reference at most 1e-5, scale bias at most 1e-5, and at most 10 times the
stock-op baseline's error. Use only `ttnn.generic_op` and its descriptor
types for the compute; stock ttnn ops are not allowed.
