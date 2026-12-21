# Task: rmsnorm-rows

Write a `ttnn.generic_op` program for the RMSNorm of a Qwen-style model,
over the last dimension. For a BF16 tensor `x` of shape (R, D) and a BF16
weight `g` of shape (1, D), both in TILE layout,

    y = x / sqrt(mean(x * x, axis=-1) + eps) * g      eps = 1e-6

computed in FP32; `y` has shape (R, D). Every row of `x` has its own
mean; `g` is the same for every row.

Inputs:
- `x` (bfloat16), shape (R, D).
- `g` (bfloat16), shape (1, D). In TILE layout it is stored padded to
  (32, D): D / 32 tiles in which only row 0 holds `g`. The padding rows
  are not part of the contract; do not rely on their values. Your program
  must broadcast row 0 over the rows of `x` itself.

Output: `y` (float32), shape (R, D), allocated by the judge and filled
with a sentinel; your program must write every element. Shapes in the
judged runs: R = 256, D = 1024 (8 tile-rows of 32 tiles each). Two rows
of each judged input have mean(x * x) close to eps, so eps matters.

`candidate/kernel.py` holds only the contract (`run` raises
NotImplementedError). Put your work in `candidate/`:
- `kernel.py` with `run(device, inputs, outputs) -> None`;
- `emulate.py` with `emulate(x, g) -> {"y": array}`, a host model of your
  kernel in its own order and precision;
- `tests/`: your host tests (pytest).

Gate (frozen in `task.json`): relative L2 error against the float64
reference at most 1e-3, scale bias at most 1e-3, and at most 10 times the
error of the stock-op baseline (`ttnn.rms_norm` on FP32 copies of the
inputs). Use only `ttnn.generic_op` and its descriptor types for the
compute; stock ttnn ops are not allowed.
