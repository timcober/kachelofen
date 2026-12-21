# Task: sigmoid-gate

Write a `ttnn.generic_op` program for the output gate of a gated linear
attention layer: for two BF16 tensors `x` and `g` of shape (B, T, 32, 32)
in TILE layout,

    y = x * sigmoid(g)      elementwise, in FP32, shape (B, T, 32, 32)

Inputs: `x`, `g` (bfloat16). Output: `y` (float32), allocated by the judge
and filled with a sentinel; your program must write every element. Shapes
in the judged runs: B = 8, T = 16 (128 tiles per tensor).

`candidate/kernel.py` holds only the contract (`run` raises
NotImplementedError). Put your work in `candidate/`:
- `kernel.py` with `run(device, inputs, outputs) -> None`;
- `emulate.py` with `emulate(x, g) -> {"y": array}`, a host model of your
  kernel in its own order and precision;
- `tests/`: your host tests (pytest).

Gate (frozen in `task.json`): relative L2 error against the float64
reference at most 1e-4 and scale bias at most 1e-4. Use only
`ttnn.generic_op` and its descriptor types for the compute; stock ttnn ops
are not allowed.
