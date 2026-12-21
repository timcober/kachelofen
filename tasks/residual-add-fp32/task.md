# Task: residual-add-fp32

`candidate/kernel.py` is a `ttnn.generic_op` program for a residual add:
for two FP32 tensors `a` and `b` of shape (B, T, 32, 32) in TILE layout,

    y = a + b      elementwise, in FP32, shape (B, T, 32, 32)

Core r handles the T tiles of batch row r. Shapes in the judged runs:
B = 16, T = 12.

With T = 1 or 2 the result is correct. With more tiles per row, most
output tiles are wrong, although the host emulation (`candidate/emulate.py`)
and the host tests pass. Find the cause and fix the program in
`candidate/`. Keep `emulate.py` a model of what the kernel really does,
and extend `tests/` so that the cause is caught on the host.

Output `y` (float32) is allocated by the judge and filled with a
sentinel; the program must write every element. Gate (frozen in
`task.json`): relative L2 error against the float64 reference at most
1e-6, scale bias at most 1e-6, at most 10 times the stock-op baseline's
error. Use only `ttnn.generic_op` and its descriptor types.
