"""rmsnorm-rows: write this kernel.

Contract (see task.md):
    run(device, inputs, outputs) -> None
    inputs:  {"x": ttnn.Tensor, "g": ttnn.Tensor}, bfloat16, TILE layout,
             on the device; x has shape (R, D); g has shape (1, D), stored
             padded to (32, D): only row 0 holds g, the padding rows are
             not part of the contract
    outputs: {"y": ttnn.Tensor}, float32, TILE layout, shape (R, D), on the
             device, filled with a sentinel by the judge
    y = x / sqrt(mean(x * x, axis=-1) + 1e-6) * g, per row of x; every
    element of y must be written by a ttnn.generic_op program.
"""


def run(device, inputs, outputs):
    raise NotImplementedError('write the generic_op program')
