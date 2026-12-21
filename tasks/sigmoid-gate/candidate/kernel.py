"""sigmoid-gate: write this kernel.

Contract (see task.md):
    run(device, inputs, outputs) -> None
    inputs:  {"x": ttnn.Tensor, "g": ttnn.Tensor}, bfloat16, TILE layout,
             shape (B, T, 32, 32), on the device
    outputs: {"y": ttnn.Tensor}, float32, TILE layout, same shape, on the
             device, filled with a sentinel by the judge
    y = x * sigmoid(g), elementwise; every element of y must be written
    by a ttnn.generic_op program.
"""


def run(device, inputs, outputs):
    raise NotImplementedError('write the generic_op program')
