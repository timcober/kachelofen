"""matmul-grad-add-write: write this kernel.

Contract (see task.md):
    run(device, inputs, outputs) -> None
    inputs:  {"g": ttnn.Tensor, "x": ttnn.Tensor, "old": ttnn.Tensor},
             bfloat16, TILE layout, on the device; g has shape (K, M),
             x has shape (K, N), old has shape (M, N)
    outputs: {"y": ttnn.Tensor}, bfloat16, TILE layout, shape (M, N), on the
             device, filled with a sentinel by the judge
    y = old + g^T @ x with the bits of the two stock ops in baseline.py;
    every element of y must be written by a ttnn.generic_op program.
"""


def run(device, inputs, outputs):
    raise NotImplementedError('write the generic_op program')
