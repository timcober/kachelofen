# Integrating a kernel into ttml (tt-train) autograd

Sources: `tt-train/sources/ttml/ttml/autograd/function.py` (the Python
`Function` class and its docstrings), `tt-train/sources/ttml/nanobind/nb_autograd.cpp`
(tensor methods), `tt-train/sources/ttml/ops/` and
`tt-train/sources/ttml/metal/ops/` (C++ ops with custom kernels). Check
names at the user's pin.

## Two routes

1. **Python `ttml.autograd.Function`** (start here). Forward and backward
   are Python static methods that issue ttnn calls, including
   `ttnn.generic_op` programs. No C++ build.
2. **C++ metal op** in `tt-train/sources/ttml/metal/ops/<op>/` (device
   operation, program factory, kernels) plus a `ttml/ops/*_op.cpp` that
   registers the backward with `autograd::add_backward_node`. Use it when
   the op ships with tt-train or the Python route is host-bound.

For a Python `Function`, check bit equality against the native calls.
Measure host dispatch and device time separately.

## The Python route

```python
import ttnn, ttml

class MyOp(ttml.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):                     # ttml autograd tensors in
        xv = x.get_value()                      # ttnn tensor (see precision)
        wv = w.get_value()
        y = my_forward_program(xv, wv)          # ttnn.generic_op(...)
        ctx.save_for_backward(x, w)             # or saved ttnn intermediates
        return y                                # ttnn tensor: auto-wrapped

    @staticmethod
    def backward(ctx, dy):                      # dy: ttnn tensor
        x, w = ctx.saved_tensors
        dx, dw = my_backward_program(x.get_value(), w.get_value(), dy)
        return dx, dw                           # one per tensor input, None allowed

y = MyOp.apply(x, w)
```

Rules from the class itself:
- Return ttnn tensors from `forward` for this route; they are wrapped as
  autograd tensors. Do not mix outputs from ttml autograd ops and raw ttnn
  ops in one forward: `apply` raises.
- `backward` returns one gradient per tensor input, in input order; `None`
  for inputs without gradient. Non-tensor arguments go on `ctx` as
  attributes.
- An output not used in the loss gets a zero gradient in backward.

## Precision of `get_value`

`Tensor.get_value(precision=PreferredPrecision.HALF)` is the default. An
FP32 tensor read that way comes back as BF16. Pass
`ttml.autograd.PreferredPrecision.FULL` (or `NATIVE`, the stored dtype)
wherever the kernel needs FP32 inputs, and test it: a fused op once failed
because a saved FP32 statistic came back as BF16. Save such statistics
(1/rms, log-sum-exp) in FP32 in the first place (`numerics.md` §3).

A FULL-precision read of a BF16 parameter can leave an FP32 copy resident
in DRAM until the next optimizer step; a restore check ran out of DRAM
this way. For checks that only need the stored value, read at `NATIVE`
precision.

Library tensors are usually rank 4 (`[1, 1, rows, cols]`). Reshape before
you reduce or compare with a rank-2 reference.

## Gradient semantics to respect

- ttml accumulates gradients into `.grad` (`add_grad`); the optimizer does
  not clear them. Training code must zero (or unset) gradients every step.
  A host fake that rebinds instead of accumulating hides double counting.
  Check whether the framework can unset gradients instead of zeroing them.
- Accumulate gradients across microbatches in FP32 (`numerics.md` §3).
- Gradients of broadcast inputs must be reduced back to the input's shape
  in your backward.
- If the op runs on a mesh with sharded or replicated tensors, check that
  the program runs per device on the right shard (`generic_op` accepts a
  mesh program descriptor; a single descriptor is used on every device).
  Use one mesh program over the device range, not one program per device
  (`program-model.md` §5).
- **Host reads on a mesh.** A read through the concatenating composer
  gathers every device's copy. Reduce with `keepdim=True` (rank-0 tensors
  cannot be concatenated), read a single device's copy of a replicated
  tensor, and read once per step.
- **Sharded parameters (FSDP).** Save the shard, or recompute in backward;
  never save the gathered parameter. The gathered buffer is freed after
  the forward, and a backward that read it failed on the device.
- **Backward matmuls** need their own program configs (`ladder.md` KR-1).

## Tests

1. Forward against the reference (float64) and the emulation.
2. Every gradient against the reference's autograd (`torch.autograd.grad`
   in float64), on the same inputs, with frozen tolerances. A loss curve is
   not a gradient test.
3. A gradient-check by finite differences on a tiny shape in float64 for
   the reference itself, if the reference's backward is hand-written.
4. One training step (forward, backward, optimizer) against a step
   fixture: parameter updates and optimizer state. Audit that the
   parameter hash changed and the optimizer moments are non-zero; finite
   losses and exit 0 once hid a model that never updated
   (`test-design.md` §6).
5. Planted faults: drop a term of dx; swap dx and dw; return a gradient of
   the wrong shape; read a saved FP32 value at HALF precision.
6. Count calls of the wrapped op per step to prove the new path ran, and
   compare the step time with the old path in the same run.
7. For a late divergence, replay from a checkpoint with forward-only and
   backward-only swaps (`test-design.md` §8).
