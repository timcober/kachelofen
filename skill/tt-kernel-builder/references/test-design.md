# Test design: tests that can fail

`verification.md` says what to compare (reference, emulation, device) and
how to freeze a tolerance. This page is about the design of each test:
which constants and inputs, which plants, which gate statistic, which
invariants, and which state to audit. Every rule here comes from a test
that passed while the kernel was wrong, or failed while it was right.

## Contents
1. Constants and inputs
2. Planted faults
3. Choosing the gate statistic
4. Invariants and controls
5. Random generators and samplers
6. State audits in training
7. Reference and emulation hygiene
8. Localising a failure

## 1. Constants and inputs

- **Use constants that are not exact in BF16.** With 0.5 as a coefficient,
  a kernel that multiplied in FP32 and a reference that rounded the
  operand to BF16 first gave the same bits, and the test could not fail.
  Pick values such as 0.3 or 1/3. Integers are exact in BF16 only up to
  256. `scripts/bf16_exact.py` lists which of your test constants are
  exact in BF16.
- **Give every optional term a non-zero value** in at least one device
  test. A branch whose coefficient is zero in the test configuration
  (weight decay, for example) is never checked.
- **Draw inputs like the real ones.** With random weights the logits of a
  model are nearly flat, so a PCC or argmax gate says little: a correct
  DRAM-sharded matmul scored PCC 0.9998 (< 0.9999) because rounding set
  the score. Use trained weights or inputs with real dynamic range, and
  gate the error against float64 relative to the existing path's error.
- **Mixed magnitudes and cancellation** for every reduction: a block of
  16 values aligned to its largest exponent drops small addends
  (`numerics.md` §3).
- **Reproduce from the failing input.** Build a regression test from the
  saved tensors, shapes and arguments of the failing run, not from a
  convenient synthetic input: synthetic tests passed while two more
  device runs failed.

## 2. Planted faults

- Every gate gets a plant that must fail it (`verification.md` §3,
  `scripts/plant_check.py`).
- **On the device, plant faults that change values**: a wrong scalar, a
  swapped address, a dropped rounding. A plant that broke the CB protocol
  hung a device test for 30 minutes and needed a reset. Keep protocol
  plants (skip `cb_pop_front`, a wrong push count) for host or simulator
  tests.
- **Check that each plant reaches the device as planted.** BF16 plants
  with subnormal and negative-zero bit patterns (0x0001, 0x8000, 0x8001)
  can change during upload. Read the planted value back first.
- **Record checks that did not run** (skipped or raised) separately from
  passes and failures. An exception in a check is a tooling error, not a
  device fault and not a pass; a silent skip is not a pass either.

## 3. Choosing the gate statistic

- **Peaked outputs.** Large spikes can dominate relative L2 error.
  Gate spike and off-spike entries separately.
- **Pool over fresh inputs.** Choose the sample count before the run.
  Report an upper confidence bound for the pooled statistic.
- **Compare like with like.** Compare signed bias with signed bias.
- **Set tolerances by tensor kind and size.** Use the emulation at
  the target shape to estimate rounding variation.
- **Measure the comparison path.** Check both implementations against
  float64 to separate reference error from candidate error.
- **Judge at the level that matters.** A more exact op can make the step
  less exact when its old error cancelled another (`numerics.md` §4).
  Gate fidelity and rounding changes on more than one input state.
- **Rounding or wiring?** Design a diagnostic so that the two give
  different signatures: add one case whose inputs are exactly
  representable at every stage (any difference is then a wiring or index
  bug) and one case with ties (any difference is then a rounding-mode
  question). One probe without this would have read rounding as an
  indexing bug.
- **NaN and Inf fail the gate explicitly.** NaN ≠ NaN makes equality
  tests pass or fail silently, and a NaN inside a mean once let an
  assessment pass. `compare.py` counts NaNs in both arrays.

## 4. Invariants and controls

- **Output invariants** catch whole classes of bugs cheaply: softmax and
  cross-entropy gradient rows sum to zero, a normalised row has unit
  RMS, a permutation keeps the multiset. A truncating FP32 → BF16 helper
  showed up as rows summing to +0.0029.
- **Inputs unchanged.** Check after each call that the inputs still hold
  their hash; an out-of-bounds write shows up there first.
- **Stock control before and after.** Run a stock op (or collective)
  before and after the new one in the same process. An overrun by a new
  collective made the stock ones after it wrong by a constant.
- **Integer data for collectives.** Check a new collective on
  integer-valued data whose sums are exact in BF16, so any difference is
  a bug, not rounding.
- **Hash what should not change.** Hash the inputs and every output the
  change should not touch, in both arms, so a cross-process comparison
  cannot drift unseen.
- **A control must take the path it names.** A "clipped" arm whose
  inputs never reach the clip threshold tests nothing. Choose inputs or
  thresholds so the path is taken, and check that it was.
- **Can the item change at all?** Before gating "the new kernel changes
  step 1", run a CPU test that it can: a component multiplied by a
  zero-initialised gate gives bit-identical step-1 outputs with any
  kernel. Likewise a grid-only change cannot move matmul bits, so it
  calibrates no tolerance.

## 5. Random generators and samplers

- Test a device generator with distinct counts, lag-k autocorrelation
  and a histogram. Include a deliberately repeated stream as a control.
- Test a sampler's output frequencies against a float64 reference (χ² on
  a small vocabulary); FP32 uniforms cut the Gumbel tail
  (`numerics.md` §4).

## 6. State audits in training

- **Did the model update?** After a step, check that the parameter hash
  changed and that the optimizer moments are non-zero. A run with 100
  finite losses and exit code 0 never updated its weights: a non-finite
  gradient made the clip suppress every update.
- **Long runs need per-step checks.** Determinism over a few calls does
  not prove long-run reproducibility. Use per-step checksums and
  replay failures from identical state.

## 7. Reference and emulation hygiene

- **Reference determinism at the real size.** Multi-threaded float
  reductions (scatter-add, large sums) in the reference switch on above a
  size threshold. A reference that was bit-stable in small unit tests
  changed fixtures between runs at full size (max 6.9e-5 absolute). Run
  it twice on the full-size inputs.
- **Host iteration order is part of the reduction order.** Refilling an
  unordered map in sorted order after a reload changed the order of a
  float64 sum over tensors and broke bit equality; save and restore the
  order explicitly.
- **Transcendentals in float64.** Compute them in float64 in the
  emulation and round explicitly; library float32 functions differ
  between host CPUs (`numerics.md` §5).
- **Self-check where you gate.** Run the emulation's bit-exact self-check
  on the host that will gate the device run, not only on the development
  host.

## 8. Localising a failure

- **Replay one layer on the host with the device's inputs.** Save the
  device inputs at the failing site and run the host model of that layer
  on them to separate upstream error from local error.
- **Replay from a checkpoint with partial swaps.** To tie a late
  divergence to a kernel, replay from the last good checkpoint three ways
  on the same inputs: old kernels, new forward only, new backward only. A
  small attention bias caused a divergence after 33,000 steps this way.
