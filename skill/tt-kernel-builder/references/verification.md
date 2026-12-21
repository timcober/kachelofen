# Verification: what counts as correct

Recommended, not enforced. Every check below exists because its absence
once let a wrong kernel through. If the user skips one, list it under
"Unverified" in the final report. How to design each test so that it can
fail (constants, plants, gate statistics, invariants, state audits) is in
`test-design.md`.

## Contents
1. Reference, emulation, device: three implementations
2. Setting a tolerance
3. Positive and negative controls (planted faults)
4. Adversarial inputs
5. Whole-output checks
6. Proving the path ran
7. Determinism
8. Gradients and the training step
9. Strong baselines

## 1. Reference, emulation, device

- **Reference.** The PyTorch function, run in float64 where possible,
  deterministic (no atomic scatter-adds; use gather/embedding forms), with
  fixed inputs saved to a file and hashed. Run it twice at the full size,
  not only at unit-test sizes: multi-threaded reductions switch on above a
  size threshold (`test-design.md` §7).
- **Emulation.** numpy, in the kernel's order of operations, rounding where
  the hardware rounds (see `numerics.md`): BF16 at every store, the
  matrix unit's input truncation at the chosen fidelity, FP32 or BF16 Dst,
  the per-tile and per-core reduction order, the packer's rounding. The
  emulation is the kernel's specification. Write it before the kernel.
- **Device.** The kernel.

Compare emulation against reference to learn how much error the design
itself costs. Compare device against emulation to find bugs: here you
expect bit equality, or a tiny, explained difference.

When the device disagrees with the emulation, fix the emulation's model of
the hardware or find the kernel bug. Reproducing a device error bit for
bit on the host is the strongest diagnosis there is; a fix without a
mechanism is a guess.

## 2. Setting a tolerance

- Derive it from emulation against reference on inputs drawn like the real
  ones, plus a second seed and a second shape set. Freeze it, with its
  basis, before the first device run. Never move it after seeing a result.
- Gate the **mean bias** (mean signed error against float64), not only the
  RMS or max error. Truncating arithmetic (lower matrix-unit fidelities
  truncate toward zero) and some rounding modes give a bias. On
  zero-mean data a scale error (every value 0.4 % too large) cancels in the
  mean signed error; gate the scale bias as well (the least-squares slope
  of actual on expected, minus 1; `compare.py` reports both).
- For summation-order changes, gate the error against float64 **relative to
  the old path's error** (ratio near 1), plus a loose relative L2 between
  the paths. Never a per-element ulp bound: cancelling sums move
  near-zero elements by many ulps.
- For BF16 outputs, count differing elements and their ulp distance; for
  FP32 quantities use symmetric relative differences.
- A tolerance that a planted fault cannot exceed is not a test (section 3).
- Judge a replacement against float64 per tensor, not against the path it
  replaces, and pick the gate statistic for the output's shape: split
  peaked outputs, pool over fresh inputs, avoid PCC on near-flat outputs
  (`test-design.md` §3).

Use `scripts/compare.py` for the standard report (max/mean abs, mean
bias, relative L2, ulp histogram for BF16, sentinel count).

## 3. Positive and negative controls

For every gate:
- **Positive control:** the reference (or emulation) fed through the gate
  as if it were the device must pass.
- **Negative control:** a planted fault must fail it. Typical plants: swap
  two runtime args; off-by-one in a tile range; drop one rounding step in
  the emulation; skip `cb_pop_front`; use the wrong scalar; drop the last
  partial block.

Run plants with `scripts/plant_check.py`: it applies a text substitution to
a copy, runs the named test, and requires that test to fail. Set
`PYTHONDONTWRITEBYTECODE=1`: a same-size edit can otherwise run a stale
`.pyc`. A plant that does not fail its test means the test cannot see that
fault; fix the test, not the plant. On a device, plant value faults, not
protocol faults (those hang), and read the planted value back
(`test-design.md` §2).

## 4. Adversarial inputs

Not only the development fixture:
- shapes that are not multiples of 32 (padding paths), and the smallest
  shape (one tile, one core);
- tile counts that do not divide evenly over the cores (the second core
  group), and counts smaller than the core count;
- extreme magnitudes (large, tiny, mixed signs; values near BF16 overflow);
- heavily masked rows; repeated indices (an embedding row hit thousands of
  times);
- a second seed and shape set the kernel was not developed on. This guards
  against a kernel that fits its test;
- constants that are not exact in BF16, and a non-zero value for every
  optional term (`test-design.md` §1).

## 5. Whole-output checks

- Pre-fill the output with a sentinel (for example NaN or 3.0) and pass it
  as the output tensor; any tile the kernel never wrote keeps the
  sentinel. A partial write otherwise passes when the allocator hands out
  memory that happens to hold the right values.
- Compare every element, not samples. A legal config once returned garbage
  for some tiles without an error.

## 6. Proving the path ran

- The JIT cache keeps every compiled kernel with its generated headers
  (`defines_generated.h`, `chlkc_descriptors.h` with `DST_SYNC_MODE` and
  `DST_ACCUM_MODE`). Read them to confirm the variant, the Dst mode and the
  formats you intended.
- Count calls: a wrapper that falls back to an existing op on some shapes
  must report how often each path ran.
- Switches read from environment variables at program creation, and not
  part of the program hash, need one process per arm.

## 7. Determinism

Run the same input twice in fresh processes and compare bits. Do not
assume it; some ops have been reported non-deterministic. Same build, same
mesh and same inputs gave bit-identical results on every replica, so bit
equality is a usable check. A few calls do not prove long-run
reproducibility (`test-design.md` §6).

## 8. Gradients and the training step

- Compare every gradient against the reference's autograd, not the loss.
  A plausible loss curve has hidden several defects at once.
- Then one full training step against a step fixture: parameter updates
  and optimizer state, not only the loss.
- Model the storage precision of what you compare: if parameters are
  stored in BF16, the expected value is bf16(bf16(w0) + δ), not w0 + δ.

## 9. Strong baselines

A speed-up is measured against the best existing implementation in its
best configuration (KR-0/KR-1), never against a weak one. Published agent
kernels lost most of their claimed speed-ups under strict evaluation for
exactly this reason.
