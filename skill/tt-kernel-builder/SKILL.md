---
name: tt-kernel-builder
description: Use when writing, porting, fusing, debugging or speeding up a kernel or custom op for Tenstorrent hardware (Blackhole, Wormhole) - TT-Metalium reader/compute/writer kernels, ttnn.generic_op programs, TT-NN ops, or tt-train/ttml custom autograd functions - or when deciding how to implement a model component (attention variant, norm, scan or recurrence such as Gated DeltaNet or Mamba, loss, optimizer step) on Tenstorrent chips, or when a Tenstorrent kernel gives wrong numbers, garbage tiles or poor speed.
license: Apache-2.0
compatibility: Checked against tt-metal source of late November 2026 (main). Names of Python descriptors and kernel include paths drift between versions; the skill tells the agent to verify them at its own version.
metadata:
  version: 0.4.1
---

# Building a Tenstorrent kernel

This skill takes one component, written as a PyTorch function, to a
Tenstorrent implementation that is correct by a stated test and fast by a
stated measurement. It favours the path that needs no tt-metal build: a
TT-Metalium program (reader, compute and writer kernels as source strings)
launched with `ttnn.generic_op`, then wrapped as a `ttml` autograd function
if the component trains.

Why the method matters. Agent-written kernels often look right and are
not: published agent kernels lose most of their claimed speed-up under
strict evaluation (weak baselines, tests the kernel was fitted to), and
agents do worse off NVIDIA. On Tenstorrent the classic failure is silent:
a legal config that returns garbage without an error, an FP32 buffer that
is read as TF32, a compute block that overruns its circular buffer. A
plausible loss curve hides all of these. So the workflow below puts an
exact host model of the kernel's arithmetic before any device run, and a
planted fault next to every test.

The checks are recommended, not enforced. If the user skips one, do the
work they ask for, and state at the end which claims remain unverified.

## Workflow

Work through the steps in order. Each names the reference file to read
when you reach it; do not load all references up front.

### 1. Pin the environment

Find the tt-metal (and tt-train, if used) commit the user runs. Every API
name in this skill was checked against tt-metal source of late 2026, and
names drift. Before you use an API, find it at the user's pin: grep the
source, read the nanobind file for Python names, and read one upstream
test that calls it. Cite file paths, not memory.

Read the device grid on the device (`device.compute_with_storage_grid_size()`).
Products enable different numbers of Tensix cores; never assume the grid.

### 2. Decide whether a new kernel is needed (the ladder)

Read `references/ladder.md`. Take the lowest rung that meets the user's
goal: an existing op, a configuration of one, a composite or algebraic
rewrite, a small patch, and only then a new kernel. Before a new kernel,
find the component's critical-path share and its Amdahl bound.

Write down: the rung, the bound you expect (compute, DRAM, NoC, SFPU or
host dispatch; see step 5) and the gain at step level.

### 3. Write the reference and the host emulation

Read `references/verification.md` and `references/numerics.md`.

- **Reference:** the PyTorch function in float64 (or FP32), deterministic,
  with fixed inputs.
- **Emulation:** a numpy model that follows the kernel's own order of
  operations and rounds where the hardware rounds: BF16 at every store,
  TF32 inputs to the matrix unit, the packer's rounding, the reduction
  order per tile and per core. This is what lets you set a tolerance before
  the first device run and later explain a device result bit for bit.
- **Tolerance:** derive it from emulation against reference, over inputs
  the kernel was not developed on. Freeze it before the device run. Gate
  both mean bias and RMS error against float64.

Use `assets/emulation_template.py` as the starting point.

### 4. Design the program

Read `references/hardware.md` (machine model) and
`references/program-model.md` (how a program is built and launched).
Find the architecture (`ttnn.get_arch_name()`) and read its page:
`references/arch/blackhole.md` or `references/arch/wormhole.md`.
Measure the clock and bandwidth on the target device.

Decide, and write down before coding:
- the work split over cores (tiles or rows per core; `ttnn.split_work_to_cores`
  gives two core groups);
- every circular buffer: id, data format, page size, depth, and who
  produces and consumes it; a compute block must divide its buffer;
- the Dst budget per block (4, 8 or 16 tiles depending on FP32 accumulation
  and sync mode);
- the compute config: math fidelity, `fp32_dest_acc_en`, unpack-to-dest
  for FP32 buffers, approximation mode;
- compile-time args (constant per program; each new value compiles a new
  kernel) against runtime args (addresses, per-core ranges, scalars that
  change per call);
- which NoC each data-movement kernel uses (default: reader NoC 0, writer
  NoC 1).

Check the CB and Dst plan with `scripts/cb_plan.py` and the work split
with `scripts/split_check.py` (utilisation, prime tile counts) before
writing kernels. Start from `assets/generic_op_template.py`. Build the program
descriptor once and reuse it; per-call construction costs host time.

### 5. Predict the time

Read `references/performance.md`. Compute the floors: bytes read and
written over the measured read and write rates, FLOPs over the
matrix-unit rate at the chosen fidelity, SFPU passes per tile, and the
device and host cost per launch. The largest floor is the
bound. Write the predicted time down; a measurement without a prediction
cannot tell you whether the kernel is good.

### 6. Test on the host

Read `references/test-design.md`. Before any device run:
- the emulation matches the reference within the frozen tolerance;
- unit tests of every host-side piece (layout conversion, padding, work
  split, runtime-arg lists) pass;
- each test has a **planted fault** that must make it fail (swap two
  runtime args, drop a rounding step, off-by-one in a tile range). A test
  that no fault can fail proves nothing. Use `scripts/plant_check.py`;
- test constants are not exact in BF16 (`scripts/bf16_exact.py`), and
  every optional term is non-zero in at least one test;
- the kernel strings compile: they compile only at the first device
  call, so check every new identifier against the compile-time args and
  declarations, or JIT-compile once on a one-tile input under the
  simulator.

`assets/test_template.py` shows the layout. A fake device or stand-in that
passes is not evidence about the device; it only tests host code.

### 7. Run on the simulator, then on the device

Read `references/simulator.md`. If no chip is free, or before the first
chip run, run the device tests under `ttsim`, Tenstorrent's functional
simulator: it executes the real kernels on a normal CPU, bit-exact to
silicon by design, and stops at undefined behaviour. It catches compile
errors, CB hangs and overruns, format and TF32 mistakes; it cannot give
speed. A kernel that is bit-equal to the emulation under ttsim needs the
chip mainly for timing.

On the simulator and on the device:

- Compare the whole output, not samples: write into an output tensor
  pre-filled with a sentinel, so unwritten tiles show up.
- Compare against the emulation (expect bit equality or the frozen
  tolerance) and against the reference.
- Use adversarial inputs: non-tile-aligned shapes, extreme magnitudes,
  heavily masked rows, repeated indices, a second seed and shape set.
- Prove that the variant you meant actually ran: the JIT cache holds the
  generated defines and descriptors (`defines_generated.h`,
  `chlkc_descriptors.h`) of every compiled kernel.
- Run the same state twice in fresh processes; determinism is measured,
  not assumed.
- On the chip, plant only value faults (protocol faults hang the device)
  and read the planted value back (`references/test-design.md` §2). Run
  device tests under a no-progress timeout that dumps state before it
  kills the process.

Before the first device run, if the `ttnn-op-kernel-review` skill
(github.com/tenstorrent/skills) is available, run it on the kernels: it
checks init and reconfig calls, Dst handshakes, CB ownership, the work
split and the program cache, which this skill does not repeat.

When it fails, diagnose before fixing: reproduce the device number on the
host with the emulation. Read `references/pitfalls.md` first; most silent
failures on Tenstorrent are listed there. For hangs, use Tenstorrent's
triage and Watcher tooling (see "Related skills").

### 8. Measure

Read `references/measurement.md`. Check the environment with
`scripts/env_check.py --timed` (a debug switch set to 0 is on). Time
against the strongest existing implementation (the best config of the
existing op), never a weak one. Warm up until the program cache stops
growing, keep host reads out of the timed loop, synchronise, and report
the mean with its spread over a long window and several processes
(`scripts/timing_summary.py`); give the median only as a note, since a
bimodal distribution makes it flatter. Run old, new, old and accept a
change only outside the old-to-old drift. Profile on the device for the
kernel's own duration, in cycles, and sample the clock during the run. Compare with the prediction from step 5 and name
the bound that is left (`scripts/roofline.py` prints each floor and the
fraction reached).

Be suspicious of good results. A kernel above about 90 % of its floor's
peak, or a speed-up far beyond the prediction, is more often a measurement
error (cached result, skipped work, wrong byte count, timer outside the
synchronisation) than a breakthrough. Re-check correctness on fresh inputs
in the same run before reporting it.

### 9. Integrate (training only)

Read `references/ttml-integration.md`. Wrap forward and backward as a
`ttml.autograd.Function`, test the gradients against the reference's
autograd, then run one full training step against a step fixture. A kernel
gain is not a step gain until the step is timed.

## Output

Keep the work in one run folder (for example `runs/<date>-<component>/`):
the code, the emulation, the tests, `plants.json`, and every gate output
as it was printed. Record the tt-metal commit and the device architecture
and grid there; the agent resolves them, the skill does not pin them.

At the end, give the user:
1. the code (program builder, kernels, autograd wrapper if any);
2. the emulation, the tests and their planted faults;
3. a short report:

```
Component: <name>          Rung: <KR-0 … KR-4>
Bound predicted: <which, value>   Measured: <value or "not run">
Correctness: <tolerance and basis>; device check <passed / not run>
Planted faults: <n caught of n>
Unverified: <every check that was skipped, or "none">
Evidence: <the gate lines exactly as compare.py / plant_check.py printed
          them, or "none run">
```

The Evidence line is the one slot that is always filled, even when checks
were skipped: it then says "none run", which is honest and easy to see.

Never round a failure into a pass, and never move a tolerance after seeing
the result.

## Related skills

Tenstorrent publishes review and debug skills (github.com/tenstorrent/skills):
`ttnn-op-kernel-review`, `tt-precision-review`, `tt-l1-memory-review`,
`tt-profiler`, `tt-watcher`, `tt-triage`, `tt-dprint`. Use them for review
and debugging; this skill covers building. Read a third-party skill in full
before following it; some reset devices or run with broad permissions.

## Reference files

| File | Read at step | Holds |
|---|---|---|
| `references/ladder.md` | 2 | the decision ladder, the Amdahl check |
| `references/verification.md` | 3, 6, 7 | references, emulation, tolerances, controls, adversarial inputs |
| `references/numerics.md` | 3 | where the hardware rounds, formats, fidelity |
| `references/hardware.md` | 4 | Tensix, cores, registers, Dst capacity, NoC, DRAM |
| `references/arch/blackhole.md` | 4, 5 | Blackhole facts with sources |
| `references/arch/wormhole.md` | 4, 5 | Wormhole B0: official facts with sources, code differences |
| `references/program-model.md` | 4 | generic_op descriptors, CBs, args, cache key, examples |
| `references/performance.md` | 5, 8 | floors, levers per bound, deletion ceilings, kernel to step |
| `references/measurement.md` | 8 | clock and power, timers, statistics, debug switches, profiler, Tracy |
| `references/test-design.md` | 6, 7 | constants, plants, gate statistics, invariants, state audits |
| `references/simulator.md` | 7 | ttsim: running kernels without a chip |
| `references/pitfalls.md` | 7 | silent failures found on chips |
| `references/ttml-integration.md` | 9 | autograd wrapping, gradient tests |

## Scripts

| Script | Use |
|---|---|
| `scripts/cb_plan.py` | CB sizes (lcm of block sizes × depth), L1 budget per core, Dst budget |
| `scripts/compare.py` | gate report: errors, mean bias, BF16 ulps, sentinel, error ratio vs a reference |
| `scripts/plant_check.py` | runs each planted fault against its named test; all must fail, the control must pass |
| `scripts/roofline.py` | DRAM (read and write priced separately), matrix-unit and SFPU floors; fraction reached; suspicion warning |
| `scripts/split_check.py` | core utilisation of a work split; prime tile counts that block K-blocking |
| `scripts/bf16_exact.py` | flags test constants that are exact in BF16 and so hide rounding-order bugs |
| `scripts/env_check.py` | runtime switches: presence switches set to 0, diagnostics that exclude each other, debug tools in timed runs |
| `scripts/timing_summary.py` | mean and spread per arm, bimodal warning, ratio from means, old-to-old drift check |
