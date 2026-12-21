# The decision ladder: write as little new kernel code as possible

Take the lowest rung that meets the goal. Every rung up costs more code,
more tests and more ways to be silently wrong. Record which rung the
component ended on; it is the most useful single fact for the next person.

| Rung | What | Typical example |
|---|---|---|
| KR-0 | An existing TT-NN or ttml op, as is | linear, GELU, embedding, cross-entropy, AdamW |
| KR-1 | A configuration of an existing op: compute kernel config (math fidelity, `fp32_dest_acc_en`, `packer_l1_acc`), layout, memory config, matmul program config, fused activation | an FP32 mean with HiFi4 and FP32 accumulation instead of a BF16 one; an explicit matmul program config instead of the auto one |
| KR-2 | Algebra or a composite of existing ops that avoids a missing kernel | a modulation folded into the norm's gamma and beta; a scatter replaced by a fixed offset plus a per-row weight |
| KR-2p | A small patch to an existing op in tt-metal (a flag, an accumulator format, a work split) | a non-causal switch for SDPA; an FP32 accumulator in an embedding backward |
| KR-3 | A kernel in a higher-level kernel language (TT-Lang), where it fits | check its current state first: backward support, masking, numerics model |
| KR-4 | A new Metalium program: `ttnn.generic_op` from Python, or a new op in tt-metal / ttml | a fused optimizer step; a fused norm backward; a recurrence kernel |

## How to search the lower rungs

1. Search the pinned source, not memory: `ttnn/cpp/ttnn/operations/`
   (including `experimental/`), `tt-train/sources/ttml/ops/` and
   `tt-train/sources/ttml/metal/ops/`, and their tests. Op names lie;
   read what the op computes at the pin (its compute kernel and its
   program factory).
2. Search the model directories (`models/`): a demo model may already
   implement the component as a composite or a custom op.
3. Search open issues and pull requests for the op name. A PR is a
   hypothesis, not proof for the user's pin.
4. Confirm which program factory runs at the pin (an op may keep a legacy
   and a current path), which axis it splits work over, and how many
   cores it gets at your shape: read the core-count column of the ops
   report. Check whether a reshape puts all work on one core.
5. Measure an existing reduction's error against float64 before building
   on it (`numerics.md` §3); some are several BF16 steps off.

## KR-1 in practice: matmul and memory configs

- **Sweep explicit matmul program configs on the real shapes** before
  writing a kernel: `per_core_M/N`, `in0_block_w`, `out_subblock_h/w`
  (they must divide the shape; the subblock must fit Dst), with the auto
  config as one arm. Keep auto where it wins. Changing
  `in0_block_w` changes output bits (`numerics.md` §3).
- **Tune the backward matmuls too.** Input-gradient and weight-gradient
  matmuls can use different configs from the forward pass.
- **Small M (decode, M ≤ 32):** try the DRAM-sharded matmul program
  config and include layout conversions (`performance.md` §2).
- **L1 sharding between ops** pays only when a whole chain's activations
  fit in the device's total L1 next to everything else; otherwise fusing
  the chain saves the same DRAM round trips more simply.

## Before climbing above KR-2: the Amdahl check

1. Profile the whole step (device profiler, or Tracy plus the ops report),
   not the operator alone.
2. Find the component's share s of the step time on the critical path,
   from the unprofiled step (a removal experiment or a slope fit). With
   asynchronous dispatch wall ≈ max(host, device): device time hidden
   behind a host-bound step, or host time behind a device-bound one, has
   s ≈ 0.
3. A kernel speed-up k gives a step speed-up of 1 / ((1 − s) + s / k).
   Write that number down. If it does not clear the user's goal, stop and
   explain which other work dominates the step.
4. A missing op (the component cannot run at all) skips this check: the
   goal is correctness first.
5. Among several candidates, rank by gap in seconds (measured time minus
   floor, `performance.md` §5), not by share.

## When a new kernel is the right call

- The component does not exist (a new recurrence, a new attention
  variant, a fused backward that has no composite).
- A composite is correct but memory- or launch-bound in a way a fusion
  removes (several passes over the same tensor; many small programs).
- An existing op is numerically wrong for the use (BF16 accumulation of
  many contributions) and a patch would be larger than a new program.

Take every config that the stock op takes as an argument of your program
(math fidelity, FP32 accumulation, block width), with the stock default.
Then one host test can show that the default builds the same program as
before, and a second fidelity needs no second kernel text and no rebuild
of the library. A program with the fidelity written into its text had to
be copied and edited by hand for each run at another fidelity.

Do not fuse when the fusion breaks a tuned matmul's blocking, forces
recompute in backward that costs more than the saved traffic, serialises
parallel work, or saves less than one program's fixed cost. Find the bound
first: an op already at its copy floor gains from fusion only the passes
it removes (`performance.md` §5).

For KR-2p patches, grep every program factory and kernel variant of the
op (unicast, multicast, 1D, 2D, sharded); a fix to one constructor left
the same assert in both multicast variants (`pitfalls.md` 28).

For KR-3, check before choosing a higher-level kernel language that it
has a backward path, the masking and log ops you need, and a simulator
that models fidelity and TF32; a functional simulator that promotes to
FP32 cannot validate numerics.

Prototype as `ttnn.generic_op` first. It needs no tt-metal build, so the
iteration loop is a Python edit and a JIT compile. Move the kernel into
tt-metal (a device operation and program factory) only when it has to ship
as an op or needs C++-side features.
