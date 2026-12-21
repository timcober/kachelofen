# Performance: predict, then measure

Sources: tt-metal `tech_reports/GEMM_FLOPS/GEMM_FLOPS.md`,
`tech_reports/Saturating_DRAM_bandwidth/`, `tech_reports/MetalProfiler/`,
`tests/tt_metal/tt_metal/perf_microbenchmark/` (dispatch and op-to-op
goldens), `docs/source/tt-metalium/tools/` (device program profiler,
Tracy), and the `tt-profiler` skill (github.com/tenstorrent/skills).
See `measurement.md` for clocks, timers, profiling and statistics.

## Contents
1. Floors
2. Which floor binds, and what to do about it
3. Measurement rules
4. Profiling
5. Finding the bound and the gap
6. From kernel time to step time

## 1. Floors

Compute each for the kernel's real shapes. The largest is the bound.

| Floor | Formula | Notes |
|---|---|---|
| DRAM | bytes read over read rate + bytes written over write rate | Measure a copy kernel with the same streams and placement. |
| Matrix unit | FLOPs over (cores × FLOP per cycle at the fidelity × clock) | 4096 FLOP/cycle/core at LoFi on Blackhole, ÷2 HiFi2, ÷3 HiFi3, ÷4 HiFi4; fewer than 8 rows per pass lowers it |
| SFPU | tiles × passes per tile × cycles per pass, over cores × clock | count every SFPU op in the inner loop; transcendentals cost tens of instructions per lane-row, 32 lane-rows per tile; see the cost rules below |
| FPU eltwise | tiles × 1024 / (128 per cycle, ÷ fidelity for mul) | add/sub do not use fidelity |
| Per-tile overhead | tiles × (init + handshake cycles) | CB waits, Dst handshakes and op inits per tile; blocking k tiles per handshake divides it by k |
| Device dispatch | programs × device cost per program | upstream Blackhole goldens: 1.3–1.7 µs per program traced, 2.5–4 µs untraced, 9–17 µs with many kernel groups or runtime args, plus about 2 µs op-to-op; a kernel split into many small programs pays this per program |
| Host dispatch | programs per call × host cost per program | Measure enqueue time on the target mesh. |
| Collective | bytes over bus bandwidth plus latency | Sweep message size on the target topology. |

**Count bytes the way the kernel moves them**, at the padded tile shapes,
from every input and output, averaged over all calls. Include repeated
reads of K and V for each Q block, broadcasts and mask reads.

**Ridge point.** Arithmetic intensity (FLOP per DRAM byte) against the
ridge point (peak FLOP/s over DRAM bytes/s) tells you quickly whether a
kernel can be compute-bound at all. Recompute it for the fidelity you
plan: about 330 FLOP/B at BF16 HiFi4, 620 at HiFi2 and 1,220 for BFP8
LoFi on Blackhole. A GEMM at 450–650 FLOP/B is compute-bound at HiFi4 and
memory-bound at HiFi2, so lower fidelity gains less than its FLOP rate
suggests. Most elementwise, norm and optimizer kernels cannot be
compute-bound; their target is the DRAM floor.

**SFPU cost rules.** `v_if`/`v_else` executes both branches, so two large
branches cost about double. A float literal costs about 2 cycles to load
against 0 for a preloaded programmable constant. Each `*_tile_init`
reloads those constants, so keep inits out of inner loops. Price an init
before removing it. Include handshake time per tile when estimating
the cost of a partially occupied engine.

## 2. Which floor binds, and what to do about it

**DRAM-bound**
- Fewer bytes: fuse passes, keep intermediates in L1, smaller formats
  where the numerics allow.
- **Reuse in L1.** Keep an operand that an inner loop re-reads resident
  in L1 for its whole reuse span. Check reader stalls in the profiler.
- **Recompute instead of storing.** In a fused backward, recompute cheap
  intermediates from inputs you already read (the normalised activation
  from x and a saved FP32 1/rms) instead of storing them in the forward:
  one read instead of a write and a read.
- **Write in the consumer's layout.** Count conversion passes. For
  example, test a fused-heads output that avoids a separate concat.
- **L1 outputs.** Check that each live tensor fits alongside scratch
  space until its last consumer.
- **Placement.** Measure each NoC and direction. Compare contiguous
  and bank-local splits, then vary core count, page size and requests
  in flight independently. Include any resharding cost.
- **Decode-like matmuls** (M ≤ 32) can be weight-read-bound. Compare
  interleaved and DRAM-sharded layouts at equal precision.

**Compute-bound (matrix unit)**
- Larger in0 blocks, fewer reloads, multicast operand reuse, explicit
  program configs (`ladder.md` KR-1).
- Sweep packer L1 accumulation for K-blocked matmuls. Check whether
  small K blocks increase packer stalls.
- Estimate fidelity savings from the busy fraction of the math thread.
  Check numerical accuracy after each change.

**SFPU-bound**
- Count passes per tile, including constant fills. Test fused formulas
  over every BF16 input (`numerics.md` §2).
- For bit equality, preserve the order of operations and roundings.
- Overlap SFPU with FPU work.

**Overhead-bound**
- Block k tiles per handshake and per init; move per-tile scalar work off
  the RISC-V inner loop.
- Blocking only pays for the stages it blocks. Price the stages that must
  stay per tile to preserve summation order.

**Host-bound**
- Fewer, larger programs; cached descriptors (`program-model.md` §6).
- **Allocation is host time.** Allocate scratch, partial and output
  buffers once and reuse them when their lifetimes permit.
- **Limit host reads.** Defer loss and norm reads until the step ends.
- **Batch collectives.** Compare flat buckets with per-tensor calls.
  Pad buffers to tile and device multiples and measure the padding cost.
- **No data-dependent output shapes** (non-zero indices, compaction)
  inside a step: the host must read the shape back, a sync. Compute
  indices on the host where possible and use fixed-capacity, tile-padded
  buffers.
- **Trace capture** removes host dispatch where its rules hold: every
  program compiled before capture; no allocation or release during a
  replay; Python conditions and integer arguments frozen at capture; no
  host reads inside. Training steps usually allocate and cannot be
  traced, and an op whose scalars change per call (a learning rate)
  cannot be replayed unchanged. Measure the op-to-op gap before using
  trace. Warm up with exactly the arguments you will
  capture: the program cache key includes optional tensors such as a
  preallocated `output_tensor=`, so a warm-up without it fails capture
  with "This program is not yet in program cache". Check that replay
  outputs equal eager outputs bit for bit before reading a traced timing.

**Load imbalance**
- Busiest core over mean core. Split by work, not by count
  (`program-model.md` §7).
- **Skip fully masked tiles.** For block-structured attention masks,
  classify 32×32 tiles on the host into fully masked, fully open and
  mixed; pass per-row ranges of allowed key tiles as runtime args so the
  kernel skips masked tiles, and skip the mask read and add on fully open
  ones. Verify partial tiles separately.

## 3. Measurement rules

See `measurement.md` for details.

- **Strong baseline.** Time the best existing implementation in its best
  configuration, in the same process and run.
- **Warm-up.** Discard calls until the program cache stops growing
  (`device.num_program_cache_entries()`); the first call compiles.
- **Timer.** Wall time with `ttnn.synchronize_device(device)` around a
  batch of calls, no host reads inside; at least 10 rounds. Report the
  **mean and its spread** over a long window; give the median only as a
  side note. Time many calls per round for short kernels.
  Use `scripts/timing_summary.py`.
- **Device time.** Use the device profiler for the kernel's own duration,
  in cycles, converted at the clock sampled during the run.
- **Conditions.** Record the device clock under load, the host CPU
  frequency governor, other processes on the host and device, and the
  tt-metal commit. Compare only arms measured under the same conditions,
  preferably interleaved in one process, old–new–old.
- **Arms in separate processes** when a switch is read at program creation
  and not hashed.
- **Prediction first.** Write the predicted time and bound before the run;
  report measured against predicted. Give each prediction a bound from a
  formula and an estimate scaled from a measured neighbour. Investigate
  any miss above 2× in either direction (for speed-ups compare S − 1).
- **Check a scaling assumption on one chip first.** Before a large run at
  a new shape, time one step at that shape on one device.
- **Bandwidth probes.** Move several GiB per timed sample, and time an
  empty-work arm (one page per core) to estimate launch overhead.

## 4. Profiling

`measurement.md` §5–§7 has the tools and their traps: one diagnostic per
run, how to switch tools off, profiler buffer and trace limits, ops-report
columns that mislead, zones in an existing op without a rebuild, hardware
counters and Tracy. In short:

- Device profiler: `TT_METAL_DEVICE_PROFILER=1`, read the ops report CSV,
  dump after every step, fail on dropped markers.
- Custom zones in kernels (`DeviceZoneScopedN("name")`) around NoC
  barriers and CB waits separate reader, compute and writer time per core
  and show which one waits.
- Profiled runs are slower; read the observer overhead against an
  unprofiled run of the same build.
- For hangs and stalls use the Watcher and the triage tooling, not the
  profiler.

## 5. Finding the bound and the gap

- **Copy floor and compute-only arm.** Run a copy-only kernel with the
  kernel's own read/write streams, and the compute kernel with data
  movement disabled. Use these diagnostic arms only for timing.
- **Deletion ceilings.** Bound a lever before building it: copy the
  kernel, delete the work the lever would remove (the output is wrong by
  design), and time it against the unchanged kernel in the same process.
  Reads and compute can overlap. Remove each separately, then both.
  Verify the final implementation with the full correctness suite.
- **Per-core or DRAM?** When work units are fewer than cores, double the
  units: if time grows by ≤ 1.25×, the kernel is bound per core (a serial
  stream per row), not by DRAM, and saving passes will not help.
- **Fixed cost per call.** Time the workload at several batch sizes and
  fit wall = a + b·batch. The intercept a is the fixed cost per call
  (dispatch, syncs), the slope b the per-item device work; if a
  dominates, no kernel speed-up will show.
- **Calibration ladder for a slow matmul.** Reproduce the upstream peak
  GEMM recipe on the same chip, then change one factor per rung toward
  your call. Check fidelity, data, subblock shape, Dst and placement.
- **Rank targets by gap in seconds** (measured time minus floor), not by
  share of time. A large share that already sits at its floor is no
  target.

## 6. From kernel time to step time

Time the whole step with the new kernel against the old, in the
same run, before claiming a speed-up. Report both: kernel time against
its floor, and the step-level change. With asynchronous dispatch only the
critical path counts (`measurement.md` §2).
