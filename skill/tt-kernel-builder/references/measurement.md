# Measurement: clocks, timers, profilers, statistics

How to get a time you can believe. `performance.md` says what to predict
and which lever to pull; this page says how to read the number that
decides. Sources: tt-metal `tt_metal/llrt/rtoptions.cpp` (every runtime
switch), `tools/tracy/__main__.py`, `tech_reports/MetalProfiler/`,
`tech_reports/PerfCounters/perf-counters.md`,
`tech_reports/Debugging/`, `docs/source/tt-metalium/tools/` (device
profiler, Watcher, triage), `ttnn/ttnn/graph.py`, and the `tt-profiler`
skill (github.com/tenstorrent/skills). Check flag names at your pin.

## Contents
1. Clock and power
2. What a timer sees: host and device
3. Statistics: mean, spread, repetitions
4. Arms and controls
5. Runtime switches and debug tools
6. Device profiler
7. Tracy
8. Memory estimates without a run

## 1. Clock and power

- Compare cycles and wall time. Sample AICLK and power during each
  timed window. Device profiler durations can use a fixed clock.
  Check how your build converts cycles to nanoseconds.
- Record the host CPU governor. Use realistic operand values and
  check for power limits before comparing configurations.
- **Check for timing lock.** Repeated calls can align with a periodic
  clock controller. If several kernel variants report identical wall
  times despite different cycle counts, vary the spacing between calls.
  Interleave representative work and compare against isolated batches.
- Report cycles, wall time and energy per call. Integrate power over
  the timed window and state whether it includes the intervening work.

## 2. What a timer sees: host and device

- **Every host read synchronises.** Reading a device value on the host
  (`.item()`, `to_torch`, a loss, a norm) waits for the device. Time a
  step with no host reads inside it: enqueue all reductions, read once at
  the end. On a mesh, check whether a read gathers every device's copy
  (`ttml-integration.md`).
- **Enqueue against phase.** Record when the host returns from issuing a
  phase (enqueue time) next to the synchronised phase time. If the device
  finishes long after the host returns, the phase is device-bound. If
  enqueue ≈ phase, confirm with host-side zones, because a full command
  queue also makes the host wait (back-pressure) while the device is the
  bound.
- **Asynchronous dispatch.** Host and device work can overlap. Check
  which lies on the critical path before predicting a speedup.
- **Phase barriers change overlap.** Compare phase timings with the
  full step timed using only boundary synchronizations.
- **Check for missing work.** If the time falls below a physical floor,
  drain the queue before and after the batch. Check dependencies across
  queues and confirm which device and stream the timer covers.
- **Use one timer for both arms.** Synchronised wall time includes host
  work and descriptor builds; profiler device time does not.
- **List what the wrapper launches.** A host-timed op includes every
  program its Python or C++ wrapper issues.
- Read the kernel's own device zones. Subtracting two large benchmark
  totals can hide a small difference in noise.
- **Pick a benchmark the kernel dominates.** A small model whose step is
  host-bound shows host noise, not device kernel changes.
- **Match the target configuration.** Repeat the measurement at the
  intended mesh size and record changes in host enqueue time.
- **Warm-up.** Discard calls until `device.num_program_cache_entries()`
  stops growing. Warm both arms under the same runtime settings.
  Report cold compilation time separately.
- TT-NN's logging and graph-report options (`enable_logging` in the TT-NN
  config) make every op blocking. Generate memory reports in a separate
  run, never in a timed one.
- ttml's `PerformanceMeter` divides N samples by N − 1 intervals (about
  11 % high with a window of 10) and never synchronises with the device;
  do not time with it.

## 3. Statistics: mean, spread, repetitions

- **Report the mean** and spread over a long steady-state window.
  Inspect the distribution for multiple modes. The mean estimates
  total runtime per call even when the median misses slow batches.
- **One process is one repetition.** Steps inside a process are
  autocorrelated. Summarise per process; use about 3 processes for an A/B
  gate and 5–6 for a headline number.
- **Form ratios from summarised times**, never by averaging per-run
  ratios, and name the configuration with each speed-up.
- Choose the number of calls per arm from pilot runs. Increase the
  window until the spread is small enough to resolve the target gain.
- Min-of-runs decision rules are noise-sensitive on small shapes; use the
  mean.
- `scripts/timing_summary.py` applies these rules to per-process time
  lists: mean and spread per arm, a bimodality warning when mean and
  median disagree, the ratio from means, and the old-vs-old drift check
  of §4.

## 4. Arms and controls

- **Baseline, candidate, baseline.** Estimate drift from the two
  baseline windows. Repeat with the order reversed.
- **Pair inputs and steps.** Hold the batch, synchronization points,
  grid and preceding work fixed unless they are the variable under test.
- Check whether a change affects the clock of the following kernel.
- A negative-control arm that changes nothing must land inside the noise
  band; idle time in a control can push it out.
- Arms in separate processes when a switch is read at program creation
  and not hashed (`program-model.md` §6). A kernel opt-level A/B must also
  clear the JIT cache between arms: at some versions the kernel hash
  (`Kernel::compute_hash()`) does not include the build opt level, so
  both arms run one binary.

## 5. Runtime switches and debug tools

- **Turn a switch off by unsetting it.** tt-metal parses its environment
  in `rtoptions.cpp`, and switches differ: some act on presence
  (`TT_METAL_WATCHER=0` turns the Watcher on with a 0 s interval;
  `TT_METAL_SLOW_DISPATCH_MODE`, `TT_METAL_FORCE_JIT_COMPILE`, the kernel
  assert switches and compile-command logging are on whenever set), some
  on the value
  (`TT_METAL_CLEAR_L1` needs a value starting with `1`;
  `TT_METAL_INSPECTOR_RPC=0` turns that server off). Use `unset` or
  `env -u`, never `=0`, and print the environment into the run record.
  `scripts/env_check.py` flags presence switches set to 0 and
  combinations that cannot run together.
- **One diagnostic per run.** Device print with the device profiler is
  fatal ("Both DPRINT and Profiler cannot be enabled at the same time",
  `metal_context.cpp`); the DRAM profiler (`TT_METAL_DEVICE_PROFILER`)
  and the streaming profiler (`TT_METAL_STREAMING_PROFILER`) exclude each
  other (`rtoptions.cpp`); the NoC debug dump excludes the Watcher, the
  profiler and device print (`docs/source/tt-metalium/tools/noc_debug_dump.rst`).
- **Watcher first** for a new kernel that hangs or corrupts memory: NoC
  and CB sanitisation, asserts, waypoints (`TT_METAL_WATCHER=<seconds>`;
  each check can be disabled with `TT_METAL_WATCHER_DISABLE_<X>`). Never
  time a run with it on. Use `TT_METAL_NOC_DEBUG_DUMP` to check barriers.
- **Isolation knobs.** To rule out stale memory and stale binaries, run
  once with `TT_METAL_CLEAR_L1=1`, `TT_METAL_CLEAR_DRAM=1` and
  `TT_METAL_FORCE_JIT_COMPILE=1` (`TT_METAL_SLOW_DISPATCH_MODE=1` if you
  suspect dispatch); this complements the sentinel output.
- **Hang dumps.** Set `TT_METAL_OPERATION_TIMEOUT_SECONDS` with
  `TT_METAL_DISPATCH_TIMEOUT_COMMAND_TO_EXECUTE` pointing at the triage
  tool (`tools/tt-triage.py`), so a hang dumps callstacks and op state
  instead of waiting. Inspector "committed" entries prove submission, not
  completion. Parallel independent tt-metal processes on one host collide
  on the Inspector RPC port; set `TT_METAL_INSPECTOR_RPC=0` for them.
- **Device print** (`DEVICE_PRINT`; `DPRINT` is a function-style alias in
  late 2026, `tech_reports/Debugging/DEVICE_PRINT_replaces_DPRINT.md`):
  current versions use fmt-style calls, `DPRINT("x {}\n", v)`; the old
  `<<` stream form no longer compiles. Every
  line must end in a newline or it is lost. Filter cores with
  `TT_METAL_DPRINT_CORES`. Read `tech_reports/Debugging/` at your pin.

## 6. Device profiler

- Build with the profiler enabled, run with `TT_METAL_DEVICE_PROFILER=1`,
  and read the ops report CSV (device kernel duration per op, per-core
  zones). Check flags and names at the user's pin.
- **Prove it profiled the workload.** Assert that the op count and kernel
  zone count are non-zero and match the programs you expect; a profiler
  run that exits 0 with no workload rows looks like success.
- **Dump per step.** The default buffer holds about 1,000 programs per
  RISC (`profiler_state_manager.cpp`). Read results after every step
  (`ttnn.ReadDeviceProfiler(device)` or the pin's equivalent) and fail
  the run on any "markers were dropped" line; a run that read once at the
  end lost 115 of 274 ops. Performance counters fill it faster.
- **Trace replay.** Check the profiler output for dropped replays.
- **Observer effect.** Compare matched runs with profiling on and off.
  Use the unprofiled run for end-to-end timing.
- **Ops-report traps.**
  - Every call that hits a cached program carries the shapes of that
    program's first call. Do not attribute time by the shape columns:
    vocabulary-sized adds were hidden under a small shape key.
  - Check that the op has a performance model and that it uses the
    correct clock before using utilization columns. Calculate your
    own floors (`performance.md` §1).
  - The compute CB wait column (DEVICE COMPUTE CB WAIT FRONT) is summed
    over all cores. Divide by core count before comparing with the
    kernel time, and add reader zones to tell reader starvation from
    compute.
  - Read the core-count column for every hot op. Check for idle cores.
- **Zones that name the bound.** Put zones around the reader's
  `noc_async_read_barrier()` and `cb_reserve_back()`, and around the
  compute kernel's waits on input CBs and on its own internal CBs.
  Compare each RISC duration. If compute waits on internal CBs,
  a reader barrier alone cannot identify the limiting stage.
- **Zones in an existing op without a rebuild.** Copy its kernels to an
  overlay directory on `TT_METAL_KERNEL_PATH` (searched first by the JIT),
  wrap `cb_reserve_back`/`cb_wait_front` and the NoC barriers in sum
  zones (two slots per RISC; `TT_METAL_PROFILER_SUM=1`), and confirm that
  outputs stay bit-equal. Measure the overhead of the overlay.
- **Core coordinates.** Profiler logs use NoC 0 physical coordinates;
  host-side core maps use translated ones (`hardware.md` §NoC).
- **Hardware performance counters** (`TT_METAL_PROFILE_PERF_COUNTERS`;
  fpu, pack, unpack, instrn, L1 groups) give engine utilisation. On
  Blackhole at most three groups fit per run (a fourth overflows BRISC's
  code), and there is no DRAM-bandwidth counter; polling loops move no
  counter. Give every counter reading a positive control that must make
  it fire. With multipass capture
  set the device-arch variable (`TT_METAL_DEVICE_ARCH`), or the planner
  can open the device first and hold its lock until the workload times
  out.

## 7. Tracy

- Run `python3 -m tracy` with `--check-exit-code`. Without it the profiler
  can exit 0 although the workload never ran.
- Check that a capture covers the whole workload: compare captured call
  counts with the expected ones. Reuse zone names to limit source locations.
- Do a short dry pass of the profiled command first. Under
  `python3 -m tracy` the script is not `sys.modules['__main__']`, so code
  that imports `__main__` breaks.
- Check whether your build has Tracy enabled (`ENABLE_TRACY` in
  `CMakeCache.txt`). Measure overhead even with no profiler connected.

## 8. Memory estimates without a run

- Before booking device time for an L1-resident design, estimate its
  memory with `ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NO_DISPATCH)`
  … `end_graph_capture()` and the extractors
  (`extract_peak_L1_memory_usage`, `extract_resource_usage_per_core`).
- Read `ttnn.get_memory_view(device, buffer_type)` for
  `largest_contiguous_bytes_free_per_bank`, not only the free total: a
  buffer must fit one contiguous block per bank (`hardware.md` §Chip).
- Only the DRAM out-of-memory message is a capacity limit. An L1
  allocation failure means the CB/L1 plan is wrong; any other fatal is a
  device or op error. Record each message verbatim.
