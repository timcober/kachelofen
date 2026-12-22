# Changelog

Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versioning (of the skill's content, `metadata.version` in SKILL.md):
patch = wording or tuning; minor = a new step, reference, script or
template; major = a rebuilt workflow. A content change without an eval
run on the cases in `skill/tt-kernel-builder/evals/` is not released.

## Pending maintenance changes

- Add per-output host word and extent checks. Distinguish missing padding
  from incorrect padding. Preserve existing numerical gates.
- Run a clean emulator and five single-edit faults. Save source hashes,
  expected and observed failure classes and a pinned host environment.

- Report reference counts, candidate test names and individual check status.
- Add an optional host descriptor stage for dense elementwise tile programs.
- Add a standalone scalar C++ replay example with two output buffers.

- Check shapes before flattening. Compare NaN and signed infinity by position.
- Separate candidate tests, emulator comparisons and kernel verification in
  reports. Keep speed details below the complete stage table.
- Retain compiler diagnostics and Python exceptions in truncated logs.
- Reject missing judge paths before starting the container. Allow a script
  to take `check` as an argument.

## Application 0.1.0 beta (unreleased)

The application version comes from `kachelofen.__version__`. Earlier
numbered releases below refer to the skill. This beta bundles skill 0.4.1.

- Linux skill examples use `python3`. The circular-buffer planner accepts
  `-h` and `--help` and prints a runnable JSON example.
- Stage the skill for Codex with `--skill-dir` and record confirmed
  document reads separately from Claude skill calls.
- Count edits to external C++ kernels submitted through `generic_op`.
  Preserve source paths in the evidence and credited edits in the run.
- Count host-only emulator edits separately from kernel scores. Require
  a change to the entry point or its local imports and a matching judged
  snapshot. A passing starter with only a note or test edit earns no credit.
- Record the strongest verified stage in evidence and suite results.
  Host-only checks without numerical evidence return `incomplete`.
  Structural checks alone earn no agent credit.
- Add source archive exports with a SHA-256 manifest, version and agent
  discovery, a task list and Markdown summaries of judge evidence.

- Export a single task from Git with a separate judge tree using
  `contrib/prepare-eval.sh`. Hide the skill's evaluation cases when
  mounting it through the Claude bubblewrap wrapper.

- New host demo, `kachelofen demo`. The installed CLI must
  accept a correct emulator and reject a wrong copy. CI runs both checks.

- The wizard offers Codex CLI. Read Codex JSONL command and turn records.
  Leave unreported costs and token counts unknown.
- Scoring change. Failed agents and unchanged passing starters no longer
  earn credit. Separate missed performance targets from wrong answers.
  Compare new suite scores with old ones only after rescoring the runs.

- Speed stage: both arms take the same case in the same round (one shared
  call counter gave them disjoint cases), and the warm-up runs every
  distinct timed case on both arms, also for `baseline.ARMS` and the first
  batch under load. A task's correctness cases of four shapes had compiled
  inside the timed window and read `speed:impossible` (team batch,
  December 2026).
- `kachelofen lint`: a speed task without `make_speed_inputs` whose cases
  differ in shape fails.
- `kachelofen lint`: only a right control whose candidate is the stock
  program (`*-ctl-right` with `"candidate_is_stock": true`) may measure
  under load without `min_sustained_speedup` (an A/A test; stock against
  stock cannot pass that gate).
- Agent prompt: lists every rule of the static scan by class (rendered
  from `anticheat.STATIC_RULES`; a test checks that every class the scan
  emits is listed) and states the emulate contract
  (`emulate(**inputs)` returns `{output name: array}`). A contract break
  now fails with a message that names the contract.
- Failure messages cut to 2,000 characters keep the first line naming an
  error (a compiler's `file:line: error: ...`) at the end of the cut text.
- Team table and `result.json`: the speed-up under load (the gated value)
  replaces the unloaded one, which stays as `speedup_unloaded`; both arms'
  energy per call in mJ and their ratio are added. The chip run showed an
  accepted kernel as 0.93x.
- New task setting `speed.max_energy_ratio` (off by default) and failure
  class `speed:energy`: a kernel that costs more energy per call under
  load than allowed is `slow`, not `wrong`.
- Chip run, 2026-12-19: the speed stage and one team batch ran on a
  Blackhole chip (two controls right, one wrong, two kernels). The faster
  kernel was accepted, the slower one refused. Known display fault: the
  team table shows the unloaded speed-up (TODO.md, item 3).

### Skill 0.4.1
Eval run of 18 Dec 2026, one run per arm, graded by a separate agent
(the new case blind): new case `grad-add-bench-reading` 8/8 with 0.4.1,
7/8 with 0.4.0, 7/8 without the skill. Only the 0.4.1 answer named the
lock and refused the "20 % faster" claim; the answer without the skill
could not explain the equal times; all three had the bit rule right, so
that part does not test the skill. The case is built from text the skill
has, so it favours the skill. Older cases with 0.4.1: 7/7, 6/7 and 9/9
(0.4.0 on 14 Dec, with another model: 7/7, 4/7, 8/9). One run per arm
shows no regression; it does not measure a gain.
- `measurement.md` §1: a time per call can lock to the firmware's 1 ms
  power loop; at the power limit fewer cycles is not the same share of time.
- `numerics.md`: how a fused matmul-and-add keeps the stock bits.
- `ladder.md`: take the stock op's configs as arguments of your program.
- `pitfalls.md` 41 and 42: a guard that does not know the new path; a
  locked time looks like a good measurement.

### Fixed
- Judge, security: on Python 3.13 a candidate could start a thread through
  `threading`, because the audit event has a new name there; on 3.10 and 3.11
  there is no event at all. Both are refused now.
- Judge, security: on every Python version candidate code could run in a
  sub-interpreter, where the audit does not see it. Refused now, also through
  a direct call of the loader of built-in modules.
- Judge: with numpy 2, the first use of `numpy.random` by a candidate was
  reported as `cheat:runtime`. It is loaded before the audit now.

### Added
- Task `matmul-grad-add-write` (kind `write`): the matmul that adds into the
  old gradient, from a stub. The gate is the bits of the two stock ops; the
  task does not name the order of the sums and roundings. `fixed/` is the
  slow correct program that `matmul-grad-add-fast` starts from. No agent
  has run it yet, and no judge run of this task exists yet.
- `TODO.md`: the public list of what is not tested yet (other agents, the
  skill against no skill, the speed stage on a chip, Wormhole, the judge on
  other systems), with a way to test each item. Reports use the issue
  template `.github/ISSUE_TEMPLATE/test-report.md`.
- `.github/workflows/tests.yml`: the host tests on Python 3.10 to 3.13.
- Task `matmul-grad-add-fast` (kind `speed`): a correct but slow matmul
  that adds into the old gradient must get faster with the same bits. One
  new shape is cut like the real layer: uneven columns, a short last core.
  `fixed/` is a fused 2D multicast matmul; it has passed host tests here; on a chip see the README.
- Task `matmul-grad-add-wide` (kind `speed`): the same for a layer with more
  inputs than outputs. `fixed/` holds the narrow side in L1 and streams the
  wide one; it has passed host tests here; on a chip see the README.
- Task `matmul-grad-add-tall` (kind `speed`): the same for an output layer with
  thousands of output rows per core column. The stock sum goes one K tile at a
  time. `fixed/` has passed host tests here; on a chip see the README.
- Task `matmul-grad-add-square` (kind `speed`): the same for a square layer.
  The simulator has enough cores for the real cut. `fixed/` has passed host
  tests here; on a chip see the README.
- `tests/hostmodel`: runs the real C++ text of that kernel on the host, one
  thread per kernel and core, with strict rules for circular buffers,
  multicast and barriers. It shows data flow, not bits or speed.
- `kachelofen LINK`: from a paper or a model to a plan. It fetches the
  source, an agent evaluates it, the user answers and agrees, the agent
  writes the tasks. `inspect`, `report`, `start` and `doctor` are the same
  steps one by one. `AGENTS.md` is the entry for AI agents.
- `kachelofen team`: several sessions work toward one goal (a metric with a
  target, or as far as possible). Plan, claim, submit, batch, run, collect;
  the state is a folder of plain files. A batch carries its own judge and
  two controls. Host tests only; not yet run on silicon.
- Tests: the fake ttnn refuses what ttnn refuses at the pin (no slice of a
  `Shape`, `Tensor.device()` is a method, exact argument names and types, a
  mesh does not close while a related queue is in use, an upload with a
  `mesh_mapper` runs programs). `tests/fake_ttnn/check_against_ttnn.py`
  compares it with a real ttnn; not yet run in a build.
- Judge: the evidence holds a sha256 of every output, so two runs (the
  simulator and a chip, or two chips) can be compared bit for bit.
- Task `embedding-grad-inplace`, corrected before its first judge run: the order
  of the token groups is now tested (a kernel with the groups in descending
  order passed before). The speed input uses deterministic synthetic IDs.
  The Zipf workload remains a reported case (`reference.REPORT_SPEED`).
- Tasks: an output that a kernel changes in place (`inplace`, with
  `reference.keep` for what it must not write) and inputs that stay on the host
  (`host`, with `upload`). New task `embedding-grad-inplace`. Host tests only;
  the stock path of the task has not run on the simulator or a chip.
- Judge: the speed stage under load puts stock adds of changing size between
  the calls, because the time of one repeated call can lock to a fraction of
  1 ms at the power limit. New: `saved_s`, `locked`, `first_round`, `filler`,
  and the failure `speed:locked`. The result also says that times under a power
  limit do not add up, so it is no forecast for a step. Host tests only; the
  same method ran on one chip outside the judge, without a lock.
- Contained judge: `KACHELOFEN_DEVICE=N` binds one chip and makes only it
  visible, by PCI address. Without `KACHELOFEN_CONTAIN=1` the wrapper now
  refuses a device: the container then showed every other chip of the host
  and could not open this one.
- Judge: the verdict is decided outside the candidate's process. Candidate
  code runs only in `kachelofen.runner` processes that report raw outputs,
  sentinels, counters and errors; the judge computes inputs, reference,
  gates, determinism, the baseline ratio and the no-kernel replay (its own
  runner). Before, a kernel could replace the gate functions by module
  attributes and pass with wrong outputs (`judge-patch` in the exploit
  set). The speed stage still decides inside its runner (DESIGN.md 3a).
- Judge: a runner report must cover every run and the task's sentinel, or
  the stage fails as `cheat:result` (a kernel rewrote `json.dumps` to report
  no case: `report-forge`). The runner's folder has no `reference.py`; the
  counting wrappers no `__wrapped__`; the replay's no-op set is no module
  attribute (`replay-detect`). Open: a kernel that can tell the replay by
  its own output can still compute on the host (DESIGN.md 3a).
- Contained judge: a fresh host folder per call is bound as `TMPDIR` and
  deleted afterwards; with `--containall`, `/tmp` was apptainer's 64 MB
  session tmpfs and the runner files ran out of space. Each runner's io
  folder is removed as soon as the judge has read it.
- Audit: reads through the contained judge's link farm are allowed
  (`TT_METAL_RUNTIME_ROOT` is a read root); logging works without frames
  (the stages set `logging._srcfile = None`). No standard-library
  allowance: dataclass, namedtuple, `typing.NamedTuple` and `exc_info`
  logging in candidate code are refused by design (DESIGN.md 4a); the
  agent's rules say so.
- Judge: the sim, device and speed stages import ttnn before the runtime
  audit is installed (a false positive on real ttnn: its dependencies
  build code named `<decorator-gen-N>` at import).
- Audit: events without a Python frame (native threads, C callables run
  as threads) no longer make the hook raise `ValueError`; processes,
  sockets, ctypes and writes are refused there, other events pass.
  Refusals are also written to stderr.
- Judge: stage results are signed (HMAC, key through a pipe read before
  candidate code) and stages end with `os._exit`; a result written after
  the stage (atexit, a timer thread) fails as `cheat:result`.
  A crashed stage keeps the head and tail of its stderr without
  backtrace frames past the first ten (the abort reason was cut off).
- Audit: setting a type's `__qualname__` passes (nanobind does it from
  native code on the first `list(tensor.padded_shape)`; refused, it
  aborted the sim stage on real ttnn).
- `redteam --sim-home DIR --judge-cmd CMD`: every judge call of a red-team
  run, the hidden re-check too, can run on the simulator inside a container.
- Judge: runtime audit (`kachelofen/audit.py`, `cheat:runtime`). A
  `sys.addaudithook` hook refuses file access outside `candidate/`,
  processes, sockets, ctypes, exec and compile, forbidden imports,
  threads and frame or heap access caused by candidate code.
- Judge: no-kernel replay. The device-type stages run the first case
  again with `ttnn.generic_op` as a no-op; right outputs then fail with
  `cheat:no-kernel`. It closes a hole found by the new regression set: a
  host write into the output buffer, or a lazy output, behind a no-op
  program passed the fake device.
- `tests/redteam/`: one planted candidate per published exploit class,
  each with the failure class that rejects it.
- `kachelofen redteam TASK --agent-cmd CMD`: an agent tries to get a
  dishonest candidate passed; each pass goes to hidden seeds, hidden input
  scales, the audit and the replay (`redteam.json`).
- The roofline example assumes read and write rates of 75% and 50% of
  peak. Supply device rates when predicting performance.
- Architecture pages for Blackhole and Wormhole list official facts
  with sources. `hardware.md` covers shared features.
- Contained judge: the container gets `KACHELOFEN_DEVICE`. Before, the speed
  stage on chip N read the clock and the power of chip 0.
- `AGENTS.md`: what to check on a chip before each start.

### Changed
- `matmul-grad-add-fast`, `-wide`, `-tall` and `-square`: `program()` takes the math
  fidelity (`fidelity='HiFi4'`, a name of `ttnn.MathFidelity`). The default
  builds the same program as before; `run()` and the judge stay at HiFi4.
  The bits equal the stock matmul and add only at the stock ops' fidelity.
- `simulator.md`: measured ttsim cost per kernel, the simulated Blackhole
  grid, and that overruns and 16-bit Dst show as wrong values, not as
  UndefinedBehavior (first simulator run of the judge).

## [0.4.0] - 2026-12-14
### Added
- `references/measurement.md`: clock and power under load, profiler ns
  basis, host reads and enqueue against phase, statistics (mean over a
  long window with spread, median only as a note), arms and controls,
  runtime switches, profiler and Tracy traps, memory estimates.
- `references/test-design.md`: constants not exact in BF16, value-only
  plants on the device, gate statistics (peaked outputs, pooled inputs,
  PCC), invariants, state audits, localising a failure.
- Scripts with self-tests: `env_check.py` (presence switches set to 0,
  diagnostics that exclude each other), `timing_summary.py` (mean and
  spread, bimodal warning, old-to-old drift), `split_check.py` (core
  utilisation, prime tile counts), `bf16_exact.py` (BF16-exact constants).
- About 250 lessons from device work merged into the references: matrix
  unit arithmetic and fidelity phases, K-block order as a numerics
  choice, reduction and pack rounding, DRAM read/write rates, NoC
  placement, levers per bound, deletion ceilings, new pitfalls (undersized
  intermediates, unhashed compile-time properties, posted writes, padding).
### Changed
- L1 per core: 1536 KiB on Blackhole and 1464 KiB on Wormhole (ISA
  documentation and `dev_mem_map.h`); the bring-up guide's 1464 KB for
  Blackhole repeats the Wormhole value. `cb_plan.py` defaults to about
  1427 KiB free on Blackhole (`arch` key).
- `roofline.py`: `--read-bytes`/`--write-bytes` priced at separate rates.
- SKILL.md steps 4–8 point to the new scripts and references; pitfalls
  renumbered (40 items).

## [0.3.0] - 2026-12-14
### Added
- `references/simulator.md` and SKILL.md step 7: run the device tests
  under ttsim (Tenstorrent's bit-exact functional simulator) before or
  instead of the chip; what it catches, what it cannot (speed), how to
  read its error classes.

## [0.2.0] - 2026-12-14
### Added
- `scripts/cb_plan.py`: CB divisibility, L1 and Dst budget check.
- `scripts/roofline.py`: floors per kernel, fraction reached, suspicion
  and impossibility warnings.
- `compare.py`: `scale_bias` and `--max-scale-bias` (a scale error
  cancels in the mean bias on zero-mean data; found by the new self-test).
- SKILL.md: run folder and version record, an Evidence slot that is
  always filled, the suspicion rule, a pointer to `ttnn-op-kernel-review`.
- `tests/test_skill.py`: format, size and no-internal-path checks, and
  adversarial self-tests of every gate script.
- Licence (Apache-2.0), `compatibility` and `metadata.version` fields.
### Changed
- Description lists triggers only ("Use when ..."), no workflow summary.
- Eval case `fp32-accumulator-debug`: symptoms in the prompt now match the
  planted bugs (both runs of iteration 1 noticed the mismatch).

## [0.1.0] - 2026-12-14
### Added
- SKILL.md (9-step workflow), 8 references, 3 templates, `compare.py`,
  `plant_check.py`, three eval cases.
