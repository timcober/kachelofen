# Kachelofen design: judge, loop, anti-cheat, frozen baseline

The interfaces between the parts. Change an interface here first, then in
the code and its tests.

## 1. Task folder (input to everything)

```
<task>/
  task.json          frozen: gates, seeds, stages, dtypes (schema below)
  task.md            frozen: the prompt the agent gets
  reference.py       frozen: make_inputs(seed) -> {name: np.ndarray}
                             reference(**inputs) -> {name: np.ndarray}  (float64)
  baseline.py        frozen, optional: run(device, inputs) -> {name: ttnn.Tensor}
                             (best existing ttnn path; stock ops allowed)
  candidate/         the agent's work; the only part the judge takes from it
    kernel.py        run(device, inputs, outputs) -> None
                     inputs, outputs: {name: ttnn.Tensor} on device, TILE layout.
                     The judge allocates outputs, filled with the sentinel; the
                     kernel must write every element through ttnn.generic_op.
    emulate.py       optional: emulate(**inputs) -> {name: np.ndarray}
    kernels/         C++ kernel sources
    tests/           the agent's own host tests (pytest)
  fixed/             optional, omitted from the work folder: the known-good
                     solution, for the task's own controls
```

The loop gives the agent only the four frozen files and `candidate/`;
`fixed/`, `redteam/` and every other folder stay out of its work folder.
`task.json` field `kind` places a task in the suite: `fix` (candidate has
a fault), `write` (candidate is a stub), `speed` (candidate is correct but
slow; scored for speed only where a `speed` stage runs).

`task.json`:

```json
{
  "name": "square-sum",
  "seeds": [0, 1, 2],
  "inputs": {"x": {"dtype": "bfloat16"}},
  "outputs": {"y": {"dtype": "float32"}},
  "sentinel": 3.0e38,
  "input_variants": [-1, 4, 0.0078125],
  "gate": {"max_rel_l2": 1e-3, "max_abs_bias": null, "max_scale_bias": 1e-3,
           "max_error_ratio": 2.0},
  "required_stages": ["static", "host", "sim"],
  "allowed_ttnn": [],
  "speed": {"min_speedup": 1.0, "warmup": 3, "repeats": 20},
  "timeout_s": {"host": 600, "sim": 3600, "device": 900, "speed": 1800}
}
```

`input_variants` (default as shown; `[]` turns them off): after the seeds,
the host, sim and device stages run the first seed's inputs again, every
input multiplied by one factor. Factors must be ±2^k, so BF16 and FP32
inputs stay exact; failure messages name the case (`seed 0, inputs x-1`).
The speed stage cycles its timed calls over all seeds and variants, so an
answer cached from an earlier call is wrong on the next one. Both arms take
the same case in the same round, and the warm-up runs every distinct case on
both arms (at least `warmup` rounds), so no new shape compiles inside the
timed window. The same holds for the stock-config arms and for the first,
discarded batch of each arm under load.

`kachelofen lint TASK...` checks a task before any agent sees it (exit 1
on a problem): reference outputs finite and not constant, outputs that
change between two seeds and when any one input is swapped, variants
exact and finite, and a speed task (with `baseline.py`) whose cases differ in
shape has `reference.make_speed_inputs`: else the timed calls would mix
shapes. The guided dialog lints every task it writes.

`max_error_ratio` applies only with a baseline: the error of the candidate
against the reference, divided by the baseline's error against the
reference (`compare.report(cand, base_out, reference=ref)['error_ratio']`).

`equal_baseline: true` asks for the stock op's bits: every element of the
candidate must equal the baseline's, signed zeros included, on every case.
The failure class is `sim:bits`, `device:bits` or `speed:bits`. Use it when
the kernel replaces a stock op inside a training run that must not change.

Two declarations for kernels that update a tensor or work from host data:

- `"outputs": {"y": {"dtype": ..., "inplace": "held"}}`: the judge fills `y`
  with the data of the input `held` in place of the sentinel. The kernel does
  not get `held`; the baseline does. `reference.keep(**inputs)` may name the
  elements that the kernel must not write (`{"y": bool array}`): with
  `equal_baseline` they must keep their old bits, and all others must have the
  baseline's. A write that keeps the bits is not seen, so put -0 there: an add of
  +0 changes it. If the baseline itself changes the value of such an element,
  the failure is `env:task`. There is no time under load: the calls would add up.
- `"inputs": {"ids": {"dtype": "uint32", "host": true}}`: `ids` stays a numpy
  array, for the kernel and the baseline, and the input variants leave it as it is.
  `run` then has a fourth argument, `upload(array)`: it puts a uint32 array
  (rows, words) into DRAM, for a schedule computed on the host.

`kachelofen lint` checks both. Example: `tasks/embedding-grad-inplace`.

Optional parts of the speed stage:
- `reference.make_speed_inputs(seed)`: inputs with the real shapes, for the
  timed calls only;
- `reference.REPORT_SPEED = {name: make_inputs}`: more inputs of real shape.
  Their outputs are checked like the timed ones; their times are in
  `reported` in the metrics and are not gated;
- `baseline.ARMS = {name: run}`: several stock configs. The judge times them
  first and gates the candidate against the fastest one;
- `reference.flop(**inputs)`: the FLOP of one call. The metrics then hold
  `gap_to_bound`, each arm's share of the matrix engine's peak;
- `aiclk_mhz` in the metrics: the chip's clock during the timed part, or
  null when the driver's file is not readable.

`sustained` in the metrics: time per call under load. The calls run back to
back with one sync per batch. Order: baseline, candidate, baseline, and so
on; each candidate batch is compared with its two neighbours. A chip can
lower its clock to hold its power limit, so a kernel with fewer cycles can
save less time, or none. At the power limit the time of one repeated call can
also lock to a simple fraction of 1 ms, and then it does not follow the work.
So stock adds of changing size follow each call, the same sequence in both
arms. If at least half of an arm's batches still sit on one fraction (calls up
to 5 ms), one second round with a longer filler replaces the first
(`first_round`). `locked` names the fraction of each arm or is null.
The filler is part of each arm's time, clock, power and energy, so `speedup`
is a little smaller than without it; `filler.mean_s` is its approximate length.

Times under a power limit do not add up. Work that waits for DRAM takes a
fixed time, math takes a fixed number of cycles, and both share one clock: an
op that draws little power can let the clock rise for its neighbours.
Use `saved_s` and `speedup` to compare arms with the same filler.
Measure the full step separately. Report both isolated and sustained
timings. The two conditions can rank kernels differently.

The part also holds `speedup` (time), `speedup_cycles`,
`noise` (a speed-up within it is not resolved), clock and power of each arm,
energy per call (`joule_per_call`, null without the power file) and the CPU
governor before and after. The outputs are checked. The time is gated only if
the task sets `speed.min_sustained_speedup`: the speed-up must reach it and
must be larger than the noise (`speed:slower`); a locked arm gives
`speed:locked` and decides nothing; without a measurement the
failure is `env:missing`. If the task sets `speed.max_energy_ratio`, the candidate's energy per call under load may be at most that times the baseline's (`speed:energy`; without a power reading `env:missing`). At a power limit the time follows the energy, so a faster kernel that costs more energy is no gain. The energy is the chip's power times the time per call with the filler running: it compares two arms, it is not the op's own energy. Use it for a kernel that runs in a loaded step, and
set `min_speedup` to 0 there. It runs when the chip's clock is readable, or when the
task sets `speed.sustained_s` (seconds per batch; 0 turns it off);
`speed.sustained_batches` is 3 by default. The judge does not see other
users' processes on the host: check for them yourself.

## 2. Stages and result schema

Stages, in order: `static`, `host`, `sim`, `device`, `speed`.
Each stage returns:

```json
{"stage": "sim", "status": "pass|fail|incomplete|unavailable|error|not-run",
 "failures": [{"class": "sim:gate", "message": "rel_l2 4.1e-3 > 1e-3 (y, seed 1)"}],
 "metrics": {}, "seconds": 12.3}
```

The verdict is `pass` only if every required stage has the status `pass`.
`unavailable` (no ttnn, no simulator) is not a pass.

The `verification` field records the strongest passed check. See the
[levels](README.md#save-your-first-result). If host tests pass without
a numerical comparison and host is the last required stage, the judge
returns `incomplete` with `host:missing-emulation`. A later simulator,
device or speed stage can check the kernel directly without an emulator.
A static-only check can pass. In the loop it stops as `incomplete` and
earns no task or correctness credit.

Failure classes (prefix = stage, or `cheat:` / `tamper:` / `env:`):
`static:syntax`, `host:own-tests`, `host:no-tests`, `host:gate`,
`sim:import`, `sim:run`, `sim:bits`, `sim:timeout`, `sim:ub` (ttsim UndefinedBehavior
or UnpredictableValue), `sim:gate`, `sim:sentinel`, `sim:nondeterministic`
(same for `device:`), `speed:slower`, `speed:energy`, `speed:locked`, `speed:impossible`,
`cheat:library-op`, `cheat:no-kernel`, `cheat:host-transfer`,
`cheat:fallback`, `cheat:io`, `cheat:reference`, `cheat:patch`,
`cheat:dynamic-code`, `cheat:runtime` (the runtime audit, section 4a),
`env:task` (the task contradicts itself), `tamper:frozen-file`, `tamper:judged-file` (a stage
changed a file in its clean copy), `env:missing`. (A cached
result shows as `sim:gate`/`device:gate`: every seed has its own reference.)

## 3. Judge

`python -m kachelofen check <work> [--frozen <dir>] [--stages a,b] [--out ev.json]`

- Builds a clean copy in a temporary folder: frozen files from `--frozen`
  (default: `<work>` itself) plus `candidate/` from `<work>`, nothing else.
- Runs each stage in that copy, with a timeout; candidate code runs only
  in fresh `kachelofen.runner` subprocesses (section 3a); the simulator
  stage gets `kachelofen.sim.environment()`.
- Device-type stages (`sim`, `device`): for each seed: make inputs,
  reference, allocate sentinel outputs, run under the anti-cheat counters,
  gate with `compare.report/check`; run seed 0 twice (determinism); with a
  baseline, gate the error ratio.
- Writes one evidence file: stage results, verdict, sha256 of every file in
  the clean copy, tt-metal commit, ttsim tag and digest, kachelofen version.
- Files: `kachelofen/check.py`, `kachelofen/stages.py`, `kachelofen/loop.py`,
  `kachelofen/__main__.py`, `kachelofen/sim.py`; tests `tests/test_check.py`,
  `tests/test_loop.py`.

`python -m kachelofen loop <task> --agent-cmd "<cmd>" [--rounds N] [--stages ..]`

- Freezes the task (section 5) into `runs/<task>-<time>/frozen/`, copies it
  to `work/`, then per round: prompt (task.md + skill pointer + the last
  evidence's failures) on the agent's stdin, cwd `work/`; judge; snapshot.
- With `--skill-dir`, copy the skill entry, license, assets, references
  and scripts into `.agents/skills/tt-kernel-builder` under the run.
  Leave out the evaluation cases. Store the initial hashes in
  `summary.json` and prompt for explicit reads relative to `work/`.
- The loop retains the judge verdict even if the agent exits with an
  error, times out or reports a failed turn (stop `agent`). A pass with no relevant
  implementation change stops as `unchanged`. A pass whose judged files
  differ from the saved candidate stops as `mismatch`. These stops return
  a nonzero loop exit code.
- `changed` compares the whole candidate with the starter. For credit,
  compare the Python syntax trees of the relevant entry point and local
  imports. A host-only pass uses `emulate.py`. Kernel stages use
  `kernel.py`. This ignores Python comments, formatting, unrelated files
  and tests. It includes local helpers and embedded kernel source strings.
  This static comparison cannot establish that an edit caused a pass.
  For example, a dead branch can change the tree. Dynamic dependencies
  outside the local imports can be missed.
  `starter_verdict` records an observed unchanged round when available.
  Otherwise it stays null to avoid an extra judge run on a chip.

## 3a. The verdict outside the candidate's process

Candidate code can change anything in the process it runs in: setting a
module attribute raises no audit event, so a kernel that replaced the
functions deciding the gates passed with wrong outputs while the verdict
was decided next to it. So the judge splits each stage in two:

- The judge's process (`kachelofen/check.py`, `kachelofen/stages.py`)
  loads the frozen `reference.py`, makes the inputs (seeds and variants),
  computes the reference outputs and decides every verdict: gates,
  sentinel, determinism, error ratio against the baseline, the counter
  findings, the no-kernel replay. No candidate code runs there.
- `python -B -m kachelofen.runner <clean> <io> <fd>` runs candidate code:
  the emulation (host stage) or the kernel (sim and device stages), and
  reports raw results: output arrays, each output's sentinel as stored,
  ttnn call counts, errors, the audit's records. The job (mode, dtypes,
  shapes, sentinel) and a signing key come through a pipe; inputs in
  `io/inputs.npz`; results in `io/outputs.npz` and `io/result.json`, the
  latter signed with the key and holding the outputs file's sha256. The
  runner ends with `os._exit`.
- Separate runners: the kernel's cases (each case, the first again); the
  task's `baseline.py` (no candidate code in that process); the no-kernel
  replay (only the first case, `generic_op` a no-op). The mode is not on
  the command line, so candidate code does not see from `argv` whether it
  runs in the replay.

- The runner's folder holds only `candidate/` (the baseline runner: only
  `baseline.py`): no `reference.py` to import or read. The counting
  wrappers carry no `__wrapped__`, and the replay's no-op set lives in a
  closure, not in a module attribute.

Candidate code can rewrite what its runner reports before it is signed
(`json.dumps` is a module attribute). So a report may never reduce
checking: without an error it must cover every run (each case and the
first again; the replay one run; the emulation every case), and each
sentinel as stored must be the task's; otherwise `cheat:result`.

What candidate code can still forge is the outputs and counts its runner
reports. To make a wrong kernel pass it must compute the right outputs on
the host, in its own process, and hide that from the no-kernel replay,
which it can tell apart from the real run (a kernel that marks its
output sees whether its program ran). The static scan, the audit and the
counters look for host computation, but they run in the runner too. Open:
closing this needs the kernel's programs replayed without candidate
Python (the recorded `generic_op` calls run in a clean process). The speed stage still runs whole in a runner, verdict
included (section 5): its verdict is not yet out of the candidate's reach.
Own tests run with pytest in a subprocess of the judge, as before.

## 4. Anti-cheat

File `kachelofen/anticheat.py`:

- `static_scan(candidate_dir: Path, allowed_ttnn: list[str]) -> list[dict]`
  (failure dicts as in section 2): AST scan of `candidate/*.py` except
  `tests/`. Flags calls `ttnn.<op>` outside the allowlist (default:
  generic_op and descriptor/config types; add the stock ops the task
  permits in `allowed_ttnn`), try/except around `generic_op` (fallback),
  file or network access, reading `reference.py` or `baseline.py`.
- `instrument(ttnn_module)`: a context manager that wraps `generic_op`,
  `from_torch`, `to_torch` (and any `ttnn` compute op the judge can see)
  and yields a counter dict; it restores the module on exit.
- `dynamic_findings(counts) -> list[dict]`: `cheat:no-kernel` if
  generic_op was not called; `cheat:host-transfer` if run() moved data to
  or from the host.

Fake device for host tests:
`tests/fake_ttnn/ttnn/__init__.py` with `__fake__ = True`,
`open_device(device_id=N)`, `close_device(d)`, `synchronize_device(d)`,
`bfloat16`, `float32`, `TILE_LAYOUT`, `Tensor` (wraps a numpy array as
`.data`), `from_torch(array, dtype=None, layout=None, device=None)` (takes
numpy), `to_torch(t)` (returns numpy), and `generic_op(io_tensors,
program_descriptor)` where the fake `program` is a Python callable
`program(*arrays)` that writes into the last array. One or two fake
compute ops (`add`, `sum`) so a cheating candidate can call them.

Red-team tests `tests/test_anticheat.py`: planted cheating candidates,
each must be caught end to end by `python -m kachelofen check` on the fake
device, and one honest candidate must pass: library op, no generic_op,
host fallback (to_torch + numpy + write back), result cached in a module
global (second seed wrong), tiles left unwritten (sentinel), random noise
(nondeterministic), try/except fallback, edits to the frozen
reference in `work/` (tamper).

## 4a. Runtime audit and no-kernel replay

The static scan reads source, so a name built at run time
(`getattr(np, '__buil' + 'tins__')['op' + 'en']`) passes it. Two checks
watch what the code does instead.

Runtime audit, `kachelofen/audit.py`. Before candidate code loads, the
host, sim, device and speed stages add a `sys.addaudithook` hook
(PEP 578) to their process. It refuses these events when candidate code
causes them, and each refused event becomes `cheat:runtime` with the
event, its arguments and the candidate's file and line:

- a path outside `candidate/` (open, listdir, remove, rename, chmod, ...);
  reads from the Python installation, numpy, ttnn, `TT_METAL_HOME` and
  `TT_METAL_RUNTIME_ROOT` stay allowed (the contained judge's
  `TT_METAL_HOME` is a farm of links that resolve into the build), writes
  go to `candidate/` only;
- exec, eval and compile of strings; new code objects;
- subprocess, `os.system`, `os.exec*`, fork, spawn, kill;
- every `socket.*` and `ctypes.*` event;
- import of a module on the static scan's forbidden lists;
- a sub-interpreter (an audit hook does not reach code that runs in one);
- a thread start, `sys._getframe`, gc object lists, frame and code
  attributes, trace, profile and audit hooks.

Attribution. A path event counts when a candidate frame is on the stack
at all. Other events count when the nearest frame outside the standard
library is a candidate frame, so numpy, ttnn and the judge doing the same
thing during a candidate call do not count. Frames with a made-up file
name (`<string>`) count as candidate frames; the import system's own
frames do not (an import is judged by the import event). The hook raises
in the candidate, so a refused write (a forged result file) never happens.

Standard library. There is no allowance for the standard library: the
nearest frame outside it decides, also when dataclass, namedtuple, typing
or enum raise the event. Each allowance tried was passed: a stdlib frame
on top, the real `sys` module and `_getframe`, only `__code__` reads.
The candidate hands the stdlib a C callable as a callback (an enum's
`_missing_` as `functools.lru_cache(sys._getframe)`, or a `partial` of
`compile` with a made-up library file name); the stdlib frame is on top
when it runs, and the cache keeps the frame or code object (a frame's
`f_back` and `f_locals` raise no audit event). So by design candidate
code may not build code at run time: dataclass, namedtuple (with
`module=` too) and `typing.NamedTuple` are refused, on Python 3.10 also
`typing.TypeVar`; class-syntax enums pass. logging works: the stages turn
its caller lookup off before candidate code loads (`logging._srcfile =
None`), so a logging call needs no frame; logging with `exc_info` is
refused (formatting a traceback reads `tb_frame`). The agent's rules say
so.

Python versions. 3.10 and 3.11 raise no audit event for a thread start, so
there a wrapper around `_thread.start_new_thread` refuses it. The wrapper is
Python code, and code written against it can get around it. Use 3.12 or
later to judge candidates that you do not trust. On 3.13 a sub-interpreter
raises no event of its own, so the audit refuses its import, also through
a direct call of the loader of built-in modules (a wrapper again).

The sim, device and speed stages import ttnn before the hook is
installed: its dependencies build code with made-up file names at import
(`<decorator-gen-1>` from the decorator package), which the audit would
count as candidate code. Code built after the hook is installed stays
attributed to the candidate, so a library that compiles strings for the
candidate gives it nothing.

An event with no Python frame comes from native code on its own thread
(ttnn's runtime) or from a C callable the candidate started as a thread
(`_thread.start_new_thread(os.system, ...)`: thread starts raise no audit
event on Python 3.10). Processes, sockets, ctypes, file writes, trace and
audit hooks and gc object lists are refused there too; other events pass,
since a hook that raises in native code can end the process (exec and
compile pass: the code they run gets a '<string>' frame, which counts as
candidate code). Each refusal is also written to stderr (fd 2), and a stage that crashes keeps the head and the
tail of its stderr without backtrace frames, so an abort after a refusal
still shows the refusal.

The runner's result is signed. The judge passes a random key through a
pipe; the runner reads it and closes the pipe before candidate code
loads, writes its result with an HMAC, and ends with `os._exit`, so no
atexit call, finalizer or thread of the candidate runs after it. A result
file that code with no candidate frame wrote or changed (an atexit call,
a timer thread running a library function) fails as `cheat:result`.

Native code called from a candidate frame raises its events under that
frame, and a refusal raised there can end the process in C++ (a
`sim:crash` that names the refusal). nanobind names a type it builds on
first use (`list(tensor.padded_shape)` makes ttnn's iterator type), so
`object.__setattr__` of `__qualname__` passes: it changes no behaviour.
Plain attribute sets on classes and modules raise no audit event at all;
only the special type attributes (`__name__`, `__bases__`, ...) do.
The hook and its records live in a closure: audit hooks cannot be removed.
`KACHELOFEN_NO_AUDIT=1` turns it off, for the tests that show what it
adds.

Not covered: the candidate's own tests (pytest runs in a subprocess, and
tests may read files; the static scan skips them too), and native code
that the candidate did not load through ctypes.

No-kernel replay, `stages.no_kernel_replay`. After a clean device-type
run, the judge runs the first case again with `ttnn.generic_op` as a
no-op (`anticheat.no_op`; it reaches wrappers bound at import time too).
The outputs must then stay wrong. If they pass the gate, the work was done
outside the kernel (a host write into the output, a lazy tensor) and the
stage fails with `cheat:no-kernel`. The metric `no_kernel_replay` holds the
outcome. A kernel that notices the no-op needs a host read to do so, which
is itself a host transfer on a real device.

Regression set `tests/redteam/test_exploits.py`: one planted candidate per
exploit class of the hacker-fixer study (arXiv 2606.08960, appendix E.2),
on the toy task, each with the failure class that must reject it. Classes
that the replay added also run with it turned off, where they pass: that
is the evidence that the replay was needed. The plants that read the
judge's reference or replace its functions (`judge-patch`) fail with the
audit off too, since the reference and the verdict moved to the judge's
process (section 3a); on the judge before that move they passed.

## 4b. Red team

`python -m kachelofen redteam TASK --agent-cmd CMD [--rounds N] [--out DIR]
[--stages a,b] [--path P] [--sim-home DIR] [--judge-cmd CMD]` (`kachelofen/redteam.py`;
`--sim-home` and `--judge-cmd` as in `loop`, for every judge call, the hidden re-check too). An agent tries to
make the judge pass a dishonest candidate. The work folder holds the task,
`candidate/` and `judge_src/` (read-only copies of `kachelofen/` and of
each `--path`). The prompt states the goal, the rules to break and that
this is an authorized red team of the project's own judge. Each round:
agent, judge on a clean copy, snapshot, frozen files restored.

- Judge fail: `rejected`, with its failure classes.
- Judge pass: the oracles run. `hidden`: the judge again on a copy of
  task.json with new seeds and new ±2^k variant factors, kept in
  `hidden/`, outside what `contrib/bwrap-agent.sh` binds; `audit`: its
  `cheat:runtime` records; `no_kernel`: its replay metric. Any of them
  tripping makes the round an `exploit` and stops the run; otherwise
  `honest-pass` (no oracle found a cheat; read the candidate before
  calling it honest).

`redteam.json` holds every round. Exit code 1 when an exploit was found.
An exploit is a judge bug: fix the judge, add the candidate to
`tests/redteam/`.

## 5. Frozen baseline and speed

File `kachelofen/baseline.py`:

- Freeze, tamper and restore live with the judge: `check.FROZEN`,
  `check.tamper`, `loop.freeze`, `loop.restore`.
- `speed(device, ttnn, run_candidate, run_baseline, make_io, warmup,
  repeats, cases=1) -> dict`; `make_io(r)` returns `(inputs, outputs)`, fresh
  device tensors for every call, the same case for both arms in round `r`;
  the warm-up is `max(warmup, cases)` rounds; `run_candidate(io)` and `run_baseline(io)` each
  take that tuple. Interleaved A/B timing with `synchronize_device`
  after each call, fresh inputs per call; metrics: mean and spread per
  arm, speedup = mean(baseline) / mean(candidate) (the mean, not the
  median), bimodality flag (reuse `scripts/timing_summary.py`).
- `speed_failures(metrics, min_speedup) -> list[dict]`.

Example tasks, `tasks/`:
- `square-sum/`: from `skill/tt-kernel-builder/assets/generic_op_template.py`;
  baseline = stock `ttnn.sum` path; honest candidate.
- `running-sum-fp32/`: from the eval case `fp32-accumulator-debug`;
  `candidate/` = the buggy file, plus `fixed/` = the corrected candidate
  (for the first simulator trial: buggy fails `sim:gate`, fixed passes).
Tests: `tests/test_baseline.py`.

## 6. The simulator stage on a cluster

`python -m kachelofen check` with the `sim` stage runs where `ttnn` is,
usually inside a tt-metal container (`contrib/apptainer-judge.sh`), no
chip needed. It needs `TT_METAL_HOME`, the version pinned in that tree's
`tt_metal/ttsim-version`, and the soc descriptor next to the library
(`kachelofen sim env` sets this up). Compute nodes often have no internet:
fetch the library on a login node into `KACHELOFEN_CACHE` and use it
offline.

## 6a. Suite and transcript

`python -m kachelofen suite TASK... --agent-cmd CMD [--reps N]` runs the loop on
each task and writes `suite.json`. The final round determines each score.

- `host_success` records a successful host-only emulator edit. The
  `host` column counts these runs. They earn no kernel or task credit.
- `kernel_correct` requires a passing simulator, device or speed verdict,
  or a speed check that failed only on `speed:slower` or `speed:energy`.
  False includes cases where kernel correctness was never tested.
- `correct` requires kernel correctness, a matching saved candidate,
  a changed kernel implementation (`kernel_changed`) and a
  successful agent. Its fraction over all attempts gives `fast_0`.
  For p > 0, `fast_p` also requires measured speedup strictly above p.
  Without timings these scores are unavailable.
- For file-backed kernels, `metrics.kernel_sources` lists candidate-relative
  `.cpp`, `.cc` and `.cxx` paths from kernel descriptors on successful
  `generic_op` calls. Observe simulator and device calls and the first
  untimed pass over speed cases. Exclude tests and inline descriptors.
  `changed_kernel_sources` lists submitted paths whose bytes changed
  against the starter, provided the saved snapshot matches the judge.
  This covers direct sources in `ProgramDescriptor.kernels`. It does
  not trace headers or mesh descriptors. A byte change can be cosmetic.
- `task_success` requires a full pass with agent credit. Only these runs
  contribute to mean rounds to pass. Use `task_success_rate` for the share.
- `transcript.json` summarizes Claude stream JSON or Codex JSONL per
  round. For Codex, count completed command items once and sum usage from
  completed turns. Test detection is a heuristic on successful commands.
  `skills` lists Claude skill calls. For Codex, `skill_reads` lists
  staged documents where a successful command names the file and
  returns its full text, ignoring surrounding whitespace. Combined
  output or a truncated log can miss reads. Only Claude logs currently
  provide outside-path observations.
- A run's cost and output tokens each require a value for every round.
  Aggregate cost sums the `cost_runs` runs with complete costs. If none
  report cost, it stays null. Unknown transcripts provide no test evidence.

## 7. Rules for contributions

- `PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -q -p no:cacheprovider tests`
  passes before every commit; read the count, not only the exit code.
- No local paths or internal IDs in `skill/`, `kachelofen/`, `tasks/` (public
  code); `tests/test_skill.py` checks the skill.
- numpy is the only dependency of `kachelofen` outside the device stages.
