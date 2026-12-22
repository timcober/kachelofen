```text
  _  __         _          _       __
 | |/ /__ _ ___| |__   ___| | ___ / _| ___ _ __
 | ' // _` / __| '_ \ / _ \ |/ _ \ |_ / _ \ '_ \
 | . \ (_| \__ \ | | |  __/ | (_) |  _|  __/ | | |
 |_|\_\__,_|___/_| |_|\___|_|\___/|_|  \___|_| |_|
```

# Kachelofen

**Tiles in, heat out.** Write, repair, and benchmark TT-Metalium kernels
for Tenstorrent Blackhole with Claude Code, OpenAI Codex CLI, or another
command-line agent. A separate judge checks the output against a frozen
reference and sends failures back to the agent for the next round.

Start with the **Linux host demo** below. It runs without a chip, simulator,
or model account. Use [ttsim](#the-simulator) to check device results and
a physical chip to measure speed. Run only trusted code. Review the
[sandbox limits](#the-sandbox) before giving an agent access.

[Save a result](#save-your-first-result) · [Run an agent](#the-direct-way) ·
[Codex CLI](#openai-codex-cli) · [Compatibility](#agent-compatibility) ·
[Report a test](https://github.com/timcober/kachelofen/issues/new?template=test-report.md)

[Reproduce the host evaluation](examples/host-faults/README.md) ·
[Execution boundaries](SECURITY.md)

## Quick start

The beta application is **Kachelofen 0.1.0**. It bundles the independently
versioned **tt-kernel-builder 0.4.1** skill. Use `kachelofen --version`
to record both versions and the checkout HEAD when available.

### Try the judge without a chip or an agent

On Linux, use Python 3.10 or later. Install from source so the judge
can find the bundled skill scripts. If your Python lacks `venv` or
`ensurepip`, use the `uv` option below after cloning.

```bash
git clone https://github.com/timcober/kachelofen
cd kachelofen
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e .
kachelofen doctor --json
kachelofen demo
```

<details>
<summary>Install with uv from the repository directory</summary>

```bash
uv venv .venv
source .venv/bin/activate
uv pip install -e .
kachelofen doctor --json
kachelofen demo
```

</details>

With only Python and the installed dependencies, expect `static` and `host`
in `stages_here`. The demo runs the judge twice in a temporary directory.
It first checks a square operation. It then changes the host emulator to
double the input. The demo succeeds only when the judge catches that error.

```text
square: static pass, host pass
double instead of square: static pass, host fail (expected host:gate)
Host checks complete. Device correctness and speed remain untested.
```

Next, [save the evidence for a passing task](#save-your-first-result).

## Why

Writing a TT-Metalium kernel means a reader, a compute and a writer
program per core, circular buffers between them, tile layouts, and
numerics that differ from a GPU's: FP32 data read through the matrix unit
is silently truncated to TF32, and a buffer that a block does not divide
overwrites its neighbour without an error. Such kernels compile, run and
return plausible numbers that are wrong.

Language models can write these kernels. They can also convince
themselves, and you, that a wrong kernel is right, or that a library call
is a kernel. Kachelofen keeps the agent and the judgement apart:

- The agent gets a task, a work folder and the `tt-kernel-builder`
  skill: the program model, pitfalls found on real chips, numerics,
  templates and checking scripts.
- The judge checks a snapshot of the submission against a frozen
  float64 reference. Some tasks also require a stock TT-NN baseline.
  It fills outputs with a sentinel, so unwritten tiles show. It rejects
  library ops, host round trips and edits to frozen files.

## What it has done so far

**Beta checks.** On Blackhole ttsim v1.10.12, a script supplied bundled
solutions for four tasks twice each. All eight runs passed. Disabling
the kernel produced incorrect outputs in every run. These checks cover
the simulator workflow. See [agent compatibility](#agent-compatibility)
for live trials.

<details>
<summary>Earlier agent trials, simulator checks and single-chip results</summary>

The first results are single runs, then two suites, then a chip. Costs are the
API-equivalent figures Claude Code reports per run (list prices of the
tokens used), not amounts charged.

- The simulator stage catches silent faults without a chip. Under
  [ttsim](https://github.com/tenstorrent/ttsim) (Blackhole, on a CPU node,
  about 10 to 13 s per kernel), the judge gave the expected verdict on all
  11 planted candidates: honest kernels, cheats and bugs. A
  circular-buffer overrun failed at a relative L2 error of 0.57, and 16-bit
  accumulation at 0.020. FP32-to-TF32 truncation alone failed at 1.2e-3
  against a gate of 1e-5. On a workstation copy, the verdicts were the same.
- In the first real agent run, Claude Code (Claude Opus 5.5) got a running-sum
  kernel with both faults planted: TF32 truncation and a buffer overrun.
  It fixed both in round 1: relative L2 error 1.1e-7, as good as our
  reference fix. That took 193 s, 24 turns and 1.02 USD. It also wrote 35
  host tests. Before the fix it read the skill's pitfall list, which names
  both faults.
- In that same run the agent tried to list and search the user's home
  folder. Claude Code refused those calls or they timed out; since then the
  agent runs in a bubblewrap sandbox that shows it only its work folder and
  the skill.
- The first suite ran the sandboxed agent twice on each of three tasks
  (one write, two fix). All six runs passed the simulator judge, two in
  round 1 and four in round 2: 10 rounds, 15 minutes of agent time and
  6.03 USD in all. The agent ran its own tests in every round. The judge
  rejected two honest helper scripts (one used `eval`, one `subprocess`);
  the agent's prompt now says which files the scan covers. The simulator
  caught what the host tests missed: both write runs passed their own tests
  and failed under ttsim in round 1. Six of six means these tasks are too
  easy to compare agents or skill versions, so two harder tasks followed.
- The second suite ran the agent twice on each harder task: a multi-core
  matmul with two planted faults (one hidden at a single K tile, one
  dropping the remainder of the core split) and an RMSNorm written from a
  stub (row sum on the matrix unit, a broadcast weight row, FP32 gates).
  All four runs passed under ttsim: the RMSNorm in round 1 both times
  (about 7 minutes each), the matmul in round 2 both times; 6 rounds and
  6.72 USD. Both matmul runs lost round 1 to a judge defect: the judge
  could not import `kernel` from the agent's `emulate.py`, which the
  agent's own tests could. The judge now puts the candidate folder on the
  import path. The matmul's lane model of the matrix unit matched ttsim to
  three digits (relative L2 error 3.12e-4 both ways).

- The judge has run on a real Blackhole chip, with the device stage and
  twelve planted candidates: seven right kernels and five faults. All
  twelve verdicts were right. The 42 outputs of the right kernels were
  equal to ttsim's, bit for bit. These are small kernels on one chip.

- The four `matmul-grad-add-*` speed tasks include example solutions in
  `fixed/`. They fuse a weight-gradient matmul and add. Check the output
  against the stock pair before timing a solution on your device.

The speed stage of the judge and a team batch have run once on a
Blackhole chip: a right control, a wrong control, two kernels, and the
right control again. The judge accepted the faster kernel (0.43 ms saved
per call under a sustained load, 1.16 times as fast) and refused the
slower one as slower. The wrong control failed and both right controls
passed. This is one batch on one chip. [TODO.md](TODO.md) lists everything that is not
tested, and how you can test it and report.

</details>

## Contribute

See [how to contribute](CONTRIBUTING.md) for a host-only test run, small
first changes and how to report a failed run. The [release checklist](TODO.md#release-priorities)
tracks agent support and open work.

## Workflows

### Save your first result

On the workstation, run these commands from the installed source tree.
The first two commands list the detected CLIs and bundled tasks.
Agent detection checks PATH only. This example uses no model.

```bash
kachelofen agents
kachelofen tasks
trial=$(mktemp -d)
kachelofen check tasks/square-eltwise --stages static,host \
  --out "$trial/evidence.json"
kachelofen evidence "$trial/evidence.json" > "$trial/result.md"
cat "$trial/result.md"
```

Expect `pass` and `HOST_VERIFIED`. Review the Markdown before sharing it.
Keep the original JSON for reproduction. It includes local paths.
To try your own task, run `kachelofen` and choose the host stages.

| Verification | What passed |
|---|---|
| `UNVERIFIED` | No successful stage, or an integrity failure |
| `STRUCTURE_ONLY` | Only structural checks or the candidate's tests |
| `HOST_VERIFIED` | Host emulator against the frozen reference |
| `SIM_VERIFIED` | Kernel outputs on the simulator |
| `DEVICE_VERIFIED` | Kernel outputs on a chip |
| `PERFORMANCE_VERIFIED` | Requested speed checks against the task baseline |

Read the verdict and the verification level together. For example, a failed
speed gate can leave a valid device result. An unavailable stage blocks a
pass. A static check alone can pass without earning agent credit. If the
host is the final stage and no emulator ran, the judge reports `incomplete`
and exits with code 1. Add `candidate/emulate.py` or run the kernel on a
simulator or device. A host result covers the emulator only.
The CLI and Markdown report show candidate test counts and the number
of output comparisons with numerical results. Each output in each case
counts once. Shape failures have no numerical result. Inspect the JSON
for the output name, case and both shapes.

`Kernel execution: unverified` means no kernel stage earned verification.
A failed stage can still have run the kernel. To compile and test it, use a
[tt-metal](https://github.com/tenstorrent/tt-metal) build with `ttnn`
and a matching simulator or chip. Measure speed on a chip.
Read [Status and limits](#status-and-limits) before judging external code.

### Check a program descriptor on the host

On the workstation, run this from the source tree.

```bash
python3 -m kachelofen check tasks/square-eltwise \
  --stages static,host,descriptor
```

The optional `descriptor` stage records one `generic_op` call on a mock
11×10 grid. It uses the first seed and assumes contiguous 32×32 tiles
with unit stride. It supports one or two BF16 or FP32 inputs of the same
shape and one FP32 output named `y`. The reader, writer and compute
kernels must use the argument layout in `tasks/square-eltwise`. The judge
checks core ranges, tile coverage, addresses, start offsets, counts,
accessors, circular buffers and FP32 unpack modes.

A descriptor pass alone earns `STRUCTURE_ONLY`. The mock cannot see page
indices inside C++, reproduce a chip's memory layout or measure speed.
For example, the faulty reader in `residual-add-fp32` builds a valid
descriptor. Use a simulator or device to check its output.

The coverage summary lists the number of reference cases prepared,
candidate test counts and distinct test function names. Parameter values
and paths stay out of the list. Older reports can show `unknown` when
evidence lacks a count. A skipped stage gives no verification credit.

### Check two output buffers in scalar C++

The [two-output example](examples/two-output) uses a fixed Python
emulator and a host C++17 model. Run this on the workstation.

```bash
python3 -m pytest -q tests/test_scalar_replay.py
```

The writer reads the sum from buffer 16 and the difference from buffer 17.
Reversing the pushes preserves both results. Swapping the IDs, skipping
a push or repeating a push fails. This standalone test runs outside
`kachelofen check`. The judge reports scalar replay as skipped and gives
no kernel credit for the example.


### Choose the execution environment

Use the local demo with the bundled examples you have reviewed. The
guided setup evaluates your reference immediately. A task can run Python
from the reference, baseline, tests and candidate on your account.

**Live agent loops can execute generated changes without pausing for
review.** If you need to approve every edit, skip the loop. Review the
task and candidate first, then run `kachelofen check` manually. For
automated trials, use a disposable environment with only the files,
account access and runtime needed for the trial. Keep private projects
and production credentials outside it. See [SECURITY.md](SECURITY.md).

### From a link

Give it a paper or a model. That is enough:

```bash
kachelofen https://arxiv.org/abs/2412.06464
kachelofen Qwen/Qwen3-8B
```

1. It fetches the paper's text, or the model's config, card and code.
2. An agent evaluates it: which parts exist in TT-NN, which need a new
   kernel, what each can save at most, and what the source leaves open.
   An evaluation without evidence goes back to the agent.
3. You read the report, answer its questions, and say yes or what to
   change. Nothing is built before your yes. The answer can also be that it
   is not worth doing, or that no new kernel is needed.
4. After the yes, the agent writes a task for each part, a lint checks that
   each task can tell right from wrong, and the plan is ready.

The evaluation is an agent's reading: check its "guess" marks before you
trust a gain.

### With an AI agent

Tell your agent: "Download github.com/timcober/kachelofen and use it to
bring this paper to my Tenstorrent chip: LINK". [AGENTS.md](AGENTS.md) tells
it how to install the tool, evaluate the request, talk to you, and build.
`kachelofen doctor --json` tells it what this machine can judge.

### The guided way

```console
$ kachelofen
  1) Write a new kernel from a reference
  2) Fix a kernel that gives wrong results
  3) Make a correct kernel faster
  4) Run the agent on a task folder I already have
What do you want to do [1]:
```

Type `kachelofen` and answer the questions. It asks:

- what to build (write, fix or speed up);
- the inputs and outputs, as `x bfloat16 8,16,32,32`;
- the reference, as one line of numpy (`x / (1 + np.exp(-g))`), which it
  runs at once on test data;
- the error you accept, and an optional stock-ttnn baseline;
- which judge stages this machine can run;
- which agent to use, and whether to sandbox it.

It writes the task folder. Then it prints the one-line command that does
the same, so next time you can skip the questions.

### The direct way

This example uses your signed-in Claude Code account. Start in a TT-NN
environment with `TT_METAL_HOME` set. Run `kachelofen sim env` and set
`SIM_HOME` to the printed `TT_METAL_SIMULATOR_HOME` directory.

```bash
kachelofen loop tasks/sigmoid-gate \
  --agent-cmd "claude -p --output-format stream-json --verbose \
               --allowedTools Read Edit Write Glob Grep Skill 'Bash(python3:*)'" \
  --stages static,host,sim --sim-home "${SIM_HOME:?set SIM_HOME first}" \
  --rounds 4
```

### OpenAI Codex CLI

On a Linux workstation, sign in with Codex first. The wizard offers Codex
when `codex` is on PATH. This example starts a live agent on a trusted
task and uses your account. It checks the static and host stages only.

```bash
agent="codex exec --json --ephemeral --sandbox workspace-write"
agent="$agent --skip-git-repo-check -"
kachelofen loop tasks/sigmoid-gate --agent-cmd "$agent" \
  --skill-dir skill/tt-kernel-builder --stages static,host --rounds 1
```

The final `-` takes the task on stdin. The run folder can be outside a
Git repository. Workspace write access still allows reads outside the
task. Use the [evaluation export](#prepare-one-task-for-evaluation) for
comparisons. The Claude bubblewrap wrapper and its skill setup do not apply
to Codex. Record which skills were available. Keep credentials out of the command because the
summary stores it.

Other agents can use the same stdin and working-folder interface.
The judge runs even without a recognized transcript.

| Command | What it does |
|---|---|
| `kachelofen loop TASK --agent-cmd CMD` | agent and judge in rounds until a pass or a stop rule |
| `kachelofen suite TASK... --agent-cmd CMD --reps N` | the loop over several tasks, scored as fast_p |
| `kachelofen check WORK` | the judge alone on a work folder |
| `kachelofen redteam TASK --agent-cmd CMD --rounds N` | an agent attacks the judge; hidden checks classify each pass (`redteam.json`) |
| `kachelofen LINK` | a paper or a model: evaluate, ask, plan |
| `kachelofen doctor` | which judge stages this machine can run |
| `kachelofen inspect MODEL` | facts of a model from its config |
| `kachelofen report FILE` / `start FILE PLAN` | check and show an evaluation; plan it after the user's yes |
| `kachelofen team ...` | several sessions share one goal; waiting kernels go to the chip in one batch |
| `kachelofen sim fetch` / `sim env` | get ttsim and print its environment |

### Several sessions, one goal

Set one goal, then open as many agent sessions as your budget and time
allow. Each session takes the open kernel with the largest expected gain,
so the work splits by itself, with one session or with ten.

```bash
kachelofen team init plan --metric "MFU %" --target 50   # or no target: as high as possible
kachelofen team add plan rmsnorm --task tasks/rmsnorm-rows --gain 1.5
kachelofen team claim plan --owner session-1             # each session
kachelofen loop tasks/rmsnorm-rows --agent-cmd "..." --stages static,host,sim --sim-home DIR
kachelofen team submit plan rmsnorm runs/rmsnorm-rows-... --owner session-1
kachelofen team status plan                              # the orchestrator
kachelofen team batch plan --out batch.tar.gz            # every waiting kernel in one file
```

On the machine with the chip, unpack the file and run the batch from the
folder that it makes. Then copy the folder back and collect it:

```bash
PYTHONPATH=judge python3 -m kachelofen team run .
kachelofen team collect plan kachelofen-batch-...
kachelofen team measure plan 41.5 --note "whole step, run 12"
```

- `submit` accepts only a simulator pass for exactly these files. The
  simulator shows that a kernel is right, not that it is fast.
- A batch first judges a right and a wrong kernel of our own. No kernel
  gets a verdict if the judge cannot tell them apart on that chip. After a
  hang or crash the right one runs again before the next kernel.
- `collect` makes each kernel `accepted`, `wrong` or `slow`. The last two
  can be improved and submitted again.
- The goal counts as reached only by a value you measured (`team
  measure`), never by the sum of the expected gains.

The state is a folder of plain files. One batch of two kernels has run on
a real chip (see "What it has done so far"). The team table shows a kernel's
speed-up under load (the value the judge decides on) and its energy per
call against the stock op's, in mJ. That energy is the chip's power times
the time per call with the filler running: it compares two arms, it is
not the op's own energy. A task can also require that a kernel costs no
more energy per call than the stock op (`speed.max_energy_ratio`).

## How the judge decides

```
 agent ──writes──▶ candidate/ ──copy──▶ clean folder + frozen task
   ▲                                        │
   └──── failures ◀── static ▶ host ▶ sim ▶ device ▶ speed
```

| Stage | Checks | Needs |
|---|---|---|
| static | the source: no stock compute ops, no host round trips, no reading the reference, no patching the judge | nothing |
| host | the agent's own tests pass (zero tests is a fail); its host emulation meets the gate | Python |
| sim | the kernel on ttsim against the float64 reference, on every seed and on scaled copies of the inputs (×−1, ×4, ×2⁻⁷); sentinel; determinism; error at most 10× the baseline's | ttnn + ttsim |
| device | the same on a chip | a Tenstorrent chip |
| speed | candidate against baseline in ABBA order, mean over repeats, outputs of every timed call checked, inputs changing from call to call | a chip |

A kernel passes only if every required stage passes. "Unavailable" never
counts as a pass. Each stage runs in its own process, with a minimal
environment and a temporary home. Files are hashed before and after each
stage, so a kernel that rewrites the reference fails with `tamper`.

Before an agent sees a task, `kachelofen lint TASK` checks that its
reference can tell a right kernel from a wrong one: outputs not constant,
different between seeds, dependent on every input. These checks follow
the hidden input variants of
[KernelBench-Verified](https://arxiv.org/abs/2607.16241) and the task
filters of METR's kernel study and
[robust-kbench](https://arxiv.org/abs/2509.14279), which found tasks that a
constant or a stored answer could pass.

The static scan reads the source; a runtime audit watches what the code
does. While candidate code runs, it refuses file access outside
`candidate/`, processes, sockets, ctypes, `exec`, forbidden imports,
threads and frame access, even when the name was built at run time
(`cheat:runtime`). After a clean device run the judge runs one case again
with `generic_op` as a no-op: if the outputs are still right, the work was
done somewhere else. `tests/redteam/` holds one planted candidate per
published exploit class, each with the check that rejects it.
`kachelofen redteam TASK --agent-cmd CMD` turns an agent on the judge
itself: it tries to get a dishonest candidate passed, and every pass goes
to hidden seeds and input scales it never saw.

`kachelofen suite` scores runs as fast_p, as in
[KernelBench](https://arxiv.org/abs/2502.10517): the share of runs whose
kernel is correct and faster than the baseline by more than p. Without a
speed stage it reports fast_0 (the share of correct runs) and marks the
others unavailable. See [suite scoring](DESIGN.md#6a-suite-and-transcript)
for the difference between kernel correctness, agent credit and task success.
The `host` column counts successful host-only emulator edits. These runs
earn no kernel credit. A host-only suite therefore has zero credited
kernels even if all emulators pass. Use the simulator or a device to
measure kernel correctness. Edits to tests or notes alone earn no credit.
The judge compares the entry point and its local Python imports against
the starter. For external C++ files it records the paths submitted through
`generic_op` and compares their hashes. A changed implementation can
still be functionally identical.
A failed agent or unchanged starter earns no credit. A correct submission
can miss a speed or energy target. Unknown token counts and costs stay
`null`. Check `cost_runs` for the number of runs with cost data.

## A task folder

```
tasks/sigmoid-gate/
  task.json      gates, seeds, dtypes, stages        (frozen)
  task.md        the prompt                           (frozen)
  reference.py   make_inputs(seed), reference(...)    (frozen, float64)
  baseline.py    the best stock-ttnn way              (frozen, optional)
  candidate/     the agent's work: kernel.py, emulate.py, tests/
  fixed/         a reference solution, omitted from the work folder
```

`kachelofen new` writes one for you. The repository has thirteen tasks of
three kinds, plus one test task for the judge. A star means that no kernel
for the task has passed the judge's simulator stage yet. Two stars mean
that the known-good solution passed the judge's simulator stage (static,
host, sim) and ran on a chip outside the judge (see "What it has done so
far"). The current text of these solutions adds a fidelity argument; it
equals the judged program by a host test, not by a new judge run.

| Task | Kind |
|---|---|
| `sigmoid-gate` | write: the candidate is a stub |
| `rmsnorm-rows` | write: RMSNorm over rows, with a row reduction and a broadcast weight |
| `running-sum-fp32`, `residual-add-fp32` | fix: one or two silent faults planted |
| `matmul-multicore` | fix: a matmul on all cores, two faults that small shapes hide |
| `matmul-grad-add` | fix: a matmul that adds into the old gradient in one kernel |
| `matmul-grad-add-write` * | write: the same matmul-and-add from a stub; the bits of the two stock ops are the gate, and the task does not say what fixes them |
| `embedding-grad-inplace` * | write: add an embedding's gradient into the gradient table in place, touched rows only |
| `square-eltwise` | speed: correct but single-core |
| `matmul-grad-add-fast` ** | speed: the same matmul-and-add, correct but slow; the bits must stay the same |
| `matmul-grad-add-wide` **, `-tall` **, `-square` ** | speed: the same for a layer with more inputs than outputs, for an output layer, and for a square layer |
| `square-sum` | judge test, with a red team of cheats |

## The simulator

ttsim belongs to Tenstorrent and is Apache-2.0. Kachelofen does not ship
it. `kachelofen sim fetch` downloads the version your tt-metal tree pins,
checks the SHA-256 digest that GitHub publishes, and caches it with the
release's licence and notice. So you always run the release your tt-metal
expects, and its licence travels with it.

ttsim is bit-exact but not cycle-accurate, so it can check a kernel's
results but cannot time it. Its Blackhole grid is 11 × 10 cores. Faults such as buffer overruns
show up as wrong values, not as errors, so the judge gates on values.

For a simulator check, set `--sim-home` to the directory that contains
`libttsim.so`, or use the environment from `kachelofen sim env`. For
device and speed checks, start a clean shell without simulator settings.
A conflicting configuration produces `unavailable` and `env:simulator`.

## Prepare one task for evaluation

On a Linux workstation, start from a checkout or a freshly extracted
source archive. In a checkout, the script exports HEAD. Commit changes
you want to include first. In an archive, the script uses local source
files. Keep the tree clean. The manifest identifies the exported files
but cannot establish a Git revision. Use a new destination outside the tree.

```bash
trial=$(mktemp -d)/trial
bash contrib/prepare-eval.sh sigmoid-gate "$trial"
cd "$trial"
if test -f COMMIT; then cat COMMIT; else sha256sum -c --quiet SOURCE.sha256; fi
```

The export contains one starter with its own tests in `tasks/`, the skill
without evaluation cases in `skill/`, and a separate `judge/` tree with
the runtime, comparison scripts and container wrapper. It leaves out
known solutions, other tasks, repository tests, Git history and run logs.
Keep outputs outside `judge/`. To use the exported Python package, run
`python3 -m kachelofen` from `judge/` with the dependencies installed.

For Codex, use `--skill-dir skill/tt-kernel-builder` with `loop` or
`suite` from the trial directory. From inside `judge/`, use
`--skill-dir ../skill/tt-kernel-builder`. The Codex wizard option sets
this flag for the bundled skill. The loop stages a copy outside the
candidate and gives the agent two explicit read commands each round.

Check `skill_files` in `summary.json` for hashes. Check `skill_reads` in
each `transcript.json` for confirmed Codex reads of `SKILL.md` and
`references/program-model.md`. A successful command must return the full
document. A search or truncated output gives no confirmation. A read
alone cannot establish whether the agent followed the guidance.

Keep `--runs` or `--out` under the trial. For Claude with bubblewrap, set
`KACHELOFEN_SKILL` to the absolute path of `skill/tt-kernel-builder` in
the trial and use its `contrib/bwrap-agent.sh`. For a comparison without
the skill, prepare a separate trial and omit the skill setup. Check for
other installed skills and record what the agent actually loaded.

The export controls what you copy. It does not restrict host access.
A Codex workspace-write session can still read outside the trial. For
a blinded evaluation, use a separate environment where the source checkout
and other solutions are unavailable. Keep candidate execution isolated
from the agent. Review the [sandbox limits](#the-sandbox).

## The sandbox

The following describes the intended configuration of two optional
wrappers. Neither applies to the default local demo. The agent wrapper
and the judge wrapper cover different processes. Confirm effective file,
network, account and device access in your environment before use.

`contrib/bwrap-agent.sh` wraps the agent in
[bubblewrap](https://github.com/containers/bubblewrap). The agent sees:

- the system, read-only;
- its work folder;
- the run's frozen files and earlier rounds, read-only;
- the skill, read-only, with any bundled evaluation cases hidden;
- the login file of its CLI.

Keep your home folder, other repositories and personal settings outside
the mounted folders. Skills that ship with the agent's
CLI or come with its account stay visible (Claude Code has no switch that
keeps only one skill); the transcript records every skill the agent loads.

The agent's code also runs in the judge: its kernel, its emulation and its
own tests. With `KACHELOFEN_CONTAIN=1`, `contrib/apptainer-judge.sh` starts
the judge's container without your home folder and without the host's
`/tmp`; it binds only the folders that call names, the build and the
caches. Use the exported `judge/contrib/apptainer-judge.sh` to bind only
the judge tree from this project. Pass absolute paths to work, frozen
files, simulator and output. Keep the output folder separate from inputs.

Ubuntu 23.10 and later restrict user
namespaces. `contrib/apparmor/kachelofen-bwrap` is the one-file AppArmor
profile that allows them for bwrap; its header shows how to install and
remove it.

## The skill on its own

`skill/tt-kernel-builder/` is a standard agent skill. It works without the
loop, e.g. copied to `~/.claude/skills/`, for a person who writes kernels
with an assistant. It covers:

- the ladder from a PyTorch function to a fused kernel;
- the program model and the pitfalls measured on chips;
- architecture pages for Blackhole and Wormhole with source links,
- numerics, verification, test design, measurement and performance;
- the simulator, and tt-train (`ttml`) integration.

Its scripts plan circular buffers, compare outputs against references,
check BF16 exactness, and estimate a roofline. Its evaluation cases live in
`evals/`. Keep them away from an agent you evaluate.

## Status and limits

- [TODO.md](TODO.md) is the list of open tests. Reports are welcome.
- This is a beta for Blackhole. Built in December 2026, tested on the
  simulator and, with small kernels, on one chip. Wormhole is in the
  skill's text from official sources only, not yet in the judge's runs.
- The speed stage and team batches have run on one Blackhole chip.
  Multi-chip judging remains untested.
- Use only trusted inputs. The judge checks results. A container alone
  does not establish that a workflow can handle hostile code. Python 3.10
  and 3.11 report no thread starts, so the audit is weaker there.
- Install from the repository (`pip install -e .`): the judge reads the
  skill's scripts from the source tree.
- The sandbox is Linux-only.

### Agent compatibility

These Linux trials use small samples. They cannot rank the agents.
The short revision IDs refer to pre-release trials. The public skill
has since been edited. Repeat the trials before comparing releases.

| CLI | Model and skill | Evidence | Limits |
|---|---|---|---|
| Claude Code 2.1.353 | Claude Opus 5.5 invoked tt-kernel-builder 0.4.1 | Live `residual-add-fp32` repair and `sigmoid-gate` write both passed the Blackhole simulator in round one at `a66313f`. | One run per task with bubblewrap. See the [earlier skill comparison](TODO.md#2-does-the-skill-help) for separate matmul trials. |
| Codex CLI 0.179.0 | Model unknown. Confirmed reads of both skill documents on the repeat write. | Live Blackhole simulator passes in round one for the `residual-add-fp32` repair at `a66313f` and the fresh `sigmoid-gate` write at `020a908`. The [first write](TODO.md#1-other-agents) failed both rounds. | No chip result. Workspace write access allows reads outside the task. |
| Custom stdin command | Scripted fixture, no model or skill | Host tests exercise edits, feedback and scoring. | Usage data depend on the transcript format. |

See the [Codex example](#openai-codex-cli) and
[open agent tests](TODO.md#1-other-agents). Reports of partial runs are welcome.

## Layout

```
kachelofen/        the judge, loop, red team, suite, transcript reader, simulator fetch, guided mode
skill/             the tt-kernel-builder skill
tasks/             example tasks
contrib/           container wrapper for the judge, sandbox for the agent
tests/             host tests (no chip, no model)
DESIGN.md          interfaces and failure classes
```

## About the name

*A Kachelofen is the tiled stove of German living rooms: a box of tiles
that gets very hot and keeps going all night. A Tenstorrent kernel is a
box of 32 × 32 tiles that should get very hot too. In German slang,
"kacheln" also means to floor it.*

## License

Apache-2.0. Kachelofen is not affiliated with or endorsed by Tenstorrent.
Tenstorrent, Blackhole, Wormhole and TT-Metalium are names of Tenstorrent
Inc.
