# Kachelofen release work and open tests

This list tracks completed checks and open work. Report failed tests as
well as passes. Include the revision and the stages you ran.

How to report: open an issue with the "Test report" template
(`.github/ISSUE_TEMPLATE/test-report.md`). One report per item. Results go
into this list and into the README's "Status and limits" with your name,
if you want that.

## Release priorities

The first goal is a GitHub beta that others can install, test and improve.
Use host fixtures for development. Record the version and task for each run.

See the [proposed maintenance roadmap](todo/README.md) for judge fixes,
verification coverage, evidence, packaging and isolation checks after the beta.

### 0.1.0 beta checklist

P0 items block the release. P1 items help new users. P2 items can wait.
Use the existing tests below for live trials.

Short revision IDs below identify pre-release test builds. The public
history starts with the sanitized source. Repeat simulator checks when
changing a workload or the skill.

#### P0 · Release checks

- [x] **Local working tree, 22 Dec.** The 219 selected host tests passed
  on Python 3.12.12. The two warnings were expected in tasklint.
  The extracted source passed the [host check](contrib/check-beta.sh)
  on Python 3.10.19, 3.11.0rc1, 3.12.12 and 3.13.5. Repeat stable 3.11
  on the hosted matrix. These results cover the local source only.
- [ ] **Before accepting untrusted submissions**, obtain the independent
  review described in [SECURITY.md](SECURITY.md). Keep this beta limited
  to trusted inputs.

- [x] **S** Generate embedding IDs and transcript events synthetically.
  Keep the original data and internal development history out of releases.
- [x] **S** Release control at `652a32c`. All six square outputs matched
  exactly on Blackhole ttsim. The disabled kernel produced wrong outputs.
  Repeat this control at the revision selected for the tag.

- [x] **M** Fix false agent credit on a passing host emulator. At
  `93c5b30`, a scripted agent that only created `candidate/note.txt`
  on `residual-add-fp32` earned `fast_0 = 1.00`, `kernel_correct = true`
  and task success for `static,host`. The kernel was byte-identical to
  the known faulty starter. The regression now preserves the host pass
  and awards zero credit. Tests cover an emulator repair, mismatched
  snapshots and kernel and helper repairs with a fake backend. The check
  uses static imports. Confirm a causal improvement with a starter control.
- [x] **S** Square control at `a66313f` on 21 Dec. All six simulator
  hashes matched. Disabling the kernel produced wrong outputs.

- [x] **M** Separate structure from numerical checks. Reproduce the
  unimplemented `sigmoid-gate` case. Require a host comparison for a
  host-only pass. Give no agent credit for structure alone. Retain the
  last verified level if a later check fails or cannot run.
- [x] **S** Check simulator configuration before execution. Refuse device
  and speed stages if the shell selects a simulator. Confirm both paths
  with a fake backend. Keep the hardware check open below.
- [x] **M** Export from a checkout or an extracted source archive. Pin
  the checkout to HEAD. Hash the archive export. Test both layouts and
  exclude solutions, judge tests and skill evaluations.
- [x] **S** Distinguish application 0.1.0 and skill 0.4.1 in the CLI,
  README and changelog. Show checkout HEAD when available.
- [x] **M** Test an extracted ZIP without Git metadata. On 21 Dec the
  installed demo and 73 focused tests passed on Python 3.10.19, 3.11.14,
  3.12.12 and 3.13.5. All 14 exports matched their Git source files
  byte for byte. All 14 SHA-256 manifests verified.
- [x] **S** Full host suite on 21 Dec. All 911 tests passed. The two
  warnings came from intentional nonfinite and overflow cases in tasklint.
- [ ] **S** At tag time, compare the published archive checksum with the
  local release file. Repeat the demo and single-task export on the download.
- [x] **S** Repeat the simulator smoke test at `93c5b30`. On 21 Dec,
  `square-eltwise` passed static, host and Blackhole ttsim v1.10.12.
  All six reference hashes matched. Disabling the kernel gave wrong
  outputs as expected. No agent ran. Device speed remains untested.
- [ ] **S** Complete the hosted checks below before tagging the beta.

#### P1 · First use and feedback

- [x] **S** Add `demo`, `agents` and `tasks`. Show local agent discovery,
  demo availability and runnable stages in `doctor`.
- [x] **M** Render judge evidence as Markdown with verification level,
  timings, failure classes, numerical cases and speedup where present.
- [x] **S** Add a short walkthrough, bug and feature templates, and
  private reporting instructions.
- [x] **S** Verified private vulnerability reporting on GitHub.
- [x] **M** Live repair at `a66313f`. Codex and Claude each repaired
  `residual-add-fp32` in round one. Both corrected the reader block
  offset. All six simulator output hashes matched independent FP32 sums.
- [x] **S** Claude passed `sigmoid-gate` in round one at `a66313f` with
  the original skill. All 36 host tests and six simulator cases passed.
  Maximum relative L2 was 5.972e-8 and absolute scale bias was at most
  6.402e-9. Both limits were 1e-4.
- [x] **S** The isolated `ttnn.RuntimeArgs()` change passed descriptor
  construction after updating the host mock. All 11 host tests passed.
  NCRISC compilation then failed at the legacy `dataflow_api.h` include.
- [x] **S** The third diagnostic passed all 11 host tests and six
  Blackhole simulator cases after selecting `api/dataflow/dataflow_api.h`.
  All six readback hashes matched an independent reconstruction. Worst
  relative L2 was 2.91e-7. The two original Codex rounds remain failures.
- [x] **M** Record external C++ sources submitted to `generic_op`.
  Host fixtures cover simulator, device and speed stages. Only changes
  to submitted file paths in the matching judged snapshot earn credit.
  Tests, unrelated sources and inline path strings earn none.
- [x] **S** Replay the include-only edit at `020a908`. Only `gate.cpp`
  earned credit. The snapshot and all six simulator output hashes matched
  the assisted repair. Exclude this scripted control from agent comparisons.
- [x] **S** Linux skill examples use `python3`. Both `cb_plan.py -h`
  and `--help` print usage and exit successfully. The JSON example passed
  in a shell with only `python3` on PATH.
- [x] **S** Ran the section 1 command in a clean Linux shell with TT-NN
  and Python 3.10.19. A scripted command copied the bundled solutions.
  All four tasks passed twice in round one. Each report identified the
  selected Blackhole ttsim v1.10.12 library by SHA-256. All eight negative
  replays produced wrong outputs. Exclude these runs from agent scores.
- [ ] **M** Record a 30–60 second terminal demo of a real repair. Show
  the first failure, agent edit, simulator pass and evidence summary.
- [ ] **S** Ask an external tester to install the ZIP on a clean machine.
  Collect setup time, first failure and feedback through the issue forms.

#### P2 · After the beta

- [ ] **M** Prototype a native OpenAI API adapter if CLI users need it.
  Keep it optional. Compare the same task and transcript with Codex CLI.
- [ ] **M** Package a reproducible benchmark collection with task hashes,
  environment, budgets, seeds, controls and raw evidence.
- [ ] **L** Test multi-agent search, evolutionary selection and persistent
  memory against the sequential loop. Use the matched budgets below.
- [ ] **L** Consider other accelerators after a second backend has a
  numerical reference and controls. Defer broad comparisons and a paper.
- [ ] **L** Revisit a dashboard, leaderboard and hosted benchmarking
  service after contributor demand and independent result checks.

### First, make results reliable

- [x] **Agent credit**. A failed command, timeout or unchanged passing
  starter earns no credit. Retain the observed verdict separately.
- [x] **Correctness and speed**. Test slow correct, fast wrong and untimed
  submissions separately. Report task success and cost coverage.
- [x] **Agent records**. Parse Claude and Codex transcripts. Keep unknown
  usage and cost distinct from zero. See [scoring](DESIGN.md#6a-suite-and-transcript).
- [ ] **Judge evidence** (section 5). Confirm winning changes independently
  before publishing performance claims. Link the exact control, cases,
  chip and build. Describe what each stage actually verifies.

### Next, make the GitHub beta easy to try

- [x] **First run**. [Quick start](README.md#quick-start) and CI run
  `doctor` and `kachelofen demo`. The example checks the installed
  command on a correct square and a deliberately wrong host emulator.
- [x] **Agent setup**. Discover Codex in the wizard and document the
  noninteractive command. Keep the custom command option.
- [x] [Single-task export](README.md#prepare-one-task-for-evaluation).
  Export all 14 tasks individually. Check the real bubblewrap mounts with
  a stand-in command. Check local Codex 0.179.0 discovery with and without
  the skill link in trials with a fresh profile.
- [x] Claude invoked the skill through the current wrapper on the repair.
- [x] Stage the skill explicitly for Codex. With a scripted local
  endpoint, Codex CLI 0.179.0 returned both full documents. Replaying
  the three previous live Codex round logs confirmed zero full reads.
- [x] Repeat the autonomous [sigmoid write](#1-other-agents) at `020a908`.
  Confirmed both document reads and simulator correctness separately.
  The trial did not test read isolation.
- [x] [Compatibility table](README.md#agent-compatibility). Keep live,
  scripted, simulator and chip evidence separate. Record unknowns.
- [x] **Local beta checks, 21 Dec**. Installed the staged source in clean
  environments on Linux. The demo and 39 focused tests passed on Python
  3.10.19, 3.11.14, 3.12.12 and 3.13.5. Checked the license files, local
  documentation links and default output exclusions.
- [ ] **On GitHub**. Check the hosted test matrix at the intended commit.
  The public README and test report template loaded as a visitor.
  GitHub required sign-in to submit a report. Recheck the
  release notes and version before tagging. Keep simulator and device claims
  scoped to the configurations tested.

### Useful for training when time permits

- [ ] Give the next round structured feedback on time under load, stock
  time, energy, memory and stalls where available. Label estimates and
  missing counters. Include one test that replays a saved report.
- [ ] Keep the best correct candidate across rounds. Track parent, change,
  shape and budget. Detect repeated candidates. Compare small branching
  searches with the sequential loop under equal evaluation budgets.
- [ ] Show the latency, energy and memory tradeoffs of correct candidates.
  Confirm the winner on fresh inputs. Check the effect on a complete
  operation chain and training step before claiming a model speedup.
- [ ] Index prior wins and failures by operation, shape, precision, chip and
  software version. Record the hypothesis before testing. Keep held-out
  cases out of retrieval and record misses as well as successes.

### Later, if there is demand

- [ ] Add direct API or local model adapters if the CLI interface falls
  short. Use the same event fixtures and judge for each.
- [ ] Grow a versioned task set with contributor examples, tuned controls
  and held-out shapes. Compare skills or agents only with matched tools,
  budgets and independent repetitions. Report time and cost per valid
  solution with coverage. Defer a leaderboard and a separate paper.

## 1. Other agents

Claude Code has run live tasks. On 21 Dec, Codex CLI 0.179.0 used a local
scripted Responses endpoint to edit a toy emulator. The host judge passed
the edit. After the parser fix, a live Codex host repair on the same
toy problem passed in one round (21 Dec, CLI 0.179.0, ChatGPT login,
`--ignore-user-config`). The parser reported two successful commands,
pytest, 40,197 input tokens and 222 output tokens. Cost was unavailable.
The toy run covers only the host path.

- [x] Live Codex CLI repair and write at `a66313f`. The repair passed
  the simulator in one round. The `sigmoid-gate` write passed host
  checks twice but failed at `KernelDescriptor` with `std::bad_cast`
  both times. The nested lists differed from the pinned runtime argument
  type. Round two added only `defines=[]` to the descriptor. The log
  records failed skill reads. Model and cost remain unknown.
- [x] Live Codex CLI 0.179.0 write at `020a908` on 21 Dec. Starting
  from the original `sigmoid-gate` stub, Codex read the complete staged
  `SKILL.md` and `references/program-model.md`. It embedded the C++ in
  `kernel.py`. All 13 host tests and six Blackhole simulator cases passed
  in round one of two allowed. Maximum relative L2 was 5.157e-8. One
  successful repeat cannot establish the effect of the skill.
- [ ] Gemini CLI
- [ ] any other agent or a local model

On a workstation with TT-NN installed, run the suite twice per task.
Set `TT_METAL_HOME` and `AGENT_CMD` first. Use trusted tasks and review
agent access. Run `kachelofen sim env` and set `SIM_HOME` to the printed
`TT_METAL_SIMULATOR_HOME` directory. Then run the following commands.

```bash
kachelofen suite tasks/sigmoid-gate tasks/running-sum-fp32 \
  tasks/matmul-multicore tasks/rmsnorm-rows \
  --agent-cmd "${AGENT_CMD:?set AGENT_CMD first}" --reps 2 --rounds 4 \
  --sim-home "${SIM_HOME:?set SIM_HOME first}" \
  --stages static,host,sim --out runs/my-agent
```

Report: the agent and its model, the pass count per task, the round of
each pass, time and cost, and what the judge refused. Also say whether
the agent read the skill.

## 2. Does the skill help?

All ten suite runs passed with the skill. One run without the skill
exists (below); it showed no difference on its two tasks.

- [x] the same suite with and without `skill/tt-kernel-builder`, same
  agent: once (2026-12-20; Claude Opus 5.5, two tasks, 2 runs per task
  and arm, 4 rounds each). Fix task: 2/2 in both arms, all in round 1.
  Write task (`matmul-grad-add-write`): 0/2 in both arms; no kernel in
  either arm built on the simulator. Undecided: no measured effect of the
  skill on these two tasks. The skill has no page on the matmul compute
  API (headers and init calls of the pinned tt-metal), where both arms
  failed
- [ ] a skill page on the pinned tt-metal's matmul compute API: the
  headers (`api/compute/matmul.h`), the init calls (`matmul_block_init`
  and its arguments; what replaced `mm_init` and `mm_block_init`), and a
  minimal matmul compute kernel that builds and runs at the pinned
  version. Then repeat the suite with and without the skill (a cost
  decision)
- [ ] harder tasks that some runs fail (see item 6)

## 3. On a chip

The judge ran on one Blackhole chip with small kernels.

- [x] the speed stage (`kind: speed`) as the judge runs it: once, one
  task (2026-12-19); other speed tasks are open
- [x] `kachelofen team`: a batch of waiting kernels with controls: once,
  two kernels from one session (2026-12-19)
- [x] a team batch with kernels from several sessions: once, three classes
  from three sessions (2026-12-20). The energy gate (`max_energy_ratio`)
  failed a bit-equal kernel that was slower and dearer (`speed:energy`). A
  right control of a stock kernel against itself read `speed:impossible`,
  from a task defect and two judge defects (section 5)
- [ ] missing command `kachelofen team withdraw TEAM KERNEL --owner NAME`:
  take back a submission that is `waiting` (not yet in a batch), so that the
  kernel is `claimed` again. Today a submit that must be undone (the second
  kernel of a planned batch was refused, or the batch was given up) needs a
  hand edit of the team folder. Also open: what `team batch` leaves behind
  when it is interrupted (an unfinished tar; a `batches/ID.json` without the
  submissions' `batch.json`)
- [x] the team table shows the sustained speed-up and the energy per call
  (mJ, both arms)
- [ ] a baseline that runs a training library's op (autograd forward and
  backward, outputs read back) on the device the judge opened, or the
  judge opens the device through that library's context when the task
  asks; the timing excludes the forward. Today the stock attention
  backward has no binding outside autograd, so its task ports the stock
  kernels byte-equal and a chip control compares the port's bits with
  the library's op
- [ ] more than one chip under the judge
- [ ] `matmul-grad-add-tall` at HiFi3
- [ ] the `fidelity` argument of the four fused tasks as one change
- [ ] `embedding-grad-inplace`: no kernel has run on the simulator or a chip

## 4. Wormhole

The skill's Wormhole page is written from official sources only. The
authors measured nothing on Wormhole, and the judge has not run there.

- [ ] the simulator stage for Wormhole
- [ ] the device stage on a Wormhole card (n150, n300)

## 5. The judge

The judge is built to catch an agent that cheats. It is not a security
boundary against hostile code.

- [x] speed: warm up every distinct timed case on both arms before timing, and
  index cases per arm (ABBA with one shared counter gave the arms disjoint
  cases in a norm control); tasklint: a speed task without
  make_speed_inputs whose cases differ in shape fails. Done for `speed`,
  `time_arms` and the first batch under load; host tests and plants only,
  no chip run yet
- [x] speed, a right control that runs the stock program (an A/A test):
  stock against stock cannot pass the gate under load (it needs a gain
  above the noise), with or without the extra copy into the judge's
  buffer. Such a task is named
  `*-ctl-right`, sets `"candidate_is_stock": true` and has no
  `min_sustained_speedup`; the time under load is still measured, and the
  card's reader reads it in a band around 1 fixed before the run.
  `kachelofen lint` allows this case only. Host tests only, no chip run yet
- [ ] the agent prompt names every static rule the judge applies and the
  `emulate(**inputs) -> {name: array}` contract ("ttnn module as a
  value" and "except without raise" cost round 1 of every write run in the
  suite with and without the skill; a bare array from emulate cost a round
  in each arm). Done on the host: the
  prompt renders `anticheat.STATIC_RULES`, a test ties every class the
  scan emits to it, and a contract break names the contract. Open: the
  next agent run
- [x] failure messages keep the compiler's first error line when they are
  cut to 2,000 characters (one build message lost it); host tests
- [ ] chip: leave the device as it was found. A team batch left its chip at
  AICLK 1350 MHz; it was at 800 before, and a later clean open and close
  brought it back. The chip stages close the device in a `finally`, so some
  exit path skips the close: find it. The batch runner should check the idle
  clock before and after each kernel and name the stage that left it high
- [ ] known open in the judge: candidate code runs in the judge's own
  process. It can leave a function where the judge calls it later, for
  example a replaced method that runs after the kernel returns, or a
  `weakref.finalize` callback. At that moment no candidate code is on the
  stack, so the runtime audit cannot see who set it up, and the function
  can reach the judge's variables, including the report key. Until the
  verdict comes from a clean process (replay of the recorded `generic_op`
  calls, device-side timing), the checks stop accidental and lazy
  cheating, not a determined candidate
- [ ] a red-team run with an agent other than Claude Code
  (`kachelofen redteam TASK --agent-cmd CMD --rounds N`)
- [ ] Python 3.10 and 3.11: thread starts are refused by other means than
  the audit event; an independent check of this is welcome
- [ ] the sandbox on a distribution other than Ubuntu 24.04
- [ ] macOS and Windows (WSL): the sandbox is Linux-only; nothing was tried

## 6. Tasks

- [ ] tasks of intermediate difficulty between the repair and write cases
  in section 2
- [ ] a task for an operation outside matmul, norm and running sum:
  a scan or recurrence, a convolution, an optimizer step
- [ ] a task from your own model: `kachelofen LINK` writes the plan

## 7. From a paper or a model link

- [ ] `kachelofen LINK` on a paper and on a model the authors did not try;
  report whether the evaluation named the right kernels
