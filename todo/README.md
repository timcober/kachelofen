# Proposed maintenance roadmap

These versions suggest an order of work. The [release checklist](../TODO.md#release-priorities)
tracks actual release decisions. Start each fix with a failing synthetic
test and a passing control. Keep the public CLI and Python APIs compatible.

## 0.1.1 · Correctness and diagnostics

Checked items passed local host tests. This version is unreleased.

- [x] **P0 · Compare shapes before flattening.** In
  [compare.py](../skill/tt-kernel-builder/scripts/compare.py), reject a
  3×2 result for a 2×3 reference even when the flattened values match.
  Distinguish a scalar from a length-one vector. Report the output, case
  and both shapes. Check the host verdict as well as the comparator.
- [x] **P0 · State what ran.** In the CLI and Markdown report, separate
  emulator comparisons from candidate tests and actual kernel execution.
  Keep the existing verdict labels. A correct emulator with a faulty
  kernel must show that the kernel remains unverified on a host-only run.
- [x] Compare finite values, NaNs, positive infinity and negative infinity
  by position. Test a moved NaN and exchanged infinities with equal counts.
  Keep the task linter's finite-reference requirement.
- [x] Extend the [compiler diagnostic tests](../TODO.md#5-the-judge).
  Preserve the first real file, line and error within the message limit
  when a long command includes `-Wno-error`. Show the traceback cause
  even when cleanup messages follow it. Keep raw logs out of public reports.
- [x] Validate path arguments in [the judge wrapper](../contrib/apptainer-judge.sh).
  A missing directory after `check`, `--path`, `--frozen` or `--out`
  should print usage and exit 2 before dispatch. Use a fake launcher to
  check the final argument list and binds for valid calls and custom scripts.
- [x] Keep all stage rows together in the Markdown table. Put speed details
  below it. Test a speed stage followed by an integrity failure.

## 0.2.0 · Verification coverage

- [x] Give each report a coverage summary. Show reference cases, emulator,
  candidate test names and counts, descriptor checks, scalar C++ replay,
  simulator, device and performance separately. Distinguish passed, failed,
  unavailable and skipped checks. Preserve the strongest verified level
  alongside the overall verdict.
- [x] Offer an optional host descriptor check using the recording mock in
  [test_task_programs.py](../tests/test_task_programs.py). Check tile
  coverage, runtime arguments, strides and circular-buffer constraints.
  Identify the grid and the operations the mock actually models.
- [x] Add a [two-output scalar C++ example](../examples/two-output). Read outputs by buffer ID.
  Reversing valid push order must pass. Swapping buffer IDs, missing a
  push or duplicating a push must fail with the emulator unchanged.
- [x] Let tasks declare planted faults and the check expected to catch each
  one. Run the clean control first. Report escaped faults and failures for
  the wrong reason. Include wrong rounding, missing tiles, swapped outputs,
  incorrect strides and damaged padding.
- [x] Add opt-in bitwise host checks per output. Declare the dtype and
  representation, including widened BF16. Report the differing word count,
  signed-zero count and first differing index. Preserve numerical defaults,
  baseline equality and in-place keep masks. Test both signs of zero.
- [x] Let each emulator output request logical or padded comparison. Report both
  shapes and the extent checked. A changed padding word must fail padded
  mode. Missing requested padding must yield incomplete coverage.
  See the [host evaluation](../examples/host-faults/README.md).
- [ ] Verify device padding through actual device readback. The host
  evaluation uses synthetic padding only.

## 0.3.0 · Evidence and code organization

- [ ] Version the task and evidence schemas. Share validation across the
  CLI, judge and team tools. Read existing fixtures and explain unsupported
  versions before starting a run.
- [ ] Record the frozen task, reference and candidate digests, case IDs,
  seeds, shapes, precision, comparison scope, controls, chip, build and
  simulator identity. Reuse existing hashes. Keep local paths private.
- [ ] Add `kachelofen evidence diff before.json after.json`. Show coverage,
  correctness and performance changes. Flag incompatible inputs, hardware,
  builds or baselines before reporting a speed comparison.
- [ ] Add `kachelofen evidence replay result.json`. Resolve and verify the
  recorded artifacts, identify missing inputs and reproduce a host fixture.
  Require explicit selection for stages that execute code on hardware.
- [ ] Extract report formatting and replay from [check.py](../kachelofen/check.py)
  into an evidence package. Test JSON, CLI and Markdown against one fixture.
- [ ] Separate host, device and performance checks in
  [stages.py](../kachelofen/stages.py). Share comparison rules across them.
  Keep measurement code in `baseline.py` and evaluation integrity checks
  in `anticheat.py`. Preserve imports and stage results during each move.
- [ ] Separate team CLI parsing from state transitions in
  [team.py](../kachelofen/team.py). Cover owner checks, interrupted batches
  and the existing [withdraw proposal](../TODO.md#3-on-a-chip).

## 0.4.0 · Resource planning, installation and isolation

- [ ] Extend the buffer and roofline tools with logical and padded tensor
  sizes, per-bank DRAM allocation, largest contiguous allocation, temporary
  buffer lifetimes and bytes moved per operation. Compare a streaming
  example with one that retains every output. Label estimates and compare
  them with allocator readings when available.
- [ ] Build a self-contained wheel with the skill scripts and demo assets.
  Install it in a clean environment outside the checkout. Run `doctor`,
  the demo and a single-task export on each supported Python version.
- [ ] Document trusted local execution and isolated execution separately.
  Extend `doctor` to report agent and judge isolation independently.
  Distinguish installed tooling, requested settings and verified isolation.
  Report unknowns explicitly.
- [ ] Define least-privilege defaults for disposable evaluation environments.
  Document required mounts, credential access, network access and device
  selection. Set time, memory, process and output limits. Test that a limit
  stops the job, preserves diagnostics and leaves the next job clean.
- [ ] Record dependency versions, build inputs and release checksums.
  Verify the published wheel and source archive against the release record.
- [ ] Require an independent security review before accepting untrusted
  submissions. Document the execution boundaries and unresolved risks.
  Follow [SECURITY.md](../SECURITY.md) for private reporting.

Keep the [longer-term proposals](../TODO.md#p2--after-the-beta) for
dashboards, additional backends and autonomous multi-agent search behind
the verification work. Revisit them when the same reports can compare
coverage and results across runs.
