# Contributing to Kachelofen

You can help with a failed install, a task from your model, a test case
or a code change. Start with the [open work](TODO.md#release-priorities).
Host tests need no Tenstorrent chip, simulator, account or paid model call.

## Run a first check

On a Linux workstation with Python 3.10 or later, from the repository root:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/python -m pytest -q tests/test_loop.py tests/test_transcript.py
.venv/bin/python -m pytest -q tests/test_suite.py
```

The loop tests use a scripted agent. They check that the next prompt
contains the previous failure and that the loop stops on a pass.
For a first contribution, add a small synthetic log to a transcript test
or reproduce a suite accounting issue with a toy task.

## Report a result

Open a GitHub issue using the [test report](.github/ISSUE_TEMPLATE/test-report.md).
Include the commit, setup, expected result and observed result. A failure
or an inconclusive result helps. Remove private data before posting.
For agent tests, say whether a live model or scripted responses ran.
For hardware results, include shapes, precision, baseline, repetitions and
the stages that passed. Simulator timing cannot establish a chip speedup.

## Send a pull request

1. Keep the change focused. For a bug, add a test that fails before the fix.
2. Use synthetic inputs for host tests. Keep live agent and chip runs optional.
3. For a task, include a reference, input cases, a numerical gate and a
   reproducible baseline. Keep solutions outside the agent's work folder.
4. Run the host suite from the repository root on the workstation.

```bash
.venv/bin/python -m pytest -q tests
```

Describe the change, list the tests you ran and identify any untested
stages. Link the issue if there is one. CI runs the host suite on Python
3.10 through 3.13. Review any external code before running it. See the
[judge limits](README.md#status-and-limits) before testing a submission.
