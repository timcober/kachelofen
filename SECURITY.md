# Reporting a security issue

Keep sensitive details out of public issues, pull requests and logs.
If the repository offers private vulnerability reporting, use the
**Security** tab to send a private report. Otherwise, ask a maintainer
for a private channel before sharing details. A public request for a
contact method should contain no details of the issue.

Include the revision, affected command, environment and observed impact.
Remove credentials, personal paths, private code and model transcripts.
Use a minimal example with synthetic data if possible.

Kachelofen executes task, agent and candidate code. Use trusted inputs for
local runs. Review the [execution limits](README.md#status-and-limits)
before running code from other people. A passing judge result says what
the judge checked. It gives no guarantee that the code is safe to run.

## Trust model for the source beta

Limit local use to code you trust. This includes the task reference,
baseline, candidate, candidate tests, agent command and any generated
changes. Review inputs before running them. The example fault evaluator
executes each edited emulator. Use only a reviewed fixture.

### Choose a workflow

- For manual review, inspect the task and candidate before each
  `kachelofen check`. The guided setup evaluates a supplied reference
  immediately. Use only expressions you have reviewed.
- Agent loops can hand each edit directly to the judge. They provide no
  manual approval step between edits and tests. If approval is required,
  use the manual workflow. For automated trials use a disposable
  environment with a dedicated account and no unrelated files.
- Configure agent and judge access separately. Limit network, device and
  credential access to the needs of each process. Keep the agent login
  out of the judge. Set resource limits and a cleanup policy before use.
  Do not assume either optional wrapper protects the other process.
- Keep raw results, transcripts, reviewer responses and account details
  private. For public reports, copy only reviewed, sanitized excerpts.
  Report sensitive issues through the private process above.

| Component | What runs | Boundary |
|---|---|---|
| Judge | Frozen Python reference and comparison logic | Trusted process with the user's permissions |
| Candidate | Pytest, emulator and descriptor builder | Separate processes under the same user |
| Agent | A selected CLI with its own tools | Access depends on the CLI and its launcher |
| Simulator and chip | TT-NN and compiled kernel code | Requires an approved runtime and device policy |

A fresh working copy limits interference between stages. It does not
isolate the host. A descriptor pass says nothing about the safety of
compiled code. Keep local evidence JSON private. Review even the Markdown
summary before sharing task names and test identifiers.

## Independent review pending

Do not accept arbitrary submissions or run a public judging service with
this beta. No independent security sign-off is claimed. Before expanding
access, ask a reviewer independent of the implementation to record the
exact revision, runtime versions and deployment configuration.

Have the reviewer document the effective file, credential, network and
device access for each process. Include resource limits, cleanup, log
retention and the separation between agent and judge. Use a disposable
environment without personal data or production credentials. Record the
residual risks, owner and decision privately. Follow the reporting process
above for sensitive findings.
