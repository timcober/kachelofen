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
