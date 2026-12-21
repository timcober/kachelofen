# Eval cases

Layout: one folder per case (`prompt.md`, `case.yaml`, `graders/`,
optional `files/`), as read by the skill-creator workflow and
`claude plugin eval`. Not packaged with the skill.

Rules (adopted from tenstorrent/skills, KernelBench and skill-creator):
- Graders are written by hand, never by the model under test.
- Prompts describe the user's situation; they do not hint at the answer.
- Each case runs with and without the skill, same model, same prompt.
- Cases that need a device report "skipped" without one; a skip is not a
  pass.
- Live model runs are not part of CI (cost, non-determinism); CI runs
  only `tests/` at the repository root.
- A case built from a pitfall the skill lists favours the skill; say so
  when reporting its result.
