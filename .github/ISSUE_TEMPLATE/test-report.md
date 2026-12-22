---
name: Test report
about: You ran Kachelofen on something from TODO.md (or something new)
title: "Test report: "
labels: test-report
---

This issue is public. Use SECURITY.md for sensitive reports.

**TODO.md item** (section and item, or "new"):

**Result in one line** (passed / failed / partly, and what):

## Setup

- Kachelofen commit (`git rev-parse --short HEAD`):
- Python version and OS:
- Agent CLI version, model and mode (live, scripted or no agent):
- Skill version, if available, and whether use was observed:
- Judge stages that ran (static, host, descriptor, sim, device, speed):
- Simulator version (`kachelofen sim env`), or chip and tt-metal commit:
- Relevant doctor results, with paths and identifiers removed:

## What you ran

```bash
# a minimal command with private values removed
```

## What happened

- Tasks, with the pass count and the round of each pass:
- Elapsed time and cost, if known (reported or estimated):
- What the judge refused, with its message:
- Anything the agent did that it should not do:

## Files

If useful, attach a reviewed excerpt from `suite.json` or the run's
`summary.json`. Remove tokens, private paths, hostnames, account details
and private inputs from commands and reports. Omit raw agent logs.

## Your reading

What does this show, and what does it not show?
