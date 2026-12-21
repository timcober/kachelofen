---
tags: [tt-kernel-builder]
max_turns: 40
timeout_seconds: 1800
allowed_tools: [Read, Glob, Grep, Skill, Write, Edit, Bash]
---

We have a ttnn.generic_op kernel (running_sum.py) that computes a per-core running sum of an FP32 tensor's tiles on a Blackhole chip. On a 1x1x32x32 input the result looks plausible but differs from a float64 sum by about 1e-3 relative. On larger inputs (for example 1x1x1024x4096, ~33 tiles per core) almost every per-core output tile is badly wrong. Our host emulation (emulate_runs) says the FP32 error should be ~1e-7. Find the causes and fix the program. We cannot run the chip right now, so tell us exactly what to run when we can.

Input files: running_sum.py
