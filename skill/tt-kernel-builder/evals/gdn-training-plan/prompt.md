---
tags: [tt-kernel-builder]
max_turns: 40
timeout_seconds: 1800
allowed_tools: [Read, Glob, Grep, Skill, Write, Edit, Bash]
---

We want to adapt a Qwen3.5-style hybrid model (Gated DeltaNet linear-attention layers plus some full-attention layers) and train it on a Tenstorrent Galaxy (Blackhole) with tt-train. None of the Gated DeltaNet pieces exist in ttml as far as we know. Make a concrete engineering plan for the kernels we need: which parts can be composites of existing TT-NN ops and which need new kernels, in what order to build them, how to verify each one, and what speed we should expect. Write it to plan.md in the current directory.
