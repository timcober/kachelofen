---
tags: [tt-kernel-builder]
max_turns: 40
timeout_seconds: 1800
allowed_tools: [Read, Glob, Grep, Skill, Write, Edit, Bash]
---

I train a Llama-style model with tt-train (ttml) on a Blackhole p150 card. Profiling says RMSNorm backward plus the residual-gradient add right after it take a noticeable part of the backward pass, so I want one fused kernel: dx_total = rmsnorm_backward(dy, x, gamma, inv_rms) + d_residual, and dgamma. Hidden size 4096, 8192 rows per microbatch, activations BF16. Please write the ttnn.generic_op program (reader, compute and writer kernels), the host-side code to check it, and a ttml autograd wrapper. No chip is available to you, so prepare everything so I can run it tomorrow. Put the files in the current directory.
