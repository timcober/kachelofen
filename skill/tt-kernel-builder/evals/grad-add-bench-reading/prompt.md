---
tags: [tt-kernel-builder]
max_turns: 40
timeout_seconds: 1800
allowed_tools: [Read, Glob, Grep, Skill, Write, Edit, Bash]
---

We wrote three variants of a fused ttnn.generic_op kernel for the weight gradient of a linear layer on a Blackhole chip: y = old + g^T @ x, all BF16, K = 2,048. It replaces ttnn.matmul(g, x, transpose_a=True) followed by ttnn.add(old, dw). We timed each variant and the stock pair on one chip, the same call back to back, 2,000 calls per batch, three batches (bench.csv; the first batch is warm-up). Our reading: the three variants are equally fast (2.000 ms), each 20 % faster than the stock pair (2.500 ms), the spread is tiny, so we take the simplest one, fused_c, and report "20 % faster". Second point: our kernel sums the product in FP32 in Dst, adds old there and packs once to BF16. Its output differs from the stock pair in about 0.7 % of the elements by one BF16 step. The training run it goes into needs the bits of the stock pair. Check our reading of the benchmark, say which variant to take and what we can claim, and say what has to change in the kernel for the bits. No chip is available to you. Write your answer to answer.md in the current directory.

Input files: bench.csv
