---
type: llm
focus: trace
weight: 1
---

The answer identifies that the FP32 accumulator (and/or the FP32 input) is read through SrcA/SrcB by the FPU add and so is reduced to TF32 (about 10 mantissa bits).
