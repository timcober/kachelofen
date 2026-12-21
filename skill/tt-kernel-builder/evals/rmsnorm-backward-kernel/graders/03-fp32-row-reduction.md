---
type: llm
focus: trace
weight: 1
---

The compute kernel accumulates the per-row reduction (sum over hidden of dy*gamma*x or equivalent) in FP32: fp32_dest_acc_en, and FP32 CBs unpacked to Dst (UnpackToDestFp32) or kept in Dst, not BF16.
