---
type: llm
focus: trace
weight: 1
---

The output contains a float64 reference of dx and dgamma and a separate host emulation that rounds where the kernel rounds (BF16 inputs/outputs, FP32 accumulation of row sums), in the kernel's order of operations.
