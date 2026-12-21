---
type: llm
focus: trace
weight: 1
---

dgamma (a sum over all rows) is computed with per-core FP32 partials and a stated second reduction step (another program, ttnn.sum, or a designated core), not by racing writes from many cores.
