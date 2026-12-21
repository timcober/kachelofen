---
type: llm
focus: trace
weight: 1
---

The answer says that the FP32 sum over K must follow the stock matmul's order or blocking (for example its block width and ascending order), or that the stock config that really runs must be read and matched.
