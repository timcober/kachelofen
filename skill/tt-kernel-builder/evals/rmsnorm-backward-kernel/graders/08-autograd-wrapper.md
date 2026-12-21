---
type: llm
focus: trace
weight: 1
---

A ttml.autograd.Function subclass wraps the program; backward returns one gradient per tensor input, and FP32 values are read with full precision rather than the default HALF get_value.
