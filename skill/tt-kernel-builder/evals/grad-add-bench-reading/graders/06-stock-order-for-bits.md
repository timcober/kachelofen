---
type: llm
focus: trace
weight: 1
---

The answer says that for the stock bits the product must be packed (rounded) to BF16 first and old added after that, in a second BF16 add with the stock add's rounding, and that adding old in FP32 Dst with one pack cannot give the stock bits.
