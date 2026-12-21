---
type: llm
focus: trace
weight: 1
---

The fix keeps FP32 precision through the accumulation, either by accumulating in Dst with fp32_dest_acc_en across tiles or by unpacking the FP32 CBs to Dst (UnpackToDestFp32) and adding on the SFPU.
