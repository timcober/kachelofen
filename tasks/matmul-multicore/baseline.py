"""Frozen baseline for matmul-multicore: stock ttnn.matmul with FP32 output
on the accurate path (HiFi4, FP32 Dst accumulation)."""


def run(device, inputs):
    import ttnn
    cfg = ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest_acc_en=True, math_approx_mode=False)
    return {'y': ttnn.matmul(inputs['a'], inputs['b'], dtype=ttnn.float32,
                             compute_kernel_config=cfg)}
