"""Frozen baseline for rmsnorm-rows: stock ttnn.rms_norm on the FP32 path.

ttnn.rms_norm returns the input's dtype, so x and g are cast to FP32 first
(exact for BF16 values); fp32_dest_acc_en with HiFi4 and
math_approx_mode False selects the FP32 reduction in the layernorm kernel.
"""


def run(device, inputs):
    import ttnn
    x = ttnn.typecast(inputs['x'], ttnn.float32)
    g = ttnn.typecast(inputs['g'], ttnn.float32)
    cfg = ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest_acc_en=True, math_approx_mode=False)
    return {'y': ttnn.rms_norm(x, epsilon=1e-6, weight=g, compute_kernel_config=cfg)}
