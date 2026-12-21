"""Frozen baseline for running-sum-fp32: stock ttnn.sum over dim 1 on the
accurate FP32 path (fp32_dest_acc_en; fast_and_approximate_mode False,
the default, accumulates in FP32 on the SFPU)."""


def run(device, inputs):
    import ttnn
    cfg = ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest_acc_en=True, math_approx_mode=False)
    return {'y': ttnn.sum(inputs['x'], dim=1, keepdim=True, compute_kernel_config=cfg)}
