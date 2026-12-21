"""Frozen baseline for square-sum: the best stock ttnn path.

typecast to FP32 first, so that each BF16 square is exact; the sum uses
the accurate FP32 reduction (fp32_dest_acc_en, fast_and_approximate_mode
False, the default).
"""


def run(device, inputs):
    import ttnn
    cfg = ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest_acc_en=True, math_approx_mode=False)
    x = ttnn.typecast(inputs['x'], ttnn.float32)
    sq = ttnn.square(x)
    return {'y': ttnn.sum(sq, dim=1, keepdim=True, compute_kernel_config=cfg)}
