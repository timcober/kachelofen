"""Frozen baseline for matmul-grad-add-write: the two stock ops that the
kernel replaces, ttnn.matmul and then ttnn.add. The judge compares the
candidate's output with this one bit for bit."""
BLOCK_W = 4


def _config(ttnn, grid, per_core, block, subblock):
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(*grid), in0_block_w=BLOCK_W,
        out_subblock_h=subblock[0], out_subblock_w=subblock[1],
        out_block_h=block[0], out_block_w=block[1],
        per_core_M=per_core[0], per_core_N=per_core[1],
        transpose_mcast=False, fused_activation=None, fuse_batch=True)


def run(device, inputs):
    """At most 8 x 8 output tiles per core."""
    import ttnn
    m, n = (inputs[k].shape[-1] // 32 for k in ('g', 'x'))
    grid = max(1, n // 8), max(1, m // 8)
    per_core = m // grid[1], n // grid[0]
    kernel = ttnn.WormholeComputeKernelConfig(     # also the Blackhole config
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
        fp32_dest_acc_en=True, packer_l1_acc=True)
    dw = ttnn.matmul(inputs['g'], inputs['x'], transpose_a=True,
                     program_config=_config(ttnn, grid, per_core, per_core, (1, 4)),
                     compute_kernel_config=kernel)
    return {'y': ttnn.add(inputs['old'], dw)}
