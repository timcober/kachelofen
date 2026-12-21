"""Frozen baseline for matmul-grad-add-square: stock ttnn.matmul, rounded to BF16,
then stock ttnn.add. in0_block_w is 4 in every config: it fixes the order of
the FP32 sum over K, so all configs give the same bits.

ARMS: stock 2D configs for the speed stage's shape on a grid of at most 12 x 10 cores."""
BLOCK_W = 4


def _config(ttnn, grid, per_core, block, subblock, transpose_mcast=False):
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(*grid), in0_block_w=BLOCK_W,
        out_subblock_h=subblock[0], out_subblock_w=subblock[1],
        out_block_h=block[0], out_block_w=block[1],
        per_core_M=per_core[0], per_core_N=per_core[1],
        transpose_mcast=transpose_mcast, fused_activation=None, fuse_batch=True)


def _two_ops(inputs, *config, **kw):
    import ttnn
    kernel = ttnn.WormholeComputeKernelConfig(     # also the Blackhole config
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
        fp32_dest_acc_en=True, packer_l1_acc=True)
    dw = ttnn.matmul(inputs['g'], inputs['x'], transpose_a=True,
                     program_config=_config(ttnn, *config, **kw), compute_kernel_config=kernel)
    return {'y': ttnn.add(inputs['old'], dw)}


def _transposed(inputs, columns):
    return _two_ops(inputs, (columns, 10), (12, 13), (4, 13), (4, 1), transpose_mcast=True)


def run(device, inputs):
    """At most 8 x 8 output tiles per core and 10 x 10 cores for the small shapes. More than 80 rows take the
    transposed cut of 'mcast_t4' on the 11 x 10 cores that it uses; the simulator has no 12th column."""
    m, n = (inputs[k].shape[-1] // 32 for k in ('g', 'x'))
    if m > 80:
        return _transposed(inputs, 11)
    grid = max(1, n // 8), max(1, m // 8)
    per_core = m // grid[1], n // grid[0]
    return _two_ops(inputs, grid, per_core, per_core, (1, 4))


ARMS = {
    'mcast_t4': lambda device, i: _transposed(i, 12),
    'cols12': lambda device, i: _two_ops(i, (12, 10), (13, 12), (13, 6), (1, 3)),
}
