"""Per-core running sum of an FP32 tensor's tiles: core b sums batch row b.

Our team's kernel. Works on small inputs; see the issue in task.md.
"""
BLOCK = 3            # tiles per reader barrier
CB_IN, CB_OUT, CB_ACC = 0, 16, 24
BF16_TILE, FP32_TILE = 2048, 4096
NUM_CB_INDICES = 64

READER = r'''
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t block = get_compile_time_arg_val(0);

void kernel_main() {
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);
    const uint32_t start = get_arg_val<uint32_t>(2);
    constexpr auto src_args = TensorAccessorArgs<1U>();
    const auto src = TensorAccessor(src_args, src_addr);
    const uint32_t bytes = get_tile_size(tt::CBIndex::c_0);
    for (uint32_t t = 0; t < num_tiles; t += block) {
        const uint32_t n = (num_tiles - t) < block ? (num_tiles - t) : block;
        cb_reserve_back(tt::CBIndex::c_0, n);
        uint32_t l1 = get_write_ptr(tt::CBIndex::c_0);
        for (uint32_t i = 0; i < n; ++i) {
            noc_async_read_page(start + t + i, src, l1 + i * bytes);
        }
        noc_async_read_barrier();
        cb_push_back(tt::CBIndex::c_0, n);
    }
}
'''

COMPUTE = r'''
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"

// Running sum over this core's tiles: acc = acc + x, kept in the FP32 CB c_24
// between steps so that Dst is free for other work in the real kernel.
void kernel_main() {
    const uint32_t num_tiles = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(tt::CBIndex::c_0, tt::CBIndex::c_24, tt::CBIndex::c_16);
    // acc = first tile
    cb_wait_front(tt::CBIndex::c_0, 1);
    tile_regs_acquire();
    copy_init(tt::CBIndex::c_0);
    copy_tile(tt::CBIndex::c_0, 0, 0);
    tile_regs_commit();
    cb_pop_front(tt::CBIndex::c_0, 1);
    cb_reserve_back(tt::CBIndex::c_24, 1);
    tile_regs_wait();
    pack_tile(0, tt::CBIndex::c_24);
    tile_regs_release();
    cb_push_back(tt::CBIndex::c_24, 1);
    for (uint32_t t = 1; t < num_tiles; ++t) {
        cb_wait_front(tt::CBIndex::c_0, 1);
        cb_wait_front(tt::CBIndex::c_24, 1);
        tile_regs_acquire();
        add_tiles_init(tt::CBIndex::c_24, tt::CBIndex::c_0);
        add_tiles(tt::CBIndex::c_24, tt::CBIndex::c_0, 0, 0, 0);   // FPU add: acc (FP32 CB) + x
        tile_regs_commit();
        cb_pop_front(tt::CBIndex::c_0, 1);
        cb_pop_front(tt::CBIndex::c_24, 1);
        cb_reserve_back(tt::CBIndex::c_24, 1);
        tile_regs_wait();
        pack_tile(0, tt::CBIndex::c_24);
        tile_regs_release();
        cb_push_back(tt::CBIndex::c_24, 1);
    }
    cb_wait_front(tt::CBIndex::c_24, 1);
    tile_regs_acquire();
    copy_init(tt::CBIndex::c_24);
    copy_tile(tt::CBIndex::c_24, 0, 0);
    tile_regs_commit();
    cb_pop_front(tt::CBIndex::c_24, 1);
    cb_reserve_back(tt::CBIndex::c_16, 1);
    tile_regs_wait();
    pack_tile(0, tt::CBIndex::c_16);
    tile_regs_release();
    cb_push_back(tt::CBIndex::c_16, 1);
}
'''

WRITER = r'''
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t dst_addr = get_arg_val<uint32_t>(0);
    const uint32_t page = get_arg_val<uint32_t>(1);
    constexpr auto dst_args = TensorAccessorArgs<0U>();
    const auto dst = TensorAccessor(dst_args, dst_addr);
    cb_wait_front(tt::CBIndex::c_16, 1);
    noc_async_write_page(page, dst, get_read_ptr(tt::CBIndex::c_16));
    noc_async_write_barrier();
    cb_pop_front(tt::CBIndex::c_16, 1);
}
'''


# ------------------------------------------------------------- host side

def plan_runs(grid_x, grid_y, batches, tiles_per_batch):
    """[((x, y), start, count)]: core b reads tiles [b*T, (b+1)*T)."""
    cores = [(x, y) for y in range(grid_y) for x in range(grid_x)]
    if len(cores) < batches:
        raise ValueError(f'{batches} batch rows need {batches} cores; grid has {len(cores)}')
    return [(cores[b], b * tiles_per_batch, tiles_per_batch) for b in range(batches)]


def program(src, out, device):
    """(io_tensors, ProgramDescriptor) for x (B, T, 32, 32) -> y (B, 1, 32, 32)."""
    import ttnn
    assert src.dtype == ttnn.float32 and src.layout == ttnn.TILE_LAYOUT
    assert out.dtype == ttnn.float32 and out.layout == ttnn.TILE_LAYOUT
    b, t, h, w = list(src.padded_shape)
    assert (h, w) == (32, 32) and list(out.padded_shape) == [b, 1, 32, 32]
    grid = device.compute_with_storage_grid_size()
    runs = plan_runs(grid.x, grid.y, b, t)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c))
                               for c, _, _ in runs])

    def cb(index, dtype, page, pages):
        return ttnn.CBDescriptor(
            total_size=page * pages, core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(
                buffer_index=index, data_format=dtype, page_size=page)])

    reader_rt, writer_rt, compute_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for i, ((x, y), start, count) in enumerate(runs):
        reader_rt[x][y] = [src.buffer_address(), count, start]
        compute_rt[x][y] = [count]
        writer_rt[x][y] = [out.buffer_address(), i]

    compute_cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
        fp32_dest_acc_en=True, dst_full_sync_en=False)
    compute_cfg.unpack_to_dest_mode = [ttnn.UnpackToDestMode.Default] * NUM_CB_INDICES

    def kernel(source, ct_args, rt_args, config):
        return ttnn.KernelDescriptor(
            kernel_source=source,
            source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
            core_ranges=cores, compile_time_args=ct_args,
            runtime_args=rt_args, config=config)

    kernels = [
        kernel(READER, [BLOCK] + list(ttnn.TensorAccessorArgs(src).get_compile_time_args()),
               reader_rt, ttnn.ReaderConfigDescriptor()),
        kernel(WRITER, list(ttnn.TensorAccessorArgs(out).get_compile_time_args()),
               writer_rt, ttnn.WriterConfigDescriptor()),
        kernel(COMPUTE, [], compute_rt, compute_cfg),
    ]
    cbs = [cb(CB_IN, ttnn.float32, FP32_TILE, 4),
           cb(CB_ACC, ttnn.float32, FP32_TILE, 1),
           cb(CB_OUT, ttnn.float32, FP32_TILE, 1)]
    return [src, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)


def run(device, inputs, outputs):
    import ttnn
    io, desc = program(inputs['x'], outputs['y'], device)
    ttnn.generic_op(io, desc)
