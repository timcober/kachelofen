"""sigmoid-gate, known-good solution: y = x * sigmoid(g).

Each core takes a contiguous run of tiles; the reader reads x and g tiles
in blocks; compute copies both to FP32 Dst, applies the accurate SFPU
sigmoid to g and multiplies on the SFPU; the writer writes each tile.
"""
BLOCK = 4            # tiles per reader barrier
IN_PAGES = 2 * BLOCK # input CB depth: a multiple of BLOCK
CB_A, CB_B, CB_OUT = 0, 1, 16
BF16_TILE, FP32_TILE = 2048, 4096
NUM_CB_INDICES = 64  # check at your version

READER = r'''
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t block = get_compile_time_arg_val(0);

// Reads tiles [start, start + num_tiles) of two tensors into c_0 and c_1,
// block tiles per barrier.
void kernel_main() {
    const uint32_t a_addr = get_arg_val<uint32_t>(0);
    const uint32_t b_addr = get_arg_val<uint32_t>(1);
    const uint32_t num_tiles = get_arg_val<uint32_t>(2);
    const uint32_t start = get_arg_val<uint32_t>(3);
    constexpr auto a_args = TensorAccessorArgs<1U>();
    constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    const auto a = TensorAccessor(a_args, a_addr);
    const auto b = TensorAccessor(b_args, b_addr);
    const uint32_t a_bytes = get_tile_size(tt::CBIndex::c_0);
    const uint32_t b_bytes = get_tile_size(tt::CBIndex::c_1);
    for (uint32_t t = 0; t < num_tiles; t += block) {
        const uint32_t n = (num_tiles - t) < block ? (num_tiles - t) : block;
        cb_reserve_back(tt::CBIndex::c_0, n);
        cb_reserve_back(tt::CBIndex::c_1, n);
        uint32_t la = get_write_ptr(tt::CBIndex::c_0);
        uint32_t lb = get_write_ptr(tt::CBIndex::c_1);
        for (uint32_t i = 0; i < n; ++i) {
            noc_async_read_page(start + t + i, a, la + i * a_bytes);
            noc_async_read_page(start + t + i, b, lb + i * b_bytes);
        }
        noc_async_read_barrier();
        cb_push_back(tt::CBIndex::c_0, n);
        cb_push_back(tt::CBIndex::c_1, n);
    }
}
'''

COMPUTE = r'''
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"

// y = x * sigmoid(g), one tile at a time, in FP32 Dst (SFPU).
void kernel_main() {
    const uint32_t num_tiles = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(tt::CBIndex::c_0, tt::CBIndex::c_1, tt::CBIndex::c_16);
    for (uint32_t t = 0; t < num_tiles; ++t) {
        cb_wait_front(tt::CBIndex::c_0, 1);
        cb_wait_front(tt::CBIndex::c_1, 1);
        tile_regs_acquire();
        copy_init(tt::CBIndex::c_0);
        copy_tile(tt::CBIndex::c_0, 0, 0);    // Dst[0] = x
        copy_init(tt::CBIndex::c_1);
        copy_tile(tt::CBIndex::c_1, 0, 1);    // Dst[1] = g
        sigmoid_tile_init();
        sigmoid_tile(1);                      // Dst[1] = sigmoid(g)
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);             // Dst[0] = x * sigmoid(g)
        tile_regs_commit();
        cb_pop_front(tt::CBIndex::c_0, 1);
        cb_pop_front(tt::CBIndex::c_1, 1);
        cb_reserve_back(tt::CBIndex::c_16, 1);
        tile_regs_wait();
        pack_tile(0, tt::CBIndex::c_16);
        tile_regs_release();
        cb_push_back(tt::CBIndex::c_16, 1);
    }
}
'''

WRITER = r'''
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

// Writes num_tiles tiles from c_16 to pages [start, start + num_tiles).
void kernel_main() {
    const uint32_t dst_addr = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);
    const uint32_t start = get_arg_val<uint32_t>(2);
    constexpr auto dst_args = TensorAccessorArgs<0U>();
    const auto dst = TensorAccessor(dst_args, dst_addr);
    for (uint32_t t = 0; t < num_tiles; ++t) {
        cb_wait_front(tt::CBIndex::c_16, 1);
        noc_async_write_page(start + t, dst, get_read_ptr(tt::CBIndex::c_16));
        noc_async_write_barrier();
        cb_pop_front(tt::CBIndex::c_16, 1);
    }
}
'''


# ------------------------------------------------------------- host side

def split_runs(grid_x, grid_y, tiles, max_cores=None):
    """[((x, y), start, count)]: contiguous runs, counts differ by <= 1."""
    cores = [(x, y) for y in range(grid_y) for x in range(grid_x)]
    if max_cores is not None:
        cores = cores[:max_cores]
    used = min(len(cores), tiles)
    base, extra = divmod(tiles, used)
    runs, start = [], 0
    for i in range(used):
        count = base + (1 if i < extra else 0)
        runs.append((cores[i], start, count))
        start += count
    return runs


def program(x, g, out, device):
    """(io_tensors, ProgramDescriptor): elementwise over all tiles of x."""
    import ttnn
    assert x.dtype == ttnn.bfloat16 and x.layout == ttnn.TILE_LAYOUT
    assert g.dtype == ttnn.bfloat16 and g.layout == ttnn.TILE_LAYOUT
    assert out.dtype == ttnn.float32 and out.layout == ttnn.TILE_LAYOUT
    shape = list(x.padded_shape)
    assert list(g.padded_shape) == shape
    assert list(out.padded_shape) == shape and shape[-2:] == [32, 32]
    tiles = 1
    for d in shape[:-2]:
        tiles *= d
    grid = device.compute_with_storage_grid_size()
    runs = split_runs(grid.x, grid.y, tiles)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c))
                               for c, _, _ in runs])

    def cb(index, dtype, page, pages):
        return ttnn.CBDescriptor(
            total_size=page * pages, core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(
                buffer_index=index, data_format=dtype, page_size=page)])

    reader_rt, writer_rt, compute_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for (cx, cy), start, count in runs:
        reader_rt[cx][cy] = [x.buffer_address(), g.buffer_address(), count, start]
        compute_rt[cx][cy] = [count]
        writer_rt[cx][cy] = [out.buffer_address(), count, start]

    compute_cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
        fp32_dest_acc_en=True, dst_full_sync_en=False)
    unpack = [ttnn.UnpackToDestMode.Default] * NUM_CB_INDICES
    compute_cfg.unpack_to_dest_mode = unpack

    def kernel(source, ct_args, rt_args, config):
        return ttnn.KernelDescriptor(
            kernel_source=source,
            source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
            core_ranges=cores, compile_time_args=ct_args,
            runtime_args=rt_args, config=config)

    reader_ct = [BLOCK]
    reader_ct += list(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    reader_ct += list(ttnn.TensorAccessorArgs(g).get_compile_time_args())
    kernels = [
        kernel(READER, reader_ct, reader_rt, ttnn.ReaderConfigDescriptor()),
        kernel(WRITER, list(ttnn.TensorAccessorArgs(out).get_compile_time_args()),
               writer_rt, ttnn.WriterConfigDescriptor()),
        kernel(COMPUTE, [], compute_rt, compute_cfg),
    ]
    cbs = [cb(CB_A, ttnn.bfloat16, BF16_TILE, IN_PAGES),
           cb(CB_B, ttnn.bfloat16, BF16_TILE, IN_PAGES),
           cb(CB_OUT, ttnn.float32, FP32_TILE, 2)]
    return [x, g, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)


def run(device, inputs, outputs):
    import ttnn
    io, desc = program(inputs['x'], inputs['g'], outputs['y'], device)
    ttnn.generic_op(io, desc)
