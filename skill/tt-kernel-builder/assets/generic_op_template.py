"""A complete ttnn.generic_op program: sum of squares of a BF16 tensor.

Each core reads a contiguous run of tiles, accumulates g*g element by
element in one FP32 Dst tile, and writes that tile; the result is one FP32
partial tile per core (reduce them with ttnn.sum, or a second program).

Copy this file to start a new kernel. Replace the three kernel strings,
the CB list, the args and `emulate`. API names were checked against
tt-metal of late 2026; at another version check each name in
ttnn/cpp/ttnn-nanobind/program_descriptors.cpp and copy include paths
and the kernel entry form from an upstream kernel.
"""
import numpy as np

BLOCK = 4            # tiles per reader barrier; CB depth = 2 * BLOCK
CB_IN, CB_OUT = 0, 16
BF16_TILE, FP32_TILE = 2048, 4096
NUM_CB_INDICES = 64  # check at your version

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

# Pops one tile at a time, so any reader block divides the CB (depth 2*BLOCK).
COMPUTE = r'''
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    const uint32_t num_tiles = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(tt::CBIndex::c_0, tt::CBIndex::c_16);
    tile_regs_acquire();
    fill_tile_init();
    fill_tile_bitcast(0, 0U);                 // Dst[0] = 0 (FP32 accumulator)
    for (uint32_t t = 0; t < num_tiles; ++t) {
        cb_wait_front(tt::CBIndex::c_0, 1);
        copy_init(tt::CBIndex::c_0);
        copy_tile(tt::CBIndex::c_0, 0, 1);    // Dst[1] = g
        cb_pop_front(tt::CBIndex::c_0, 1);
        square_tile_init();
        square_tile(1);                       // Dst[1] = g*g   (SFPU, FP32)
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);             // Dst[0] += Dst[1]
    }
    tile_regs_commit();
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

def split_runs(grid_x, grid_y, tiles):
    """[((x, y), start, count)]: contiguous runs, counts differ by <= 1."""
    cores = [(x, y) for y in range(grid_y) for x in range(grid_x)]
    used = min(len(cores), tiles)
    base, extra = divmod(tiles, used)
    runs, start = [], 0
    for i in range(used):
        count = base + (1 if i < extra else 0)
        runs.append((cores[i], start, count))
        start += count
    return runs


def emulate_runs(tiles_bf16, runs):
    """Host model in the kernel's order: per core, FP32 sum over its tiles
    of g*g (g exact BF16 values; each product and sum rounded to FP32).
    `tiles_bf16`: (n_tiles, 32, 32) float32 in TILE_LAYOUT page order.
    Returns (n_cores_used, 32, 32) float32 partials."""
    out = []
    for _, start, count in runs:
        acc = np.zeros((32, 32), np.float32)
        for t in range(start, start + count):
            g = tiles_bf16[t].astype(np.float32)
            acc = (acc + (g * g).astype(np.float32)).astype(np.float32)
        out.append(acc)
    return np.stack(out)


def program(src, device):
    """(io_tensors, ProgramDescriptor). Build once and reuse when shapes and
    addresses stay the same; runtime-arg values may change between calls
    without a recompile (only their count is hashed)."""
    import ttnn
    assert src.dtype == ttnn.bfloat16 and src.layout == ttnn.TILE_LAYOUT
    tiles = int(np.prod(list(src.padded_shape))) // 1024
    grid = device.compute_with_storage_grid_size()
    runs = split_runs(grid.x, grid.y, tiles)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c))
                               for c, _, _ in runs])
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 32, 32 * len(runs)]), ttnn.float32, ttnn.TILE_LAYOUT,
        device, ttnn.DRAM_MEMORY_CONFIG)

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
    # One entry per CB index; FP32 CBs copied to Dst need UnpackToDestFp32.
    # The list length is the number of CB indices at your version (upstream
    # tests of late 2026 use 64: tests/ttnn/unit_tests/kernel_lib/reduce/).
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
    cbs = [cb(CB_IN, ttnn.bfloat16, BF16_TILE, 2 * BLOCK),
           cb(CB_OUT, ttnn.float32, FP32_TILE, 1)]
    return [src, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs), runs


def square_sum_partials(src, device):
    io, desc, runs = program(src, device)
    import ttnn
    return ttnn.generic_op(io, desc), runs
