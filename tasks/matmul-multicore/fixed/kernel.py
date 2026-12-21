"""matmul-multicore, corrected: y = a @ b, BF16 inputs, FP32 output; the
output tiles are split into contiguous runs, one run per core.

Two fixes:
1. Accumulation: the compute kernel acquires Dst once per output tile,
   before the K loop, and commits, packs and releases it after the loop.
   The faulty kernel ran the whole acquire/commit/wait/release cycle
   inside the K loop; the release clears the Dst section, so only the
   last K tile's product reached the output. With Kt = 1 the two forms
   are the same.
2. Work split: the runs are balanced, base = tiles // cores tiles per
   core and one more tile on the first tiles % cores cores. The faulty
   plan gave every core tiles // cores tiles and dropped the remainder,
   so the last output tiles kept the sentinel. With a tile count that is
   a multiple of the core count, or at most the core count, nothing is
   dropped.
"""
IN_PAGES = 2         # input CB depth: double buffer of one-tile pushes
OUT_PAGES = 2
CB_A, CB_B, CB_OUT = 0, 1, 16
BF16_TILE, FP32_TILE = 2048, 4096
NUM_CB_INDICES = 64  # check at your version

READER = r'''
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

// For each output tile id in [start, start + num_tiles): row = id / Nt,
// col = id % Nt; reads a's tiles (row, k) and b's tiles (k, col) for
// k = 0 .. Kt-1, one pair per push.
void kernel_main() {
    const uint32_t a_addr = get_arg_val<uint32_t>(0);
    const uint32_t b_addr = get_arg_val<uint32_t>(1);
    const uint32_t start = get_arg_val<uint32_t>(2);
    const uint32_t num_tiles = get_arg_val<uint32_t>(3);
    const uint32_t kt_dim = get_arg_val<uint32_t>(4);
    const uint32_t nt_dim = get_arg_val<uint32_t>(5);
    constexpr auto a_args = TensorAccessorArgs<0U>();
    constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    const auto a = TensorAccessor(a_args, a_addr);
    const auto b = TensorAccessor(b_args, b_addr);
    for (uint32_t t = 0; t < num_tiles; ++t) {
        const uint32_t id = start + t;
        const uint32_t row = id / nt_dim;
        const uint32_t col = id % nt_dim;
        for (uint32_t k = 0; k < kt_dim; ++k) {
            cb_reserve_back(tt::CBIndex::c_0, 1);
            cb_reserve_back(tt::CBIndex::c_1, 1);
            noc_async_read_page(row * kt_dim + k, a, get_write_ptr(tt::CBIndex::c_0));
            noc_async_read_page(k * nt_dim + col, b, get_write_ptr(tt::CBIndex::c_1));
            noc_async_read_barrier();
            cb_push_back(tt::CBIndex::c_0, 1);
            cb_push_back(tt::CBIndex::c_1, 1);
        }
    }
}
'''

COMPUTE = r'''
#include <cstdint>
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"

using std::uint32_t;

// One output tile at a time: Dst[0] = sum over k of a(row, k) @ b(k, col),
// accumulated by the FPU in FP32 Dst (fp32_dest_acc_en), packed to the
// FP32 CB c_16. Matmul maps in0 (c_0) to SrcB and in1 (c_1) to SrcA, hence
// SrcOrder::Reverse at start-up.
void kernel_main() {
    const uint32_t num_tiles = get_arg_val<uint32_t>(0);
    const uint32_t kt_dim = get_arg_val<uint32_t>(1);
    compute_kernel_hw_startup<SrcOrder::Reverse>(tt::CBIndex::c_0, tt::CBIndex::c_1, tt::CBIndex::c_16);
    matmul_init(tt::CBIndex::c_0, tt::CBIndex::c_1);
    for (uint32_t t = 0; t < num_tiles; ++t) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < kt_dim; ++k) {
            cb_wait_front(tt::CBIndex::c_0, 1);
            cb_wait_front(tt::CBIndex::c_1, 1);
            matmul_tiles(tt::CBIndex::c_0, tt::CBIndex::c_1, 0, 0, 0);   // Dst[0] += a_k @ b_k
            cb_pop_front(tt::CBIndex::c_0, 1);
            cb_pop_front(tt::CBIndex::c_1, 1);
        }
        tile_regs_commit();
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

def split_runs(grid_x, grid_y, tiles):
    """[((x, y), start, count)]: contiguous runs over the cores in row-major
    order; counts differ by at most 1, the larger counts first."""
    cores = [(x, y) for y in range(grid_y) for x in range(grid_x)]
    used = min(len(cores), tiles)
    base, extra = divmod(tiles, used)
    runs, start = [], 0
    for i in range(used):
        count = base + (1 if i < extra else 0)
        runs.append((cores[i], start, count))
        start += count
    return runs


def matrix_tiles(t):
    """(rows, cols) in tiles of a 2-D tensor (leading dims must be 1)."""
    shape = list(t.padded_shape)
    assert len(shape) >= 2 and all(d == 1 for d in shape[:-2]), shape
    h, w = shape[-2:]
    assert h % 32 == 0 and w % 32 == 0, shape
    return h // 32, w // 32


def program(a, b, out, device):
    """(io_tensors, ProgramDescriptor) for y = a @ b."""
    import ttnn
    assert a.dtype == ttnn.bfloat16 and a.layout == ttnn.TILE_LAYOUT
    assert b.dtype == ttnn.bfloat16 and b.layout == ttnn.TILE_LAYOUT
    assert out.dtype == ttnn.float32 and out.layout == ttnn.TILE_LAYOUT
    mt, kt = matrix_tiles(a)
    kt_b, nt = matrix_tiles(b)
    assert kt_b == kt and matrix_tiles(out) == (mt, nt)
    grid = device.compute_with_storage_grid_size()
    runs = split_runs(grid.x, grid.y, mt * nt)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c))
                               for c, _, _ in runs])

    def cb(index, dtype, page, pages):
        return ttnn.CBDescriptor(
            total_size=page * pages, core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(
                buffer_index=index, data_format=dtype, page_size=page)])

    reader_rt, writer_rt, compute_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for (cx, cy), start, count in runs:
        reader_rt[cx][cy] = [a.buffer_address(), b.buffer_address(), start, count, kt, nt]
        compute_rt[cx][cy] = [count, kt]
        writer_rt[cx][cy] = [out.buffer_address(), count, start]

    compute_cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
        fp32_dest_acc_en=True, dst_full_sync_en=False)
    # BF16 inputs go through SrcA/SrcB (the matrix unit cannot read Dst).
    compute_cfg.unpack_to_dest_mode = [ttnn.UnpackToDestMode.Default] * NUM_CB_INDICES

    def kernel(source, ct_args, rt_args, config):
        return ttnn.KernelDescriptor(
            kernel_source=source,
            source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
            core_ranges=cores, compile_time_args=ct_args,
            runtime_args=rt_args, config=config)

    reader_ct = list(ttnn.TensorAccessorArgs(a).get_compile_time_args())
    reader_ct += list(ttnn.TensorAccessorArgs(b).get_compile_time_args())
    kernels = [
        kernel(READER, reader_ct, reader_rt, ttnn.ReaderConfigDescriptor()),
        kernel(WRITER, list(ttnn.TensorAccessorArgs(out).get_compile_time_args()),
               writer_rt, ttnn.WriterConfigDescriptor()),
        kernel(COMPUTE, [], compute_rt, compute_cfg),
    ]
    cbs = [cb(CB_A, ttnn.bfloat16, BF16_TILE, IN_PAGES),
           cb(CB_B, ttnn.bfloat16, BF16_TILE, IN_PAGES),
           cb(CB_OUT, ttnn.float32, FP32_TILE, OUT_PAGES)]
    return [a, b, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)


def run(device, inputs, outputs):
    import ttnn
    io, desc = program(inputs['a'], inputs['b'], outputs['y'], device)
    ttnn.generic_op(io, desc)
