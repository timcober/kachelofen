"""matmul-grad-add, corrected: y = old + g^T @ x, BF16 in and out, with the
bits of stock matmul (in0_block_w 1) followed by stock add.

The output is cut into blocks of 4 x 4 tiles, and the blocks into contiguous
runs, one run per core. Each core reads the K rows of g and x that a block
needs, 4 K tiles at a time, and transposes g's tiles itself.

Order of rounding, which fixes the bits:
1. all K tiles but the last are summed one by one in FP32 in L1 by the packer;
2. for the last K tile the sum is loaded back into Dst, the last product is
   added, and the packer rounds the product once to BF16;
3. only then `old` is added on the FPU, and the packer rounds again.
The faulty program loaded `old` into Dst before the first product. That
rounds once and is nearer to the exact sum, but it is not what stock does.

This is a correct program, not a fast one: every block reads its own inputs.
"""
BLOCK = 4            # tiles of an output block in each direction, K tiles per transfer
CB_GT, CB_X, CB_OLD, CB_SUM, CB_DW, CB_G, CB_OUT = 0, 1, 2, 3, 4, 5, 16
BF16_TILE, FP32_TILE = 2048, 4096
NUM_CB_INDICES = 64  # check at your version

READER = r'''
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

// Per output block: c_2 = old's tiles; then per K step: c_5 = g's tiles (k, m) in the order
// m, k (the place of the transposed tiles), c_1 = x's tiles (k, n) in the order k, n.
void kernel_main() {
    const uint32_t g_addr = get_arg_val<uint32_t>(0);
    const uint32_t x_addr = get_arg_val<uint32_t>(1);
    const uint32_t old_addr = get_arg_val<uint32_t>(2);
    const uint32_t start = get_arg_val<uint32_t>(3);
    const uint32_t num_blocks = get_arg_val<uint32_t>(4);
    constexpr uint32_t Mt = get_compile_time_arg_val(0);
    constexpr uint32_t Kt = get_compile_time_arg_val(1);
    constexpr uint32_t Nt = get_compile_time_arg_val(2);
    constexpr uint32_t w = get_compile_time_arg_val(3);
    constexpr auto g_args = TensorAccessorArgs<4>();
    constexpr auto x_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    constexpr auto old_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    const auto g = TensorAccessor(g_args, g_addr);
    const auto x = TensorAccessor(x_args, x_addr);
    const auto old = TensorAccessor(old_args, old_addr);
    const uint32_t bytes = get_tile_size(tt::CBIndex::c_5);

    for (uint32_t b = start; b < start + num_blocks; ++b) {
        const uint32_t m0 = b / (Nt / w) * w;
        const uint32_t n0 = b % (Nt / w) * w;
        cb_reserve_back(tt::CBIndex::c_2, w * w);
        uint32_t to = get_write_ptr(tt::CBIndex::c_2);
        for (uint32_t m = m0; m < m0 + w; ++m) {
            for (uint32_t n = n0; n < n0 + w; ++n, to += bytes) {
                noc_async_read_page(m * Nt + n, old, to);
            }
        }
        noc_async_read_barrier();
        cb_push_back(tt::CBIndex::c_2, w * w);
        for (uint32_t k0 = 0; k0 < Kt; k0 += w) {
            cb_reserve_back(tt::CBIndex::c_5, w * w);
            to = get_write_ptr(tt::CBIndex::c_5);
            for (uint32_t m = m0; m < m0 + w; ++m) {
                for (uint32_t k = k0; k < k0 + w; ++k, to += bytes) {
                    noc_async_read_page(k * Mt + m, g, to);
                }
            }
            cb_reserve_back(tt::CBIndex::c_1, w * w);
            to = get_write_ptr(tt::CBIndex::c_1);
            for (uint32_t k = k0; k < k0 + w; ++k) {
                for (uint32_t n = n0; n < n0 + w; ++n, to += bytes) {
                    noc_async_read_page(k * Nt + n, x, to);
                }
            }
            noc_async_read_barrier();
            cb_push_back(tt::CBIndex::c_5, w * w);
            cb_push_back(tt::CBIndex::c_1, w * w);
        }
    }
}
'''

COMPUTE = r'''
#include <cstdint>
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/transpose.h"

constexpr uint32_t reads = get_compile_time_arg_val(0);    // transfers of w K tiles
constexpr uint32_t w = get_compile_time_arg_val(1);        // 4: K tiles per transfer, tiles per row and per column
constexpr uint32_t gt = tt::CBIndex::c_0;                  // g^T, SrcB
constexpr uint32_t x = tt::CBIndex::c_1;                   // SrcA
constexpr uint32_t old = tt::CBIndex::c_2;
constexpr uint32_t sum = tt::CBIndex::c_3;                 // FP32 partial sums, one output block
constexpr uint32_t dw = tt::CBIndex::c_4;                  // the product, rounded to BF16
constexpr uint32_t g = tt::CBIndex::c_5;                   // g's tiles, not yet transposed
constexpr uint32_t out = tt::CBIndex::c_16;

void back_to_matmul() {
    matmul_block_init(gt, x, 0, w, 1, w);
}

void pack_row(uint32_t cb, uint32_t l1_acc) {
    tile_regs_commit();
    cb_reserve_back(cb, w);
    tile_regs_wait();
    pack_reconfig_data_format(cb);
    pack_reconfig_l1_acc(l1_acc);
    pack_block(0, cb, w);
    tile_regs_release();
    cb_push_back(cb, w);
}

void transpose_step() {
    reconfig_data_format_srca(x, g);
    transpose_init(g);
    for (uint32_t m = 0; m < w; ++m) {
        cb_wait_front(g, w);
        tile_regs_acquire();
        for (uint32_t k = 0; k < w; ++k) {
            transpose_tile(g, k, k);
        }
        pack_row(gt, 0);
        cb_pop_front(g, w);
    }
    reconfig_data_format_srca(g, x);
    back_to_matmul();
}

void load_to_dst(uint32_t cb) {
    reconfig_data_format_srca(x, cb);
    copy_init(cb);
    cb_wait_front(cb, w);
    copy_block(cb, 0, 0, w);
    cb_pop_front(cb, w);
    reconfig_data_format_srca(cb, x);
    back_to_matmul();
}

// out = old + dw on the FPU
void add_old() {
    reconfig_data_format(x, old, gt, dw);
    add_init(old, dw);
    cb_wait_front(old, w);
    cb_wait_front(dw, w);
    tile_regs_acquire();
    for (uint32_t n = 0; n < w; ++n) {
        add_tiles(old, dw, n, n, n);
    }
    pack_row(out, 0);
    cb_pop_front(old, w);
    cb_pop_front(dw, w);
    reconfig_data_format(old, x, dw, gt);
    back_to_matmul();
}

void kernel_main() {
    const uint32_t num_blocks = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup<SrcOrder::Reverse>(gt, x, sum);
    back_to_matmul();
    for (uint32_t b = 0; b < num_blocks; ++b) {
        for (uint32_t read = 0; read < reads; ++read) {
            transpose_step();
            cb_wait_front(gt, w * w);
            cb_wait_front(x, w * w);
            for (uint32_t k = 0; k < w; ++k) {             // one K tile per step of the sum
                const uint32_t left = reads * w - 1 - (read * w + k);
                for (uint32_t m = 0; m < w; ++m) {
                    tile_regs_acquire();
                    if (left == 0) {
                        load_to_dst(sum);
                    }
                    matmul_block(gt, x, m * w + k, k * w, 0, 0, w, 1, w);
                    if (left == 0) {
                        pack_row(dw, 0);
                        add_old();
                    } else {
                        pack_row(sum, read + k == 0 ? 0 : 1);
                    }
                }
                // c_3 holds one output block: a full pop puts the write pointer back on the same tiles
                if (left > 1) {
                    cb_wait_front(sum, w * w);
                    cb_pop_front(sum, w * w);
                }
            }
            cb_pop_front(gt, w * w);
            cb_pop_front(x, w * w);
        }
    }
}
'''

WRITER = r'''
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t start = get_arg_val<uint32_t>(1);
    const uint32_t num_blocks = get_arg_val<uint32_t>(2);
    constexpr uint32_t Nt = get_compile_time_arg_val(0);
    constexpr uint32_t w = get_compile_time_arg_val(1);
    constexpr auto out_args = TensorAccessorArgs<2>();
    const auto out = TensorAccessor(out_args, out_addr);
    for (uint32_t b = start; b < start + num_blocks; ++b) {
        const uint32_t m0 = b / (Nt / w) * w;
        const uint32_t n0 = b % (Nt / w) * w;
        for (uint32_t m = m0; m < m0 + w; ++m) {
            for (uint32_t n = n0; n < n0 + w; ++n) {
                cb_wait_front(tt::CBIndex::c_16, 1);
                noc_async_write_page(m * Nt + n, out, get_read_ptr(tt::CBIndex::c_16));
                noc_async_write_barrier();
                cb_pop_front(tt::CBIndex::c_16, 1);
            }
        }
    }
}
'''


# ------------------------------------------------------------- host side

def split_runs(grid_x, grid_y, blocks):
    """[((x, y), start, count)]: contiguous runs over the cores in row-major
    order; counts differ by at most 1."""
    cores = [(x, y) for y in range(grid_y) for x in range(grid_x)]
    used = min(len(cores), blocks)
    base, extra = divmod(blocks, used)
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
    assert shape[-2] % 32 == 0 and shape[-1] % 32 == 0, shape
    return shape[-2] // 32, shape[-1] // 32


def program(g, x, old, out, device):
    """(io_tensors, ProgramDescriptor) for out = old + g^T @ x."""
    import ttnn
    for t in (g, x, old, out):
        assert t.dtype == ttnn.bfloat16 and t.layout == ttnn.TILE_LAYOUT
    (kt, mt), (kt_x, nt) = matrix_tiles(g), matrix_tiles(x)
    assert kt_x == kt and matrix_tiles(old) == matrix_tiles(out) == (mt, nt)
    assert mt % BLOCK == kt % BLOCK == nt % BLOCK == 0 and kt >= 2 * BLOCK, (mt, kt, nt)
    grid = device.compute_with_storage_grid_size()
    runs = split_runs(grid.x, grid.y, mt * nt // BLOCK ** 2)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c))
                               for c, _, _ in runs])

    def cb(index, dtype, page, pages):
        return ttnn.CBDescriptor(
            total_size=page * pages, core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(
                buffer_index=index, data_format=dtype, page_size=page)])

    reader_rt, writer_rt, compute_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for (cx, cy), start, count in runs:
        reader_rt[cx][cy] = [g.buffer_address(), x.buffer_address(), old.buffer_address(),
                             start, count]
        compute_rt[cx][cy] = [count]
        writer_rt[cx][cy] = [out.buffer_address(), start, count]

    compute_cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
        fp32_dest_acc_en=True, dst_full_sync_en=False)
    # the FP32 sum goes back to Dst in full; every other CB goes through SrcA/SrcB
    modes = [ttnn.UnpackToDestMode.Default] * NUM_CB_INDICES
    modes[CB_SUM] = ttnn.UnpackToDestMode.UnpackToDestFp32
    compute_cfg.unpack_to_dest_mode = modes

    def kernel(source, ct_args, rt_args, config):
        return ttnn.KernelDescriptor(
            kernel_source=source,
            source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
            core_ranges=cores, compile_time_args=ct_args,
            runtime_args=rt_args, config=config)

    def accessor(t):
        return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())

    kernels = [
        kernel(READER, [mt, kt, nt, BLOCK] + accessor(g) + accessor(x) + accessor(old),
               reader_rt, ttnn.ReaderConfigDescriptor()),
        kernel(WRITER, [nt, BLOCK] + accessor(out), writer_rt, ttnn.WriterConfigDescriptor()),
        kernel(COMPUTE, [kt // BLOCK, BLOCK], compute_rt, compute_cfg),
    ]
    block = BLOCK ** 2
    cbs = [cb(CB_GT, ttnn.bfloat16, BF16_TILE, block),
           cb(CB_X, ttnn.bfloat16, BF16_TILE, 2 * block),
           cb(CB_OLD, ttnn.bfloat16, BF16_TILE, block),
           cb(CB_SUM, ttnn.float32, FP32_TILE, block),     # exactly one output block
           cb(CB_DW, ttnn.bfloat16, BF16_TILE, BLOCK),
           cb(CB_G, ttnn.bfloat16, BF16_TILE, 2 * block),
           cb(CB_OUT, ttnn.bfloat16, BF16_TILE, 2 * BLOCK)]
    return [g, x, old, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)


def run(device, inputs, outputs):
    import ttnn
    io, desc = program(inputs['g'], inputs['x'], inputs['old'], outputs['y'], device)
    ttnn.generic_op(io, desc)
