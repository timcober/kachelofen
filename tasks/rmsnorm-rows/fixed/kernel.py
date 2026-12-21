"""rmsnorm-rows, known-good solution:
y = x / sqrt(mean(x^2, axis=-1) + eps) * g, per row of x (R, D).

Work unit: one tile-row (32 rows x Wt = D / 32 tiles). Each core takes a
contiguous run of tile-rows.

Reader: once per core, a ones tile (FP32) into c_2 and g's Wt tiles into
c_1. g has shape (1, D) and arrives padded to (32, D): only row 0 of each
tile is valid. The reader copies row 0 to all 32 rows in L1, so that g can
be multiplied elementwise later (a row broadcast done by data movement).
Then, per tile-row, the Wt tiles of x into c_0.

Compute, per tile-row:
A. x^2: copy x (BF16) to FP32 Dst, square on the SFPU (exact), pack to the
   FP32 CB c_24; x stays in c_0 for pass C.
B. row sum: matmul(c_24 tile t, ones) for t = 0..Wt-1, accumulated in one
   FP32 Dst tile; every column then holds the row's sum, so no column
   broadcast is needed later. The squares pass through SrcB as TF32
   (10 mantissa bits): this is the kernel's main error. Then on the SFPU:
   * (1/D), + eps, rsqrt; packed to the FP32 CB c_25.
C. y = (x * inv) * g on the SFPU in FP32 Dst; c_25 is copied to Dst with
   UnpackToDestFp32, so 1/rms keeps all FP32 bits. Packed to c_16 (FP32).

Writer: c_16 to y, page row * Wt + t.
"""
import numpy as np

BLOCK = 4             # reader tiles per barrier; must divide Wt
CB_X, CB_G, CB_ONES = 0, 1, 2
CB_OUT, CB_SQ, CB_INV = 16, 24, 25
BF16_TILE, FP32_TILE = 2048, 4096
NUM_CB_INDICES = 64   # check at your version
EPS = 1e-6

READER = r'''
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t block = get_compile_time_arg_val(0);
constexpr uint32_t Wt = get_compile_time_arg_val(1);
constexpr uint32_t FACE_WORDS = 128;   // 16 x 16 BF16 values
constexpr uint32_t ROW_WORDS = 8;      // 16 BF16 values

// Row 0 of a 32x32 BF16 tile is row 0 of faces 0 and 1. Copy it to every
// row of all four faces (faces 0, 1: rows 1..15; faces 2, 3: rows 0..15).
void replicate_row0(uint32_t l1) {
    volatile tt_l1_ptr uint32_t* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1);
    for (uint32_t f = 0; f < 4; ++f) {
        const uint32_t src = (f & 1) * FACE_WORDS;
        for (uint32_t r = (f < 2 ? 1 : 0); r < 16; ++r) {
            const uint32_t dst = f * FACE_WORDS + r * ROW_WORDS;
            for (uint32_t w = 0; w < ROW_WORDS; ++w) {
                t[dst + w] = t[src + w];
            }
        }
    }
}

void kernel_main() {
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t g_addr = get_arg_val<uint32_t>(1);
    const uint32_t row_start = get_arg_val<uint32_t>(2);
    const uint32_t num_rows = get_arg_val<uint32_t>(3);
    constexpr auto x_args = TensorAccessorArgs<2U>();
    constexpr auto g_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(x_args, x_addr);
    const auto g = TensorAccessor(g_args, g_addr);
    const uint32_t x_bytes = get_tile_size(tt::CBIndex::c_0);
    const uint32_t g_bytes = get_tile_size(tt::CBIndex::c_1);

    // ones tile (FP32 1.0f) for the row-sum matmul
    cb_reserve_back(tt::CBIndex::c_2, 1);
    {
        volatile tt_l1_ptr uint32_t* p =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(tt::CBIndex::c_2));
        for (uint32_t i = 0; i < 1024; ++i) {
            p[i] = 0x3F800000u;
        }
    }
    cb_push_back(tt::CBIndex::c_2, 1);

    // g: Wt tiles, row 0 replicated to all rows
    for (uint32_t t = 0; t < Wt; t += block) {
        cb_reserve_back(tt::CBIndex::c_1, block);
        const uint32_t l1 = get_write_ptr(tt::CBIndex::c_1);
        for (uint32_t i = 0; i < block; ++i) {
            noc_async_read_page(t + i, g, l1 + i * g_bytes);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t i = 0; i < block; ++i) {
            replicate_row0(l1 + i * g_bytes);
        }
        cb_push_back(tt::CBIndex::c_1, block);
    }

    // x: per tile-row, Wt tiles in blocks
    for (uint32_t r = 0; r < num_rows; ++r) {
        const uint32_t base = (row_start + r) * Wt;
        for (uint32_t t = 0; t < Wt; t += block) {
            cb_reserve_back(tt::CBIndex::c_0, block);
            const uint32_t l1 = get_write_ptr(tt::CBIndex::c_0);
            for (uint32_t i = 0; i < block; ++i) {
                noc_async_read_page(base + t + i, x, l1 + i * x_bytes);
            }
            noc_async_read_barrier();
            cb_push_back(tt::CBIndex::c_0, block);
        }
    }
}
'''

COMPUTE = r'''
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

constexpr uint32_t Wt = get_compile_time_arg_val(0);

// c_0 x (BF16, Wt pages, resident for the tile-row), c_1 g with row 0
// replicated (BF16, Wt pages, resident), c_2 ones (FP32), c_24 squares
// (FP32, Wt pages), c_25 1/rms (FP32, UnpackToDestFp32), c_16 y (FP32).
void kernel_main() {
    const uint32_t num_rows = get_arg_val<uint32_t>(0);
    const uint32_t inv_d = get_arg_val<uint32_t>(1);   // FP32 bits of 1/D
    const uint32_t eps = get_arg_val<uint32_t>(2);     // FP32 bits of eps
    compute_kernel_hw_startup(tt::CBIndex::c_0, tt::CBIndex::c_16);
    cb_wait_front(tt::CBIndex::c_2, 1);
    cb_wait_front(tt::CBIndex::c_1, Wt);

    for (uint32_t r = 0; r < num_rows; ++r) {
        // A. squares: c_24[t] = x_t * x_t in FP32
        reconfig_data_format_srca(tt::CBIndex::c_0);
        for (uint32_t t = 0; t < Wt; ++t) {
            cb_wait_front(tt::CBIndex::c_0, t + 1);
            tile_regs_acquire();
            copy_init(tt::CBIndex::c_0);
            copy_tile(tt::CBIndex::c_0, t, 0);
            square_tile_init();
            square_tile(0);
            tile_regs_commit();
            cb_reserve_back(tt::CBIndex::c_24, 1);
            tile_regs_wait();
            pack_tile(0, tt::CBIndex::c_24);
            tile_regs_release();
            cb_push_back(tt::CBIndex::c_24, 1);
        }

        // B. row sum (matmul against ones; in0 -> SrcB, in1 -> SrcA),
        //    then 1/sqrt(sum / D + eps), all columns equal
        cb_wait_front(tt::CBIndex::c_24, Wt);
        reconfig_data_format_srca(tt::CBIndex::c_2);
        reconfig_data_format_srcb(tt::CBIndex::c_24);
        matmul_init(tt::CBIndex::c_24, tt::CBIndex::c_2);
        tile_regs_acquire();
        for (uint32_t t = 0; t < Wt; ++t) {
            matmul_tiles(tt::CBIndex::c_24, tt::CBIndex::c_2, t, 0, 0);
        }
        binop_with_scalar_tile_init();
        mul_unary_tile(0, inv_d);
        add_unary_tile(0, eps);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        cb_pop_front(tt::CBIndex::c_24, Wt);
        cb_reserve_back(tt::CBIndex::c_25, 1);
        tile_regs_wait();
        pack_tile(0, tt::CBIndex::c_25);
        tile_regs_release();
        cb_push_back(tt::CBIndex::c_25, 1);

        // C. y_t = (x_t * inv) * g_t in FP32 Dst
        cb_wait_front(tt::CBIndex::c_25, 1);
        for (uint32_t t = 0; t < Wt; ++t) {
            tile_regs_acquire();
            reconfig_data_format_srca(tt::CBIndex::c_25);
            copy_init(tt::CBIndex::c_25);
            copy_tile(tt::CBIndex::c_25, 0, 1);      // Dst[1] = 1/rms (FP32)
            reconfig_data_format_srca(tt::CBIndex::c_0);
            copy_init(tt::CBIndex::c_0);
            copy_tile(tt::CBIndex::c_0, t, 0);       // Dst[0] = x
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);                // Dst[0] = x / rms
            copy_init(tt::CBIndex::c_1);
            copy_tile(tt::CBIndex::c_1, t, 1);       // Dst[1] = g (same format as x)
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);                // Dst[0] = x / rms * g
            tile_regs_commit();
            cb_reserve_back(tt::CBIndex::c_16, 1);
            tile_regs_wait();
            pack_tile(0, tt::CBIndex::c_16);
            tile_regs_release();
            cb_push_back(tt::CBIndex::c_16, 1);
        }
        cb_pop_front(tt::CBIndex::c_25, 1);
        cb_pop_front(tt::CBIndex::c_0, Wt);
    }
    cb_pop_front(tt::CBIndex::c_1, Wt);
    cb_pop_front(tt::CBIndex::c_2, 1);
}
'''

WRITER = r'''
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t Wt = get_compile_time_arg_val(0);

// Writes tile-rows [row_start, row_start + num_rows) of y from c_16.
void kernel_main() {
    const uint32_t dst_addr = get_arg_val<uint32_t>(0);
    const uint32_t row_start = get_arg_val<uint32_t>(1);
    const uint32_t num_rows = get_arg_val<uint32_t>(2);
    constexpr auto dst_args = TensorAccessorArgs<1U>();
    const auto dst = TensorAccessor(dst_args, dst_addr);
    for (uint32_t r = 0; r < num_rows; ++r) {
        const uint32_t base = (row_start + r) * Wt;
        for (uint32_t t = 0; t < Wt; ++t) {
            cb_wait_front(tt::CBIndex::c_16, 1);
            noc_async_write_page(base + t, dst, get_read_ptr(tt::CBIndex::c_16));
            noc_async_write_barrier();
            cb_pop_front(tt::CBIndex::c_16, 1);
        }
    }
}
'''


# ------------------------------------------------------------- host side

def f32_bits(value):
    """uint32 bit pattern of a float32 scalar, for runtime args."""
    return int(np.asarray(value, np.float32).reshape(1).view(np.uint32)[0])


def split_rows(grid_x, grid_y, rows, max_cores=None):
    """[((x, y), row_start, num_rows)]: contiguous runs of tile-rows,
    counts differ by <= 1."""
    cores = [(x, y) for y in range(grid_y) for x in range(grid_x)]
    if max_cores is not None:
        cores = cores[:max_cores]
    used = min(len(cores), rows)
    base, extra = divmod(rows, used)
    runs, start = [], 0
    for i in range(used):
        count = base + (1 if i < extra else 0)
        runs.append((cores[i], start, count))
        start += count
    return runs


def block_for(wt):
    """Largest reader block <= BLOCK that divides Wt (every push must
    divide the CB's page count)."""
    b = BLOCK
    while wt % b:
        b -= 1
    return b


def program(x, g, out, device, max_cores=None):
    """(io_tensors, ProgramDescriptor) for x (..., R, D) -> y, g (1, D)."""
    import ttnn
    assert x.dtype == ttnn.bfloat16 and x.layout == ttnn.TILE_LAYOUT
    assert g.dtype == ttnn.bfloat16 and g.layout == ttnn.TILE_LAYOUT
    assert out.dtype == ttnn.float32 and out.layout == ttnn.TILE_LAYOUT
    shape = list(x.padded_shape)
    assert list(out.padded_shape) == shape
    assert shape[-2] % 32 == 0 and shape[-1] % 32 == 0
    d = shape[-1]
    wt = d // 32
    gshape = list(g.padded_shape)
    assert gshape[-2:] == [32, d] and int(np.prod(gshape[:-2])) == 1, gshape
    rows = int(np.prod(shape[:-1])) // 32
    block = block_for(wt)
    grid = device.compute_with_storage_grid_size()
    runs = split_rows(grid.x, grid.y, rows, max_cores)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c))
                               for c, _, _ in runs])

    def cb(index, dtype, page, pages):
        return ttnn.CBDescriptor(
            total_size=page * pages, core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(
                buffer_index=index, data_format=dtype, page_size=page)])

    inv_d, eps = f32_bits(1.0 / d), f32_bits(EPS)
    reader_rt, writer_rt, compute_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for (cx, cy), start, count in runs:
        reader_rt[cx][cy] = [x.buffer_address(), g.buffer_address(), start, count]
        compute_rt[cx][cy] = [count, inv_d, eps]
        writer_rt[cx][cy] = [out.buffer_address(), start, count]

    compute_cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
        fp32_dest_acc_en=True, dst_full_sync_en=False)
    # c_25 (1/rms) is copied to Dst: UnpackToDestFp32, else TF32. c_24 and
    # c_2 are matmul operands, read through SrcB/SrcA: they keep Default.
    unpack = [ttnn.UnpackToDestMode.Default] * NUM_CB_INDICES
    unpack[CB_INV] = ttnn.UnpackToDestMode.UnpackToDestFp32
    compute_cfg.unpack_to_dest_mode = unpack

    def kernel(source, ct_args, rt_args, config):
        return ttnn.KernelDescriptor(
            kernel_source=source,
            source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
            core_ranges=cores, compile_time_args=ct_args,
            runtime_args=rt_args, config=config)

    reader_ct = [block, wt]
    reader_ct += list(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    reader_ct += list(ttnn.TensorAccessorArgs(g).get_compile_time_args())
    writer_ct = [wt] + list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    kernels = [
        kernel(READER, reader_ct, reader_rt, ttnn.ReaderConfigDescriptor()),
        kernel(WRITER, writer_ct, writer_rt, ttnn.WriterConfigDescriptor()),
        kernel(COMPUTE, [wt], compute_rt, compute_cfg),
    ]
    cbs = [cb(CB_X, ttnn.bfloat16, BF16_TILE, wt),
           cb(CB_G, ttnn.bfloat16, BF16_TILE, wt),
           cb(CB_ONES, ttnn.float32, FP32_TILE, 1),
           cb(CB_SQ, ttnn.float32, FP32_TILE, wt),
           cb(CB_INV, ttnn.float32, FP32_TILE, 1),
           cb(CB_OUT, ttnn.float32, FP32_TILE, 2)]
    return [x, g, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)


def run(device, inputs, outputs):
    import ttnn
    io, desc = program(inputs['x'], inputs['g'], outputs['y'], device)
    ttnn.generic_op(io, desc)
