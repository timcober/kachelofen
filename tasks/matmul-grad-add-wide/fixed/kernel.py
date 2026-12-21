"""matmul-grad-add-wide: y = old + g^T @ x, BF16 in and out, with the bits of
the two stock ops, as one 2D multicast matmul, for an x that is wider than g.

It is matmul-grad-add-fast with the two inputs exchanged: the narrow side is
held in L1, the wide side is streamed.

Cut: a core makes at most 13 x 32 output tiles. Grid row cy has the rows
13 cy ... of the output, grid column cx the columns 32 cx ...; small shapes use
fewer cores, never smaller pieces.

g is read once: a core holds its rows of g^T for all K, in parts of 7 (7 + 6,
the last grid row 7 + 4). The first grid column reads g and sends it along the
rows; a core transposes a tile once, in the first block of a part. The first
grid row reads x and sends it down the columns, once per part. Output blocks
are one part x 4 columns. Per block the K steps of 4 run as in the stock
matmul: FP32 sum in L1, the last step through Dst to BF16, then the FPU adds
the old gradient. The old block is read, and the last result is written, while
the K steps of a block run.

Circular buffers move whole blocks of 7 x 4 tiles, also for a narrower part.
Its tiles lie dense at the front and the rest is not used. So no block wraps
inside a buffer, and the FP32 sum stays on the same addresses in every K step.
"""
BLOCK = 4                  # output columns per block, K tiles per step, Dst tiles
PER_CORE = 13, 32          # output tiles per core: rows, columns
WIDTH = 7                  # rows of g^T per part
CB_GT, CB_X, CB_OLD, CB_SUM, CB_DW, CB_G, CB_OUT = 0, 1, 2, 3, 4, 5, 16
SEM_G_READY, SEM_G_VALID, SEM_X_READY, SEM_X_VALID = 0, 1, 2, 3
BF16_TILE, FP32_TILE = 2048, 4096
NUM_CB_INDICES = 64        # check at your version

MCAST = r'''
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

// One sender and the other cores of its row or column. All of them reserve the same buffer before they
// report ready, so the block has the same address on every core.
struct Mcast {
    uint32_t sender, x, y, x0, y0, x1, y1, others;   // x, y: the sender; x0 ... y1: the other cores
    uint32_t ready_addr, valid_addr;
    volatile tt_l1_ptr uint32_t* ready;
    volatile tt_l1_ptr uint32_t* valid;

    void init(uint32_t arg, uint32_t ready_id, uint32_t valid_id) {
        sender = get_arg_val<uint32_t>(arg);
        x = get_arg_val<uint32_t>(arg + 1);
        y = get_arg_val<uint32_t>(arg + 2);
        x0 = get_arg_val<uint32_t>(arg + 3);
        y0 = get_arg_val<uint32_t>(arg + 4);
        x1 = get_arg_val<uint32_t>(arg + 5);
        y1 = get_arg_val<uint32_t>(arg + 6);
        others = get_arg_val<uint32_t>(arg + 7);
        ready_addr = get_semaphore(ready_id);
        valid_addr = get_semaphore(valid_id);
        ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);
        valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(valid_addr);
        if (sender) {
            noc_semaphore_set(valid, 1);             // the word that is sent to the others
        }
    }

    uint64_t rect(uint32_t addr) const {             // NoC 1 runs the other way
        return noc_index == 0 ? get_noc_multicast_addr(x0, y0, x1, y1, addr)
                              : get_noc_multicast_addr(x1, y1, x0, y0, addr);
    }

    void send(uint32_t addr, uint32_t bytes) const {
        if (others == 0) {
            return;
        }
        noc_semaphore_wait(ready, others);
        noc_semaphore_set(ready, 0);
        noc_async_write_multicast(addr, rect(addr), bytes, others, true);
        noc_async_writes_flushed();
        noc_semaphore_set_multicast(valid_addr, rect(valid_addr), others);
    }

    void receive() const {
        noc_semaphore_set(valid, 0);
        noc_semaphore_inc(get_noc_addr(x, y, ready_addr), 1);
        noc_semaphore_wait(valid, 1);
    }
};
'''

# g's tiles for one step: (k, m) in the order m, k, which is the place of the transposed tiles
READER = MCAST + r'''
void kernel_main() {
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t n_start = get_arg_val<uint32_t>(1);
    const uint32_t cols = get_arg_val<uint32_t>(2);
    const uint32_t parts = get_arg_val<uint32_t>(3);
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t Nt = get_compile_time_arg_val(1);
    constexpr uint32_t b = get_compile_time_arg_val(2);
    constexpr auto x_args = TensorAccessorArgs<3>();
    const auto x = TensorAccessor(x_args, x_addr);
    const uint32_t bytes = get_tile_size(tt::CBIndex::c_1);
    Mcast column;
    column.init(4, 2, 3);

    for (uint32_t part = 0; part < parts; ++part) {
        for (uint32_t n0 = n_start; n0 < n_start + cols; n0 += b) {
            for (uint32_t k0 = 0; k0 < Kt; k0 += b) {
                cb_reserve_back(tt::CBIndex::c_1, b * b);
                if (column.sender) {
                    const uint32_t block = get_write_ptr(tt::CBIndex::c_1);
                    uint32_t to = block;
                    for (uint32_t k = k0; k < k0 + b; ++k) {
                        for (uint32_t n = n0; n < n0 + b; ++n, to += bytes) {
                            noc_async_read_page(k * Nt + n, x, to);
                        }
                    }
                    noc_async_read_barrier();
                    column.send(block, b * b * bytes);
                } else {
                    column.receive();
                }
                cb_push_back(tt::CBIndex::c_1, b * b);
            }
        }
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
'''

WRITER = MCAST + r'''
void kernel_main() {
    const uint32_t g_addr = get_arg_val<uint32_t>(0);
    const uint32_t old_addr = get_arg_val<uint32_t>(1);
    const uint32_t out_addr = get_arg_val<uint32_t>(2);
    const uint32_t m_start = get_arg_val<uint32_t>(3);
    const uint32_t rows = get_arg_val<uint32_t>(4);
    const uint32_t n_start = get_arg_val<uint32_t>(5);
    const uint32_t cols = get_arg_val<uint32_t>(6);
    constexpr uint32_t Mt = get_compile_time_arg_val(0);
    constexpr uint32_t Kt = get_compile_time_arg_val(1);
    constexpr uint32_t Nt = get_compile_time_arg_val(2);
    constexpr uint32_t b = get_compile_time_arg_val(3);
    constexpr uint32_t W = get_compile_time_arg_val(4);
    constexpr auto g_args = TensorAccessorArgs<5>();
    constexpr auto old_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<old_args.next_compile_time_args_offset()>();
    const auto g = TensorAccessor(g_args, g_addr);
    const auto old = TensorAccessor(old_args, old_addr);
    const auto out = TensorAccessor(out_args, out_addr);
    const uint32_t bytes = get_tile_size(tt::CBIndex::c_5);
    Mcast row;
    row.init(7, 0, 1);

    // one part of g, K step by K step, in the order of g^T: w rows of b tiles
    auto load_g = [&](uint32_t m0, uint32_t w) {
        for (uint32_t k0 = 0; k0 < Kt; k0 += b) {
            cb_reserve_back(tt::CBIndex::c_5, b * W);
            if (row.sender) {
                const uint32_t block = get_write_ptr(tt::CBIndex::c_5);
                uint32_t to = block;
                for (uint32_t m = m0; m < m0 + w; ++m) {
                    for (uint32_t k = k0; k < k0 + b; ++k, to += bytes) {
                        noc_async_read_page(k * Mt + m, g, to);
                    }
                }
                noc_async_read_barrier();
                row.send(block, b * w * bytes);
            } else {
                row.receive();
            }
            cb_push_back(tt::CBIndex::c_5, b * W);
        }
    };

    const uint32_t m_end = m_start + rows;
    load_g(m_start, rows < W ? rows : W);
    for (uint32_t m0 = m_start; m0 < m_end; m0 += W) {
        const uint32_t w = m_end - m0 < W ? m_end - m0 : W;
        for (uint32_t n0 = n_start; n0 < n_start + cols; n0 += b) {
            // old and the result: row by row, as the compute kernel makes the subblocks
            cb_reserve_back(tt::CBIndex::c_2, b * W);
            uint32_t at = get_write_ptr(tt::CBIndex::c_2);
            for (uint32_t m = m0; m < m0 + w; ++m) {
                for (uint32_t n = n0; n < n0 + b; ++n, at += bytes) {
                    noc_async_read_page(m * Nt + n, old, at);
                }
            }
            noc_async_read_barrier();
            cb_push_back(tt::CBIndex::c_2, b * W);
            cb_wait_front(tt::CBIndex::c_16, b * W);
            at = get_read_ptr(tt::CBIndex::c_16);
            for (uint32_t m = m0; m < m0 + w; ++m) {
                for (uint32_t n = n0; n < n0 + b; ++n, at += bytes) {
                    noc_async_write_page(m * Nt + n, out, at);
                }
            }
            noc_async_write_barrier();
            cb_pop_front(tt::CBIndex::c_16, b * W);
        }
        if (m0 + W < m_end) {
            load_g(m0 + W, m_end - m0 - W < W ? m_end - m0 - W : W);
        }
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
'''

COMPUTE = r'''
#include <cstdint>
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/transpose.h"

constexpr uint32_t steps = get_compile_time_arg_val(0);    // K steps, at least 2
constexpr uint32_t b = get_compile_time_arg_val(1);        // 4: columns of a block, K tiles of a step
constexpr uint32_t W = get_compile_time_arg_val(2);        // rows of a full part
constexpr uint32_t gt = tt::CBIndex::c_0;                  // g^T of one part for all K, SrcB
constexpr uint32_t x = tt::CBIndex::c_1;                   // SrcA
constexpr uint32_t old = tt::CBIndex::c_2;
constexpr uint32_t sum = tt::CBIndex::c_3;                 // FP32 partial sums, one output block
constexpr uint32_t dw = tt::CBIndex::c_4;                  // the product, rounded to BF16
constexpr uint32_t g = tt::CBIndex::c_5;                   // g's tiles, not yet transposed
constexpr uint32_t out = tt::CBIndex::c_16;

void back_to_matmul() {
    matmul_block_init(gt, x, 0, b, 1, b);
}

void pack_four(uint32_t cb, uint32_t l1_acc) {
    tile_regs_commit();
    cb_reserve_back(cb, b);
    tile_regs_wait();
    pack_reconfig_data_format(cb);
    pack_reconfig_l1_acc(l1_acc);
    pack_block(0, cb, b);
    tile_regs_release();
    cb_push_back(cb, b);
}

// the tiles of a narrow part that are not used
void skip_rest(uint32_t cb, uint32_t tiles) {
    if (tiles) {
        cb_reserve_back(cb, tiles);
        cb_push_back(cb, tiles);
    }
}

void transpose_step(uint32_t tiles) {
    reconfig_data_format_srca(x, g);
    transpose_init(g);
    cb_wait_front(g, b * W);
    for (uint32_t t = 0; t < tiles; t += b) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < b; ++k) {
            transpose_tile(g, t + k, k);
        }
        pack_four(gt, 0);
    }
    cb_pop_front(g, b * W);
    reconfig_data_format_srca(g, x);
    back_to_matmul();
}

void load_to_dst(uint32_t cb) {
    reconfig_data_format_srca(x, cb);
    copy_init(cb);
    cb_wait_front(cb, b);
    copy_block(cb, 0, 0, b);
    cb_pop_front(cb, b);
    reconfig_data_format_srca(cb, x);
    back_to_matmul();
}

// out = old + dw on the FPU, all rows of the block after one init
void add_old(uint32_t w) {
    reconfig_data_format(x, old, gt, dw);
    add_init(old, dw);
    for (uint32_t m = 0; m < w; ++m) {
        cb_wait_front(old, b);
        cb_wait_front(dw, b);
        tile_regs_acquire();
        for (uint32_t n = 0; n < b; ++n) {
            add_tiles(old, dw, n, n, n);
        }
        pack_four(out, 0);
        cb_pop_front(old, b);
        cb_pop_front(dw, b);
    }
    reconfig_data_format(old, x, dw, gt);
    back_to_matmul();
}

void kernel_main() {
    const uint32_t blocks = get_arg_val<uint32_t>(0);      // output blocks per part
    const uint32_t rows = get_arg_val<uint32_t>(1);
    compute_kernel_hw_startup<SrcOrder::Reverse>(gt, x, sum);
    back_to_matmul();
    for (uint32_t m0 = 0; m0 < rows; m0 += W) {
        const uint32_t w = rows - m0 < W ? rows - m0 : W;
        const uint32_t rest = b * (W - w);
        for (uint32_t block = 0; block < blocks; ++block) {
            for (uint32_t step = 0; step < steps; ++step) {
                const bool last = step == steps - 1;
                const uint32_t g_at = step * b * W;
                if (block == 0) {                          // g^T of this part is made once and then held
                    transpose_step(b * w);
                    skip_rest(gt, rest);
                }
                cb_wait_front(gt, g_at + b * W);
                cb_wait_front(x, b * b);
                for (uint32_t m = 0; m < w; ++m) {         // a subblock: 1 row, 4 columns
                    tile_regs_acquire();
                    if (last) {
                        load_to_dst(sum);
                    }
                    for (uint32_t k = 0; k < b; ++k) {
                        matmul_block(gt, x, g_at + m * b + k, k * b, 0, 0, b, 1, b);
                    }
                    if (last) {
                        pack_four(dw, 0);
                    } else {
                        pack_four(sum, step == 0 ? 0 : 1);
                    }
                }
                if (last) {
                    add_old(w);
                    if (rest) {
                        cb_wait_front(sum, rest);
                        cb_pop_front(sum, rest);
                        cb_wait_front(old, rest);
                        cb_pop_front(old, rest);
                    }
                    skip_rest(out, rest);
                } else {
                    skip_rest(sum, rest);
                    // c_3 holds one output block: a full pop puts the write pointer back on the same tiles
                    if (step + 2 < steps) {
                        cb_wait_front(sum, b * W);
                        cb_pop_front(sum, b * W);
                    }
                }
                cb_pop_front(x, b * b);
            }
        }
        cb_pop_front(gt, steps * b * W);
    }
}
'''


# ------------------------------------------------------------- host side

def cut(mt, nt):
    """{(cx, cy): (first row, rows, first column, columns)} of the output tiles."""
    rows, cols = PER_CORE
    return {(n // cols, m // rows): (m, min(rows, mt - m), n, min(cols, nt - n))
            for m in range(0, mt, rows) for n in range(0, nt, cols)}


def parts(rows):
    """The rows of one core, in parts of g^T."""
    return [min(WIDTH, rows - m) for m in range(0, rows, WIDTH)]


def buffers(kt):
    """{index: (FP32?, tiles)}. A block of c_3 is the whole buffer (L1 accumulation)."""
    block = BLOCK * WIDTH
    return {CB_GT: (False, kt * WIDTH), CB_X: (False, 2 * BLOCK ** 2), CB_OLD: (False, block),
            CB_SUM: (True, block), CB_DW: (False, block), CB_G: (False, 2 * block),
            CB_OUT: (False, block)}


def matrix_tiles(t):
    """(rows, cols) in tiles of a 2-D tensor (leading dims must be 1)."""
    shape = list(t.padded_shape)
    assert len(shape) >= 2 and all(d == 1 for d in shape[:-2]), shape
    assert shape[-2] % 32 == 0 and shape[-1] % 32 == 0, shape
    return shape[-2] // 32, shape[-1] // 32


def program(g, x, old, out, device, fidelity='HiFi4'):
    """(io_tensors, ProgramDescriptor) for out = old + g^T @ x. `fidelity`: the math fidelity of the matmul, a
    name of ttnn.MathFidelity. The bits equal the stock matmul and add only at the stock ops' own fidelity."""
    import ttnn
    for t in (g, x, old, out):
        assert t.dtype == ttnn.bfloat16 and t.layout == ttnn.TILE_LAYOUT
    (kt, mt), (kt_x, nt) = matrix_tiles(g), matrix_tiles(x)
    assert kt_x == kt and matrix_tiles(old) == matrix_tiles(out) == (mt, nt)
    assert nt % BLOCK == kt % BLOCK == 0 and kt >= 2 * BLOCK, (mt, kt, nt)
    work = cut(mt, nt)
    last_x, last_y = max(work)
    grid = device.compute_with_storage_grid_size()
    assert last_x < grid.x and last_y < grid.y, f'needs {last_x + 1} x {last_y + 1} cores'
    # x is sent once per part to a whole grid column: every core must have the same number
    counts = {len(parts(rows)) for _, rows, _, _ in work.values()}
    assert len(counts) == 1, (f'{mt} output rows: the last grid row has {mt % PER_CORE[0]}, so fewer parts of g^T than the '
                              f'others ({sorted(counts)}); it needs more than {WIDTH}, or one grid row')
    num_parts, = counts
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(last_x, last_y))])

    def noc(cx, cy):
        c = device.worker_core_from_logical_core(ttnn.CoreCoord(cx, cy))
        return [c.x, c.y]

    def mcast(is_sender, sender, first, last, others):
        return [int(is_sender), *noc(*sender)] + ([*noc(*first), *noc(*last)] if others else [0] * 4) + [others]

    reader_rt, writer_rt, compute_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for (cx, cy), (m, rows, n, cols) in work.items():
        reader_rt[cx][cy] = [x.buffer_address(), n, cols, num_parts] + mcast(
            cy == 0, (cx, 0), (cx, 1), (cx, last_y), last_y)
        writer_rt[cx][cy] = [g.buffer_address(), old.buffer_address(), out.buffer_address(),
                             m, rows, n, cols] + mcast(cx == 0, (0, cy), (1, cy), (last_x, cy), last_x)
        compute_rt[cx][cy] = [cols // BLOCK, rows]

    compute_cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=getattr(ttnn.MathFidelity, fidelity), math_approx_mode=False,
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
        kernel(READER, [kt, nt, BLOCK] + accessor(x), reader_rt, ttnn.ReaderConfigDescriptor()),
        kernel(WRITER, [mt, kt, nt, BLOCK, WIDTH] + accessor(g) + accessor(old) + accessor(out),
               writer_rt, ttnn.WriterConfigDescriptor()),
        kernel(COMPUTE, [kt // BLOCK, BLOCK, WIDTH], compute_rt, compute_cfg),
    ]
    cbs = []
    for index, (fp32, tiles) in buffers(kt).items():
        dtype, page = (ttnn.float32, FP32_TILE) if fp32 else (ttnn.bfloat16, BF16_TILE)
        cbs.append(ttnn.CBDescriptor(
            total_size=page * tiles, core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)]))
    semaphores = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0)
                  for i in (SEM_G_READY, SEM_G_VALID, SEM_X_READY, SEM_X_VALID)]
    return [g, x, old, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=semaphores, cbs=cbs)


def run(device, inputs, outputs):
    import ttnn
    io, desc = program(inputs['g'], inputs['x'], inputs['old'], outputs['y'], device)
    ttnn.generic_op(io, desc)
