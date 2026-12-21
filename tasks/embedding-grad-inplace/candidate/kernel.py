"""embedding-grad-inplace: y[ids[i]] += de[i], in place, only the tile rows
that a token hits.

The host knows the ids. It makes a schedule: the touched tile rows ("rows"),
for each row the groups of 32 tokens that hit it, and for each such pair a
32-byte mask (byte i = the row inside the tile for token i, 255 = not here).
The rows are divided into splits of about equal work. One split has UNITS
cores; each of them takes an equal part of the tile columns.

A core does this for each of its tile columns and rows:
1. Dst 1 = 0 in FP32; add the token rows of every pair, groups ascending.
   This is embedding_bw's sum in its order.
2. Round Dst 1 to BF16, ties to even, with the SFPU typecast, as embedding_bw
   does at its end.
3. Add the old tile and this tile on the FPU and pack it: ttnn.add's rounding.

No core reads or writes a tile row without a token.
"""
import heapq

import numpy as np

TILE = 32
PAGE_WORDS = 16        # a schedule page has 64 B, the DRAM read alignment
UNITS = 4              # cores of one split, each with 1/4 of the tile columns
ROW_COST = 2           # a row's own cost (read, add, write) in pairs
BATCH = 8              # de tiles of one read
L1_LIMIT = 1_200_000
BF16_TILE = 2048
CB_OLD, CB_DE, CB_MASK, CB_COUNT, CB_ROWS, CB_GROUPS, CB_WROWS, CB_SUM, CB_OUT = 0, 1, 2, 3, 4, 5, 6, 7, 16

READER = r'''
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t y_addr = get_arg_val<uint32_t>(0);
    const uint32_t de_addr = get_arg_val<uint32_t>(1);
    const uint32_t s_addr = get_arg_val<uint32_t>(2);
    const uint32_t h0 = get_arg_val<uint32_t>(3);
    const uint32_t rows_page = get_arg_val<uint32_t>(4);
    const uint32_t n_rows = get_arg_val<uint32_t>(5);
    const uint32_t groups_page = get_arg_val<uint32_t>(6);
    const uint32_t mask_page = get_arg_val<uint32_t>(7);
    const uint32_t n_pairs = get_arg_val<uint32_t>(8);
    constexpr uint32_t Ht = get_compile_time_arg_val(0);
    constexpr uint32_t columns = get_compile_time_arg_val(1);
    constexpr uint32_t batch = get_compile_time_arg_val(2);
    constexpr uint32_t cap = get_compile_time_arg_val(3);  // pages of c_1
    constexpr auto y_args = TensorAccessorArgs<4>();
    constexpr auto de_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
    constexpr auto s_args = TensorAccessorArgs<de_args.next_compile_time_args_offset()>();
    const auto y = TensorAccessor(y_args, y_addr);
    const auto de = TensorAccessor(de_args, de_addr);
    const auto s = TensorAccessor(s_args, s_addr);
    const uint32_t tile_bytes = get_tile_size(tt::CBIndex::c_0);

    // c_4 and c_5 are scratch of this kernel; the masks stay in c_2 until the end
    const uint32_t rows_l1 = get_write_ptr(tt::CBIndex::c_4);
    const uint32_t groups_l1 = get_write_ptr(tt::CBIndex::c_5);
    cb_reserve_back(tt::CBIndex::c_2, n_pairs);
    const uint32_t mask_l1 = get_write_ptr(tt::CBIndex::c_2);
    for (uint32_t p = 0; p < (n_rows + 7) / 8; ++p) {
        noc_async_read_page(rows_page + p, s, rows_l1 + 64 * p);
    }
    for (uint32_t p = 0; p < (n_pairs + 15) / 16; ++p) {
        noc_async_read_page(groups_page + p, s, groups_l1 + 64 * p);
    }
    for (uint32_t p = 0; p < (n_pairs + 1) / 2; ++p) {
        noc_async_read_page(mask_page + p, s, mask_l1 + 64 * p);
    }
    noc_async_read_barrier();
    cb_push_back(tt::CBIndex::c_2, n_pairs);

    auto rows = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rows_l1);
    auto groups = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(groups_l1);
    uint32_t slot = 0;  // write position in c_1: one reservation must not cross its end
    for (uint32_t h = h0; h < h0 + columns; ++h) {
        uint32_t q = 0;
        for (uint32_t k = 0; k < n_rows; ++k) {
            const uint32_t r = rows[2 * k];
            const uint32_t n = rows[2 * k + 1];
            cb_reserve_back(tt::CBIndex::c_3, 1);
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(tt::CBIndex::c_3))[0] = n;
            cb_push_back(tt::CBIndex::c_3, 1);
            cb_reserve_back(tt::CBIndex::c_0, 1);
            noc_async_read_page(r * Ht + h, y, get_write_ptr(tt::CBIndex::c_0));
            for (uint32_t j = 0; j < n;) {
                uint32_t m = n - j;
                if (m > batch) {
                    m = batch;
                }
                if (m > cap - slot) {
                    m = cap - slot;
                }
                cb_reserve_back(tt::CBIndex::c_1, m);
                uint32_t to = get_write_ptr(tt::CBIndex::c_1);
                for (uint32_t i = 0; i < m; ++i, to += tile_bytes) {
                    noc_async_read_page(groups[q + i] * Ht + h, de, to);
                }
                noc_async_read_barrier();  // the first one also covers the old tile
                cb_push_back(tt::CBIndex::c_1, m);
                slot = (slot + m == cap) ? 0 : slot + m;
                q += m;
                j += m;
            }
            cb_push_back(tt::CBIndex::c_0, 1);
        }
    }
}
'''

COMPUTE = r'''
#include <cstdint>
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cb_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/reshuffle.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    const uint32_t n_rows = get_arg_val<uint32_t>(0);
    const uint32_t n_pairs = get_arg_val<uint32_t>(1);
    constexpr uint32_t columns = get_compile_time_arg_val(0);
    constexpr uint32_t cb_old = tt::CBIndex::c_0;
    constexpr uint32_t cb_de = tt::CBIndex::c_1;
    constexpr uint32_t cb_mask = tt::CBIndex::c_2;
    constexpr uint32_t cb_count = tt::CBIndex::c_3;
    constexpr uint32_t cb_sum = tt::CBIndex::c_7;
    constexpr uint32_t cb_out = tt::CBIndex::c_16;

    // every CB that is unpacked or packed is BF16: no format changes later
    compute_kernel_hw_startup(cb_old, cb_sum, cb_out);
    cb_wait_front(cb_mask, n_pairs);
    const uint32_t masks = get_tile_address(cb_mask, 0);
#if defined(ARCH_BLACKHOLE)
    asm volatile("fence");  // drop stale L1 data, tt-metal issue 11816
#endif
    for (uint32_t h = 0; h < columns; ++h) {
        uint32_t q = 0;
        for (uint32_t k = 0; k < n_rows; ++k) {
            cb_wait_front(cb_count, 1);
#if defined(ARCH_BLACKHOLE)
            asm volatile("fence");
#endif
            const uint32_t n = read_tile_value(cb_count, 0, 0);
            cb_pop_front(cb_count, 1);

            tile_regs_acquire();
            fill_tile_init();
            fill_tile(1, 0.0f);
            for (uint32_t j = 0; j < n; ++j, ++q) {
                cb_wait_front(cb_de, 1);
                copy_init(cb_de);
                copy_tile(cb_de, 0, 0);
                reshuffle_rows_tile_init();
                // Dst 1 [mask[i]] += Dst 0 [i]; the LLK skips a 16-byte header that a CB page does not have
                reshuffle_rows_tile(0, masks + 32 * q - 16);
                cb_pop_front(cb_de, 1);
            }
            typecast_tile_init<0u, 5u>();  // FP32 to BF16, ties to even
            typecast_tile<0u, 5u>(1);
            tile_regs_commit();
            cb_reserve_back(cb_sum, 1);
            tile_regs_wait();
            pack_tile(1, cb_sum);
            tile_regs_release();
            cb_push_back(cb_sum, 1);

            cb_wait_front(cb_old, 1);
            cb_wait_front(cb_sum, 1);
            add_init(cb_old, cb_sum);
            tile_regs_acquire();
            add_tiles(cb_old, cb_sum, 0, 0, 0);
            tile_regs_commit();
            cb_reserve_back(cb_out, 1);
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();
            cb_push_back(cb_out, 1);
            cb_pop_front(cb_old, 1);
            cb_pop_front(cb_sum, 1);
        }
    }
    cb_pop_front(cb_mask, n_pairs);
}
'''

WRITER = r'''
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t y_addr = get_arg_val<uint32_t>(0);
    const uint32_t s_addr = get_arg_val<uint32_t>(1);
    const uint32_t h0 = get_arg_val<uint32_t>(2);
    const uint32_t rows_page = get_arg_val<uint32_t>(3);
    const uint32_t n_rows = get_arg_val<uint32_t>(4);
    constexpr uint32_t Ht = get_compile_time_arg_val(0);
    constexpr uint32_t columns = get_compile_time_arg_val(1);
    constexpr auto y_args = TensorAccessorArgs<2>();
    constexpr auto s_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
    const auto y = TensorAccessor(y_args, y_addr);
    const auto s = TensorAccessor(s_args, s_addr);

    const uint32_t rows_l1 = get_write_ptr(tt::CBIndex::c_6);  // scratch of this kernel
    for (uint32_t p = 0; p < (n_rows + 7) / 8; ++p) {
        noc_async_read_page(rows_page + p, s, rows_l1 + 64 * p);
    }
    noc_async_read_barrier();
    auto rows = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rows_l1);
    for (uint32_t h = h0; h < h0 + columns; ++h) {
        for (uint32_t k = 0; k < n_rows; ++k) {
            cb_wait_front(tt::CBIndex::c_16, 1);
            noc_async_write_page(rows[2 * k] * Ht + h, y, get_read_ptr(tt::CBIndex::c_16));
            noc_async_writes_flushed();  // the tile has left L1, so its page can be used again
            cb_pop_front(tt::CBIndex::c_16, 1);
        }
    }
    noc_async_write_barrier();
}
'''


def pairs_of(ids):
    """(row, group, masks) of every (tile row, token group) pair, by row and
    then by group."""
    ids = np.asarray(ids).reshape(-1).astype(np.int64)
    assert ids.size and ids.size % TILE == 0, ids.size
    tokens = ids.reshape(-1, TILE)
    groups = len(tokens)
    keys = np.unique((tokens >> 5) * groups + np.arange(groups)[:, None])
    row, group = keys // groups, keys % groups
    hit = tokens[group]
    return row, group, np.where(hit >> 5 == row[:, None], hit & 31, 255).astype(np.uint8)


def schedule(ids, splits):
    """(pages, plan). `pages` is a uint32 array (P, 16). plan[s] has the first
    page of the split's rows (r, n), groups and masks, and their numbers. The
    rows go to the split with the least work, longest row first."""
    row, group, masks = pairs_of(ids)
    rows, counts = np.unique(row, return_counts=True)
    owner = np.empty(len(rows), np.int64)
    work = [(0, s) for s in range(splits)]
    for k in np.argsort(-counts, kind='stable').tolist():
        load, s = work[0]
        owner[k] = s
        heapq.heapreplace(work, (load + ROW_COST + int(counts[k]), s))
    pair_owner = np.repeat(owner, counts)
    pages, plan, used = [], [], 0
    for s in range(splits):
        mine, pairs = owner == s, pair_owner == s
        entry = {'n_rows': int(mine.sum()), 'n_pairs': int(pairs.sum())}
        for name, words in (('rows_page', np.stack([rows[mine], counts[mine]], 1)),
                            ('groups_page', group[pairs]),
                            ('mask_page', np.ascontiguousarray(masks[pairs]).view(np.uint32))):
            block = np.zeros((-(-words.size // PAGE_WORDS), PAGE_WORDS), np.uint32)
            block.reshape(-1)[:words.size] = words.reshape(-1)
            entry[name] = used
            pages.append(block)
            used += len(block)
        plan.append(entry)
    return np.concatenate(pages), plan


def layout(cores, width):
    """(units, splits): each split has `units` cores with width / units tile
    columns each."""
    units = max(u for u in (1, 2, UNITS) if width % u == 0 and u <= cores)
    return units, cores // units


def cb_sizes(tokens):
    """{cb: (bytes, page)} for the most rows and pairs that `tokens` can make,
    so the program does not change with the ids."""
    row_bytes = -(-tokens // 8) * 64
    return {CB_OLD: (2 * BF16_TILE, BF16_TILE), CB_DE: (2 * BATCH * BF16_TILE, BF16_TILE),
            CB_MASK: (-(-tokens // 2) * 64, 32), CB_COUNT: (64, 16),
            CB_ROWS: (row_bytes, 64), CB_GROUPS: (-(-tokens // 16) * 64, 64), CB_WROWS: (row_bytes, 64),
            CB_SUM: (BF16_TILE, BF16_TILE), CB_OUT: (4 * BF16_TILE, BF16_TILE)}


def core_args(plan, units, columns, y, de, s):
    """[(core index, reader, compute, writer arguments)] of every core with work."""
    out = []
    for i, p in enumerate(plan):
        if p['n_rows']:
            for u in range(units):
                h0 = u * columns
                out.append((i * units + u,
                            [y, de, s, h0, p['rows_page'], p['n_rows'], p['groups_page'], p['mask_page'], p['n_pairs']],
                            [p['n_rows'], p['n_pairs']],
                            [y, s, h0, p['rows_page'], p['n_rows']]))
    return out


def run(device, inputs, outputs, upload):
    import ttnn
    ids, de, y = inputs['ids'], inputs['de'], outputs['y']
    for t in (de, y):
        assert t.dtype == ttnn.bfloat16 and t.layout == ttnn.TILE_LAYOUT
    shape, tokens = list(y.padded_shape), int(np.size(ids))
    width = shape[-1] // TILE
    assert list(de.padded_shape) == [1, 1, tokens, shape[-1]] and shape[:2] == [1, 1], (shape, tokens)
    assert int(np.max(ids)) < shape[-2], 'an id outside the table'
    sizes = cb_sizes(tokens)
    assert sum(total for total, _ in sizes.values()) <= L1_LIMIT, f'{tokens} tokens do not fit into L1'

    grid = device.compute_with_storage_grid_size()
    places = [(x, yy) for yy in range(grid.y) for x in range(grid.x)]
    units, splits = layout(len(places), width)
    columns = width // units
    pages, plan = schedule(ids, splits)
    sched = upload(pages)
    work = core_args(plan, units, columns, y.buffer_address(), de.buffer_address(), sched.buffer_address())
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*places[i]), ttnn.CoreCoord(*places[i]))
                               for i, *_ in work])
    runtime = [ttnn.RuntimeArgs() for _ in range(3)]
    for i, *args in work:
        cx, cy = places[i]
        for target, values in zip(runtime, args):
            target[cx][cy] = values

    def accessor(*tensors):
        return [a for t in tensors for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]

    def kernel(source, ct_args, rt_args, config):
        return ttnn.KernelDescriptor(
            kernel_source=source, source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
            core_ranges=cores, compile_time_args=ct_args, runtime_args=rt_args, config=config)

    compute_cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
        fp32_dest_acc_en=True, dst_full_sync_en=False)
    kernels = [
        kernel(READER, [width, columns, BATCH, 2 * BATCH] + accessor(y, de, sched), runtime[0],
               ttnn.ReaderConfigDescriptor()),
        kernel(WRITER, [width, columns] + accessor(y, sched), runtime[2], ttnn.WriterConfigDescriptor()),
        kernel(COMPUTE, [columns], runtime[1], compute_cfg)]
    cbs = [ttnn.CBDescriptor(total_size=total, core_ranges=cores, format_descriptors=[
        ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=page)])
        for i, (total, page) in sizes.items()]
    ttnn.generic_op([de, sched, y], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
