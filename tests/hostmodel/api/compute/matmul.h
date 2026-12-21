#pragma once
#include "../../model.h"
enum class SrcOrder { Normal, Reverse };
template <SrcOrder O> void compute_kernel_hw_startup(uint32_t a, uint32_t b, uint32_t o) {
    static_assert(O == SrcOrder::Reverse);
    model::me->srcb = a, model::me->srca = b, model::me->pack = o;
}
void matmul_block_init(uint32_t in0, uint32_t in1, uint32_t transpose, uint32_t ct, uint32_t rt, uint32_t kt);
void matmul_block(uint32_t in0, uint32_t in1, uint32_t i0, uint32_t i1, uint32_t dst, uint32_t transpose, uint32_t ct,
                  uint32_t rt, uint32_t kt);
void tile_regs_acquire();
void tile_regs_commit();
void tile_regs_wait();
void tile_regs_release();
void reconfig_data_format_srca(uint32_t from, uint32_t to);
void reconfig_data_format(uint32_t a_from, uint32_t a_to, uint32_t b_from, uint32_t b_to);
void pack_reconfig_data_format(uint32_t cb);
void pack_reconfig_l1_acc(uint32_t on);
void pack_block(uint32_t dst, uint32_t cb, uint32_t n);
void pack_tile_at(uint32_t dst, uint32_t cb, uint32_t at);
template <bool out_of_order = false> void pack_tile(uint32_t dst, uint32_t cb, uint32_t at) {
    static_assert(out_of_order);             // else the index is not used
    pack_tile_at(dst, cb, at);
}
void transpose_init(uint32_t cb);
void transpose_tile(uint32_t cb, uint32_t i, uint32_t dst);
void copy_init(uint32_t cb);
void copy_block(uint32_t cb, uint32_t i, uint32_t dst, uint32_t n);
void add_init(uint32_t a, uint32_t b);
void add_tiles(uint32_t a, uint32_t b, uint32_t ia, uint32_t ib, uint32_t dst);
