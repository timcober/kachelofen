#pragma once
#include "../../model.h"
#define noc_index (model::me->noc)
template <uint32_t N> struct TensorAccessorArgs {
    static constexpr uint32_t next_compile_time_args_offset() { return N + 2; }
};
struct TensorAccessor {
    uint32_t addr;
    template <uint32_t N> TensorAccessor(const TensorAccessorArgs<N>&, uint32_t a) : addr(a) {}
};
uint32_t get_tile_size(uint32_t cb);
uint32_t get_write_ptr(uint32_t cb);
uint32_t get_read_ptr(uint32_t cb);
uint32_t get_semaphore(uint32_t id);
void noc_async_read_page(uint32_t id, const TensorAccessor& t, uint32_t to);
void noc_async_write_page(uint32_t id, const TensorAccessor& t, uint32_t from);
void noc_async_read_barrier();
void noc_async_write_barrier();
void noc_async_writes_flushed();
void noc_async_atomic_barrier();
uint64_t get_noc_addr(uint32_t x, uint32_t y, uint32_t addr);
uint64_t get_noc_multicast_addr(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t addr);
void noc_async_write_multicast(uint32_t from, uint64_t to, uint32_t bytes, uint32_t others, bool linked = false);
void noc_semaphore_set_multicast(uint32_t from, uint64_t to, uint32_t others);
void noc_semaphore_set(volatile uint32_t* sem, uint32_t value);
void noc_semaphore_wait(volatile uint32_t* sem, uint32_t value);
void noc_semaphore_inc(uint64_t to, uint32_t by);
