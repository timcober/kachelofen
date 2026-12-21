// A host model of the part of the kernel API that matmul-grad-add-fast uses. It runs the kernels' real C++ text: one thread
// per kernel and core. A tile is 16 x 16 floats, so integer data stays exact. Modelled: circular buffers with their limits,
// semaphores, multicast, DRAM pages that arrive only at the barrier, Dst, L1 accumulation, the selected formats, deadlock.
// Not modelled: BF16 rounding, faces, timing, the three threads of a compute kernel, NoC ordering between two commands.
#pragma once
#include <cstdint>
#include <functional>
#include <vector>
#define tt_l1_ptr

namespace tt { enum CBIndex : uint32_t { c_0, c_1, c_2, c_3, c_4, c_5, c_16 = 16 }; }

namespace model {
constexpr uint32_t T = 16;
struct Cb { uint32_t base = 0, page = 0, pages = 0; uint64_t pushed = 0, popped = 0; };
struct Core {
    uint32_t x, y;                       // NoC coordinates
    uint8_t* l1;
    Cb cb[32];
    uint32_t sem;                        // address of semaphore 0
};
struct Thread {
    Core* core;
    uint32_t noc;
    std::vector<uint32_t> args;
    std::vector<std::function<void()>> reads, writes;
    float dst[4][T * T];
    bool regs = false;
    int srca = -1, srcb = -1, pack = -1;
    uint32_t l1_acc = 0;
    const char* op = "";
    int op_a = -1, op_b = -1;
    int id;
};
extern thread_local Thread* me;
[[noreturn]] void die(const char* what, uint32_t a = 0, uint32_t b = 0);
void jitter();
void wait(std::function<bool()> ready);
void change(std::function<void()> what);
float* front(uint32_t cb, uint32_t index);     // a tile that a kernel may read
}

uint32_t get_arg(uint32_t i);
template <typename V> V get_arg_val(uint32_t i) { return get_arg(i); }
#ifdef KERNEL_CT_ARGS
constexpr uint32_t ct_args[] = {KERNEL_CT_ARGS};
constexpr uint32_t get_compile_time_arg_val(uint32_t i) { return ct_args[i]; }
#endif
void cb_reserve_back(uint32_t cb, uint32_t n);
void cb_push_back(uint32_t cb, uint32_t n);
void cb_wait_front(uint32_t cb, uint32_t n);
void cb_pop_front(uint32_t cb, uint32_t n);
