// See model.h. Usage: model SPEC OUT SEED. SPEC is text: sizes, buffers, tensors, then each core's arguments.
#include <sys/mman.h>

#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <random>
#include <string>
#include <thread>

#include "api/compute/matmul.h"
#include "api/dataflow/dataflow_api.h"
void reader_main();
void writer_main();
void compute_main();

namespace model {
thread_local Thread* me;
static thread_local std::mt19937 rng;
static std::mutex mutex;
static std::condition_variable cv;
static uint64_t version = 1;
static std::map<int, uint64_t> blocked;       // alive thread -> the version that it found not ready
static std::vector<Core> cores;
struct Tensor { uint32_t pages; std::vector<float> data; std::vector<uint32_t> reads, writes; };
static std::map<uint32_t, Tensor> tensors;
static const char* const NAMES[] = {"reader", "writer", "compute"};

void die(const char* what, uint32_t a, uint32_t b) {
    printf("FAULT %s %u %u", what, a, b);
    if (me) printf(" core %u %u %s", me->core->x, me->core->y, NAMES[me->id % 3]);
    printf("\n");
    fflush(stdout);
    _Exit(3);
}
void jitter() { if (rng() % 64 == 0) std::this_thread::sleep_for(std::chrono::microseconds(rng() % 60)); }
void wait(std::function<bool()> ready) {
    std::unique_lock<std::mutex> l(mutex);
    while (!ready()) {
        blocked[me->id] = version;
        bool all = true;
        for (auto& [id, v] : blocked) all &= v == version;
        if (all) die("deadlock");
        cv.wait(l);
    }
    blocked[me->id] = 0;
}
void change(std::function<void()> what) {
    jitter();
    std::lock_guard<std::mutex> l(mutex);
    what();
    ++version;
    cv.notify_all();
}
static Cb& cb_of(uint32_t i) {
    Cb& c = me->core->cb[i];
    if (!c.pages) die("no such buffer", i);
    return c;
}
static uint32_t at(const Cb& c, uint64_t count) { return c.base + count % c.pages * c.page; }
float* front(uint32_t i, uint32_t index) {
    Cb& c = cb_of(i);
    std::lock_guard<std::mutex> l(mutex);
    if (c.popped + index >= c.pushed) die("read of a tile that is not there", i, index);
    if (c.popped % c.pages + index >= c.pages) die("read past the end of the buffer", i, index);
    return reinterpret_cast<float*>(uintptr_t(at(c, c.popped) + index * c.page));
}
static Core& core_at(uint32_t x, uint32_t y) {
    for (Core& c : cores) if (c.x == x && c.y == y) return c;
    die("no core at", x, y);
}
static void each(uint64_t to, uint32_t others, std::function<void(Core&)> f) {
    uint32_t v[4];
    for (int i = 0; i < 4; ++i) v[i] = to >> (32 + 8 * i) & 255;
    if (me->noc == 1) std::swap(v[0], v[2]), std::swap(v[1], v[3]);
    if (v[0] > v[2] || v[1] > v[3]) die("multicast corners in the wrong order", me->noc);
    uint32_t n = 0;
    for (uint32_t x = v[0]; x <= v[2]; ++x) for (uint32_t y = v[1]; y <= v[3]; ++y) {
        Core& c = core_at(x, y);
        if (&c == me->core) continue;
        f(c), ++n;
    }
    if (n != others) die("multicast count", n, others);
}
static uint32_t there(const Core& c, uint32_t addr) { return addr - uint32_t(uintptr_t(me->core->l1)) + uint32_t(uintptr_t(c.l1)); }
}  // namespace model
using namespace model;

uint32_t get_arg(uint32_t i) { return i < me->args.size() ? me->args[i] : (die("argument", i), 0); }
void cb_reserve_back(uint32_t i, uint32_t n) {
    Cb& c = cb_of(i);
    if (n > c.pages) die("reserve more than the buffer", i, n);
    wait([&] { return c.pushed - c.popped + n <= c.pages; });
}
void cb_push_back(uint32_t i, uint32_t n) {
    Cb& c = cb_of(i);
    change([&] {
        if (c.pushed - c.popped + n > c.pages) die("push without space", i, n);
        if (c.pushed % c.pages + n > c.pages) die("a push wraps inside a block", i, n);
        c.pushed += n;
    });
}
void cb_wait_front(uint32_t i, uint32_t n) {
    Cb& c = cb_of(i);
    if (n > c.pages) die("wait for more than the buffer", i, n);
    wait([&] { return c.pushed - c.popped >= n; });
}
void cb_pop_front(uint32_t i, uint32_t n) {
    Cb& c = cb_of(i);
    change([&] {
        if (c.pushed - c.popped < n) die("pop of tiles that are not there", i, n);
        if (c.popped % c.pages + n > c.pages) die("a pop wraps inside a block", i, n);
        // spoil what is given back, so that a late reader shows; c_3 stays: the next K step adds to it in L1
        for (uint32_t k = 0; k < n && i != 3; ++k) memset(reinterpret_cast<void*>(uintptr_t(at(c, c.popped + k))), 0x7f, c.page);
        c.popped += n;
    });
}

// ---------------------------------------------------------------- data movement
uint32_t get_tile_size(uint32_t i) { return cb_of(i).page; }
uint32_t get_write_ptr(uint32_t i) { std::lock_guard<std::mutex> l(model::mutex); Cb& c = cb_of(i); return at(c, c.pushed); }
uint32_t get_read_ptr(uint32_t i) { std::lock_guard<std::mutex> l(model::mutex); Cb& c = cb_of(i); return at(c, c.popped); }
uint32_t get_semaphore(uint32_t id) { return me->core->sem + 16 * id; }
static Tensor& tensor(uint32_t addr, uint32_t page) {
    auto t = tensors.find(addr);
    if (t == tensors.end() || page >= t->second.pages) die("page outside the tensor", addr, page);
    return t->second;
}
void noc_async_read_page(uint32_t id, const TensorAccessor& a, uint32_t to) {
    Tensor& t = tensor(a.addr, id);
    me->reads.push_back([&t, id, to] { ++t.reads[id]; memcpy(reinterpret_cast<void*>(uintptr_t(to)), &t.data[id * T * T], 4 * T * T); });
}
void noc_async_write_page(uint32_t id, const TensorAccessor& a, uint32_t from) {
    Tensor& t = tensor(a.addr, id);
    me->writes.push_back([&t, id, from] { ++t.writes[id]; memcpy(&t.data[id * T * T], reinterpret_cast<void*>(uintptr_t(from)), 4 * T * T); });
}
static void finish(std::vector<std::function<void()>>& q) { change([&] { for (auto& f : q) f(); }); q.clear(); }
void noc_async_read_barrier() { finish(me->reads); }
void noc_async_write_barrier() { finish(me->writes); }
void noc_async_writes_flushed() {}
void noc_async_atomic_barrier() {}
uint64_t get_noc_addr(uint32_t x, uint32_t y, uint32_t addr) { return get_noc_multicast_addr(x, y, 0, 0, addr); }
uint64_t get_noc_multicast_addr(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t addr) {
    return uint64_t(y1) << 56 | uint64_t(x1) << 48 | uint64_t(y0) << 40 | uint64_t(x0) << 32 | addr;
}
void noc_async_write_multicast(uint32_t from, uint64_t to, uint32_t bytes, uint32_t others, bool) {
    if (!me->reads.empty()) die("multicast before the read barrier");
    change([&] {
        each(to, others, [&](Core& c) {
            const uint32_t addr = there(c, uint32_t(to));
            bool open = false;                          // the other core must have reserved this very block
            for (Cb& b : c.cb) open |= b.pages && at(b, b.pushed) == addr && b.pushed - b.popped + bytes / b.page <= b.pages;
            if (!open) die("multicast into a place that is not reserved", c.x, c.y);
            memcpy(reinterpret_cast<void*>(uintptr_t(addr)), reinterpret_cast<void*>(uintptr_t(from)), bytes);
        });
    });
}
void noc_semaphore_set_multicast(uint32_t from, uint64_t to, uint32_t others) {
    change([&] { each(to, others, [&](Core& c) {
        *reinterpret_cast<uint32_t*>(uintptr_t(there(c, uint32_t(to)))) = *reinterpret_cast<uint32_t*>(uintptr_t(from)); }); });
}
void noc_semaphore_set(volatile uint32_t* sem, uint32_t value) { change([&] { *sem = value; }); }
void noc_semaphore_wait(volatile uint32_t* sem, uint32_t value) { wait([&] { return *sem == value; }); }
void noc_semaphore_inc(uint64_t to, uint32_t by) {
    Core& c = core_at(to >> 32 & 255, to >> 40 & 255);
    change([&] { *reinterpret_cast<uint32_t*>(uintptr_t(there(c, uint32_t(to)))) += by; });
}

// ---------------------------------------------------------------- compute
static void need(const char* op, int a, int b) {
    if (strcmp(me->op, op) || me->op_a != a || me->op_b != b) die("the op has no init", a, b);
    if (me->srca != a || (b >= 0 && me->srcb != b)) die("the formats are of another buffer", a, b);
    if (!me->regs) die("Dst is not acquired");
}
static void init(const char* op, int a, int b) { me->op = op, me->op_a = a, me->op_b = b; }
static float* dst(uint32_t i) { return i < 4 ? me->dst[i] : (die("Dst index", i), nullptr); }
void matmul_block_init(uint32_t in0, uint32_t in1, uint32_t, uint32_t ct, uint32_t rt, uint32_t) {
    if (ct * rt > 4) die("subblock larger than Dst", ct, rt);
    init("matmul", in1, in0);
}
void matmul_block(uint32_t in0, uint32_t in1, uint32_t i0, uint32_t i1, uint32_t d, uint32_t, uint32_t ct, uint32_t rt, uint32_t kt) {
    need("matmul", in1, in0);
    for (uint32_t r = 0; r < rt; ++r) for (uint32_t c = 0; c < ct; ++c) {
        const float *a = front(in0, i0 + r * kt), *b = front(in1, i1 + c);
        float* o = dst(d + r * ct + c);
        for (uint32_t i = 0; i < T; ++i) for (uint32_t k = 0; k < T; ++k) for (uint32_t j = 0; j < T; ++j)
            o[i * T + j] += a[i * T + k] * b[k * T + j];
    }
}
void tile_regs_acquire() { if (me->regs) die("Dst acquired twice"); me->regs = true; memset(me->dst, 0, sizeof me->dst); }
void tile_regs_commit() { if (!me->regs) die("commit without acquire"); }
void tile_regs_wait() {}
void tile_regs_release() { me->regs = false; }
void reconfig_data_format_srca(uint32_t from, uint32_t to) { if (me->srca != int(from)) die("SrcA had another format", from); me->srca = to; }
void reconfig_data_format(uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    reconfig_data_format_srca(a0, a1);
    if (me->srcb != int(b0)) die("SrcB had another format", b0);
    me->srcb = b1;
}
void pack_reconfig_data_format(uint32_t cb) { me->pack = cb; }
void pack_reconfig_l1_acc(uint32_t on) { me->l1_acc = on; }
static void pack(uint32_t d, uint32_t i, uint32_t at_tile) {
    if (me->pack != int(i)) die("the packer has another format", i);
    Cb& c = cb_of(i);
    std::lock_guard<std::mutex> l(model::mutex);
    if (c.pushed - c.popped + at_tile + 1 > c.pages) die("pack without space", i, at_tile + 1);
    if (c.pushed % c.pages + at_tile >= c.pages) die("pack past the end of the buffer", i, at_tile);
    float *to = reinterpret_cast<float*>(uintptr_t(at(c, c.pushed) + at_tile * c.page)), *from = dst(d);
    for (uint32_t e = 0; e < T * T; ++e) to[e] = me->l1_acc ? to[e] + from[e] : from[e];
}
void pack_block(uint32_t d, uint32_t i, uint32_t n) { for (uint32_t k = 0; k < n; ++k) pack(d + k, i, k); }
void pack_tile_at(uint32_t d, uint32_t i, uint32_t at_tile) { pack(d, i, at_tile); }
void transpose_init(uint32_t cb) { init("transpose", cb, -1); }
void transpose_tile(uint32_t cb, uint32_t i, uint32_t d) {
    need("transpose", cb, -1);
    const float* a = front(cb, i);
    for (uint32_t r = 0; r < T; ++r) for (uint32_t c = 0; c < T; ++c) dst(d)[r * T + c] = a[c * T + r];
}
void copy_init(uint32_t cb) { init("copy", cb, -1); }
void copy_block(uint32_t cb, uint32_t i, uint32_t d, uint32_t n) {
    need("copy", cb, -1);
    for (uint32_t k = 0; k < n; ++k) memcpy(dst(d + k), front(cb, i + k), 4 * T * T);
}
void add_init(uint32_t a, uint32_t b) { init("add", a, b); }
void add_tiles(uint32_t a, uint32_t b, uint32_t ia, uint32_t ib, uint32_t d) {
    need("add", a, b);
    const float *p = front(a, ia), *q = front(b, ib);
    for (uint32_t e = 0; e < T * T; ++e) dst(d)[e] = p[e] + q[e];
}

int main(int, char** argv) {
    std::ifstream in(argv[1], std::ios::binary);
    uint32_t n_cb, n_tensor, n_core, l1_bytes = 64;
    in >> n_cb;
    Cb cbs[32];
    for (uint32_t i = 0, id; i < n_cb; ++i) {
        in >> id;
        in >> cbs[id].page >> cbs[id].pages;
        cbs[id].base = l1_bytes, l1_bytes += cbs[id].page * cbs[id].pages;
    }
    in >> n_tensor;
    std::string path;
    for (uint32_t i = 0, addr, pages; i < n_tensor; ++i) {
        in >> addr >> pages >> path;
        Tensor& t = tensors[addr];
        t.pages = pages, t.data.resize(pages * T * T), t.reads.resize(pages), t.writes.resize(pages);
        std::ifstream(path, std::ios::binary).read(reinterpret_cast<char*>(t.data.data()), 4 * t.data.size());
    }
    in >> n_core;
    cores.resize(n_core);
    std::vector<Thread> threads(3 * n_core);
    for (uint32_t i = 0; i < n_core; ++i) {
        Core& c = cores[i];
        in >> c.x >> c.y;
        c.l1 = static_cast<uint8_t*>(mmap(nullptr, l1_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT, -1, 0));
        if (c.l1 == MAP_FAILED) die("no memory");
        c.sem = uint32_t(uintptr_t(c.l1));
        for (uint32_t k = 0; k < 32; ++k) c.cb[k] = cbs[k], c.cb[k].base += c.sem;
        for (uint32_t k = 0, n; k < 3; ++k) {
            Thread& t = threads[3 * i + k];
            t.core = &c, t.noc = k == 1, t.id = 3 * i + k;
            in >> n;
            t.args.resize(n);
            for (uint32_t& a : t.args) in >> a;
            blocked[t.id] = 0;
        }
    }
    if (!in) die("bad spec");
    void (*const mains[])() = {reader_main, writer_main, compute_main};
    std::vector<std::thread> run;
    for (Thread& t : threads)
        run.emplace_back([&t, &mains, argv] {
            me = &t;
            rng.seed(atoi(argv[3]) * 1000 + t.id);
            mains[t.id % 3]();
            if (!t.reads.empty() || !t.writes.empty()) die("transfers without a barrier");
            // the end of a thread can leave the others in a deadlock: wake them, and let the last one see it
            change([&] { blocked.erase(t.id); });
        });
    for (std::thread& t : run) t.join();
    for (Core& c : cores) for (uint32_t k = 0; k < 32; ++k) if (c.cb[k].pushed != c.cb[k].popped) die("tiles left in a buffer", k);
    std::ofstream out(argv[2], std::ios::binary);
    for (auto& [addr, t] : tensors) {
        uint32_t reads = 0, writes = 0, most = 0;
        for (uint32_t p = 0; p < t.pages; ++p) reads += t.reads[p], writes += t.writes[p], most = std::max(most, t.writes[p]);
        printf("tensor %u reads %u writes %u most %u\n", addr, reads, writes, most);
        if (writes) out.write(reinterpret_cast<char*>(t.data.data()), 4 * t.data.size());
    }
    printf("ok\n");
}
