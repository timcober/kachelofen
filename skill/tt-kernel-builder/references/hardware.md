# The machine model for kernel writers

This page holds what is the same on every Tenstorrent Tensix architecture.
Numbers that differ per chip are on the architecture pages:

| Architecture | Page | What it holds |
|---|---|---|
| Blackhole | [arch/blackhole.md](arch/blackhole.md) | official facts with sources and programming rules |
| Wormhole B0 | [arch/wormhole.md](arch/wormhole.md) | official facts with sources only, and the differences that change kernel code |

Find the architecture first: `ttnn.get_arch_name()` or `device.arch()` on
the host, and read its page. Then read the sizes that matter on the device
itself (grid, L1, DRAM banks, clock); products of one architecture differ.

Primary sources: tt-metal `METALIUM_GUIDE.md`, the TT-Metalium "advanced
topics" pages (https://docs.tenstorrent.com/tt-metal/latest/tt-metalium/tt_metal/advanced_topics/),
`tech_reports/` in https://github.com/tenstorrent/tt-metal, and
https://github.com/tenstorrent/tt-isa-documentation (one folder per
architecture).

## Chip

- A grid of Tensix cores, DRAM cores, Ethernet cores and two NoCs. Some
  Tensix cores are fused off per product and some serve dispatch, so the
  compute grid is smaller than the die. Read
  `device.compute_with_storage_grid_size()`; never assume it.
- DRAM is GDDR6 in a few banks. An interleaved buffer needs one contiguous
  block in every bank, so long-lived buffers fragment the banks and a
  request can fail with plenty of total memory free. Predict a large
  buffer's fit against the largest free block at that point of the
  program, and read the allocator's peak after a full step.
- The AI clock (AICLK) is set by firmware and moves under load and power
  limits. Compare kernels in cycles; sample the clock during the timed
  window (`measurement.md` §1).

## Tensix core

- **L1** is the core's SRAM: CBs, kernel binaries, stacks and L1 tensors
  live there. What a kernel can use is smaller than the hardware size:
  firmware, mailboxes and the kernel-config region sit below the allocator
  base. On the device, `ttnn.get_memory_view(device, ttnn.BufferType.L1)`
  gives `total_bytes_per_bank` and `largest_contiguous_bytes_free_per_bank`,
  and `ttnn.get_allocator_base_address(device, ttnn.BufferType.L1)` the base
  (late-2026 names).
- Five small RISC-V cores: two for data movement (BRISC and NCRISC, each
  attached to one NoC by default), three for compute (TRISC0 unpack,
  TRISC1 math, TRISC2 pack). They issue work; they do not compute tensors
  themselves. Scalar math on them is slow; keep it out of inner loops.
- One coprocessor: unpackers, the matrix unit (FPU), the vector unit
  (SFPU, 32 lanes of 32 bits), packers.
- Registers: SrcA and SrcB feed the FPU (19-bit values, so FP32 inputs
  become TF32); Dst is the FPU's destination and the SFPU's source and
  destination; only Dst is visible in the compute API (tile indices 0..N−1).
- The SFPU has eight general vector registers (`LReg[0]`–`LReg[7]`) plus
  read-only constants (tt-isa-documentation `TensixCoprocessor/LReg.md`). A
  fused SFPU function with many live temporaries spills or fails to
  compile; plan the live values per pass.

## Dst capacity (tiles of 32×32, Blackhole and Wormhole)

| `fp32_dest_acc_en` | half sync (default) | full sync (`dst_full_sync_en`) |
|---|---|---|
| false (16-bit) | 8 | 16 |
| true (32-bit) | 4 | 8 |

Half sync double-buffers Dst between math and pack; full sync gives the
whole register to one block. Some op paths ignore the full-sync request;
check `DST_SYNC_MODE` in the compiled `chlkc_descriptors.h`. Full sync
can reduce overlap between math and pack. Time both modes.

## Tiles

- Compute works on 32×32 tiles, stored as four 16×16 faces (row-major
  inside a face, faces in order 0 1 / 2 3). Pad the last two dimensions to
  multiples of 32; pad with zeros for matmuls and sums, and with −inf (or a
  large negative) for max and softmax.
- A tensor in `TILE_LAYOUT` and interleaved DRAM is stored tile by tile,
  round-robin over the banks; page i is tile i in row-major tile order of
  the last two dims, then the outer dims, in bank i mod n_banks. Read
  n_banks from the device: it differs per architecture.

## NoC

- Two NoCs, each a 2D torus, routing in opposite directions; a unicast
  turns at most once. Default: the reader kernel (RISCV_1, NOC 0) and the
  writer kernel (RISCV_0, NOC 1). Two kernels on one core that use the same
  NoC need the dynamic NoC mode.
- A packet is one header flit plus up to 256 data flits; the flit width
  and the DRAM read alignment differ per architecture (architecture page).
- Measure each NoC and direction for your core-to-bank assignment.
  Compare separate and shared NoCs (`performance.md` §2).
- One core alone does not saturate DRAM; many cores with several requests
  in flight do.
- Multicast sends one tile to a group of cores, synchronised with
  semaphores; it is how matmuls reuse operands across cores. The shapes
  allowed differ per architecture.
- **NoC atomics act on L1 only**, never on DRAM, so a DRAM scatter-add
  cannot be done with them. Reduce scattered contributions in L1 or in a
  separate pass.
- **Core coordinates come in three systems:** logical (as in core ranges),
  translated or virtual (what host-side worker maps use), and NoC 0
  physical (what device-profiler logs report). Name the system of every
  core id, and convert (or match cores by rank) before joining per-core
  profiles with per-core work.

## Peak rates (per core per cycle, both architectures)

- Matrix unit: 4096 FLOP at LoFi (an 8×16 by 16×16 product per cycle);
  HiFi2 halves it, HiFi3 one third, HiFi4 one quarter (16/32/48/64 cycles
  per tile at LoFi/HiFi2/HiFi3/HiFi4). With fewer than 8 rows of in0 per
  pass, the rate falls in proportion.
- Eltwise add/sub on the FPU: 128 elements per cycle; mul divides by the
  fidelity passes.
- SFPU: 32 lanes; a transcendental costs tens of instructions per row of
  lanes. A tile is 1024 values = 32 lane-rows. Count passes over Dst per
  tile; chained SFPU ops are often the bound of elementwise kernels.
- Per chip: multiply by the compute cores and the clock of your device.
  Example, Blackhole: 120 cores × 4096 / 4 (HiFi4) × 1.35 GHz ≈ 166 TFLOP/s.

## Adding an architecture

Add a page in `arch/` with a source link for each fact. Keep facts
common to all architectures here.
