# Blackhole

The table links to the architecture and programming references. Verify
the active grid, clock and memory limits on your device. See also
[Wormhole](wormhole.md) and the [hardware model](../hardware.md).

Link prefixes used below:
- ISA = https://github.com/tenstorrent/tt-isa-documentation/blob/main/
- TTM = https://github.com/tenstorrent/tt-metal/blob/main/
- AT = https://docs.tenstorrent.com/tt-metal/latest/tt-metalium/tt_metal/advanced_topics/
- SPEC = https://docs.tenstorrent.com/aibs/blackhole/index.html#specifications

## 1. Official facts

| Fact | Value | Source |
|---|---|---|
| Tensix tiles | 140 on the die; products enable fewer (the rest are fused off) | ISA `BlackholeA0/README.md` |
| Tensix per card | 120 on p100a, p150a and p150b by the spec table; the ISA README lists p150 with 140. tt-metal's bring-up guide gives a 14×10 grid with 13×10 for compute; its GEMM report also benchmarks 11×10. Read `device.compute_with_storage_grid_size()` | SPEC; ISA `BlackholeA0/README.md`; TTM `tech_reports/Blackhole/BlackholeBringUpProgrammingGuide.md`; TTM `tech_reports/GEMM_FLOPS/GEMM_FLOPS.md` |
| Clock | up to 1.35 GHz (baby RISC-Vs, FPU and SFPU alike) | SPEC; ISA `BlackholeA0/TensixTile/BabyRISCV/README.md` |
| L1 per Tensix | 1536 KiB (`MEM_L1_SIZE`). The bring-up guide's "1464 KB" repeats the Wormhole value | ISA `BlackholeA0/TensixTile/README.md`; TTM `tt_metal/hw/inc/internal/tt-1xx/blackhole/dev_mem_map.h` |
| L1 data cache | new on Blackhole: 4 × 16 B write-through lines on the RISC-V cores, off by default; `set_l1_data_cache<>()`, `invalidate_l1_cache()` | TTM bring-up guide |
| DRAM | 32 GiB GDDR6 (28 GiB on p100), 8 channels of 4 GiB, each exposed on 3 of 24 DRAM tiles | ISA `BlackholeA0/README.md`; AT `memory_for_kernel_developers.html` |
| DRAM rate | 16 GT/s; 512 GB/s (p150), 448 GB/s (p100a) | SPEC |
| NoC | two NoCs, each a 2D torus, opposite directions; flit 64 B; a packet carries up to 256 data flits (16 KiB) | ISA `BlackholeA0/NoC/README.md` |
| NoC routing | NoC 0 right then down, NoC 1 up then left; a unicast turns at most once | ISA `BlackholeA0/NoC/RoutingPaths.md` |
| NoC alignment | DRAM → L1 reads: source and destination congruent mod 64; L1 → DRAM writes mod 16 | ISA `BlackholeA0/NoC/Alignment.md`; TTM `tt_metal/hw/inc/internal/tt-1xx/blackhole/core_config.h` |
| Multicast | rectangular, strided and L-shaped | TTM bring-up guide |
| NoC atomics | act on L1 only; the write's "L1 accumulate" bit has a hardware bug and must stay false | ISA `BlackholeA0/NoC/MemoryMap.md` |
| Baby RISC-V | five per Tensix (BRISC, NCRISC for data movement; TRISC0/1/2 for unpack, math, pack); RV32IM plus Zicsr, Zaamo, Zba, Zbb, part of F/Zfh | ISA `BlackholeA0/TensixTile/BabyRISCV/README.md` |
| Big RISC-V | 16 SiFive X280 cores in 4 L2CPU tiles | ISA `BlackholeA0/README.md`; SPEC |
| Dst | 1024 rows × 16 × 16 bit, or 512 × 16 × 32 bit; tiles: 16 / 8 (16-bit / FP32) in full sync, 8 / 4 in half sync | ISA `BlackholeA0/TensixTile/TensixCoprocessor/Dst.md`; AT `compute_engines_and_dataflow_within_tensix.html` |
| SrcA, SrcB | 2 banks × 64 rows × 16 columns × 19 bit; FP32 inputs become TF32 | ISA `WormholeB0/TensixTile/TensixCoprocessor/SrcASrcB.md` (covers both) |
| Matrix unit | one 8×16 by 16×16 product per cycle: 5.4 TFLOP/s per core at LoFi, 2.7 at HiFi2, 1.35 at HiFi4 | TTM `tech_reports/GEMM_FLOPS/GEMM_FLOPS.md`; ISA `WormholeB0/TensixTile/TensixCoprocessor/MatrixUnit.md` |
| FPU arithmetic | bit-exact model of rounding and alignment (written for Blackhole; Wormhole differences at its end) | ISA `WormholeB0/TensixTile/TensixCoprocessor/MatrixUnitArithmetic.md` |
| SFPU | 32 lanes × 32 bit; Blackhole adds `SFPARECIP`, `SFPGT`, `SFPLE`, `SFPMUL24` and changes `SFPLOAD`/`SFPSTORE` | ISA `BlackholeA0/TensixTile/TensixCoprocessor/VectorUnit.md` |
| FP8 | unpackers read e4m3, packers write it | ISA `WormholeB0/TensixTile/TensixCoprocessor/Unpackers/FormatConversion.md`, `.../Packers/FormatConversion.md` |
| Card peak | 664 TFLOPS BLOCKFP8 (= 120 cores × 4096 FLOP × 1.35 GHz at one fidelity phase; the same sum at HiFi4 gives 166) | SPEC |
| Ethernet | 14 tiles of 400 GbE, each with 512 KiB L1 and 2 RISC-Vs; the runtime uses the second RISC-V of idle Ethernet cores | ISA `BlackholeA0/EthernetTile/README.md`; TTM bring-up guide |
| PCIe, power | PCIe 5.0 x16; card TBP 300 W | SPEC |

Blackhole-only rules for kernel writers (TTM bring-up guide unless named):
- **Flush the NoC explicitly.** Blackhole's RISC-to-L1 path is faster; kernels
  that got away without `noc_async_writes_flushed()` or a barrier on Wormhole
  hang or give non-deterministic mismatches here.
- **Invalidate the L1 cache when polling** an address another core writes
  (`invalidate_l1_cache()`), if the cache is on.
- **Align DRAM reads to 64 B**, not 32 B. Page sizes that worked on Wormhole
  can break.
- Copy upstream tests with care: check `skip_for_blackhole` markers.
