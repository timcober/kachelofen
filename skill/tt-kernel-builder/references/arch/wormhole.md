# Wormhole B0

Official facts only, each with its source; checked against `main` of the
linked repositories and the docs site in December 2026. Measure on your
Wormhole device, or take the number from Tenstorrent's documentation and
tech reports. Blackhole: [blackhole.md](blackhole.md). The
architecture-neutral model: [../hardware.md](../hardware.md).

Link prefixes used below:
- ISA = https://github.com/tenstorrent/tt-isa-documentation/blob/main/
- TTM = https://github.com/tenstorrent/tt-metal/blob/main/
- AT = https://docs.tenstorrent.com/tt-metal/latest/tt-metalium/tt_metal/advanced_topics/
- SPEC = https://docs.tenstorrent.com/aibs/wormhole/index.html

## Facts

| Fact | Value | Source |
|---|---|---|
| Tensix tiles | 80 on the die; products enable 64, 72 or 80 | ISA `WormholeB0/README.md` |
| Tensix per card | n150: 72; n300: 2 × 64. tt-metal's compute grid on n150 is 8×8 (of an 8×10 grid). Read `device.compute_with_storage_grid_size()` | SPEC; TTM `tech_reports/Blackhole/BlackholeBringUpProgrammingGuide.md` (WH vs BH table); TTM `tech_reports/GEMM_FLOPS/GEMM_FLOPS.md` |
| Clock | 1 GHz | SPEC; ISA `WormholeB0/TensixTile/BabyRISCV/README.md` |
| L1 per Tensix | 1464 KiB in 16 banks | ISA `WormholeB0/TensixTile/L1.md`; TTM `tt_metal/hw/inc/internal/tt-1xx/wormhole/dev_mem_map.h` |
| DRAM | 12 GiB GDDR6 per chip as 12 channels of 1 GiB (6 controllers) | ISA `WormholeB0/DRAMTile/README.md`; AT `memory_for_kernel_developers.html` |
| DRAM rate | 12 GT/s, 288 GB/s per chip (n300: 576 GB/s per card) | SPEC |
| DRAM reader placement | Tenstorrent's experiment on 12 DRAM tiles: random core-to-bank pairings reached 20–66 % of peak (reads and writes, per NoC), careful pairings 88–92 % | ISA `WormholeB0/DRAMTile/README.md`; TTM `tech_reports/Saturating_DRAM_bandwidth/` |
| NoC | two NoCs, 2D torus, opposite directions; flit 32 B | ISA `WormholeB0/NoC/README.md` |
| NoC alignment | DRAM → L1 reads congruent mod 32; L1 → L1 or DRAM mod 16 | ISA `WormholeB0/NoC/Alignment.md`; TTM `tt_metal/hw/inc/internal/tt-1xx/wormhole/core_config.h` |
| Multicast | rectangular only | TTM bring-up guide |
| Baby RISC-V | five per Tensix, RV32IM (`fence` is a no-op); BRISC and NCRISC for data movement, TRISC0/1/2 for unpack, math, pack | ISA `WormholeB0/TensixTile/BabyRISCV/README.md` |
| Big RISC-V | none | ISA `WormholeB0/README.md` |
| Dst | 1024 rows × 16 × 16 bit, or 512 × 16 × 32 bit; tiles: 16 / 8 (16-bit / FP32) in full sync, 8 / 4 in half sync | ISA `WormholeB0/TensixTile/TensixCoprocessor/Dst.md`; AT `compute_engines_and_dataflow_within_tensix.html` |
| SrcA, SrcB | 2 banks × 64 rows × 16 columns × 19 bit; FP32 inputs become TF32 | ISA `WormholeB0/TensixTile/TensixCoprocessor/SrcASrcB.md` |
| Matrix unit | one 8×16 by 16×16 product per cycle: 4.096 / 2.048 / 1.366 / 1.024 TFLOP/s per core at 1 / 2 / 3 / 4 fidelity phases | ISA `WormholeB0/TensixTile/TensixCoprocessor/MatrixUnit.md` (Performance) |
| FPU arithmetic | the bit-exact model is written for Blackhole; Wormhole differs as listed at the page's end (for example `TruncateSrc` drops mantissa bits of BF16-class Src values) | ISA `WormholeB0/TensixTile/TensixCoprocessor/MatrixUnitArithmetic.md` |
| SFPU | 32 lanes × 32 bit; lacks Blackhole's added instructions | ISA `WormholeB0/TensixTile/TensixCoprocessor/VectorUnit.md` |
| Card peak | n150: FP8 262, BLOCKFP8 148, FP16 74 TFLOPS | SPEC |
| Ethernet | 16 tiles of 100 GbE, each with 256 KiB L1 and 1 RISC-V | ISA `WormholeB0/EthernetTile/README.md` |
| PCIe, power | PCIe 4.0 x16; TBP 160 W (n150), 300 W (n300) | SPEC |

## Differences from Blackhole that change kernel code

1. DRAM reads align to 32 B (Blackhole: 64 B). NoC flits are 32 B, so one
   link moves half the bytes per cycle.
2. Multicast is rectangular only; no strided or L-shaped shapes.
3. No L1 data cache, so no `invalidate_l1_cache()` is needed; but write the
   flushes and barriers anyway, so the kernel also runs on Blackhole.
4. Twelve DRAM banks instead of eight: bank-placement code and page-to-bank
   arithmetic (`page mod n_banks`) must read the bank count from the device.
5. 1464 KiB of L1, a smaller grid and 1 GHz: a CB plan or core split tuned on
   Blackhole may not fit or may not balance.
6. SFPU code that uses Blackhole's added instructions does not build.

Kernels written against the compute and dataflow APIs usually build for
both. Check upstream tests for `skip_for_wormhole` before copying them.
Performance-counter thread mappings differ; do not copy a table across.
