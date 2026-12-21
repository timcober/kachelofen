#!/usr/bin/env python3
"""Floors for one kernel call, and the fraction a measured time reaches.

    python3 roofline.py --bytes 67108864 --flops 0 --sfpu-tile-passes 0 \
        --cores 120 --measured-ms 0.21 [--fidelity HiFi4] [--dram-gbs 512]

--bytes            DRAM bytes read + written per call at --dram-gbs (count
                   them from every input and output at the padded tile
                   shapes; do not guess)
--read-bytes,      DRAM bytes read and written per call, priced separately
--write-bytes      at --dram-read-gbs and --dram-write-gbs.
                   The defaults model 75% and 50% of 512 GB/s.
                   Replace them with copy measurements on your device.
--flops            matrix-unit FLOPs per call (2*M*N*K for a matmul)
--sfpu-tile-passes tiles x SFPU passes per tile (count every SFPU op)
--sfpu-cycles      cycles per SFPU pass over one tile (default 64; measure
                   for transcendentals, which cost several times more)
--clock-ghz        AICLK under load (default 1.35, Blackhole; read yours)
--fpu-flop-cycle   FLOP per core per cycle at LoFi (default 4096, Blackhole)

Prints each floor, the bound (the largest), and, with --measured-ms, the
fraction of the bound reached. Above --suspect (default 0.9) it prints a
warning: re-check correctness on fresh inputs and the timing method before
believing the number. Defaults are Blackhole planning values; pass your
device's numbers.
"""
import argparse
import sys

FIDELITY_DIV = {'LoFi': 1, 'HiFi2': 2, 'HiFi3': 3, 'HiFi4': 4}


def floors(a):
    hz = a.clock_ghz * 1e9
    out = {}
    dram = 0.0
    if a.bytes:
        dram += a.bytes / (a.dram_gbs * 1e9)
    if a.read_bytes:
        dram += a.read_bytes / (a.dram_read_gbs * 1e9)
    if a.write_bytes:
        dram += a.write_bytes / (a.dram_write_gbs * 1e9)
    if dram:
        out['dram'] = dram
    if a.flops:
        rate = a.cores * a.fpu_flop_cycle / FIDELITY_DIV[a.fidelity] * hz
        out['matrix'] = a.flops / rate
    if a.sfpu_tile_passes:
        out['sfpu'] = a.sfpu_tile_passes * a.sfpu_cycles / (a.cores * hz)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description='kernel floors')
    p.add_argument('--bytes', type=float, default=0)
    p.add_argument('--flops', type=float, default=0)
    p.add_argument('--sfpu-tile-passes', type=float, default=0)
    p.add_argument('--sfpu-cycles', type=float, default=64)
    p.add_argument('--cores', type=int, required=True)
    p.add_argument('--clock-ghz', type=float, default=1.35)
    p.add_argument('--dram-gbs', type=float, default=512)
    p.add_argument('--read-bytes', type=float, default=0)
    p.add_argument('--write-bytes', type=float, default=0)
    p.add_argument('--dram-read-gbs', type=float, default=384)
    p.add_argument('--dram-write-gbs', type=float, default=256)
    p.add_argument('--fpu-flop-cycle', type=float, default=4096)
    p.add_argument('--fidelity', default='HiFi4', choices=FIDELITY_DIV)
    p.add_argument('--measured-ms', type=float)
    p.add_argument('--suspect', type=float, default=0.9)
    a = p.parse_args(argv)
    f = floors(a)
    if not f:
        print('give at least one of --bytes, --read-bytes, --write-bytes, --flops, '
              '--sfpu-tile-passes')
        return 2
    for k, v in f.items():
        print(f'{k:7} floor {v * 1e3:10.4f} ms')
    bound = max(f, key=f.get)
    print(f'bound   {bound} ({f[bound] * 1e3:.4f} ms)')
    if a.measured_ms:
        frac = f[bound] * 1e3 / a.measured_ms
        print(f'reached {frac:.1%} of the {bound} floor')
        if frac > 1.0:
            print('IMPOSSIBLE: faster than the floor. The byte/FLOP count or the timer is wrong.')
            return 1
        if frac > a.suspect:
            print(f'SUSPECT: above {a.suspect:.0%} of the floor. Re-check correctness on fresh '
                  'inputs and the timing method before reporting.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
