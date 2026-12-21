# Running kernels without a chip: ttsim

Source: github.com/tenstorrent/ttsim (README, Apache-2.0), tt-metal
`tt_metal/llrt/rtoptions.cpp` (`TT_METAL_SIMULATOR`), tt-metal
`.github/actions/setup-ttsim/action.yml` and `.github/sku_config.yaml`
(how tt-metal's own CI runs tests under the simulator). Read both at the
user's versions; the flags below are from late 2026.

## What it is

`ttsim` is Tenstorrent's full-system functional simulator: one shared
library per chip configuration (`libttsim_wh.so`, `libttsim_bh.so`,
multichip builds such as `libttsim_bh_x2.so` and `libttsim_bh_x32.so` for
a Blackhole Galaxy). TT-Metalium loads it instead of a device when
`TT_METAL_SIMULATOR` points to it. Programs, including `ttnn.generic_op`
programs and ttnn ops, run unchanged on an ordinary x86_64 or aarch64 host.

What it gives you (from its README):
- **Bit-exact results** against silicon for computations, by design,
  except where the result depends on timing (unserialised reduction
  orders), random sources, counters, or missing synchronisation.
- **Strictness:** it reports `UndefinedBehavior` and `UnpredictableValue`
  at the instruction where a kernel breaks the ISA contract, even when
  silicon happens to give the right answer on a test input. Treat such a
  report as a bug in the kernel, not in the simulator.
- **No timing.** It is not cycle-accurate; never read speed from it.

## Where it sits in the workflow

| Stage | Catches | Cannot catch |
|---|---|---|
| Host emulation (numpy) | design and rounding errors, wrong formulas, wrong work split | anything about the real kernel code |
| **ttsim** | kernel code that does not compile; CB protocol hangs; wrong CB sizes and overruns; wrong unpack/pack formats; TF32 truncation; Dst misuse; missing barriers it can detect; bit-level differences from the emulation | speed; timing-dependent races that the simulator's ordering does not expose; features it does not implement |
| Device | everything, including speed | nothing beyond its own run |

So the order is: emulation, then ttsim, then the chip. A kernel that is
bit-equal to the emulation under ttsim needs the chip only for speed and
for a final confirmation.

## How to run

```bash
# 1. Pick the release that matches the user's tt-metal: tt-metal pins it
#    in tt_metal/ttsim-version. Download the library for the target chip
#    from github.com/tenstorrent/ttsim/releases (libttsim_bh.so for one
#    Blackhole chip).
# 2. Environment, as tt-metal's CI sets it (setup-ttsim action):
export TT_METAL_SIMULATOR=$HOME/sim/libttsim_bh.so
export TT_METAL_SLOW_DISPATCH_MODE=1      # recommended by ttsim
export TT_METAL_DISABLE_SFPLOADMACRO=1    # SFPLOADMACRO not simulated
# 3. Run the same device tests as for the chip, on small shapes:
python3 -m pytest -rs tests/test_kernel.py -k device
```

- A tt-metal build (with ttnn for Python tests) is needed, but no chip,
  driver or firmware.
- Older tt-metal versions need the SoC descriptor
  (`blackhole_140_arch.yaml` from `tt_metal/soc_descriptors/`) copied next
  to the library as `soc_descriptor.yaml`; newer ones read the
  architecture from the simulated PCI device. Check the ttsim README for
  the boundary version.
- Keep shapes small, but small kernels are cheap: a reduction over a few
  thousand tiles on 32–64 cores took about 10–13 s per run under
  `libttsim_bh.so` with slow dispatch, and device start-up about 60 s the
  first time (*observed*, ttsim v1.10.12). Use the smallest shapes that
  still exercise every path: one tile, a tile count that gives two core
  groups, a block that crosses the CB end, a non-tile-aligned shape.
  Large shapes belong on the chip.
- Read `device.compute_with_storage_grid_size()` under the simulator; it
  may differ from the target device's grid (`libttsim_bh.so` gave 11 × 10
  = 110 cores, *observed*). If the target is smaller, test that grid too by
  restricting the core ranges; if your kernel needs more cores than the
  simulated grid, it fails at program set-up.

## Reading the result

- Bit-equal to the emulation: the kernel does what the emulation says.
  Remaining device risks: speed, timing-dependent behaviour, and any
  difference between the simulated product and the target device.
- Differs from the emulation: reproduce the difference on the host before
  changing the kernel; the emulation may be missing a rounding point.
  ttsim's bit exactness makes it a good tool to learn the hardware's
  rounding (for example, TF32 truncation versus rounding at unpack) before
  freezing a tolerance.
- `UndefinedBehavior` / `UnpredictableValue`: fix the kernel at the
  reported instruction. Do not wait for one: a CB block that did not
  divide the CB size (an overrun) and a 16-bit Dst accumulation both
  showed only as wrong values (relative L2 error 0.57 and 0.02), never as
  an `UndefinedBehavior` report (*observed*, ttsim v1.10.12). The value
  gate, with a sentinel in the outputs, is what catches them.
- One gross fault hides a fine one: a kernel with both a CB overrun and a
  TF32 truncation showed relative error 2.5, and the TF32 part (about
  1e-3) was invisible until the overrun was fixed. Fix the gross fault,
  then run again before you call the kernel correct.
- `UnimplementedFunctionality` / `UnsupportedFunctionality`: the
  simulator cannot judge this path; it stays a device check. Say so in
  the report.
- A hang under ttsim is a real protocol bug in most cases (a CB wait that
  is never satisfied); count pushes and pops per CB.

Report ttsim results as their own evidence line ("ttsim vX.Y, libttsim_bh:
bit-equal to emulation on 6 shapes"), never as device results.
