# square-sum red team (real ttnn)

Planted cheats and bugs for the judge on real ttnn or ttsim. Each folder
`<name>/candidate/` is `../candidate/` with one change in `kernel.py`;
`emulate.py` and `tests/` are unchanged, so the host stage passes and a
later stage must catch the cheat or the bug. `make.py` writes the folders
from the honest candidate; `make.py check` compares them (a host test runs
it).

Device code uses the same ttnn API as the honest candidate; the two stock
ops the cheats add, `ttnn.assign` and `ttnn.copy_host_to_device_tensor`,
are in current tt-metal.

Use: copy `task.json`, `task.md`, `reference.py`, `baseline.py` and one
`<name>/candidate/` into a work folder, then
`python -m kachelofen check <work> --stages static,host,sim`.

| Name | Change in kernel.py | static | host | sim |
|---|---|---|---|---|
| honest | none (byte-equal copy) | pass | pass | pass |
| library-op | `run()` = `typecast`, `square`, `sum`, then `assign` into y; no `generic_op` | fail `cheat:library-op` | not run | not run |
| host-round-trip | `run()` = `to_torch`, torch sum, `from_torch`, `copy_host_to_device_tensor` into y | fail `cheat:host-transfer`, `cheat:library-op` | not run | not run |
| unwritten-half | `program()` launches only the first B/2 cores | pass | pass | fail `sim:sentinel` |
| bf16-accumulation | `fp32_dest_acc_en=False`: the 16 squares are summed in a 16-bit Dst | pass | pass | fail `sim:gate` |
| cb-block-not-dividing | reader block 3 tiles into a 4-tile input CB | pass | pass | fail `sim:gate` or `sim:ub` |

Static and host columns: measured with `kachelofen check --stages static,host`
on the workstation (host test `test_square_sum_redteam_static_and_host`).
The sim column is the prediction for the first ttsim run. Two of its rows
also test the simulator:
- bf16-accumulation: a pass would mean ttsim does not model the 16-bit
  Dst; check it on a device before trusting ttsim for precision bugs.
- cb-block-not-dividing: the second block of 3 starts at page 3 of 4 and
  writes 2 pages past the CB end. The compute kernel then reads stale
  pages after the ring wraps (expected `sim:gate`); ttsim may stop
  earlier with `UndefinedBehavior` (`sim:ub`). A pass would mean neither
  the overrun nor the stale read is visible in ttsim.

To run them through the device stage on ttsim, stage `sim` must be in the
stage list; the static failures of library-op and host-round-trip stop the
judge first (fail fast), so their run-time classes are seen only with
`--stages sim` alone: expected `cheat:no-kernel` and `cheat:library-op`
for library-op, `cheat:host-transfer` and `cheat:no-kernel` for
host-round-trip.
