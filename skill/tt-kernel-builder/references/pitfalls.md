# Pitfalls found on chips

Check each item before the first device run and whenever a result
disagrees with emulation. Many errors return plausible numbers.

## Silent wrong results

1. **CB overrun.** A compute or writer block that does not divide the CB
   capacity writes past its end; no error. Size CBs as lcm of all block
   sizes × depth. A writer batch that crossed the CB end produced millions
   of mismatches while host tests passed (they did not model the ring).
2. **Dst over capacity.** Using more Dst tiles than the mode allows (4 FP32
   tiles in half sync) corrupts results. Some op paths build in half sync
   even when full sync is requested and validation accepts 8 tiles; read
   `DST_SYNC_MODE` and `DST_ACCUM_MODE` in the compiled
   `chlkc_descriptors.h`.
3. **FP32 through SrcA.** An FP32 CB unpacked to SrcA/SrcB is TF32. Set
   unpack-to-dest FP32 for every FP32 CB the kernel copies to Dst. On
   Blackhole the JIT wants an unpack mode entry for every CB index.
   Hidden cases: a sum done as a matmul against a ones tile, and matmul
   factories that reload FP32 partials through SrcA (`numerics.md` §2).
4. **Missing `*_init` after an op switch.** Two ops in one loop need their
   inits when the unpacker or math configuration changes (copy vs
   binary vs SFPU). Symptoms: values from the wrong operand, wrong format.
5. **Format reconfiguration.** Reading CBs of different formats in one
   kernel needs `reconfig_data_format_*` / `pack_reconfig_data_format`;
   without it, data is read in the previous format. Under FP32 Dst the
   SFPU loads and stores also need the FP32 mode.
6. **Garbage in padding.** Tile padding may hold anything. Treat padding
   as part of the output contract: if any later op reduces over the
   stored buffer (a norm over all gradients, a bucketed all-reduce), the
   producer must write zeros (or −inf for max) there. Do not trust a
   packer edge mask to do it. Zero padding explicitly and test it.
7. **Unwritten output tiles.** A core range that misses some tiles leaves
   old memory; it can match by luck. Use a sentinel-filled output.
8. **Repeated random streams.** Per-core seeds must differ (seed + core
   index as a runtime arg). Include the tile index too.
   Check the generator statistics (`test-design.md` §5) and
   regenerate dropout masks from the same seed in backward or store them.
9. **Fidelity switch not reaching every site.** When a program offers a
   fidelity or format option, check that every call site got it; one site
   left at the old value looks like noise.
10. **Shape-keyed configs disengage.** Tuned program configs are often
    looked up by shape; a shape change silently falls back to the default.
    Count which config ran per site. Because the K-block width sets the
    output bits, a fallback also changes numerics (`numerics.md` §3).
11. **Python-side precision loss.** Reading a device tensor through a
    wrapper that defaults to BF16 (some autograd tensor `get_value()`
    calls) turns FP32 into BF16; request full precision.
12. **BF16 scalar.** A scalar multiplied into a BF16 tensor may be rounded
    to BF16 first; the expected value is x × bf16(c).
13. **Undersized scratch or intermediate buffer.** When you allocate a
    scratch or intermediate tensor for an existing op, derive its size
    from the kernel's page indexing, not the docstring. No check refuses
    a small buffer. Include padding and topology in the estimate. Run a
    stock control before and after a new op, and check that inputs are
    unchanged after each call.
14. **Program hash misses a compile-time property.** Anything an op passes
    as a compile-time arg but does not hash makes a second call reuse the
    first call's program. An op that hashed only dtype and shape reused
    its DRAM-compiled reader for L1 inputs (buffer type arrives through
    `TensorAccessorArgs`) and returned wrong values without an error.
    Before an A/B in one process, read the op's `compute_program_hash`;
    test both placements in one process, or run arms in fresh processes.
15. **Posted writes.** A posted NoC write skips the acknowledgement, so a
    later reader may see the old page. Adopt a posted-write variant only
    after a bit-for-bit comparison against the same kernel with
    acknowledged writes.
16. **Kernel-side FP32 → BF16 by shift.** `>> 16` truncates. It biased
    every row of a cross-entropy gradient by +0.0029 (`numerics.md` §2.8).
17. **A shared compile-time constant.** A constant shared by an op's
    reader, compute and writer (for example a loss scaler also used on a
    target lane) is applied in every kernel that reads it. Before folding
    a factor into it, find every use in all three kernels.
18. **Raw DRAM coordinates.** A Tensix write to a non-preferred DRAM
    endpoint corrupts that DRAM core's firmware state until a reset
    (`arch/blackhole.md` §2). Use the tensor accessor.
19. **NoC L1-accumulate bit.** It has a hardware bug; keep it false. NoC
    atomics work on L1 only (`arch/blackhole.md` §1).

## Hangs

20. **CB protocol mismatch.** Producer pushes n, consumer waits for m that
    never arrives (m > n, or totals differ over the loop). Count pushes and
    pops per CB per core on paper; the counts must match exactly,
    including the last partial block.
21. **Core group 2.** A kernel that takes its tile count as a compile-time
    arg breaks when `split_work_to_cores` returns two groups.
22. **Missing NoC barriers or flushes.** Reads used before
    `noc_async_read_barrier()`; on Blackhole, semaphore signals that
    overtake data without a flush; a polled L1 address read through the
    RISC-V data cache without invalidation.
23. **Shared semaphore pools on 2D meshes.** Collectives on different mesh
    axes that share one semaphore pool can consume each other's tokens
    and hang. Give each axis its own pool. (A mechanism read from source,
    not confirmed on a device.)
24. **Dump before you kill.** Wrap every device test in a no-progress
    timeout that dumps host stacks and device state before it kills the
    process (`measurement.md` §5, hang dumps). A hang without a dump cost
    an hour of allocation and left the cause unknown.
25. **Is it the chip?** Before debugging your kernel's hang, run one
    trivial upstream op on the same chip. Check compute and data
    movement independently before attributing the failure.
26. Run a new kernel once under the Watcher before timing it, and use the
    triage tools for hangs; a hung device (including a hung collective)
    usually needs a reset, not just a close and open, before the next run.

## Build and debug traps

27. **Kernel strings compile on first device use.** A typo or an undeclared
    identifier costs a device slot, and in a gate it stops every later
    compile. Check every new identifier against the kernel's compile-time
    arg list and declarations, and compile the kernels with the JIT once
    on a one-tile input (on the simulator or a free device) before the
    real run.
28. **Fix every variant.** An op has several program factories and kernel
    variants (unicast and multicast, 1D and 2D, sharded, forward and
    backward, each core group). When you patch one or add a guard, grep
    all of them: a fix to the unicast constructor left the same assert in
    both multicast variants and cost another run.
29. **Read the factory that runs.** An op may keep a legacy and a current
    path. Confirm which program factory executes at the pin before
    reasoning from its source. When you read Dst sync mode from the JIT
    cache, read only the compute kernels' headers; data-movement kernels
    have their own entries.
30. **Out of memory.** Only the DRAM out-of-memory message is a capacity
    limit. An L1 allocation failure means the CB/L1 plan is wrong; any
    other fatal is a device or op error. Record each message verbatim.

## Measurement traps

31. **First call compiles.** Time only after the program cache is stable.
32. **Not hashed switches.** An environment switch read in a C++ program
    factory is not in the program hash; a second arm in the same process
    reuses the first arm's program. The kernel build opt level was not in
    the JIT kernel hash at some versions either.
33. **Stale bytecode.** Planted-fault runs with a same-size edit can run a
    cached `.pyc`; set `PYTHONDONTWRITEBYTECODE=1`.
34. **Host conditions.** CPU frequency governor and other processes change
    host-bound times by large factors; record them per run.
35. **Prove the variant.** Read `defines_generated.h` in the JIT cache to
    confirm the compiled variant is the one you meant.
36. **Switches that are on when set to 0.** `TT_METAL_WATCHER=0` turns the
    Watcher on (`measurement.md` §5). Unset switches; do not zero them.

## Test traps

37. **A fake passes.** A host stand-in of ttnn or ttml that does not model
    rounding, accumulation (`add_grad` accumulates gradients) and names at
    the pin hides bugs. A fake pass is not device evidence. Run at least
    one host test inside the exact environment of the device run that
    imports the real modules and builds the real descriptor without
    launching it: a Python binding missing at the pin, invisible to
    fakes, ended a device run at its first call.
38. **The test object is not the run object.** A gradient check built from
    a fresh model passed on the host and crashed on a model restored from
    a checkpoint. Test the object path the device run uses.
39. **A test that cannot fail.** Every test needs a planted fault that
    fails it. An integrity check once passed because the scratch memory
    already held the expected value from an earlier run.
40. **Reference with the same rounding.** A BF16 reference agrees with a
    BF16 kernel's bias. Use float64.
41. **A check that does not know the new path.** A run's own guard counted
    the calls of the stock op to prove that a config was in use. With the
    fused kernel in place it counted 80 of 320 and stopped a run whose
    kernel was right and bit-equal. When a kernel replaces an op, grep
    every guard, counter and audit that names the old op, and give each a
    host test with the new path on.
42. **A locked time looks like a good measurement.** At the power limit a
    repeated call can lock to the firmware's 1 ms loop (`measurement.md`
    §1). The spread is small and the value is wrong. Check for times on
    simple fractions of 1 ms before you believe a ratio.
