# The program model: from kernels to `ttnn.generic_op`

Sources: tt-metal
`METALIUM_GUIDE.md`; the matmul labs
(`docs/source/tt-metalium/tt_metal/labs/matmul/`); the Python bindings in
`ttnn/cpp/ttnn-nanobind/program_descriptors.cpp`;
`ttnn/cpp/ttnn/operations/generic/`; the upstream test
`tests/ttnn/unit_tests/operations/debug/test_generic_op.py`. Names below
were checked against tt-metal source of late 2026. At another pin, grep
the nanobind file for each name before use.

## Contents
1. A program is three kernels per core
2. Circular buffers
3. The compute kernel's Dst handshake
4. Compile-time and runtime args
5. The Python descriptors
6. What the program cache keys on
7. Work split over cores
8. A minimal complete example (square-sum)
9. Reading an existing op

## 1. A program is three kernels per core

- **Reader** (data movement, default RISCV_1 on NOC 0): reads pages from
  DRAM or other cores into circular buffers.
- **Compute** (one source, compiled three times for unpack, math and pack):
  takes tiles from input CBs, computes in Dst, packs to output CBs.
- **Writer** (data movement, default RISCV_0 on NOC 1): drains output CBs
  to DRAM.

The three run concurrently and synchronise only through CBs (and
semaphores, for cross-core work). There is no thread id: the host decides
per core what to do through runtime args.

## 2. Circular buffers

- A CB is a FIFO of pages in L1, named by an index (`tt::CBIndex::c_0`
  …; 32 or 64 indices depending on the version). Convention: inputs from c_0, outputs from c_16, intermediates after.
- Producer: `cb_reserve_back(cb, n)` → write → `cb_push_back(cb, n)`.
  Consumer: `cb_wait_front(cb, n)` → read → `cb_pop_front(cb, n)`.
- Depth 2 × block lets the reader fill one block while compute uses the
  other.
- **Every push and pop size must divide the CB's capacity in pages.** The
  low-level unpack and pack address a block without wrapping at the CB
  end; a block of 3 in a CB of 4 overruns silently. Size CBs as
  lcm(reader block, compute block, writer block) × depth.
- A tile's size depends on the CB's format: `get_tile_size(cb)` in the
  kernel. BF16 2048 B, FP32 4096 B.
- Budget L1: Σ CB sizes per core, plus any L1 tensors, must fit the free
  L1 above the allocator base. Read it on the device (`hardware.md`
  §Tensix core; about 1427 KiB per Blackhole core by the late-2026 memory
  map). Budget before designing a fused backward: FP32 partials of about
  1 MiB per core plus the streamed operands do not fit. Estimate a design
  without running it by graph capture in `NO_DISPATCH` mode
  (`measurement.md` §8).

## 3. The compute kernel's Dst handshake

```
tile_regs_acquire();          // math owns Dst
  ... unpack + math into Dst tiles 0..k-1 (copy_tile, add_tiles, matmul_tiles, sfpu ops)
tile_regs_commit();           // hand Dst to pack
tile_regs_wait();             // pack waits for it
  ... pack_tile(i, out_cb) for each result tile
tile_regs_release();          // give Dst back
```

Commit and release are required even when nothing is packed. Call each
op's `*_init` before its first use and again after another op changed the
unpacker or math configuration; when CB formats differ between steps,
reconfigure (`reconfig_data_format_srca`, `pack_reconfig_data_format`).
Start every compute kernel with `compute_kernel_hw_startup(in_cb, out_cb)`
(or the op-specific init that calls it).

Include paths differ between tt-metal versions (for example
`api/compute/...` and `api/dataflow/dataflow_api.h` in late 2026,
`compute_kernel_api/...` and `dataflow_api.h` earlier). The entry point is
`void kernel_main()` in current versions; older compute kernels use
`namespace NAMESPACE { void MAIN { ... } }`. Copy the form from an
upstream kernel at the user's pin.

## 4. Compile-time and runtime args

- **Compile-time args** (`get_compile_time_arg_val(i)`, `constexpr`): baked
  into the binary. Use them for block sizes, CB indices, loop bounds that
  enable unrolling, and the `TensorAccessorArgs` of each tensor. Every new
  value compiles a new kernel and a new program-cache entry.
- **Runtime args** (`get_arg_val<uint32_t>(i)`): set per core. Use them for
  buffer addresses, each core's tile range, and scalars that change per
  call (pass FP32 as its uint32 bit pattern). Anything that differs
  between cores must be a runtime arg.
- **Common runtime args**: one list shared by all cores of a kernel. Put
  values that are identical on all cores (buffer addresses, scalars)
  there to reduce per-core setup.
- A compile-time constant shared by reader, compute and writer is
  applied in each kernel that reads it; find every use before folding a
  factor into it.
- Tensor addresses: `tensor.buffer_address()`; build the accessor in the
  kernel with `TensorAccessorArgs<offset>()` and
  `TensorAccessor(args, addr)`; on the host append
  `ttnn.TensorAccessorArgs(tensor).get_compile_time_args()` to the
  compile-time args at that offset. Chain accessors with
  `next_compile_time_args_offset()`.

## 5. The Python descriptors

```python
cb = ttnn.CBDescriptor(
    total_size=page * pages, core_ranges=cores,
    format_descriptors=[ttnn.CBFormatDescriptor(
        buffer_index=0, data_format=ttnn.bfloat16, page_size=page)])

rt = ttnn.RuntimeArgs()          # rt[x][y] = [uint32, ...] per core
rt[x][y] = [addr, n_tiles, start_tile]

reader = ttnn.KernelDescriptor(
    kernel_source=READER_SRC,                       # a string
    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,  # or FILE_PATH
    core_ranges=cores, compile_time_args=[...], runtime_args=rt,
    config=ttnn.ReaderConfigDescriptor())           # WriterConfigDescriptor()
                                                    # ComputeConfigDescriptor(...)
compute_cfg = ttnn.ComputeConfigDescriptor(
    math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
    fp32_dest_acc_en=True, dst_full_sync_en=False)
compute_cfg.unpack_to_dest_mode = (
    [ttnn.UnpackToDestMode.UnpackToDestFp32] * NUM_CB_INDICES)

program = ttnn.ProgramDescriptor(kernels=[reader, writer, compute],
                                 semaphores=[], cbs=[cb_in, cb_out])
out = ttnn.generic_op([in0, in1, ..., out], program)   # output last
```

- `generic_op` takes the tensors (inputs and the pre-allocated output; the
  last one is returned) and the descriptor. Allocate the output with
  `ttnn.allocate_tensor_on_device(...)`, or pass an existing tensor for an
  in-place update.
- `KernelDescriptor` also takes `defines=[(name, value), ...]` and
  `named_compile_time_args`.
- `unpack_to_dest_mode` wants one entry per CB index (64 entries in
  upstream tests of late 2026; the count is the version's number of CB
  indices). Some helper types are not exported at every version, so a
  plain list is the portable form.
- For custom NoC assignment use `ttnn.DataMovementConfigDescriptor(processor=...,
  noc=..., noc_mode=...)`. Two data-movement kernels on one NoC need
  `ttnn.NOC_MODE.DM_DYNAMIC_NOC` on both. Choose the NoC per
  direction by measured bandwidth.
- **Meshes.** Give `generic_op` one mesh program descriptor over the
  device range. Measure host enqueue time as the mesh grows.
  Where possible, reuse the `MeshProgramDescriptor`,
  set `custom_program_hash` so the hash is not recomputed per call, and
  batch work into fewer calls.

## 6. What the program cache keys on

`generic_op` hashes, per kernel: the source, source type, core ranges,
compile-time args, named compile-time args, defines, config, and the
**number** of runtime args, not their values; per CB: size, core ranges
and formats (`generic_op_device_operation.cpp`,
`compute_program_descriptor_hash`). A descriptor can also set
`custom_program_hash`.

Consequences:
- One compiled program serves every call whose runtime-arg values differ
  (new addresses, new tile counts, new scalars). Keep variable things in
  runtime args.
- A runtime-arg list whose length differs per call is a new program.
- An environment variable read by your Python code that changes the
  kernel source is in the hash; one read inside a C++ program factory is
  not.
- For an existing TT-NN or ttml op, read its `compute_program_hash`:
  anything passed as a compile-time arg but not hashed (an input's buffer
  type through `TensorAccessorArgs`, for example) makes a later call with
  a different value reuse a stale program and return wrong values
  without an error (`pitfalls.md` 14).
- Optional tensors such as a preallocated output are part of an op's
  cache key; warm up with the exact arguments you will trace.
- Reuse the descriptor when the program is unchanged. Measure the
  cost of allocating scratch and partial buffers on each call.
  Reuse them only when their lifetimes permit.

## 7. Work split over cores

- `ttnn.split_work_to_cores(core_grid, units)` returns
  `(n_cores, all_cores, group_1, group_2, units_per_core_1, units_per_core_2)`.
  Group 2 gets one unit fewer. Either support both groups (per-core count
  as a runtime arg, not a compile-time arg) or assert group 2 is empty.
- Contiguous runs per core (core i gets tiles [s_i, s_i + n_i)) are simple
  and good for DRAM streams. Strided splits (bank-affine) can help one-way
  streams and hurt mixed read/write streams; measure.
- Balance by work, not by count, when work per unit differs (masked rows,
  causal attention). For a structured attention mask, count visited
  tiles per row on the host and give each core a row list in its runtime
  args. Check the slowest core in a per-core profile.
- **Work-unit quantisation.** When units are just above the core count
  (128 tile-rows on 120 cores), a few cores take two units and the op
  runs at about half the device's rate. Split units finer (a row over
  several cores with a partner exchange) or choose a grid that divides
  them. `scripts/split_check.py` prints the utilisation of a split.
- **Prime tile counts.** Prime dimensions limit blocking. Test padding
  to a composite tile count. `split_check.py` flags such dimensions.
- Cores without work: leave them out of the core ranges.
- **Leave cores for overlap.** CCL workers run on Tensix cores, so a
  compute op that takes the whole grid blocks a collective that should
  overlap with it. Reserve cores (sub-devices) for the collective, and
  give kernels that assume the full grid a grid override.
- **Budget collective intermediates.** Check the padded dimensions of
  reduce-scatter scratch space for the selected topology and version.

## 8. A minimal complete example

`assets/generic_op_template.py` holds a complete program: the sum of
squares of a BF16 tensor, one FP32 partial tile per core, reader/compute/
writer as strings, an emulation and a device check. It is the smallest
useful pattern to copy from: contiguous tile runs per core, FP32 Dst
accumulation, runtime-arg scalars.

## 9. Reading an existing op

Order for a TT-NN or ttml op directory:
1. the op entry (`<op>.cpp/.hpp`): arguments;
2. `device/*_device_operation.cpp`: validation, output specs, hash;
3. `device/*_program_factory.cpp`: work split, CB sizes, compile-time and
   runtime args, defines, environment switches;
4. `device/kernels/dataflow/*reader*`, `*writer*`, then
   `device/kernels/compute/*`: the CB protocol and Dst use;
5. the op's tests.

Copying an existing op's kernels into a `generic_op` program (by
`FILE_PATH` or as strings) and then changing them is often the fastest
start for a fused variant.
