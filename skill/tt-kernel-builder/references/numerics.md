# Numerics: where the hardware rounds

The emulation must round where the kernel rounds. This page lists the
rounding points of a Tensix core. Sources: tt-metal
`docs/source/tt-metalium/tt_metal/advanced_topics/compute_engines_and_dataflow_within_tensix.rst`,
`.../advanced_topics/fp32_accuracy.rst`, `tech_reports/data_formats/data_formats.md`,
`tech_reports/matrix_engine/matrix_engine.md`, and the ISA documentation
(github.com/tenstorrent/tt-isa-documentation, in particular
`WormholeB0/TensixTile/TensixCoprocessor/MatrixUnitArithmetic.md`, shared
with Blackhole). Check rounding at your pin with a small test.

## Contents
1. Formats
2. The data path and its rounding points
3. Accumulation rules
4. Precision mistakes that look like success
5. Emulation helpers

## 1. Formats

- **BF16:** 8 exponent bits, 7 stored mantissa bits. A BF16 tile is 2048
  bytes. Integers are exact only up to 256; above that the spacing is 2,
  then 4. Build position indices, angle tables (rotary embeddings) and
  any position × frequency product in FP32 to preserve integer positions.
- **Offsets.** BF16 resolution follows the magnitude: logits whose
  log-sum-exp sits near −271 have a spacing of 2 and added up to 0.07 nats
  of loss error. Subtract a large common offset before you store in BF16.
- **Values near 1.** 1 − α rounds to exactly 1 in BF16 for small α, and
  its log becomes −inf. Compute schedule constants and their logs in FP32
  (on the host if they do not change).
- **FP32:** a tile is 4096 bytes.
- **Block floats** (BFP8 = `bfloat8_b`, BFP4): 16 values share one
  exponent; values far below the block's largest lose precision. Do not
  use them for accumulators or for tensors with large dynamic range per 16
  values. With BFP8 operands, HiFi2 already covers every mantissa bit, so
  a higher fidelity buys nothing for BFP8 inputs.
- Host conversion to BF16 rounds to nearest even.
- **No stochastic rounding.** The ISA's matrix-unit model assumes the
  FPU's stochastic-rounding bit is clear and lists it as unsupported; do
  not design for it.

## 2. The data path and its rounding points

1. **Unpack (CB → SrcA/SrcB or Dst).** SrcA and SrcB hold 19-bit values,
   so an FP32 CB unpacked to SrcA/SrcB becomes **TF32** (10 mantissa
   bits). To keep FP32, unpack straight to Dst (`UnpackToDestFp32` for
   that CB in the compute config's `unpack_to_dest_mode`). This is easy to
   miss: an FP32 accumulator read back through SrcA silently loses 13 bits
   per round trip. Two common hidden cases:
   - a sum computed as a matmul against a ones tile reads its FP32
     operand through SrcA and can bias the sum toward zero.
   - a matmul program factory with packer L1 accumulation can reload the
     FP32 partials through SrcA before the last K block, which truncates
     them to TF32. Read
     the factory's reload path at your pin.
2. **Matrix unit (FPU): matmul, eltwise mul, reduce sum.**
   - *Fidelity phases.* LoFi uses the hidden bit plus the top 4 mantissa
     bits of SrcA and the top 6 of SrcB. Each fidelity is a list of
     phases over (SrcA, SrcB) mantissa slices: HiFi2 runs phases 0–1,
     HiFi3 0–2, HiFi4 0–3. HiFi3 drops only the product of SrcA's three
     lowest mantissa bits with SrcB's lowest bit. Lower fidelities
     **truncate**, which can bias the result toward zero. Even HiFi4
     can differ from a full FP32 product.
   - *Inside a multiply-accumulate* (ISA `MatrixUnitArithmetic.md`): each
     lane sums eight products in fixed point, aligned to the largest
     exponent of the group, keeping 10 fractional bits, rounded to
     nearest with ties away from zero. Lane sums and the Dst value are
     then aligned to a common exponent and rounded to 10 fractional bits
     (16-bit Dst) or 23 (FP32 accumulation). There are no denormals: a
     Src value with exponent 0 is zero. Compare emulated results
     with the actual device output before setting tolerances.
   - *Add and subtract* do not use fidelity, but they are not exact FP32
     operations either: both operands are aligned to the larger exponent
     and keep 10 mantissa bits. Test tie cases in each broadcast mode.
   - *Fidelity per op.* Gate changes on more than one input state.
     Check the full gradient chain for accumulated bias.
3. **Dst accumulation.** 16-bit Dst by default (BF16 accumulation of
   partial sums), 32-bit with `fp32_dest_acc_en`. The flag only allocates
   32-bit storage; the FPU's inputs are still TF32 at best. Under FP32
   Dst, every SFPU load and store must use the FP32 load/store mode, and
   each CB of a different dtype needs its own unpacker reconfiguration.
4. **SFPU (vector unit).** Works on Dst values in FP32; transcendental
   functions are approximations, not IEEE-correct, and `math_approx_mode`
   selects faster, coarser ones. Model them with the documented algorithm
   or measure their error table on the device over all BF16 inputs.
   - Check every approximate function at the exact points your algorithm
     relies on. For online softmax, test exp(0) = 1. Check both row
     sums and backward gradients across the actual input range.
   - Test reciprocals against IEEE results before and after rounding.
   - Comparisons involving NaN are undefined on the SFPU. Compute the
     formula unconditionally and apply range branches afterwards; this
     also keeps registers free.
   - Choose formula forms without cancellation and test them over all
     finite BF16 inputs. For GELU derivatives, examine the negative
     tail where adding one to tanh can cancel significant digits.
5. **Pack (Dst → CB).** Converts to the CB's format. BF16 packing rounds.
   Check tie cases with the approximation flag both on and off.
   An FP32 add before packing can differ from a separate BF16 add.
   Check the rounding mode of each pack in your kernel with a tie case,
   and gate the mean bias of every BF16 add chain.
   **To keep the stock bits in a fused matmul-and-add, keep the stock
   order.** Sum the product in FP32 over K in the stock blocks (for a
   matmul with `in0_block_w` 4: blocks of 4 tiles, ascending), pack it
   to BF16, and only then add the BF16 operand and pack again, with the
   add's own rounding. Read block width, fidelity and accumulation
   mode from the stock program at the actual shape.
6. **Packer L1 accumulation** (`packer_l1_acc`): the packer adds into the
   CB's existing value in the CB's format; a BF16 CB then accumulates in
   BF16.
7. **Scalars.** A scalar passed to a BF16 op may be rounded to BF16 before
   use. Pass FP32 scalars as
   uint32 bit patterns in runtime args and bit-cast them in the kernel.
8. **Kernel-side FP32 → BF16 helpers.** A conversion written as a 16-bit
   shift truncates.
   Round explicitly, and test output invariants such as row sums.

## 3. Accumulation rules

- Accumulate many contributions in FP32 (Dst with `fp32_dest_acc_en`, FP32
  CBs unpacked to Dst). Include repeated IDs in embedding tests.
- Accumulate gradients across microbatches in FP32 where possible.
- Keep slowly updated state in FP32: an EMA with decay 0.9999 stops
  moving in BF16, because each step is below half an ulp.
- Save statistics used by the backward pass in FP32. Test row sums
  and normalization gradients on adversarial inputs.
- Freeze `in0_block_w` for bit comparisons. Changing K blocks can
  change the summation order even at the same fidelity.
- Test reductions on mixed magnitudes and cancellation cases.
  Check the precision of every intermediate, including unpack.
- Compare ring and line collectives with a float64 reference. Different
  summation orders can require a tolerance.

## 4. Precision mistakes that look like success

- A reference that is itself rounded (a BF16 PyTorch run) hides the bias
  of the kernel. Use float64 for the reference.
- A lower RMS error with a new bias: always gate the mean signed error.
- Golden models shipped with the low-level libraries may not match the
  chip bit for bit. Build the
  emulation from the hardware description and confirm it on one device
  case before freezing a tolerance on it.
- Ill-conditioned outputs (small norms of large cancelling terms) exceed
  any fixed relative tolerance from rounding alone. Gate them against
  float64 relative to the existing path's error.
- **A more exact op can make the whole step less exact**, when its old
  error cancelled a neighbour's.
  Emulate the whole chain, not only the changed op, and judge at step
  level against a float64 step.
- **Sampling.** Gumbel noise drawn from FP32 uniforms cuts the tail and
  acts like a lower temperature. Keep uniforms away from 0 and 1, and
  compare token frequencies with a float64 reference (χ² or KL on a small
  vocabulary).

## 5. Emulation helpers

`assets/emulation_template.py` has `bf16_rne`, `bf16_round_away`, `tf32`
(truncation of FP32 to 10 mantissa bits), and a block-structured matmul
that accumulates per K-block in FP32 or BF16. Extend it rather than
rewriting it. Compute every transcendental in the emulation in float64
and round explicitly: a library float32 reciprocal square root was 2 ulps
off on a different host CPU and failed a bit-exact self-check that passed
on the development host.
