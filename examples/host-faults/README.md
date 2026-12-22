# Which emulator mistakes did the judge catch?

The clean emulator passed. Each of five single edits triggered exactly
the expected set of failure classes. The fixture uses two seeds, two
outputs and one synthetic padding column. The candidate's test only
checks output names and shapes. All five edits preserve those properties.

| Single edit | Word check | Absolute error above 0.01 |
|---|---|---|
| Round down to multiples of 1/64 | Failed | No |
| Clear one 32×32 tile | Failed | Yes |
| Exchange the two outputs | Failed | Yes |
| Duplicate every other input row | Failed | Yes |
| Write negative zero in the padding | Failed | No |

Inputs are positive multiples of 1/128. Rounding down changes a value by
at most 1/128, within the numerical tolerance. The padding edit changes
only a sign bit. These are deliberately selected examples. Five detections
give no estimate of the probability of detecting other mistakes.

## Repeat the evaluation

On a Linux workstation, start in the extracted source tree. Use Python
3.12.12 for the [recorded result](results.json). Use a fresh environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-beta.txt
python -m pip install --no-build-isolation --no-deps -e .
python -m kachelofen.faults examples/host-faults
bash contrib/check-beta.sh
```

The last command checks the installed CLI, demo, control, fault records,
export and descriptor example. It compares records across Python versions
without requiring identical interpreter and NumPy versions. When exporting
from Git, the export script reads HEAD. Use a clean checkout or an extracted
source archive. A C++17 compiler is required for the separate
[two-output replay](../two-output).

The host check passed locally in four Linux environments. The editable
install used cached packages and uv. Python 3.11 was a release candidate.

| Python | NumPy |
|---|---|
| 3.10.19 | 2.2.6 |
| 3.11.0rc1 | 2.4.6 |
| 3.12.12 | 2.5.5 |
| 3.13.5 | 2.5.5 |

## Declare the checks

See [task.json](task.json). Each output can set `host_compare`.
Without it the numerical comparison keeps its original behavior.

- Set `bits` to `float32` for FP32 or `bf16-widened` for BF16 values
  represented as floats. The reference must already be finite and exact.
  The judge rejects extra precision. It counts different words, signed-zero
  differences and the first differing index in row-major order.
- Supply a full reference and set `logical_shape` for explicit padding.
  The logical extent starts at index zero in every dimension. The default
  `logical` scope checks that extent. The `padded` scope checks the full
  reference. If only the logical result is available, padded coverage is
  incomplete. Both modes retain the numerical gate for the selected extent.
- Each `host_faults` entry replaces one unique fragment of
  `candidate/emulate.py` in a fresh copy. The clean control must pass
  first. The runner reports an escape if a change passes and a wrong
  reason if its failure classes differ from `expect`. Either outcome,
  a failed control or an invalid edit gives a nonzero exit code.

This evaluation runs trusted Python on the host. It checks no device
readback, C++ kernel correctness, agent performance or hardware speed.
