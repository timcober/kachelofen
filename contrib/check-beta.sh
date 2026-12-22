#!/usr/bin/env bash
# From an activated editable install of the trusted source on Linux.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd -P)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
python - "$root" <<'PY'
import sys
from pathlib import Path
import kachelofen

if Path(kachelofen.__file__).resolve().parents[1] != Path(sys.argv[1]):
    raise SystemExit('Activate the editable install of this source tree.')
PY
kachelofen --version
kachelofen doctor --json > doctor.json
kachelofen demo
python -m kachelofen.faults "$root/examples/host-faults" > result.json
python - "$root/examples/host-faults/results.json" <<'PY'
import json
import sys
from pathlib import Path

expected, actual = [json.loads(Path(p).read_text()) for p in (sys.argv[1], 'result.json')]
print('Python', actual['python'], 'NumPy', actual['numpy'])
for key in ('control', 'trials', 'files', 'seeds', 'task', 'kachelofen'):
    if expected[key] != actual[key]:
        raise SystemExit(f'host evaluation differs in {key}')
print('Host control and all five fault records match.')
PY
bash "$root/contrib/prepare-eval.sh" square-eltwise "$tmp/export"
if [[ -f export/SOURCE.sha256 ]]; then
  (cd export && sha256sum --quiet -c SOURCE.sha256)
fi
kachelofen check export/tasks/square-eltwise --stages static,host,descriptor \
  --out check.json
kachelofen evidence check.json > report.md
grep -q 'Descriptor: pass' report.md
grep -q 'Kernel execution: unverified' report.md
