"""Compile the trusted example on the host. Change only the compute body."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLE = Path(__file__).parents[1] / 'examples' / 'two-output'
FIRST = 'push(16, x + y);'
SECOND = 'push(17, x - y);'


@pytest.mark.skipif(not shutil.which('c++'), reason='requires a C++17 compiler')
@pytest.mark.parametrize('body, diagnostic', [
    ([FIRST, SECOND], ''),
    ([SECOND, FIRST], ''),
    (['push(17, x + y);', 'push(16, x - y);'], 'wrong value in buffer 16'),
    ([FIRST], 'missing buffer 17'),
    ([FIRST, FIRST, SECOND], 'duplicate buffer 16'),
], ids=['control', 'reverse', 'swapped', 'missing', 'duplicate'])
def test_scalar_replay(tmp_path, body, diagnostic):
    shutil.copy(EXAMPLE / 'replay.cpp', tmp_path)
    source = (EXAMPLE / 'compute.hpp').read_text()
    original = FIRST + '\n    ' + SECOND
    assert original in source
    (tmp_path / 'compute.hpp').write_text(source.replace(original, '\n    '.join(body)))
    subprocess.run(['c++', '-std=c++17', 'replay.cpp', '-o', 'replay'], cwd=tmp_path, check=True)
    case = subprocess.check_output([sys.executable, str(EXAMPLE / 'emulate.py')], text=True)
    assert case.strip() == '7 2 9 5'
    p = subprocess.run([str(tmp_path / 'replay')], input=case, capture_output=True, text=True)
    assert p.returncode == int(bool(diagnostic)), p.stderr
    assert p.stderr.strip() == diagnostic
