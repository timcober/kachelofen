"""Host test of the link farm in contrib/apptainer-judge.sh (no apptainer)."""
import re
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / 'contrib' / 'apptainer-judge.sh'


def farm_script():
    return re.search(r"FARM='(.*?)'\n", SCRIPT.read_text(), re.S).group(1)


def test_link_farm_is_writable_where_ttnn_writes_and_links_the_rest(tmp_path):
    m = tmp_path / 'build'
    (m / 'build' / 'profiler' / 'build_wasm' / 'traces').mkdir(parents=True)
    (m / 'build' / 'lib').mkdir()
    (m / 'tt_metal').mkdir()
    (m / '.hidden').write_text('x')
    h = tmp_path / 'home' / 'tt-metal-home'
    h.mkdir(parents=True)
    for _ in range(2):  # a second run rebuilds the farm cleanly
        subprocess.run(['bash', '-c', farm_script(), 'farm', str(h), str(m), 'true'], check=True)
    traces = h / 'build' / 'profiler' / 'build_wasm' / 'traces'
    assert traces.is_dir() and not traces.is_symlink()
    assert (h / 'tt_metal').is_symlink() and (h / 'build' / 'lib').is_symlink()
    assert (h / '.hidden').is_symlink()
    assert not (h / 'build').is_symlink()
    assert not (m / 'build' / 'profiler' / 'build_wasm' / 'traces' / 'f').exists()
    (traces / 'f').write_text('written')  # writable, and not into the build
    assert not (m / 'build' / 'profiler' / 'build_wasm' / 'traces' / 'f').exists()


def test_fresh_jit_cache_per_call_is_removed_and_exit_code_kept(tmp_path):
    import os
    fake = tmp_path / 'bin'
    fake.mkdir()
    log = tmp_path / 'seen.txt'
    (fake / 'apptainer').write_text(
        '#!/usr/bin/env bash\n'
        'for a in "$@"; do case "$a" in TT_METAL_CACHE=*) d=${a#*=};; esac; done\n'
        f'[ -d "$d" ] && echo "$d" >> {log}\n'
        'exit 3\n')
    (fake / 'apptainer').chmod(0o755)
    env = dict(os.environ, PATH=f'{fake}:{os.environ["PATH"]}', HOME=str(tmp_path),
               KACHELOFEN_IMAGE='img.sif', KACHELOFEN_TT_METAL='/nonexistent/tt-metal')
    env.pop('TT_METAL_CACHE', None)
    seen = []
    for _ in range(2):
        p = subprocess.run(['bash', str(SCRIPT), 'check', 'x'], env=env)
        assert p.returncode == 3
    seen = log.read_text().split()
    assert len(seen) == 2 and seen[0] != seen[1], 'one fresh cache per call'
    assert not any(Path(d).exists() for d in seen), 'caches are removed'


def test_jit_cache_is_never_under_the_read_only_ttsim_cache(tmp_path):
    import os
    fake = tmp_path / 'bin'
    fake.mkdir()
    log = tmp_path / 'args.txt'
    (fake / 'apptainer').write_text(f'#!/usr/bin/env bash\necho "$@" > {log}\nexit 0\n')
    (fake / 'apptainer').chmod(0o755)
    cache = tmp_path / '.cache' / 'kachelofen'
    cache.mkdir(parents=True)
    env = dict(os.environ, PATH=f'{fake}:{os.environ["PATH"]}', HOME=str(tmp_path),
               KACHELOFEN_IMAGE='img.sif', KACHELOFEN_TT_METAL='/nonexistent/tt-metal',
               KACHELOFEN_CACHE=str(cache))
    env.pop('TT_METAL_CACHE', None)
    assert subprocess.run(['bash', str(SCRIPT), 'check', 'x'], env=env).returncode == 0
    args = log.read_text()
    jit = re.search(r'TT_METAL_CACHE=(\S+)', args).group(1)
    assert not jit.startswith(str(cache) + '/'), jit
    assert f'--bind {jit}:{jit}' in args, 'the JIT cache must be bound read-write'
    env['TT_METAL_CACHE'] = str(cache / 'jit')  # a cache under the ro bind is refused
    assert subprocess.run(['bash', str(SCRIPT), 'check', 'x'], env=env).returncode == 2


def _fake_run(tmp_path, args, contain):
    import os
    fake = tmp_path / 'bin'
    fake.mkdir(exist_ok=True)
    log = tmp_path / 'args.txt'
    (fake / 'apptainer').write_text(f'#!/usr/bin/env bash\nfor a in "$@"; do echo "$a"; done > {log}\n')
    (fake / 'apptainer').chmod(0o755)
    env = dict(os.environ, PATH=f'{fake}:{os.environ["PATH"]}', HOME=str(tmp_path),
               KACHELOFEN_IMAGE='img.sif', KACHELOFEN_TT_METAL='/nonexistent/tt-metal')
    env.pop('TT_METAL_CACHE', None)
    env.pop('KACHELOFEN_CACHE', None)
    if contain:
        env['KACHELOFEN_CONTAIN'] = '1'
    p = subprocess.run(['bash', str(SCRIPT), *args], env=env, capture_output=True, text=True)
    return p, (log.read_text().splitlines() if log.exists() else [])


def test_contained_judge_binds_only_the_named_folders(tmp_path):
    run = tmp_path / 'run'
    args = ['check', f'{run}/work', '--frozen', f'{run}/frozen', '--stages', 'static',
            '--out', f'{run}/rounds/01/evidence.json']
    p, a = _fake_run(tmp_path, args, contain=True)
    assert p.returncode == 0, p.stderr
    assert '--containall' in a
    pairs = list(zip(a, a[1:]))
    assert ('--bind', f'{run}/rounds/01:{run}/rounds/01') in pairs
    assert ('--bind', f'{run}/work:{run}/work:ro') in pairs
    assert ('--bind', f'{run}/frozen:{run}/frozen:ro') in pairs
    # read-write out folder first, read-only folders on top of it
    assert a.index(f'{run}/rounds/01:{run}/rounds/01') < a.index(f'{run}/work:{run}/work:ro')
    srcs = [y.split(':')[0] for x, y in pairs if x == '--bind']
    assert str(tmp_path) not in srcs  # never the whole home
    # the image and the kachelofen call come after the options, unchanged
    assert a[a.index('img.sif'):][-len(args):] == args


@pytest.mark.parametrize('contain', [False, True])
def test_tt_metal_gets_a_fresh_writable_log_folder(tmp_path, monkeypatch, contain):
    # without it tt-metal writes generated/ into the current folder; a run from
    # inside the read-only tree failed at its first op
    monkeypatch.delenv('TT_METAL_LOGS_PATH', raising=False)
    monkeypatch.chdir(SCRIPT.parents[1])
    p, a = _fake_run(tmp_path, ['check', '/w', '--out', '/r/ev.json'], contain)
    assert p.returncode == 0, p.stderr
    logs = [x.split('=', 1)[1] for x in a if x.startswith('TT_METAL_LOGS_PATH=')]
    assert len(logs) == 1 and logs[0].startswith(f'{tmp_path}/.cache/kachelofen-jit/logs.')
    pairs = list(zip(a, a[1:]))
    assert ('--bind', f'{logs[0]}:{logs[0]}') in pairs  # read-write
    assert a.index(f'{logs[0]}:{logs[0]}') < a.index('img.sif')
    assert not Path(logs[0]).exists(), 'removed after the call'


def test_a_log_folder_of_the_caller_is_kept(tmp_path, monkeypatch):
    monkeypatch.setenv('TT_METAL_LOGS_PATH', str(tmp_path / 'mylogs'))
    p, a = _fake_run(tmp_path, ['check', '/w'], contain=False)
    assert p.returncode == 0 and f'TT_METAL_LOGS_PATH={tmp_path}/mylogs' in a
    assert (tmp_path / 'mylogs').is_dir()
    monkeypatch.setenv('TT_METAL_LOGS_PATH', 'mylogs')
    p, _ = _fake_run(tmp_path, ['check', '/w'], contain=False)
    assert p.returncode == 2 and 'must be absolute' in p.stderr


def test_contained_judge_refuses_relative_paths(tmp_path):
    p, _ = _fake_run(tmp_path, ['check', 'work', '--out', 'ev.json'], contain=True)
    assert p.returncode == 2 and 'absolute paths' in p.stderr


def test_default_judge_is_not_contained(tmp_path):
    p, a = _fake_run(tmp_path, ['check', '/w', '--out', '/r/ev.json'], contain=False)
    assert p.returncode == 0 and '--containall' not in a
    assert not any(x.startswith('/w:') for x in a)


def test_contained_judge_gets_a_fresh_host_tmpdir_removed_afterwards(tmp_path):
    # --containall makes /tmp apptainer's session tmpfs (64 MB by default);
    # a simulator control run ran out of space there with the runner files
    run = tmp_path / 'run'
    p, a = _fake_run(tmp_path, ['check', f'{run}/work', '--out', f'{run}/ev.json'],
                     contain=True)
    assert p.returncode == 0, p.stderr
    tmp = [x.split('=', 1)[1] for x in a if x.startswith('TMPDIR=')]
    assert len(tmp) == 1 and tmp[0].startswith(f'{tmp_path}/.cache/kachelofen-jit/tmp.')
    assert ('--bind', f'{tmp[0]}:{tmp[0]}') in list(zip(a, a[1:]))
    assert not Path(tmp[0]).exists()


def _device_run(tmp_path, monkeypatch, device, bdf='0000:c1:00.0', contain=True):
    node = tmp_path / 'sys' / f'tenstorrent!{device}'
    (tmp_path / 'pci' / bdf).mkdir(parents=True)
    node.mkdir(parents=True)
    (node / 'device').symlink_to(tmp_path / 'pci' / bdf)
    monkeypatch.setenv('KACHELOFEN_SYSFS', str(tmp_path / 'sys'))
    monkeypatch.setenv('KACHELOFEN_DEVICE', device)
    run = tmp_path / 'run'
    return _fake_run(tmp_path, ['check', f'{run}/work', '--out', f'{run}/ev.json'],
                     contain=contain)


def test_device_run_without_the_contained_mode_is_refused(tmp_path, monkeypatch):
    # the host's /dev would show every other chip, and the bound node would be nodev
    p, a = _device_run(tmp_path, monkeypatch, '9', contain=False)
    assert p.returncode == 2 and 'needs KACHELOFEN_CONTAIN=1' in p.stderr and a == []


def test_device_run_gets_one_chip_by_pci_address(tmp_path, monkeypatch):
    p, a = _device_run(tmp_path, monkeypatch, '9')
    assert p.returncode == 0, p.stderr
    chips = [x for x in a if x.startswith('/dev/tenstorrent')]
    assert chips == ['/dev/tenstorrent/9:/dev/tenstorrent/9']
    assert [x for x in a if 'VISIBLE' in x] == ['TT_VISIBLE_DEVICES=0000:c1:00.0']
    assert 'KACHELOFEN_DEVICE=9' in a  # else the speed stage samples the clock and power of chip 0


def test_device_run_without_a_pci_address_is_refused(tmp_path, monkeypatch):
    p, a = _device_run(tmp_path, monkeypatch, '9', bdf='platform')
    assert p.returncode == 2 and 'no PCI address' in p.stderr and a == []


def test_device_list_is_refused(tmp_path, monkeypatch):
    p, a = _device_run(tmp_path, monkeypatch, '0,1')
    assert p.returncode == 2 and 'one number' in p.stderr and a == []


def test_no_chip_is_bound_by_default(tmp_path):
    _, a = _fake_run(tmp_path, ['check', '/w', '--out', '/r/ev.json'], contain=True)
    assert not any('/dev/tenstorrent' in x or 'VISIBLE' in x or 'KACHELOFEN_DEVICE' in x for x in a)


@pytest.mark.parametrize('flag', ['check', '--path', '--frozen', '--out'])
@pytest.mark.parametrize('tail', [[], ['--stages', 'host'], ['']])
@pytest.mark.parametrize('contain', [True, False])
def test_missing_path_stops_before_launcher(tmp_path, flag, tail, contain):
    args = [] if flag == 'check' else ['check', '/work']
    p, seen = _fake_run(tmp_path, args + [flag] + tail, contain=contain)
    assert p.returncode == 2 and 'usage:' in p.stderr and flag in p.stderr
    assert seen == []


def test_custom_script_check_argument_is_data(tmp_path):
    args = ['/work/entry.py', 'check']
    p, seen = _fake_run(tmp_path, args, contain=True)
    assert p.returncode == 0 and seen[-2:] == args


def test_path_binds_keep_spaces_and_repeated_options(tmp_path):
    args = ['check', '/some work', '--path', '/one', '--path', '/two']
    p, seen = _fake_run(tmp_path, args, contain=True)
    assert p.returncode == 0 and seen[-len(args):] == args
    for folder in ('/some work', '/one', '/two'):
        assert f'{folder}:{folder}:ro' in seen
