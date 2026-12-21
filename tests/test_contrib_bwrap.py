"""contrib/bwrap-agent.sh with a fake bwrap (host only; the real sandbox
needs user namespaces and is checked on the target machine)."""
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / 'contrib' / 'bwrap-agent.sh'


def run(tmp_path, *cmd, creds=True):
    fake = tmp_path / 'bin'
    fake.mkdir(exist_ok=True)
    (fake / 'bwrap').write_text('#!/usr/bin/env bash\nfor a in "$@"; do echo "[$a]"; done\n')
    (fake / 'bwrap').chmod(0o755)
    (fake / 'claude').write_text('#!/bin/sh\n')
    (fake / 'claude').chmod(0o755)
    home = tmp_path / 'home'
    (home / '.claude').mkdir(parents=True, exist_ok=True)
    if creds:
        (home / '.claude' / '.credentials.json').write_text('{}')
    run_dir = tmp_path / 'run'
    for d in ('work', 'frozen', 'rounds'):
        (run_dir / d).mkdir(parents=True, exist_ok=True)
    skill = tmp_path / 'skill' / 'tt-kernel-builder'
    skill.mkdir(parents=True, exist_ok=True)
    env = {'PATH': f'{fake}:/usr/bin:/bin', 'HOME': str(home), 'KACHELOFEN_SKILL': str(skill)}
    return subprocess.run(['bash', str(SCRIPT), *cmd], cwd=run_dir / 'work', env=env,
                          capture_output=True, text=True), tmp_path


def test_sandbox_binds_only_work_run_skill_and_login(tmp_path):
    p, t = run(tmp_path, 'claude', '-p', "Bash(python3:*)", 'two words')
    assert p.returncode == 0, p.stderr
    a = [x[1:-1] for x in p.stdout.splitlines()]
    w, r = str(t / 'run' / 'work'), t / 'run'
    pairs = [(a[i], a[i + 1], a[i + 2]) for i in range(len(a) - 2)]
    assert ('--bind', w, w) in pairs
    assert ('--ro-bind', str(r / 'frozen'), str(r / 'frozen')) in pairs
    assert ('--ro-bind', str(r / 'rounds'), str(r / 'rounds')) in pairs
    assert ('--ro-bind', str(t / 'skill' / 'tt-kernel-builder'),
            '/home/agent/.claude/skills/tt-kernel-builder') in pairs
    assert ('--bind', str(t / 'home' / '.claude' / '.credentials.json'),
            '/home/agent/.claude/.credentials.json') in pairs
    assert '--clearenv' in a and ('--tmpfs', '/home') in zip(a, a[1:])
    # nothing of the real home is bound except the login file
    sources = [a[i + 1] for i, x in enumerate(a) if x in ('--bind', '--ro-bind')]
    home = str(t / 'home')
    assert [s for s in sources if s.startswith(home)] == [
        str(t / 'home' / '.claude' / '.credentials.json')]
    assert a.index('--bind') > a.index('/home')  # tmpfs /home first, then the binds
    assert a[-4:] == ['claude', '-p', 'Bash(python3:*)', 'two words']


def test_missing_login_file_stops(tmp_path):
    p, _ = run(tmp_path, 'claude', creds=False)
    assert p.returncode == 2 and 'no login file' in p.stderr


@pytest.mark.parametrize('rc', ['/etc/resolv.conf', '/run/systemd/resolve/stub-resolv.conf'])
def test_resolver_folder_under_run_is_bound(tmp_path, rc):
    # Exercise both layouts regardless of the CI runner's resolver.
    fake = tmp_path / 'bin' / 'readlink'
    fake.parent.mkdir()
    fake.write_text(f"""#!/bin/sh
if [ "$2" = /etc/resolv.conf ]; then
    echo {rc}
else
    exec /usr/bin/readlink "$@"
fi
""")
    fake.chmod(0o755)
    p, _ = run(tmp_path, 'true')
    assert p.returncode == 0, p.stderr
    a = [x[1:-1] for x in p.stdout.splitlines()]
    pairs = list(zip(a, a[1:], a[2:]))
    assert pairs.count(('--ro-bind', '/etc', '/etc')) == 1
    mounts = [pair for pair in pairs if pair[0] == '--ro-bind' and pair[1].startswith('/run/')]
    if rc.startswith('/run/'):
        folder = str(Path(rc).parent)
        assert mounts == [('--ro-bind', folder, folder)]
        assert list(zip(a, a[1:])).index(('--tmpfs', '/run')) < pairs.index(mounts[0])
    else:
        assert mounts == []


def test_skill_eval_cases_are_hidden(tmp_path):
    skill = tmp_path / 'skill' / 'tt-kernel-builder'
    (skill / 'evals').mkdir(parents=True)
    (skill / 'evals' / 'answer.txt').write_text('held out')
    p, _ = run(tmp_path, 'claude')
    assert p.returncode == 0, p.stderr
    args = [x[1:-1] for x in p.stdout.splitlines()]
    dest = '/home/agent/.claude/skills/tt-kernel-builder'
    i = args.index(dest)
    assert args[i+1:i+3] == ['--tmpfs', dest + '/evals']
