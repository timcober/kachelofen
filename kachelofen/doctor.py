"""What can this machine judge? For people and, with --json, for agents."""
import importlib.util
import json
import os
import platform
import shutil
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def look(ttnn=None, sim_home=None, chips=None, container=None):
    from . import wizard
    ttnn = importlib.util.find_spec('ttnn') is not None if ttnn is None else ttnn
    sim_home = wizard.find_sim() if sim_home is None else sim_home
    container = [c for c in ('apptainer', 'docker', 'podman') if shutil.which(c)] \
        if container is None else container
    d = Path('/dev/tenstorrent')
    chips = len(list(d.iterdir())) if chips is None and d.is_dir() else chips or 0
    stages, todo = ['static', 'host'], []
    if sim_home and ttnn:
        stages.append('sim')
    if chips and ttnn:
        if os.getenv('TT_METAL_SIMULATOR') or os.getenv('TT_METAL_SIMULATOR_HOME'):
            todo.append('Start a clean shell without simulator variables for chip runs.')
        else:
            stages += ['device', 'speed']
    if not ttnn:
        todo.append('This Python has no ttnn. Run the judge where ttnn is: in a tt-metal build or its '
                    'container (contrib/apptainer-judge.sh, --judge-cmd).' +
                    ('' if container else ' No container program was found here.'))
    if not sim_home:
        todo.append('No simulator: `kachelofen sim fetch` downloads ttsim.')
    if not chips:
        todo.append('No Tenstorrent chip here: correctness can be judged with the simulator, '
                    'speed cannot. Use `kachelofen team batch` for a machine with a chip.')
    return {'version': version(), 'agents': agents(),
            'demo_available': (ROOT / 'contrib/first-run.py').is_file() and
                              (ROOT / 'tasks/square-eltwise/task.json').is_file(),
            'python': platform.python_version(), 'python_ok': sys.version_info >= (3, 10),
            'ttnn': ttnn, 'simulator': str(sim_home) if sim_home else None, 'chips': chips,
            'container': container, 'stages_here': stages, 'todo': todo}


def main(argv):
    r = look()
    if '--json' in argv:
        print(json.dumps(r, indent=1))
    else:
        print(f"judge stages that run in this Python: {', '.join(r['stages_here'])}")
        for k in ('version', 'agents', 'demo_available', 'python', 'ttnn', 'simulator', 'chips', 'container'):
            print(f'  {k}: {r[k]}')
        for t in r['todo']:
            print(f'- {t}')
    return 0


def agents():
    return {name: bool(shutil.which(name)) for name in ('claude', 'codex')}


def version():
    import subprocess
    from . import __version__
    parts = ['kachelofen ' + __version__]
    skill = ROOT / 'skill/tt-kernel-builder/SKILL.md'
    if skill.is_file():
        for line in skill.read_text().splitlines():
            if line.startswith('  version:'):
                parts.append('tt-kernel-builder ' + line.split(':', 1)[1].strip())
                break
    if (ROOT / '.git').exists() and shutil.which('git'):
        rev = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT,
                             text=True, capture_output=True)
        if rev.returncode == 0:
            parts.append('HEAD ' + rev.stdout.strip())
    return ', '.join(parts)
