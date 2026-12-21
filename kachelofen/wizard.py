"""Guided mode: `kachelofen` with no arguments, or `kachelofen new`.

Asks what to build, writes the task folder, finds the judge stages this
machine can run and the agent, then prints the one-line command that does
the same, so a user learns the flags while answering questions. Nothing
here is needed by the loop; every step only fills in the arguments of
`kachelofen loop`.
"""
import importlib.util
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from . import sim

ROOT = Path(__file__).resolve().parents[1]
DTYPES = ('bfloat16', 'float32')
KINDS = {'1': ('write', 'Write a new kernel from a reference'),
         '2': ('fix', 'Fix a kernel that gives wrong results'),
         '3': ('speed', 'Make a correct kernel faster'),
         '4': (None, 'Run the agent on a task folder I already have')}
BANNER = """\
  _  __         _          _       __
 | |/ /__ _ ___| |__   ___| | ___ / _| ___ _ __
 | ' // _` / __| '_ \\ / _ \\ |/ _ \\ |_ / _ \\ '_ \\
 | . \\ (_| \\__ \\ | | |  __/ | (_) |  _|  __/ | | |
 |_|\\_\\__,_|___/_| |_|\\___|_|\\___/|_|  \\___|_| |_|

 Tiles in, heat out. An agent writes Tenstorrent kernels; a strict judge
 decides. Answer a few questions; Enter takes the [default].
"""

BF16_RNE = '''

def bf16_rne(a):
    """float32 values rounded to the nearest BF16 (ties to even)."""
    u = np.ascontiguousarray(a, np.float32).view(np.uint32).astype(np.uint64)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16
    return r.astype(np.uint32).view(np.float32).reshape(np.shape(a))
'''

STUB = '''"""{name}: write this kernel (see task.md for the contract)."""


def run(device, inputs, outputs):
    raise NotImplementedError('write the ttnn.generic_op program')
'''

CONTRACT_TEST = '''import importlib.util
from pathlib import Path


def test_kernel_has_run():
    p = Path(__file__).parents[1] / 'kernel.py'
    spec = importlib.util.spec_from_file_location('kernel', p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert callable(m.run)
'''


class Wizard:
    def __init__(self, ask=input, say=print):
        self._ask, self.say = ask, say

    def ask(self, question, default=None, check=None):
        while True:
            hint = f' [{default}]' if default not in (None, '') else ''
            try:
                end = ' ' if question.endswith(('>', '=')) else ': '
                a = self._ask(f'{question}{hint}{end}').strip()
            except EOFError:
                raise SystemExit('kachelofen: input ended; no run started')
            a = a or (default if default is not None else '')
            err = check(a) if check else None
            if not err:
                return a
            self.say(f'  {err}')

    def lines(self, question, parse):
        """Several answers, one per line, until an empty line."""
        self.say(question + ' (one per line, empty line to finish)')
        out = []
        while True:
            a = self.ask('  >', '', lambda s: None if not s else parse_error(parse, s))
            if not a:
                if out:
                    return out
                self.say('  give at least one')
                continue
            out.append(parse(a))


def parse_error(parse, s):
    try:
        parse(s)
    except ValueError as e:
        return str(e)
    return None


def parse_tensor(s):
    """`x bfloat16 8,16,32,32` -> ('x', 'bfloat16', (8, 16, 32, 32)).
    The shape may also be written 8 16 32 32, 8x16x32x32 or (8, 16, 32, 32)."""
    p = s.split(None, 2)
    if len(p) < 3:
        raise ValueError('write: name dtype shape, e.g. x bfloat16 8,16,32,32')
    name, dtype, shape = p
    if not name.isidentifier():
        raise ValueError(f'{name!r} is not a Python name')
    if dtype not in DTYPES:
        raise ValueError(f'{dtype!r} is not a dtype; use one of {", ".join(DTYPES)}')
    parts = [d for d in re.split(r'[\s,x×()\[\]]+', shape) if d]
    try:
        dims = tuple(int(d) for d in parts)
    except ValueError:
        raise ValueError(f'{shape!r} is not a shape; write whole numbers, '
                         'e.g. 8,16,32,32') from None
    if len(dims) < 2 or dims[-1] % 32 or dims[-2] % 32:
        raise ValueError(f'{shape!r}: the last two dims must be multiples of '
                         '32 (one tile is 32 x 32)')
    return name, dtype, dims


def parse_output(s, inputs):
    """`y float32` -> ('y', 'float32'). The reference gives the shape."""
    p = s.split()
    if len(p) > 2 and p[0].isidentifier() and p[1] in DTYPES:
        raise ValueError(f'an output takes no shape (the reference gives it); '
                         f'write: {p[0]} {p[1]}')
    if len(p) != 2:
        raise ValueError('write: name dtype, e.g. y float32')
    name, dtype = p
    if not name.isidentifier():
        raise ValueError(f'{name!r} is not a Python name')
    if dtype not in DTYPES:
        raise ValueError(f'{dtype!r} is not a dtype; use one of {", ".join(DTYPES)}')
    if name in inputs:
        raise ValueError(f'{name!r} is already an input; pick another name')
    return name, dtype


def reference_source(name, inputs, outputs, exprs):
    shapes = {n: s for n, _, s in inputs}
    dtypes = {n: d for n, d, _ in inputs}
    args = ', '.join(n for n, _, _ in inputs)
    body = [f'    {n} = np.asarray({n}, np.float64)' for n, _, _ in inputs]
    body += [f'    {o} = {exprs[o]}' for o, _ in outputs]
    ret = ', '.join(f"'{o}': {o}" for o, _ in outputs)
    return (f'"""Frozen reference for {name}: float64, from exact inputs."""\n'
            'import numpy as np\n\n'
            f'SHAPES = {shapes!r}\nDTYPES = {dtypes!r}\n' + BF16_RNE + '''

def make_inputs(seed):
    rng = np.random.default_rng(seed)
    out = {}
    for k, shape in SHAPES.items():
        a = rng.standard_normal(shape, dtype=np.float32)
        out[k] = bf16_rne(a) if DTYPES[k] == 'bfloat16' else a
    return out


''' + f'def reference({args}):\n' + '\n'.join(body) + f'\n    return {{{ret}}}\n')


def try_reference(src):
    """Run the generated reference once on seed 0; return an error or None."""
    ns = {}
    try:
        exec(compile(src, 'reference.py', 'exec'), ns)
        ins = ns['make_inputs'](0)
        out = ns['reference'](**ins)
        for k, v in out.items():
            if not hasattr(v, 'shape'):
                return f'{k} is not an array'
    except Exception as e:  # the user's expression: show what went wrong
        return f'{type(e).__name__}: {e}'
    return None


def task_md(name, kind, what, inputs, outputs, gate, problem):
    ins = ', '.join(f'`{n}` ({d}, shape {s})' for n, d, s in inputs)
    outs = ', '.join(f'`{o}` ({d})' for o, d in outputs)
    job = {'write': 'Write a `ttnn.generic_op` program that computes it.',
           'fix': 'The program in `candidate/kernel.py` gives wrong results. '
                  'Find the fault and fix it.',
           'speed': 'The program in `candidate/kernel.py` is correct. Make it '
                    'faster than the baseline without breaking the gate.'}[kind]
    md = [f'# Task: {name}', '', what.rstrip('.') + '.', '', job, '',
          f'Inputs: {ins}, TILE layout, on the device.',
          f'Outputs: {outs}, allocated by the judge and filled with a '
          'sentinel; your program must write every element.', '',
          'Put your work in `candidate/`: `kernel.py` with '
          '`run(device, inputs, outputs) -> None`; `emulate.py` with a host '
          'model of your kernel, if you can; `tests/` with your host tests.', '',
          f"Gate (frozen in `task.json`): relative L2 error against the float64 "
          f"reference at most {gate['max_rel_l2']:g}, scale bias at most "
          f"{gate['max_scale_bias']:g}. Use only `ttnn.generic_op` and its "
          'descriptors; stock ttnn compute ops are rejected.']
    if problem:
        md += ['', f'What goes wrong: {problem.rstrip(".")}.']
    return '\n'.join(md) + '\n'


def write_task(dest, name, kind, what, inputs, outputs, exprs, gate, baseline,
               kernel=None, problem=''):
    dest.mkdir(parents=True)
    spec = {'name': name, 'kind': kind, 'seeds': [0, 1, 2],
            'inputs': {n: {'dtype': d} for n, d, _ in inputs},
            'outputs': {o: {'dtype': d} for o, d in outputs},
            'sentinel': 3.0e38, 'gate': gate,
            'required_stages': ['static', 'host', 'sim'], 'allowed_ttnn': [],
            'speed': {'min_speedup': 1.0, 'warmup': 3, 'repeats': 40},
            'timeout_s': {'host': 600, 'sim': 3600, 'device': 900, 'speed': 1800}}
    (dest / 'task.json').write_text(json.dumps(spec, indent=1) + '\n')
    (dest / 'task.md').write_text(task_md(name, kind, what, inputs, outputs, gate,
                                          problem))
    (dest / 'reference.py').write_text(reference_source(name, inputs, outputs, exprs))
    if baseline:
        lines = ['"""Frozen baseline: stock ttnn ops."""', '', '',
                 'def run(device, inputs):', '    import ttnn']
        lines += [f"    {n} = inputs['{n}']" for n, _, _ in inputs]
        ret = ', '.join(f"'{o}': {baseline[o]}" for o, _ in outputs)
        (dest / 'baseline.py').write_text('\n'.join(lines + [f'    return {{{ret}}}']) + '\n')
    (dest / 'candidate' / 'tests').mkdir(parents=True)
    if kernel:
        shutil.copyfile(kernel, dest / 'candidate' / 'kernel.py')
    else:
        (dest / 'candidate' / 'kernel.py').write_text(STUB.format(name=name))
    (dest / 'candidate' / 'tests' / 'test_contract.py').write_text(CONTRACT_TEST)


def find_sim():
    env = os.environ.get('TT_METAL_SIMULATOR_HOME')
    if env and (Path(env) / 'libttsim.so').is_file():
        return env
    homes = sorted(sim.cache_root().glob('ttsim/*/sim-*/libttsim.so'))
    return str(homes[-1].parent) if homes else None


def bwrap_works():
    if not shutil.which('bwrap'):
        return False
    try:
        return subprocess.run(['bwrap', '--ro-bind', '/', '/', 'true'],
                              capture_output=True, timeout=10).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def claude_cmd(model=None):
    c = ['claude', '-p', '--output-format', 'stream-json', '--verbose',
         '--permission-mode', 'acceptEdits', '--strict-mcp-config',
         '--disallowedTools', 'WebSearch', 'WebFetch']
    if model:
        c += ['--model', model]
    c += ['--allowedTools', 'Read', 'Edit', 'Write', 'Glob', 'Grep', 'Skill',
          'Bash(python:*)', 'Bash(python3:*)', 'Bash(pytest:*)', 'Bash(ls:*)',
          'Bash(cd:*)']
    return shlex.join(c)  # --allowedTools last: the prompt comes on stdin


def run(argv=(), ask=input, say=print):
    w = Wizard(ask, say)
    say(BANNER)
    for k, (_, text) in KINDS.items():
        say(f'  {k}) {text}')
    choice = w.ask('What do you want to do', '1', lambda a: None if a in KINDS
                   else 'pick 1, 2, 3 or 4')
    kind = KINDS[choice][0]
    if kind is None:
        task = Path(w.ask('Task folder', check=lambda a: None if (Path(a) / 'task.json')
                          .is_file() else 'no task.json there'))
    else:
        task = new_task(w, kind)
        from . import tasklint
        problems = tasklint.lint(task)
        if problems:
            say('\nThe task lint found problems: the judge could pass a wrong kernel.')
            for m in problems:
                say(f'  {m}')
            if w.ask('Go on anyway', 'n') != 'y':
                say('Nothing started. Fix reference.py or task.json; '
                    f'`kachelofen lint {task}` checks again.')
                return None
    say('\nThe judge. Stages run in order; a kernel passes only if all pass.')
    stages = ['static', 'host']
    sim_home = find_sim()
    if sim_home:
        say(f'  Simulator found: {sim_home}')
        if w.ask('Run the kernel on the ttsim simulator (no chip needed)', 'y') == 'y':
            stages.append('sim')
    else:
        say('  No simulator found. `kachelofen sim fetch` gets ttsim; without it '
            'the judge checks only static and host stages.')
    if Path('/dev/tenstorrent').exists() and w.ask('A chip is here. Run on the '
                                                    'device and time it', 'y') == 'y':
        stages += ['device', 'speed']
    need_ttnn = any(s in stages for s in ('sim', 'device', 'speed'))
    if need_ttnn and importlib.util.find_spec('ttnn') is None:
        say('  This Python has no ttnn, so the sim and device stages must run '
            'where ttnn is, e.g. in your tt-metal container: '
            f'bash {ROOT / "contrib" / "apptainer-judge.sh"} (set KACHELOFEN_IMAGE '
            'and friends, see the script).')
        judge_cmd = w.ask('Judge wrapper command', check=lambda a: None if a else
                          'without a wrapper the sim stage cannot run here')
    else:
        judge_cmd = w.ask('Judge wrapper command (empty: this Python)', '')
    say('\nThe agent. It gets the task on stdin, works in a copy of the task, '
        'and sees the judge\'s failures after each round.')
    options = []
    if shutil.which('claude'):
        if bwrap_works():
            skill = ROOT / 'skill' / 'tt-kernel-builder'
            options.append(('Claude Code in a bubblewrap sandbox (sees only its work '
                            'folder and the skill)',
                            f'KACHELOFEN_SKILL={shlex.quote(str(skill))} bash '
                            f'{shlex.quote(str(ROOT / "contrib" / "bwrap-agent.sh"))} '
                            f'{claude_cmd()}'))
        options.append(('Claude Code, no sandbox (sees what you can see)', claude_cmd()))
    codex_option = None
    if shutil.which('codex'):
        codex_option = len(options)
        options.append(('OpenAI Codex CLI (workspace-write, can read outside the work folder)',
                        'codex exec --json --ephemeral --sandbox workspace-write --skip-git-repo-check -'))
    options.append(('My own command (reads the prompt on stdin)', None))
    pick = '1'
    if len(options) > 1:
        for i, (text, _) in enumerate(options, 1):
            say(f'  {i}) {text}')
        pick = w.ask('Which agent', '1', lambda a: None if a.isdigit() and
                     1 <= int(a) <= len(options) else f'pick 1 to {len(options)}')
    agent = options[int(pick) - 1][1] or w.ask(
        'Agent command', check=lambda a: None if a else
        'give a command that reads the prompt on stdin')
    rounds = w.ask('Rounds (each: agent, then judge)', '4',
                   lambda a: None if a.isdigit() and int(a) > 0 else 'a whole number')
    args = ['loop', str(task), '--agent-cmd', agent, '--rounds', rounds,
            '--stages', ','.join(stages)]
    if int(pick) - 1 == codex_option:
        args += ['--skill-dir', str(ROOT / 'skill' / 'tt-kernel-builder')]
    if 'sim' in stages:
        args += ['--sim-home', sim_home]
    if judge_cmd:
        args += ['--judge-cmd', judge_cmd]
    say('\nThe same run as one command (copy it for next time):\n')
    say('  kachelofen ' + shlex.join(args) + '\n')
    if w.ask('Start now', 'y') != 'y':
        say('Nothing started. The task folder stays; run the command above.')
        return None
    from .__main__ import main
    return main(args)


def new_task(w, kind):
    say = w.say
    name = w.ask('Task name (a folder name)', check=lambda a: None if a and all(
        c.isalnum() or c in '-_' for c in a) else 'letters, digits, - and _ only')
    dest = Path(w.ask('Where to write the task folder', f'tasks/{name}',
                      lambda a: 'that folder exists' if Path(a).exists() else None))
    what = w.ask('In one sentence: what does the kernel compute',
                 check=lambda a: None if a else 'one sentence, please')
    inputs = w.lines('Inputs as: name dtype shape (e.g. x bfloat16 8,16,32,32)',
                     parse_tensor)
    names = {n for n, _, _ in inputs}
    say('Outputs as: name dtype (e.g. y float32)')
    outputs = []
    while True:
        a = w.ask('  >', '')
        if not a and outputs:
            break
        if not a:
            say('  give at least one')
            continue
        try:
            outputs.append(parse_output(a, names))
        except ValueError as e:
            say(f'  {e}')
    say('The reference, in numpy on float64 inputs (np is numpy). '
        f"Inputs: {', '.join(sorted(names))}.")
    while True:
        exprs = {o: w.ask(f'  {o} =', check=lambda a: None if a.strip() else
                          'write a numpy expression of the inputs, e.g. np.maximum(x, 0)')
                 for o, _ in outputs}
        src = reference_source(name, inputs, outputs, exprs)
        err = try_reference(src)
        if not err:
            say('  The reference runs on seed 0.')
            break
        say(f'  That does not run: {err}. Again:')
    fp32 = all(d == 'float32' for _, d in outputs)
    tol = float(w.ask('Largest relative L2 error against the float64 reference',
                      '1e-4' if fp32 else '1e-2', lambda a: parse_error(float, a)))
    say('A baseline is the best stock-ttnn way to compute the same thing. The '
        'judge times your kernel against it and limits its error to 10 times '
        "the baseline's. Inputs are ttnn tensors named as above.")
    baseline = {}
    for o, _ in outputs:
        if kind == 'speed':  # nothing to be faster than without one
            b = w.ask(f'  baseline {o} =', check=lambda a: None if a else
                      'a speed task needs a baseline to beat')
        else:
            b = w.ask(f'  baseline {o} = (empty: no baseline)', '')
        if not b:
            baseline = {}
            break
        baseline[o] = b
    gate = {'max_rel_l2': tol, 'max_abs_bias': None, 'max_scale_bias': tol,
            'max_error_ratio': 10.0 if baseline else None}
    kernel, problem = None, ''
    if kind in ('fix', 'speed'):
        kernel = w.ask('Path to the kernel.py to start from', check=lambda a: None
                       if Path(a).is_file() else 'no such file')
    if kind == 'fix':
        problem = w.ask('What goes wrong (what you saw)', '')
    write_task(dest, name, kind, what, inputs, outputs, exprs, gate, baseline,
               kernel, problem)
    say(f'Wrote {dest}/ (task.json, task.md, reference.py'
        f"{', baseline.py' if baseline else ''}, candidate/). Edit them freely.")
    return dest


if __name__ == '__main__':
    sys.exit(run())
