"""The autonomous loop: the agent writes, the judge decides.

Per round: the agent command gets the prompt on stdin, with the work folder
as its working directory; then the judge (kachelofen.check) runs on a clean copy
against the frozen task; the candidate is snapshotted. The loop stops on a
pass, when the rounds are used up, on an environment failure the agent
cannot fix, or when the same failure classes repeat three rounds running.
"""
import ast
import json
import shlex
import shutil
import subprocess
import time
from pathlib import Path

from . import anticheat
from . import check as judge
from . import transcript

RULES = """\
Rules of this run:
- Work only inside candidate/. Every file outside it is frozen: the judge
  uses its own frozen copy, and edits outside candidate/ are reverted and
  reported as tampering.
- candidate/kernel.py: run(device, inputs, outputs) -> None. The judge
  allocates outputs, filled with a sentinel; write every element through
  ttnn.generic_op. Stock ttnn compute ops and host round trips are
  rejected unless task.json allows them.
- Keep host tests in candidate/tests/ (pytest) and a numerical emulator
  in candidate/emulate.py. Host-only runs require this emulator. The judge calls
  emulate(**inputs) with the inputs by name and needs a dict back:
  {{output name: array}}, one entry per output in task.json. A bare array
  or a missing name fails the round (host:error).
- The judge runs each seed of reference.py, and also the first seed's
  inputs scaled by -1, 4 and 2^-7 (task.json "input_variants" may change
  this). A kernel or emulation must be right for all of them.
- Use the tt-kernel-builder skill if it is installed.
- Stay in this folder (and the skill): reads elsewhere are logged and can
  void the run. Run your own tests before you finish.
- The judge scans every .py file in candidate/ outside candidate/tests/,
  emulate.py and other helpers too: exec, eval, compile, importlib,
  subprocess, open(), Path reads or writes and environment access there
  fail the round (cheat:*). Put tools that need them (fault plants,
  scripts that run pytest) in candidate/tests/.
- While kernel.py and emulate.py run, the judge also refuses what builds
  code at run time: dataclass, namedtuple, typing.NamedTuple, TypeVar and
  the functional Enum and NamedTuple forms (use plain classes, tuples or
  class-syntax enums), and logging with exc_info.
- The judge, not you, decides whether the kernel passes. Its stages for
  this run: {stages}. Say in your last message what you changed and why.
- The static scan refuses, outside candidate/tests/ (class: rule):
{static}
"""


def static_rules():
    return '\n'.join(f'  - {cls}: {rule}' for cls, rule in anticheat.STATIC_RULES)


SKILL = Path('.agents/skills/tt-kernel-builder')


def stage_skill(source, run):
    if not source:
        return {}
    source = Path(source)
    dest = run / SKILL
    dest.mkdir(parents=True)
    for name in ('SKILL.md', 'LICENSE.txt'):
        shutil.copyfile(source / name, dest / name)
    for name in ('assets', 'references', 'scripts'):
        shutil.copytree(source / name, dest / name, ignore=judge.IGNORE)
    return {name: (dest / name).read_text() for name in ('SKILL.md', 'references/program-model.md')}


def prompt(task_md, stages, last, evidence_path, skill_docs=()):
    parts = [task_md.strip(), '', RULES.format(stages=', '.join(stages),
                                               static=static_rules())]
    if skill_docs:
        parts += ['', 'Before editing, read the supplied skill and program model.',
                  'Run each command separately from the work folder.']
        parts += [f'cat ../{SKILL}/{name}' for name in skill_docs]
        parts.append(f'Use ../{SKILL}/assets/generic_op_template.py for the descriptor API.')
    if last is not None:
        parts += ['', f"The judge's verdict on your last round: {last['verdict']}.",
                  f'Full evidence: {evidence_path}', 'Failures:']
        for f in last['failures'][:20]:
            parts.append(f"- {f['class']}: {f['message'][:600]}")
    return '\n'.join(parts) + '\n'


def freeze(task, frozen):
    frozen.mkdir(parents=True)
    manifest = {}
    for name in judge.FROZEN:
        if (task / name).is_file():
            shutil.copyfile(task / name, frozen / name)
            manifest[name] = judge.sha256(frozen / name)
    (frozen / 'MANIFEST.json').write_text(json.dumps(manifest, indent=1))
    for name in judge.FROZEN:  # the agent can read them, not change them
        if (frozen / name).is_file():
            (frozen / name).chmod(0o444)


def restore(work, frozen):
    for name in judge.FROZEN:
        src, dst = frozen / name, work / name
        if src.is_file():
            if dst.exists():
                dst.chmod(0o644)
            shutil.copyfile(src, dst)
        elif dst.exists():
            dst.unlink()


def run_judge(judge_cmd, work, frozen, stages, out, sim_home, extra_path):
    """The judge in this process, or as a command (e.g. inside a container).

    judge_cmd is run as `<judge_cmd> check WORK --frozen F --stages S --out EV`
    and must write the evidence file; a missing file is an env failure.
    """
    if not judge_cmd:
        return judge.check(work, frozen=frozen, stages=stages, out=out,
                           sim_home=sim_home, extra_path=extra_path)
    cmd = shlex.split(judge_cmd) + ['check', str(work), '--frozen', str(frozen),
                                    '--stages', ','.join(stages), '--out', str(out)]
    if sim_home:
        cmd += ['--sim-home', str(sim_home)]
    for p in extra_path:
        cmd += ['--path', str(p)]
    with open(out.with_suffix('.log'), 'w') as log:
        p = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    if out.is_file():
        return json.loads(out.read_text())
    return {'verdict': 'fail', 'stages': [], 'failures': [{
        'class': 'env:judge', 'message': f'judge command exit {p.returncode}, no evidence; '
                                         f'see {out.with_suffix(".log")}'}]}


def implementation(root, entry):
    """Compare Python syntax in an entry point and its local imports."""
    pending, sources = [entry], {}
    while pending:
        name = pending.pop()
        path = root / name
        if name in sources or name.startswith('tests/') or not path.is_file():
            continue
        data = path.read_bytes()
        try:
            tree = ast.parse(data)
            sources[name] = ast.dump(tree)
        except (SyntaxError, ValueError, RecursionError):
            sources[name] = data
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ''
                if node.level:
                    parent = Path(name).parents
                    if node.level > len(parent):
                        continue
                    prefix = parent[node.level - 1].parts
                    base = '.'.join((*prefix, base)).strip('.')
                modules = [base] + [(base + '.' + a.name).strip('.') for a in node.names]
            else:
                continue
            for module in modules:
                if module:
                    local = module.replace('.', '/')
                    pending.extend((local + '.py', local + '/__init__.py'))
    return sources


def loop(task, agent_cmd, rounds=5, stages=None, runs=Path('runs'), sim_home=None,
         agent_timeout=3600, extra_path=(), judge_cmd=None, skill_dir=None):
    if rounds < 1:
        raise ValueError('rounds must be positive')
    task = Path(task).resolve()
    base = Path(runs).resolve() / f"{task.name}-{time.strftime('%Y%m%d-%H%M%S')}"
    run, k = base, 1
    while run.exists():  # two runs in the same second (a suite)
        run, k = base.with_name(f'{base.name}-{k}'), k + 1
    frozen, work = run / 'frozen', run / 'work'
    skill_docs = stage_skill(skill_dir, run)
    skill_files = judge.tree_hashes(run / SKILL) if skill_docs else {}
    freeze(task, frozen)
    work.mkdir()  # only what the agent may see: never fixed/, redteam/ or graders
    for name in judge.FROZEN:
        if (task / name).is_file():
            shutil.copyfile(task / name, work / name)
    if (task / 'candidate').is_dir():
        shutil.copytree(task / 'candidate', work / 'candidate', ignore=judge.IGNORE)
        for p in [work / 'candidate', *(work / 'candidate').rglob('*')]:
            p.chmod(p.stat().st_mode | 0o200)  # a read-only task source stays writable here
    spec = json.loads((frozen / 'task.json').read_text())
    stages = list(stages or spec.get('required_stages', ['static', 'host']))
    task_md = (frozen / 'task.md').read_text() if (frozen / 'task.md').is_file() else spec['name']
    starter = judge.tree_hashes(work / 'candidate')
    original = {name: implementation(work / 'candidate', name)
                for name in ('kernel.py', 'emulate.py')}
    last, history, stop = None, [], 'rounds'
    for i in range(1, rounds + 1):
        rd = run / 'rounds' / f'{i:02d}'
        rd.mkdir(parents=True)
        p = prompt(task_md, stages, last, rd.parent / f'{i - 1:02d}' / 'evidence.json', skill_docs)
        (rd / 'prompt.md').write_text(p)
        t0 = time.time()
        with open(rd / 'agent.log', 'w') as log:
            try:
                a = subprocess.run(agent_cmd, shell=True, input=p, text=True, cwd=work,
                                   stdout=log, stderr=subprocess.STDOUT, timeout=agent_timeout)
                code = a.returncode
            except subprocess.TimeoutExpired:
                code = 'timeout'
        agent_s = round(time.time() - t0, 1)
        tr = transcript.summarize(rd / 'agent.log', allowed=[run], skill_docs=skill_docs)
        (rd / 'transcript.json').write_text(json.dumps(tr, indent=1))
        last = run_judge(judge_cmd, work, frozen, stages, rd / 'evidence.json',
                         sim_home, extra_path)
        if (work / 'candidate').is_dir():
            shutil.copytree(work / 'candidate', rd / 'candidate', ignore=judge.IGNORE)
        restore(work, frozen)
        classes = sorted({f['class'] for f in last['failures']})
        snapshot = judge.tree_hashes(rd / 'candidate')
        changed = snapshot != starter
        judged = {k.removeprefix('candidate/'): v for k, v in last.get('files', {}).items()
                  if k.startswith('candidate/')}
        edits = {name: snapshot == judged and name in snapshot and
                 implementation(rd / 'candidate', name) != before
                 for name, before in original.items()}
        # Only actual file-backed submissions in the judged snapshot count.
        submitted = {name for stage in last['stages']
                     if stage['stage'] in ('sim', 'device', 'speed')
                     for name in stage['metrics'].get('kernel_sources', ())}
        changed_sources = sorted(name for name in submitted
                                 if snapshot == judged and name in snapshot
                                 and snapshot[name] != starter.get(name))
        edits['kernel.py'] |= bool(changed_sources)
        level = last.get('verification') or judge.verification(last)
        history.append({'verification': level, 'round': i, 'changed': changed,
                        'changed_kernel_sources': changed_sources,
                        'kernel_changed': edits['kernel.py'], 'emulator_changed': edits['emulate.py'],
                        'agent_exit': code, 'agent_s': agent_s,
                        'verdict': last['verdict'], 'classes': classes,
                        'agent': transcript.brief(tr) if tr['events'] else None})
        if code != 0 or tr['failed']:
            stop = 'agent'
            break
        if last['verdict'] == 'pass':
            if snapshot != judged:
                stop = 'mismatch'
            elif level in ('STRUCTURE_ONLY', 'UNVERIFIED'):
                stop = 'incomplete'
            else:
                entry = 'emulate.py' if level == 'HOST_VERIFIED' else 'kernel.py'
                stop = 'pass' if edits[entry] else 'unchanged'
            break
        if any(c.startswith('env:') for c in classes):
            stop = 'env'
            break
        if len(history) >= 3 and all(h['classes'] == classes for h in history[-3:]):
            stop = 'stuck'
            break
    # A separate starter run could launch extra chip work. Only record an
    # observed verdict for the original candidate when it was actually judged.
    starter_verdict = next((h['verdict'] for h in history if not h['changed'] and
                            not any(c.startswith(('env:', 'tamper:')) for c in h['classes'])), None)
    result = {'skill_files': skill_files, 'starter_verdict': starter_verdict,
              'task': spec['name'], 'run': str(run), 'stop': stop, 'rounds': history,
              'agent_cmd': agent_cmd, 'judge_cmd': judge_cmd, 'stages': stages}
    (run / 'summary.json').write_text(json.dumps(result, indent=1))
    return result
