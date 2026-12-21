"""Several sessions, one goal: plan, claim, submit, judge on a chip, collect.

The state is a folder of plain files, so any agent or person can take part
and nothing has to run in the background. The user decides how many
sessions to open: each one claims the open kernel with the largest
expected gain, so the split follows the number of sessions by itself.

  TEAM/goal.json                  metric, want (max|min), target or null
  TEAM/measured.jsonl             measured values of the metric
  TEAM/kernels/NAME/plan.json     task folder, expected gain, note
  TEAM/kernels/NAME/owner.json    who works on it (created exclusively)
  TEAM/kernels/NAME/submissions/NN/{frozen,work,evidence.json,submit.json}
  TEAM/kernels/NAME/submissions/NN/{batch,result}.json
  TEAM/batches/ID.json            what went to the chip

A simulator pass shows that a kernel is right, never that it is fast. So
`submit` wants that pass for exactly these files, and only `collect`, with
a chip's evidence, makes a kernel accepted.
"""
import json
import os
import re
import secrets
import shutil
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path

from . import check as judge

NAME = re.compile(r'[a-z0-9][a-z0-9-]*')
# the chip itself may be in a bad state after one of these
UNSURE = re.compile(r'env:|\w+:(timeout|crash|error)$')
# (name, task, candidate, must pass): a batch counts only if the judge tells
# these two apart on the same chip
CONTROLS = (('control-right', 'square-eltwise', 'fixed', True),
            ('control-wrong', 'square-sum', 'redteam/unwritten-half/candidate', False))


class Refused(Exception):
    pass


def now():
    return time.strftime('%Y-%m-%dT%H:%M:%S%z')


def read(p):
    return json.loads(Path(p).read_text()) if Path(p).is_file() else None


def write(p, data, new=False):
    with open(p, 'x' if new else 'w') as f:
        json.dump(data, f, indent=1)


def goal(team):
    g = read(Path(team) / 'goal.json')
    if not g:
        raise Refused(f'{team} has no goal.json: run `kachelofen team init` first')
    return g


def init(team, metric, want='max', target=None):
    if want not in ('max', 'min'):
        raise Refused('want is max or min')
    team = Path(team)
    (team / 'kernels').mkdir(parents=True, exist_ok=True)
    (team / 'batches').mkdir(exist_ok=True)
    try:
        write(team / 'goal.json', {'metric': metric, 'want': want, 'target': target,
                                   'time': now()}, new=True)
    except FileExistsError:
        raise Refused(f'{team} already has a goal') from None


def kernel(team, name):
    k = Path(team) / 'kernels' / name
    if not NAME.fullmatch(name) or not (k / 'plan.json').is_file():
        raise Refused(f'no kernel {name!r} in {team}')
    return k


def add(team, name, task, gain, note=''):
    """Plan a kernel. gain: its expected share of the goal, in the metric."""
    goal(team)
    if not NAME.fullmatch(name):
        raise Refused(f'name {name!r}: use a-z, 0-9 and -')
    if not (Path(task) / 'task.json').is_file():
        raise Refused(f'{task} is no task folder (task.json missing)')
    k = Path(team) / 'kernels' / name
    k.mkdir(exist_ok=True)
    try:
        write(k / 'plan.json', {'name': name, 'task': str(Path(task).resolve()),
                                'gain': float(gain), 'note': note, 'time': now()}, new=True)
    except FileExistsError:
        raise Refused(f'{name} is already planned') from None


def last(k):
    subs = sorted((k / 'submissions').glob('[0-9][0-9]'))
    return subs[-1] if subs else None


def state(k):
    sub = last(k)
    if sub:
        r = read(sub / 'result.json')
        if r:
            return r['state']
        return 'on-chip' if (sub / 'batch.json').is_file() else 'waiting'
    return 'claimed' if (k / 'owner.json').is_file() else 'open'


def kernels(team):
    """Every planned kernel, the largest expected gain first."""
    ks = [p.parent for p in (Path(team) / 'kernels').glob('*/plan.json')]
    return sorted(ks, key=lambda k: (-read(k / 'plan.json')['gain'], k.name))


def claim(team, owner, name=None):
    """Take one kernel: the named one, or the open one with the largest gain."""
    goal(team)
    for k in [kernel(team, name)] if name else kernels(team):
        try:  # exclusive: two sessions at once never get the same kernel
            write(k / 'owner.json', {'owner': owner, 'time': now()}, new=True)
            return read(k / 'plan.json')
        except FileExistsError:
            if name:
                raise Refused(f"{name} belongs to {read(k / 'owner.json')['owner']}") from None
    return None


def release(team, owner, name):
    k = kernel(team, name)
    own(k, owner)
    (k / 'owner.json').unlink()


def own(k, owner):
    o = read(k / 'owner.json')
    if not o or o['owner'] != owner:
        raise Refused(f"{k.name} is not claimed by {owner} (owner: {o['owner'] if o else 'nobody'})")


def judged_files(work, frozen):
    """The hashes the judge would record for this work folder."""
    with tempfile.TemporaryDirectory(prefix='kachelofen-team-') as tmp:
        judge.build_clean(Path(work), Path(frozen), Path(tmp))
        return judge.tree_hashes(tmp)


def copy_task(src, *dests):
    """The frozen task files; the judge wants them in the work folder too."""
    for d in dests:
        for f in judge.FROZEN:
            if (src / f).is_file():
                shutil.copyfile(src / f, d / f)


def stages_passed(ev):
    return {s['stage'] for s in ev['stages'] if s['status'] == 'pass'}


def submit(team, owner, name, run):
    """Hand in a finished loop run: its last round must be a simulator pass
    for exactly the files in its work folder."""
    k, run = kernel(team, name), Path(run).resolve()
    own(k, owner)
    if state(k) in ('waiting', 'on-chip', 'accepted'):
        raise Refused(f'{name} is already {state(k)}')
    rounds = sorted((run / 'rounds').glob('[0-9][0-9]'))
    ev = read(rounds[-1] / 'evidence.json') if rounds else None
    if not ev:
        raise Refused(f'{run} has no evidence of a judged round')
    if ev['verdict'] != 'pass' or not {'static', 'sim'} <= stages_passed(ev):
        raise Refused(f"the last round is no pass with the static and sim stages "
                      f"(verdict {ev['verdict']}, passed: {sorted(stages_passed(ev))})")
    frozen, work = run / 'frozen', run / 'work'
    files = judged_files(work, frozen)
    if files != ev.get('files'):
        diff = sorted(n for n in files.keys() | ev.get('files', {}).keys()
                      if files.get(n) != ev.get('files', {}).get(n))
        raise Refused(f'changed after the simulator pass: {diff}')
    plan = judge.tree_hashes(read(k / 'plan.json')['task'])
    other = [n for n in judge.FROZEN if files.get(n) != plan.get(n)]
    if other:
        raise Refused(f'the run used other task files than the plan: {other}')
    old = last(k)
    sub = k / 'submissions' / f'{int(old.name) + 1 if old else 1:02d}'
    part = sub.with_name('.part')
    shutil.rmtree(part, ignore_errors=True)
    part.mkdir(parents=True)
    shutil.copytree(frozen, part / 'frozen')
    shutil.copytree(work / 'candidate', part / 'work' / 'candidate', ignore=judge.IGNORE)
    copy_task(frozen, part / 'work')
    shutil.copyfile(rounds[-1] / 'evidence.json', part / 'evidence.json')
    write(part / 'submit.json', {'owner': owner, 'run': str(run), 'files': files, 'time': now()})
    part.rename(sub)
    return sub


def stages_for(frozen):
    """On the chip: the checks again, and the speed if the task has a baseline."""
    st = ['static', 'host', 'device']
    return st + (['speed'] if (Path(frozen) / 'baseline.py').is_file() else [])


def batch(team, out):
    """Pack every waiting kernel, the judge and two controls into one tar."""
    goal(team)
    subs = [last(k) for k in kernels(team) if state(k) == 'waiting']
    if not subs:
        raise Refused('no kernel is waiting')
    out = Path(out)
    if out.exists():
        raise Refused(f'{out} exists')
    bid = f"{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}"
    top, items = f'kachelofen-batch-{bid}', []
    with tempfile.TemporaryDirectory(prefix='kachelofen-team-') as tmp:
        d = Path(tmp) / top
        for part in ('kachelofen', 'contrib', 'skill'):
            if (judge.ROOT / part).is_dir():
                shutil.copytree(judge.ROOT / part, d / 'judge' / part, ignore=judge.IGNORE)
        for name, task, cand, good in CONTROLS:
            src, dst = judge.ROOT / 'tasks' / task, d / 'kernels' / name
            (dst / 'frozen').mkdir(parents=True)
            shutil.copytree(src / cand, dst / 'work' / 'candidate', ignore=judge.IGNORE)
            copy_task(src, dst / 'frozen', dst / 'work')
            items.append({'id': name, 'control': good, 'stages': ['static', 'host', 'device'],
                          'files': judged_files(dst / 'work', dst / 'frozen')})
        for sub in subs:
            name = sub.parents[1].name
            files = judged_files(sub / 'work', sub / 'frozen')
            if files != read(sub / 'submit.json')['files']:
                raise Refused(f'{sub} changed after it was submitted')
            item = f'{name}-{sub.name}'
            for part in ('work', 'frozen'):
                shutil.copytree(sub / part, d / 'kernels' / item / part)
            items.append({'id': item, 'kernel': name, 'submission': sub.name,
                          'stages': stages_for(sub / 'frozen'), 'files': files})
        spec = {'batch': bid, 'time': now(), 'kachelofen': judge.__version__, 'items': items}
        write(d / 'batch.json', spec)
        with tarfile.open(out, 'x:gz') as t:
            t.add(d, top)
    write(Path(team) / 'batches' / f'{bid}.json', spec)
    for sub in subs:
        write(sub / 'batch.json', {'batch': bid})
    return {'batch': bid, 'tar': str(out), 'sha256': judge.sha256(out),
            'kernels': [i['id'] for i in items if 'kernel' in i]}


def run(folder, judge_cmd=None, say=print):
    """On the machine with the chip: judge every kernel of an unpacked batch.

    The controls run first. After a result that can leave the chip in a bad
    state, and at the end, the right control runs again; if it fails, the
    batch stops and the kernels since the last good control do not count.
    """
    folder = Path(folder).resolve()
    spec, res = read(folder / 'batch.json'), folder / 'results'
    if res.exists():
        raise Refused(f'{res} exists: one run per unpacked batch')
    res.mkdir()
    cmd = [str(judge_cmd)] if judge_cmd else [
        'bash', str(folder / 'judge' / 'contrib' / 'apptainer-judge.sh')]
    order = []

    def one(item, tag):
        kd, out = folder / 'kernels' / item['id'], res / tag
        out.mkdir()
        with open(out / 'judge.log', 'w') as log:
            subprocess.run(cmd + ['check', str(kd / 'work'), '--frozen', str(kd / 'frozen'),
                                  '--stages', ','.join(item['stages']),
                                  '--out', str(out / 'evidence.json')],
                           stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        ev = read(out / 'evidence.json')
        order.append({'id': item['id'], 'tag': tag, 'time': now()})
        write(res / 'order.json', {'batch': spec['batch'], 'runs': order})
        classes = sorted({f['class'] for f in ev['failures']}) if ev else ['env:judge']
        say(f"{now()} {tag}: {ev['verdict'] if ev else 'no evidence'} {' '.join(classes)}")
        return ev, classes

    right, wrong = [i for i in spec['items'] if 'control' in i]

    def healthy():
        n = sum(o['id'] == right['id'] for o in order) + 1
        ev, _ = one(right, f"{right['id']}-{n}")
        return bool(ev and ev['verdict'] == 'pass')

    ok = healthy()
    if ok:
        ev, classes = one(wrong, wrong['id'])
        ok = bool(ev and ev['verdict'] == 'fail' and not any(map(UNSURE.match, classes)))
    for item in [i for i in spec['items'] if 'kernel' in i] if ok else []:
        _, classes = one(item, item['id'])
        if any(map(UNSURE.match, classes)) and not healthy():
            ok = False
            break
    if ok and order[-1]['id'] != right['id']:
        ok = healthy()
    say(f"batch {spec['batch']} end: {'controls good' if ok else 'STOPPED, a control went wrong'}")
    return ok


def speed_summary(speed):
    """The speed numbers of a result: under load (the gate's value) first,
    unloaded beside it, and the energy per call of both arms in mJ."""
    load = speed.get('sustained') or {}
    mj = {a: (load.get(a) or {}).get('joule_per_call') for a in ('candidate', 'baseline')}
    mj = {a: None if v is None else v * 1e3 for a, v in mj.items()}
    return {'speedup': load.get('speedup', speed.get('speedup')),
            'speedup_unloaded': speed.get('speedup'),
            'speedup_cycles': load.get('speedup_cycles'),
            'mj_candidate': mj['candidate'], 'mj_baseline': mj['baseline'],
            'energy_ratio': (mj['candidate'] / mj['baseline']
                             if mj['candidate'] is not None and mj['baseline'] else None)}


def verdict(item, ev):
    """(state, classes) of one kernel from its chip evidence."""
    if not ev:
        return 'wrong', ['env:judge']
    if ev.get('files') != item['files']:
        raise Refused(f"{item['id']}: the chip judged other files than were packed")
    classes = sorted({f['class'] for f in ev['failures']})
    if ev['verdict'] == 'pass' and set(item['stages']) <= stages_passed(ev):
        return 'accepted', classes
    if classes and set(classes) <= {'speed:slower', 'speed:energy'}:
        return 'slow', classes
    if classes == ['speed:locked']:  # no result: it runs again in the next batch
        return 'waiting', classes
    return 'wrong', classes


def collect(team, folder):
    """Read a batch's results back. Kernels not covered by good controls on
    both sides go back to waiting."""
    folder = Path(folder)
    order = read(folder / 'results' / 'order.json')
    if not order:
        raise Refused(f'{folder} has no results/order.json')
    spec = read(Path(team) / 'batches' / f"{order['batch']}.json")
    if not spec:
        raise Refused(f"batch {order['batch']} was not packed from {team}")
    items = {i['id']: i for i in spec['items']}
    runs = [(items[o['id']], read(folder / 'results' / o['tag'] / 'evidence.json'))
            for o in order['runs']]

    def good(i, ev):
        return bool(ev and ev.get('files') == i['files'] and
                    ev['verdict'] == ('pass' if i['control'] else 'fail'))
    controls = [(n, good(i, ev)) for n, (i, ev) in enumerate(runs) if 'control' in i]
    caught = any(g for n, g in controls if not runs[n][0]['control'])
    done = {}
    for n, (item, ev) in enumerate(runs):
        if 'kernel' not in item:
            continue
        after = [g for m, g in controls if m > n]
        before = [g for m, g in controls if m < n]
        if caught and before and all(before) and after and after[0]:
            done[item['id']] = verdict(item, ev) + (ev,)
    out = []
    for item in [i for i in spec['items'] if 'kernel' in i]:
        sub = Path(team) / 'kernels' / item['kernel'] / 'submissions' / item['submission']
        if (sub / 'result.json').is_file():
            raise Refused(f"{item['id']} already has a result")
        if item['id'] not in done:
            out.append((item, 'waiting', ['no good control around it'], None))
        else:
            out.append((item, *done[item['id']]))
    for item, st, classes, ev in out:
        sub = Path(team) / 'kernels' / item['kernel'] / 'submissions' / item['submission']
        if st == 'waiting':
            (sub / 'batch.json').unlink(missing_ok=True)
            continue
        speed = next((s['metrics'] for s in ev['stages'] if s['stage'] == 'speed'), {}) if ev else {}
        if ev:
            write(sub / 'chip-evidence.json', ev)
        write(sub / 'result.json', {'state': st, 'classes': classes, 'batch': order['batch'],
                                    **speed_summary(speed), 'time': now()})
    return [(i['id'], st, classes) for i, st, classes, _ in out]


def measure(team, value, note):
    """Record a measured value of the goal's metric, e.g. of a whole step."""
    goal(team)
    if not note:
        raise Refused('a measured value needs a note that says where it comes from')
    with open(Path(team) / 'measured.jsonl', 'a') as f:
        f.write(json.dumps({'value': float(value), 'note': note, 'time': now()}) + '\n')


def status(team):
    g, p = goal(team), Path(team) / 'measured.jsonl'
    values = [json.loads(x) for x in p.read_text().splitlines()] if p.is_file() else []
    best = (max if g['want'] == 'max' else min)(values, key=lambda v: v['value'], default=None)
    reached = None
    if g['target'] is not None:
        reached = bool(best) and (best['value'] >= g['target'] if g['want'] == 'max'
                                  else best['value'] <= g['target'])
    rows = []
    for k in kernels(team):
        sub, plan, o = last(k), read(k / 'plan.json'), read(k / 'owner.json')
        r = read(sub / 'result.json') if sub else None
        rows.append({'name': k.name, 'gain': plan['gain'], 'state': state(k),
                     'owner': o['owner'] if o else None, 'submissions': int(sub.name) if sub else 0,
                     'speedup': r['speedup'] if r else None,
                     'mj': (r.get('mj_candidate'), r.get('mj_baseline')) if r else (None, None),
                     'classes': r['classes'] if r else []})
    return {'goal': g, 'best': best, 'reached': reached, 'kernels': rows}


def table(s):
    g = s['goal']
    want = f"target {g['target']:g}" if g['target'] is not None else \
        'as high as possible' if g['want'] == 'max' else 'as low as possible'
    best = f"{s['best']['value']:g} ({s['best']['note']})" if s['best'] else 'nothing measured yet'
    lines = [f"goal: {g['metric']}, {want}; best: {best}" + ('; REACHED' if s['reached'] else ''),
             f"{'kernel':28} {'gain':>6} {'state':9} {'owner':18} {'tries':>5} {'speed-up':>8} "
             f"{'mJ/call':>15}"]
    for r in s['kernels']:
        sp = f"{r['speedup']:.2f}x" if r['speedup'] else '-'
        c, b = r.get('mj', (None, None))
        mj = f"{c:.1f}/{b:.1f}" if c is not None and b is not None else '-'
        lines.append(f"{r['name']:28} {r['gain']:>6g} {r['state']:9} {r['owner'] or '-':18} "
                     f"{r['submissions']:>5} {sp:>8} {mj:>15} {' '.join(r['classes'])}".rstrip())
    return '\n'.join(lines)


def main(argv):
    import argparse
    p = argparse.ArgumentParser(prog='kachelofen team', description='Several sessions, one goal.')
    sub = p.add_subparsers(dest='cmd', required=True)

    def cmd(name, help, *args):
        c = sub.add_parser(name, help=help)
        c.add_argument('batch_folder' if name == 'run' else 'team')
        for a in args:
            a = dict(a)
            c.add_argument(*a.pop('n').split(), **a)
    who = {'n': '--owner', 'required': True, 'help': 'name of the session'}
    cmd('init', 'set the goal', {'n': '--metric', 'required': True},
        {'n': '--want', 'choices': ['max', 'min'], 'default': 'max'},
        {'n': '--target', 'type': float, 'help': 'a threshold; without it: as far as possible'})
    cmd('add', 'plan a kernel', {'n': 'name'}, {'n': '--task', 'required': True},
        {'n': '--gain', 'required': True, 'type': float, 'help': 'expected gain in the metric'},
        {'n': '--note', 'default': ''})
    cmd('claim', 'take the open kernel with the largest gain', who,
        {'n': 'name', 'nargs': '?'})
    cmd('release', 'give a kernel back', {'n': 'name'}, who)
    cmd('submit', 'hand in a loop run that passed the simulator', {'n': 'name'}, {'n': 'run'}, who)
    cmd('status', 'the goal and every kernel', {'n': '--json', 'action': 'store_true'})
    cmd('batch', 'pack all waiting kernels for the chip', {'n': '--out', 'required': True})
    cmd('run', 'on the chip machine: judge an unpacked batch',
        {'n': '--judge-cmd', 'help': 'default: the packed contained judge'})
    cmd('collect', 'read the results of a batch back', {'n': 'folder'})
    cmd('measure', 'record a measured value of the metric', {'n': 'value', 'type': float},
        {'n': '--note', 'required': True})
    a = p.parse_args(argv)
    try:
        if a.cmd == 'init':
            init(a.team, a.metric, a.want, a.target)
        elif a.cmd == 'add':
            add(a.team, a.name, a.task, a.gain, a.note)
        elif a.cmd == 'claim':
            got = claim(a.team, a.owner, a.name)
            print(json.dumps(got, indent=1) if got else 'no open kernel')
            return 0 if got else 1
        elif a.cmd == 'release':
            release(a.team, a.owner, a.name)
        elif a.cmd == 'submit':
            print(submit(a.team, a.owner, a.name, a.run))
        elif a.cmd == 'batch':
            print(json.dumps(batch(a.team, a.out), indent=1))
        elif a.cmd == 'run':
            return 0 if run(a.batch_folder, a.judge_cmd) else 1
        elif a.cmd == 'collect':
            for name, st, classes in collect(a.team, a.folder):
                print(f"{name}: {st} {' '.join(classes)}".rstrip())
        elif a.cmd == 'measure':
            measure(a.team, a.value, a.note)
        if a.cmd == 'status' and a.json:
            print(json.dumps(status(a.team), indent=1))
        elif a.cmd in ('init', 'add', 'status', 'collect', 'measure'):
            print(table(status(a.team)))
    except Refused as e:
        print(f'refused: {e}')
        return 2
    return 0
