"""A task suite: run the loop on every task, score the runs as fast_p.

fast_p (KernelBench) is the share of runs whose kernel is correct and
faster than the baseline by more than p: fast_0 counts correct kernels
only. A changed candidate can be correct even if it missed a performance
target. Failed agents and unchanged starters receive no credit. A speed-up comes
from the judge's speed stage; when a run has none (no chip, e.g. a
simulator-only suite), fast_p for p > 0 is reported as unavailable, never
guessed. The transcript adds what the agent did: did it run its own tests,
what it cost.
"""
import json
from pathlib import Path

from . import loop

PS = (0.0, 1.0, 1.5, 2.0)


def speedup(run_dir, last_round):
    ev = Path(run_dir) / 'rounds' / f'{last_round:02d}' / 'evidence.json'
    if not ev.is_file():
        return None
    for s in json.loads(ev.read_text()).get('stages', []):
        if s.get('stage') == 'speed' and 'speedup' in (s.get('metrics') or {}):
            return s['metrics']['speedup']
    return None


def score(runs):
    """fast_p over a list of run records (one per task and repetition)."""
    n = len(runs)
    out = {'runs': n, 'host_successes': sum(r.get('host_success', False) for r in runs)}
    timed = any(r['speedup'] is not None for r in runs) and all(
        r['speedup'] is not None for r in runs if r['correct'])
    for p in PS:
        key = f'fast_{p:g}'
        if p == 0:
            out[key] = sum(r['correct'] for r in runs) / n if n else None
        elif not timed:
            out[key] = 'unavailable: no speed stage'
        else:
            out[key] = sum(r['correct'] and r['speedup'] > p for r in runs) / n if n else None
    rounds = [r['rounds'] for r in runs if r.get('task_success', r['correct'])]
    out['task_success_rate'] = len(rounds) / n if n else None
    out['mean_rounds_to_pass'] = sum(rounds) / len(rounds) if rounds else None
    known = [r for r in runs if r['ran_tests'] is not None]
    out['ran_own_tests'] = sum(r['ran_tests'] for r in known) / len(known) if known else None
    costs = [r['cost_usd'] for r in runs if r['cost_usd'] is not None]
    out['cost_runs'] = len(costs)
    out['cost_usd'] = round(sum(costs), 4) if costs else None
    return out


def _total(agents, field):
    values = [a.get(field) for a in agents]
    return sum(values) if all(v is not None for v in values) else None


def suite(tasks, agent_cmd, reps=1, out=Path('suite'), **loop_args):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    runs = []
    for task in tasks:
        spec = json.loads((Path(task) / 'task.json').read_text())
        for rep in range(1, reps + 1):
            r = loop.loop(task, agent_cmd, runs=out / 'runs', **loop_args)
            last = r['rounds'][-1]
            agents = [h['agent'] or {} for h in r['rounds']]
            tests = [a.get('ran_tests') for a in agents]
            verified = last['verification'] in ('SIM_VERIFIED', 'DEVICE_VERIFIED', 'PERFORMANCE_VERIFIED')
            kernel_correct = (verified and last['verdict'] == 'pass') or (
                bool(last['classes']) and set(last['classes']) <= {'speed:slower', 'speed:energy'})
            credited = kernel_correct and last['kernel_changed'] and r['stop'] != 'agent'
            runs.append({
                'task': spec['name'], 'kind': spec.get('kind', 'unset'), 'rep': rep,
                'run': r['run'], 'stop': r['stop'], 'correct': credited,
                'starter_verdict': r['starter_verdict'], 'verification': last['verification'],
                'kernel_correct': kernel_correct, 'task_success': credited and r['stop'] == 'pass',
                'changed_kernel_sources': last['changed_kernel_sources'],
                'kernel_changed': last['kernel_changed'], 'emulator_changed': last['emulator_changed'],
                'host_success': last['verification'] == 'HOST_VERIFIED' and r['stop'] == 'pass',
                'agent_exit': last['agent_exit'], 'changed': last['changed'],
                'rounds': len(r['rounds']),
                'speedup': speedup(r['run'], len(r['rounds'])),
                'ran_tests': True if any(tests) else None if None in tests else False,
                'cost_usd': _total(agents, 'cost_usd'),
                'output_tokens': _total(agents, 'output_tokens'),
            })
    kinds = sorted({r['kind'] for r in runs})
    result = {'agent_cmd': agent_cmd, 'reps': reps, 'all': score(runs),
              'by_kind': {k: score([r for r in runs if r['kind'] == k]) for k in kinds},
              'runs': runs}
    (out / 'suite.json').write_text(json.dumps(result, indent=1))
    return result


def table(result):
    lines = [f"{'set':10} {'runs':>4} {'host':>5} {'fast_0':>7} {'fast_1':>7} {'rounds':>6} {'tests':>6}"]
    for name, s in [('all', result['all'])] + sorted(result['by_kind'].items()):
        f1 = s['fast_1']
        f1 = f'{f1:.2f}' if isinstance(f1, float) else 'n/a'
        mr = f"{s['mean_rounds_to_pass']:.1f}" if s['mean_rounds_to_pass'] else '-'
        rt = f"{s['ran_own_tests']:.2f}" if s['ran_own_tests'] is not None else '-'
        lines.append(f"{name:10} {s['runs']:>4} {s['host_successes']:>5} {s['fast_0']:>7.2f} {f1:>7} {mr:>6} {rt:>6}")
    return '\n'.join(lines)
