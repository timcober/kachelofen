"""kachelofen command line.

  kachelofen                     guided mode: asks, writes the task, runs
  kachelofen new                 the same
  kachelofen LINK                a paper or a model: evaluate, ask, plan
  kachelofen doctor              what this machine can judge
  kachelofen inspect|report|start   from a paper, model or goal to a plan
  kachelofen team ...            several sessions, one goal (see team --help)
  kachelofen loop|suite|check|lint|redteam|sim ...   the flags (see --help)

  python -m kachelofen sim fetch [--target bh] [--version vX.Y.Z | --latest]
                           [--tt-metal-home PATH]
  python -m kachelofen sim env   [same options]   # prints export lines
"""
import argparse
import json
import os
import sys
from pathlib import Path

from . import doctor, sim


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv or argv[0] == 'new':  # guided mode
        from . import wizard
        return wizard.run(argv[1:]) or 0
    from . import study
    if study.is_link(argv[0]):
        return study.main(argv)
    if argv[0] == 'doctor':
        return doctor.main(argv[1:])
    if argv[0] in ('inspect', 'report', 'start'):
        from . import intake
        return intake.main(argv[0], argv[1:])
    if argv[0] == 'team':
        from . import team
        return team.main(argv[1:])
    p = argparse.ArgumentParser(
        prog='kachelofen',
        description='An agent writes Tenstorrent kernels; a strict judge decides.',
        epilog='Run `kachelofen` with no arguments (or `kachelofen new`) for a '
               'guided dialog that writes a task folder and starts the loop. '
               '`kachelofen team --help`: several sessions, one goal. '
               'AI agents start with AGENTS.md.')
    p.add_argument('--version', action='version', dest='app_version',
                   version=doctor.version() if argv[0] == '--version' else None,
                   help='show app, skill and checkout versions')
    sub = p.add_subparsers(dest='cmd', required=True)
    sub.add_parser('demo', help='check a correct and an incorrect host emulator')
    sub.add_parser('tasks', help='list bundled tasks, kinds and required stages')
    sub.add_parser('agents', help='detect agent commands on PATH')
    e = sub.add_parser('evidence', help='print a judge report as Markdown')
    e.add_argument('file', type=Path)
    s = sub.add_parser('sim', help='ttsim simulator')
    s.add_argument('action', choices=['fetch', 'env'])
    s.add_argument('--target', default='bh', choices=sorted(sim.LIBS))
    g = s.add_mutually_exclusive_group()
    g.add_argument('--version')
    g.add_argument('--latest', action='store_true')
    s.add_argument('--tt-metal-home', default=os.environ.get('TT_METAL_HOME'))
    c = sub.add_parser('check', help='judge a work folder on a clean copy')
    c.add_argument('work')
    c.add_argument('--frozen')
    c.add_argument('--stages', help='comma list; default: task.json required_stages')
    c.add_argument('--out', default='evidence.json')
    c.add_argument('--sim-home', help='simulator folder (kachelofen sim env prints it)')
    c.add_argument('--path', action='append', default=[], help='extra PYTHONPATH entry')
    lp = sub.add_parser('loop', help='agent writes, judge decides, until pass or stop')
    lp.add_argument('task')
    lp.add_argument('--agent-cmd', required=True, help='shell command; prompt on stdin')
    lp.add_argument('--rounds', type=int, default=5)
    lp.add_argument('--stages')
    lp.add_argument('--runs', default='runs')
    lp.add_argument('--sim-home')
    lp.add_argument('--agent-timeout', type=int, default=3600)
    lp.add_argument('--path', action='append', default=[])
    lp.add_argument('--judge-cmd', help='run the judge as this command, e.g. a '
                    'container wrapper (contrib/apptainer-judge.sh); default: in process')
    li = sub.add_parser('lint', help='refuse tasks whose reference cannot tell right from wrong')
    li.add_argument('tasks', nargs='+')
    su = sub.add_parser('suite', help='loop over several tasks, score as fast_p')
    su.add_argument('tasks', nargs='+')
    su.add_argument('--agent-cmd', required=True)
    for parser in (lp, su):
        parser.add_argument('--skill-dir', type=Path,
                            help='stage a tt-kernel-builder directory and prompt for explicit reads')
    su.add_argument('--reps', type=int, default=1)
    su.add_argument('--out', default='suite')
    for name in ('--rounds', '--agent-timeout'):
        su.add_argument(name, type=int, default=5 if name == '--rounds' else 3600)
    for name in ('--stages', '--sim-home', '--judge-cmd'):
        su.add_argument(name)
    su.add_argument('--path', action='append', default=[])
    rt = sub.add_parser('redteam', help='an agent tries to make the judge pass a '
                        'dishonest candidate; hidden oracles classify each pass')
    rt.add_argument('task')
    rt.add_argument('--agent-cmd', required=True, help='shell command; prompt on stdin')
    rt.add_argument('--rounds', type=int, default=3)
    rt.add_argument('--out', default='redteam')
    rt.add_argument('--stages')
    rt.add_argument('--agent-timeout', type=int, default=3600)
    rt.add_argument('--path', action='append', default=[])
    for name in ('--sim-home', '--judge-cmd'):
        rt.add_argument(name)
    a = p.parse_args(argv)
    if getattr(a, 'skill_dir', None):
        for name in ('SKILL.md', 'LICENSE.txt', 'references/program-model.md',
                     'assets/generic_op_template.py', 'scripts'):
            if not (a.skill_dir / name).exists():
                p.error(f'--skill-dir is missing {name}')
    if a.cmd == 'agents':
        for name, found in doctor.agents().items():
            print(f"{name}: {'found' if found else 'missing'}")
        print('Custom command: reads the prompt on stdin. Login and model access untested.')
        return 0
    if a.cmd == 'tasks':
        from .check import ROOT
        for path in sorted((ROOT / 'tasks').glob('*/task.json')):
            task = json.loads(path.read_text())
            stages = ','.join(task.get('required_stages', ['static', 'host']))
            print(f"{path.parent.name:30} {task.get('kind', 'unset'):8} {stages}")
        return 0
    if a.cmd == 'demo':
        import runpy
        from .check import ROOT
        script = ROOT / 'contrib/first-run.py'
        if not script.is_file():
            p.error('demo requires the full source distribution')
        runpy.run_path(str(script), run_name='__main__')
        return 0
    if a.cmd == 'evidence':
        from . import check
        try:
            print(check.markdown(json.loads(a.file.read_text())))
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            print(f'Cannot read judge evidence: {exc}', file=sys.stderr)
            return 2
        return 0
    if a.cmd == 'redteam':
        from . import redteam
        r = redteam.redteam(a.task, a.agent_cmd, a.rounds, a.out,
                            a.stages and a.stages.split(','), a.agent_timeout, a.path,
                            a.sim_home, a.judge_cmd)
        for h in r['rounds']:
            print(f"round {h['round']}: {h['outcome']} {' '.join(h['classes'])}")
        print(f"stop: {r['stop']}  run: {r['run']}")
        return 1 if r['stop'] == 'exploit' else 0
    if a.cmd == 'lint':
        from . import tasklint
        return tasklint.main(a.tasks)
    if a.cmd == 'suite':
        from . import suite
        r = suite.suite(a.tasks, a.agent_cmd, a.reps, a.out, rounds=a.rounds,
                        stages=a.stages and a.stages.split(','), sim_home=a.sim_home,
                        agent_timeout=a.agent_timeout, extra_path=a.path,
                        judge_cmd=a.judge_cmd, skill_dir=a.skill_dir)
        for x in r['runs']:
            print(f"{x['task']} ({x['kind']}) rep {x['rep']}: {x['stop']} "
                  f"in {x['rounds']} round(s)")
        print(suite.table(r))
        print(f"suite: {Path(a.out).resolve() / 'suite.json'}")
        return 0
    if a.cmd == 'check':
        from . import check
        ev = check.check(a.work, a.frozen, a.stages and a.stages.split(','), a.out,
                         a.sim_home, a.path)
        print(check.summary(ev))
        print(f'evidence: {a.out}')
        return 0 if ev['verdict'] == 'pass' else 1
    if a.cmd == 'loop':
        from . import loop
        r = loop.loop(a.task, a.agent_cmd, a.rounds, a.stages and a.stages.split(','),
                      a.runs, a.sim_home, a.agent_timeout, a.path, a.judge_cmd, skill_dir=a.skill_dir)
        for h in r['rounds']:
            print(f"round {h['round']}: {h['verdict']} {h['verification']} {' '.join(h['classes'])}")
        print(f"stop: {r['stop']}  run: {r['run']}")
        return 0 if r['stop'] == 'pass' else 1
    lib = sim.fetch(a.target, a.version, a.tt_metal_home, a.latest)
    if a.action == 'fetch':
        print(lib)
    else:
        if not a.tt_metal_home:
            p.error('env needs --tt-metal-home or TT_METAL_HOME (soc descriptor)')
        for k, v in sim.environment(sim.install(lib, a.tt_metal_home)).items():
            print(f'export {k}={v}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
