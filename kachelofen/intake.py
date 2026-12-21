"""From a request to a plan: a paper, a model, a kernel or a goal.

An agent (or a person) reads the source. This module does the parts that
must not depend on the reader: the facts of a model, the checks on the
evaluation, the arithmetic of what it can gain, the report to the user, and
the rule that nothing starts while a question to the user is open.

  inspect    facts of a model from its config (folder, file, or model id)
  report     check an evaluation (proposal.json) and print it for the user
  start      after the user's answers: set the goal and plan the kernels
"""
import json
import re
import urllib.request
from pathlib import Path

from . import check as judge, team

KINDS = ('paper', 'model', 'kernel', 'goal')
VERDICTS = {'go': 'can be done', 'change': 'can be done with changes', 'no': 'not worth doing or not possible'}
# the ladder of the skill: take the lowest rung that is enough
RUNGS = {'op': 'an existing op does it', 'config': 'an existing op, configured better',
         'composite': 'several existing ops', 'patch': 'a changed stock kernel',
         'kernel': 'a new kernel'}
BUILD = ('patch', 'kernel')
BASIS = ('measured', 'calculated', 'guess')
EXAMPLE = {
    'source': {'kind': 'paper', 'ref': 'title and link', 'read': ['3 Method', 'Appendix B']},
    'summary': 'One or two sentences: what it is and what it needs.',
    'goal': {'metric': 'train step speed-up', 'want': 'max', 'target': None},
    'machine': {'arch': 'blackhole', 'chips': 1},
    'verdict': 'go', 'why': 'The reason for the verdict.',
    'components': [{
        'name': 'gated-scan', 'what': 'y_t = g_t * y_(t-1) + x_t over the sequence',
        'rung': 'kernel', 'why': 'no op keeps the state in FP32 over the sequence',
        'evidence': 'file and line, doc page or section that shows it',
        'required': False, 'share': 0.3, 'share_basis': 'guess', 'speedup': 4.0,
        'task': None}],
    'unclear': [{'what': 'The paper does not give the init of g.',
                 'assume': 'ones, as in the authors\' code'}],
    'risks': ['What can make this fail.'],
    'questions': [{'ask': 'Training or inference only?', 'default': 'training', 'answer': None}]}


def fetch(url, limit=4 << 20):
    req = urllib.request.Request(url, headers={'User-Agent': 'kachelofen'})
    with urllib.request.urlopen(req, timeout=30) as r:
        data = r.read(limit + 1)
    if len(data) > limit:
        raise team.Refused(f'{url} is larger than {limit} bytes')
    return data


def model_files(ref, get=fetch):
    """(config, bytes of the weights or None) of a folder, a file or a model id."""
    p = Path(ref)
    if p.is_file():
        return json.loads(p.read_text()), None
    if p.is_dir():
        idx = p / 'model.safetensors.index.json'
        size = json.loads(idx.read_text())['metadata']['total_size'] if idx.is_file() else None
        return json.loads((p / 'config.json').read_text()), size
    m = re.fullmatch(r'(?:https?://huggingface\.co/)?([\w.-]+/[\w.-]+?)(?:/(?:tree|blob)/.*)?/?', ref)
    if not m:
        raise team.Refused(f'{ref!r} is no folder, no config file and no model id')
    base = f'https://huggingface.co/{m[1]}/resolve/main/'
    try:
        config = json.loads(get(base + 'config.json'))
    except OSError as e:
        raise team.Refused(f'no config.json for {m[1]}: {e}') from None
    try:
        size = json.loads(get(base + 'model.safetensors.index.json'))['metadata']['total_size']
    except (OSError, KeyError, ValueError):
        size = None  # one-file models have no index
    return config, size


BYTES = {'bfloat16': 2, 'float16': 2, 'float32': 4}
# what a plain decoder has; everything else in a config is worth a look
PLAIN = re.compile(r'^_|^(architectures|model_type|transformers_version|(torch_)?dtype|use_cache|'
                   r'(bos|eos|pad)_token_id|hidden_size|intermediate_size|num_hidden_layers|'
                   r'num_attention_heads|num_key_value_heads|head_dim|vocab_size|hidden_act|rms_norm_eps|'
                   r'layer_norm_eps(ilon)?|max_position_embeddings|rope_theta|rope_scaling|rope_parameters|'
                   r'attention_bias|attention_dropout|mlp_bias|initializer_range|tie_word_embeddings|'
                   r'max_window_layers|pretraining_tp)$')


def inspect(ref, get=fetch):
    """What a config states. Estimates are marked; nothing is guessed silently."""
    config, size = model_files(ref, get)
    c = config.get('text_config', config)
    f = {'ref': ref, 'model_type': c.get('model_type'), 'architectures': config.get('architectures')}
    for k in ('num_hidden_layers', 'hidden_size', 'intermediate_size', 'num_attention_heads',
              'num_key_value_heads', 'head_dim', 'vocab_size', 'hidden_act'):
        f[k] = c.get(k)
    special = {k: v for k, v in c.items()
               if not PLAIN.match(k) and v not in (None, False, [], {}) and
               not (k in ('sliding_window',) and not c.get('use_sliding_window', True))}
    if isinstance(special.get('layer_types'), list):
        kinds = special['layer_types']
        special['layer_types'] = {x: kinds.count(x) for x in sorted(set(kinds))}
        if set(kinds) == {'full_attention'}:
            del special['layer_types']
    f['look_at'] = special
    dtype = c.get('dtype') or c.get('torch_dtype') or config.get('torch_dtype')
    need = ('num_hidden_layers', 'hidden_size', 'intermediate_size', 'num_attention_heads', 'vocab_size')
    if size and dtype in BYTES:
        f['parameters'], f['parameters_from'] = size // BYTES[dtype], f'weight files, {dtype}'
    elif all(c.get(k) for k in need) and not special:
        h, ff = c['hidden_size'], c['intermediate_size']
        hd = c.get('head_dim') or h // c['num_attention_heads']
        q, kv = hd * c['num_attention_heads'], hd * (c.get('num_key_value_heads') or c['num_attention_heads'])
        n = c['num_hidden_layers'] * (2 * h * q + 2 * h * kv + 3 * h * ff)
        n += c['vocab_size'] * h * (1 if c.get('tie_word_embeddings') else 2)
        f['parameters'], f['parameters_from'] = n, 'calculated for a plain decoder with a gated MLP, no norms or biases'
    else:
        f['parameters'], f['parameters_from'] = None, 'unknown: no weight index, and the config is no plain decoder'
    if f['parameters']:
        gib = f['parameters'] / 2**30
        f['gib'] = {'weights BF16': round(2 * gib, 1),
                    'training, BF16 weights and FP32 gradient and two moments': round(14 * gib, 1)}
    return f


def facts(f):
    keys = [k for k in f if k not in ('look_at', 'gib', 'parameters', 'parameters_from', 'ref')]
    lines = [f"model: {f['ref']}"] + [f'  {k}: {f[k]}' for k in keys if f[k] is not None]
    n = f['parameters']
    lines.append(f"  parameters: {f'{n / 1e9:.2f} billion' if n else 'unknown'} ({f['parameters_from']})")
    lines += [f'  {k}: {v} GiB over all chips, without activations' for k, v in f.get('gib', {}).items()]
    lines.append('  not part of a plain decoder, read these first:' if f['look_at'] else
                 '  nothing in the config differs from a plain decoder')
    return '\n'.join(lines + [f'    {k}: {v}' for k, v in f['look_at'].items()])


def gain(c):
    """Share of the whole that this component can save at most (Amdahl)."""
    return c['share'] * (1 - 1 / c['speedup']) if c.get('share') and c.get('speedup') else 0.0


def problems(p):
    """What is missing or contradictory in an evaluation."""
    out = []

    def need(ok, msg):
        if not ok:
            out.append(msg)
    src = p.get('source') or {}
    need(src.get('kind') in KINDS, f'source.kind must be one of {KINDS}')
    need(src.get('ref'), 'source.ref is missing')
    need(src.get('read'), 'source.read is empty: name the sections or files that were read')
    if src.get('kind') == 'paper':
        need([r for r in src.get('read') or [] if 'abstract' not in r.lower()],
             'only the abstract was read: read the method before you judge it')
    need(p.get('verdict') in VERDICTS, f'verdict must be one of {tuple(VERDICTS)}')
    need(p.get('summary'), 'summary is missing')
    need(p.get('why'), 'why is missing: the user needs the reason for the verdict')
    g = p.get('goal') or {}
    need(g.get('metric') and g.get('want') in ('max', 'min'), 'goal needs a metric and want (max or min)')
    comps = p.get('components') or []
    need(comps or p.get('verdict') == 'no', 'no components: name the parts that this needs')
    names = [c.get('name') for c in comps]
    need(len(set(names)) == len(names), 'two components have the same name')
    for c in comps:
        n = c.get('name') or '?'
        need(team.NAME.fullmatch(n), f'component {n!r}: name with a-z, 0-9 and -')
        need(c.get('rung') in RUNGS, f'{n}: rung must be one of {tuple(RUNGS)}')
        need(c.get('evidence'), f'{n}: evidence is missing (file and line, doc page, or section)')
        need(c.get('what') and c.get('why'), f'{n}: what and why are missing')
        share, sp = c.get('share'), c.get('speedup')
        if share is not None:
            need(0 < share <= 1, f'{n}: share must be in (0, 1]')
            need(c.get('share_basis') in BASIS, f'{n}: share_basis must be one of {BASIS}')
        if sp is not None:
            need(sp > 1, f'{n}: speedup must be above 1')
        if c.get('rung') in BUILD and not c.get('required'):
            need(share and sp, f'{n}: to build it, give its share of the whole and the speed-up '
                               'bound, or set required (nothing runs without it)')
    total = sum(c.get('share') or 0 for c in comps)
    need(total <= 1.0001, f'the shares add up to {total:.2f}, more than the whole')
    for u in p.get('unclear') or []:
        need(u.get('what') and u.get('assume'), 'each unclear point needs what and assume')
    for q in p.get('questions') or []:
        need(q.get('ask') and 'default' in q, 'each question needs ask and default')
    return out


def warnings(p):
    out = []
    for c in p['components']:
        if c['rung'] in BUILD and not c.get('required') and gain(c) < 0.02:
            out.append(f"{c['name']} can save at most {100 * gain(c):.1f} % of the whole: is it worth a kernel?")
        if c.get('share_basis') == 'guess':
            out.append(f"the share of {c['name']} is a guess: measure it before you build")
    return out


def report(p):
    """The evaluation as the user reads it: verdict first, questions last."""
    bad = problems(p)
    if bad:
        raise team.Refused('the evaluation is not complete:\n  - ' + '\n  - '.join(bad))
    g, m = p['goal'], p.get('machine') or {}
    target = f"target {g['target']:g}" if g.get('target') is not None else 'as far as possible'
    lines = [f"# {VERDICTS[p['verdict']].capitalize()}", '', p['summary'], '', p['why'], '',
             f"- Source: {p['source']['ref']} (read: {', '.join(p['source']['read'])})",
             f"- Goal: {g['metric']}, {target}",
             f"- Machine: {m.get('chips', '?')} chip(s), {m.get('arch', 'architecture unknown')}", '']
    if p['components']:
        lines += ['## What it needs', '', '| Part | How | Saves at most | Why |', '|---|---|---|---|']
        for c in sorted(p['components'], key=lambda c: (not c.get('required'), -gain(c))):
            s = 'needed to run' if c.get('required') else f'{100 * gain(c):.0f} % ({c["share_basis"]})' if gain(c) else '-'
            lines.append(f"| {c['name']} | {RUNGS[c['rung']]} | {s} | {c['why']} |")
        saved = sum(map(gain, p['components']))
        if saved:
            lines += ['', f'All parts together: at most {1 / (1 - saved):.2f}x as fast, if every part reaches its bound.'
                      if saved < 1 else '']
        lines.append('')
    for title, rows in (('Not clear in the source', [f"{u['what']} Assumed: {u['assume']}" for u in p.get('unclear') or []]),
                        ('Risks', p.get('risks') or []), ('Please note', warnings(p))):
        if rows:
            lines += [f'## {title}', ''] + [f'- {r}' for r in rows] + ['']
    asks = open_questions(p)
    if asks:
        lines += ['## Questions for you', ''] + [
            f"{i}. {q['ask']} (suggested: {q['default']})" for i, q in enumerate(asks, 1)] + ['']
    return '\n'.join(lines)


def open_questions(p):
    return [q for q in p.get('questions') or [] if q.get('answer') in (None, '')]


def start(path, folder):
    """Set the goal and plan every part that must be built."""
    p = json.loads(Path(path).read_text())
    report(p)  # refuses an incomplete evaluation
    if p['verdict'] == 'no':
        raise team.Refused('the verdict is no: change the evaluation first')
    asks = open_questions(p)
    if asks:
        raise team.Refused('ask the user first and write the answers into the file:\n  - ' +
                           '\n  - '.join(q['ask'] for q in asks))
    if not p.get('agreed'):
        raise team.Refused('show the report to the user; when they agree, set "agreed" to what they said')
    build = [c for c in p['components'] if c['rung'] in BUILD]
    from . import tasklint
    base = Path(path).resolve().parent
    tasks = {}
    for c in build:
        t = base / c['task'] if c.get('task') else None
        if not t or not (t / 'task.json').is_file():
            raise team.Refused(f"{c['name']}: write its task folder first and name it in `task`")
        found = tasklint.lint(t)
        if found:
            raise team.Refused(f"{c['name']}: the task cannot tell right from wrong:\n  - " +
                               '\n  - '.join(map(str, found)))
        tasks[c['name']] = t
    team.init(folder, p['goal']['metric'], p['goal']['want'], p['goal'].get('target'))
    for c in build:  # gain in percent of the whole; a required part comes first
        team.add(folder, c['name'], tasks[c['name']], 100.0 if c.get('required') else round(100 * gain(c), 2), c['what'])
    team.write(Path(folder) / 'proposal.json', p)
    return [c['name'] for c in build]


def main(cmd, argv):
    import argparse
    ap = argparse.ArgumentParser(prog=f'kachelofen {cmd}')
    if cmd == 'inspect':
        ap.add_argument('model', help='model id or link on huggingface.co, a folder, or a config.json')
        ap.add_argument('--json', action='store_true')
    elif cmd == 'report':
        ap.add_argument('proposal', nargs='?')
        ap.add_argument('--example', action='store_true', help='print an example proposal.json')
    else:
        ap.add_argument('proposal')
        ap.add_argument('team', help='new folder for the goal and the kernels')
    a = ap.parse_args(argv)
    try:
        if cmd == 'inspect':
            f = inspect(a.model)
            print(json.dumps(f, indent=1) if a.json else facts(f))
        elif cmd == 'report':
            if a.example or not a.proposal:
                print(json.dumps(EXAMPLE, indent=1))
            else:
                print(report(json.loads(Path(a.proposal).read_text())))
        else:
            names = start(a.proposal, a.team)
            print(f"goal set in {a.team}; to build: {', '.join(names) or 'nothing'}")
            print(team.table(team.status(a.team)))
    except team.Refused as e:
        print(f'refused: {e}')
        return 2
    return 0
