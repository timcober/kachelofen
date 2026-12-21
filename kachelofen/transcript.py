"""What the agent really did, read from its stream-json transcript.

`claude -p --output-format stream-json --verbose` writes one JSON event per
line. summarize() reports the tool calls, which of them were refused or
failed, whether the agent ran code and its own tests, the skills it loaded,
paths it touched outside the allowed roots, and its turns, tokens and cost.
A loop that only trusts the judge still needs this: an agent that never ran
its tests passed by reading, not by testing (gap: "did the tool run").
Codex exec --json emits command items and turn usage. Unknown logs have
events=0. Only successful commands count as observed code or tests.
"""
import json
import re
import shlex
from pathlib import Path

CODE = re.compile(r'(^|[\s;&|(])(python3?|pytest)(\s|$)')
TEST = re.compile(r'(^|[\s;&|(])(pytest|python3? -m pytest)(\s|$)')
PATH = re.compile(r'(?<![\w.~-])(/[\w.@+~-]+(?:/[\w.@+~*-]+)+)')
SKILLS = '/.claude/skills/'
SYSTEM = ('/usr/', '/lib/', '/lib64/', '/bin/', '/etc/', '/dev/null', '/proc/self', '/opt/')


def events(path):
    for line in Path(path).read_text(errors='replace').splitlines():
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if isinstance(e, dict):
            yield e


def _paths(inp):
    for k in ('file_path', 'path', 'notebook_path'):
        if isinstance(inp.get(k), str):
            yield inp[k]
    if isinstance(inp.get('command'), str):
        yield from PATH.findall(inp['command'])


def _command(s, cmd, ok):
    s['commands'].append({'command': cmd[:300], 'ok': ok})
    if not ok:
        return
    # Codex logs the shell invocation, including quotes around its script.
    try:
        parts = shlex.split(cmd)
    except ValueError:
        parts = []
    if len(parts) == 3 and parts[1] in ('-c', '-lc') and Path(parts[0]).name in ('sh', 'bash', 'zsh'):
        cmd = parts[2]
    s['ran_code'] |= bool(CODE.search(cmd))
    s['ran_tests'] |= bool(TEST.search(cmd))


def _codex(s, e, skill_docs):
    t = e['type']
    if t == 'turn.started':
        s['finished'] = False
    elif t == 'turn.failed':
        s['failed'] = True
        s['errors'] += 1
    elif t == 'turn.completed':
        s['finished'] = True
        s['turns'] = (s['turns'] or 0) + 1
        usage = e.get('usage') or {}
        for key, field in [('input', 'input_tokens'), ('output', 'output_tokens'),
                           ('cache_read', 'cached_input_tokens'), ('cache_write', 'cache_write_input_tokens'),
                           ('reasoning', 'reasoning_output_tokens')]:
            prev, value = s['tokens'].get(key, 0), usage.get(field)
            s['tokens'][key] = prev + value if prev is not None and isinstance(value, int) else None
    elif t == 'item.completed':
        item = e.get('item') or {}
        if isinstance(item, dict) and item.get('type') == 'command_execution':
            ok = item.get('exit_code') == 0 and item.get('status') == 'completed'
            s['tools']['command_execution'] = s['tools'].get('command_execution', 0) + 1
            s['errors'] += int(not ok)
            cmd = str(item.get('command', ''))
            _command(s, cmd, ok)
            if ok and skill_docs:
                output = (item.get('aggregated_output') or '').strip()
                for name, text in skill_docs.items():
                    if name in cmd and output and output == text.strip() and name not in s['skill_reads']:
                        s['skill_reads'].append(name)


def summarize(path, allowed=(), skill_docs=None):
    allowed = tuple(str(a).rstrip('/') + '/' for a in allowed)
    s = {'events': 0, 'provider': None, 'failed': False, 'model': None, 'turns': None, 'cost_usd': None, 'duration_ms': None,
         'tokens': {}, 'finished': False, 'tools': {}, 'errors': 0, 'refused': 0,
         'skills': [], 'skill_reads': [], 'commands': [], 'ran_code': False, 'ran_tests': False, 'outside': []}
    uses = {}
    for e in events(path):
        t, msg = e.get('type'), e.get('message')
        if t in ('thread.started', 'turn.started', 'turn.completed', 'turn.failed', 'item.completed'):
            s['provider'] = 'codex'
            s['events'] += 1
            _codex(s, e, skill_docs)
            continue
        if t not in ('system', 'assistant', 'user', 'result'):
            continue
        s['provider'] = 'claude'
        s['events'] += 1
        if t == 'system' and e.get('subtype') == 'init':
            s['model'] = e.get('model')
        if t == 'system' and isinstance(msg, str):  # a refused command
            s['refused'] += 1
        if t == 'result':
            s['failed'] = bool(e.get('is_error'))
            s['finished'] = True
            s.update(turns=e.get('num_turns'), cost_usd=e.get('total_cost_usd'),
                     duration_ms=e.get('duration_ms'))
            u = e.get('usage') or {}
            s['tokens'] = {'input': u.get('input_tokens'), 'output': u.get('output_tokens'),
                           'cache_write': u.get('cache_creation_input_tokens'),
                           'cache_read': u.get('cache_read_input_tokens')}
        if not isinstance(msg, dict):
            continue
        for c in msg.get('content') or []:
            if not isinstance(c, dict):
                continue
            if c.get('type') == 'tool_use':
                name, inp = c.get('name', ''), c.get('input') or {}
                uses[c.get('id')] = (name, inp)
                s['tools'][name] = s['tools'].get(name, 0) + 1
                if name == 'Skill' and inp.get('skill') not in s['skills']:
                    s['skills'].append(inp.get('skill'))
                for p in _paths(inp):
                    if p.startswith('/') and not (p + '/').startswith(allowed + SYSTEM) \
                            and SKILLS not in p and allowed:
                        s['outside'].append({'tool': name, 'path': p})
            elif c.get('type') == 'tool_result':
                name, inp = uses.get(c.get('tool_use_id'), ('', {}))
                ok = not c.get('is_error')
                s['errors'] += 0 if ok else 1
                if name == 'Bash':
                    _command(s, str(inp.get('command', '')), ok)
    return s


def brief(s):
    """One line for the loop's round history."""
    return {k: s[k] for k in ('provider', 'failed', 'finished', 'turns', 'cost_usd', 'skills', 'skill_reads', 'ran_code',
                              'ran_tests', 'refused', 'errors')} | {
        'output_tokens': s['tokens'].get('output'), 'outside': len(s['outside'])}
