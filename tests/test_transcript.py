"""Transcript parsing with synthetic agent events."""
import json
from pathlib import Path

from kachelofen import transcript

FIX = Path(__file__).parent / 'fixtures' / 'agent-stream.jsonl'


def test_claude_log_facts():
    s = transcript.summarize(FIX, allowed=['/runs/task-1'])
    assert s['finished'] and s['turns'] == 5 and s['model'] == 'example-model'
    assert s['tokens']['output'] == 100 and s['cost_usd'] == 0.25
    assert s['skills'] == ['tt-kernel-builder']
    assert not s['ran_code'] and not s['ran_tests']
    assert s['refused'] == 2 and s['errors'] == 2
    assert any(not c['ok'] and 'pytest' in c['command'] for c in s['commands'])
    out = {o['path'] for o in s['outside']}
    assert '/home/user' in out and not any(p.startswith('/runs/task-1/') for p in out)
    assert not any('/.claude/skills/' in p for p in out)


def test_ran_tests_when_a_pytest_call_succeeds(tmp_path):
    log = tmp_path / 'a.log'
    ev = [{'type': 'assistant', 'message': {'content': [
              {'type': 'tool_use', 'id': 'u1', 'name': 'Bash',
               'input': {'command': 'cd candidate && python -m pytest -q tests'}}]}},
          {'type': 'user', 'message': {'content': [
              {'type': 'tool_result', 'tool_use_id': 'u1', 'content': '3 passed'}]}}]
    log.write_text('\n'.join(json.dumps(e) for e in ev) + '\nnot json\n')
    s = transcript.summarize(log)
    assert s['ran_code'] and s['ran_tests'] and s['outside'] == [] and not s['finished']


def test_plain_text_log_is_not_stream_json(tmp_path):
    log = tmp_path / 'a.log'
    log.write_text('I fixed the kernel.\n')
    s = transcript.summarize(log)
    assert s['events'] == 0 and not s['ran_tests']
    assert transcript.brief(s)['output_tokens'] is None


def test_codex_jsonl(tmp_path):
    log = tmp_path / 'agent.log'
    cmd = {'type': 'command_execution', 'command': '/bin/bash -lc "python3 -m pytest -q"'}
    events = [{'type': 'thread.started'}, {'type': 'turn.started'},
              {'type': 'item.started', 'item': cmd},
              {'type': 'item.completed', 'item': dict(cmd, status='completed', exit_code=0)},
              {'type': 'item.completed', 'item': dict(cmd, status='failed', exit_code=1)},
              {'type': 'turn.completed', 'usage': {'input_tokens': 100, 'cached_input_tokens': 4,
                                                   'output_tokens': 42, 'reasoning_output_tokens': 12}}]
    log.write_text('warning\n' + '\n'.join(map(json.dumps, events)))
    s = transcript.summarize(log)
    assert s['provider'] == 'codex' and s['finished'] and s['turns'] == 1
    assert s['tokens']['cache_read'] == 4 and s['tokens']['reasoning'] == 12
    assert s['tokens']['output'] == 42 and s['cost_usd'] is None
    assert s['ran_tests'] and s['ran_code'] and s['errors'] == 1
    assert [c['ok'] for c in s['commands']] == [True, False]
    log.write_text('{"type":"turn.failed","error":{"message":"failed"}}')
    s = transcript.summarize(log)
    assert s['failed'] and not s['finished']
    log.write_text('{"type":"unknown"}')
    assert transcript.summarize(log)['events'] == 0
