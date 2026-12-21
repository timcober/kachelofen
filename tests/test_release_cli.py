import json

from kachelofen import __version__, check, doctor
from kachelofen.__main__ import main


def test_discovery(capsys, monkeypatch):
    import pytest
    with pytest.raises(SystemExit) as exit_info:
        main(['--version'])
    assert exit_info.value.code == 0
    version = capsys.readouterr().out
    assert __version__ in version and 'tt-kernel-builder 0.4.1' in version
    monkeypatch.setattr(doctor.shutil, 'which', lambda name: '/bin/codex' if name == 'codex' else None)
    assert main(['agents']) == 0
    agents = capsys.readouterr().out
    assert 'codex: found' in agents and 'claude: missing' in agents
    assert main(['doctor', '--json']) == 0
    info = json.loads(capsys.readouterr().out)
    assert info['agents'] == {'codex': True, 'claude': False}
    assert info['demo_available']
    assert main(['tasks']) == 0
    tasks = capsys.readouterr().out
    assert 'sigmoid-gate' in tasks and 'square-sum' in tasks
    assert len(tasks.splitlines()) == len(list((check.ROOT / 'tasks').glob('*/task.json')))


def test_evidence_markdown(tmp_path, capsys):
    report = tmp_path / 'evidence.json'
    check.check(check.ROOT / 'tasks/square-eltwise', stages=['static', 'host'], out=report)
    assert main(['evidence', str(report)]) == 0
    md = capsys.readouterr().out
    assert 'HOST_VERIFIED' in md and 'square-eltwise' in md
    assert 'rel_l2' in md and 'y/0' in md
    assert str(check.ROOT) not in md
    report.write_text('{}')
    assert main(['evidence', str(report)]) == 2


def test_doctor_excludes_chip_in_simulator_shell(monkeypatch):
    monkeypatch.setenv('TT_METAL_SIMULATOR_HOME', '/sim')
    info = doctor.look(ttnn=True, chips=1, sim_home='/sim', container=[])
    assert info['stages_here'] == ['static', 'host', 'sim']
    assert any('clean shell' in item for item in info['todo'])
