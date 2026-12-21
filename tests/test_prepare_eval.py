"""One committed task, with separate judge and agent inputs."""
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'contrib' / 'prepare-eval.sh'


def test_prepared_run(tmp_path):
    out = tmp_path / 'clean copy'
    subprocess.run(['bash', SCRIPT, 'square-eltwise', out], check=True, cwd=tmp_path)
    if (ROOT / '.git').exists():
        assert (out / 'COMMIT').read_text().strip() == subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], text=True, cwd=ROOT).strip()
    else:
        verify_manifest(out)
    task = out / 'tasks' / 'square-eltwise'
    assert list((out / 'tasks').iterdir()) == [task]
    assert (task / 'candidate' / 'tests' / 'test_square.py').is_file()
    assert (out / 'skill' / 'tt-kernel-builder' / 'SKILL.md').is_file()
    assert not any(p.name in ('fixed', 'redteam', 'evals', '.git') for p in out.rglob('*'))
    judge = out / 'judge'
    assert not any((judge / d).exists() for d in ('tasks', 'tests', 'runs'))
    assert not list(judge.rglob('SKILL.md'))
    assert (judge / 'contrib' / 'apptainer-judge.sh').is_file()
    subprocess.run([sys.executable, '-B', '-m', 'kachelofen', 'check', task,
                    '--stages', 'static,host', '--out', out / 'result.json'],
                   cwd=judge, check=True)
    assert subprocess.run(['bash', SCRIPT, 'square-eltwise', out]).returncode != 0


def test_rejects_bad_task(tmp_path):
    for name in ('../tests', '*', 'missing'):
        out = tmp_path / 'result'
        assert subprocess.run(['bash', SCRIPT, name, out]).returncode != 0
        assert not out.exists()


def verify_manifest(out):
    assert not (out / 'COMMIT').exists()
    subprocess.run(['sha256sum', '-c', '--quiet', 'SOURCE.sha256'], cwd=out, check=True)
    names = {line.split('  ', 1)[1] for line in (out / 'SOURCE.sha256').read_text().splitlines()}
    assert names == {'./' + str(p.relative_to(out)) for p in out.rglob('*')
                     if p.is_file() and p.name != 'SOURCE.sha256'}


def test_zip_in_parent_checkout(tmp_path):
    (tmp_path / '.git').mkdir()
    root = tmp_path / 'zip'
    for name in ('contrib', 'kachelofen', 'skill', 'tasks/square-eltwise'):
        shutil.copytree(ROOT / name, root / name)
    shutil.copy(ROOT / 'LICENSE', root)
    (root / 'kachelofen/private.txt').touch()
    for name in ('one', 'two'):
        out = tmp_path / name
        subprocess.run(['bash', root / 'contrib/prepare-eval.sh', 'square-eltwise', out],
                       check=True)
        verify_manifest(out)
        assert not any(p.name in ('evals', 'private.txt', '__pycache__', 'fixed')
                       for p in out.rglob('*'))
    assert (tmp_path / 'one/SOURCE.sha256').read_bytes() == (
        tmp_path / 'two/SOURCE.sha256').read_bytes()
