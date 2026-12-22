"""Static checks for tt-kernel-builder (no device, no LLM; safe for CI).

1. The skill follows the Agent Skills format and stays within its size budget.
2. Each gate script fails on known-bad inputs (adversarial self-tests) and
   passes on a known-good one. A gate that cannot fail proves nothing.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

SKILL = Path(__file__).resolve().parents[1] / 'skill' / 'tt-kernel-builder'
sys.path.insert(0, str(SKILL / 'scripts'))
sys.path.insert(0, str(SKILL / 'assets'))

import bf16_exact  # noqa: E402
import cb_plan  # noqa: E402
import compare  # noqa: E402
import env_check  # noqa: E402
import roofline  # noqa: E402
import split_check  # noqa: E402
import timing_summary  # noqa: E402
from emulation_template import bf16_rne  # noqa: E402


# ------------------------------------------------------------ format and size

def frontmatter():
    text = (SKILL / 'SKILL.md').read_text()
    m = re.match(r'^---\n(.*?)\n---\n', text, re.S)
    assert m, 'SKILL.md has no front matter'
    return text, m.group(1)


def test_name_matches_directory():
    _, fm = frontmatter()
    assert re.search(r'^name: (.+)$', fm, re.M).group(1) == SKILL.name


def test_description_is_triggers_only_and_short():
    _, fm = frontmatter()
    d = re.search(r'^description: (.+)$', fm, re.M).group(1)
    assert len(d) <= 1024
    assert d.startswith('Use when')


def test_size_budget():
    text, _ = frontmatter()
    assert len(text.splitlines()) < 500
    assert len(text.encode()) < 20_000


def test_references_have_contents_when_long_and_are_linked():
    text, _ = frontmatter()
    for ref in (SKILL / 'references').glob('*.md'):
        body = ref.read_text()
        if len(body.splitlines()) > 300:
            assert '## Contents' in body, ref.name
        assert f'references/{ref.name}' in text, f'{ref.name} not linked from SKILL.md'


ARCH = SKILL / 'references' / 'arch'


def test_arch_pages_exist_and_are_linked():
    text, _ = frontmatter()
    pages = sorted(p.name for p in ARCH.glob('*.md'))
    assert pages == ['blackhole.md', 'wormhole.md'], pages
    for name in pages:
        assert f'references/arch/{name}' in text, name
        assert f'arch/{name}' in (SKILL / 'references' / 'hardware.md').read_text(), name


def fact_rows(body):
    return [line for line in body.splitlines()
            if line.startswith('| ') and not line.startswith(('| Fact', '|---'))]


SOURCE = re.compile(r'\b(ISA|TTM|AT|SPEC)\b|https://')


def test_every_official_fact_row_names_its_source():
    for name in ('blackhole.md', 'wormhole.md'):
        body = (ARCH / name).read_text()
        official = body.split('## 2. Measured')[0]
        for prefix in ('ISA = https://github.com/tenstorrent/tt-isa-documentation/',
                       'TTM = https://github.com/tenstorrent/tt-metal/'):
            assert prefix in body, (name, prefix)
        rows = [r for r in fact_rows(official) if r.count('|') >= 4]
        assert rows, name
        for row in rows:
            assert SOURCE.search(row.split('|')[-2]), (name, row)


def test_wormhole_page_holds_no_own_measurements():
    body = (ARCH / 'wormhole.md').read_text()
    assert not re.search(r'\*?[Oo]bserved\*?|[Mm]easured by', body.replace(
        'authors measured nothing on Wormhole', '').replace(
        'Every *observed* item elsewhere', '')), 'own measurement on the Wormhole page'
    assert '## 2. Measured' not in body


def test_no_local_paths_or_internal_ids():
    bad = re.compile(r'/home/|/data/|/p/|\b[a-z]{3}0\d{3}\b|experiments/|\b[A-Z]{3}-[A-Z]\d\b|\bSC-\d|\bE2\d\b')
    for f in SKILL.rglob('*'):
        if f.is_file() and 'evals' not in f.parts and f.suffix in {'.md', '.py'}:
            assert not bad.search(f.read_text()), f


# ------------------------------------------------------------ compare.py

def good():
    x = np.random.default_rng(0).standard_normal(4096).astype(np.float32)
    return x, bf16_rne(x)


def gate(actual, expected, ref, **kw):
    r = compare.report(actual, expected, reference=ref, sentinel=3.0, bf16=True)
    return compare.check(r, max_ulp=1, max_rel_l2=1e-2, max_abs_bias=1e-4, max_scale_bias=1e-3, **kw)


def test_compare_passes_perfect_port():
    ref, e = good()
    assert gate(e.copy(), e, ref) == []


@pytest.mark.parametrize('fault', ['unwritten_tiles', 'zero_out', 'stale_result',
                                   'biased', 'nan', 'one_tile_wrong'])
def test_compare_catches_known_bad(fault):
    ref, e = good()
    a = e.copy()
    if fault == 'unwritten_tiles':
        a[1024:2048] = 3.0
    elif fault == 'zero_out':
        a[:] = 0.0
    elif fault == 'stale_result':
        a = bf16_rne(np.roll(ref, 1))
    elif fault == 'biased':
        a = bf16_rne(e * np.float32(1.004))
    elif fault == 'nan':
        a[5] = np.nan
    elif fault == 'one_tile_wrong':
        a[:1024] = bf16_rne(a[:1024] * np.float32(1.5))
    assert gate(a, e, ref), f'{fault} passed the gate'


# ------------------------------------------------------------ cb_plan.py

@pytest.mark.parametrize('flag', ['-h', '--help'])
def test_cb_plan_help(flag):
    result = subprocess.run([sys.executable, cb_plan.__file__, flag],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert 'Usage: python3 cb_plan.py plan.json' in result.stdout
    assert not result.stderr


def test_cb_plan_flags_block_not_dividing_cb():
    plan = {'cbs': [{'name': 'in', 'index': 0, 'format': 'fp32', 'pages': 4, 'blocks': [3, 1]}]}
    problems, _ = cb_plan.check(plan)
    assert problems and 'not divisible' in problems[0]


def test_cb_plan_flags_dst_and_l1_overflow():
    plan = {'fp32_dest_acc_en': True, 'dst_full_sync_en': False, 'dst_tiles_used': 5,
            'cbs': [{'name': 'big', 'index': 0, 'format': 'fp32', 'pages': 400, 'blocks': [4]}]}
    problems, _ = cb_plan.check(plan)
    assert any('Dst' in p for p in problems) and any('L1' in p for p in problems)


def test_cb_plan_passes_good_plan():
    plan = {'fp32_dest_acc_en': True, 'dst_tiles_used': 3,
            'cbs': [{'name': 'in', 'index': 0, 'format': 'bf16', 'pages': 6, 'blocks': [3, 1]},
                    {'name': 'out', 'index': 16, 'format': 'fp32', 'pages': 2, 'blocks': [1]}]}
    assert cb_plan.check(plan)[0] == []


def test_cb_plan_default_l1_is_blackhole_free_not_nominal():
    # 1.45 MB fits the nominal 1464/1536 KiB but not the ~1427 KiB above the allocator base.
    plan = {'cbs': [{'name': 'big', 'index': 0, 'format': 'bf16', 'pages': 725, 'blocks': [1]}]}
    problems, _ = cb_plan.check(plan)
    assert any('L1' in p for p in problems)
    assert cb_plan.check(dict(plan, l1_free_bytes=1536 * 1024))[0] == []


# ------------------------------------------------------------ roofline.py

def test_roofline_write_rate_exposes_impossible_time(capsys):
    # 1 GB of writes in 2.5 ms looks fine at a single 512 GB/s rate (78 %) ...
    assert roofline.main(['--bytes', '1e9', '--cores', '120', '--measured-ms', '2.5']) == 0
    # ... but is faster than the example write rate allows.
    code = roofline.main(['--write-bytes', '1e9', '--cores', '120', '--measured-ms', '2.5'])
    assert code == 1 and 'IMPOSSIBLE' in capsys.readouterr().out


def test_roofline_flags_faster_than_floor(capsys):
    code = roofline.main(['--bytes', str(512e9 * 1e-3), '--cores', '120', '--measured-ms', '0.5'])
    assert code == 1 and 'IMPOSSIBLE' in capsys.readouterr().out


def test_roofline_flags_suspicious(capsys):
    roofline.main(['--bytes', str(512e9 * 1e-3), '--cores', '120', '--measured-ms', '1.05'])
    assert 'SUSPECT' in capsys.readouterr().out


# ------------------------------------------------------------ plant_check.py

def test_plant_check_reports_a_test_that_cannot_fail(tmp_path):
    proj = tmp_path / 'p'
    proj.mkdir()
    (proj / 'k.py').write_text('def f(x):\n    return x + 1\n')
    (proj / 'test_k.py').write_text('import k\n\ndef test_runs():\n    k.f(1)\n')
    plants = tmp_path / 'plants.json'
    plants.write_text(json.dumps([{'name': 'off-by-one', 'file': 'k.py', 'old': 'x + 1',
                                   'new': 'x + 2', 'test': f'{sys.executable} -m pytest -q test_k.py'}]))
    out = subprocess.run([sys.executable, str(SKILL / 'scripts' / 'plant_check.py'), str(proj), str(plants)],
                         capture_output=True, text=True)
    assert out.returncode == 1 and 'MISSED' in out.stdout


# ------------------------------------------------------------ env_check.py

def test_env_check_flags_watcher_zero():
    assert any('TT_METAL_WATCHER' in p for p in env_check.check({'TT_METAL_WATCHER': '0'}))


def test_env_check_flags_dprint_with_profiler_and_debug_in_timed_run():
    env = {'TT_METAL_DPRINT_CORES': '0,0', 'TT_METAL_DEVICE_PROFILER': '1'}
    assert any('cannot run together' in p for p in env_check.check(env))
    assert any('timed run' in p for p in env_check.check({'TT_METAL_WATCHER': '10'}, timed=True))


def test_env_check_passes_clean_env():
    assert env_check.check({'TT_METAL_DEVICE_PROFILER': '1', 'TT_METAL_INSPECTOR_RPC': '0'}) == []


# ------------------------------------------------------------ bf16_exact.py

def test_bf16_exact_flags_representable_constants():
    assert bf16_exact.check([0.5, 0.3, 256.0, 1 / 3]) == [0.5, 256.0]
    assert bf16_exact.main(['0.5']) == 1 and bf16_exact.main(['0.3']) == 0


# ------------------------------------------------------------ split_check.py

def test_split_check_flags_quantisation_and_prime_dims():
    problems, _ = split_check.check(128, 120)
    assert any('utilisation' in p for p in problems)
    problems, _ = split_check.check(240, 120, dims=[1571])
    assert len(problems) == 1 and 'prime' in problems[0]
    assert split_check.check(240, 120, dims=[1572])[0] == []


# ------------------------------------------------------------ timing_summary.py

def bimodal(rng, fast, slow, p_slow, n=300):
    return list(np.where(rng.random(n) < p_slow, slow, fast) + rng.normal(0, 1e-3, n))


def test_timing_summary_uses_mean_and_flags_bimodal():
    rng = np.random.default_rng(1)
    # Baseline: 45 % of steps slow; candidate: 40 %. The median jumps the whole gap.
    times = {'old': [bimodal(rng, 1.0, 1.2, 0.55) for _ in range(3)],
             'new': [bimodal(rng, 1.0, 1.2, 0.45) for _ in range(3)]}
    r = timing_summary.compare(times, 'old', 'new')
    assert r['warnings'], 'bimodal distribution not flagged'
    assert abs(r['ratio'] - 1) < abs(r['ratio_median_note'] - 1), 'ratio not from means'


def test_timing_summary_rejects_change_inside_old_to_old_drift():
    rng = np.random.default_rng(2)
    times = {'old': [list(1.00 + rng.normal(0, 1e-4, 50)) for _ in range(3)],
             'new': [list(0.99 + rng.normal(0, 1e-4, 50)) for _ in range(3)],
             'old2': [list(0.98 + rng.normal(0, 1e-4, 50)) for _ in range(3)]}
    r = timing_summary.compare(times, 'old', 'new', 'old2')
    assert r['problems'] and 'drift' in r['problems'][0]
    times['old2'] = [list(1.001 + rng.normal(0, 1e-4, 50)) for _ in range(3)]
    assert timing_summary.compare(times, 'old', 'new', 'old2')['problems'] == []


@pytest.mark.parametrize('actual,expected', [
    (np.arange(6).reshape(3, 2), np.arange(6).reshape(2, 3)),
    (np.array(1.), np.array([1.])),
])
def test_compare_shape(actual, expected):
    with pytest.raises(ValueError, match='shape'):
        compare.report(actual, expected)
    assert compare.check(compare.report(actual, actual)) == []


@pytest.mark.parametrize('actual', [
    [-np.inf, np.inf, np.nan, 1.],
    [np.nan, -np.inf, np.inf, 1.],
    [np.inf, -np.inf, 1., np.nan],
])
def test_nonfinite_positions(actual):
    expected = [np.inf, -np.inf, np.nan, 1.]
    with np.errstate(invalid='raise'):
        assert compare.check(compare.report(expected, expected)) == []
        rep = compare.report(actual, expected)
    assert rep['nonfinite_mismatch'] == 2 and compare.check(rep)


def test_compare_shape_cli(tmp_path, capsys):
    a, b = tmp_path / 'actual.npy', tmp_path / 'expected.npy'
    np.save(a, np.ones((3, 2)))
    np.save(b, np.ones((2, 3)))
    assert compare.main([str(a), str(b)]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result['gate'] == 'FAIL'
    assert all(shape in result['failures'][0] for shape in ('(3, 2)', '(2, 3)'))
    with pytest.raises(compare.ShapeMismatch, match='reference shape'):
        compare.report(np.ones(6), np.ones(6), reference=np.ones((2, 3)))
