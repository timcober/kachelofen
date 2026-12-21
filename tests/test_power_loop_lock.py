"""The speed stage under load against the 1 ms lock at the power limit."""
import math
from types import SimpleNamespace

import pytest

from kachelofen import baseline, team


class Chip:
    """Calls take work seconds. With one op repeated (no filler between two
    calls), the time per call locks to the next 1/4 ms above it."""

    def __init__(self, work, fill=4e-4, always=False):
        self.work, self.fill, self.always = work, fill, always
        self.now, self.sizes = 0.0, []
        self.part = [None] + [SimpleNamespace(k=k) for k in range(1, 9)]
        self.filler = baseline.Filler(self.add, self.part, lambda: None, clock=lambda: self.now)
        self.batches = []

    def synchronize_device(self, device):
        pass

    def add(self, a, b):
        self.now += self.fill * a.k / 8
        self.sizes.append(a.k)

    def batch(self, arm, n, fill):
        start, first = self.now, len(self.sizes)
        for i in range(n):
            self.now += self.work[arm]
            fill(i)
        if self.always or len(self.sizes) == first:
            self.now = start + n * math.ceil((self.now - start) / n * 4e3) / 4e3
        self.batches.append((arm, n, self.sizes[first:]))

    def run(self, filler=None):
        return baseline.under_load(None, self, self.batch, 1.0, 3, filler or self.filler,
                                   clock=lambda: self.now, aiclk='', power='')


WORK = {'baseline': 2.49e-3, 'candidate': 2.31e-3}


def test_the_filler_shows_a_saving_that_the_lock_hides():
    chip = Chip(WORK)
    none = lambda i, shift=0: None  # noqa: E731
    none.reps, none.mean_s = 0, 0.0
    m = chip.run(none)
    assert m['locked'] == {'candidate': '5/2', 'baseline': '5/2'} and m['saved_s'] == pytest.approx(0, abs=1e-9)
    m = Chip(WORK).run()
    assert m['locked'] == {'candidate': None, 'baseline': None} and 'first_round' not in m
    assert m['saved_s'] == pytest.approx(0.18e-3, rel=1e-6)
    assert 'Measure the step' in m['note']
    assert m['filler'] == {'adds': 2, 'mean_s': pytest.approx(0.35e-3)}


def test_both_arms_get_the_same_filler_and_whole_cycles():
    chip = Chip(WORK)
    chip.run()
    per = {}
    for arm, n, sizes in chip.batches:
        if n > 4:
            assert n % 8 == 0 and sum(sizes) == n / 8 * 28 * chip.filler.reps
            per[arm] = sizes
    n = min(map(len, per.values()))
    assert per['candidate'][:n] == per['baseline'][:n] and len(set(per['baseline'])) == 7


def test_a_chance_hit_gets_one_second_round_with_a_longer_filler():
    m = Chip({'baseline': 2.15e-3, 'candidate': 2.07e-3}).run()  # + 0.35 ms of filler: 5/2
    assert m['first_round']['locked']['baseline'] == '5/2' and not any(m['locked'].values())
    assert m['saved_s'] == pytest.approx(0.08e-3, rel=1e-6)
    assert baseline.sustained_failures(m, 1.0) == []


def test_a_lock_in_both_rounds_decides_nothing():
    m = Chip(WORK, always=True).run()
    assert any(m['locked'].values()) and 'first_round' in m
    assert [f['class'] for f in baseline.sustained_failures(m, 1.0)] == ['speed:locked']
    ev = {'files': 'f', 'verdict': 'fail', 'failures': baseline.sustained_failures(m, 1.0)}
    assert team.verdict({'id': 'k', 'files': 'f', 'stages': []}, ev) == ('waiting', ['speed:locked'])


@pytest.mark.parametrize('ms,want', [
    ([2.501, 2.502, 2.61], '5/2'), ([2.501, 2.55, 2.61], None), ([2.495] * 3, None),
    ([0.3335] * 2, '1/3'), ([33.016] * 3, None), ([0.01] * 3, None)])
def test_locked(ms, want):
    assert baseline.locked([1e-3 * t for t in ms]) == want


def test_energy_gate():
    load = {'candidate': {'joule_per_call': 0.339}, 'baseline': {'joule_per_call': 0.414}}
    assert baseline.energy_failures(load, 1.0) == []
    assert [f['class'] for f in baseline.energy_failures(load, 0.8)] == ['speed:energy']
    hot = {'candidate': {'joule_per_call': 0.5}, 'baseline': {'joule_per_call': 0.414}}
    assert [f['class'] for f in baseline.energy_failures(hot, 1.0)] == ['speed:energy']
    for none in (None, {'candidate': {'joule_per_call': None}, 'baseline': {'joule_per_call': 0.4}}):
        assert [f['class'] for f in baseline.energy_failures(none, 1.0)] == ['env:missing']
