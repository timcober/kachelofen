"""Speed stage: interleaved A/B timing of a candidate against the frozen baseline.

Rules (skill reference measurement.md, sections 2 to 4):
- one timer for both arms: host wall time, synchronised after every call;
- arms interleaved in ABBA order, so a drift in clock or temperature hits
  both arms equally;
- fresh inputs and outputs for every call, made outside the timed window;
- warm-up calls are run and discarded;
- the summary is the mean with its spread, the median only a note;
  speed-up = mean(baseline) / mean(candidate);
- a bimodality flag when mean and median differ by more than 2 %;
- the outputs of timed calls are checked against the reference after the
  timed window, so a candidate that skips its work once warm-up is over
  is caught (by default every timed call of both arms is checked).

One call of `speed` is one process, so one repetition (measurement.md §3).
A speed claim for a paper needs several processes; the judge gates one.
"""
import importlib.util
import math
import os
import random
import secrets
import threading
import time
from pathlib import Path

_SCRIPT = (Path(__file__).resolve().parents[1] / 'skill' / 'tt-kernel-builder'
           / 'scripts' / 'timing_summary.py')
BIMODAL = 0.02


def _timing_summary():
    spec = importlib.util.spec_from_file_location('kachelofen_timing_summary', _SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _cache_entries(device):
    f = getattr(device, 'num_program_cache_entries', None)
    return f() if callable(f) else None


class Clock:
    """Samples the chip's AICLK while it is open (tt-kmd's sysfs file
    tt_aiclk, MHz). Chip KACHELOFEN_DEVICE, default 0. The samples cover the
    whole timed part, untimed gaps included. No file: summary() is None."""

    def __init__(self, path=None, period=0.002):
        n = os.environ.get('KACHELOFEN_DEVICE', '0')
        self.path = f'/sys/class/tenstorrent/tenstorrent!{n}/tt_aiclk' if path is None else path
        self.period, self.samples, self.stop = period, [], threading.Event()

    def _read(self):
        while not self.stop.is_set():
            try:
                self.samples.append(float(Path(self.path).read_text()))
            except (OSError, ValueError):
                return
            self.stop.wait(self.period)

    def __enter__(self):
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()

    def summary(self):
        s = self.samples
        return {'mean': sum(s) / len(s), 'min': min(s), 'max': max(s), 'n': len(s)} if s else None


def power_file():
    """hwmon file of the chip's power in microwatt, or '' without one."""
    n = os.environ.get('KACHELOFEN_DEVICE', '0')
    node = Path(f'/sys/class/tenstorrent/tenstorrent!{n}/device/hwmon')
    return next((str(p) for p in sorted(node.glob('hwmon*/power1_input'))), '')


def governor(path='/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor'):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


MIN_SAMPLES = 5  # of the clock in one batch
# At its power limit a chip can hold the time of one repeated call on a simple
# fraction of 1 ms: up to about 13 % fewer cycles then give no shorter call.
# The likely cause is the 1 ms period of the firmware's power loop.
LOCK = 0.0012    # a locked time is up to this share over the fraction
LOCK_MAX_S = 5e-3  # longer calls: so many fractions that a hit says nothing
STEPS, FILL_S = 8, 0.8e-3  # filler: 0/8 to 7/8 of about 0.8 ms, each size once per 8 calls


def locked(times):
    """The fraction 'm/n' of 1 ms (n <= 4) that at least half of the batch
    times (s) sit on, by a lock or by chance; or None."""
    if max(times) > LOCK_MAX_S:
        return None
    for n in range(1, 5):
        for m in {round(1e3 * s * n) for s in times} - {0}:
            if 2 * sum(-2e-4 <= 1e3 * s * n / m - 1 <= LOCK for s in times) >= len(times):
                return f'{m}/{n}'
    return None


NOT_ADDITIVE = ('at a power limit this says which arm is faster beside this filler, not how much time '
                'the kernel saves in a step: other ops change the clock. Measure the step')


class Filler:
    """Stock adds of changing size between the calls, the same sequence in
    both arms. They break the rhythm that a lock needs. part[k]: a tensor of k/8 of the full size."""

    def __init__(self, add, part, sync, clock=time.perf_counter):
        self.add, self.part = add, part
        rng = random.Random(0)
        self.order = [k for _ in range(4000) for k in rng.sample(range(STEPS), STEPS)]
        for p in part[1:]:  # compile all sizes outside the timed part
            add(p, p)
        for n in (20, 200):  # the second timing counts
            sync()
            t0 = clock()
            for _ in range(n):
                add(part[STEPS], part[STEPS])
            sync()
            full = (clock() - t0) / n
        self.reps = max(1, round(FILL_S / max(full, 1e-9))) if full > 1e-6 else 1
        self.mean_s = self.reps * full * (STEPS - 1) / 2 / STEPS

    def __call__(self, i, shift=0):
        k = self.order[i % len(self.order)] + shift
        for _ in range(self.reps if k else 0):
            self.add(self.part[k], self.part[k])


def under_load(device, ttnn, batch, seconds, batches, filler, **kw):
    """`sustained` with the filler after each call. If an arm still sits on a
    fraction of 1 ms, one second round with a longer filler (1/8 to 8/8)
    replaces the first; the first stays in the result as `first_round`."""
    def rounds(shift):
        def one(arm, n):
            batch(arm, n, lambda i: filler(i, shift))
        return sustained(device, ttnn, one, seconds, batches, multiple=STEPS, **kw)
    m = rounds(0)
    if any(m['locked'].values()):
        m = dict(rounds(1), first_round=m)
    m['filler'] = {'adds': filler.reps, 'mean_s': filler.mean_s}
    m['note'] = NOT_ADDITIVE
    return m


def sustained(device, ttnn, batch, seconds, batches, clock=time.perf_counter,
              aiclk=None, power=None, multiple=1, cases=1):
    """Real time per call under load: calls back to back, one sync at the
    end of a batch of about `seconds`. Under load a chip can lower its clock
    to hold its power limit, so fewer cycles are not always less time.

    batch(arm, n) issues n calls; arm is 'candidate' or 'baseline'. Order: a
    baseline batch that is discarded (it heats the chip), then baseline,
    candidate, baseline, ..., baseline. Each candidate batch is compared with
    the mean of its two neighbours, because the clock drifts while the chip
    warms up. `noise` is the largest step between two neighbouring baseline
    batches: a speed-up within it is not resolved. speedup_cycles is the same
    comparison in clock cycles, or None without enough clock samples.
    saved_s: how much shorter one candidate call is here. locked: see `locked`.
    The number of calls in a batch is a multiple of `multiple`.
    batch(arm, n) cycles over `cases` distinct cases from case 0 in each batch;
    the first (discarded) batch of each arm runs every case once at least, so no
    case compiles inside a timed batch.
    """
    power = power_file() if power is None else power

    def run(arm, n):
        with Clock(aiclk, 0.02) as c, Clock(power, 0.02) as w:
            ttnn.synchronize_device(device)
            t0 = clock()
            batch(arm, n)
            ttnn.synchronize_device(device)
            dt = clock() - t0
        mhz, uw = c.summary(), w.summary()
        return {'arm': arm, 'calls': n, 's': dt / n,
                'mhz': mhz['mean'] if mhz and mhz['n'] >= MIN_SAMPLES else None,
                'watt': uw['mean'] / 1e6 if uw else None}

    before = governor()
    calls = {}
    for arm in ('candidate', 'baseline'):
        run(arm, max(4, cases))
        calls[arm] = multiple * max(1, math.ceil(
            seconds / max(run(arm, 4)['s'], 1e-9) / multiple))
    run('baseline', calls['baseline'])
    rows = [run('candidate' if i % 2 else 'baseline', calls['candidate' if i % 2 else 'baseline'])
            for i in range(2 * batches + 1)]
    base = [r['s'] for r in rows[::2]]
    cyc = [r['s'] * r['mhz'] if r['mhz'] else None for r in rows]

    def speedup(v):
        return sum((v[i - 1] + v[i + 1]) / 2 / v[i] for i in range(1, len(v), 2)) / batches

    def mean(arm, key):
        v = [r[key] for r in rows if r['arm'] == arm]
        return None if None in v else sum(v) / len(v)

    arms = {a: {k: mean(a, k) for k in ('s', 'mhz', 'watt')} for a in ('candidate', 'baseline')}
    for m in arms.values():
        m['joule_per_call'] = m['watt'] * m['s'] if m['watt'] else None
    t = [r['s'] for r in rows]
    return {'speedup': speedup(t),
            'saved_s': sum((t[i - 1] + t[i + 1]) / 2 - t[i] for i in range(1, len(t), 2)) / batches,
            'locked': {a: locked([r['s'] for r in rows if r['arm'] == a]) for a in arms},
            'speedup_cycles': None if None in cyc else speedup(cyc),
            'noise': max(abs(b / a - 1) for a, b in zip(base, base[1:])),
            **arms,
            'governor': [before, governor()], 'batches': rows}


def time_arms(device, ttnn, arms, make_io, warmup, repeats, clock=time.perf_counter, cases=1):
    """{arm: mean seconds} of the stock configs, interleaved; warm-up rounds
    are discarded. Every arm takes case r in round r; the warm-up covers all
    `cases` distinct cases (at least `warmup` rounds)."""
    times = {a: [] for a in arms}
    warmup = max(warmup, cases)
    for r in range(warmup + repeats):
        for a in (list(arms) if r % 2 == 0 else list(arms)[::-1]):
            io = make_io(r)
            ttnn.synchronize_device(device)
            t0 = clock()
            arms[a](device, io[0])
            ttnn.synchronize_device(device)
            if r >= warmup:
                times[a].append(clock() - t0)
    return {a: sum(t) / len(t) for a, t in times.items()}


def gap(metrics, flop, device, flop_per_cycle=1024, nominal_mhz=1350.0):
    """Each arm's share of the matrix engine's peak (HiFi4: 2 * 32^3 FLOP in
    64 cycles per core), at the sampled clock, else at the nominal one."""
    grid = device.compute_with_storage_grid_size()
    clock = metrics.get('aiclk_mhz')
    mhz = clock['mean'] if clock else nominal_mhz
    bound = flop / (grid.x * grid.y * flop_per_cycle * mhz * 1e6)
    return {'bound_s': bound, 'mhz': mhz, 'clock_sampled': bool(clock),
            **{a: bound / metrics[a]['mean'] for a in ('candidate', 'baseline')}}


def speed(device, ttnn, run_candidate, run_baseline, make_io, warmup, repeats,
          check=None, check_every=1, clock=time.perf_counter, cases=1):
    """Time both arms; return the metrics dict.

    make_io(i) -> io = (inputs, outputs, want): inputs and outputs are
    device tensors, fresh for call i; want = {name: float64 array}, the
    reference for those inputs.
    run_candidate(io) and run_baseline(io) each take that tuple; whatever
    they return is passed on to check.
    check(arm, io, returned) -> list of failure messages (empty: correct);
    arm is 'candidate' or 'baseline'. It runs after the timed window.
    Timed rounds checked: all with check_every=1; with check_every=k > 1,
    every k-th from a random offset, and always the last timed round.
    Rounds 0..warmup-1 are discarded. Round r runs candidate then baseline
    when r is even, baseline then candidate when r is odd (ABBA).
    Both arms take make_io(r) in round r, so they time the same cases in the
    same order. `cases`: the number of distinct cases make_io cycles over; the
    warm-up runs max(warmup, cases) rounds, so every case has run on both arms
    (and compiled) before the timed window.
    """
    if repeats < 2:
        raise ValueError(f'repeats {repeats} < 2: no spread')
    if check_every < 1:
        raise ValueError(f'check_every {check_every} < 1')
    arms = {'candidate': run_candidate, 'baseline': run_baseline}
    times = {'candidate': [], 'baseline': []}
    checks = {a: {'checked': 0, 'failures': []} for a in arms}
    offset = secrets.randbelow(check_every)
    warmup = max(warmup, cases)
    cache_after_warmup = None
    for r in range(warmup + repeats):
        if r == warmup:
            cache_after_warmup = _cache_entries(device)
        timed = r >= warmup
        checked = check is not None and timed and (
            (r - warmup) % check_every == offset or r == warmup + repeats - 1)
        order = ('candidate', 'baseline') if r % 2 == 0 else ('baseline', 'candidate')
        for arm in order:
            io = make_io(r)
            ttnn.synchronize_device(device)      # input transfers out of the window
            t0 = clock()
            returned = arms[arm](io)
            ttnn.synchronize_device(device)
            dt = clock() - t0
            if timed:
                times[arm].append(dt)
            if checked:
                checks[arm]['checked'] += 1
                checks[arm]['failures'] += [f'timed call {r - warmup}: {m}'
                                            for m in check(arm, io, returned)]
    ts = _timing_summary()
    out = {'warmup': warmup, 'repeats': repeats, 'order': 'ABBA', 'times': times,
           'output_checks': checks if check is not None else None,
           'check_every': check_every}
    for arm, t in times.items():
        s = ts.summarise([t])
        out[arm] = {'mean': s['mean'], 'std': s['std'], 'min': min(t), 'max': max(t),
                    'n': s['n'], 'median_note': s['median'],
                    'bimodal': s['mean_median_gap'] > BIMODAL}
    cm, bm = out['candidate']['mean'], out['baseline']['mean']
    out['speedup'] = bm / cm if cm > 0 else math.inf
    cache_end = _cache_entries(device)
    out['program_cache_grew'] = (None if cache_after_warmup is None
                                 else cache_end > cache_after_warmup)
    return out


def energy_failures(load, max_ratio):
    """speed:energy if the candidate's energy per call under load is above
    max_ratio times the baseline's. The energy is the chip's power times the
    time per call with the filler running: it compares two arms, it is not the
    op's own energy. No power reading: env:missing, because the gate was not
    tested."""
    arms = [((load or {}).get(a) or {}).get('joule_per_call') for a in ('candidate', 'baseline')]
    if None in arms or not arms[1]:
        return [{'class': 'env:missing', 'message': 'max_energy_ratio is set, but no energy per call '
                 'was measured under load: no power file, or sustained_s is 0'}]
    ratio = arms[0] / arms[1]
    if ratio <= max_ratio:
        return []
    return [{'class': 'speed:energy',
             'message': f'under load: {arms[0] * 1e3:.1f} mJ per call against the baseline\'s '
                        f'{arms[1] * 1e3:.1f} mJ, ratio {ratio:.4f}, allowed {max_ratio}'}]


def sustained_failures(load, min_speedup):
    """speed:slower if the time per call under load does not reach
    min_speedup, or if the gain is within the noise. No measurement under
    load: env:missing, because the gate was not tested. speed:locked: an arm
    sits on a fraction of 1 ms, so its time does not follow its work."""
    if load is None:
        return [{'class': 'env:missing', 'message': 'min_sustained_speedup is set, but no time '
                 'under load was measured: no clock file, or sustained_s is 0'}]
    on = {a: f for a, f in load.get('locked', {}).items() if f}
    if on:
        return [{'class': 'speed:locked',
                 'message': f'under load: the time per call sits on a fraction of 1 ms ({on}), also '
                            'with the longer filler. The measurement decides nothing; run it again'}]
    s, noise = load['speedup'], load['noise']
    if s >= min_speedup and s - 1 > noise:
        return []
    return [{'class': 'speed:slower',
             'message': f"under load: speedup {s:.4f}, needs {min_speedup} and more than the "
                        f"noise {noise:.4f} (speedup in cycles {load['speedup_cycles']}; a chip at "
                        'its power limit trades cycles for clock, so only less energy per call '
                        'saves time)'}]


def speed_failures(metrics, min_speedup):
    """Failure dicts (DESIGN.md section 2) for the speed stage.

    speed:wrong-output - a checked timed call gave a wrong output (either
    arm), or the outputs were not checked at all;
    speed:impossible - a candidate time that is not a positive finite
    number, or a program cache that still grew after warm-up (a timed call
    then compiled, so the times are not steady state);
    speed:slower - speed-up below min_speedup.
    """
    fails = []
    checks = metrics.get('output_checks')
    if checks is None:
        fails.append({'class': 'speed:wrong-output',
                      'message': 'outputs of the timed calls were not checked'})
    else:
        for arm in ('candidate', 'baseline'):
            c = checks[arm]
            if c['checked'] == 0:
                fails.append({'class': 'speed:wrong-output',
                              'message': f'{arm}: no timed call was checked'})
            for m in c['failures'][:5]:
                fails.append({'class': 'speed:wrong-output', 'message': f'{arm}: {m}'})
            if len(c['failures']) > 5:
                fails.append({'class': 'speed:wrong-output',
                              'message': f"{arm}: {len(c['failures'])} wrong calls of "
                                         f"{c['checked']} checked"})
    c = metrics['candidate']
    if not all(math.isfinite(t) and t > 0 for t in metrics['times']['candidate']):
        fails.append({'class': 'speed:impossible',
                      'message': 'candidate time not positive and finite '
                                 f"(min {c['min']:.3g} s): the timer missed the work"})
    if metrics.get('program_cache_grew'):
        fails.append({'class': 'speed:impossible',
                      'message': 'program cache grew after warm-up: a timed call '
                                 'compiled; raise warmup'})
    if metrics['speedup'] < min_speedup:
        b = metrics['baseline']
        fails.append({'class': 'speed:slower',
                      'message': f"speedup {metrics['speedup']:.4f} < {min_speedup} "
                                 f"(mean baseline {b['mean']:.6g} s, std {b['std']:.3g}; "
                                 f"mean candidate {c['mean']:.6g} s, std {c['std']:.3g})"})
    return fails
