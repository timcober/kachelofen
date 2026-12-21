#!/usr/bin/env python3
"""Check tt-metal runtime switches before a run.

    python3 env_check.py            # checks the current environment
    python3 env_check.py --timed    # also flags debug tools in a timed run

Flags three mistakes:
1. A presence switch set to an "off" value. tt-metal turns these on when
   the variable exists, whatever its value: TT_METAL_WATCHER=0 enables the
   Watcher with a 0 s interval. Turn them off with `unset`, not `=0`.
2. Diagnostics that cannot run together (one diagnostic per run).
3. With --timed: any debug tool that changes timing.

The lists follow tt_metal/llrt/rtoptions.cpp and metal_context.cpp of late
2026. Re-derive them at your pin: grep `case EnvVarID::` in rtoptions.cpp
for cases that set a flag without reading `value`.
Exit 0 = no problem, 1 = problems found.
"""
import os
import sys

PRESENCE = (
    'TT_METAL_WATCHER', 'TT_METAL_SLOW_DISPATCH_MODE', 'TT_METAL_FORCE_JIT_COMPILE',
    'TT_METAL_LIGHTWEIGHT_KERNEL_ASSERTS', 'TT_METAL_LLK_ASSERTS',
    'TT_METAL_LOG_KERNELS_COMPILE_COMMANDS', 'TT_METAL_NULL_KERNELS',
    'TT_METAL_KERNELS_EARLY_RETURN', 'TT_METAL_CHECKPOINT', 'TT_METAL_DPRINT_CORES',
)
PRESENCE_PREFIX = ('TT_METAL_WATCHER_DISABLE_',)
OFF_VALUES = {'0', 'false', 'False', 'FALSE', 'no', 'off', ''}


def enabled(env, name):
    """Value-parsed switches: on when the value starts with '1'."""
    return env.get(name, '')[:1] == '1'


def present(env, name):
    return name in env


def check(env, timed=False):
    problems = []
    for name, value in sorted(env.items()):
        if (name in PRESENCE or name.startswith(PRESENCE_PREFIX)) and value.strip() in OFF_VALUES:
            problems.append(f'{name}={value!r} turns the switch ON (presence is enough); unset it')
    dprint = present(env, 'TT_METAL_DPRINT_CORES')
    profiler = enabled(env, 'TT_METAL_DEVICE_PROFILER')
    streaming = enabled(env, 'TT_METAL_STREAMING_PROFILER')
    watcher = present(env, 'TT_METAL_WATCHER')
    noc_dump = enabled(env, 'TT_METAL_NOC_DEBUG_DUMP')
    if dprint and profiler:
        problems.append('device print and the device profiler cannot run together (fatal)')
    if profiler and streaming:
        problems.append('TT_METAL_DEVICE_PROFILER and TT_METAL_STREAMING_PROFILER exclude each other')
    if noc_dump and (watcher or profiler or streaming or dprint):
        problems.append('the NoC debug dump excludes the Watcher, the profilers and device print')
    if timed:
        for name, on in (('TT_METAL_WATCHER', watcher), ('TT_METAL_DPRINT_CORES', dprint),
                         ('TT_METAL_SLOW_DISPATCH_MODE', present(env, 'TT_METAL_SLOW_DISPATCH_MODE')),
                         ('TT_METAL_NOC_DEBUG_DUMP', noc_dump),
                         ('TT_METAL_LIGHTWEIGHT_KERNEL_ASSERTS',
                          present(env, 'TT_METAL_LIGHTWEIGHT_KERNEL_ASSERTS'))):
            if on:
                problems.append(f'{name} is on in a timed run; time without debug tools')
    return problems


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    problems = check(dict(os.environ), timed='--timed' in argv)
    for p in problems:
        print('FAIL', p)
    print('PASS' if not problems else f'{len(problems)} problem(s)')
    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main())
