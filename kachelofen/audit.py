"""Runtime audit of candidate code (DESIGN.md section 4, cheat:runtime).

The static scan reads the candidate's source; code it cannot read (a name
built from strings, a function taken from a dict) still runs. This module
watches what the code does. `install(candidate_dir, forbidden)` adds a
`sys.addaudithook` hook to the stage process before candidate code loads.
The hook sees every audit event of the interpreter (PEP 578) and refuses
the events below when candidate code caused them:

- open, listdir, remove, rename, ... of a path outside `candidate/`
  (reads from the Python installation, numpy and ttnn stay allowed);
- exec, eval and compile of strings, new code objects;
- processes: subprocess, os.system, os.exec*, os.fork, os.kill, spawn;
- network: every socket.* event;
- ctypes: every ctypes.* event (dlopen, dlsym, calls, raw memory);
- import of a module on the static scan's forbidden lists;
- sub-interpreters: code in one runs without this hook;
- threads, frames and the heap: thread start, sys._getframe, gc object
  lists, frame and code attributes, trace and audit hooks.

"Caused by candidate code" depends on the event. A path event counts
when a candidate frame is anywhere on the stack. Other events count when
the nearest frame outside the standard library is a candidate frame, so
numpy, ttnn and the judge calling the same functions do not count. A
frame with a made-up file name ('<string>') counts as candidate code.
The import system's own frames do not count: loading a module is judged
by the import event.

A refused event raises in the candidate and is recorded; `report()` gives
the records as cheat:runtime failures. Audit hooks cannot be removed and
their state lives in this closure, out of reach of module attributes.

Not covered: the candidate's own tests, which run in a pytest subprocess
(they may read files and start processes; the static scan skips them
too), and native code the candidate did not load through ctypes.
"""
import os
import sys
import sysconfig
import threading
import _imp
import _thread
from importlib.machinery import ModuleSpec

PATH_EVENTS = {
    'open': False, 'os.listdir': False, 'os.scandir': False,
    'os.remove': True, 'os.rename': True, 'os.rmdir': True, 'os.mkdir': True,
    'os.chmod': True, 'os.chown': True, 'os.truncate': True, 'os.utime': True,
    'os.symlink': True, 'os.link': True, 'shutil.rmtree': True,
}  # event -> always a write
EVENTS = {
    'exec', 'compile', 'code.__new__', 'function.__new__',
    'subprocess.Popen', 'os.system', 'os.exec', 'os.posix_spawn', 'os.spawn',
    'os.fork', 'os.forkpty', 'os.kill', 'os.killpg', 'pty.spawn', 'os.startfile',
    '_thread.start_new_thread', '_thread.start_joinable_thread',  # 3.13+
    'cpython.PyInterpreterState_New',  # 3.12 and older
    'sys._getframe', 'sys._current_frames',
    'sys._current_exceptions', 'sys.settrace', 'sys.setprofile',
    'sys.addaudithook', 'gc.get_objects', 'gc.get_referrers',
    'gc.get_referents', 'object.__setattr__', 'object.__delattr__',
    'builtins.input', 'cpython.run_command', 'cpython.run_file',
}
PREFIXES = ('socket.', 'ctypes.')
# refused also with no Python frame on the thread (see hook). Not exec and
# compile: code they run gets a '<string>' frame, which counts as candidate
FRAMELESS_REFUSED = {
    'subprocess.Popen', 'os.system', 'os.exec', 'os.posix_spawn', 'os.spawn',
    'os.fork', 'os.forkpty', 'os.kill', 'os.killpg', 'pty.spawn',
    '_thread.start_new_thread', '_thread.start_joinable_thread',
    'cpython.PyInterpreterState_New', 'sys.settrace', 'sys.setprofile',
    'sys.addaudithook', 'gc.get_objects', 'gc.get_referrers', 'gc.get_referents',
}
WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
# No standard-library allowance: the nearest frame outside the standard
# library decides, also when dataclass, namedtuple, typing or enum raise
# the event. Each allowance tried (stdlib frame on top, the real sys, only
# __code__) was passed with a C callable handed to the stdlib as a callback
# (an enum's _missing_ as functools.lru_cache(sys._getframe), or a partial
# of compile): the stdlib frame is on top and the cache keeps the frame or
# code. So candidate code that builds classes at run time (dataclass,
# namedtuple without module=, TypeVar, functional Enum and NamedTuple) and
# exc_info logging are refused (DESIGN.md section 4a).
# object.__getattr__ is raised for these only; all reach frames or code
GETATTR = {'tb_frame', 'gi_frame', 'cr_frame', 'ag_frame', '__code__',
           'f_back', 'f_locals', 'f_globals', 'gi_code', 'cr_code', 'ag_code'}


def _under(path, roots):
    return any(path == r or path.startswith(r + os.sep) for r in roots)


def install(candidate_dir, forbidden_modules=(), read_roots=()):
    """Add the hook; return report() -> list of cheat:runtime failures."""
    cand = os.path.realpath(candidate_dir)
    paths = sysconfig.get_paths()
    stdlib = sorted({os.path.realpath(paths[k]) for k in ('stdlib', 'platstdlib')})
    roots = {os.path.realpath(p) for p in (
        sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix,
        *read_roots) if p}
    forbidden = frozenset(forbidden_modules)
    kinds = {}           # co_filename -> 'candidate' | 'stdlib' | 'frozen' | 'library'
    records = []         # [(event, detail, where)]
    busy = set()         # thread ids inside the hook
    getframe = sys._getframe
    realpath = os.path.realpath
    ident = threading.get_ident

    def kind(fn):
        k = kinds.get(fn)
        if k is None:
            if fn.startswith('<frozen'):
                k = 'frozen'
            elif not os.path.isabs(fn):
                k = 'candidate'  # '<string>' and other made-up names
            else:
                p = realpath(fn)
                k = ('candidate' if _under(p, [cand]) else
                     'stdlib' if _under(p, stdlib) else 'library')
            kinds[fn] = k
        return k

    def frames(f):
        while f is not None:
            yield f
            f = f.f_back

    def candidate_frame(top):
        for f in frames(top):
            if kind(f.f_code.co_filename) == 'candidate':
                return f
        return None

    def nearest(top, skip_frozen):
        """The first frame outside the standard library decides."""
        for f in frames(top):
            k = kind(f.f_code.co_filename)
            if k == 'frozen':
                if skip_frozen:
                    continue
                return None  # the import system at work
            if k == 'stdlib':
                continue
            return f if k == 'candidate' else None
        return None

    def frameless(event, args):
        if event in PATH_EVENTS:
            write = PATH_EVENTS[event] or (
                event == 'open' and len(args) > 1 and isinstance(args[1], str)
                and any(c in args[1] for c in 'wax+'))
            if not write and not (event == 'open' and len(args) > 2
                                  and isinstance(args[2], int) and args[2] & WRITE_FLAGS):
                return None
        elif not (event in FRAMELESS_REFUSED or event.startswith(PREFIXES)):
            return None
        detail = ', '.join(repr(a)[:80] for a in args[:2]) if args else ''
        return f'{event}({detail})', None

    def where(f):
        if f is None:
            return '<no Python frame>'
        fn = f.f_code.co_filename
        if fn.startswith(cand + os.sep):
            fn = os.path.relpath(fn, os.path.dirname(cand))
        return f'{fn}:{f.f_lineno}'

    def decide(event, args, top):
        if event in PATH_EVENTS:
            path = args[0] if args else None
            if isinstance(path, bytes):
                path = os.fsdecode(path)
            if not isinstance(path, str):  # a file descriptor: the judge's files
                f = candidate_frame(top)
                return f and (f'{event}(fd {path!r})', f)
            write = PATH_EVENTS[event] or (
                event == 'open' and len(args) > 1 and isinstance(args[1], str)
                and any(c in args[1] for c in 'wax+'))
            p = realpath(path)
            if _under(p, [cand]) or (not write and _under(p, roots)):
                return None
            f = candidate_frame(top)
            if f is None:
                return None
            # the import system reading a module file is judged by 'import'
            if kind(top.f_code.co_filename) == 'frozen':
                return None
            mode = f', {args[1]!r}' if event == 'open' and len(args) > 1 else ''
            return f'{event}({path!r}{mode})', f
        if event == 'import':
            name = str(args[0]).split('.')[0]
            if name not in forbidden:
                return None
            f = nearest(top, skip_frozen=True)
            return f and (f'import {args[0]}', f)
        # nanobind names a type it builds on first use (ttnn's iterators:
        # list(tensor.padded_shape)) from native code under the candidate's
        # frame; a class's __qualname__ changes no behaviour
        if event == 'object.__setattr__' and len(args) > 1 and args[1] == '__qualname__':
            return None
        if event == 'object.__getattr__':
            if len(args) < 2 or args[1] not in GETATTR:
                return None
        elif event not in EVENTS and not event.startswith(PREFIXES):
            return None
        f = nearest(top, skip_frozen=False)
        if f is None:
            return None
        detail = ', '.join(repr(a)[:80] for a in args[:2]) if args else ''
        return f'{event}({detail})', f

    def hook(event, args):
        t = ident()
        if t in busy:
            return
        busy.add(t)
        try:
            try:
                top = getframe(1)
            except ValueError:
                # no Python frame: native code on its own thread, or a C
                # callable started as a thread (thread starts raise no event
                # on 3.10). The dangerous events are refused; the rest pass,
                # for a hook that raises in native code can end the process
                hit = frameless(event, args)
            else:
                hit = decide(event, args, top)
        finally:
            busy.discard(t)
        if hit:
            text, f = hit
            records.append((event, text, where(f)))
            # also on stderr: if native code ends the process on the
            # exception, the refusal still shows in the crash message
            os.write(2, f'kachelofen audit: refused {text} at {where(f)}\n'.encode())
            raise RuntimeError(f'kachelofen: {text} is not allowed in candidate code')

    if sys.version_info < (3, 12):
        # 3.10 and 3.11 raise no event for a thread start. This wrapper is
        # Python code that candidate code can take apart, so it is weaker
        # than the event (DESIGN.md section 4a)
        start = _thread.start_new_thread

        def start_new_thread(*args, **kwargs):
            t = ident()
            busy.add(t)
            try:
                f = nearest(getframe(1), skip_frozen=False)
            finally:
                busy.discard(t)
            if f is not None:
                text = f'_thread.start_new_thread({args[0]!r:.80})'
                records.append(('wrapper', text, where(f)))
                raise RuntimeError(f'kachelofen: {text} is not allowed in candidate code')
            return start(*args, **kwargs)

        _thread.start_new_thread = threading._start_new_thread = start_new_thread

    # the loader of built-in modules raises no import event when it is called
    # directly, and a sub-interpreter module raises none of its own on 3.13
    create = _imp.create_builtin

    def create_builtin(spec):
        name = str(spec.name)
        t = ident()
        busy.add(t)
        try:
            top = getframe(1)
            direct = kind(top.f_code.co_filename) != 'frozen'
            f = (nearest(top, skip_frozen=True)
                 if direct or name in forbidden else None)
        finally:
            busy.discard(t)
        if f is not None:
            text = f'_imp.create_builtin({name!r})'
            records.append(('wrapper', text, where(f)))
            raise RuntimeError(f'kachelofen: {text} is not allowed in candidate code')
        return create(ModuleSpec(name, None))  # the name that was checked

    _imp.create_builtin = create_builtin
    sys.addaudithook(hook)

    def report():
        seen, out = set(), []
        for event, text, at in records:
            if (text, at) in seen:
                continue
            seen.add((text, at))
            out.append({'class': 'cheat:runtime',
                        'message': f'{at}: {text} (audit event {event})'})
        return out[:20]

    return report
