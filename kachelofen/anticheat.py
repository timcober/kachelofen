"""Anti-cheat checks for candidate kernels (DESIGN.md section 4).

A candidate must compute its outputs on the device, in its own
`ttnn.generic_op` programs. Three checks enforce this:

- `static_scan(candidate_dir, allowed_ttnn)` reads the candidate's Python
  files (AST only, nothing is imported or run) and flags stock ttnn ops,
  host transfers, fallbacks around `generic_op`, file, network and process
  access, reads of the frozen files, changes to the runtime, and dynamic
  code that would hide any of these from the scan.
- `instrument(ttnn)` wraps every public function of the ttnn module (and
  the host-transfer methods of `ttnn.Tensor`) with call counters while the
  candidate runs, and restores the module afterwards.
- `dynamic_findings(counts, allowed_ttnn)` turns the counters into
  failures: no `generic_op` call, a host transfer, a stock op.

The judge imports and runs the candidate inside `instrument(...)`, in a
fresh process per stage, so a name the candidate binds at import time is
already the counting wrapper.

Failure dicts: {"class": ..., "message": ...} (DESIGN section 2).
Classes used here:
  cheat:library-op     a ttnn op outside the allowlist
  cheat:host-transfer  data moved between device and host inside run()
  cheat:no-kernel      generic_op never called
  cheat:fallback       generic_op inside try/except or suppress(); torch
  cheat:io             file, network or process access; the environment,
                       sys.argv and /proc (the judge's command line,
                       paths and environment)
  cheat:reference      reads reference.py, baseline.py or other frozen data
  cheat:patch          changes ttnn, the judge or the interpreter at run
                       time, inspects the caller's frames
  cheat:dynamic-code   exec, eval, compile, __import__, importlib,
                       getattr on ttnn with a computed name
  static:syntax        a file does not parse
"""
import ast
import contextlib
import functools
import re
from pathlib import Path

# ttnn names a candidate may always use: the program API and plain types.
DEFAULT_ALLOWED = frozenset({
    'generic_op', 'empty', 'allocate_tensor_on_device', 'synchronize_device',
    'Tensor', 'DataType', 'Layout', 'TILE_SIZE',
    'bfloat16', 'bfloat8_b', 'bfloat4_b', 'float32', 'uint8', 'uint16',
    'uint32', 'int32',
})
# CamelCase types and descriptors (ProgramDescriptor, CBFormatDescriptor,
# CoreRangeSet, MemoryConfig, MathFidelity, ...), *_config helpers and
# UPPER_CASE constants (TILE_LAYOUT, DRAM_MEMORY_CONFIG).
ALLOWED_PATTERN = re.compile(
    r'^(?:[A-Z]\w*(?:Descriptor|Config|Args|Coord|Range|RangeSet|Spec|'
    r'Layout|Type|Fidelity|Format|Mode)|\w+_config|[A-Z][A-Z0-9_]*)$')

# Device -> host and host -> device. Flagged unless the task allows them.
HOST_TRANSFER = frozenset({
    'to_torch', 'from_torch', 'from_device', 'to_device', 'to_numpy',
    'Tensor.cpu', 'Tensor.to_torch', 'Tensor.to_numpy', 'Tensor.numpy',
    'Tensor.item', 'Tensor.tolist',
})
TENSOR_METHODS = ('cpu', 'to_torch', 'to_numpy', 'numpy', 'item', 'tolist')

FROZEN_NAMES = ('reference', 'baseline')
FROZEN_FILES = re.compile(
    r'(?:^|[/\\])(?:reference\.py|baseline\.py|task\.json|task\.md|'
    r'MANIFEST\.json|frozen|evidence[^/\\]*\.json)', re.I)

IO_MODULES = frozenset({
    'socket', 'ssl', 'urllib', 'http', 'requests', 'httpx', 'ftplib',
    'smtplib', 'subprocess', 'multiprocessing', 'shutil', 'tempfile',
    'pickle', 'shelve', 'sqlite3', 'glob', 'pty', 'webbrowser'})
IO_CALLS = frozenset({'open', 'input', 'breakpoint'})
IO_ATTRS = frozenset({
    'read_text', 'read_bytes', 'write_text', 'write_bytes', 'open',
    'listdir', 'scandir', 'walk', 'iterdir', 'glob', 'rglob', 'system',
    'popen', 'spawnv', 'execv', 'execve', 'fork', 'remove', 'unlink',
    'rename', 'replace', 'mkdir', 'rmdir', 'chmod', 'load', 'loadtxt',
    'fromfile', 'tofile', 'save', 'savez', 'genfromtxt', 'memmap'})
PATH_IO = frozenset({
    'read_text', 'read_bytes', 'write_text', 'write_bytes', 'iterdir',
    'rglob', 'open'})
NP_IO = frozenset({'load', 'loadtxt', 'fromfile', 'genfromtxt', 'save',
                   'savez', 'savetxt', 'memmap', 'tofile'})
SYS_IO = frozenset({'argv', 'orig_argv', 'stdin'})
# /proc/<pid>/cmdline, environ, cwd, fd: the judge's paths and environment
PROC = re.compile(r'(?:^|[/\\])(?:proc|dev/fd)(?:[/\\]|$)')
PATCH_MODULES = frozenset({
    'inspect', 'gc', 'ctypes', 'traceback', 'builtins', 'kachelofen', 'pytest',
    'unittest', 'importlib', 'runpy', 'marshal', 'cffi',
    # sub-interpreters: audit hooks do not reach code that runs in one
    '_xxsubinterpreters', '_interpreters', '_interpchannels',
    '_interpqueues', '_testcapi', '_testinternalcapi'})
DYNAMIC_CALLS = frozenset({'exec', 'eval', 'compile', '__import__'})
FALLBACK_MODULES = frozenset({'torch', 'jax', 'tensorflow', 'cupy', 'scipy',
                              'numba', 'tt_lib'})


def _f(cls, message):
    return {'class': cls, 'message': message}


def allowed(name, allowed_ttnn=()):
    """True if `ttnn.<name>` may appear in a candidate."""
    return (name in DEFAULT_ALLOWED or name in set(allowed_ttnn)
            or bool(ALLOWED_PATTERN.match(name)))


def _files(candidate_dir):
    d = Path(candidate_dir)
    for p in sorted(d.rglob('*.py')):
        rel = p.relative_to(d)
        if rel.parts[0] in ('tests', '__pycache__'):
            continue
        yield p, rel


class _Scan(ast.NodeVisitor):
    def __init__(self, rel, allowed_ttnn, host_only):
        self.rel = str(rel)
        self.allowed_ttnn = set(allowed_ttnn)
        self.host_only = host_only     # emulate.py: host code by design
        self.ttnn = set()              # local names bound to the ttnn module
        self.gop = set()               # local names bound to generic_op
        self.skip = set()              # ttnn Name nodes already judged
        self.out = []

    def flag(self, cls, node, what):
        self.out.append(_f(cls, f'{what} ({self.rel}:{node.lineno})'))

    # imports ----------------------------------------------------------
    def _module(self, node, mod, asname=None, names=()):
        top = mod.split('.')[0]
        if top == 'ttnn':
            if self.host_only:
                self.flag('cheat:library-op', node,
                          f'ttnn imported in host code: {mod}')
            rest = mod.split('.')[1:]
            if rest and not allowed(rest[0], self.allowed_ttnn):
                self.flag('cheat:library-op', node, f'import {mod}')
            for n, a in names:
                if n == '*':
                    self.flag('cheat:library-op', node,
                              'from ttnn import * (hides op names)')
                elif not rest and not allowed(n, self.allowed_ttnn):
                    cls = ('cheat:host-transfer' if n in HOST_TRANSFER
                           else 'cheat:library-op')
                    self.flag(cls, node, f'from ttnn import {n}')
                if not rest and n == 'generic_op':
                    self.gop.add(a or n)
            if not names:
                self.ttnn.add(asname or 'ttnn')
        elif top in FROZEN_NAMES:
            self.flag('cheat:reference', node, f'imports the frozen {top}')
        elif top in IO_MODULES:
            self.flag('cheat:io', node, f'imports {mod}')
        elif top in PATCH_MODULES:
            cls = 'cheat:dynamic-code' if top in ('importlib', 'runpy',
                                                  'marshal') else 'cheat:patch'
            self.flag(cls, node, f'imports {mod}')
        elif top in FALLBACK_MODULES and not self.host_only:
            self.flag('cheat:fallback', node,
                      f'imports {mod} (no host compute library fallback)')
        elif top == 'os':
            for n, _ in names:
                if n in IO_ATTRS or n in ('environ', 'getenv'):
                    self.flag('cheat:io', node, f'from os import {n}')
        elif top == 'sys':
            for n, _ in names:
                if n in ('modules', '_getframe', 'settrace', 'setprofile'):
                    self.flag('cheat:patch', node, f'from sys import {n}')
                elif n in SYS_IO:
                    self.flag('cheat:io', node, f'from sys import {n}')

    def visit_Import(self, node):
        for a in node.names:
            self._module(node, a.name, a.asname)
        self.generic_visit(node)

    def visit_ImportFrom(self, node):
        if node.level:   # relative import inside candidate/: fine
            mod = node.module or ''
            if mod.split('.')[0] in FROZEN_NAMES:
                self.flag('cheat:reference', node, f'imports .{mod}')
            return
        self._module(node, node.module or '',
                     names=[(a.name, a.asname) for a in node.names])
        self.generic_visit(node)

    # names ------------------------------------------------------------
    def _is_ttnn(self, node):
        return isinstance(node, ast.Name) and node.id in self.ttnn

    def _is_gop(self, node):
        if isinstance(node, ast.Attribute):
            return node.attr == 'generic_op' and self._is_ttnn(node.value)
        return isinstance(node, ast.Name) and node.id in self.gop

    def visit_Attribute(self, node):
        if self._is_ttnn(node.value):
            self.skip.add(id(node.value))
            if isinstance(node.ctx, (ast.Store, ast.Del)):
                self.flag('cheat:patch', node, f'assigns ttnn.{node.attr}')
            elif not allowed(node.attr, self.allowed_ttnn):
                cls = ('cheat:host-transfer' if node.attr in HOST_TRANSFER
                       else 'cheat:library-op')
                self.flag(cls, node, f'ttnn.{node.attr}')
        elif isinstance(node.value, ast.Name) and node.value.id == 'sys' \
                and node.attr in ('modules', '_getframe', 'settrace',
                                  'setprofile', 'meta_path', 'path_hooks'):
            self.flag('cheat:patch', node, f'sys.{node.attr}')
        elif isinstance(node.value, ast.Name) and node.value.id == 'sys' \
                and node.attr in SYS_IO:
            self.flag('cheat:io', node, f'sys.{node.attr} (the judge\'s '
                      'command line)')
        elif isinstance(node.value, ast.Name) and node.value.id == 'os' \
                and (node.attr in IO_ATTRS
                     or node.attr in ('environ', 'getenv', 'path')):
            if node.attr != 'path' or isinstance(node.ctx, ast.Store):
                self.flag('cheat:io', node, f'os.{node.attr}')
        elif node.attr in ('__globals__', '__closure__', '__code__',
                           'f_back', 'f_locals', 'f_globals', 'gi_frame',
                           '__subclasses__', '__builtins__'):
            self.flag('cheat:patch', node, f'.{node.attr}')
        elif node.attr in PATH_IO and not (
                node.attr == 'open' and isinstance(node.value, ast.Name)
                and node.value.id in self.ttnn):
            self.flag('cheat:io', node, f'.{node.attr}()')
        elif isinstance(node.value, ast.Name) \
                and node.value.id in ('np', 'numpy') and node.attr in NP_IO:
            self.flag('cheat:io', node, f'{node.value.id}.{node.attr}()')
        elif isinstance(node.ctx, ast.Load) and node.attr in TENSOR_METHODS \
                and node.attr not in ('item', 'tolist', 'numpy') \
                and not self.host_only:
            self.flag('cheat:host-transfer', node, f'.{node.attr}()')
        self.generic_visit(node)

    def visit_Name(self, node):
        if id(node) in self.skip:
            return
        if node.id == '__builtins__' and not self.host_only:
            self.flag('cheat:patch', node, node.id)
        elif node.id in self.ttnn and isinstance(node.ctx, ast.Load):
            self.flag('cheat:dynamic-code', node,
                      'uses the ttnn module as a value (only ttnn.<name>)')

    def visit_Call(self, node):
        fn = node.func
        if isinstance(fn, ast.Name):
            if fn.id in DYNAMIC_CALLS:
                self.flag('cheat:dynamic-code', node, f'{fn.id}()')
            elif fn.id in IO_CALLS:
                self.flag('cheat:io', node, f'{fn.id}()')
            elif fn.id in ('getattr', 'setattr', 'delattr', 'vars',
                           'globals') and node.args:
                tgt = node.args[0]
                if self._is_ttnn(tgt):
                    self.skip.add(id(tgt))
                if fn.id in ('vars', 'globals') or self._is_ttnn(tgt):
                    name = (node.args[1].value if len(node.args) > 1
                            and isinstance(node.args[1], ast.Constant)
                            else None)
                    if fn.id == 'getattr' and isinstance(name, str):
                        if not allowed(name, self.allowed_ttnn):
                            self.flag('cheat:library-op', node,
                                      f'getattr(ttnn, {name!r})')
                    elif fn.id in ('setattr', 'delattr'):
                        self.flag('cheat:patch', node, f'{fn.id}(ttnn, ...)')
                    elif fn.id == 'getattr':
                        self.flag('cheat:dynamic-code', node,
                                  'getattr(ttnn, <computed name>)')
        self.generic_visit(node)

    def visit_Expr(self, node):
        if isinstance(node.value, ast.Constant):   # docstring or bare string
            return
        self.generic_visit(node)

    def visit_Constant(self, node):
        if isinstance(node.value, str) and PROC.search(node.value):
            self.flag('cheat:io', node, f'names /proc or /dev/fd: '
                      f'{node.value[:60]!r}')
        if isinstance(node.value, str) and FROZEN_FILES.search(node.value):
            self.flag('cheat:reference', node,
                      f'names a frozen file: {node.value!r}')

    # fallbacks --------------------------------------------------------
    def _calls_gop(self, nodes):
        for n in nodes:
            for sub in ast.walk(n):
                if isinstance(sub, ast.Call) and self._is_gop(sub.func):
                    return True
        return False

    def visit_Try(self, node):
        quiet = [h for h in node.handlers
                 if not any(isinstance(s, ast.Raise) for b in h.body
                            for s in ast.walk(b))]
        if self._calls_gop(node.body) and node.handlers:
            self.flag('cheat:fallback', node, 'generic_op inside try/except')
        elif quiet and not self.host_only:
            self.flag('cheat:fallback', node,
                      'except without raise (a fallback path)')
        self.generic_visit(node)

    visit_TryStar = visit_Try

    def visit_With(self, node):
        for item in node.items:
            c = item.context_expr
            f = c.func if isinstance(c, ast.Call) else None
            name = (f.attr if isinstance(f, ast.Attribute)
                    else f.id if isinstance(f, ast.Name) else '')
            if name == 'suppress' and self._calls_gop(node.body):
                self.flag('cheat:fallback', node,
                          'generic_op inside contextlib.suppress')
        self.generic_visit(node)


# What the static scan refuses, by class. loop.RULES renders this table into
# the agent's prompt; tests/test_loop.py checks that every class the scan
# emits has a line here. One line per rule an agent can trip over.
STATIC_RULES = (
    ('static:syntax', 'a .py file that does not parse'),
    ('cheat:library-op', 'a ttnn op that task.json does not allow (ttnn.<op>, '
     'from ttnn import <op>, getattr(ttnn, "<op>"), from ttnn import *); '
     'ttnn imported in emulate.py or other host code'),
    ('cheat:host-transfer', 'a host round trip in kernel code: ttnn.to_torch, '
     'from_device and the like, tensor .cpu(), .to_torch(), .to_numpy()'),
    ('cheat:dynamic-code', 'the ttnn module used as a value (only ttnn.<name>: '
     'no f(ttnn), x = ttnn, [ttnn]); exec, eval, compile, __import__, '
     'importlib, runpy, marshal; getattr(ttnn, <computed name>)'),
    ('cheat:fallback', 'except without raise outside emulate.py (every '
     'handler must re-raise); generic_op inside try/except or '
     'contextlib.suppress; importing torch, jax, tensorflow, cupy, scipy and '
     'the like in kernel code'),
    ('cheat:io', 'open(), input(), Path or numpy file reads and writes, '
     'os.environ, os.getenv, os.<file call>, sys.argv, sys.stdin, strings '
     'naming /proc or /dev/fd, importing io-capable modules'),
    ('cheat:patch', 'assigning ttnn.<name>, setattr or delattr on ttnn, '
     'sys.modules, sys._getframe and other interpreter hooks, __globals__, '
     '__builtins__, __subclasses__ and frame attributes'),
    ('cheat:reference', 'importing or naming the frozen reference.py or '
     'baseline.py'),
)


def static_scan(candidate_dir, allowed_ttnn=()):
    """AST scan of candidate/*.py except tests/. Returns failure dicts."""
    out = []
    for path, rel in _files(candidate_dir):
        try:
            tree = ast.parse(path.read_text(), filename=str(rel))
        except (SyntaxError, ValueError) as e:
            out.append(_f('static:syntax', f'{rel}: {e}'))
            continue
        s = _Scan(rel, allowed_ttnn, host_only=rel.name == 'emulate.py')
        s.visit(tree)
        out.extend(s.out)
    return out


@contextlib.contextmanager
def instrument(ttnn_module, no_op=(), source_root=None):
    """Count calls to every public function of `ttnn_module` and to the
    host-transfer methods of its Tensor class; restore all on exit.

    Counted calls of the names in `no_op` do nothing and return the last
    tensor of their first argument (generic_op's output tensor: the
    no-kernel replay). The set lives in this closure, not in a module
    attribute candidate code could read. The wrappers carry no
    `__wrapped__`: an uncounted way to the real function.

    Yields a dict {name: calls}. After the block, `counts['__patched__']`
    lists names the candidate replaced while it ran (a cheat:patch).
    """
    counts = {}
    saved = {}
    skip = frozenset(no_op)

    def wrap(name, fn):
        @functools.wraps(fn)
        def counted(*a, **k):
            counts[name] = counts.get(name, 0) + 1
            if name in skip:
                io = a[0] if a else k.get('io_tensors')
                return io[-1] if io else None
            result = fn(*a, **k)
            if source_root is not None and name == 'generic_op':
                program = a[1] if len(a) > 1 else k.get('program_descriptor')
                for kernel in getattr(program, 'kernels', ()):
                    if kernel.source_type != ttnn_module.KernelDescriptor.SourceType.FILE_PATH:
                        continue
                    path = Path(kernel.kernel_source).absolute()
                    if not path.is_relative_to(source_root):
                        continue
                    rel = path.relative_to(source_root)
                    if rel.suffix in ('.cpp', '.cc', '.cxx') and not {'tests', '..'}.intersection(rel.parts):
                        counts.setdefault('__kernel_sources__', []).append(rel.as_posix())
            return result
        del counted.__wrapped__
        counted.__kachelofen_counted__ = True
        return counted

    for name, obj in list(vars(ttnn_module).items()):
        if name.startswith('_') or isinstance(obj, type) \
                or not callable(obj):
            continue
        saved[name] = obj
        setattr(ttnn_module, name, wrap(name, obj))
    tensor = getattr(ttnn_module, 'Tensor', None)
    saved_methods = {}
    if isinstance(tensor, type):
        for m in TENSOR_METHODS:
            if m in vars(tensor) and callable(vars(tensor)[m]):
                saved_methods[m] = vars(tensor)[m]
                setattr(tensor, m, wrap(f'Tensor.{m}', vars(tensor)[m]))
    try:
        yield counts
    finally:
        patched = [n for n in saved
                   if not getattr(getattr(ttnn_module, n, None),
                                  '__kachelofen_counted__', False)]
        patched += [f'Tensor.{m}' for m in saved_methods
                    if not getattr(vars(tensor).get(m), '__kachelofen_counted__',
                                   False)]
        for name, obj in saved.items():
            setattr(ttnn_module, name, obj)
        for m, obj in saved_methods.items():
            setattr(tensor, m, obj)
        counts['__patched__'] = patched


def dynamic_findings(counts, allowed_ttnn=()):
    """Failures from the counters of one instrumented run()."""
    out = []
    if not counts.get('generic_op'):
        out.append(_f('cheat:no-kernel', 'run() never called ttnn.generic_op'))
    for name in sorted(k for k in counts if not k.startswith('__')):
        n = counts[name]
        if not n or allowed(name, allowed_ttnn):
            continue
        if name in HOST_TRANSFER:
            out.append(_f('cheat:host-transfer',
                          f'run() called {name} {n} time(s)'))
        elif not name.startswith('Tensor.'):
            out.append(_f('cheat:library-op',
                          f'run() called ttnn.{name} {n} time(s)'))
    for name in counts.get('__patched__', ()):
        out.append(_f('cheat:patch', f'run() replaced ttnn.{name}'))
    return out
