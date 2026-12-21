"""Resolve, fetch and verify Tenstorrent's ttsim simulator at run time.

ttsim (github.com/tenstorrent/ttsim, Apache-2.0) is not vendored here. This
module downloads one release asset from GitHub, checks it against the
SHA-256 digest GitHub publishes for that asset, and caches it under
$KACHELOFEN_CACHE (default ~/.cache/kachelofen). The licence and notice of the release
are fetched next to the library, so a cached copy always carries them.

Version choice, in order:
  1. --version vX.Y.Z (explicit);
  2. the tag tt-metal pins in <TT_METAL_HOME>/tt_metal/ttsim-version
     (the version tt-metal's own CI tests against: the safe default);
  3. --latest: the newest GitHub release (newest features; may be ahead
     of the user's tt-metal).
"""
import hashlib
import json
import os
import platform
import shutil
import urllib.request
from pathlib import Path

REPO = 'tenstorrent/ttsim'
API = f'https://api.github.com/repos/{REPO}'
LIBS = {  # target -> asset stem (x86_64); aarch64 adds '_aarch64'
    'wh': 'libttsim_wh', 'wh_x2': 'libttsim_wh_x2', 'wh_x8': 'libttsim_wh_x8',
    'wh_x32': 'libttsim_wh_x32', 'bh': 'libttsim_bh', 'bh_x2': 'libttsim_bh_x2',
    'bh_x4': 'libttsim_bh_x4', 'bh_x32': 'libttsim_bh_x32', 'qsr': 'libttsim_qsr'}
LICENSE_FILES = ('LICENSE', 'NOTICE')
ENV = {  # as tt-metal's CI sets them (.github/actions/setup-ttsim/action.yml)
    'TT_METAL_SLOW_DISPATCH_MODE': '1',
    'TT_METAL_DISABLE_SFPLOADMACRO': '1'}


def cache_root():
    return Path(os.environ.get('KACHELOFEN_CACHE', Path.home() / '.cache' / 'kachelofen'))


def asset_name(target, machine=None):
    if target not in LIBS:
        raise ValueError(f'unknown target {target}; choose from {sorted(LIBS)}')
    machine = machine or platform.machine()
    suffix = '_aarch64' if machine in ('aarch64', 'arm64') else ''
    if suffix and target == 'bh_x32':
        raise ValueError('bh_x32 is built for x86_64 only (ttsim README)')
    return f'{LIBS[target]}{suffix}.so'


def pinned_version(tt_metal_home):
    """The ttsim tag tt-metal pins, or None if this tt-metal has no pin."""
    f = Path(tt_metal_home) / 'tt_metal' / 'ttsim-version'
    if not f.is_file():
        return None
    tag = f.read_text().strip()
    if not tag:
        raise ValueError(f'{f} is empty')
    return tag


def _get_json(url, opener=urllib.request.urlopen):
    req = urllib.request.Request(url, headers={'Accept': 'application/vnd.github+json',
                                               'User-Agent': 'kachelofen'})
    token = os.environ.get('GITHUB_TOKEN')
    if token:
        req.add_header('Authorization', f'Bearer {token}')
    with opener(req) as r:
        return json.load(r)


def release(tag=None, opener=urllib.request.urlopen):
    url = f'{API}/releases/latest' if tag is None else f'{API}/releases/tags/{tag}'
    return _get_json(url, opener)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _download(url, dest, opener=urllib.request.urlopen):
    req = urllib.request.Request(url, headers={'User-Agent': 'kachelofen'})
    tmp = dest.with_suffix(dest.suffix + '.part')
    with opener(req) as r, open(tmp, 'wb') as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    tmp.replace(dest)


def fetch(target='bh', tag=None, tt_metal_home=None, latest=False,
          opener=urllib.request.urlopen):
    """Return the path of a verified simulator library; download if needed.

    Raises if the asset has no published digest or the digest differs.
    """
    if tag is None and not latest:
        tag = pinned_version(tt_metal_home) if tt_metal_home else None
        if tag is None:
            raise ValueError('no version: pass --version, --latest, or a tt-metal '
                             'checkout with tt_metal/ttsim-version')
    if tag is not None:
        hit = cached(target, tag)
        if hit is not None:  # offline: compute nodes often have no internet
            return hit
    rel = release(None if latest else tag, opener)
    tag = rel['tag_name']
    name = asset_name(target)
    assets = {a['name']: a for a in rel.get('assets', [])}
    if name not in assets:
        raise FileNotFoundError(f'{name} not in ttsim {tag}')
    digest = assets[name].get('digest') or ''
    if not digest.startswith('sha256:'):
        raise ValueError(f'ttsim {tag}/{name}: no sha256 digest published; refusing')
    want = digest.split(':', 1)[1]
    d = cache_root() / 'ttsim' / tag
    d.mkdir(parents=True, exist_ok=True)
    lib = d / name
    if not lib.is_file() or sha256(lib) != want:
        _download(assets[name]['browser_download_url'], lib, opener)
    got = sha256(lib)
    if got != want:
        lib.unlink()
        raise ValueError(f'ttsim {tag}/{name}: sha256 {got} != published {want}')
    for lic in LICENSE_FILES:  # carry the licence with the cached binary
        p = d / lic
        if not p.is_file():
            try:
                _download(f'https://raw.githubusercontent.com/{REPO}/{tag}/{lic}', p, opener)
            except Exception:  # NOTICE may not exist; LICENSE is checked below
                pass
    if not (d / 'LICENSE').is_file():
        raise FileNotFoundError(f'could not fetch the ttsim {tag} LICENSE')
    (d / 'SOURCE.json').write_text(json.dumps(
        {'repo': REPO, 'tag': tag, 'asset': name, 'sha256': got,
         'url': assets[name]['browser_download_url']}, indent=2))
    return lib


def cached(target, tag):
    """A cached library whose sha256 still matches its SOURCE.json, or None."""
    d = cache_root() / 'ttsim' / tag
    lib, src = d / asset_name(target), d / 'SOURCE.json'
    if not (lib.is_file() and src.is_file() and (d / 'LICENSE').is_file()):
        return None
    s = json.loads(src.read_text())
    if s.get('asset') != lib.name or s.get('sha256') != sha256(lib):
        return None
    return lib


SOC = {'wh': 'wormhole_b0_80_arch.yaml', 'bh': 'blackhole_140_arch.yaml',
       'qsr': 'quasar_32_arch_ttsim.yaml'}


def install(lib, tt_metal_home):
    """Lay out a simulator folder as tt-metal's CI does.

    The folder holds libttsim.so and soc_descriptor.yaml; the descriptor is
    copied from the user's own tt-metal tree, so it always matches that tree.
    """
    lib = Path(lib)
    arch = lib.name.split('_')[1].split('.')[0]  # libttsim_bh_x2.so -> bh
    src = Path(tt_metal_home) / 'tt_metal' / 'soc_descriptors' / SOC[arch]
    if not src.is_file():
        raise FileNotFoundError(f'{src} missing: is TT_METAL_HOME a tt-metal tree?')
    d = lib.parent / ('sim-' + lib.stem)
    d.mkdir(exist_ok=True)
    so = d / 'libttsim.so'
    if not so.is_file() or sha256(so) != sha256(lib):
        shutil.copyfile(lib, so)
    shutil.copyfile(src, d / 'soc_descriptor.yaml')
    return d


def environment(sim_home):
    """Environment variables that make TT-Metalium use the simulator."""
    sim_home = Path(sim_home)
    env = dict(ENV)
    env['TT_METAL_SIMULATOR_HOME'] = str(sim_home)
    env['TT_METAL_SIMULATOR'] = str(sim_home / 'libttsim.so')
    if 'qsr' in sim_home.name:
        env['TT_METAL_QUASAR_NOC_API_VERSION'] = '1'
    return env
