"""Offline tests of kachelofen.sim (no network: a fake opener serves GitHub)."""
import hashlib
import io
import json

import pytest

from kachelofen import sim

LIB = b'fake simulator bytes'


def fake_opener(digest, lib=LIB, tag='v9.9.9'):
    def opener(req):
        url = req.full_url
        if '/releases/' in url and 'api.github.com' in url:
            body = json.dumps({'tag_name': tag, 'assets': [{
                'name': 'libttsim_bh.so', 'digest': digest,
                'browser_download_url': 'https://example/libttsim_bh.so'}]}).encode()
        elif url.endswith('.so'):
            body = lib
        elif url.endswith('/LICENSE'):
            body = b'Apache License 2.0'
        else:
            raise OSError('404')
        return io.BytesIO(body)
    return opener


def good_digest():
    return 'sha256:' + hashlib.sha256(LIB).hexdigest()


def test_fetch_verifies_and_carries_licence(tmp_path, monkeypatch):
    monkeypatch.setenv('KACHELOFEN_CACHE', str(tmp_path))
    lib = sim.fetch('bh', tag='v9.9.9', opener=fake_opener(good_digest()))
    assert lib.read_bytes() == LIB
    assert (lib.parent / 'LICENSE').is_file()
    assert json.loads((lib.parent / 'SOURCE.json').read_text())['tag'] == 'v9.9.9'


def test_fetch_refuses_wrong_digest(tmp_path, monkeypatch):
    monkeypatch.setenv('KACHELOFEN_CACHE', str(tmp_path))
    with pytest.raises(ValueError, match='sha256'):
        sim.fetch('bh', tag='v9.9.9', opener=fake_opener('sha256:' + '0' * 64))
    assert not (tmp_path / 'ttsim' / 'v9.9.9' / 'libttsim_bh.so').exists()


def test_fetch_refuses_missing_digest(tmp_path, monkeypatch):
    monkeypatch.setenv('KACHELOFEN_CACHE', str(tmp_path))
    with pytest.raises(ValueError, match='no sha256'):
        sim.fetch('bh', tag='v9.9.9', opener=fake_opener(None))


def test_version_from_tt_metal_pin(tmp_path, monkeypatch):
    monkeypatch.setenv('KACHELOFEN_CACHE', str(tmp_path / 'c'))
    (tmp_path / 'tm' / 'tt_metal').mkdir(parents=True)
    (tmp_path / 'tm' / 'tt_metal' / 'ttsim-version').write_text('v9.9.9\n')
    lib = sim.fetch('bh', tt_metal_home=tmp_path / 'tm', opener=fake_opener(good_digest()))
    assert lib.parent.name == 'v9.9.9'


def test_no_version_source_is_an_error():
    with pytest.raises(ValueError, match='no version'):
        sim.fetch('bh')


def test_aarch64_galaxy_not_built():
    with pytest.raises(ValueError):
        sim.asset_name('bh_x32', machine='aarch64')


def test_cached_library_needs_no_network(tmp_path, monkeypatch):
    monkeypatch.setenv('KACHELOFEN_CACHE', str(tmp_path))
    sim.fetch('bh', tag='v9.9.9', opener=fake_opener(good_digest()))

    def offline(req):
        raise OSError('no network')
    assert sim.fetch('bh', tag='v9.9.9', opener=offline).read_bytes() == LIB


def test_tampered_cache_is_fetched_again(tmp_path, monkeypatch):
    monkeypatch.setenv('KACHELOFEN_CACHE', str(tmp_path))
    lib = sim.fetch('bh', tag='v9.9.9', opener=fake_opener(good_digest()))
    lib.write_bytes(b'changed')
    assert sim.cached('bh', 'v9.9.9') is None
    assert sim.fetch('bh', tag='v9.9.9', opener=fake_opener(good_digest())).read_bytes() == LIB


def test_install_lays_out_ci_folder(tmp_path, monkeypatch):
    monkeypatch.setenv('KACHELOFEN_CACHE', str(tmp_path / 'c'))
    lib = sim.fetch('bh', tag='v9.9.9', opener=fake_opener(good_digest()))
    soc = tmp_path / 'tm' / 'tt_metal' / 'soc_descriptors'
    soc.mkdir(parents=True)
    (soc / 'blackhole_140_arch.yaml').write_text('arch: blackhole')
    d = sim.install(lib, tmp_path / 'tm')
    env = sim.environment(d)
    assert (d / 'libttsim.so').read_bytes() == LIB
    assert (d / 'soc_descriptor.yaml').read_text() == 'arch: blackhole'
    assert env['TT_METAL_SIMULATOR'].endswith('libttsim.so')
    assert env['TT_METAL_SIMULATOR_HOME'] == str(d)
