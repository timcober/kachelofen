"""Optional per-output checks on emulator values. No device readback."""
import numpy as np


class MissingPadding(ValueError):
    pass


def extent(output, reference):
    spec = output['host_compare']
    if not isinstance(spec, dict) or set(spec) - {'scope', 'logical_shape', 'bits'}:
        raise ValueError('expected host_compare with scope, logical_shape or bits')
    bits = spec.get('bits')
    if 'bits' in spec and (bits, output['dtype']) not in (
            ('float32', 'float32'), ('bf16-widened', 'bfloat16')):
        raise ValueError('bits must match the output dtype (float32 or bf16-widened)')
    scope = spec.get('scope', 'logical')
    if scope not in ('logical', 'padded'):
        raise ValueError('scope must be logical or padded')
    padded = list(np.shape(reference))
    logical = spec.get('logical_shape', padded)
    if (not isinstance(logical, list) or len(logical) != len(padded)
            or any(type(n) is not int or not 0 < n <= p for n, p in zip(logical, padded))):
        raise ValueError(f'logical_shape must fit reference shape {padded}')
    if scope == 'padded' and logical == padded:
        raise MissingPadding('supply a padded reference and a smaller logical_shape')
    return dict(scope=scope, logical_shape=logical, padded_shape=padded,
                checked_shape=padded if scope == 'padded' else logical)


def words(values, bits):
    # Both formats arrive widened to float64. Never silently round an invalid word.
    a = np.asarray(values, np.float64)
    with np.errstate(over='ignore'):
        f = a.astype(np.float32)
    raw = f.view(np.uint32)
    valid = np.isfinite(a) & (a == f)
    if bits == 'bf16-widened':
        valid &= (raw & 0xffff) == 0
    return raw, valid


def prepare(output, actual, reference, metrics):
    metrics.update(extent(output, reference))
    logical, padded = metrics['logical_shape'], metrics['padded_shape']
    if list(actual.shape) == logical and metrics['scope'] == 'padded':
        raise MissingPadding(f'only logical shape {logical} returned, expected {padded}')
    if list(actual.shape) not in (logical, padded):
        raise ValueError(f'actual shape {actual.shape}, expected {logical} or {padded}')
    index = tuple(slice(n) for n in metrics['checked_shape'])
    got, want = np.asarray(actual)[index], np.asarray(reference)[index]
    bits = output['host_compare'].get('bits')
    if bits:
        a, valid = words(got, bits)
        b, exact = words(want, bits)
        if not np.all(exact):
            raise ValueError(f'reference must be finite and exact in {bits}')
        diff = (a != b) | ~valid
        count = int(np.count_nonzero(diff))
        first = list(map(int, np.unravel_index(diff.argmax(), diff.shape))) if count else None
        metrics.update(bits=bits, different_words=count, first_difference=first,
                       signed_zeros=int(np.count_nonzero(diff & (got == 0) & (want == 0))))
    return got, want
