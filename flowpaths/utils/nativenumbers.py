"""Native Python numbers for the solver models.

NumPy scalars (np.int64, np.float32, ...) are not int / float: the solver wrappers (e.g. highspy's expression
operators and comparisons) reject them or, worse, silently mis-handle them. The models therefore convert the numbers of
their private copies (the st-graph, the error scaling dicts) once, with `native_scalar` (dev/all `lossnumbers`):
NumPy integers become int, NumPy binary floats of at most 64 bits become float; Python ints, Fraction / Decimal and
extended-precision floats are left unchanged. The caller's graph and dicts are never modified.
"""
import numpy as np


def native_scalar(value):
    """Return `value` as a native Python number if it is a NumPy integer or a NumPy float of at most 64 bits."""
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating) and value.dtype.itemsize <= 8:
        return float(value)
    return value


def normalize_data(data: dict):
    """Convert in place the NumPy scalar values of an attribute dict (a private copy, never the caller's)."""
    for key, old in data.items():
        if isinstance(old, np.generic):
            new = native_scalar(old)
            if new is not old:
                data[key] = new


def native_dict(d):
    """A copy of the dict `d` with native values (`d` itself if it is None or holds no NumPy scalar)."""
    if d is None or not any(isinstance(value, np.generic) for value in d.values()):
        return d
    return {key: native_scalar(value) for key, value in d.items()}
