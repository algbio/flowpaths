"""Canonical native-solver scalar types on the private loss-model inputs.

NumPy scalars can otherwise select their own arithmetic before a symbolic solver
expression. Convert only integer scalars and binary floats of at most 64 bits;
Python arbitrary-precision integers, Fraction/Decimal and extended floats remain
unchanged. Callers pass the copied/expanded internal graph, never the input graph.
"""
import numpy as np


def native_scalar(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating) and value.dtype.itemsize <= 8:
        return float(value)
    return value


def normalize_graph(graph, flow_attr):
    for _, _, data in graph.edges(data=True):
        if flow_attr in data:
            old = data[flow_attr]
            value = native_scalar(old)
            if value is not old:
                data[flow_attr] = value
