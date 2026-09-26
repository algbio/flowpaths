"""
A cache for the preprocessing steps that do not depend on the number k of paths (walks), shared by the models that a
loop over k builds with the same input.

`MinFlowDecomp` and `MinFlowDecompCycles` solve `kFlowDecomp` (`kFlowDecompCycles`) models for k = L, L+1, ..., and
`NumPathsOptimization` solves models of a given type for k = L, L+1, .... Without a cache, every such model recomputes
the same preprocessing: the construction of the st-graph (`stDAG` or `stDiGraph`), the width, the greedy
decomposition and the flow-safe paths (`kFlowDecomp`), the maximal safe sequences via dominators (O(m^2)), the
antichain choosing the safe sequences fixed to distinct paths (a min-cost flow), and the edges fixed to 0 in each path
of the (M)ILP.

With the optimization option `"optimize_with_cache_across_k"` (default `True`), the loop creates a
`PreprocessingCache` and passes it to its models with the internal optimization option `"preprocessing_cache"`. The
models then build their st-graph only once (the first model stores it in the cache, the other ones reuse it), and
store the other preprocessing results in the cache, *anchored* to their st-graph: a result is reused only by a model
with the very same st-graph object. The models, and thus their solutions, are identical with and without the cache.

The loop must guarantee that its models differ only in k (and in their time limit).
"""

import time


class PreprocessingCache:
    """
    A dictionary of preprocessing results. The values must not be modified by the callers (copy them first).

    The cache is shared, never copied: `copy.copy` and `copy.deepcopy` return the cache itself (so that deep copies
    of the optimization options, e.g. in `NumPathsOptimization`, still share it).
    """

    def __init__(self):
        self._entries = dict()
        self._st_graphs = dict()
        self.hits = 0
        self.misses = 0
        self.compute_time = 0.0

    def get_st_graph(self, key, compute):
        """Returns the st-graph (`stDAG` or `stDiGraph`) stored for `key`, building it with `compute()` if needed."""
        if key in self._st_graphs:
            self.hits += 1
            return self._st_graphs[key]
        start_time = time.perf_counter()
        st_graph = compute()
        self.compute_time += time.perf_counter() - start_time
        self._st_graphs[key] = st_graph
        self.misses += 1
        return st_graph

    def holds_st_graph(self, st_graph) -> bool:
        """Whether `st_graph` is one of the st-graphs of the cache (only then its preprocessing is cached)."""
        return any(g is st_graph for g in self._st_graphs.values())

    def get(self, key, compute, anchor=None):
        """
        Returns the value stored for `key` and `anchor` (compared by identity), computing it with `compute()` and
        storing it if needed. The cache keeps a reference to `anchor`, so that its `id` is not reused by another
        object while the cache exists.
        """
        full_key = (key, id(anchor))
        entry = self._entries.get(full_key)
        if entry is not None and entry[0] is anchor:
            self.hits += 1
            return entry[1]
        start_time = time.perf_counter()
        value = compute()
        self.compute_time += time.perf_counter() - start_time
        self._entries[full_key] = (anchor, value)
        self.misses += 1
        return value

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    def __repr__(self):
        return f"PreprocessingCache(entries={len(self._entries)}, hits={self.hits}, misses={self.misses})"


def get_cache(optimization_options) -> PreprocessingCache:
    """The cache passed in `optimization_options` (key `"preprocessing_cache"`), or `None`."""
    if not optimization_options:
        return None
    cache = optimization_options.get("preprocessing_cache", None)
    return cache if isinstance(cache, PreprocessingCache) else None


def cached(cache: PreprocessingCache, key, compute, anchor=None):
    """`cache.get(key, compute, anchor)`, or just `compute()` if `cache` is `None`."""
    if cache is None:
        return compute()
    return cache.get(key, compute, anchor=anchor)


def cached_st_graph(cache: PreprocessingCache, key, compute):
    """`cache.get_st_graph(key, compute)`, or just `compute()` if `cache` is `None`."""
    if cache is None:
        return compute()
    return cache.get_st_graph(key, compute)


def cache_for_st_graph(optimization_options, st_graph) -> PreprocessingCache:
    """The cache passed in `optimization_options`, if `st_graph` comes from it (otherwise the preprocessing of the
    model cannot be shared with the other models of the loop), else `None`."""
    cache = get_cache(optimization_options)
    if cache is not None and cache.holds_st_graph(st_graph):
        return cache
    return None


class CacheDefaults:
    """Default value of the option enabling the cache in the loops over k."""
    optimize_with_cache_across_k = True


def new_cache_if_enabled(optimization_options) -> PreprocessingCache:
    """A new `PreprocessingCache` if the option `"optimize_with_cache_across_k"` is on (the default), else `None`."""
    optimization_options = optimization_options or {}
    if optimization_options.get("optimize_with_cache_across_k", CacheDefaults.optimize_with_cache_across_k):
        return PreprocessingCache()
    return None
