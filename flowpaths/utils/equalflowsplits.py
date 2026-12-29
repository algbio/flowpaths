"""
**Equal-flow splits** for the minimum flow decomposition of a DAG (option `optimize_with_equal_flow_splits` of `MinFlowDecomp`).

If at a vertex $v$ a set $A$ of in-edges and a set $B$ of out-edges have the same total flow, then the paths that enter $v$ through $A$
very probably leave it through $B$. These are the *equations* of Catfish (Shao and Kingsford, IEEE/ACM TCBB 2019), and splitting a
vertex accordingly is a step of Scallop (Shao and Kingsford, Nat. Biotechnol. 2017). There they are steps of heuristics. Here they
are **hypotheses that never affect the correctness** of an exact search:

- every decomposition of the split graph is a decomposition of the original graph, with the same number of paths and the same weights;
- so if no decomposition into $k - 1$ paths exists (proven on the original graph), a decomposition of the split graph into $k$ paths
  is a minimum flow decomposition;
- if the split graph has no decomposition into $k$ paths, nothing is concluded (some split was wrong).

**Reductions.** `split_graph()` repeats, on a multigraph in which every edge stands for a path of the original graph:

1. *Contraction* (exact; Kloster et al., ALENEX 2018, "Y-to-V"): a vertex with one in-edge or one out-edge is removed, and each of its
   in-edges is joined with each of its out-edges; the flow of the new edge is the smaller of the two.
2. *Split*: let $S$ be the set of the balanced pairs $(A, B)$ of $v$ (non-empty sets of in- and out-edges with the same total flow). If all
   pairs of $S$ described groups of paths, then their intersections and complements would be balanced too, so $S$ would consist of all
   unions of $t$ disjoint *blocks* $(A_1, B_1), ..., (A_t, B_t)$ that partition the edges at $v$, and $|S| = 2^t - 1$. If this holds
   and $t \\geq 2$, then $v$ is split into one vertex per block. Otherwise the equalities contradict each other, and $v$ is left alone.

With `rule="pairs"` only the blocks with one in-edge and one out-edge are split off, and the rest of the vertex stays together. With small
flow values, equalities between sums of several edges are often a coincidence, but equal values of two edges rarely are.
A split can increase the minimum number of paths, also with this rule (Shao and Kingsford 2019, Fig. 5).
"""

import networkx as nx

RULES = ("blocks", "pairs")
# A vertex with more in-edges or more out-edges than this is not split (the balanced pairs are enumerated)
MAX_DEGREE = 12
# The orders that split_graph() tries: the direction of the topological order, and whether splits or contractions are done first
VARIANTS = ("forward", "backward", "forward, split_first", "backward, split_first")


def balanced_blocks(in_flows: list, out_flows: list):
    """
    The blocks of a vertex, as a list of `(in, out)`, sorted lists of positions in `in_flows` and `out_flows` (positive integers with the
    same sum), or `None` if there is only one block, or if the balanced pairs contradict each other.
    """
    n_in, n_out = len(in_flows), len(out_flows)
    if sum(in_flows) != sum(out_flows):
        return None
    by_sum = {}
    sums = [0] * (1 << n_out)
    for mask in range(1, 1 << n_out):
        low = mask & -mask
        sums[mask] = sums[mask ^ low] + out_flows[low.bit_length() - 1]
        by_sum.setdefault(sums[mask], []).append(mask)
    max_pairs = (1 << min(n_in, n_out)) - 1  # every block has an in-edge and an out-edge
    pairs = []
    sums = [0] * (1 << n_in)
    for mask in range(1, 1 << n_in):
        low = mask & -mask
        sums[mask] = sums[mask ^ low] + in_flows[low.bit_length() - 1]
        for other in by_sum.get(sums[mask], ()):
            pairs.append((mask, other))
        if len(pairs) > max_pairs:
            return None
    if len(pairs) <= 1 or (len(pairs) + 1) & len(pairs):  # one block, or not 2^t - 1 pairs
        return None
    # The block of an in-edge is the intersection of the pairs that contain it
    blocks = {}
    all_pairs = set(pairs)
    for i in range(n_in):
        block_in, block_out = (1 << n_in) - 1, (1 << n_out) - 1
        for a, b in pairs:
            if a >> i & 1:
                block_in &= a
                block_out &= b
        if (block_in, block_out) not in all_pairs:
            return None
        blocks[(block_in, block_out)] = None
    if (sum(a.bit_count() if hasattr(a, "bit_count") else bin(a).count("1") for a, _ in blocks) != n_in
            or sum(bin(b).count("1") for _, b in blocks) != n_out or (1 << len(blocks)) - 1 != len(pairs)):
        return None
    return [([i for i in range(n_in) if a >> i & 1], [j for j in range(n_out) if b >> j & 1]) for a, b in blocks]


class SplitGraph:
    """
    The result of `split_graph()`: `graph` (a networkx DiGraph with the flow values in `flow_attr`; every edge of the multigraph is
    subdivided by a vertex, since there can be parallel edges), and `original_path()`, which maps its paths to paths of the input graph.
    """

    def __init__(self, edges: dict, flow_attr: str, num_splits: int, num_contractions: int):
        self.num_splits = num_splits
        self.num_contractions = num_contractions
        self.num_edges = len(edges)
        self.flow_attr = flow_attr
        self._expansion = {}
        self.graph = nx.DiGraph()
        for index, (tail, head, flow, expansion) in edges.items():
            node = ("edge", index)
            self._expansion[_name(node)] = expansion
            self.graph.add_edge(_name(tail), _name(node), **{flow_attr: flow})
            self.graph.add_edge(_name(node), _name(head), **{flow_attr: flow})

    def original_path(self, path: list) -> list:
        """The path (list of nodes) of the input graph for a source-to-sink path (list of nodes) of `graph`."""
        nodes = []
        for node in path:
            for edge in self._expansion.get(node, ()):
                if len(nodes) == 0:
                    nodes.append(edge[0])
                nodes.append(edge[1])
        return nodes


def _name(node) -> str:
    # (node names are strings in flowpaths; the vertices of the multigraph are pairs, so that no two names are equal)
    return repr(node)


def _split_graph(G: nx.DiGraph, flow_attr: str, rule: str, max_degree: int, order: list, split_first: bool):
    """The multigraph after the reductions, looking at the vertices in the given order: `(edges, number of splits, number of contractions)`."""
    edges = {}  # index -> [tail, head, flow, original edges]
    out_edges, in_edges = {}, {}
    for u, v, data in G.edges(data=True):
        flow = int(data[flow_attr])
        if flow > 0:
            index = len(edges)
            tail, head = ("node", u), ("node", v)
            edges[index] = [tail, head, flow, ((u, v),)]
            out_edges.setdefault(tail, {})[index] = None
            in_edges.setdefault(head, {})[index] = None
    next_index = len(edges)
    num_splits = num_contractions = 0
    # The inner vertices to look at: contractions first, since they create new equalities
    to_contract = {("node", v): None for v in order if ("node", v) in in_edges and ("node", v) in out_edges}
    to_split = dict(to_contract)

    while to_contract or to_split:
        if to_contract and not (split_first and to_split):
            v = next(iter(to_contract))
            del to_contract[v]
            ins, outs = in_edges.get(v), out_edges.get(v)
            if not ins or not outs or (len(ins) > 1 and len(outs) > 1):
                continue
            touched = {}
            for a in ins:
                for b in outs:
                    tail, head = edges[a][0], edges[b][1]
                    edges[next_index] = [tail, head, min(edges[a][2], edges[b][2]), edges[a][3] + edges[b][3]]
                    out_edges[tail][next_index] = None
                    in_edges[head][next_index] = None
                    next_index += 1
            for a in ins:
                del out_edges[edges[a][0]][a]
                touched[edges[a][0]] = None
            for b in outs:
                del in_edges[edges[b][1]][b]
                touched[edges[b][1]] = None
            for index in [*ins, *outs]:
                del edges[index]
            del in_edges[v], out_edges[v]
            to_split.pop(v, None)
            num_contractions += 1
            for u in touched:
                if in_edges.get(u) and out_edges.get(u):
                    to_contract[u] = to_split[u] = None
            continue

        v = next(iter(to_split))
        del to_split[v]
        ins, outs = list(in_edges.get(v, ())), list(out_edges.get(v, ()))
        if len(ins) < 2 or len(outs) < 2 or len(ins) > max_degree or len(outs) > max_degree:
            continue
        blocks = balanced_blocks([edges[a][2] for a in ins], [edges[b][2] for b in outs])
        if blocks is None:
            continue
        if rule == "pairs":
            single = [block for block in blocks if len(block[0]) == len(block[1]) == 1]
            others = [block for block in blocks if not len(block[0]) == len(block[1]) == 1]
            blocks = single + ([(sorted(i for a, _ in others for i in a), sorted(j for _, b in others for j in b))] if others else [])
            if len(blocks) < 2:
                continue
        del in_edges[v], out_edges[v]
        for position, (block_in, block_out) in enumerate(blocks):
            new = ("part", v, position)
            in_edges[new] = {ins[i]: None for i in block_in}
            out_edges[new] = {outs[j]: None for j in block_out}
            for a in in_edges[new]:
                edges[a][1] = new
            for b in out_edges[new]:
                edges[b][0] = new
            to_contract[new] = None
        num_splits += 1

    return edges, num_splits, num_contractions


def split_graph(G: nx.DiGraph, flow_attr: str, rule: str = "blocks", max_degree: int = MAX_DEGREE, variants=None):
    """
    The split graph (a `SplitGraph`) of the DAG `G` with a conserved flow of non-negative integers in the edge attribute `flow_attr` (edges
    of flow 0 are left out), or `None` if no vertex is split (then the contractions alone would bring nothing new to the models).

    The result of the reductions depends on the order in which the vertices are looked at, so a few orders are tried, and the split graph
    with the fewest edges is returned.
    """
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}, not {rule!r}")
    topological = list(nx.topological_sort(G))
    best = None
    for name in variants or VARIANTS:
        order = topological if "forward" in name else topological[::-1]
        result = _split_graph(G, flow_attr, rule, max_degree, order, "split_first" in name)
        if result[1] > 0 and (best is None or len(result[0]) < len(best[0])):
            best = result
    return SplitGraph(best[0], flow_attr, *best[1:]) if best is not None else None


class SplitGraphModel:
    """A solved `kFlowDecomp` model of `split.graph`, with its solution on the original graph (as `fd_model` of `MinFlowDecomp`)."""

    def __init__(self, model, split: SplitGraph):
        self.model = model
        self.split = split
        self.solver = getattr(model, "solver", None)
        self.solve_statistics = model.solve_statistics

    def is_solved(self) -> bool:
        return self.model.is_solved()

    def is_valid_solution(self) -> bool:
        return self.model.is_valid_solution()

    def get_objective_value(self):
        return self.model.get_objective_value()

    def get_solution(self, remove_empty_paths: bool = False) -> dict:
        solution = dict(self.model.get_solution(remove_empty_paths=remove_empty_paths))
        solution["paths"] = [self.split.original_path(path) for path in solution["paths"]]
        return solution
