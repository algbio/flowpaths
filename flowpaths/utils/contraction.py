"""
The unitig contraction of the graphs on which the path (walk) models build their (M)ILPs
(option `optimize_with_unitig_contraction`, see the docs of the optimizations).

A contraction replaces paths of an s-t graph `G` (an [`stDAG`](stdag.md) or an [`stDiGraph`](stdigraph.md)) by single
edges. Every edge `e` of the contracted graph stands for a path of `G`, its *expansion*, and the source-to-sink paths
(or walks) of the contracted graph and of `G` correspond one-to-one, via expansion. The models create their variables
on the contracted graph (so they have fewer variables and constraints), and attach to every contracted edge `e` the
*terms* of some edges of `G` (their flow values, errors, discordance indicators, coverage constraints, ...). These are
edges of `G` that every solution uses exactly as many times as `e` (so their explained flow equals the one of `e`).
The optimum does not change.

`GraphContraction.unitigs(G)`: every maximal path of `G` whose internal nodes have
in-degree 1 and out-degree 1 in `G` (a *chain*) becomes one edge. Every path (walk) uses either the whole chain or
none of it, and it uses all its edges the same number of times. So the terms of all edges of the chain are attached
to the contracted edge. This is exact for all models. Since the degrees are those in the s-t graph, the global source
and sink edges (and thus `additional_starts` and `additional_ends`) are taken into account.

`networkx.DiGraph` cannot hold parallel edges. If contracting a chain would create an edge that already exists (for
example, the two chains of a bubble u -> a -> w, u -> b -> w), the chain is contracted to two edges, keeping its first
internal node; the first of these edges carries the terms of the whole chain. Likewise, chains from the global source
to the global sink (and, in graphs with cycles, chains from a node to itself) keep their first internal node.

With `GraphContraction.identity(G)`, the contracted graph is `G` itself, and every edge is its own expansion; the
models then build exactly the same (M)ILP as without contraction.
"""

from collections.abc import Mapping

import networkx as nx

import flowpaths.utils as utils


class GraphContraction:
    """
    A contraction of an s-t graph `G` (an `stDAG` or an `stDiGraph`) into a contracted s-t graph of the same class,
    with the mappings between their edges. Create it with `identity()` or `unitigs()`.

    The attribute `graph` is the contracted graph. Its global source and sink differ from those of `G`, but its other
    nodes are nodes of `G`, and its edges are called *model edges* below. The edges of `G` are called *original edges*.
    """

    def __init__(self, G, graph, expansions: dict = None, terms: dict = None, groups: dict = None, method: str = "identity"):
        # Use the class methods identity() and unitigs() instead of this constructor.
        self.original = G
        self.graph = graph
        self.method = method
        self.is_identity = expansions is None
        self._expansions = expansions
        self._terms = terms
        self._groups = groups

        # For every original edge, the unique model edge whose expansion contains it (None if there were several)
        self._model_edge_of = None
        # For every original edge, the model edge to whose terms it is attached (computed when first needed)
        self._terms_model_edge_of = None
        if not self.is_identity:
            self._model_edge_of = dict()
            for model_edge, expansion in self._expansions.items():
                for original_edge in expansion:
                    if original_edge in self._model_edge_of:
                        self._model_edge_of[original_edge] = None
                    else:
                        self._model_edge_of[original_edge] = model_edge

    # ------------------------------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------------------------------

    @classmethod
    def identity(cls, G):
        """The trivial contraction: the contracted graph is `G`, and every edge stands for itself."""
        return cls(G, G)

    @classmethod
    def unitigs(cls, G, model_edges: list = None):
        """
        Contracts every maximal path whose internal nodes have in-degree and out-degree 1 in `G` (a chain) into
        one edge, or into two edges if one edge would be parallel to another edge (see the module documentation).
        The terms of all edges of a chain are attached to its first model edge. `model_edges` are the model edges
        computed by `unitig_model_edges(G)`, if already available.
        """
        if model_edges is None:
            model_edges = unitig_model_edges(G)
        return cls._from_model_edges(G, model_edges, method="unitigs")

    @classmethod
    def _from_model_edges(cls, G, model_edges: list, method: str):
        # Builds the contracted s-t graph (of the same class as G) from the model edges, given as tuples
        # (edge, expansion, terms, group index), where the edges use the global source and sink of G.
        import flowpaths.stdag as stdag
        import flowpaths.stdigraph as stdigraph

        source, sink = G.source, G.sink
        base_graph = nx.DiGraph()
        base_graph.graph["id"] = f"{G.id}_contracted"
        additional_starts, additional_ends = [], []
        for (u, v), _, _, _ in model_edges:
            if u != source:
                base_graph.add_node(u)
            if v != sink:
                base_graph.add_node(v)
            if u == source:
                additional_starts.append(v)
            elif v == sink:
                additional_ends.append(u)
            else:
                base_graph.add_edge(u, v)

        if isinstance(G, stdag.stDAG):
            graph = stdag.stDAG(base_graph, additional_starts=additional_starts, additional_ends=additional_ends)
        elif isinstance(G, stdigraph.stDiGraph):
            graph = stdigraph.stDiGraph(base_graph, additional_starts=additional_starts, additional_ends=additional_ends)
        else:
            utils.logger.error(f"{__name__}: Cannot contract a graph of type {type(G)}.")
            raise ValueError(f"Cannot contract a graph of type {type(G)}.")

        def rename(edge):
            u, v = edge
            return (graph.source if u == source else u, graph.sink if v == sink else v)

        expansions, terms, group_members = dict(), dict(), dict()
        group_of = dict()
        for edge, expansion, edge_terms, group_index in model_edges:
            model_edge = rename(edge)
            expansions[model_edge] = expansion
            terms[model_edge] = edge_terms
            group_members.setdefault(group_index, []).append(model_edge)
            group_of[model_edge] = group_index
        groups = {model_edge: tuple(group_members[group_of[model_edge]]) for model_edge in expansions}

        # Sanity check: the contracted graph has exactly the model edges
        if graph.number_of_edges() != len(expansions) or any(not graph.has_edge(*edge) for edge in expansions):
            utils.logger.error(f"{__name__}: The contracted graph does not match the contracted edges. This should not happen.")
            raise Exception("The contracted graph does not match the contracted edges. This should not happen.")

        return cls(G, graph, expansions=expansions, terms=terms, groups=groups, method=method)

    # ------------------------------------------------------------------------------------------
    # Mappings
    # ------------------------------------------------------------------------------------------

    def get_expansion(self, model_edge) -> tuple:
        """The original edges (a path of `G`, in order) for which the model edge stands."""
        if self.is_identity:
            return (model_edge,)
        return self._expansions[model_edge]

    def get_terms(self, model_edge) -> tuple:
        """
        The original edges whose terms are attached to the model edge. Every solution uses each of them exactly as many
        times as the model edge. Every original edge is attached to exactly one model edge.
        """
        if self.is_identity:
            return (model_edge,)
        return self._terms[model_edge]

    def get_unitig_edges(self, model_edge) -> tuple:
        """
        The original edges that every solution uses exactly as many times as the model edge: those of the expansions
        of the model edges of its group (in the unitig contraction, the one or two model edges of its unitig).
        """
        if self.is_identity:
            return (model_edge,)
        return tuple(edge for group_edge in self._groups[model_edge] for edge in self._expansions[group_edge])

    def get_model_edge(self, original_edge):
        """
        The model edge whose expansion contains the original edge, or `None` if `original_edge` is not an edge of `G`.
        """
        if self.is_identity:
            return original_edge
        return self._model_edge_of.get(original_edge)

    def get_terms_model_edge(self, original_edge):
        """
        The model edge to whose terms the original edge is attached (see `get_terms()`), or `None` if `original_edge`
        is not an edge of `G`. It differs from `get_model_edge()` only for a chain contracted to two model edges.
        """
        if self.is_identity:
            return original_edge
        if self._terms_model_edge_of is None:
            self._terms_model_edge_of = {
                edge: model_edge for model_edge, terms in self._terms.items() for edge in terms}
        return self._terms_model_edge_of.get(original_edge)

    def get_edge_length(self, model_edge, length_attr: str = None, number=lambda value: value):
        """
        The length of the model edge: the sum of the lengths (attribute `length_attr`, 1 if missing) of the original
        edges of its expansion, each converted by `number` (that of the solver, see `SolverWrapper.number`).
        """
        if self.is_identity:
            return number(self.original.edges[model_edge].get(length_attr, 1))
        return sum(number(self.original.edges[edge].get(length_attr, 1)) for edge in self._expansions[model_edge])

    def map_trusted_edges(self, edges):
        """
        Maps a set of original edges that every solution covers (trusted edges) to the set of model edges that every
        solution covers: the model edges that are used together with (the unique model edge containing) one of them.
        """
        if self.is_identity or edges is None:
            return edges
        trusted_model_edges = set()
        for edge in edges:
            model_edge = self._model_edge_of.get(tuple(edge))
            if model_edge is not None:
                trusted_model_edges.update(self._groups[model_edge])
        return trusted_model_edges

    def map_edge_sequence(self, edges: list) -> list:
        """
        Maps a sequence of original edges (for example, a safe path or a safe sequence) to the sequence of the model
        edges containing them, without consecutive repetitions. If a path of `G` contains the original sequence, then the
        corresponding path of the contracted graph contains the returned sequence.
        """
        if self.is_identity:
            return edges
        model_edges = []
        for edge in edges:
            model_edge = self._model_edge_of.get(tuple(edge))
            if model_edge is not None and (len(model_edges) == 0 or model_edges[-1] != model_edge):
                model_edges.append(model_edge)
        return model_edges

    def map_edge_multiset(self, edges: list, length_attr: str = None, number=lambda value: value) -> list:
        """
        Maps a list of original edges (for example, a subpath or subset constraint) to a list of triples
        `(model edge, count, length)`, one per model edge containing some of them (in order of first appearance),
        where `count` is the number of original edges in the list (with repetitions) contained in the model edge, and
        `length` is the sum of their lengths (attribute `length_attr`, 1 if missing), each converted by `number` (that
        of the solver, see `SolverWrapper.number`).

        A path (walk) uses all these original edges if and only if it uses the model edge, so a coverage constraint
        on the original edges becomes a constraint on the model edges with coefficients `count` (or `length`).

        Raises `ValueError` if some original edge is not an edge of `G`.
        """
        triples = dict()
        for edge in edges:
            edge = tuple(edge)
            model_edge = self.get_model_edge(edge)
            if model_edge is None or not self.original.has_edge(*edge):
                utils.logger.error(f"{__name__}: The edge {edge} is not contained in a unique contracted edge.")
                raise ValueError(f"The edge {edge} is not contained in a unique contracted edge.")
            count, length = triples.get(model_edge, (0, 0))
            triples[model_edge] = (count + 1, length + number(self.original.edges[edge].get(length_attr, 1)))
        return [(model_edge, count, length) for model_edge, (count, length) in triples.items()]

    def expand_path(self, nodes: list) -> list:
        """
        Expands a path (or walk) of the contracted graph, given as its list of nodes, to the corresponding list of
        nodes of `G`. The global source and sink of the contracted graph are mapped to those of `G`.
        """
        if self.is_identity or len(nodes) == 0:
            return nodes
        expanded = [self._rename_node(nodes[0])]
        for u, v in zip(nodes[:-1], nodes[1:]):
            expanded.extend(edge[1] for edge in self._expansions[(u, v)])
        return expanded

    def contract_path(self, nodes: list) -> list:
        """
        Contracts a path (or walk) of `G` from its global source to its global sink, given as its list of nodes, to
        the corresponding list of nodes of the contracted graph.
        """
        if self.is_identity or len(nodes) == 0:
            return nodes
        model_edges = self.map_edge_sequence(list(zip(nodes[:-1], nodes[1:])))
        if len(model_edges) == 0:
            return []
        return [model_edges[0][0]] + [edge[1] for edge in model_edges]

    def _rename_node(self, node):
        if node == self.graph.source:
            return self.original.source
        if node == self.graph.sink:
            return self.original.sink
        return node

    # ------------------------------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------------------------------

    def get_statistics(self) -> dict:
        """Numbers of nodes and edges before and after the contraction."""
        return {
            "contraction_method": self.method,
            "original_edge_number": self.original.number_of_edges(),
            "original_node_number": self.original.number_of_nodes(),
            "contracted_edge_number": self.graph.number_of_edges(),
            "contracted_node_number": self.graph.number_of_nodes(),
        }


class OriginalEdgeView(Mapping):
    """
    A read-only view, keyed by the edges of the original graph `G`, of a dictionary of the (M)ILP keyed by the model
    edges (see `OriginalEdgeKeyed`). Every original key is mapped to the key of the model edge to which its edge is
    attached (many-to-one: all the edges of a chain read the same variable or value). A key of the model dictionary
    itself (for example, an edge of `G_model` out of its global source) is also accepted. Iterating gives the original
    keys only.
    """

    __slots__ = ("_model", "_to_model", "_original_keys")

    def __init__(self, model_dict, to_model, original_keys):
        self._model = model_dict
        self._to_model = to_model
        self._original_keys = original_keys

    def __getitem__(self, key):
        model_key = self._to_model(key)
        if model_key is not None:
            try:
                return self._model[model_key]
            except KeyError:
                pass
        return self._model[key]

    def __iter__(self):
        return self._original_keys()

    def __len__(self):
        return sum(1 for _ in self._original_keys())

    def __repr__(self):
        return f"OriginalEdgeView({dict(self.items())!r})"


class OriginalEdgeKeyed:
    """
    Descriptor of the model attributes keyed by edges (`edge_vars[(u, v, i)]`, `edge_errors_vars[(u, v)]`, ...).

    The model builds them on the model graph `G_model` (its contraction, see `GraphContraction`), and stores them in
    the attribute `_model_<name>` (keyed by model edges; assigning `<name>` assigns it). Reading `<name>` gives the
    dictionary itself without contraction, otherwise an `OriginalEdgeView` keyed by the edges of `G`, so that code
    written for the uncontracted model keeps working.

    With `representative=None`, the keys are tuples `(u, v, ...)` whose edge `(u, v)` is a model edge: an original
    edge is mapped to the model edge whose expansion contains it (`GraphContraction.get_model_edge()`), or, with
    `terms=True` (per-edge quantities such as the products `pi_vars`), to the model edge to whose terms it is attached
    (`GraphContraction.get_terms_model_edge()`). Otherwise the keys are original edges (the representatives of groups
    of edges sharing a variable), and `representative` is the name of the model attribute mapping every original edge
    to the representative of its group.
    """

    def __init__(self, representative: str = None, terms: bool = False):
        self.representative = representative
        self.terms = terms

    def __set_name__(self, owner, name):
        self.name = name
        self.model_name = "_model_" + name
        self.cache_name = "_view_" + name

    def __set__(self, obj, value):
        obj.__dict__[self.model_name] = value

    def __get__(self, obj, objtype=None):
        if obj is None:
            return self
        attributes = obj.__dict__
        if self.model_name not in attributes:
            raise AttributeError(f"'{type(obj).__name__}' object has no attribute '{self.name}'")
        model_dict = attributes[self.model_name]
        graph_contraction = attributes.get("contraction", None)
        if model_dict is None or not isinstance(graph_contraction, GraphContraction) or graph_contraction.is_identity:
            return model_dict
        representative = None
        if self.representative is not None:
            representative = attributes.get(self.representative, None)
            if representative is None:
                return model_dict
        cached = attributes.get(self.cache_name, None)
        if cached is not None and cached[0] is model_dict and cached[1] is graph_contraction and cached[2] is representative:
            return cached[3]
        view = (
            _edge_index_view(model_dict, graph_contraction, self.terms)
            if representative is None
            else _representative_view(model_dict, representative)
        )
        attributes[self.cache_name] = (model_dict, graph_contraction, representative, view)
        return view


def _edge_index_view(model_dict, graph_contraction: GraphContraction, terms: bool) -> OriginalEdgeView:
    # Keys (u, v, ...) with (u, v) an edge: (u, v) is mapped to its model edge
    get_model_edge = graph_contraction.get_terms_model_edge if terms else graph_contraction.get_model_edge
    get_original_edges = graph_contraction.get_terms if terms else graph_contraction.get_expansion

    def to_model(key):
        if not isinstance(key, tuple) or len(key) < 2:
            return None
        model_edge = get_model_edge(key[:2])
        if model_edge is None:
            return None
        return model_edge + key[2:]

    def original_keys():
        for key in model_dict:
            for edge in get_original_edges(key[:2]):
                yield edge + key[2:]

    return OriginalEdgeView(model_dict, to_model, original_keys)


def _representative_view(model_dict, representative: dict) -> OriginalEdgeView:
    # Keys are original edges, mapped to the representative of their group
    def to_model(key):
        try:
            return representative.get(key, None)
        except TypeError:
            return None

    def original_keys():
        for edge, edge_representative in representative.items():
            if edge_representative in model_dict:
                yield edge

    return OriginalEdgeView(model_dict, to_model, original_keys)


def unitig_model_edges(G) -> list:
    """
    The model edges of the unitig contraction of the s-t graph `G` (see `GraphContraction.unitigs()`), as tuples
    `(edge, expansion, terms, group index)`, where the edges use the global source and sink of `G`. Their number
    divided by the number of edges of `G` is the fraction of edges kept by the contraction (see `kept_fraction()`).
    """
    source, sink = G.source, G.sink

    def is_internal(v):
        return v != source and v != sink and G.in_degree(v) == 1 and G.out_degree(v) == 1

    chains = []
    in_some_chain = set()
    for u, w in G.edges():
        if is_internal(u):
            continue
        chain = [(u, w)]
        while is_internal(w):
            x = next(iter(G.successors(w)))
            chain.append((w, x))
            w = x
        chains.append(chain)
        in_some_chain.update(chain)
    # Only in graphs with cycles: the edges of cycles made of internal nodes are not reachable from a node that is
    # not internal, so they cannot be used by any walk from the source. We keep them as they are.
    for edge in G.edges():
        if edge not in in_some_chain:
            chains.append([edge])

    # The node pairs taken by the edges that are not contracted
    taken = {chain[0] for chain in chains if len(chain) == 1}
    model_edges = []  # tuples (model edge, expansion, terms, group index)
    for group_index, chain in enumerate(chains):
        if len(chain) == 1:
            model_edges.append((chain[0], tuple(chain), tuple(chain), group_index))
            continue
        first, last = chain[0][0], chain[-1][1]
        if (first, last) not in taken and first != last and not (first == source and last == sink):
            taken.add((first, last))
            model_edges.append(((first, last), tuple(chain), tuple(chain), group_index))
        else:
            # We keep the first internal node of the chain, which is not an endpoint of any other model edge
            middle = chain[0][1]
            model_edges.append((chain[0], (chain[0],), tuple(chain), group_index))
            model_edges.append(((middle, last), tuple(chain[1:]), tuple(), group_index))
    return model_edges


def kept_fraction(G, model_edges: list = None) -> float:
    """The fraction of the edges of `G` kept by the unitig contraction (1 if `G` has no edges)."""
    if model_edges is None:
        model_edges = unitig_model_edges(G)
    return len(model_edges) / max(1, G.number_of_edges())


def group_by_value(terms: list) -> list:
    """
    Groups `(value, factor, edge)` triples by value (in order of first appearance), and returns a list of triples
    `(value, sum of the factors, list of edges)`.

    A sum of terms `factor * |value - x|` over the original edges attached to a model edge (whose explained flow is
    `x`) equals the sum, over the groups, of `(sum of the factors) * |value - x|`: a convex piecewise-linear function
    with one term per distinct value.
    """
    groups = dict()
    for value, factor, edge in terms:
        if value not in groups:
            groups[value] = [0, []]
        groups[value][0] += factor
        groups[value][1].append(edge)
    return [(value, factor, edges) for value, (factor, edges) in groups.items()]


def undominated_error_lines(terms: list) -> tuple:
    """
    For a list of `(value f, factor c)` pairs with `c > 0`, the constraints `c * |f - x| <= S` for all pairs (with
    `x >= 0`) are equivalent to the constraints

    - `c * (f - x) <= S` for the pairs in the first returned list, and
    - `c * (x - f) <= S` for the pairs in the second returned list,

    where a pair is left out of a list when its line is dominated on `x >= 0` by the line of another pair (for equal
    factors, only the largest value is kept in the first list, and the smallest in the second one). A single pair is
    returned in both lists.
    """
    terms = list(dict.fromkeys(terms))
    if len(terms) <= 1:
        return terms, terms

    def dominated(i, j, decreasing):
        # Whether the line of pair i is dominated by the line of pair j on x >= 0 (ties broken by index)
        (fi, ci), (fj, cj) = terms[i], terms[j]
        if decreasing:
            # c * f - c * x
            at_zero, slope = (cj * fj, ci * fi), (-cj, -ci)
        else:
            # c * x - c * f
            at_zero, slope = (-cj * fj, -ci * fi), (cj, ci)
        if at_zero[0] < at_zero[1] or slope[0] < slope[1]:
            return False
        if at_zero[0] == at_zero[1] and slope[0] == slope[1]:
            return j < i
        return True

    decreasing = [terms[i] for i in range(len(terms)) if not any(dominated(i, j, True) for j in range(len(terms)) if j != i)]
    increasing = [terms[i] for i in range(len(terms)) if not any(dominated(i, j, False) for j in range(len(terms)) if j != i)]
    return decreasing, increasing


def get_edge_error_groups(contraction: GraphContraction, flow_attr: str, edges_to_ignore, additional_edges, error_scaling: dict) -> tuple:
    """
    For the models with one error variable per edge (`kLeastAbsErrors` and `kLeastAbsErrorsCycles`): groups the edges
    with an error term (those of the original graph not in `edges_to_ignore` nor in `additional_edges`) by the model edge
    to which they are attached, and by flow value. The edges of a group have the same error in every solution, so they
    can share one error variable, keyed by the first edge of the group (its *representative*), whose coefficient in the
    objective is the sum of their error scaling factors (`error_scaling`, 1 if missing). Without contraction, every edge
    is its own group.

    Returns a pair `(groups, representative)`, where `groups` is a list of tuples
    `(model edge, flow value, sum of the error scaling factors, representative)`, in the order of the model edges, and
    `representative` maps every edge with an error term to the representative of its group.
    """
    G = contraction.original
    groups, representative = [], dict()
    for model_edge in contraction.graph.edges():
        terms = [
            (G.edges[edge][flow_attr], error_scaling.get(edge, 1), edge)
            for edge in contraction.get_terms(model_edge)
            if edge not in edges_to_ignore and edge not in additional_edges
        ]
        for value, factor, edges in group_by_value(terms):
            groups.append((model_edge, value, factor, edges[0]))
            for edge in edges:
                representative[edge] = edges[0]
    return groups, representative


def get_additional_edge_groups(contraction: GraphContraction, additional_edges) -> tuple:
    """
    For the models with additional edges and a usage penalty: groups the additional edges by the model edge to which
    they are attached. The edges of a group are used by the same paths (walks), so they can share one binary variable
    "used", keyed by the first edge of the group (its *representative*), whose coefficient in the objective is the
    number of edges of the group (times the penalty). Without contraction, every additional edge is its own group.

    Returns a pair `(groups, representative)`, where `groups` is a list of tuples
    `(model edge, representative, number of edges)`, and `representative` maps every additional edge to the
    representative of its group.
    """
    groups, representative = [], dict()
    if len(additional_edges) == 0:
        return groups, representative
    for model_edge in contraction.graph.edges():
        edges = [edge for edge in contraction.get_terms(model_edge) if edge in additional_edges]
        if len(edges) > 0:
            groups.append((model_edge, edges[0], len(edges)))
            for edge in edges:
                representative[edge] = edges[0]
    return groups, representative


def contract_if_useful(G, option, given: bool, max_kept_fraction: float) -> tuple:
    """
    The decision of the option `optimize_with_unitig_contraction` of the models (see `_contract_graph()` of
    [AbstractPathModelDAG](abstract-path-model.md) and [AbstractWalkModelDiGraph](abstract-walk-model.md)).

    Returns `(contraction, statistics)`: the unitig contraction of `G` if `option` is not False, the contraction removes
    some edge and (with `option` None, the default) it keeps at most `max_kept_fraction` of the edges of `G`; otherwise
    the identity. `statistics` has the decision (prefixed by "given" or "default", by `given`), the kept fraction and,
    if applied, the numbers of nodes and edges before and after the contraction.
    """
    prefix = "given" if given else "default"
    if option is False:
        return GraphContraction.identity(G), {"decision": f"{prefix}: off"}
    model_edges = unitig_model_edges(G)
    kept = kept_fraction(G, model_edges)
    if kept >= 1:
        reason = "off (nothing to contract)"
    elif option is None and kept > max_kept_fraction:
        reason = f"off (kept fraction {kept:.3g} > {max_kept_fraction})"
    else:
        reason = "on" if option else f"on (kept fraction {kept:.3g} <= {max_kept_fraction})"
    statistics = {"decision": f"{prefix}: {reason}", "kept_fraction": kept}
    if not reason.startswith("on"):
        return GraphContraction.identity(G), statistics
    contraction = GraphContraction.unitigs(G, model_edges)
    statistics.update(contraction.get_statistics())
    return contraction, statistics
