"""Random small instances of the models supported with external_solver="cpsat", for the differential tests of
test_cpsat_backend.py (CP-SAT against the other solvers and, on the smallest instances, against brute force).

`random_case(family, seed)` returns a `Case`; `solve(case, solver)` returns `(status, value)` after checking the returned
solution independently of flowpaths (`Case.check`); `brute_force(case)` returns the optimum by enumeration, or
`NotImplemented`. With `None` as value, the instance is infeasible.
"""
import itertools
import math
import random
from fractions import Fraction

import networkx as nx
import numpy as np

import flowpaths as fp

ALL_OFF = {
    "optimize_with_greedy": False, "optimize_with_flow_safe_paths": False, "optimize_with_safe_paths": False,
    "optimize_with_safe_sequences": False, "optimize_with_safe_zero_edges": False,
    "optimize_with_subpath_constraints_as_safe_sequences": False,
    "optimize_with_symmetry_breaking_lexicographic_paths": False, "optimize_with_lp_tightening_constraints": False,
    "optimize_with_unitig_contraction": False, "optimize_with_product_flow_conservation": False,
    "optimize_with_exact_flow_certificate": False, "optimize_with_smallk_loss_dp": False,
    "optimize_with_objective_bound_trusted_edges": False, "optimize_with_given_weights_safety": False,
    "optimize_with_affine_decomposition": False, "optimize_with_catfish": False, "optimize_with_mfdw": False,
    "optimize_with_restricted_weights_probe": False, "optimize_with_split_weights": False,
    "optimize_with_split_weight_classes": False, "optimize_with_anchored_split": False,
    "optimize_with_junction_refinement": False, "optimize_with_junction_mfdw_rescue": False,
    "optimize_with_fdsc_heuristic": False, "optimize_with_min_flow_cover": False,
    "optimize_with_exact_flow_delegation": False, "optimize_with_interval_tightening": False,
    "optimize_with_zero_edge_pruning": False, "optimize_with_constraint_closure": False,
    "optimize_with_delta_bounds": False,
}
# Options set at random on top of the defaults or of ALL_OFF
TOGGLES = [
    {"optimize_with_product_flow_conservation": True}, {"optimize_with_product_flow_conservation": False},
    {"optimize_with_unitig_contraction": True}, {"optimize_with_unitig_contraction": False},
    {"optimize_with_symmetry_breaking_lexicographic_paths": True}, {"optimize_with_lp_tightening_constraints": True},
    {"optimize_with_tight_weight_bounds": False}, {"optimize_with_safe_sequences": False},
    {"optimize_with_safety_as_subpath_constraints": True}, {"optimize_with_safety_as_subset_constraints": True},
    {"optimize_with_max_safe_antichain_as_subset_constraints": True},
    {"optimize_with_given_weights_safety": True, "given_weights_safety_min_size": 0, "given_weights_safety_deferral_time": 0},
    {"optimize_with_given_weights_safety": True, "given_weights_safety_min_size": 0},
    {"optimize_with_heuristic_mip_start": True}, {"optimize_with_objective_bound_trusted_edges": True},
    {"optimize_with_mfdw": True}, {"optimize_with_split_weights": True}, {"optimize_with_given_weights": True},
    {"use_min_gen_set_lowerbound": True, "use_min_gen_set_lowerbound_partition_constraints": True},
    {"use_subgraph_scanning_lowerbound": True}, {"optimize_with_split_weight_classes": True},
    {"use_split_cut_scan_lowerbound": True}, {"optimize_with_min_flow_cover": False},
    {"optimize_with_exact_flow_delegation": False}, {"safe_lists_selection": "largest_antichain"},
]


def random_dag(rng, num_nodes, max_flow, num_paths, noise, conserved):
    """
    A DAG whose edges are the union of random paths, with the sum of their weights (perturbed on some edges). With
    `conserved`, the paths start in s0 or s1, and end in t0 or t1; otherwise in any node.
    """
    order = [f"v{i}" for i in range(num_nodes)]
    G = nx.DiGraph()
    for _ in range(num_paths):
        path = [v for v in order if rng.random() < 0.6]
        if len(path) < 2:
            path = rng.sample(order, min(2, len(order)))
            path.sort(key=order.index)
        if conserved:
            path = [rng.choice(["s0", "s0", "s1"])] + path + [rng.choice(["t0", "t0", "t1"])]
        weight = rng.randint(1, max_flow)
        for u, v in zip(path, path[1:]):
            G.add_edge(u, v, flow=G.edges[u, v]["flow"] + weight if G.has_edge(u, v) else weight)
    if noise:
        for u, v in G.edges():
            if rng.random() < noise:
                G.edges[u, v]["flow"] = max(0, G.edges[u, v]["flow"] + rng.randint(-max_flow, max_flow))
    G.graph["id"] = "random"
    return G


def random_cyclic(rng, num_nodes, max_flow, num_walks, noise):
    """As random_dag, from random walks (with repeated nodes) from s to t."""
    inner = [f"v{i}" for i in range(num_nodes)]
    G = nx.DiGraph()
    for _ in range(num_walks):
        walk = ["s"] + [rng.choice(inner) for _ in range(rng.randint(1, num_nodes + 2))] + ["t"]
        walk = [v for i, v in enumerate(walk) if i == 0 or v != walk[i - 1]]
        weight = rng.randint(1, max_flow)
        for u, v in zip(walk, walk[1:]):
            G.add_edge(u, v, flow=G.edges[u, v]["flow"] + weight if G.has_edge(u, v) else weight)
    if noise:
        for u, v in G.edges():
            if rng.random() < noise:
                G.edges[u, v]["flow"] = max(0, G.edges[u, v]["flow"] + rng.randint(-max_flow, max_flow))
    G.graph["id"] = "random"
    return G


class Case:
    """An instance: the model class `cls`, its arguments `kwargs`, and what the checks need (see `random_case`)."""

    def __init__(self, family, seed):
        self.family, self.seed = family, seed
        self.cls = None
        self.kwargs = {}
        self.kind = None             # fd, lae, mpe, disc, ifd, cover
        self.minimum_k = False       # the number of paths is minimized
        self.k = None
        self.cyclic = False
        self.node_weights = False
        self.ignored = set()
        self.scaling = {}
        self.constraints, self.coverage, self.coverage_length, self.min_weight = [], 1, None, 1
        self.starts, self.ends = [], []
        self.additional_edges, self.penalty = [], 0
        self.length_ranges, self.length_factors = [], []
        self.given_weights = None
        self.minimize_total_weight = False
        self.tolerance = Fraction(1, 10)
        self.brute = False

    def __repr__(self):
        shown = {key: value for key, value in self.kwargs.items() if key != "G"}
        return f"{self.family}#{self.seed}: {self.cls.__name__}({shown}) edges={list(self.G.edges(data=True))} nodes={list(self.G.nodes(data=True))}"

    @property
    def G(self):
        return self.kwargs["G"]

    # ------------------------------------------------------------------ an independent evaluation of a solution
    def elements(self):
        """The weighted elements (edges, or nodes) with an error term, with their flow values."""
        data = self.G.nodes(data=True) if self.node_weights else [((u, v), d) for u, v, d in self.G.edges(data=True)]
        return {e: d for e, d in data if e not in self.ignored}

    def uses(self, path):
        """How many times a path (walk) uses every edge and every node."""
        counts = {}
        for item in list(zip(path, path[1:])) + list(path):
            counts[item] = counts.get(item, 0) + 1
        return counts

    def covered(self, constraint, counts):
        if self.node_weights or self.kind == "disc":
            lengths = [self.G.nodes[v].get("length", 1) for v in constraint]
        else:
            lengths = [self.G.edges[e].get("length", 1) for e in constraint]
        if self.coverage_length is None:
            lengths, fraction = [1] * len(constraint), self.coverage
        else:
            fraction = self.coverage_length
        lengths = [Fraction(str(x)) for x in lengths]
        items = list(zip(constraint, lengths))
        if self.cyclic:
            items = list(dict(items).items())
        return sum(x for e, x in items if counts.get(e, 0) > 0) >= Fraction(str(fraction)) * sum(x for _, x in items)

    def is_source_sink_path(self, path):
        H = self.G
        edges = set(H.edges()) | set(self.additional_edges)
        return (len(path) > 0 and all(e in edges for e in zip(path, path[1:]))
                and (H.in_degree(path[0]) == 0 or path[0] in self.starts)
                and (H.out_degree(path[-1]) == 0 or path[-1] in self.ends))

    def length_factor(self, path):
        if not self.length_factors:
            return 1
        # (the path length of kMinPathError counts also the edges from the global source and to the global sink)
        length = 2 + sum(self.G.edges[e].get("length", 1) for e in zip(path, path[1:]) if self.G.has_edge(*e))
        factors = {f for (a, b), f in zip(self.length_ranges, self.length_factors) if a <= length <= b}
        assert factors, "path length outside the ranges"
        return factors.pop()

    def check(self, paths, weights, slacks=None):
        """Raises AssertionError if the solution is not valid; otherwise its objective value, computed from the data."""
        assert all(self.is_source_sink_path(p) for p in paths), paths
        counts = [self.uses(p) for p in paths]
        weights = [1] * len(paths) if weights is None else weights
        assert all(w >= 0 and w == round(w) for w in weights), weights
        for constraint in self.constraints:
            assert any(w >= (self.min_weight if self.kind != "cover" else 0) and self.covered(constraint, c)
                       for w, c in zip(weights, counts)), f"constraint {constraint} not covered"
        elements = self.elements()
        explained = {e: sum(int(round(w)) * c.get(e, 0) for w, c in zip(weights, counts)) for e in elements}
        scale = {e: Fraction(str(self.scaling.get(e, 1))) for e in elements}
        penalty = Fraction(str(self.penalty)) * sum(any(c.get(e, 0) for c in counts) for e in self.additional_edges)
        if self.kind == "fd":
            assert all(explained[e] == d["flow"] for e, d in elements.items()), explained
            return len(paths)
        if self.kind == "ifd":
            assert all(d["lb"] <= explained[e] <= d["ub"] for e, d in elements.items()), explained
            return sum(weights) if self.minimize_total_weight and not self.minimum_k else len(paths)
        if self.kind == "lae":
            return sum(scale[e] * abs(d["flow"] - explained[e]) for e, d in elements.items()) + penalty
        if self.kind == "mpe":
            assert all(s >= 0 and s == round(s) for s in slacks)
            for e, d in elements.items():
                allowed = sum(int(round(s)) * c.get(e, 0) * self.length_factor(p) for s, c, p in zip(slacks, counts, paths))
                assert scale[e] * abs(d["flow"] - explained[e]) <= allowed, (e, d, explained[e], allowed)
            return sum(int(round(s)) for s in slacks) + penalty
        if self.kind == "disc":
            for item in list(self.G.nodes()) + list(self.G.edges()):
                assert any(c.get(item, 0) for c in counts), f"{item} not covered"
            return sum(not (1 - self.tolerance) * d["flow"] <= explained[v] <= (1 + self.tolerance) * d["flow"]
                       for v, d in elements.items())
        assert self.kind == "cover"
        assert all(any(c.get(e, 0) for c in counts) for e in elements)
        return len(paths)


def _constraints(rng, case, items_of_path, paths, allow_lengths=True):
    """Random constraints (parts of the elements of random paths), with random coverage, on `case`."""
    names = ("subset_constraints", "subset") if case.cyclic else ("subpath_constraints", "subpath")
    constraints = []
    for _ in range(rng.randint(1, 3)):
        items = items_of_path(rng.choice(paths))
        if not items:
            continue
        a = rng.randrange(len(items))
        b = rng.randint(a + 1, min(len(items), a + 4))
        chosen = items[a:b]
        if rng.random() < 0.3 and len(chosen) > 2:
            chosen = [chosen[0]] + chosen[2:]  # a gap
        constraints.append(chosen)
    if not constraints:
        return
    case.constraints = constraints
    case.kwargs[names[0]] = [list(c) for c in constraints]
    if case.kind != "disc" and rng.random() < 0.5:
        case.coverage = rng.choice([0.5, 0.7, 0.55, 0.3, 0.1])
        case.kwargs[names[1] + "_constraints_coverage"] = case.coverage
    if allow_lengths and not case.cyclic and rng.random() < 0.3:
        case.coverage, case.coverage_length = 1, rng.choice([1, 0.5, 0.7])
        case.kwargs.pop("subpath_constraints_coverage", None)
        case.kwargs["subpath_constraints_coverage_length"] = case.coverage_length
        case.kwargs["length_attr"] = "length"
        # (kMinPathError has an integer variable for the length of every path)
        values = [1, 2, 3, 5] if case.kind == "mpe" else [1, 2, 0.1, 0.2, 0.3, 0.7]
        for _, d in (case.G.nodes(data=True) if case.node_weights else [(None, d) for _, _, d in case.G.edges(data=True)]):
            d["length"] = rng.choice(values)
    if case.kind != "cover" and rng.random() < 0.25:
        case.min_weight = rng.choice([0, 1, 2, 3])
        case.kwargs[names[1] + "_constraints_min_weight"] = case.min_weight


def _options(rng, family):
    options = {} if rng.random() < 0.4 else dict(ALL_OFF)
    for toggle in rng.sample(TOGGLES, rng.choice([0, 1, 1, 2, 3])):
        options.update(toggle)
    return options


FAMILIES = ["kfd", "mfd", "klae", "kmpe", "kifd", "mifd", "kmdn", "mpmdn", "cover", "mcover", "npo", "mef", "mgs", "msc",
            "kfd_cyc", "mfd_cyc", "klae_cyc", "kmpe_cyc", "kmdn_cyc", "mpmdn_cyc", "cover_cyc", "mcover_cyc", "mef_cyc"]


def random_case(family: str, seed: int) -> Case:
    rng = random.Random(f"{family}-{seed}")
    case = Case(family, seed)
    if family in ("mgs", "msc"):
        return _generator_or_cover_case(case, rng)
    base = family.replace("_cyc", "")
    case.cyclic = family.endswith("_cyc")
    case.kind = {"kfd": "fd", "mfd": "fd", "klae": "lae", "npo": "lae", "kmpe": "mpe", "kifd": "ifd", "mifd": "ifd",
                 "kmdn": "disc", "mpmdn": "disc", "cover": "cover", "mcover": "cover", "mef": "mef"}[base]
    case.brute = not case.cyclic and rng.random() < 0.5
    size = (rng.randint(3, 5), rng.randint(1, 4), rng.randint(1, 3)) if case.brute else \
        (rng.randint(4, 8), rng.choice([3, 10, 10, 50, 50, 200, 1000, 1000, 10 ** 5, 10 ** 9]), rng.randint(2, 4))
    if case.cyclic:
        size = (rng.randint(2, 4), rng.choice([2, 5, 20, 1000]), rng.randint(1, 3))
    noise = rng.choice([0, 0.2, 0.5]) if case.kind in ("lae", "mpe", "mef") else 0
    if case.cyclic:
        G = random_cyclic(rng, *size, noise)
    else:
        conserved = case.kind == "fd" or rng.random() < 0.5
        G = random_dag(rng, size[0] - (2 if conserved and case.brute else 0), *size[1:], noise, conserved)
    case.kwargs = {"G": G}
    k = rng.randint(1, 2 if case.brute else 3)

    # node weights: the weight of a node is the weight of the paths through it
    case.node_weights = case.kind == "disc" or (base not in ("mef",) and rng.random() < 0.25)
    if case.node_weights:
        for v in G:
            G.nodes[v]["flow"] = max(sum(d["flow"] for *_, d in G.in_edges(v, data=True)),
                                     sum(d["flow"] for *_, d in G.out_edges(v, data=True)))
            if case.kind == "disc" and rng.random() < 0.3:
                G.nodes[v]["flow"] = max(0, G.nodes[v]["flow"] + rng.randint(-size[1], size[1]))
        if case.kind == "cover":
            case.kwargs["cover_type"] = "node"
        elif case.kind != "disc":
            case.kwargs["flow_attr_origin"] = "node"

    names = {"kfd": "kFlowDecomp", "mfd": "MinFlowDecomp", "klae": "kLeastAbsErrors", "kmpe": "kMinPathError",
             "kifd": "kInexactFlowDecomp", "mifd": "MinInexactFlowDecomp", "kmdn": "kMinDiscordantNodes",
             "mpmdn": "MinPathsMinDiscordantNodes", "cover": "kPathCover", "mcover": "MinPathCover",
             "npo": "NumPathsOptimization", "mef": "MinErrorFlow"}
    case.cls = getattr(fp, names[base] + ("Cycles" if case.cyclic and base != "mef" else ""))
    case.minimum_k = base in ("mfd", "mifd", "mcover", "mpmdn")
    if case.kind == "ifd":
        items = G.nodes(data=True) if case.node_weights else [(None, d) for _, _, d in G.edges(data=True)]
        for _, d in items:
            low, high = rng.choice([(0, 0), (0, 1), (1, 1), (2, 3)])
            d["lb"], d["ub"] = max(0, d["flow"] - low * rng.randint(0, size[1])), d["flow"] + high * rng.randint(0, size[1])
            if rng.random() < 0.1:
                d["ub"] = float("inf")
            elif rng.random() < 0.2:
                d["lb"], d["ub"] = max(0, d["lb"] - 0.5), d["ub"] + 0.25
        case.kwargs.update(lowerbound_attr="lb", upperbound_attr="ub")
        if rng.random() < 0.3:
            case.minimize_total_weight = case.kwargs["minimize_total_weight"] = True
    elif case.kind != "cover":
        case.kwargs["flow_attr"] = "flow"
    if case.kind != "cover":
        case.kwargs["weight_type"] = int
    if not case.minimum_k and base not in ("npo", "mef"):
        case.k = case.kwargs["k"] = k

    if case.cyclic:
        paths = [nx.shortest_path(G, "s", v) for v in G if nx.has_path(G, "s", v)]
    else:
        paths = list(itertools.islice((p for s in G if G.in_degree(s) == 0 for t in G if G.out_degree(t) == 0 and s != t
                                       for p in nx.all_simple_paths(G, s, t)), 50))

    # ignored elements
    items = list(G.nodes()) if case.node_weights else list(G.edges())
    if case.kind != "disc" and rng.random() < 0.3:
        case.ignored = set(rng.sample(items, rng.randint(1, max(1, len(items) // 3))))
        case.kwargs["elements_to_ignore"] = sorted(case.ignored)
    # additional starts / ends
    if rng.random() < 0.2 and case.kind in ("lae", "mpe", "disc", "cover") and base != "npo":
        case.starts, case.ends = [rng.choice(list(G))], [rng.choice(list(G))]
        if case.starts == case.ends:
            case.ends = []
        case.kwargs.update(additional_starts=case.starts, additional_ends=case.ends)
    if case.kind in ("lae", "mpe", "mef") and rng.random() < 0.3:
        case.scaling = {e: rng.choice([0, 0.5, 0.1, 0.25, 0.3, 0.333, 0.717, 1]) for e in rng.sample(items, rng.randint(1, len(items)))}
        case.kwargs["error_scaling"] = dict(case.scaling)
        case.ignored |= {e for e, factor in case.scaling.items() if factor == 0}
    if case.kind in ("lae", "mpe") and not case.node_weights and base != "npo" and rng.random() < 0.15:
        candidates = [(u, v) for u, v in itertools.combinations(sorted(G), 2) if not G.has_edge(u, v)
                      and G.out_degree(u) > 0 and G.in_degree(v) > 0 and "s" not in v and "t" not in u]
        if candidates:
            case.additional_edges = rng.sample(candidates, min(len(candidates), 2))
            case.penalty = rng.choice([0, 0.5, 1, 2])
            case.kwargs.update(additional_edges=list(case.additional_edges), additional_edges_lambda=case.penalty)
    if base == "kmpe" and not case.cyclic and not case.node_weights and rng.random() < 0.15:
        case.length_ranges, case.length_factors = [(0, 4), (5, 100)], rng.choice([[2, 1], [3, 0], [1, 1]])
        case.kwargs.update(path_length_ranges=case.length_ranges, path_length_factors=case.length_factors)
        for _, _, d in G.edges(data=True):
            d["length"] = rng.randint(1, 3)
        case.kwargs["length_attr"] = "length"
    if case.kind == "disc":
        case.tolerance = Fraction(rng.choice(["0.1", "0.25", "0"]))
        case.kwargs["discordance_tolerance"] = float(case.tolerance)
        if rng.random() < 0.4:
            path = rng.choice(paths)
            if len(path) > 1:
                a = rng.randrange(len(path) - 1)
                case.constraints = [path[a:a + rng.randint(2, 3)]]
                case.kwargs["subsequence_constraints"] = [list(c) for c in case.constraints]
    elif case.kind != "mef" and rng.random() < 0.45:
        _constraints(rng, case, (lambda p: list(p)) if case.node_weights else (lambda p: list(zip(p, p[1:]))), paths,
                     allow_lengths=not case.length_factors)
    if case.kind in ("fd", "lae", "mpe") and base in ("kfd", "klae", "kmpe") and not case.cyclic and rng.random() < 0.12:
        case.given_weights = [rng.randint(1, size[1]) for _ in range(rng.randint(k, 5))]
        case.kwargs["solution_weights_superset"] = list(case.given_weights)
        case.brute = False
    if base == "npo":
        kwargs = case.kwargs
        case.kwargs = {**kwargs, "model_type": fp.kLeastAbsErrors, "max_num_paths": 4,
                       **rng.choice([{"stop_on_delta_abs": 0}, {"stop_on_delta_abs": 2}, {"stop_on_delta_rel": 0.07},
                                     {"stop_on_first_feasible": True}])}
        case.brute = False
    if base == "mef":
        if not case.cyclic and rng.random() < 0.3:
            case.kwargs["sparsity_lambda"] = rng.choice([0.5, 1, 0.1])
        if rng.random() < 0.3:
            case.kwargs["few_flow_values_epsilon"] = rng.choice([0.1, 0.15, 0.5])
        case.brute = False
    else:
        case.kwargs["optimization_options"] = _options(rng, family)
    return case


def _generator_or_cover_case(case, rng):
    if case.family == "mgs":
        case.cls = fp.MinGenSet
        generators = [rng.randint(1, 30) for _ in range(rng.randint(1, 4))]
        multiplicity = rng.choice([1, 1, 2])
        numbers = {sum(rng.randint(0, multiplicity) * g for g in generators) for _ in range(rng.randint(1, 6))}
        case.kwargs = dict(numbers=[x for x in sorted(numbers) if 0 < x <= sum(generators)] or [1], total=sum(generators),
                           weight_type=int, max_multiplicity=multiplicity,
                           # (removing total - x is not valid if an element can be used more than once)
                           remove_complement_values=multiplicity == 1)
        if multiplicity == 1 and rng.random() < 0.3 and len(generators) > 1:
            case.kwargs["partition_constraints"] = [[generators[0], sum(generators[1:])]]
    else:
        case.cls = fp.MinSetCover
        universe = list(range(rng.randint(2, 8)))
        subsets = [rng.sample(universe, rng.randint(1, len(universe))) for _ in range(rng.randint(2, 8))]
        universe = sorted(set().union(*subsets))
        case.kwargs = dict(universe=universe, subsets=subsets,
                           subset_weights=[rng.choice([1, 2, 0.5, 0.1, 3]) for _ in subsets])
    case.brute = True
    return case


# ------------------------------------------------------------------------------------------------ solving
def solve(case: Case, solver_options: dict, options: dict = None):
    """`(status, value, model)`: the value of the solution after the checks, or None if infeasible."""
    kwargs = dict(case.kwargs)
    if options is not None:
        kwargs["optimization_options"] = options
    model = case.cls(**kwargs, solver_options=dict(solver_options))
    model.solve()
    if case.family in ("mgs", "msc"):
        if not model.is_solved():
            return "unsolved", None, model
        solution = model.get_solution()
        if case.family == "mgs":
            _check_generating_set(case, solution)
            return "solved", len(solution), model
        assert set().union(*(case.kwargs["subsets"][i] for i in solution)) >= set(case.kwargs["universe"])
        return "solved", sum(Fraction(str(case.kwargs["subset_weights"][i])) for i in solution), model
    if not model.is_solved():
        return _unsolved_status(case, model), None, model
    if case.kind == "mef":
        return "solved", _check_error_flow(case, model), model
    if case.kind == "cover":
        solution = model.get_solution()
        paths, weights = (solution if isinstance(solution, list) else solution.get("paths", solution.get("walks"))), None
    else:
        try:
            solution = model.get_solution(remove_empty_paths=False)
        except TypeError:
            try:
                solution = model.get_solution(remove_empty_walks=False)
            except TypeError:
                solution = model.get_solution()
        paths, weights = solution.get("paths", solution.get("walks")), solution["weights"]
    slacks = solution.get("slacks") if isinstance(solution, dict) else None
    if case.given_weights is not None:
        used = [i for i, p in enumerate(paths) if len(p) > 0]
        assert case.kind == "fd" or len(used) <= case.k
        assert all(weights[i] in case.given_weights for i in used)
        paths, weights = [paths[i] for i in used], [weights[i] for i in used]
        slacks = None if slacks is None else [slacks[i] for i in used]
    value = case.check(paths, weights, slacks)
    if case.k is not None and case.given_weights is None:
        assert len(paths) == case.k
    if case.kind != "ifd" and case.given_weights is None and case.family != "npo" and not case.cls.__name__.startswith("MinPathsMin"):
        assert abs(model.get_objective_value() - float(value)) <= 1e-6 * max(1, abs(value)), (model.get_objective_value(), value)
    if all(len(p) != 1 for p in paths):  # (is_valid_solution() does not accept paths of one node)
        assert model.is_valid_solution()
    if case.family == "npo" or case.cls.__name__.startswith("MinPathsMin"):
        value = (len(paths), value)
    return "solved", value, model


def _unsolved_status(case, model):
    """"infeasible" if this was proven, otherwise "unknown" (e.g. a time limit)."""
    if case.family == "npo" or case.cls.__name__.startswith("MinPathsMin"):
        status = model.solve_statistics["solve_status"]
        return "infeasible" if status == model.infeasible_status_name else f"unknown ({status})"
    if hasattr(model, "get_model_status"):
        status = model.get_model_status()
    elif getattr(model, "solver", None) is not None:
        status = model.solver.get_model_status()
    else:  # the search for the minimum k: infeasible for every k, or stopped by the time limit
        status = "kTimeLimit" if model.solve_time_elapsed >= 0.9 * model.time_limit else "kInfeasible"
    return "infeasible" if status == "kInfeasible" else f"unknown ({status})"


def _check_generating_set(case, solution):
    assert sum(solution) == case.kwargs["total"] and all(x == round(x) and x >= 0 for x in solution)
    reachable = {0}
    for g in solution:
        reachable = {x + c * int(round(g)) for x in reachable for c in range(case.kwargs["max_multiplicity"] + 1)}
    assert set(case.kwargs["numbers"]) <= reachable


def _check_error_flow(case, model):
    solution = model.get_solution()
    H = solution["graph"]
    ends = set(case.starts) | set(case.ends)
    for v in case.G:
        if case.G.in_degree(v) and case.G.out_degree(v) and v not in ends:
            assert sum(d["flow"] for *_, d in H.in_edges(v, data=True)) == sum(d["flow"] for *_, d in H.out_edges(v, data=True))
    error = sum(Fraction(str(case.scaling.get((u, v), 1))) * abs(d["flow"] - int(round(H.edges[u, v]["flow"])))
                for u, v, d in case.G.edges(data=True) if (u, v) not in case.ignored)
    outflow = sum(int(round(d["flow"])) for u, _, d in H.edges(data=True) if H.in_degree(u) == 0)
    value = error + Fraction(str(case.kwargs.get("sparsity_lambda", 0))) * outflow
    epsilon = case.kwargs.get("few_flow_values_epsilon")
    if epsilon is not None and "few_flow_values_number" in model.solve_statistics:
        # the optimum of the second model; its solution must have a value within 1 + epsilon of the first optimum
        reference = dict(case.kwargs)
        reference.pop("few_flow_values_epsilon")
        first = case.cls(**reference, solver_options=dict(model.solver_options))
        first.solve()
        best = Fraction(str(first.get_solution()["objective_value"])).limit_denominator(1000)
        assert value <= (1 + Fraction(str(epsilon))) * best + Fraction(1, 10 ** 6), (value, best)
        numbers = {int(round(d["flow"])) for *_, d in H.edges(data=True)}
        assert len(numbers) <= model.solve_statistics["few_flow_values_number"]
        return model.solve_statistics["few_flow_values_number"]
    return value


# ------------------------------------------------------------------------------------------------ brute force
def brute_force(case: Case):
    """The optimum (None if infeasible) by enumeration, or NotImplemented."""
    if not case.brute:
        return NotImplemented
    if case.family == "mgs":
        return _brute_generating_set(case)
    if case.family == "msc":
        n = len(case.kwargs["subsets"])
        values = [sum(Fraction(str(case.kwargs["subset_weights"][i])) for i in chosen)
                  for r in range(n + 1) for chosen in itertools.combinations(range(n), r)
                  if set().union(*(case.kwargs["subsets"][i] for i in chosen)) >= set(case.kwargs["universe"])]
        return min(values) if values else None
    H = case.G.copy()
    H.add_edges_from(case.additional_edges)
    starts = [v for v in case.G if case.G.in_degree(v) == 0] + list(case.starts)
    ends = [v for v in case.G if case.G.out_degree(v) == 0] + list(case.ends)
    paths = {tuple(p) for s in starts for t in ends if s != t for p in nx.all_simple_paths(H, s, t)}
    if case.node_weights or case.kind == "disc":
        paths |= {(v,) for v in starts if v in ends}
    paths = sorted(paths)
    if len(paths) > 12:
        return NotImplemented
    if case.kind == "disc" and case.minimum_k and case.starts + case.ends:
        # MinPathsMinDiscordantNodes starts its search at the width of all edges, including those of the additional
        # starts and ends from the global source and to the global sink, so it can miss a smaller optimal k
        return NotImplemented
    if case.minimum_k:
        if case.kind == "ifd" and not case.constraints and all(d["lb"] <= 0 for d in case.elements().values()):
            return 0
        previous = None
        for k in range(1, 5):
            value = _brute_k(case, paths, k)
            if value is NotImplemented:
                return NotImplemented
            if value is None:
                continue
            if case.kind != "disc":
                return k
            # MinPathsMinDiscordantNodes stops at the first k whose optimum does not improve
            if previous is not None and value >= previous[1]:
                return previous
            previous = (k, value)
        return NotImplemented
    return _brute_k(case, paths, case.k)


def _brute_k(case, paths, k):
    elements = case.elements()
    names = list(elements)
    counts = [case.uses(p) for p in paths]
    incidence = np.array([[c.get(e, 0) for e in names] for c in counts], dtype=np.int64).reshape(len(paths), len(names))
    key = "ub" if case.kind == "ifd" else "flow"
    top = 0 if case.kind == "cover" else max(
        [d["lb"] if case.kind == "ifd" else d[key] for d in elements.values()] + [case.min_weight if case.constraints else 0])
    top = math.ceil(top)
    num_weights = (top + 1) ** k
    if num_weights * math.comb(len(paths) + k - 1, k) > 3 * 10 ** 6 or (case.kind == "mpe" and k > 2):
        return NotImplemented
    grid = np.array(list(itertools.product(range(top + 1), repeat=k)), dtype=np.int64)
    covers = [[case.covered(constraint, c) for c in counts] for constraint in case.constraints]
    scale = [Fraction(str(case.scaling.get(e, 1))) for e in names]
    denominator = math.lcm(*[s.denominator for s in scale], Fraction(str(case.penalty)).denominator)
    scaled = np.array([int(s * denominator) for s in scale], dtype=np.int64)
    lower = np.array([d["lb"] if case.kind == "ifd" else d.get("flow", 0) for d in elements.values()], dtype=float)
    upper = np.array([d["ub"] if case.kind == "ifd" else d.get("flow", 0) for d in elements.values()], dtype=float)
    flow = lower.astype(np.int64)
    best = None
    for chosen in itertools.combinations_with_replacement(range(len(paths)), k):
        A = incidence[list(chosen)]
        used = [counts[p] for p in chosen]
        W = grid
        if case.kind == "cover":
            if any(not any(row[p] for p in chosen) for row in covers) or not np.all(A.sum(axis=0) > 0):
                continue
            return k
        keep = np.ones(len(W), dtype=bool)
        for row in covers:
            keep &= np.any(np.array([row[p] for p in chosen]) & (W >= case.min_weight), axis=1)
        W = W[keep]
        if len(W) == 0:
            continue
        explained = W @ A
        penalty = Fraction(str(case.penalty)) * sum(any(c.get(e, 0) for c in used) for e in case.additional_edges)
        if case.kind in ("fd", "ifd"):
            ok = np.all((explained >= lower) & (explained <= upper), axis=1)
            if not ok.any():
                continue
            value = int(W[ok].sum(axis=1).min()) if case.minimize_total_weight and not case.minimum_k else k
        elif case.kind == "lae":
            value = Fraction(int((np.abs(explained - flow) @ scaled).min()), denominator) + penalty
        elif case.kind == "disc":
            if any(not any(c.get(item, 0) for c in used) for item in list(case.G.nodes()) + list(case.G.edges())):
                continue
            t = case.tolerance
            q = 100
            inside = (q * explained >= int((1 - t) * q) * flow) & (q * explained <= int((1 + t) * q) * flow)
            value = int((~inside).sum(axis=1).min())
        else:
            factors = np.array([case.length_factor(paths[p]) for p in chosen], dtype=np.int64)
            value = _brute_slacks(np.abs(explained - flow) * scaled, A * factors[:, None] * denominator)
            if value is None:
                continue
            value += penalty
        if best is None or value < best:
            best = value
    return best


def _brute_slacks(errors, A):
    """min over the rows r of `errors` of min sum(s) s.t. s @ A >= r, for integer s >= 0 and 1 or 2 paths."""
    errors = np.unique(errors, axis=0)
    if len(A) == 1:
        uncovered = A[0] == 0
        errors = errors[~np.any(errors[:, uncovered] > 0, axis=1)]
        if len(errors) == 0:
            return None
        return int(np.max(np.ceil(errors[:, ~uncovered] / A[0][~uncovered]), axis=1, initial=0).min())
    top = int(errors.max(initial=0))
    best = None
    for total in range(2 * top + 1):
        for first in range(total + 1):
            allowed = first * A[0] + (total - first) * A[1]
            if np.any(np.all(errors <= allowed, axis=1)):
                return total
        if total > 200:
            return None
    return best


def _brute_generating_set(case):
    numbers, total = case.kwargs["numbers"], case.kwargs["total"]
    if total > 40:
        return NotImplemented
    multiplicity = case.kwargs["max_multiplicity"]

    def generated(generators, x, m):
        reachable = {0}
        for g in generators:
            reachable = {y + c * g for y in reachable for c in range(m + 1)}
        return x in reachable

    def partitions(remaining, parts, smallest):
        if parts == 1:
            if remaining >= smallest:
                yield (remaining,)
            return
        for g in range(smallest, remaining // parts + 1):
            for rest in partitions(remaining - g, parts - 1, g):
                yield (g,) + rest

    for size in range(1, 5):
        for generators in partitions(total, size, 0):
            if all(generated(generators, x, multiplicity) for x in numbers) and all(
                    generated(generators, part[0], 1) for part in case.kwargs.get("partition_constraints", None) or []):
                return size
    return NotImplemented
