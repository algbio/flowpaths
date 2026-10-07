"""Tests of the viral-theses round (notes/38): replication of two TU Delft BSc theses (Elerte, Bedaux) on viral contig
variation graphs, and the auto-mode changes it led to.

E59: MinPathCover(cover_type="node", optimization_options={"mode": "auto"}) computed its constraint features on the
user's node lists instead of the internal edge lists (IndexError for one-character node ids, wrong features otherwise).
"""
import random

import networkx as nx
import pytest

import flowpaths as fp

SOLVERS = ["highs", "gurobi"]


def _have(solver):
    if solver == "gurobi":
        try:
            import gurobipy  # noqa: F401
            gurobipy.Model()
        except Exception:
            return False
    return True


def random_node_dag(seed, n=14, p=0.25, n_cons=4):
    """A random node-weighted DAG with single-character-like node ids ("0", "1", ...) and node-path constraints."""
    rng = random.Random(seed)
    G = nx.DiGraph()
    for v in range(n):
        G.add_node(str(v), flow=rng.randint(1, 20), length=rng.randint(1, 5))
    for u in range(n):
        for v in range(u + 1, n):
            if rng.random() < p:
                G.add_edge(str(u), str(v))
    for v in range(n - 1):   # keep it connected along a backbone
        if G.out_degree(str(v)) == 0:
            G.add_edge(str(v), str(v + 1))
    cons = []
    for _ in range(n_cons):
        v = str(rng.randrange(n - 1))
        path = [v]
        while G.out_degree(path[-1]) > 0 and len(path) < 4:
            path.append(rng.choice(sorted(G.successors(path[-1]))))
        if len(path) >= 2:
            cons.append(path)
    return G, cons


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("seed", range(12))
def test_e59_min_path_cover_node_cover_auto(solver, seed):
    if not _have(solver):
        pytest.skip(f"{solver} not available")
    G, cons = random_node_dag(seed)
    so = {"external_solver": solver, "threads": 1}
    ref = fp.MinPathCover(G, cover_type="node", subpath_constraints=cons, solver_options=so)
    ref.solve()
    auto = fp.MinPathCover(G, cover_type="node", subpath_constraints=cons, solver_options=so,
                           optimization_options={"mode": "auto"})
    auto.solve()
    assert ref.is_solved() and auto.is_solved()
    assert len(auto.get_solution()["paths"]) == len(ref.get_solution()["paths"])
    feats = auto.solve_statistics["auto_mode"]["features"]
    assert feats["num_constraints"] == len(cons)
