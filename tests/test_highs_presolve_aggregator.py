"""highs_presolve_aggregator: the presolve rule of HiGHS that can make feasible models infeasible is off by default."""
import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils.solverwrapper import SolverWrapper


def test_option():
    assert SolverWrapper().solver.getOptionValue("presolve_rule_off")[1] == SolverWrapper.HIGHS_PRESOLVE_RULE_AGGREGATOR == 4096
    assert SolverWrapper(highs_presolve_aggregator=True).solver.getOptionValue("presolve_rule_off")[1] == 0


@pytest.mark.parametrize("aggregator", [None, True, False])
def test_option_reaches_the_model(aggregator):
    G = nx.DiGraph()
    G.add_weighted_edges_from([("s", "a", 3), ("s", "b", 2), ("a", "b", 1), ("a", "t", 2), ("b", "t", 3)], weight="flow")
    solver_options = {"external_solver": "highs", **({} if aggregator is None else {"highs_presolve_aggregator": aggregator})}
    model = fp.kFlowDecomp(G, "flow", k=3, weight_type=int, solver_options=solver_options, optimization_options={"optimize_with_greedy": False})
    model.solve()
    assert model.solver.solver.getOptionValue("presolve_rule_off")[1] == (0 if aggregator else 4096)
