import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import givenweightssafety as gws


def small_dag():
    G = nx.DiGraph()
    for u, v, f in [("s", "a", 7), ("a", "b", 3), ("a", "c", 4), ("b", "t", 3), ("c", "t", 5), ("s", "c", 1)]:
        G.add_edge(u, v, flow=f)
    return G


@pytest.mark.parametrize("source, recomputed", [
    ("restricted_master", True), ("restricted_master+R_agg", True), ("given", False)])
def test_trusted_edges_recomputed_for_every_heuristic_upper_bound(monkeypatch, source, recomputed):
    # When the heuristic of the given-weights safety lowers U, the model recomputes T(U) = {e : f(e) > U} with the new
    # U, also when U was lowered a second time with the unit paths of R_agg (U_source "restricted_master+R_agg"; this
    # case used to be skipped). The engine is patched to report a U below every flow value.
    original_compute = gws.ModelGivenWeightsSafety.compute

    def compute(self):
        safe_paths = original_compute(self)
        self.stats["U_source"] = source
        self.U = 0.5
        return safe_paths

    monkeypatch.setattr(gws.ModelGivenWeightsSafety, "compute", compute)
    model = fp.kLeastAbsErrors(
        small_dag(), flow_attr="flow", k=2, weight_type=int,
        optimization_options={"optimize_with_given_weights_safety": True})
    new_trusted = model.solve_statistics.get("given_weights_safety_new_trusted_edges", 0)
    assert (new_trusted > 0) == recomputed
