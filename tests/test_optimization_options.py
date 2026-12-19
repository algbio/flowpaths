import logging
import pathlib
import re

import networkx as nx
import pytest

import flowpaths as fp
from flowpaths.utils import optimizationoptions

LOGGER_NAME = "flowpaths.utils.logging"


@pytest.fixture
def dag():
    #         s
    #        / \
    #      10   5
    #      /     \
    #     a       b
    #     |\     /|
    #     6 \   / 2
    #     |  \ /  |
    #     | 4 X 3 |
    #     |  / \  |
    #     |/     \|
    #     c       d
    #      \     /
    #       9   6
    #        \ /
    #         t
    G = nx.DiGraph()
    G.add_edge("s", "a", flow=10)
    G.add_edge("s", "b", flow=5)
    G.add_edge("a", "c", flow=6)
    G.add_edge("a", "d", flow=4)
    G.add_edge("b", "c", flow=3)
    G.add_edge("b", "d", flow=2)
    G.add_edge("c", "t", flow=9)
    G.add_edge("d", "t", flow=6)
    return G


@pytest.fixture
def cyclic_graph():
    G = nx.DiGraph()
    G.add_edge("s", "a", flow=4)
    G.add_edge("a", "b", flow=3)
    G.add_edge("b", "a", flow=1)
    G.add_edge("a", "t", flow=2)
    G.add_edge("b", "t", flow=2)
    return G


def option_warnings(caplog):
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING and "optimization option" in r.getMessage()]


def test_every_option_read_by_the_code_is_registered():
    # Every key that the code reads from (or writes to) an optimization_options dict must be in the registry,
    # otherwise passing it would trigger the warning for unknown keys.
    key_access = re.compile(r"optimization_options(?:\.get\(|\[)\s*[\"'](\w+)[\"']")
    keys_in_code = set()
    for path in pathlib.Path(fp.__file__).parent.rglob("*.py"):
        keys_in_code.update(key_access.findall(path.read_text()))
    assert "optimize_with_safe_sequences" in keys_in_code

    unregistered = keys_in_code - optimizationoptions.get_known_optimization_options()
    assert not unregistered, f"Add these keys to flowpaths/utils/optimizationoptions.py: {sorted(unregistered)}"

    # Conversely, every registered key (except aliases) must be used by the code
    unused = (optimizationoptions.OPTIMIZATION_OPTIONS | optimizationoptions.INTERNAL_OPTIMIZATION_OPTIONS) - keys_in_code
    assert not unused, f"These keys are registered but never read: {sorted(unused)}"

    # Aliases must point to registered keys, and must not be registered keys themselves
    for alias, canonical in optimizationoptions.OPTIMIZATION_OPTION_ALIASES.items():
        assert canonical in optimizationoptions.OPTIMIZATION_OPTIONS
        assert alias not in optimizationoptions.OPTIMIZATION_OPTIONS
    assert optimizationoptions.DEPRECATED_OPTIMIZATION_OPTION_ALIASES <= set(optimizationoptions.OPTIMIZATION_OPTION_ALIASES)


def test_process_optimization_options_resolves_aliases_and_keeps_input_unchanged():
    options = {"optimize_with_guessed_weights": True, "optimize_with_symmetry_breaking": False, "foo": 1}
    processed = optimizationoptions.process_optimization_options(options)
    assert processed == {
        "optimize_with_given_weights": True,
        "optimize_with_symmetry_breaking_lexicographic_paths": False,
        "foo": 1,
    }
    assert options == {"optimize_with_guessed_weights": True, "optimize_with_symmetry_breaking": False, "foo": 1}
    assert optimizationoptions.process_optimization_options(None) == {}


@pytest.mark.parametrize("model_type", [fp.MinFlowDecomp, fp.MinFlowDecompCycles])
@pytest.mark.parametrize(
    "options, expected_calls, deprecated",
    [
        ({}, 0, False),
        ({"optimize_with_given_weights": True}, 1, False),
        ({"optimize_with_guessed_weights": True}, 1, True),
        ({"optimize_with_guessed_weights": False}, 0, True),
    ],
)
def test_given_weights_option_is_read(model_type, options, expected_calls, deprecated, dag, cyclic_graph, monkeypatch, caplog):
    calls = []
    monkeypatch.setattr(model_type, "_solve_with_given_weights", lambda self: calls.append(self))
    G = dag if model_type is fp.MinFlowDecomp else cyclic_graph

    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        model = model_type(G, flow_attr="flow", weight_type=int, optimization_options=options)
        model.solve()

    assert model.is_solved()
    assert len(calls) == expected_calls
    messages = option_warnings(caplog)
    if deprecated:
        assert len(messages) == 1
        assert "'optimize_with_guessed_weights' is deprecated" in messages[0]
        assert "'optimize_with_given_weights'" in messages[0]
    else:
        assert messages == []


def test_mfd_with_given_weights(dag, caplog):
    # Symmetry breaking and flow-safe paths are disabled, since the given weights make the paths non-interchangeable
    options = {
        "optimize_with_given_weights": True,
        "optimize_with_flow_safe_paths": False,
        "optimize_with_symmetry_breaking_lexicographic_paths": False,
    }
    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        mfd = fp.MinFlowDecomp(dag, flow_attr="flow", weight_type=int, optimization_options=options)
        mfd.solve()

    assert option_warnings(caplog) == []
    assert mfd.is_solved()
    assert mfd.is_valid_solution()
    assert mfd._given_weights_model is not None and mfd._given_weights_model.is_solved()
    assert sorted(mfd.get_solution()["weights"]) == [2, 3, 4, 6]


@pytest.mark.parametrize("key", ["optimize_with_symmetry_breaking", "optimize_with_symmetry_breaking_lexicographic_paths"])
@pytest.mark.parametrize("value", [True, False])
def test_symmetry_breaking_short_name(key, value, dag, caplog):
    options = {"optimize_with_safe_sequences": False, key: value}
    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        model = fp.kMinPathError(dag, flow_attr="flow", k=3, optimization_options=options)
        model.solve()

    assert option_warnings(caplog) == []
    assert model.optimize_with_symmetry_breaking_lexicographic_paths is value
    applied = "optimize_with_symmetry_breaking_lexicographic_paths" in model.solve_statistics["optimizations_applied"]
    assert applied is value


def test_canonical_key_wins_over_alias(dag, caplog):
    options = {
        "optimize_with_symmetry_breaking": True,
        "optimize_with_symmetry_breaking_lexicographic_paths": False,
    }
    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        model = fp.kMinPathError(dag, flow_attr="flow", k=2, optimization_options=options)

    assert model.optimize_with_symmetry_breaking_lexicographic_paths is False
    messages = option_warnings(caplog)
    assert len(messages) == 1
    assert "'optimize_with_symmetry_breaking'" in messages[0]


@pytest.mark.parametrize(
    "build",
    [
        lambda G, C, opts: fp.MinFlowDecomp(G, flow_attr="flow", optimization_options=opts),
        lambda G, C, opts: fp.kFlowDecomp(G, flow_attr="flow", k=4, optimization_options=opts),
        lambda G, C, opts: fp.kMinPathError(G, flow_attr="flow", k=2, optimization_options=opts),
        lambda G, C, opts: fp.kLeastAbsErrors(G, flow_attr="flow", k=2, optimization_options=opts),
        lambda G, C, opts: fp.MinFlowDecompCycles(C, flow_attr="flow", optimization_options=opts),
        lambda G, C, opts: fp.kFlowDecompCycles(C, flow_attr="flow", k=2, optimization_options=opts),
        lambda G, C, opts: fp.kMinPathErrorCycles(C, flow_attr="flow", k=2, optimization_options=opts),
    ],
    ids=["MinFlowDecomp", "kFlowDecomp", "kMinPathError", "kLeastAbsErrors", "MinFlowDecompCycles", "kFlowDecompCycles", "kMinPathErrorCycles"],
)
def test_unknown_key_warns(build, dag, cyclic_graph, caplog):
    options = {"optimize_with_safe_sequence": False}  # misspelled
    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        model = build(dag, cyclic_graph, options)

    messages = option_warnings(caplog)
    assert len(messages) >= 1
    assert all("unknown optimization option 'optimize_with_safe_sequence'" in m for m in messages)
    assert "Did you mean 'optimize_with_safe_sequences'?" in messages[0]
    assert messages[0].startswith(type(model).__name__)
    # The unknown key is ignored, it does not change the (default) value of the option
    if hasattr(model, "optimize_with_safe_sequences"):
        assert model.optimize_with_safe_sequences is True


def test_unknown_key_warns_but_does_not_change_solution(dag, caplog):
    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        mfd = fp.MinFlowDecomp(dag, flow_attr="flow", weight_type=int, optimization_options={"not_an_option": 1})
        mfd.solve()
    assert any("unknown optimization option 'not_an_option'" in m for m in option_warnings(caplog))
    assert mfd.is_solved()
    assert len(mfd.get_solution()["paths"]) == 4


def test_known_keys_do_not_warn(dag, cyclic_graph, caplog):
    all_off = {
        "optimize_with_greedy": False,
        "optimize_with_flow_safe_paths": False,
        "optimize_with_safe_paths": False,
        "optimize_with_safe_sequences": False,
        "optimize_with_safe_zero_edges": False,
        "optimize_with_subpath_constraints_as_safe_sequences": False,
        "optimize_with_symmetry_breaking_lexicographic_paths": False,
        "optimize_with_lp_tightening_constraints": False,
    }
    mfd_options = {
        "optimize_with_safety_from_largest_antichain": True,
        "use_min_gen_set_lowerbound": True,
        "use_min_gen_set_lowerbound_partition_constraints": True,
        "use_min_gen_set_lowerbound_partition_constraints_min_constraint_len": 2,
        "use_min_gen_set_lowerbound_partition_constraints_limit_num_constraints": 3,
        "min_gen_set_remove_sums_of_two": True,
        "use_subgraph_scanning_lowerbound": True,
        "use_subgraph_scanning_weights_in_given_weights_optimization": True,
        "optimize_with_given_weights": True,
        "optimize_with_flow_safe_paths": False,
        "optimize_with_symmetry_breaking_lexicographic_paths": False,
    }
    cyclic_options = {
        "optimize_with_safe_sequences": True,
        "optimize_with_safe_sequences_allow_geq_constraints": True,
        "optimize_with_safe_sequences_fix_via_bounds": False,
        "optimize_with_safe_sequences_fix_zero_edges": True,
        "optimize_with_safety_as_subset_constraints": False,
        "optimize_with_max_safe_antichain_as_subset_constraints": False,
        "optimize_with_safety_from_largest_antichain": False,
        "use_min_gen_set_lowerbound": True,
        "optimize_with_given_weights": True,
        "optimize_with_given_weights_num_free_walks": 0,
        "add_min_gen_set_to_given_weights": True,
    }

    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        # These models also pass internal keys to their parent classes and to the models they create
        for options in [all_off, mfd_options, {}]:
            mfd = fp.MinFlowDecomp(dag, flow_attr="flow", weight_type=int, optimization_options=options)
            mfd.solve()
            assert mfd.is_solved()
        kmpe = fp.kMinPathError(dag, flow_attr="flow", k=4, solution_weights_superset=[6, 4, 3, 2])
        kmpe.solve()
        klae = fp.kLeastAbsErrors(dag, flow_attr="flow", k=2, trusted_edges_for_safety=[("s", "a")])
        klae.solve()
        for options in [cyclic_options, {}]:
            mfdc = fp.MinFlowDecompCycles(cyclic_graph, flow_attr="flow", optimization_options=options)
            mfdc.solve()
            assert mfdc.is_solved()
        mpc = fp.MinPathCover(dag, cover_type="edge")
        mpc.solve()
        node_graph = nx.DiGraph()
        for node, flow in [("s", 10), ("a", 5), ("b", 5), ("t", 10)]:
            node_graph.add_node(node, flow=flow)
        node_graph.add_edges_from([("s", "a"), ("a", "t"), ("s", "b"), ("b", "t")])
        mpmdn = fp.MinPathsMinDiscordantNodes(G=node_graph, flow_attr="flow", weight_type=int, max_num_paths=3)
        mpmdn.solve()

    assert option_warnings(caplog) == []


def test_register_optimization_options(dag, caplog):
    key = "my_model_custom_option"
    try:
        fp.utils.register_optimization_options(key)
        with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
            fp.kMinPathError(dag, flow_attr="flow", k=2, optimization_options={key: True})
        assert option_warnings(caplog) == []
    finally:
        optimizationoptions.OPTIMIZATION_OPTIONS.discard(key)


@pytest.fixture(autouse=True)
def _without_affine_decomposition(monkeypatch):
    # These tests inspect the loop over k of MinFlowDecomp, which the route-exchange decomposition (default on for
    # small integer instances, solved before the loop) would bypass; it is tested in test_affine_decomposition.py
    monkeypatch.setattr(fp.MinFlowDecomp, "optimize_with_affine_decomposition", False)
