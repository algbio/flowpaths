from pathlib import Path
import csv
import platform
from itertools import count
import networkx as nx
from collections import defaultdict, deque
import flowpaths.utils as utils
# NOTE: Do NOT import flowpaths.stdigraph at module import time to avoid a circular
# import chain: stdag -> graphutils -> stdigraph -> stdag. We instead lazily import
# stdigraph inside functions that need it (e.g. read_graph) after this module is fully loaded.

bigNumber = 1 << 32


def _read_tsv_rows(file_path: Path) -> list:
    with file_path.open("r", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        return list(reader)


def _parse_path_simple_nodes(path_simple: str) -> list:
    if path_simple is None:
        return []

    stripped = path_simple.strip()
    if stripped == "":
        return []

    return [node.strip() for node in stripped.split(",") if node.strip()]


def _nodes_to_edges(nodes: list) -> list:
    return [(u, v) for u, v in zip(nodes, nodes[1:])]


def _parse_number(value):
    """An int or float from a TSV cell, or None if it is missing or not a number."""
    if value is None:
        return None
    value = value.strip()
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return None


def read_intron_graph(graph_dir) -> nx.DiGraph:
    """
    Read one node-weighted graph from a folder produced in the intron-graph TSV format.

    Expected files inside `graph_dir`:
    - `vertices.tsv`: node list. Each row becomes one graph node, with:
      - node id from `vertex_id`
      - node weight stored in `G.nodes[node]["flow"]` from the `weight` column
      - extra metadata copied from the row (`type`, `chr`, `start`, `end`)
    - `edges.tsv`: directed graph edges. The `u` and `v` columns define edges.
      If a third `weight` column is present, it is stored on the edge as `flow`.
    - `read_subpaths.tsv` (optional): subpath constraints (the read paths). Each non-empty `path_simple`
      value is parsed as a comma-separated node list and appended to
      `G.graph["constraints"]` (once per distinct node list). The `read_count` values of the rows with the same
      node list are summed into `G.graph["constraints_read_counts"]` (aligned with `G.graph["constraints"]`).
    - `paths.tsv` (optional): ground-truth transcript paths. For each row,
      `path_simple` is parsed as a node list and stored in:
        - `G.graph["groundtruth_paths_nodes"]` (list of node lists)
        - `G.graph["groundtruth_paths_edges"]` (list of edge lists between consecutive nodes)

      and `count_scaled` is stored in `G.graph["groundtruth_weights"]`.
    - `ref_edges.tsv` (optional): reference edge metadata. Rows with concrete
      `u_id`, `v_id` values are collected in two groups:
        - `status == "in_graph"` -> `G.graph["reference_edges"]`
        - `status == "missing_edge"` -> `G.graph["additional_edges"]`

    The returned graph uses node weights (`flow`) in the same spirit as `read_ngraph`.
    It also stores:
    - `G.graph["id"]`: folder name
    - `G.graph["source_folder"]`: absolute folder path
    - `G.graph["constraints"]`: list of node lists from `read_subpaths.tsv:path_simple`
    - `G.graph["constraints_read_counts"]`: for each constraint, the number of reads whose `path_simple` it is
      (only if `read_subpaths.tsv` has a `read_count` column), and `G.graph["read_count_total"]`, their sum (the
      reads of the gene). See `filter_subpath_constraints_by_support()`.
    - `G.graph["groundtruth_paths_nodes"]`: list of node lists from `paths.tsv:path_simple`
    - `G.graph["groundtruth_paths_edges"]`: list of edge lists induced by `groundtruth_paths_nodes`
    - `G.graph["groundtruth_weights"]`: list of `count_scaled` values from `paths.tsv`
    - `G.graph["reference_edges"]`: list of in-graph `(u_id, v_id)` pairs from `ref_edges.tsv`
    - `G.graph["additional_edges"]`: list of missing-edge `(u_id, v_id)` pairs from `ref_edges.tsv`
    - `G.graph["n"]`, `G.graph["m"]`, `G.graph["w"]`: node count, edge count, width
    """

    graph_path = Path(graph_dir)
    if not graph_path.is_dir():
        utils.logger.error(f"{__name__}: Graph directory not found: {graph_path}")
        raise ValueError(f"Graph directory not found: {graph_path}")

    vertices_path = graph_path / "vertices.tsv"
    edges_path = graph_path / "edges.tsv"
    read_subpaths_path = graph_path / "read_subpaths.tsv"
    paths_path = graph_path / "paths.tsv"
    ref_edges_path = graph_path / "ref_edges.tsv"

    if not vertices_path.is_file():
        utils.logger.error(f"{__name__}: Missing vertices.tsv in {graph_path}")
        raise ValueError(f"Missing vertices.tsv in {graph_path}")
    if not edges_path.is_file():
        utils.logger.error(f"{__name__}: Missing edges.tsv in {graph_path}")
        raise ValueError(f"Missing edges.tsv in {graph_path}")

    G = nx.DiGraph()
    G.graph["id"] = graph_path.name
    G.graph["source_folder"] = str(graph_path.resolve())
    G.graph["constraints"] = []
    G.graph["groundtruth_paths_nodes"] = []
    G.graph["groundtruth_paths_edges"] = []
    G.graph["groundtruth_weights"] = []
    G.graph["reference_edges"] = []
    G.graph["additional_edges"] = []

    for row in _read_tsv_rows(vertices_path):
        node_id = row["vertex_id"].strip()
        try:
            weight = float(row["weight"])
        except (TypeError, ValueError):
            utils.logger.error(f"{__name__}: Invalid node weight in {vertices_path}: {row}")
            raise

        G.add_node(
            node_id,
            flow=weight,
            type=row.get("type"),
            chr=row.get("chr"),
            start=row.get("start"),
            end=row.get("end"),
        )

    for row in _read_tsv_rows(edges_path):
        u = row["u"].strip()
        v = row["v"].strip()
        if u not in G.nodes or v not in G.nodes:
            utils.logger.error(
                f"{__name__}: Edge ({u}, {v}) references unknown node in {graph_path}"
            )
            raise ValueError(f"Edge ({u}, {v}) references unknown node in {graph_path}")

        edge_attrs = {}
        if row.get("weight") not in [None, ""]:
            try:
                edge_attrs["flow"] = float(row["weight"])
            except ValueError:
                utils.logger.error(f"{__name__}: Invalid edge weight in {edges_path}: {row}")
                raise
        G.add_edge(u, v, **edge_attrs)

    constraints = []
    constraints_index = dict()
    constraints_read_counts = []
    has_read_counts = True
    if read_subpaths_path.is_file():
        for row in _read_tsv_rows(read_subpaths_path):
            nodes = _parse_path_simple_nodes(row.get("path_simple", ""))
            if len(nodes) == 0:
                continue
            if not all(node in G.nodes for node in nodes):
                missing_nodes = [node for node in nodes if node not in G.nodes]
                utils.logger.error(
                    f"{__name__}: Constraint references unknown nodes {missing_nodes} in {graph_path}"
                )
                raise ValueError(f"Constraint references unknown nodes {missing_nodes} in {graph_path}")

            read_count = _parse_number(row.get("read_count"))
            if read_count is None:
                has_read_counts = False
            key = tuple(nodes)
            if key in constraints_index:
                if has_read_counts:
                    constraints_read_counts[constraints_index[key]] += read_count
                continue
            constraints_index[key] = len(constraints)
            constraints.append(nodes)
            constraints_read_counts.append(read_count if has_read_counts else None)
    G.graph["constraints"] = constraints
    # The reads behind each constraint (the sum of `read_count` over the rows with this `path_simple`), used by
    # `filter_subpath_constraints_by_support`; absent if the file has no (valid) `read_count` column.
    if has_read_counts:
        G.graph["constraints_read_counts"] = constraints_read_counts
        G.graph["read_count_total"] = sum(constraints_read_counts)

    groundtruth_paths_nodes = []
    groundtruth_paths_edges = []
    groundtruth_weights = []
    if paths_path.is_file():
        for row in _read_tsv_rows(paths_path):
            nodes = _parse_path_simple_nodes(row.get("path_simple", ""))
            if len(nodes) > 0 and not all(node in G.nodes for node in nodes):
                missing_nodes = [node for node in nodes if node not in G.nodes]
                utils.logger.error(
                    f"{__name__}: Groundtruth path references unknown nodes {missing_nodes} in {graph_path}"
                )
                raise ValueError(
                    f"Groundtruth path references unknown nodes {missing_nodes} in {graph_path}"
                )

            try:
                weight = int(row.get("count_scaled", 0))
            except (TypeError, ValueError):
                utils.logger.error(f"{__name__}: Invalid count_scaled value in {paths_path}: {row}")
                raise

            groundtruth_paths_nodes.append(nodes)
            groundtruth_paths_edges.append(_nodes_to_edges(nodes))
            groundtruth_weights.append(weight)

    G.graph["groundtruth_paths_nodes"] = groundtruth_paths_nodes
    G.graph["groundtruth_paths_edges"] = groundtruth_paths_edges
    G.graph["groundtruth_weights"] = groundtruth_weights

    reference_edges = []
    reference_edges_seen = set()
    additional_edges = []
    additional_edges_seen = set()
    if ref_edges_path.is_file():
        for row in _read_tsv_rows(ref_edges_path):
            u = (row.get("u_id") or "").strip()
            v = (row.get("v_id") or "").strip()
            if u in ["", "*"] or v in ["", "*"]:
                continue
            if u not in G.nodes or v not in G.nodes:
                utils.logger.error(
                    f"{__name__}: Reference edge ({u}, {v}) references unknown node in {graph_path}"
                )
                raise ValueError(f"Reference edge ({u}, {v}) references unknown node in {graph_path}")

            edge = (u, v)
            status = row.get("status")

            if status == "in_graph":
                if edge in reference_edges_seen:
                    continue
                reference_edges_seen.add(edge)
                reference_edges.append(edge)
            elif status == "missing_edge":
                if edge in additional_edges_seen:
                    continue
                additional_edges_seen.add(edge)
                additional_edges.append(edge)

    G.graph["reference_edges"] = reference_edges
    G.graph["additional_edges"] = additional_edges
    G.graph["n"] = G.number_of_nodes()
    G.graph["m"] = G.number_of_edges()
    from flowpaths import stdigraph as _stdigraph  # type: ignore
    G.graph["w"] = _stdigraph.stDiGraph(G).get_width()

    return G


def read_intron_graphs(foldername) -> list:
    """
    Read all intron-format graph folders inside `foldername`.

    Behavior:
    - If `foldername` itself contains `vertices.tsv`, it is parsed as one graph folder.
    - Otherwise, every immediate child directory containing `vertices.tsv` is parsed.

    Returns a list of graphs in lexicographic folder-name order.
    """

    folder_path = Path(foldername)
    if not folder_path.is_dir():
        utils.logger.error(f"{__name__}: Folder not found: {folder_path}")
        raise ValueError(f"Folder not found: {folder_path}")

    if (folder_path / "vertices.tsv").is_file():
        return [read_intron_graph(folder_path)]

    graph_dirs = sorted(
        child for child in folder_path.iterdir() if child.is_dir() and (child / "vertices.tsv").is_file()
    )
    return [read_intron_graph(graph_dir) for graph_dir in graph_dirs]


def _subpath_constraint_in_graph(G: nx.DiGraph, constraint, constraint_type: str) -> bool:
    if constraint_type == "edge":
        return all(G.has_edge(*e) for e in constraint)
    return all(v in G for v in constraint)


def junction_ratio_filter(
    G: nx.DiGraph,
    min_ratio: float,
    flow_attr: str = "flow",
    flow_attr_origin: str = "node",
    node_type_attr: str = None,
    node_types: list = None,
    subpath_constraints: list = None,
    remove_isolated_nodes: bool = True,
) -> tuple:
    """
    Remove the elements (nodes or edges) whose weight is below `min_ratio` times the largest weight of an adjacent
    element, and the subpath constraints through them.

    This is the "junction ratio" filter of transcript assemblers, made relative and general: a weak element next to a
    much stronger one is likely noise (for example, an intron vertex supported by a few reads next to an intron vertex
    supported by thousands). All the elements are tested on the input graph, and removed at once.

    Parameters
    ----------
    - `G : nx.DiGraph`

        The weighted graph (not modified).

    - `min_ratio : float`

        An element with weight `w` is removed if `w < min_ratio * W`, where `W` is the largest weight of an adjacent
        element (see below). For example, `0.01` removes the elements with less than 1% of the weight of a neighbour.

    - `flow_attr : str`, optional

        The weight attribute (default `"flow"`, as set by `read_intron_graph()`).

    - `flow_attr_origin : str`, optional

        - `"node"` (default): the weights are on the nodes; the adjacent elements of a node `v` are its predecessors and
          successors.
        - `"edge"`: the weights are on the edges; the adjacent elements of an edge `(u, v)` are the other edges with an
          endpoint `u` or `v` (in- and out-edges of both endpoints).

    - `node_type_attr : str`, optional, and `node_types : list`, optional (`flow_attr_origin="node"` only)

        If set, only the nodes `v` with `G.nodes[v][node_type_attr]` in `node_types` are tested, and only these count
        as adjacent elements. For the IsoQuant intron graphs of `read_intron_graph()`, `node_type_attr="type"` and
        `node_types=["intron"]` test the intron vertices against their adjacent intron vertices, and never remove the
        start / end vertices directly. Default: all nodes.

    - `subpath_constraints : list`, optional

        The subpath constraints (lists of nodes if `flow_attr_origin="node"`, lists of edges `(u, v)` otherwise). The
        returned list keeps those whose elements are all in the filtered graph. Default: `G.graph["constraints"]` if
        present, otherwise none.

    - `remove_isolated_nodes : bool`, optional

        If True (default), the nodes left without any edge by the removal (and that had edges before) are removed
        too, together with the constraints through them.

    Returns
    -------
    A tuple `(H, kept_subpath_constraints)`:

    - `H`: a copy of `G` without the removed elements. `H.graph["junction_ratio_removed"]` lists the removed nodes
      (or edges, then the nodes made isolated). If `G.graph` has `"constraints"` (and the aligned
      `"constraints_read_counts"` of `read_intron_graph()`), they are filtered in `H.graph` in the same way; `"n"`,
      `"m"` and `"w"` are updated if present.
    - `kept_subpath_constraints`: the constraints (given, or from `G.graph`) whose elements are all in `H`.

    Examples
    --------
    The rule of the [long-read intron graph preset](presets.md) (1%, intron vertices only):

    ``` python
    G = fp.utils.read_intron_graph("path/to/gene_dir")
    H, constraints = fp.utils.junction_ratio_filter(G, min_ratio=0.01, node_type_attr="type", node_types=["intron"])
    ```
    """
    if flow_attr_origin not in ("node", "edge"):
        utils.logger.error(f"{__name__}: flow_attr_origin must be 'node' or 'edge', not {flow_attr_origin}")
        raise ValueError(f"flow_attr_origin must be 'node' or 'edge', not {flow_attr_origin}")
    if (node_type_attr is None) != (node_types is None):
        utils.logger.error(f"{__name__}: node_type_attr and node_types must be set together")
        raise ValueError("node_type_attr and node_types must be set together")
    if node_type_attr is not None and flow_attr_origin != "node":
        utils.logger.error(f"{__name__}: node_type_attr / node_types apply only to flow_attr_origin='node'")
        raise ValueError("node_type_attr / node_types apply only to flow_attr_origin='node'")
    if min_ratio < 0:
        utils.logger.error(f"{__name__}: min_ratio must be >= 0, not {min_ratio}")
        raise ValueError(f"min_ratio must be >= 0, not {min_ratio}")

    def weight(data, element):
        if flow_attr not in data:
            utils.logger.error(f"{__name__}: element {element} has no attribute '{flow_attr}'")
            raise ValueError(f"element {element} has no attribute '{flow_attr}'")
        return data[flow_attr]

    removed = []
    if flow_attr_origin == "node":
        types = None if node_types is None else set(node_types)

        def eligible(v):
            return types is None or G.nodes[v].get(node_type_attr) in types

        for v in G.nodes():
            if not eligible(v):
                continue
            neighbours = [weight(G.nodes[u], u) for u in list(G.predecessors(v)) + list(G.successors(v)) if eligible(u)]
            if neighbours and weight(G.nodes[v], v) < min_ratio * max(neighbours):
                removed.append(v)
        H = G.copy()
        H.remove_nodes_from(removed)
    else:
        for u, v, data in G.edges(data=True):
            neighbours = [weight(d, (a, b)) for a, b, d in
                          list(G.in_edges(u, data=True)) + list(G.out_edges(u, data=True)) +
                          list(G.in_edges(v, data=True)) + list(G.out_edges(v, data=True)) if (a, b) != (u, v)]
            if neighbours and weight(data, (u, v)) < min_ratio * max(neighbours):
                removed.append((u, v))
        H = G.copy()
        H.remove_edges_from(removed)

    if remove_isolated_nodes and removed:
        isolated = [v for v in list(H.nodes()) if H.degree(v) == 0 and G.degree(v) > 0]
        H.remove_nodes_from(isolated)
        removed += isolated
    H.graph["junction_ratio_removed"] = removed

    constraint_type = "node" if flow_attr_origin == "node" else "edge"
    graph_constraints = G.graph.get("constraints")
    if graph_constraints is not None:
        keep = [i for i, c in enumerate(graph_constraints) if _subpath_constraint_in_graph(H, c, constraint_type)]
        H.graph["constraints"] = [graph_constraints[i] for i in keep]
        counts = G.graph.get("constraints_read_counts")
        if counts is not None and len(counts) == len(graph_constraints):
            H.graph["constraints_read_counts"] = [counts[i] for i in keep]
    if "n" in H.graph:
        H.graph["n"] = H.number_of_nodes()
    if "m" in H.graph:
        H.graph["m"] = H.number_of_edges()
    if "w" in H.graph:
        try:
            from flowpaths import stdigraph as _stdigraph  # type: ignore
            H.graph["w"] = _stdigraph.stDiGraph(H).get_width() if H.number_of_nodes() > 0 else 0
        except Exception:  # the width is metadata only: never fail the filter because of it
            del H.graph["w"]

    if subpath_constraints is None:
        subpath_constraints = graph_constraints if graph_constraints is not None else []
    kept = [c for c in subpath_constraints if _subpath_constraint_in_graph(H, c, constraint_type)]
    return H, kept


def filter_subpath_constraints_by_support(
    subpath_constraints: list,
    support: list,
    min_relative_support: float = 0.0,
    min_support: float = None,
    total_support: float = None,
) -> tuple:
    """
    Keep only the subpath constraints with enough support (for example, the number of reads behind each constraint),
    relative to the total.

    A constraint is kept if its support is at least `min_relative_support * total_support`, and at least
    `min_support` (if set). With long reads, a read path observed a few times in a gene sequenced at a high depth is
    likely an artefact, but as a subpath constraint it forces a path of its own; a threshold relative to the depth of
    the gene removes such constraints at every depth.

    Parameters
    ----------
    - `subpath_constraints : list`

        The constraints (in any format: node lists, edge lists).

    - `support : list`

        The support of each constraint, aligned with `subpath_constraints` (for an intron graph read with
        `read_intron_graph()`, `G.graph["constraints_read_counts"]`).

    - `min_relative_support : float`, optional

        The relative threshold, e.g. `0.001` (0.1% of the total). Default 0 (no relative threshold).

    - `min_support : float`, optional

        An absolute lower bound on the threshold (for read counts, `1`). Default None.

    - `total_support : float`, optional

        The total the relative threshold refers to. Default: `sum(support)`. For an intron graph, pass
        `G.graph["read_count_total"]` (the reads of the whole gene), so that the threshold does not depend on other
        filters applied before (e.g. `junction_ratio_filter()`).

    Returns
    -------
    A tuple `(kept_subpath_constraints, kept_support)`, in the input order.

    Examples
    --------
    The rule of the [long-read intron graph preset](presets.md) (0.1% of the gene's reads, at least 1 read):

    ``` python
    G = fp.utils.read_intron_graph("path/to/gene_dir")
    constraints, counts = fp.utils.filter_subpath_constraints_by_support(
        G.graph["constraints"], G.graph["constraints_read_counts"],
        min_relative_support=0.001, min_support=1, total_support=G.graph["read_count_total"])
    ```
    """
    if support is None or len(support) != len(subpath_constraints):
        utils.logger.error(f"{__name__}: support must be a list aligned with subpath_constraints")
        raise ValueError("support must be a list aligned with subpath_constraints")
    if min_relative_support < 0:
        utils.logger.error(f"{__name__}: min_relative_support must be >= 0, not {min_relative_support}")
        raise ValueError(f"min_relative_support must be >= 0, not {min_relative_support}")
    total = sum(support) if total_support is None else total_support
    threshold = min_relative_support * total
    if min_support is not None:
        threshold = max(threshold, min_support)
    keep = [i for i, s in enumerate(support) if s >= threshold]
    return [subpath_constraints[i] for i in keep], [support[i] for i in keep]


def filter_paths_by_relative_weight(
    paths: list,
    weights: list,
    min_relative_weight: float,
    reference: str = "total",
) -> tuple:
    """
    Drop the solution paths whose weight is below a fraction of the total (or of the largest) weight.

    A post-processing step for the error models (e.g. [k-Min Path Error](k-min-path-error.md)): with noisy weights, the
    optimum may contain light paths that only absorb errors. Paths of weight 0 (or less) are always dropped.

    Parameters
    ----------
    - `paths : list`, `weights : list`

        The paths and their weights (e.g. `solution["paths"]` and `solution["weights"]` of a model).

    - `min_relative_weight : float`

        A path of weight `w` is kept if `w > 0` and `w >= min_relative_weight * R`, e.g. `0.01` (1%).

    - `reference : str`, optional

        `R` is the sum of all `weights` (`"total"`, default) or the largest weight (`"max"`).

    Returns
    -------
    A tuple `(kept_paths, kept_weights)`, in the input order.

    Examples
    --------
    ``` python
    sol = model.get_solution()
    paths, weights = fp.utils.filter_paths_by_relative_weight(sol["paths"], sol["weights"], min_relative_weight=0.01)
    ```
    """
    if len(paths) != len(weights):
        utils.logger.error(f"{__name__}: paths and weights must have the same length")
        raise ValueError("paths and weights must have the same length")
    if reference not in ("total", "max"):
        utils.logger.error(f"{__name__}: reference must be 'total' or 'max', not {reference}")
        raise ValueError(f"reference must be 'total' or 'max', not {reference}")
    ws = list(weights)
    ref = sum(ws) if reference == "total" else max(ws, default=0)
    keep = [i for i, w in enumerate(ws) if w > 0 and w >= min_relative_weight * ref]
    return [paths[i] for i in keep], [weights[i] for i in keep]


def fpid(G) -> str:
    """
    Returns a unique identifier for the given graph.
    """
    if isinstance(G, nx.DiGraph):
        if "id" in G.graph:
            return G.graph["id"]

    return str(id(G))

def read_graph(graph_raw) -> nx.DiGraph:
    """
    Parse a single graph block from a list of lines.

    Accepts one or more header lines at the beginning (each prefixed by '#'),
    followed by a line containing the number of vertices (n), then any number
    of edge lines of the form: "u v w" (whitespace-separated).

    Subpath constraint lines:
        Lines starting with "#S" define a (directed) subpath constraint as a
        sequence of nodes: "#S n1 n2 n3 ...". For each such line we build the
        list of consecutive edge tuples [(n1,n2), (n2,n3), ...] and append this
        edge-list (the subpath) to G.graph["constraints"]. Duplicate filtering
        is applied on the whole node sequence: if an identical sequence of
        nodes has already appeared in a previous "#S" line, the entire subpath
        line is ignored (its edges are not added again). Different subpaths may
    share edges; they are kept as separate entries. After all graph edges
    are parsed, every constraint edge is validated to ensure it exists in
    the graph; a missing edge raises ValueError.

    Example block:
        # graph number = 1 name = foo
        # any other header line
        #S a b c d          (adds subpath [(a,b),(b,c),(c,d)])
        #S b c e            (adds subpath [(b,c),(c,e)])
        #S a b c d          (ignored: exact node sequence already seen)
        5
        a b 1.0
        b c 2.5
        c d 3.0
        c e 4.0
    """

    # Collect leading header lines (prefixed by '#') and parse constraint lines prefixed by '#S'
    idx = 0
    header_lines = []
    constraint_subpaths = []       # list of subpaths, each a list of (u,v) edge tuples
    subpaths_seen = set()          # set of full node sequences (tuples) to filter duplicate subpaths
    while idx < len(graph_raw) and graph_raw[idx].lstrip().startswith("#"):
        stripped = graph_raw[idx].lstrip()
        # Subpath constraint line: starts with '#S'
        if stripped.startswith("#S"):
            # Remove leading '#S' and split remaining node sequence
            nodes_part = stripped[2:].strip()  # drop '#S'
            if nodes_part:
                nodes_seq = nodes_part.split()
                seq_key = tuple(nodes_seq)
                # Skip if this exact subpath sequence already processed
                if seq_key not in subpaths_seen:
                    subpaths_seen.add(seq_key)
                    edges_list = [(u, v) for u, v in zip(nodes_seq, nodes_seq[1:])]
                    # Only append if there is at least one edge (>=2 nodes)
                    if edges_list:
                        constraint_subpaths.append(edges_list)
        else:
            # Regular header line (remove leading '#') for metadata / id extraction
            header_lines.append(stripped.lstrip("#").strip())
        idx += 1

    # Determine graph id from the first (non-#S) header line if present
    graph_id = header_lines[0] if header_lines else str(id(graph_raw))

    # Skip blank lines before the vertex-count line
    while idx < len(graph_raw) and graph_raw[idx].strip() == "":
        idx += 1

    if idx >= len(graph_raw):
        error_msg = "Graph block missing vertex-count line."
        utils.logger.error(f"{__name__}: {error_msg}")
        raise ValueError(error_msg)
    # Parse number of vertices (kept for information; not used to count edges here)
    try:
        n = int(graph_raw[idx].strip())
    except ValueError:
        utils.logger.error(f"{__name__}: Invalid vertex-count line: {graph_raw[idx].rstrip()}.")
        raise

    idx += 1

    G = nx.DiGraph()
    G.graph["id"] = graph_id
    # Store (possibly empty) list of subpaths (each a list of edge tuples)
    G.graph["constraints"] = constraint_subpaths

    if n == 0:
        utils.logger.info(f"Graph {graph_id} has 0 vertices.")
        return G

    # Parse edges: skip blanks and comment/header lines defensively
    for line in graph_raw[idx:]:
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        elements = line.split()
        if len(elements) != 3:
            utils.logger.error(f"{__name__}: Invalid edge format: {line.rstrip()}")
            raise ValueError(f"Invalid edge format: {line.rstrip()}")
        u, v, w_str = elements
        try:
            w = float(w_str)
        except ValueError:
            utils.logger.error(f"{__name__}: Invalid weight value in edge: {line.rstrip()}")
            raise
        G.add_edge(u.strip(), v.strip(), flow=w)

    # Validate that every constraint edge exists in the graph
    for subpath in constraint_subpaths:
        for (u, v) in subpath:
            if not G.has_edge(u, v):
                utils.logger.error(f"{__name__}: Constraint edge ({u}, {v}) not found in graph {graph_id} edges.")
                raise ValueError(f"Constraint edge ({u}, {v}) not found in graph edges.")

    G.graph["n"] = G.number_of_nodes()
    G.graph["m"] = G.number_of_edges()
    # Lazy import here to avoid circular import at module load time
    from flowpaths import stdigraph as _stdigraph  # type: ignore
    G.graph["w"] = _stdigraph.stDiGraph(G).get_width()

    return G


def read_graphs(filename):
    """
    Read one or more graphs from a file.

    Supports graphs whose header consists of one or multiple consecutive lines
    prefixed by '#'. Each graph block is:
        - one or more header lines starting with '#'
        - one line with the number of vertices (n)
        - zero or more edge lines "u v w"

    Graphs are delimited by the start of the next header (a line starting with '#')
    or the end of file.
    """
    with open(filename, "r") as f:
        lines = f.readlines()

    graphs = []
    n_lines = len(lines)
    i = 0

    # Iterate through the file, capturing blocks that start with one or more '#' lines
    while i < n_lines:
        # Move to the start of the next graph header
        while i < n_lines and not lines[i].lstrip().startswith('#'):
            i += 1
        if i >= n_lines:
            break

        start = i

        # Consume all consecutive header lines for this graph
        while i < n_lines and lines[i].lstrip().startswith('#'):
            i += 1

        # Advance until the next header line (start of next graph) or EOF
        j = i
        while j < n_lines and not lines[j].lstrip().startswith('#'):
            j += 1

        graphs.append(read_graph(lines[start:j]))
        i = j

    return graphs


def read_ngraph(graph_raw) -> nx.DiGraph:
    """
    Parse a single node-weighted ngraph block from a list of lines.

    Expected block structure:
        - one or more leading header lines starting with '#'
          (optional #S constraints can appear here)
        - one line with the number of nodes n
        - a marker line starting with '#NODES'
        - exactly n node lines: "node_id node_weight"
        - a marker line starting with '#EDGES'
        - zero or more edge lines: "u v edge_weight"

    Constraint lines:
        - '#S n1 n2 n3 ...' lines define subpath constraints.
        - Duplicates are filtered by exact node sequence.
        - Constraints are stored in G.graph['constraints'] as node lists.
    """

    idx = 0
    header_lines = []
    constraint_subpaths = []
    subpaths_seen = set()

    # Parse leading header lines and #S constraints.
    while idx < len(graph_raw) and graph_raw[idx].lstrip().startswith("#"):
        stripped = graph_raw[idx].lstrip()
        if stripped.startswith("#S"):
            nodes_part = stripped[2:].strip()
            if nodes_part:
                nodes_seq = nodes_part.split()
                seq_key = tuple(nodes_seq)
                if seq_key not in subpaths_seen:
                    subpaths_seen.add(seq_key)
                    if len(nodes_seq) >= 2:
                        constraint_subpaths.append(nodes_seq)
        else:
            header_lines.append(stripped.lstrip("#").strip())
        idx += 1

    graph_id = header_lines[0] if header_lines else str(id(graph_raw))

    while idx < len(graph_raw) and graph_raw[idx].strip() == "":
        idx += 1

    if idx >= len(graph_raw):
        error_msg = "ngraph block missing node-count line."
        utils.logger.error(f"{__name__}: {error_msg}")
        raise ValueError(error_msg)

    try:
        n = int(graph_raw[idx].strip())
    except ValueError:
        utils.logger.error(f"{__name__}: Invalid ngraph node-count line: {graph_raw[idx].rstrip()}.")
        raise

    idx += 1
    while idx < len(graph_raw) and graph_raw[idx].strip() == "":
        idx += 1

    if idx >= len(graph_raw) or not graph_raw[idx].lstrip().startswith("#NODES"):
        error_msg = "ngraph block missing #NODES section marker."
        utils.logger.error(f"{__name__}: {error_msg}")
        raise ValueError(error_msg)
    idx += 1

    G = nx.DiGraph()
    G.graph["id"] = graph_id
    G.graph["constraints"] = constraint_subpaths

    # Read exactly n node lines.
    nodes_read = 0
    while idx < len(graph_raw) and nodes_read < n:
        line = graph_raw[idx].strip()
        idx += 1
        if line == "":
            continue
        if line.lstrip().startswith("#"):
            utils.logger.error(f"{__name__}: Unexpected comment in #NODES section: {line}")
            raise ValueError(f"Unexpected comment in #NODES section: {line}")
        elements = line.split()
        if len(elements) != 2:
            utils.logger.error(f"{__name__}: Invalid node format in ngraph: {line}")
            raise ValueError(f"Invalid node format in ngraph: {line}")
        node_id, weight_str = elements
        try:
            weight = float(weight_str)
        except ValueError:
            utils.logger.error(f"{__name__}: Invalid node weight in ngraph: {line}")
            raise
        G.add_node(node_id.strip(), flow=weight)
        nodes_read += 1

    if nodes_read != n:
        error_msg = f"ngraph node section ended early: expected {n}, read {nodes_read}."
        utils.logger.error(f"{__name__}: {error_msg}")
        raise ValueError(error_msg)

    while idx < len(graph_raw) and graph_raw[idx].strip() == "":
        idx += 1

    if idx >= len(graph_raw) or not graph_raw[idx].lstrip().startswith("#EDGES"):
        error_msg = "ngraph block missing #EDGES section marker."
        utils.logger.error(f"{__name__}: {error_msg}")
        raise ValueError(error_msg)
    idx += 1

    # Parse edges until the end of the block.
    for line in graph_raw[idx:]:
        stripped = line.strip()
        if not stripped:
            continue

        if line.lstrip().startswith("#"):
            comment = line.lstrip()
            # Allow additional #S lines after #EDGES for flexibility.
            if comment.startswith("#S"):
                nodes_part = comment[2:].strip()
                if nodes_part:
                    nodes_seq = nodes_part.split()
                    seq_key = tuple(nodes_seq)
                    if seq_key not in subpaths_seen:
                        subpaths_seen.add(seq_key)
                        if len(nodes_seq) >= 2:
                            constraint_subpaths.append(nodes_seq)
            continue

        elements = stripped.split()
        if len(elements) != 3:
            utils.logger.error(f"{__name__}: Invalid edge format in ngraph: {line.rstrip()}")
            raise ValueError(f"Invalid edge format in ngraph: {line.rstrip()}")

        u, v, w_str = elements
        try:
            w = float(w_str)
        except ValueError:
            utils.logger.error(f"{__name__}: Invalid edge weight in ngraph: {line.rstrip()}")
            raise

        if u not in G.nodes or v not in G.nodes:
            utils.logger.error(
                f"{__name__}: Edge ({u}, {v}) references unknown node in graph {graph_id}."
            )
            raise ValueError(f"Edge ({u}, {v}) references unknown node in ngraph.")

        G.add_edge(u.strip(), v.strip(), flow=w)

    # For ngraph, constraints can encode node-pair evidence (MultiTrans R),
    # which is not necessarily an existing edge. Validate only node existence.
    for subpath in constraint_subpaths:
        for node_id in subpath:
            if node_id not in G.nodes:
                utils.logger.error(
                    f"{__name__}: Constraint references unknown node {node_id} in ngraph {graph_id}."
                )
                raise ValueError(f"Constraint references unknown node {node_id}.")

    G.graph["n"] = G.number_of_nodes()
    G.graph["m"] = G.number_of_edges()
    from flowpaths import stdigraph as _stdigraph  # type: ignore
    G.graph["w"] = _stdigraph.stDiGraph(G).get_width()

    return G


def read_ngraphs(filename):
    """
    Read one or more ngraph blocks from a file.

    Graph blocks are delimited by lines starting with '# graph' (case-insensitive).
    If no such delimiter exists, the whole file is parsed as one ngraph block.
    """

    with open(filename, "r") as f:
        lines = f.readlines()

    starts = []
    for i, line in enumerate(lines):
        stripped = line.lstrip().lower()
        if stripped.startswith("# graph") or stripped.startswith("#graph"):
            starts.append(i)

    if len(starts) == 0:
        return [read_ngraph(lines)]

    graphs = []
    for idx, start in enumerate(starts):
        end = starts[idx + 1] if idx + 1 < len(starts) else len(lines)
        graphs.append(read_ngraph(lines[start:end]))

    return graphs


def min_cost_flow(G: nx.DiGraph, s, t, demands_attr = 'l', capacities_attr = 'u', costs_attr = 'c') -> tuple:
    """
    A minimum-cost flow from `s` to `t` (of any value) in which every edge carries at least its demand (lower bound)
    and at most its capacity (with networkx's network simplex).

    - `G`: a directed graph; every edge has the attributes `demands_attr`, `capacities_attr` (`None` or a very large
      value for no capacity) and `costs_attr`.
    - `s`, `t`: the source and the sink.
    - `demands_attr`, `capacities_attr`, `costs_attr`: the attribute names (defaults `'l'`, `'u'`, `'c'`).

    Returns `(cost, flow)`, where `flow[u][v]` is the flow on the edge `(u, v)`; `(None, None)` if no such flow exists.
    For example, with demand 1 on every edge, cost 1 on the edges out of `s` and 0 elsewhere, the cost is the minimum
    number of `s`-`t` paths covering all edges.
    """

    flowNetwork = nx.DiGraph()

    # The supply of s (and demand of t) must be at least the value of a minimum flow; the excess goes through the
    # edge (s, t) of cost 0. A minimum flow satisfying the lower bounds has value at most the sum of the lower bounds
    # (every unit s-t path meets at least one unit of them), so the fixed bigNumber is not enough when the lower
    # bounds are large (e.g. the weights of a weighted antichain): use their sum when it is larger.
    supply = max(bigNumber, sum(G[x][y][demands_attr] for x, y in G.edges()) + 1)
    flowNetwork.add_node(s, demand=-supply)
    flowNetwork.add_node(t, demand=supply)

    for v in G.nodes():
        if v != s and v != t:
            flowNetwork.add_node(v, demand=0)

    flowNetwork.add_edge(s, t, weight=0)

    counter = count(1)  # Start an iterator given increasing integers starting from 1
    edgeMap = dict()
    uid = "z" + str(id(G))

    for x, y in G.edges():
        z1 = uid + str(next(counter))
        z2 = uid + str(next(counter))
        edgeMap[(x, y)] = z1
        l = G[x][y][demands_attr]
        u = G[x][y][capacities_attr]
        c = G[x][y][costs_attr]
        flowNetwork.add_node(z1, demand=l)
        flowNetwork.add_node(z2, demand=-l)
        # The callers use bigNumber as "no capacity": with large lower bounds (weighted antichains) a capacity of
        # bigNumber would be below the lower bound, so such edges get no capacity attribute (infinite capacity)
        capacity = {} if u is None or u >= bigNumber else {"capacity": u}
        flowNetwork.add_edge(x, z1, weight=c, **capacity)
        flowNetwork.add_edge(z1, z2, weight=0, **capacity)
        flowNetwork.add_edge(z2, y, weight=0, **capacity)

    
    try:
        flowCost, flowDictNet = nx.network_simplex(flowNetwork)

        flowDict = {node: dict() for node in G.nodes()}

        for x, y in G.edges():
            flowDict[x][y] = flowDictNet[x][edgeMap[(x, y)]]

        return flowCost, flowDict
    
    except Exception as e:
        # If there was no feasible flow, return None    
        return None, None


def dag_min_path_cover_of_edges(G: nx.DiGraph, source, sink, required) -> int:
    """
    The minimum number of `source`-`sink` paths of the DAG `G` covering every edge in `required` (any edge can be used by
    any number of paths), i.e. the minimum flow with lower bound 1 on the required edges and no capacities; by Dilworth's
    theorem (edge version) the maximum number of pairwise-incomparable required edges. Returns `None` if some required edge
    is on no `source`-`sink` path.

    Algorithm (exact): a feasible flow from a greedy cover (repeatedly a path through the most uncovered required edges,
    one dynamic program over a topological order each), then the flow is decreased by a maximum flow from `sink` to
    `source` in the residual network (an edge e can be decreased by f(e) - [e required], and increased without limit),
    with breadth-first augmenting paths. On long, narrow graphs the greedy cover is close to the width, so this takes a few
    linear passes, where the network simplex of `min_cost_flow` takes a second on graphs with thousands of edges.
    """
    required = set(required)
    if not required:
        return 0
    order = list(nx.topological_sort(G))
    pos = {v: i for i, v in enumerate(order)}
    flow = defaultdict(int)
    uncovered = set(required)
    num_paths = 0
    while uncovered:
        # the source-sink path through the most uncovered required edges
        best = {source: (0, None)}
        for u in order[pos[source]:]:
            if u not in best:
                continue
            bu = best[u][0]
            for v in G.successors(u):
                val = bu + (1 if (u, v) in uncovered else 0)
                if v not in best or val > best[v][0]:
                    best[v] = (val, u)
        if sink not in best or best[sink][0] == 0:
            return None
        v = sink
        while v != source:
            u = best[v][1]
            flow[(u, v)] += 1
            uncovered.discard((u, v))
            v = u
        num_paths += 1
    # decrease the flow: augmenting paths from sink to source in the residual network
    total = num_paths
    while True:
        parent = {sink: None}
        queue = deque([sink])
        while queue and source not in parent:
            x = queue.popleft()
            # moving forward along (x, y) in the residual network from sink to source means: decrease the flow of an edge
            # (y, x) (if it can be decreased), or increase the flow of an edge (x, y) (always possible)
            for y in G.predecessors(x):
                if y not in parent and flow[(y, x)] - (1 if (y, x) in required else 0) > 0:
                    parent[y] = (x, "dec")
                    queue.append(y)
            for y in G.successors(x):
                if y not in parent:
                    parent[y] = (x, "inc")
                    queue.append(y)
        if source not in parent:
            break
        # bottleneck: the decreasable amounts along the path
        amount = None
        y = source
        while y != sink:
            x, kind = parent[y]
            if kind == "dec":
                cap = flow[(y, x)] - (1 if (y, x) in required else 0)
                amount = cap if amount is None else min(amount, cap)
            y = x
        if amount is None or amount <= 0:
            break
        y = source
        while y != sink:
            x, kind = parent[y]
            if kind == "dec":
                flow[(y, x)] -= amount
            else:
                flow[(x, y)] += amount
            y = x
        total -= amount
    return total


def max_bottleneck_path(G: nx.DiGraph, flow_attr) -> tuple:
    """
    Computes the maximum bottleneck path in a directed graph.

    Parameters
    ----------
    - `G`: nx.DiGraph
    
        A directed graph where each edge has a flow attribute.

    - `flow_attr`: str
    
        The flow attribute from where to get the flow values.

    Returns
    --------

    - tuple: A tuple containing:

        - The value of the maximum bottleneck.
        - The path corresponding to the maximum bottleneck (list of nodes).
            If no s-t flow exists in the network, returns (None, None).
    """
    B = dict()
    maxInNeighbor = dict()
    maxBottleneckSink = None

    # Computing the B values with DP
    for v in nx.topological_sort(G):
        if G.in_degree(v) == 0:
            B[v] = float("inf")
        else:
            B[v] = float("-inf")
            for u in G.predecessors(v):
                uBottleneck = min(B[u], G.edges[u, v][flow_attr])
                if uBottleneck > B[v]:
                    B[v] = uBottleneck
                    maxInNeighbor[v] = u
            if G.out_degree(v) == 0:
                if maxBottleneckSink is None or B[v] > B[maxBottleneckSink]:
                    maxBottleneckSink = v

    # If no s-t flow exists in the network
    if B[maxBottleneckSink] == 0:
        return None, None

    # Recovering the path of maximum bottleneck
    reverse_path = [maxBottleneckSink]
    while G.in_degree(reverse_path[-1]) > 0:
        reverse_path.append(maxInNeighbor[reverse_path[-1]])

    return B[maxBottleneckSink], list(reversed(reverse_path))


def check_flow_conservation(G: nx.DiGraph, flow_attr) -> bool:
    """
    Check if the flow conservation property holds for the given graph.

    Parameters
    ----------
    - `G`: nx.DiGraph
    
        The input directed acyclic graph, as [networkx DiGraph](https://networkx.org/documentation/stable/reference/classes/digraph.html).

    - `flow_attr`: str
    
        The attribute name from where to get the flow values on the edges.

    Returns
    -------
    
    - bool: 
    
        True if the flow conservation property holds, False otherwise.
    """

    for v in G.nodes():
        if G.out_degree(v) == 0 or G.in_degree(v) == 0:
            continue

        out_flow = 0
        for x, y, data in G.out_edges(v, data=True):
            if data.get(flow_attr) is None:
                return False
            out_flow += data[flow_attr]

        in_flow = 0
        for x, y, data in G.in_edges(v, data=True):
            if data.get(flow_attr) is None:
                return False
            in_flow += data[flow_attr]

        if out_flow != in_flow:
            return False

    return True

def max_occurrence(seq, paths_in_DAG, edge_lengths: dict = {}) -> int:
    """
    Check what is the maximum number of edges of seq that appear in some path in the list paths_in_DAG. 

    This assumes paths_in_DAG are paths in a directed acyclic graph. 

    Parameters
    ----------
    - seq (list): The sequence of edges to check.
    - paths (list): The list of paths to check against, as lists of nodes.

    Returns
    -------
    - int: the largest number of seq edges that appear in some path in paths_in_DAG
    """
    max_occurence = 0
    for path in paths_in_DAG:
        path_edges = set([(path[i], path[i + 1]) for i in range(len(path) - 1)])
        # Check how many seq edges are in path_edges
        occurence = 0
        for edge in seq:
            if edge in path_edges:
                occurence += edge_lengths.get(edge, 1)
        if occurence > max_occurence:
            max_occurence = occurence
            
    return max_occurence

def draw(
        G: nx.DiGraph, 
        filename: str,
        flow_attr: str = None,
        paths: list = [], 
        weights: list = [], 
        additional_starts: list = [],
        additional_ends: list = [],
        additional_edges: list = [],
        subpath_constraints: list = [],
        draw_options: dict = {
            "show_graph_edges": True,
            "show_edge_weights": False,
            "show_node_weights": False,
            "show_graph_title": False,
            "show_path_weights": False,
            "show_path_weight_on_first_edge": True,
            "pathwidth": 3.0,
            "style": "default",
            "color_nodes": False,
            "sankey_arrowlen": 0,
            "sankey_color_toggle": False,
            "sankey_arrow_toggle": False,
        },
        ):
        """
        Draw the graph with the paths and their weights highlighted.

        Parameters
        ----------

        - `G`: nx.DiGraph 
        
            The input directed acyclic graph, as [networkx DiGraph](https://networkx.org/documentation/stable/reference/classes/digraph.html). 

        - `filename`: str
        
            The name of the file to save the drawing. The file type is inferred from the extension. Supported extensions are '.bmp', '.canon', '.cgimage', '.cmap', '.cmapx', '.cmapx_np', '.dot', '.dot_json', '.eps', '.exr', '.fig', '.gd', '.gd2', '.gif', '.gtk', '.gv', '.ico', '.imap', '.imap_np', '.ismap', '.jp2', '.jpe', '.jpeg', '.jpg', '.json', '.json0', '.pct', '.pdf', '.pic', '.pict', '.plain', '.plain-ext', '.png', '.pov', '.ps', '.ps2', '.psd', '.sgi', '.svg', '.svgz', '.tga', '.tif', '.tiff', '.tk', '.vml', '.vmlz', '.vrml', '.wbmp', '.webp', '.x11', '.xdot', '.xdot1.2', '.xdot1.4', '.xdot_json', '.xlib'

        - `flow_attr`: str
        
            The attribute name from where to get the flow values on the edges. Default is an empty string, in which case no edge weights are shown.

        - `paths`: list
        
            The list of paths to highlight, as lists of nodes. Default is an empty list, in which case no path is drawn. Default is an empty list.

        - `weights`: list
        
            The list of weights corresponding to the paths, of various colors. Default is an empty list, in which case no path is drawn.

        - `additional_starts`: list

                A list of additional nodes to highlight in green as starting nodes. Default is an empty list.

        - `additional_ends`: list

                A list of additional nodes to highlight in red as ending nodes. Default is an empty list.
        
        - `additional_edges`: list

                A list of additional edges to draw as dashed black lines if `show_graph_edges` is True. 
                Each edge should be a tuple `(u, v)`. Default is an empty list.
        
        - `subpath_constraints`: list

            A list of subpaths to highlight in the graph, of various colors. Each subpath can be:
            
            - A list of nodes: `['n1', 'n2', 'n3', ...]` — the nodes are highlighted with the constraint color, and edges between consecutive nodes are drawn as dashed lines.
            - A list of edges: `[('n1', 'n2'), ('n2', 'n3'), ...]` — edges are drawn as dashed lines (existing behavior).
            
            Default is an empty list. There is no association between the subpath colors and the path colors.
        
        - `draw_options`: dict

            A dictionary with the following keys:

            - `show_graph_edges`: bool

                Whether to show the edges of the graph. Default is `True`.
            
            - `show_edge_weights`: bool

                Whether to show the edge weights in the graph from the `flow_attr`. Default is `False`.

            - `show_node_weights`: bool

                Whether to show the node weights in the graph from the `flow_attr`. Default is `False`.

            - `show_graph_title`: bool

                Whether to show the graph title (from graph id) in the figure.
                Default is `False`.

            - `show_path_weights`: bool

                Whether to show the path weights in the graph on every edge. Default is `False`.

            - `show_path_weight_on_first_edge`: bool

                Whether to show the path weight on the first edge of the path. Default is `True`.

            - `pathwidth`: float
            
                The width of the path to be drawn. Default is `3.0`.

            - `style`: str

                The style of the drawing. Available options: `default`, `points`, `sankey`.
                
                - `default`: Standard graphviz rendering with nodes as rounded rectangles
                - `points`: Graphviz rendering with nodes as points
                - `sankey`: Interactive Sankey diagram using plotly (requires acyclic graph). 
                  Saves as HTML by default (interactive) or static image formats (png, pdf, svg) if kaleido is installed.
                  Automatically displays in Jupyter notebooks.

            - `color_nodes`: bool

                    Whether to use the existing node coloring behavior.
                    If `False` (default), all nodes use a neutral color.
                    If `True`, nodes are colored as before (including `additional_starts`
                    in green and `additional_ends` in red for graphviz styles).

            - `sankey_arrowlen`: float

                Length of arrowheads for Sankey links (Plotly `arrowlen`).
                Default is `0` (no arrowheads).

            - `sankey_color_toggle`: bool

                Whether to add an interactive toggle (buttons) to switch Sankey
                links between colored and monochrome gray.
                Default is `False`.

            - `sankey_arrow_toggle`: bool

                Whether to add an interactive toggle (buttons) to switch Sankey
                link arrowheads on/off.
                Default is `False`.

        """

        if len(paths) != len(weights) and len(weights) > 0:
            raise ValueError(f"{__name__}: Paths and weights must have the same length, if provided.")

        style = draw_options.get("style", "default")
        
        # Handle Sankey diagram separately
        if style == "sankey":
            # Check if graph is acyclic
            if not nx.is_directed_acyclic_graph(G):
                utils.logger.error(f"{__name__}: Sankey diagram requires an acyclic graph.")
                raise ValueError("Sankey diagram requires an acyclic graph.")

            try:
                sankey_arrowlen = float(draw_options.get("sankey_arrowlen", 0))
            except (TypeError, ValueError):
                utils.logger.error(f"{__name__}: draw_options['sankey_arrowlen'] must be numeric.")
                raise ValueError("draw_options['sankey_arrowlen'] must be numeric.")

            if sankey_arrowlen < 0:
                utils.logger.error(f"{__name__}: draw_options['sankey_arrowlen'] must be >= 0.")
                raise ValueError("draw_options['sankey_arrowlen'] must be >= 0.")

            sankey_color_toggle = bool(draw_options.get("sankey_color_toggle", False))
            sankey_arrow_toggle = bool(draw_options.get("sankey_arrow_toggle", False))
            color_nodes = bool(draw_options.get("color_nodes", False))
            show_graph_title = bool(draw_options.get("show_graph_title", False))
            default_arrowlen_for_toggle = sankey_arrowlen if sankey_arrowlen > 0 else 15.0
            
            try:
                import plotly.graph_objects as go
            except ImportError:
                utils.logger.error(f"{__name__}: plotly module not found. It should be installed with flowpaths. Try reinstalling: pip install --force-reinstall flowpaths")
                raise ImportError("plotly module not found. It should be installed with flowpaths. Try reinstalling: pip install --force-reinstall flowpaths")
            
            # Create node list in topological order, with sources and sinks at the end
            # This ordering can help preserve link ordering in the Sankey layout
            topo_order = list(nx.topological_sort(G))
            longest_path_len = nx.algorithms.dag.dag_longest_path_length(G)
            sankey_width = max(900, 500 + 50 * max(1, longest_path_len))
            
            # Identify sources (in-degree 0) and sinks (out-degree 0)
            sources = [node for node in topo_order if G.in_degree(node) == 0]
            sinks = [node for node in topo_order if G.out_degree(node) == 0]
            
            # Middle nodes (neither pure source nor pure sink)
            middle_nodes = [node for node in topo_order if node not in sources and node not in sinks]
            
            # Build node list: middle nodes in topo order, then sources, then sinks
            node_list = middle_nodes + sources + sinks
            node_dict = {node: idx for idx, node in enumerate(node_list)}
            
            # Define colors for paths (with transparency for blending)
            colors = [
                "rgba(255, 0, 0, 0.4)",      # red
                "rgba(0, 0, 255, 0.4)",      # blue
                "rgba(0, 128, 0, 0.4)",      # green
                "rgba(128, 0, 128, 0.4)",    # purple
                "rgba(165, 42, 42, 0.4)",    # brown
                "rgba(0, 255, 255, 0.4)",    # cyan
                "rgba(255, 255, 0, 0.4)",    # yellow
                "rgba(255, 192, 203, 0.4)",  # pink
                "rgba(128, 128, 128, 0.4)",  # grey
                "rgba(210, 105, 30, 0.4)",   # chocolate
                "rgba(0, 0, 139, 0.4)",      # darkblue
                "rgba(85, 107, 47, 0.4)",    # darkolivegreen
                "rgba(47, 79, 79, 0.4)",     # darkslategray
                "rgba(0, 191, 255, 0.4)",    # deepskyblue
                "rgba(95, 158, 160, 0.4)",   # cadetblue
                "rgba(139, 0, 139, 0.4)",    # darkmagenta
                "rgba(255, 193, 37, 0.4)",   # goldenrod 
            ]
            
            # Build links with path information to maintain consistent ordering at nodes
            # Structure: list of (source, target, weight, color, path_idx)
            links_with_metadata = []
            
            for path_idx, path in enumerate(paths):
                path_weight = weights[path_idx] if path_idx < len(weights) else 1
                path_color = colors[path_idx % len(colors)]
                
                # Add each edge in the path
                for i in range(len(path) - 1):
                    source = node_dict[path[i]]
                    target = node_dict[path[i + 1]]
                    links_with_metadata.append((source, target, path_weight, path_color, path_idx))
            
            # Sort links by path index to maintain consistent ordering throughout the diagram
            # This ensures edges from the same path appear in the same relative order at all nodes
            links_with_metadata.sort(key=lambda x: x[4])
            
            # Extract sorted components
            link_sources = [link[0] for link in links_with_metadata]
            link_targets = [link[1] for link in links_with_metadata]
            link_values = [link[2] for link in links_with_metadata]
            link_colors = [link[3] for link in links_with_metadata]
            
            # Create Sankey diagram
            link_dict = dict(
                source=link_sources,
                target=link_targets,
                value=link_values,
                color=link_colors,
            )
            if sankey_arrowlen > 0:
                link_dict["arrowlen"] = sankey_arrowlen

            node_color = "rgba(99, 110, 120, 0.85)" if not color_nodes else "rgba(31, 119, 180, 0.8)"

            base_fig = go.Figure(data=[go.Sankey(
                node=dict(
                    pad=15,
                    thickness=20,
                    line=dict(color="black", width=0.5),
                    label=[str(node) for node in node_list],
                    color=[node_color] * len(node_list),
                ),
                link=link_dict
            )])
            
            # Use graph ID as title if available
            graph_id = G.graph.get("id", fpid(G))
            title_text = f"{graph_id}" if show_graph_title and graph_id and graph_id != str(id(G)) else ""
            
            base_fig.update_layout(
                title_text=title_text,
                font_size=10,
                width=sankey_width,
                height=600,
            )

            fig = go.Figure(base_fig)

            updatemenus = []

            if sankey_color_toggle and len(link_colors) > 0:
                monochrome_colors = ["rgba(150, 150, 150, 0.6)"] * len(link_colors)
                updatemenus.append(
                    dict(
                        type="buttons",
                        direction="left",
                        x=0.0,
                        y=1.12,
                        showactive=True,
                        buttons=[
                            dict(
                                label="Colored links",
                                method="restyle",
                                args=[{"link.color": [link_colors]}],
                            ),
                            dict(
                                label="Monochrome links",
                                method="restyle",
                                args=[{"link.color": [monochrome_colors]}],
                            ),
                        ],
                    )
                )

            if sankey_arrow_toggle:
                updatemenus.append(
                    dict(
                        type="buttons",
                        direction="left",
                        x=0.0,
                        y=1.05,
                        showactive=True,
                        buttons=[
                            dict(
                                label="Arrowheads on",
                                method="restyle",
                                args=[{"link.arrowlen": [default_arrowlen_for_toggle]}],
                            ),
                            dict(
                                label="Arrowheads off",
                                method="restyle",
                                args=[{"link.arrowlen": [0]}],
                            ),
                        ],
                    )
                )

            if len(updatemenus) > 0:
                fig.update_layout(updatemenus=updatemenus)
            
            # Determine base filename and extension
            file_ext = filename.split('.')[-1].lower() if '.' in filename else ''
            base_filename = filename.rsplit('.', 1)[0] if '.' in filename else filename
            
            # Always save HTML (interactive version)
            html_filename = base_filename + '.html'
            fig.write_html(html_filename)
            utils.logger.info(f"{__name__}: Sankey diagram (HTML) saved as {html_filename}")
            
            # Also save static image (PDF by default, or specified format)
            static_format = file_ext if file_ext in ['png', 'pdf', 'svg', 'jpg', 'jpeg'] else 'pdf'
            static_filename = base_filename + '.' + static_format
            
            try:
                static_fig = go.Figure(base_fig)
                if static_format == 'pdf':
                    static_fig.update_layout(
                        width=sankey_width,
                        height=900,
                    )

                static_fig.write_image(static_filename, format=static_format)
                utils.logger.info(f"{__name__}: Sankey diagram (static) saved as {static_filename}")
            except Exception as e:
                utils.logger.warning(f"{__name__}: Could not save static image. Error: {e}")
                utils.logger.warning(f"{__name__}: Static image export may require additional system dependencies.")
            
            # Check if we're in a Jupyter notebook and show the figure
            if "get_ipython" in globals():
                try:
                    if globals()["get_ipython"]() is not None:
                        fig.show()
                except Exception:
                    pass  # Not in a notebook, just save
            
            return

        try:
            import graphviz as gv

            color_nodes = bool(draw_options.get("color_nodes", False))
        
            dot = gv.Digraph(format="pdf")
            dot.graph_attr["rankdir"] = "LR"  # Display the graph in landscape mode
            
            # style already extracted above
            if style == "default":
                dot.node_attr["shape"] = "rectangle"  # Rectangle nodes
                dot.node_attr["style"] = "rounded"  # Rounded rectangle nodes
            elif style == "points":
                dot.node_attr["shape"] = "point"  # Point nodes
                dot.node_attr["style"] = "filled"  # Filled point nodes
                # dot.node_attr['label'] = '' 
                dot.node_attr['width'] = '0.1' 

            colors = [
                "red",
                "blue",
                "green",
                "purple",
                "brown",
                "cyan",
                "yellow",
                "pink",
                "grey",
                "chocolate",
                "darkblue",
                "darkolivegreen",
                "darkslategray",
                "deepskyblue2",
                "cadetblue3",
                "darkmagenta",
                "goldenrod1"
            ]

            dot.attr('node', fontname='Arial')

            if draw_options.get("show_graph_edges", True):
                # drawing nodes
                for node in G.nodes():
                    neutral_node_color = "gray40"
                    color = neutral_node_color
                    penwidth = "1.0"
                    if color_nodes:
                        color = "black"
                        if node in additional_starts:
                            color = "green"
                            penwidth = "2.0"
                        elif node in additional_ends:
                            color = "red"
                            penwidth = "2.0"

                    if draw_options.get("show_node_weights", False) and flow_attr is not None and flow_attr in G.nodes[node]:
                        label = f"{G.nodes[node][flow_attr]}\\n{node}" if style != "points" else ""
                        dot.node(
                            name=str(node),
                            label=label,
                            shape="record",
                            color=color, 
                            penwidth=penwidth)
                    else:
                        label = str(node) if style != "points" else ""
                        dot.node(
                            name=str(node), 
                            label=str(node), 
                            color=color, 
                            penwidth=penwidth)

                # drawing edges
                for u, v, data in G.edges(data=True):
                    if draw_options.get("show_edge_weights", False):
                        dot.edge(
                            tail_name=str(u), 
                            head_name=str(v), 
                            label=str(data.get(flow_attr,"")),
                            fontname="Arial",)
                    else:
                        dot.edge(
                            tail_name=str(u), 
                            head_name=str(v))
                
                # drawing additional edges as dashed black lines
                for u, v in additional_edges:
                    dot.edge(
                        tail_name=str(u),
                        head_name=str(v),
                        color="black",
                        style="dashed",
                        penwidth="2.0"
                    )

            for index, path in enumerate(paths):
                pathColor = colors[index % len(colors)]
                for i in range(len(path) - 1):
                    if i == 0 and draw_options.get("show_path_weight_on_first_edge", True) or \
                        draw_options.get("show_path_weights", True):
                        dot.edge(
                            str(path[i]),
                            str(path[i + 1]),
                            fontcolor=pathColor,
                            color=pathColor,
                            penwidth=str(draw_options.get("pathwidth", 3.0)),
                            label=str(weights[index]) if len(weights) > 0 else "",
                            fontname="Arial",
                        )
                    else:
                        dot.edge(
                            str(path[i]),
                            str(path[i + 1]),
                            color=pathColor,
                            penwidth=str(draw_options.get("pathwidth", 3.0)),
                            )
                if len(path) == 1:
                    dot.node(str(path[0]), color=pathColor, penwidth=str(draw_options.get("pathwidth", 3.0)))        
                
            # Process subpath constraints: auto-detect node-based vs edge-based
            # Build mapping of nodes to constraint colors for node-based constraints
            node_constraint_colors = {}  # node -> list of (index, color) tuples
            
            for index, constraint in enumerate(subpath_constraints):
                if not constraint:
                    continue
                    
                constraint_color = colors[index % len(colors)]
                
                # Detect if this constraint is node-based or edge-based
                is_edge_based = isinstance(constraint[0], (tuple, list)) and len(constraint[0]) == 2
                
                if is_edge_based:
                    # Edge-based constraint: draw dashed edges
                    for i in range(len(constraint)):
                        if len(constraint[i]) != 2:
                            utils.logger.error(f"{__name__}: Subpath edges must be 2-tuples.")
                            raise ValueError("Subpath edges must be 2-tuples.")
                        dot.edge(
                            str(constraint[i][0]),
                            str(constraint[i][1]),
                            color=constraint_color,
                            style="dashed",
                            penwidth="2.0"
                        )
                else:
                    # Node-based constraint: nodes are a sequence
                    # Highlight nodes with constraint color (no dashed edges)
                    for node in constraint:
                        if node not in node_constraint_colors:
                            node_constraint_colors[node] = []
                        node_constraint_colors[node].append((index, constraint_color))
            
            # Re-draw nodes with constraint colors if any node-based constraints exist
            if node_constraint_colors:
                for node in node_constraint_colors:
                    constraint_list = node_constraint_colors[node]
                    # Use the color of the first constraint this node is in
                    # (or could use a blended approach if desired)
                    first_color = constraint_list[0][1]
                    
                    # Re-draw the node with the constraint color as fillcolor
                    # Preserve node label (including weights) and styling
                    label = str(node) if style != "points" else ""
                    if draw_options.get("show_node_weights", False) and flow_attr is not None and flow_attr in G.nodes[node]:
                        label = f"{G.nodes[node][flow_attr]}\\n{node}" if style != "points" else ""
                    
                    # Determine the style based on the drawing style
                    if style == "default":
                        node_style = "rounded,filled"
                    elif style == "points":
                        node_style = "filled"
                    else:
                        node_style = "filled"
                    
                    dot.node(
                        name=str(node),
                        label=label,
                        color="black",
                        fillcolor=first_color,
                        style=node_style,
                        penwidth="1.5"
                    )
                    
            dot.render(outfile=filename, view=False, cleanup=True)
        
        except ImportError:
            utils.logger.error(f"{__name__}: graphviz Python package not found. Install it with: pip install graphviz")
            raise ImportError("graphviz Python package not found. Install it with: pip install graphviz")
        except Exception as e:
            if "ExecutableNotFound" in type(e).__name__ or "dot" in str(e).lower():
                _os = platform.system()
                if _os == "Darwin":
                    _install_instructions = (
                        "  Option 1 – Homebrew (recommended):\n"
                        "    brew install graphviz\n"
                        "    (If Homebrew is not installed: https://brew.sh — one-line install, no sudo needed)\n"
                        "  Option 2 – MacPorts:\n"
                        "    sudo port install graphviz\n"
                        "  Option 3 – Conda (no sudo needed):\n"
                        "    conda install -c conda-forge graphviz"
                    )
                elif _os == "Linux":
                    _install_instructions = (
                        "  Option 1 – apt (Debian/Ubuntu, requires sudo):\n"
                        "    sudo apt install graphviz\n"
                        "  Option 2 – dnf/yum (Fedora/RHEL/CentOS, requires sudo):\n"
                        "    sudo dnf install graphviz\n"
                        "  Option 3 – Conda (no sudo needed, works on any Linux):\n"
                        "    conda install -c conda-forge graphviz"
                    )
                elif _os == "Windows":
                    _install_instructions = (
                        "  Option 1 – winget:\n"
                        "    winget install graphviz\n"
                        "  Option 2 – Chocolatey:\n"
                        "    choco install graphviz\n"
                        "  Option 3 – Conda (no admin rights needed):\n"
                        "    conda install -c conda-forge graphviz\n"
                        "  Option 4 – Download installer from https://graphviz.org/download/"
                    )
                else:
                    _install_instructions = (
                        "  Conda (no sudo/admin rights needed):\n"
                        "    conda install -c conda-forge graphviz\n"
                        "  Or see https://graphviz.org/download/ for your platform."
                    )
                msg = (
                    "The Graphviz 'dot' executable was not found on PATH.\n"
                    "The 'graphviz' Python package is only a thin wrapper — it requires the "
                    "Graphviz system binaries to be installed separately.\n"
                    f"{_install_instructions}\n"
                    "After installing, make sure 'dot' is on your PATH "
                    "(open a new terminal and run: dot -V)"
                )
                utils.logger.error(f"{__name__}: {msg}")
                raise RuntimeError(msg) from e
            raise

def get_subgraph_between_topological_nodes(graph: nx.DiGraph, topo_order: list, left: int, right: int) -> nx.DiGraph:
    """
    Create a subgraph with the nodes between left and right in the topological order, 
    including the edges between them, but also the edges from these nodes that are incident to nodes outside this range.
    """

    if left < 0 or right >= len(topo_order):
        utils.logger.error(f"{__name__}: Invalid range for topological order: {left}, {right}.")
        raise ValueError("Invalid range for topological order")
    if left > right:
        utils.logger.error(f"{__name__}: Invalid range for topological order: {left}, {right}.")
        raise ValueError("Invalid range for topological order")

    # Create a subgraph with the nodes between left and right in the topological order
    subgraph = nx.DiGraph()
    if "id" in graph.graph:
        subgraph.graph["id"] = graph.graph["id"]
    for i in range(left, right):
        subgraph.add_node(topo_order[i], **graph.nodes[topo_order[i]])

    fixed_nodes = set(subgraph.nodes())

    # Add the edges between the nodes in the subgraph
    for u, v in graph.edges():
        if u in fixed_nodes or v in fixed_nodes:
            subgraph.add_edge(u, v, **graph[u][v])
            if u not in fixed_nodes:
                subgraph.add_node(u, **graph.nodes[u])
            if v not in fixed_nodes:
                subgraph.add_node(v, **graph.nodes[v])

    return subgraph

def draw_WIP(graph: nx.DiGraph, paths: list, weights: list, id:str):

    import matplotlib.pyplot as plt
    import pydot

    pydot_graph = nx.drawing.nx_pydot.to_pydot(graph)
    pydot_graph.set_graph_defaults(rankdir='LR')
    pydot_graph.set_graph_defaults(shape='rectangle')
    
    print("Hello")
    pydot_graph.get_node("a")[0].get_pos()
    pydot_graph.write_dot(f"{id}.dot")
    
    # Read the dot file and extract node positions
    pos = {}
    with open(f"{id}.dot", "r") as file:
        lines = file.readlines()
        for i, line in enumerate(lines):
            if "pos=" in line and "->" not in lines[i - 1]:
                node_id = lines[i - 1].split("[")[0].strip()
                print("node_id", node_id)
                pos_str = line.split("pos=")[1].split('"')[1]
                x, y = map(float, pos_str.split(","))
                pos[node_id] = (x, y)
    
    print(pos)
    
    # pydot_graph.write_png(f"{id}.png")

    # tmp_G = graph

    # g = pydot.Dot(graph_type="digraph")
    
    # print(pydot_graph.get_node("a")[0])

    # pos = nx.nx_pydot.pydot_layout(graph, prog="dot")

    print(pos)

    # # Draw nodes
    # for node, (x, y) in pos.items():
    #     plt.scatter(x, y, s=800, edgecolors="tab:gray", alpha=0.9, color="tab:blue", marker='.')
    #     plt.text(x, y + 4, str(node), fontsize=12, ha='center', va='center', color='black')

    options = {"edgecolors": "tab:gray", "node_size": 800, "alpha": 0.9}
    basic_line_width = 2.0
    nx.draw_networkx_nodes(graph, pos, nodelist=graph.nodes(), node_color="tab:blue", **options)
    nx.draw_networkx_edges(graph, pos, width=basic_line_width, alpha=0.5, arrowsize=2)
    

    # # Draw edges
    # for (u, v, data) in graph.edges(data=True):
    #     x1, y1 = pos[str(u)]
    #     x2, y2 = pos[str(v)]
    #     plt.plot([x1, x2], [y1, y2], color="tab:gray", alpha=0, linestyle='-', linewidth=basic_line_width)
    #     # Optionally, add arrowheads
    #     plt.arrow(x1, y1, x2 - x1, y2 - y1, head_width=1, head_length=1, fc='tab:gray', ec='tab:gray')

    # Draw paths
    # Sort paths by weight in decreasing order
    sorted_paths = sorted(zip(paths, weights), key=lambda x: x[1], reverse=True)
    total_weight = sum(weights)
    colors = ["tab:red", "tab:green", "tab:blue", "tab:orange", "tab:purple", "tab:brown"]
    separator = 2  # Smaller separator between paths
    previous_shift = basic_line_width  # Initial shift up
    linewidth = [0 for i in range(len(sorted_paths))]

    for i, (path, weight) in enumerate(sorted_paths):
        path_edges = list(zip(path[:-1], path[1:]))
        x_coords = []
        y_coords = []
        linewidth[i] = max(2,(weight / total_weight) * 30)  # Set linewidth proportional to the path weight as a percentage of the total weight
        print("linewidth", linewidth[i])
        for (u, v) in path_edges:
            x1, y1 = pos[str(u)]
            x2, y2 = pos[str(v)]
            x_coords.extend([x1, x2])
            y_coords.extend([y1, y2])
        plt.plot(x_coords, y_coords, color=colors[i % len(colors)], alpha=0.35, linestyle='-', linewidth=linewidth[i])
        print("previous_shift", previous_shift)
        previous_shift += linewidth[i]/8 + separator  # Shift up for the next path

    # nodes
    options = {"edgecolors": "tab:gray", "node_size": 800, "alpha": 0.9}
    # nx.draw_networkx_nodes(G, pos, nodelist=[0, 1, 2, 3], node_color="tab:red", **options)
    # nx.draw_networkx_nodes(G, pos, nodelist=[4, 5, 6, 7], node_color="tab:blue", **options)
    # nx.draw_networkx_nodes(tmp_G, pos, nodelist=tmp_G.nodes(), node_color="tab:blue", **options)



    # edges
    # nx.draw_networkx_edges(tmp_G, pos, width=1.0, alpha=0.5, connectionstyle="arc3,rad=0.1")
    # nx.draw_networkx_edges(
    #     tmp_G,
    #     pos,
    #     edgelist=[(0, 1), (1, 2), (2, 3), (3, 0)],
    #     width=15,
    #     alpha=0.5,
    #     edge_color="tab:red",
    # )
    # nx.draw_networkx_edges(
    #     tmp_G,
    #     pos,
    #     edgelist=[(0, 1), (1, 2), (2, 3), (3, 0)],
    #     width=5,
    #     alpha=0.5,
    #     edge_color="tab:blue",
    # )
    # nx.draw_networkx_edges(
    #     tmp_G,
    #     pos,
    #     edgelist=[(4, 5), (5, 6), (6, 7), (7, 4)],
    #     width=8,
    #     alpha=0.5,
    #     edge_color="tab:blue",
    # )


    # # some math labels
    # labels = {}
    # labels[0] = r"$a$"
    # labels[1] = r"$b$"
    # labels[2] = r"$c$"
    # labels[3] = r"$d$"
    # labels[4] = r"$\alpha$"
    # labels[5] = r"$\beta$"
    # labels[6] = r"$\gamma$"
    # labels[7] = r"$\delta$"
    # nx.draw_networkx_labels(tmp_G, pos, labels, font_size=22, font_color="whitesmoke")

    plt.tight_layout()
    plt.axis("off")
    plt.savefig(f"{id}.pdf")
