Intron graphs (IsoQuant 4.1 `ilp_conversion_4.1`: SIRV ONT R10 / R9 full depth, Mouse ONT simulated R10.4 / R9.4) for
tests/test_presets.py. Only vertices.tsv, edges.tsv and read_subpaths.tsv are kept.
`expected_preprocessing.json`: the graph and the subpath constraints after the junction-ratio filter (jrX: intron
vertices < X% of an adjacent intron vertex) and the depth-relative read-path filter (rcrXX: read paths with >= XX/1000
of the gene's reads, at least 1), as computed by the benchmark scripts of the flowpaths paper (sirv_run.py), which
the library functions must reproduce.
