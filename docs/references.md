#  References

The (M)ILPs for flow decomposition-like problems at the core of this package appeared in: 

1. Fernando H. C. Dias, Lucia Williams, Brendan Mumey, Alexandru I. Tomescu, 
[**Fast, Flexible, and Exact Minimum Flow Decompositions via ILP**](https://doi.org/10.1007/978-3-031-04749-7_14),
RECOMB 2022 - 26th Annual International Conference on Research in Computational Molecular Biology, Lecture Notes in Computer Science 13278, 230--245, 2022 [**(preprint)**](https://arxiv.org/abs/2201.10923)

2. Fernando H.C. Dias, Lucia Williams, Brendan Mumey, Alexandru I. Tomescu,
[**Efficient Minimum Flow Decomposition via Integer Linear Programming**](https://doi.org/10.1089/cmb.2022.0257),
Journal of Computational Biology 29(11), 1252--1267, 2022

3. Fernando H. C. Dias, Lucia Williams, Brendan Mumey, Alexandru I. Tomescu [**Minimum Flow Decomposition in Graphs with Cycles using Integer Linear Programming**](https://doi.org/10.1007/s10898-025-01556-8), Journal of Global Optimization 93, 1145--1176, 2025

4. Fernando H. C. Dias, Alexandru I. Tomescu
[**Accurate Flow Decomposition via Robust Integer Linear Programming**](https://doi.org/10.1109/TCBB.2024.3433523)
IEEE/ACM Transactions on Computational Biology and Bioinformatics 21(6), 1955-1964, 2024 [**(preprint)**](https://researchportal.helsinki.fi/files/325850154/TCBB3433523.pdf)

5. Jin Zhao, Haodi Feng, Daming Zhu, Yu Lin,
[**MultiTrans: An Algorithm for Path Extraction Through Mixed Integer Linear Programming for Transcriptome Assembly**](https://doi.org/10.1109/TCBB.2021.3083277),
IEEE/ACM Transactions on Computational Biology and Bioinformatics 19(1), 48-56, 2022


The flow decomposition with subpath constraints problem was formalized in:

1. Lucia Williams, Alexandru I. Tomescu, Brendan Mumey
[**Flow Decomposition with Subpath Constraints**](https://doi.org/10.1109/tcbb.2022.3147697),
IEEE/ACM Transactions on Computational Biology and Bioinformatics 20(1), 360--370, 2023

The safety optimizations applied to all the path-/walk-finding models appeared in:

1. Andreas Grigorjew, Fernando H. C. Dias, Andrea Cracco, Romeo Rizzi, Alexandru I. Tomescu
[**Accelerating ILP solvers for Minimum Flow Decompositions through search space and dimensionality reductions**](https://doi.org/10.4230/LIPIcs.SEA.2024.14)
SEA 2024 - 22nd International Symposium on Experimental Algorithms, Leibniz International Proceedings in Informatics (LIPIcs) 301, 14:1--14:19, 2024

2. Francisco Sena, Romeo Rizzi, Alexandru I. Tomescu
[**Safe Sequences via Dominators in DAGs for Path-Covering Problems**](https://doi.org/10.4230/LIPIcs.ESA.2025.55), ESA 2025 - 33rd Annual European Symposium on Algorithms (Track B), 55:1--55:17, 2025

3. Francisco Sena, Alexandru I. Tomescu
[**Fast and Flexible Flow Decompositions in General Graphs via Dominators**](https://arxiv.org/abs/2511.19153), arXiv, 2025

The lower bounds on the number of paths used by [Minimum Flow Decomposition](minimum-flow-decomposition.md), namely the edge width (Proposition 12), the weighted-cut bound (Proposition 14) and $\lceil \log_2 D \rceil$, where $D$ is the number of distinct flow values (Proposition 16), appeared in:

1. Bénédicte Vatinlen, Fabrice Chauvet, Philippe Chrétienne, Philippe Mahey
[**Simple bounds and greedy algorithms for decomposing a flow into a minimal set of paths**](https://doi.org/10.1016/j.ejor.2006.05.043),
European Journal of Operational Research 185(3), 1390--1401, 2008

The flow-width lower bound for integer weights appeared in:

1. Andreas Grigorjew, Wanchote Po Jiamjitrak, Brendan Mumey, Alexandru I. Tomescu
[**Width Parameters for Minimum Flow Decomposition**](https://arxiv.org/abs/2409.20278), arXiv, 2024

The MFDW model (minimum flow decomposition with given weights, option `optimize_with_mfdw`) appeared in the SEA 2024 paper above (Section 5).

See the page of each decomposition model for some references to papers introducing them.