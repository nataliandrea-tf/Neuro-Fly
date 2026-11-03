"""Grafo dirigido y ponderado del subgrafo (Etapa 2, fase F2.2) y líneas base aleatorizadas."""
from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd

from .connectome import Subgraph


def build_graph(sg: Subgraph) -> nx.DiGraph:
    g = nx.DiGraph()
    for r in sg.neurons.itertuples(index=False):
        g.add_node(int(r.bodyId), type=r.type if isinstance(r.type, str) else "",
                   sign=int(r.sign), nt=r.nt if isinstance(r.nt, str) else "")
    for r in sg.edges.itertuples(index=False):
        g.add_edge(int(r.pre), int(r.post), weight=int(r.weight))
    return g


def structural_stats(g: nx.DiGraph) -> dict:
    n, m = g.number_of_nodes(), g.number_of_edges()
    indeg = np.array([d for _, d in g.in_degree()]); outdeg = np.array([d for _, d in g.out_degree()])
    w = np.array([d["weight"] for *_, d in g.edges(data=True)])
    signs = np.array([g.nodes[u]["sign"] for u, _ in g.edges()])
    scc = max((len(c) for c in nx.strongly_connected_components(g)), default=0)
    return {
        "neuronas": n,
        "conexiones": m,
        "sinapsis_totales": int(w.sum()),
        "densidad": m / (n * (n - 1)) if n > 1 else 0.0,
        "grado_entrada_medio": float(indeg.mean()),
        "grado_salida_max": int(outdeg.max()),
        "sinapsis_por_conexion_mediana": float(np.median(w)),
        "fraccion_conexiones_inhibitorias": float((signs < 0).mean()),
        "componente_fuerte_mayor": scc,
        "reciprocidad": float(nx.reciprocity(g)),
        "clustering_medio": float(nx.average_clustering(g.to_undirected())),
    }


def degree_preserving(g: nx.DiGraph, seed: int = 0, swaps_per_edge: float = 2.0) -> nx.DiGraph:
    """Línea base T2: reconexión que conserva grados de entrada y salida (Maslov y Sneppen, 2002).
    Los pesos se reasignan al azar entre las aristas nuevas; signos y nodos se conservan."""
    h = nx.DiGraph(); h.add_nodes_from(g.nodes(data=True))
    h.add_edges_from(g.edges())
    m = h.number_of_edges()
    nx.directed_edge_swap(h, nswap=int(swaps_per_edge * m), max_tries=int(50 * m), seed=seed)
    return _assign_weights(g, h, seed)


def erdos_renyi(g: nx.DiGraph, seed: int = 0) -> nx.DiGraph:
    """Línea base T3: grafo aleatorio dirigido con igual número de nodos y aristas (Erdős y Rényi, 1959)."""
    nodes = list(g.nodes())
    r = nx.gnm_random_graph(len(nodes), g.number_of_edges(), seed=seed, directed=True)
    h = nx.DiGraph(); h.add_nodes_from(g.nodes(data=True))
    h.add_edges_from((nodes[u], nodes[v]) for u, v in r.edges())
    return _assign_weights(g, h, seed)


def _assign_weights(src: nx.DiGraph, dst: nx.DiGraph, seed: int) -> nx.DiGraph:
    rng = np.random.default_rng(seed)
    w = np.array([d["weight"] for *_, d in src.edges(data=True)])
    rng.shuffle(w)
    for (u, v), wi in zip(dst.edges(), w):
        dst[u][v]["weight"] = int(wi)
    return dst


def graph_to_frames(g: nx.DiGraph) -> tuple[pd.DataFrame, pd.DataFrame]:
    nodes = pd.DataFrame([{"bodyId": n, **d} for n, d in g.nodes(data=True)])
    edges = pd.DataFrame([{"pre": u, "post": v, "weight": d["weight"]} for u, v, d in g.edges(data=True)])
    return nodes, edges
