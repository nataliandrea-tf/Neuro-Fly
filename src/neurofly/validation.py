"""Validación estructural (Etapa 2, fase F2.4): pruebas PR1 a PR4 del plan de pruebas."""
from __future__ import annotations

import networkx as nx
import torch

from .connectome import Subgraph
from .model import ConnectomeRNN


def validate_model(sg: Subgraph, g: nx.DiGraph, model: ConnectomeRNN) -> dict:
    idx = {n: i for i, n in enumerate(model.node_ids)}
    # PR1: el grafo contiene exactamente las neuronas y conexiones extraídas
    pr1 = (g.number_of_nodes() == len(sg.neurons) and g.number_of_edges() == len(sg.edges))
    # PR2: la máscara de PyTorch coincide arista por arista con el grafo
    M = model.connectivity_mask()
    expected = torch.zeros_like(M)
    for u, v in g.edges():
        expected[idx[v], idx[u]] = True
    pr2 = bool(torch.equal(M, expected))
    # PR3: ninguna conexión fuera de la máscara tiene peso distinto de cero
    W = model.dense_weights().detach()
    pr3 = bool((W[~M] == 0).all())
    # PR4: el signo de cada peso coincide con el neurotransmisor de la neurona presináptica
    signs = torch.tensor([g.nodes[u]["sign"] for u, _ in g.edges()], dtype=torch.float32)
    pr4 = bool(torch.equal(torch.sign(model.edge_weights().detach()), signs))
    return {"PR1_integridad": pr1, "PR2_fidelidad": pr2, "PR3_topologia": pr3, "PR4_signos": pr4}
