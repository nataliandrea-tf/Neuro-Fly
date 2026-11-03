"""Red neuronal restringida por conectoma (Etapa 2, fase F2.3).

Modelo de tasa discretizado con Euler (Ecuación 1 del informe):
    v <- v + (dt / tau) * (-v + W f(v) + B u + b)
con W_ij = M_ij * sigma_j * N_ij * g_ij (Ecuación 2). La máscara M, los signos sigma y los conteos
de sinapsis N son fijos (buffers); solo se entrenan g (por conexión), tau, b y las capas de entrada y lectura.
"""
from __future__ import annotations

import networkx as nx
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _inv_softplus(x: float) -> float:
    return float(np.log(np.expm1(x)))


def pick_io_neurons(g: nx.DiGraph, n_in: int, n_out: int,
                    in_types=("ER",), out_types=("PFL",)) -> tuple[list, list]:
    """Neuronas de entrada y salida. Prioriza tipos con rol conocido en el complejo central:
    neuronas anillo (ER, entradas sensoriales al elipsoide) y PFL (salidas premotoras de giro).
    Si no hay suficientes, completa con las de mayor grado de salida / entrada."""
    nodes = list(g.nodes())
    by_type = lambda prefixes: [n for n in nodes if str(g.nodes[n].get("type", "")).startswith(prefixes)]
    ins = by_type(tuple(in_types))[:n_in]
    outs = [n for n in by_type(tuple(out_types)) if n not in ins][:n_out]
    rest = [n for n in sorted(nodes, key=lambda n: -g.out_degree(n)) if n not in ins and n not in outs]
    ins += rest[: n_in - len(ins)]
    rest = [n for n in sorted(nodes, key=lambda n: -g.in_degree(n)) if n not in ins and n not in outs]
    outs += rest[: n_out - len(outs)]
    return ins, outs


class ConnectomeRNN(nn.Module):
    def __init__(self, g: nx.DiGraph, obs_dim: int, n_actions: int, n_in: int = 32, n_out: int = 16,
                 dt: float = 0.2, substeps: int = 4, weight_scale: float | None = None):
        super().__init__()
        self.node_ids = list(g.nodes())
        idx = {n: i for i, n in enumerate(self.node_ids)}
        self.n = len(self.node_ids)
        pre = torch.tensor([idx[u] for u, v in g.edges()], dtype=torch.long)
        post = torch.tensor([idx[v] for u, v in g.edges()], dtype=torch.long)
        syn = torch.tensor([float(d["weight"]) for *_, d in g.edges(data=True)])
        sign = torch.tensor([float(g.nodes[u]["sign"]) for u, _ in g.edges()])
        # Estructura fija heredada del conectoma (no entrenable)
        self.register_buffer("edge_index", torch.stack([post, pre]))   # fila = postsináptica
        self.register_buffer("edge_sign", sign)
        self.register_buffer("edge_syn", syn)
        # Escala para que la suma de entradas tenga magnitud ~1 (normaliza por sinapsis de entrada)
        in_syn = torch.zeros(self.n).index_add_(0, post, syn).clamp_min(1.0)
        self.register_buffer("edge_norm", 1.0 / in_syn[post])
        s0 = weight_scale if weight_scale is not None else 1.0
        # Parámetros funcionales entrenables
        self.g_raw = nn.Parameter(torch.full((len(syn),), _inv_softplus(s0)))
        self.tau_raw = nn.Parameter(torch.full((self.n,), _inv_softplus(1.0)))
        self.bias = nn.Parameter(torch.zeros(self.n))
        ins, outs = pick_io_neurons(g, n_in, n_out)
        self.in_ids, self.out_ids = ins, outs
        self.register_buffer("in_idx", torch.tensor([idx[n] for n in ins], dtype=torch.long))
        self.register_buffer("out_idx", torch.tensor([idx[n] for n in outs], dtype=torch.long))
        self.encoder = nn.Linear(obs_dim, len(ins))
        self.readout = nn.Linear(len(outs), n_actions)
        self.value = nn.Linear(len(outs), 1)
        self.dt, self.substeps = dt, substeps

    # --------------------------------------------------------------- propiedades
    def edge_weights(self) -> torch.Tensor:
        """W_ij efectivos sobre las aristas del conectoma (siempre con el signo fijo)."""
        return self.edge_sign * self.edge_syn * self.edge_norm * F.softplus(self.g_raw)

    def dense_weights(self) -> torch.Tensor:
        W = torch.zeros(self.n, self.n, device=self.g_raw.device)
        W[self.edge_index[0], self.edge_index[1]] = self.edge_weights()
        return W

    def connectivity_mask(self) -> torch.Tensor:
        M = torch.zeros(self.n, self.n, dtype=torch.bool)
        M[self.edge_index[0].cpu(), self.edge_index[1].cpu()] = True
        return M

    # --------------------------------------------------------------- dinámica
    def init_state(self, batch: int = 1) -> torch.Tensor:
        return torch.zeros(batch, self.n, device=self.g_raw.device)

    def recurrent_input(self, r: torch.Tensor) -> torch.Tensor:
        W = torch.sparse_coo_tensor(self.edge_index, self.edge_weights(), (self.n, self.n),
                                    check_invariants=False)
        return torch.sparse.mm(W, r.T).T

    def step(self, obs: torch.Tensor, v: torch.Tensor):
        tau = F.softplus(self.tau_raw) + 0.05
        u = torch.zeros_like(v)
        u[:, self.in_idx] = self.encoder(obs)
        for _ in range(self.substeps):
            r = F.relu(v)
            dv = -v + self.recurrent_input(r) + u + self.bias
            v = v + (self.dt / tau) * dv
        out = F.relu(v[:, self.out_idx])
        return self.readout(out), self.value(out).squeeze(-1), v

    def n_trainable(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
