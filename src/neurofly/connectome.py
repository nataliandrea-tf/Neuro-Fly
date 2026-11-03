"""Extracción del subgrafo del conectoma desde neuPrint (Etapa 2, fase F2.1).

El subgrafo por defecto es el complejo central (CX) del conjunto de datos hemibrain v1.2.1:
neuronas trazadas con arborizaciones en sus regiones y las conexiones entre ellas.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path

import pandas as pd

# Mapeo neurotransmisor -> signo de la sinapsis (supuesto declarado en el informe, sección 2.2.3)
NT_SIGN = {
    "acetylcholine": 1, "ach": 1,
    "gaba": -1,
    "glutamate": -1, "glu": -1,   # en Drosophila el glutamato actúa mayoritariamente como inhibitorio (GluCl)
    "dopamine": 1, "da": 1,
    "serotonin": 1, "5ht": 1,
    "octopamine": 1, "oa": 1,
    "histamine": -1,
}
NT_COLUMNS = ("consensusNt", "predictedNt", "celltypePredictedNt")


@dataclass
class SubgraphConfig:
    dataset: str = "hemibrain:v1.2.1"
    server: str = "neuprint.janelia.org"
    rois: list[str] = field(default_factory=lambda: ["EB", "FB", "PB", "NO"])
    status: str = "Traced"
    min_roi_synapses: int = 10          # sinapsis mínimas de la neurona dentro del CX para incluirla
    min_total_weight: int = 3           # sinapsis mínimas por conexión (descarta contactos espurios)


@dataclass
class Subgraph:
    neurons: pd.DataFrame      # bodyId, type, instance, sign, nt
    edges: pd.DataFrame        # pre, post, weight
    config: SubgraphConfig

    def save(self, folder: str | Path) -> None:
        folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
        self.neurons.to_csv(folder / "neurons.csv", index=False)
        self.edges.to_csv(folder / "edges.csv", index=False)
        (folder / "config.json").write_text(json.dumps(asdict(self.config), indent=2))

    @classmethod
    def load(cls, folder: str | Path) -> "Subgraph":
        folder = Path(folder)
        cfg = SubgraphConfig(**json.loads((folder / "config.json").read_text()))
        return cls(pd.read_csv(folder / "neurons.csv"), pd.read_csv(folder / "edges.csv"), cfg)


def nt_to_sign(nt) -> int:
    if not isinstance(nt, str) or not nt.strip():
        return 1
    return NT_SIGN.get(nt.strip().lower(), 1)


def fetch_subgraph(token: str, cfg: SubgraphConfig | None = None) -> Subgraph:
    """Descarga neuronas y conexiones desde neuPrint. Requiere un token personal (neuprint.janelia.org > Account)."""
    from neuprint import Client, NeuronCriteria as NC, fetch_neurons, fetch_adjacencies

    cfg = cfg or SubgraphConfig()
    client = Client(cfg.server, dataset=cfg.dataset, token=token)
    crit = NC(rois=cfg.rois, roi_req="any", status=cfg.status,
              min_roi_inputs=1, min_roi_outputs=1, client=client)
    neurons, roi_counts = fetch_neurons(crit, client=client)
    # neuronas con presencia suficiente dentro de las regiones elegidas
    inside = roi_counts[roi_counts["roi"].isin(cfg.rois)].groupby("bodyId")[["pre", "post"]].sum().sum(axis=1)
    keep = inside[inside >= cfg.min_roi_synapses].index
    neurons = neurons[neurons["bodyId"].isin(keep)].copy()

    ids = neurons["bodyId"].tolist()
    _, conn = fetch_adjacencies(sources=ids, targets=ids, min_total_weight=cfg.min_total_weight,
                                client=client)
    edges = (conn.groupby(["bodyId_pre", "bodyId_post"], as_index=False)["weight"].sum()
                 .rename(columns={"bodyId_pre": "pre", "bodyId_post": "post"}))
    edges = edges[edges["pre"] != edges["post"]]
    edges = edges[edges["weight"] >= cfg.min_total_weight].reset_index(drop=True)
    return Subgraph(_tidy_neurons(neurons, edges), edges, cfg)


def _tidy_neurons(neurons: pd.DataFrame, edges: pd.DataFrame) -> pd.DataFrame:
    used = set(edges["pre"]) | set(edges["post"])
    df = neurons[neurons["bodyId"].isin(used)].copy()
    nt_col = next((c for c in NT_COLUMNS if c in df.columns), None)
    df["nt"] = df[nt_col] if nt_col else None
    df["sign"] = df["nt"].map(nt_to_sign)
    for c in ("type", "instance"):
        if c not in df.columns:
            df[c] = None
    return df[["bodyId", "type", "instance", "nt", "sign"]].reset_index(drop=True)


def synthetic_subgraph(n: int = 300, p: float = 0.03, seed: int = 0) -> Subgraph:
    """Subgrafo sintético con estructura modular, para pruebas sin acceso a neuPrint."""
    import numpy as np
    rng = np.random.default_rng(seed)
    blocks = rng.integers(0, 6, size=n)
    rows = []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            pij = p * (4.0 if blocks[i] == blocks[j] else 0.5)
            if rng.random() < pij:
                rows.append((i + 1, j + 1, int(rng.integers(3, 60))))
    edges = pd.DataFrame(rows, columns=["pre", "post", "weight"])
    types = [f"T{b}" for b in blocks]
    types[:8] = ["ER1"] * 8                        # entradas sensoriales simuladas
    types[-6:] = ["PFL3"] * 6                      # salidas premotoras simuladas
    nts = rng.choice(["acetylcholine", "gaba", "glutamate"], size=n, p=[0.6, 0.25, 0.15])
    neurons = pd.DataFrame({"bodyId": range(1, n + 1), "type": types, "instance": types, "nt": nts})
    neurons["sign"] = neurons["nt"].map(nt_to_sign)
    used = set(edges["pre"]) | set(edges["post"])
    neurons = neurons[neurons["bodyId"].isin(used)].reset_index(drop=True)
    return Subgraph(neurons, edges, SubgraphConfig(dataset="synthetic"))
