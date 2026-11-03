"""Asignación del signo de las sinapsis según el neurotransmisor de la neurona presináptica.

El conjunto hemibrain v1.2.1 en neuPrint no incluye neurotransmisor por neurona, por lo que se ofrecen
dos fuentes:

* ``"literatura"`` (por defecto): tabla por tipo celular del complejo central. Neuronas anillo (ER) GABAérgicas
  y Delta7 glutamatérgicas (inhibitorias); neuronas columnares (EPG, PEN, PEG, PFN, PFL, PFR, PFGs, FC, FS,
  FR, hDelta, vDelta) colinérgicas (Hulse et al., 2021). Los tipos sin información documentada se marcan
  como ``desconocido`` y se tratan como excitatorios; su proporción se informa.
* ``"malecns"``: consenso de neurotransmisor del conectoma Male CNS (Berg et al., 2026), que incluye la
  equivalencia con los tipos del hemibrain (``hemibrainType``). Requiere token de neuPrint.
"""
from __future__ import annotations

import re

import pandas as pd

from .connectome import Subgraph, nt_to_sign

# (expresión regular sobre el tipo celular, neurotransmisor)
CX_RULES = [
    (r"^ER\d", "gaba"),
    (r"^Delta7", "glutamate"),
    (r"^(EPG|EPGt|PEN|PEG|PFN|PFL|PFR|PFGs|FC|FS|FR|hDelta|vDelta)", "acetylcholine"),
]


def nt_from_type(t) -> str | None:
    if not isinstance(t, str):
        return None
    for pat, nt in CX_RULES:
        if re.match(pat, t):
            return nt
    return None


def assign_signs(sg: Subgraph, source: str = "literatura", token: str | None = None) -> Subgraph:
    neurons = sg.neurons.copy()
    if source == "malecns":
        if not token:
            raise ValueError("La fuente 'malecns' requiere token de neuPrint")
        table = malecns_type_nt(neurons["type"].dropna().unique().tolist(), token)
        neurons["nt"] = neurons["type"].map(table)
        neurons["nt_fuente"] = neurons["nt"].notna().map({True: "Male CNS", False: None})
    else:
        neurons["nt"] = None; neurons["nt_fuente"] = None
    missing = neurons["nt"].isna()
    neurons.loc[missing, "nt"] = neurons.loc[missing, "type"].map(nt_from_type)
    neurons.loc[missing & neurons["nt"].notna(), "nt_fuente"] = "literatura"
    neurons["nt"] = neurons["nt"].fillna("desconocido")
    neurons["nt_fuente"] = neurons["nt_fuente"].fillna("supuesto excitatorio")
    neurons["sign"] = neurons["nt"].map(lambda x: 1 if x == "desconocido" else nt_to_sign(x))
    return Subgraph(neurons, sg.edges, sg.config)


def malecns_type_nt(types: list[str], token: str, server: str = "neuprint.janelia.org") -> dict:
    """Neurotransmisor de consenso por tipo del hemibrain, tomado del conjunto Male CNS en neuPrint."""
    from neuprint import Client, NeuronCriteria as NC, fetch_neurons
    probe = Client(server, token=token)
    ds = sorted(d for d in probe.fetch_datasets() if d.startswith("male-cns"))[-1]
    client = Client(server, dataset=ds, token=token)
    df, _ = fetch_neurons(NC(hemibrainType=types, client=client), client=client)
    col = next(c for c in ("consensusNt", "predictedNt", "celltypePredictedNt") if c in df.columns)
    df = df.dropna(subset=["hemibrainType", col])
    return df.groupby("hemibrainType")[col].agg(lambda s: s.mode().iat[0]).to_dict()


def sign_report(sg: Subgraph) -> pd.DataFrame:
    n = sg.neurons
    return (n.groupby(["nt", "nt_fuente"]).size().rename("neuronas").reset_index()
              .sort_values("neuronas", ascending=False))
