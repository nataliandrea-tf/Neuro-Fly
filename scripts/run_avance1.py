"""Ejecuta de punta a punta el prototipo del Avance 1 y genera los valores de la Tabla 16 del informe.

Datos reales (requiere token de neuPrint):
    NEUPRINT_TOKEN=... python scripts/run_avance1.py
Sin conexión, con un subgrafo sintético (solo para probar el código):
    python scripts/run_avance1.py --synthetic
"""
import argparse
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from neurofly import (Subgraph, SubgraphConfig, fetch_subgraph, synthetic_subgraph, build_graph,
                      structural_stats, degree_preserving, ConnectomeRNN, FlyArena2D)
from neurofly.prototype import run_episode, evaluate, save_gif, write_summary
from neurofly.validation import validate_model
from neurofly.signs import assign_signs, sign_report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--data", default="data/cx_hemibrain_v1.2.1")
    ap.add_argument("--out", default="results")
    ap.add_argument("--min-weight", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--signos", choices=["literatura", "malecns"], default="literatura",
                    help="fuente del neurotransmisor de cada neurona (ver src/neurofly/signs.py)")
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    # F2.1 Extracción
    if args.synthetic:
        sg = synthetic_subgraph(seed=args.seed); args.out = args.out + "/sintetico"
    elif Path(args.data, "edges.csv").exists():
        sg = Subgraph.load(args.data)
    else:
        token = os.environ.get("NEUPRINT_TOKEN")
        if not token:
            sys.exit("Falta NEUPRINT_TOKEN (neuprint.janelia.org > Account > Auth Token).")
        sg = fetch_subgraph(token, SubgraphConfig(min_total_weight=args.min_weight))
        sg.save(args.data)
    # Signo de cada conexión según el neurotransmisor de la neurona presináptica
    if not args.synthetic:
        sg = assign_signs(sg, args.signos, os.environ.get("NEUPRINT_TOKEN"))
        rep = sign_report(sg)
        print(rep.to_string(index=False))
    # F2.2 Grafo
    g = build_graph(sg)
    stats = structural_stats(g)
    # F2.3 Red
    env = FlyArena2D()
    model = ConnectomeRNN(g, obs_dim=env.observation_space.shape[0], n_actions=env.action_space.n)
    # F2.4 Validación estructural (PR1-PR4)
    checks = validate_model(sg, g, model)
    # Prototipo: la red controla al agente (sin entrenar)
    ep = run_episode(model, env, seed=args.seed, record=True)
    save_gif(ep["frames"], Path(args.out) / "prototipo_avance1.gif")
    ev = evaluate(model, n_episodes=20, seed=100)
    t2 = degree_preserving(g, seed=args.seed)

    summary = {
        "Conjunto de datos y versión": sg.config.dataset,
        "Región seleccionada": ", ".join(sg.config.rois) if not args.synthetic else "sintética",
        "Umbral mínimo de sinapsis por conexión": sg.config.min_total_weight,
        "Neuronas del subgrafo": stats["neuronas"],
        "Conexiones del subgrafo": stats["conexiones"],
        "Sinapsis totales representadas": stats["sinapsis_totales"],
        "Densidad de la matriz de conectividad": round(stats["densidad"], 5),
        "Fracción de conexiones inhibitorias": round(stats["fraccion_conexiones_inhibitorias"], 3),
        "Fuente del signo sináptico": "sintética" if args.synthetic else args.signos,
        "Neuronas con neurotransmisor sin información (supuestas excitatorias)":
            int((sg.neurons.get("nt") == "desconocido").sum()) if not args.synthetic else 0,
        "Neuronas de entrada / de salida": f"{len(model.in_ids)} / {len(model.out_ids)}",
        "Parámetros entrenables": model.n_trainable(),
        "Pruebas PR1 a PR4": "aprobadas" if all(checks.values()) else f"fallidas: {checks}",
        "Línea base T2 (grados preservados)": f"{t2.number_of_nodes()} neuronas, {t2.number_of_edges()} conexiones",
        "Prototipo sin entrenar: alimento medio por episodio": round(ev["alimento_medio"], 2),
        "Prototipo sin entrenar: colisiones medias por episodio": round(ev["colisiones_medias"], 1),
    }
    write_summary({**summary, "_estadisticas_grafo": stats, "_pruebas": checks}, args.out)
    for k, v in summary.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
