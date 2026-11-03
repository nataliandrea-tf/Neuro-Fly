"""Prototipo 1 (Avance 1): la red del conectoma controla al agente en el entorno 2D, sin entrenamiento."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .env import FlyArena2D
from .model import ConnectomeRNN


@torch.no_grad()
def run_episode(model: ConnectomeRNN, env: FlyArena2D, seed: int = 0, greedy: bool = False,
                record: bool = False) -> dict:
    obs, info = env.reset(seed=seed)
    v = model.init_state()
    gen = torch.Generator().manual_seed(seed)
    frames, total, actions = [], 0.0, [0, 0, 0]
    done = False
    while not done:
        logits, _, v = model.step(torch.as_tensor(obs).unsqueeze(0), v)
        if greedy:
            a = int(logits.argmax(-1))
        else:
            a = int(torch.multinomial(torch.softmax(logits, -1), 1, generator=gen))
        actions[a] += 1
        obs, r, term, trunc, info = env.step(a)
        total += r
        done = term or trunc
        if record and env.t % 2 == 0:
            frames.append(env.render())
    return {"retorno": total, "alimento": info["eaten"], "colisiones": info["collisions"],
            "pasos": info["t"], "acciones": actions, "frames": frames,
            "actividad_media": float(torch.relu(v).mean())}


def evaluate(model: ConnectomeRNN, n_episodes: int = 20, seed: int = 0, **env_kw) -> dict:
    env = FlyArena2D(**env_kw)
    res = [run_episode(model, env, seed=seed + i) for i in range(n_episodes)]
    agg = lambda k: float(np.mean([r[k] for r in res]))
    return {"episodios": n_episodes, "retorno_medio": agg("retorno"), "alimento_medio": agg("alimento"),
            "colisiones_medias": agg("colisiones"),
            "tasa_exito": float(np.mean([r["alimento"] > 0 for r in res]))}


def save_gif(frames, path: str | Path, fps: int = 20) -> None:
    import imageio.v2 as imageio
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(path, frames, duration=1 / fps, loop=0)


def write_summary(summary: dict, folder: str | Path) -> None:
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    (folder / "resumen_avance1.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    lines = ["| Elemento | Valor |", "|---|---|"] + [f"| {k} | {v} |" for k, v in summary.items()]
    (folder / "resumen_avance1.md").write_text("\n".join(lines) + "\n")
