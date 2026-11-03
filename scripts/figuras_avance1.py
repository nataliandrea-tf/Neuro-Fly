"""Figuras del informe a partir de los resultados reales: matriz de conectividad ordenada por clase
celular (con signo) y fotograma del prototipo."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from neurofly import Subgraph, build_graph
from neurofly.signs import assign_signs

sg = assign_signs(Subgraph.load("data/cx_hemibrain_v1.2.1"))
g = build_graph(sg)
cls = sg.neurons.set_index("bodyId")["type"].fillna("?").str.extract(r"^([A-Za-z]+\d?)")[0].fillna("?")
order = sorted(g.nodes(), key=lambda n: (cls[n], n))
idx = {n: i for i, n in enumerate(order)}
pre = np.array([idx[u] for u, v in g.edges()]); post = np.array([idx[v] for u, v in g.edges()])
sgn = np.array([g.nodes[u]["sign"] for u, v in g.edges()])
from matplotlib.colors import ListedColormap
n = len(order)
M = np.zeros((n, n), dtype=np.int8)
M[post, pre] = sgn
fig, ax = plt.subplots(figsize=(6.2, 6.2))
ax.imshow(M, cmap=ListedColormap(["#C8641E", "white", "#1D9E75"]), vmin=-1, vmax=1,
          interpolation="nearest", aspect="equal")
ax.set_xlabel("Neurona presináptica (ordenada por clase celular)")
ax.set_ylabel("Neurona postsináptica")
labs = [cls[k] for k in order]; ticks = {}
for i, l in enumerate(labs):
    ticks.setdefault(l, i)
main = [l for l in ticks if labs.count(l) > 60]
ax.set_xticks([ticks[l] for l in main]); ax.set_xticklabels(main, rotation=90, fontsize=7)
ax.set_yticks([ticks[l] for l in main]); ax.set_yticklabels(main, fontsize=7)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color="#1D9E75", label="excitatoria"), Patch(color="#C8641E", label="inhibitoria")],
          fontsize=8, loc="upper right", frameon=True)
fig.savefig("results/matriz_conectividad_signos.png", dpi=300, bbox_inches="tight")

gif = Image.open("results/prototipo_avance1.gif")
frames = []
for k in (10, 60, gif.n_frames - 1):
    gif.seek(min(k, gif.n_frames - 1)); frames.append(gif.convert("RGB").copy())
w, h = frames[0].size
strip = Image.new("RGB", (w * 3 + 20, h), "white")
for i, f in enumerate(frames):
    strip.paste(f, (i * (w + 10), 0))
strip.save("results/prototipo_fotogramas.png")
print("ok", len(main), main)
