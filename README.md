# NeuroFly

**Sistema de inteligencia artificial basado en el conectoma real de *Drosophila melanogaster* para el aprendizaje de comportamiento adaptativo mediante aprendizaje por refuerzo.**

Trabajo de Titulación, Ingeniería en Informática, Universidad Tecnológica Metropolitana (UTEM).
Autores: Natalia Torres Flores y Benjamín Lara Soto. Profesor guía: Víctor Escobar Jeria.

## Idea

En lugar de diseñar la arquitectura de la red neuronal, se toma la de un cerebro real: un subgrafo del
conectoma de la mosca de la fruta (datos públicos de [neuPrint](https://neuprint.janelia.org)). La
conectividad, la dirección, el signo y el número de sinapsis de cada conexión quedan **fijos**; solo se
entrenan parámetros funcionales (ganancias, constantes de tiempo y umbrales) mediante aprendizaje por
refuerzo, para que un agente aprenda a buscar alimento y evitar obstáculos.

```
neuPrint ──► subgrafo (neuprint-python) ──► grafo dirigido (NetworkX) ──► red con topología fija (PyTorch)
                                                                              │ política
                                    algoritmo RL (PPO/DQN) ◄── entorno 2D (Gymnasium) ◄─┘
```

## Estado (Avance 1, 8 de noviembre de 2026)

| Componente | Archivo | Estado |
|---|---|---|
| Extracción del subgrafo (complejo central, hemibrain v1.2.1) | `src/neurofly/connectome.py` | listo |
| Grafo, estadísticas y líneas base aleatorizadas (T2 y T3) | `src/neurofly/graph.py` | listo |
| Red restringida por conectoma | `src/neurofly/model.py` | listo |
| Validación estructural (PR1 a PR4) | `src/neurofly/validation.py` | listo |
| Entorno 2D con sensores de distancia y olor | `src/neurofly/env.py` | prototipo |
| Prototipo sin entrenar + GIF + resumen | `scripts/run_avance1.py` | listo |
| Entrenamiento PPO/DQN y evaluación | — | sprints 4 y 5 |

## Uso rápido

**En Google Colab (recomendado):** abrir `notebooks/NeuroFly_Avance1.ipynb`.

**Local:**

```bash
pip install -r requirements.txt
python -m pytest -q tests                      # pruebas PR1 a PR7
python scripts/run_avance1.py --synthetic      # prueba sin conexión, con un grafo sintético
NEUPRINT_TOKEN=tu_token python scripts/run_avance1.py   # datos reales del conectoma
```

El token se obtiene en neuprint.janelia.org → *Account* → *Auth Token*. **Nunca lo subas al repositorio.**

Los resultados quedan en `results/`: `prototipo_avance1.gif` y `resumen_avance1.md`, este último con los
valores de la Tabla 16 del informe.

## Modelo

Modelo de tasa discretizado con Euler:

    v ← v + (Δt / τ) · (−v + W·ReLU(v) + B·u + b)
    W_ij = M_ij · σ_j · N_ij · g_ij

- `M`: máscara de conectividad del conectoma (fija).
- `σ`: signo según el neurotransmisor de la neurona presináptica (fijo). Acetilcolina es excitatoria; GABA y glutamato son inhibitorios.
- `N`: número de sinapsis (fijo).
- `g`, `τ` y `b`: parámetros entrenables.

Las entradas sensoriales llegan a neuronas anillo (ER) y la acción se lee desde neuronas PFL, que son
salidas premotoras de giro del complejo central. Si esos tipos no están, se usan las neuronas de mayor
grado.

## Estructura

```
src/neurofly/   código del paquete
scripts/        ejecución de punta a punta
tests/          pruebas automatizadas (pytest)
notebooks/      cuadernos de Google Colab
data/           datos descargados (no se versionan)
results/        GIF, figuras y resúmenes
```

## Referencias principales

- Lappalainen, J. K. et al. (2024). Connectome-constrained networks predict neural activity across the fly visual system. *Nature, 634*, 1132-1140.
- Scheffer, L. K. et al. (2020). A connectome and analysis of the adult Drosophila central brain. *eLife, 9*, e57443.
- Hulse, B. K. et al. (2021). A connectome of the Drosophila central complex... *eLife, 10*, e66039.
- Clements, J. et al. (2020). neuPrint: Analysis tools for EM connectomics. *bioRxiv*.
