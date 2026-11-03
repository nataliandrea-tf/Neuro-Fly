"""Pruebas automatizadas PR1 a PR7 (Tabla 14 del informe), sobre un subgrafo sintético."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from neurofly import synthetic_subgraph, build_graph, degree_preserving, erdos_renyi, ConnectomeRNN, FlyArena2D
from neurofly.prototype import run_episode
from neurofly.validation import validate_model


@pytest.fixture(scope="module")
def setup():
    sg = synthetic_subgraph(n=200, seed=1)
    g = build_graph(sg)
    env = FlyArena2D()
    model = ConnectomeRNN(g, obs_dim=env.observation_space.shape[0], n_actions=3, n_in=16, n_out=8)
    return sg, g, env, model


def test_pr1_pr2_pr4_estructura(setup):
    sg, g, _, model = setup
    checks = validate_model(sg, g, model)
    assert checks["PR1_integridad"] and checks["PR2_fidelidad"] and checks["PR4_signos"]


def test_pr3_topologia_invariante_tras_entrenar(setup):
    sg, g, env, model = setup
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    obs = torch.rand(4, env.observation_space.shape[0])
    for _ in range(5):
        v = model.init_state(4)
        logits, value, v = model.step(obs, v)
        loss = -(logits[:, 0].mean()) + value.pow(2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    assert validate_model(sg, g, model)["PR3_topologia"]
    assert validate_model(sg, g, model)["PR4_signos"]   # los signos no cambian con el entrenamiento


def test_pr5_interfaz_gymnasium():
    from gymnasium.utils.env_checker import check_env
    check_env(FlyArena2D(), skip_render_check=True)


def test_pr6_reproducibilidad(setup):
    _, _, env, model = setup
    a = run_episode(model, env, seed=7)
    b = run_episode(model, env, seed=7)
    assert a["retorno"] == b["retorno"] and a["acciones"] == b["acciones"]


def test_pr7_lineas_base(setup):
    _, g, _, _ = setup
    t2 = degree_preserving(g, seed=0)
    t3 = erdos_renyi(g, seed=0)
    for h in (t2, t3):
        assert h.number_of_nodes() == g.number_of_nodes()
        assert h.number_of_edges() == g.number_of_edges()
    assert dict(t2.in_degree()) == dict(g.in_degree())
    assert dict(t2.out_degree()) == dict(g.out_degree())
    assert set(t2.edges()) != set(g.edges())            # la topología efectivamente cambió
    w = lambda h: sorted(d["weight"] for *_, d in h.edges(data=True))
    assert w(t2) == w(g) and w(t3) == w(g)              # mismos pesos, distinta organización


def test_red_recurrente_responde_a_entradas(setup):
    _, _, env, model = setup
    v = model.init_state()
    l1, _, _ = model.step(torch.zeros(1, 10), v)
    l2, _, _ = model.step(torch.ones(1, 10), v)
    assert not torch.allclose(l1, l2)


def test_signos_por_tipo_celular():
    from neurofly.signs import nt_from_type
    assert nt_from_type("ER4m") == "gaba"
    assert nt_from_type("Delta7") == "glutamate"
    assert nt_from_type("EPG") == "acetylcholine" and nt_from_type("PFL3") == "acetylcholine"
    assert nt_from_type("FB4K") is None and nt_from_type(None) is None
