"""GeneralSurrogate against PennyLane's own simulators."""

import numpy as np
import pennylane as qml
import pytest
import torch

from dequant_engine.general_surrogate import GeneralSurrogate, max_useful_chi
from targets.model_01_vqc_chain.reimplementation import vqc_circuit
from targets.model_02_qcnn_pooling.reimplementation import qcnn_circuit
from targets.model_03_mps_classifier.reimplementation import mps_classifier_circuit
from targets.model_04_ttn_classifier.reimplementation import ttn_classifier_circuit
from targets.model_05_circuit_centric.reimplementation import circuit_centric_circuit
from targets.model_06_zz_feature_map.reimplementation import zz_feature_map_circuit

MODELS = {
    "vqc_chain": (vqc_circuit, 4, (2, 4)),
    "qcnn": (qcnn_circuit, 8, (15,)),
    "mps_classifier": (mps_classifier_circuit, 4, (3, 6)),
    "ttn_classifier": (ttn_classifier_circuit, 8, (7, 6)),
    "circuit_centric": (circuit_centric_circuit, 4, (2, 4, 3)),
    "zz_feature_map": (zz_feature_map_circuit, 4, (8,)),
}


def _inputs(n, shape, batch=5):
    g = torch.Generator().manual_seed(0)
    w = 2 * torch.pi * torch.rand(shape, generator=g, dtype=torch.float64)
    return w, torch.rand((batch, n), generator=g, dtype=torch.float64)


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("chi", [None, "max"])
def test_exact_when_chi_is_large_enough(name, chi):
    f, n, shape = MODELS[name]
    w, x = _inputs(n, shape)
    s = GeneralSurrogate(f, n, max_useful_chi(n) if chi else None, w, x[0])
    exact = qml.QNode(f, qml.device("default.qubit", wires=n), interface="torch")
    want = torch.stack([exact(w, xi) for xi in x])
    torch.testing.assert_close(s(w, x), want, atol=1e-9, rtol=0)


@pytest.mark.parametrize("name", ["vqc_chain", "mps_classifier"])
@pytest.mark.parametrize("chi", [1, 2])
def test_truncation_matches_default_tensor(name, chi):
    """Same approximation as PennyLane's MPS simulator, once its state is normalised.

    ``default.tensor`` does not rescale the state after truncating, so its raw
    expectation values shrink towards 0 (see upstream_reports/issue_3).
    """
    f, n, shape = MODELS[name]
    w, x = _inputs(n, shape)

    @qml.qnode(
        qml.device("default.tensor", wires=n, method="mps", max_bond_dim=chi),
        diff_method="parameter-shift",
    )
    def mps(w, x):
        return f(w, x), qml.expval(qml.Identity(0))

    raw = [[float(v) for v in mps(w, xi)] for xi in x]
    want = torch.tensor([value / norm for value, norm in raw], dtype=torch.float64)
    torch.testing.assert_close(GeneralSurrogate(f, n, chi, w, x[0])(w, x), want, atol=1e-5, rtol=0)


def test_schmidt_rank_is_capped_on_every_cut():
    f, n, shape = MODELS["zz_feature_map"]
    w, x = _inputs(n, shape)
    state, _ = GeneralSurrogate(f, n, 2, w, x[0]).state(w, x)
    for cut in range(1, n):
        sv = torch.linalg.svdvals(state.reshape(len(x), 2**cut, -1))
        assert (sv[:, 2:] < 1e-9).all()


def test_gradient_matches_backprop_when_exact():
    f, n, shape = MODELS["circuit_centric"]
    w, x = _inputs(n, shape)
    w1, w2 = w.clone().requires_grad_(), w.clone().requires_grad_()
    GeneralSurrogate(f, n, max_useful_chi(n), w, x[0])(w1, x).sum().backward()
    q = qml.QNode(
        f, qml.device("default.qubit", wires=n), interface="torch", diff_method="backprop"
    )
    torch.stack([q(w2, xi) for xi in x]).sum().backward()
    torch.testing.assert_close(w1.grad, w2.grad, atol=1e-8, rtol=0)


def test_wire_order_from_the_parser_is_used():
    """Nested Bell pairs need chi=2 once partners are neighbours, chi=16 in label order."""

    def nested(weights, x=None):
        for a, b in [(0, 7), (1, 6), (2, 5), (3, 4)]:
            qml.RY(weights[a], wires=a)
            qml.CNOT([a, b])
        return qml.expval(qml.PauliZ(0) @ qml.PauliZ(7))

    w = torch.tensor(np.linspace(0.5, 2.5, 8))
    exact = GeneralSurrogate(nested, 8, None, w)(w)
    assert abs(GeneralSurrogate(nested, 8, 2, w)(w) - exact) < 1e-9
