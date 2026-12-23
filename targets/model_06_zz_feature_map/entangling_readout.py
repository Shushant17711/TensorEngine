"""Model 6b: the ZZ feature map followed by a trainable *entangling* circuit and a parity readout.

``reimplementation.py`` ends in single-qubit rotations and measures one qubit, so only that
qubit's two angles can change the output. The paper's variational classifier has entangling
layers after the feature map and reads out the parity of all qubits (Havlicek et al. 2019).
This version follows that, with RY and RZ on every qubit and a ring of CZ gates per layer.
"""

from __future__ import annotations

import pennylane as qml

from targets.model_06_zz_feature_map.reimplementation import _feature_map_block

N_LAYERS = 2


def weight_shape(n_wires: int = 4, n_layers: int = N_LAYERS) -> tuple[int, int, int]:
    return (n_layers + 1, n_wires, 2)


def zz_entangling_circuit(weights, x=None):
    n = weights.shape[1]
    if x is not None:
        _feature_map_block(x)
        _feature_map_block(x)
    for layer in range(weights.shape[0]):
        for w in range(n):
            qml.RY(weights[layer, w, 0], wires=w)
            qml.RZ(weights[layer, w, 1], wires=w)
        if layer < weights.shape[0] - 1:
            for w in range(n):
                qml.CZ(wires=[w, (w + 1) % n])
    return qml.expval(qml.prod(*[qml.PauliZ(w) for w in range(n)]))
