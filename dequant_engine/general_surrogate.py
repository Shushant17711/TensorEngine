"""A gate-matched, bond-dimension-bounded surrogate for *any* circuit shape.

``MPSSurrogate`` only accepts circuits whose entanglement graph is a path, and
``TreeSurrogate`` copies a tree circuit's shape but not its gates. This class has
neither restriction. It runs the original circuit's own gates and, after every
entangling gate, compresses the state back to a matrix product state of bond
dimension chi. That is the same approximation an MPS simulator makes when it swaps
distant qubits together, applies the gate and truncates.

It does this on the full state vector, batched over data points, in plain torch:

* every circuit shape works, including rings and all-to-all entanglers
* data points are evaluated together and gradients come from backprop, so training
  is far faster than parameter-shift through ``default.tensor``
* memory grows as 2**n, so this is for the small circuits people train and publish
  (up to about 14 qubits), not for large-scale simulation

**What it can and cannot show.** A cut through n qubits never needs more than
``2**(n//2)`` (``max_useful_chi``), where the surrogate is exact and "catching up" is
guaranteed. A chi* equal to that ceiling therefore means *no compression was found*.
Only a chi* below it is evidence that the circuit's entanglement was not needed.

Truncation keeps the leading Schmidt vectors and rescales the state to unit norm.
Gradients treat the kept subspace as fixed, which avoids the infinities that
differentiating an SVD gives when Schmidt values coincide (every Bell pair does this).
"""

from __future__ import annotations

from collections.abc import Callable

import pennylane as qml
import torch

from dequant_engine.parser import parse_qnode


def max_useful_chi(n_wires: int) -> int:
    """Bond dimension at which an n-qubit MPS is exact for every state."""
    return 2 ** (n_wires // 2)


class GeneralSurrogate:
    """Bond-dimension-bounded stand-in for ``qfunc``, whatever its entanglement graph.

    ``qfunc(weights, x)`` must return ``qml.expval`` of a single-wire observable or a
    tensor product of Pauli operators. Call the surrogate with ``x`` of shape
    ``(n_features,)`` or ``(batch, n_features)``. ``chi=None`` disables truncation.
    """

    def __init__(self, qfunc: Callable, n_wires: int, chi: int | None, *example_args) -> None:
        self.qfunc = qfunc
        self.n_wires = n_wires
        self.chi = chi
        probe = qml.QNode(qfunc, qml.device("default.qubit", wires=n_wires))
        self.topology = parse_qnode(probe, *example_args)
        self.position = {w: i for i, w in enumerate(self.topology.wire_order)}

    # ---------------------------------------------------------------- simulation

    def _apply(self, state: torch.Tensor, matrix: torch.Tensor, wires: list[int]) -> torch.Tensor:
        """state: (batch, 2, ..., 2) in MPS order. matrix: (2^k, 2^k) or (batch, 2^k, 2^k)."""
        k, batch = len(wires), state.shape[0]
        axes = [self.position[w] + 1 for w in wires]
        moved = torch.movedim(state, axes, list(range(1, k + 1)))
        shape = moved.shape
        out = matrix.to(state.dtype) @ moved.reshape(batch, 2**k, -1)
        return torch.movedim(out.reshape(shape), list(range(1, k + 1)), axes)

    def _truncate(self, state: torch.Tensor, first: int, last: int) -> torch.Tensor:
        """Cap the Schmidt rank at chi on every cut between MPS sites first..last."""
        n, batch = self.n_wires, state.shape[0]
        shape = state.shape
        for cut in range(first + 1, last + 1):
            if min(cut, n - cut) <= 30 and 2 ** min(cut, n - cut) <= self.chi:
                continue  # rank cannot exceed chi here
            m = state.reshape(batch, 2**cut, -1)
            with torch.no_grad():
                if cut <= n - cut:
                    basis = torch.linalg.eigh(m @ m.mH).eigenvectors[..., -self.chi :]
                else:
                    basis = torch.linalg.eigh(m.mH @ m).eigenvectors[..., -self.chi :]
            if cut <= n - cut:
                m = basis @ (basis.mH @ m)
            else:
                m = (m @ basis) @ basis.mH
            state = (m / torch.linalg.vector_norm(m, dim=(1, 2), keepdim=True)).reshape(shape)
        return state

    def state(
        self, weights: torch.Tensor, x: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, object]:
        if x is not None:
            x = torch.as_tensor(x)
            x = x.unsqueeze(0) if x.dim() == 1 else x
        batch = 1 if x is None else x.shape[0]
        # the circuit indexes features as x[i], so hand it one batched column per feature
        with qml.queuing.AnnotatedQueue() as queue:
            result = self.qfunc(weights) if x is None else self.qfunc(weights, x.T)
        tape = qml.tape.QuantumScript.from_queue(queue)
        (tape,), _ = qml.transforms.decompose(
            tape, stopping_condition=lambda op: len(op.wires) <= 2 and op.has_matrix
        )

        state = torch.zeros((batch,) + (2,) * self.n_wires, dtype=torch.complex128)
        state[(slice(None),) + (0,) * self.n_wires] = 1.0
        for op in tape.operations:
            matrix = torch.as_tensor(op.matrix()).to(torch.complex128)
            wires = list(op.wires)
            state = self._apply(state, matrix, wires)
            if len(wires) > 1 and self.chi is not None:
                sites = [self.position[w] for w in wires]
                state = self._truncate(state, min(sites), max(sites))
        return state, result

    def __call__(self, weights: torch.Tensor, x: torch.Tensor | None = None) -> torch.Tensor:
        single = x is None or torch.as_tensor(x).dim() == 1
        state, measurement = self.state(weights, x)
        obs = measurement.obs
        rotated = self._apply(
            state, torch.as_tensor(obs.matrix()).to(torch.complex128), list(obs.wires)
        )
        value = (state.conj() * rotated).flatten(1).sum(1).real
        return value[0] if single else value

    # ---------------------------------------------------------------- training

    def fit(
        self,
        weights_init,
        loss_fn,
        *,
        lr: float = 0.1,
        epochs: int = 50,
        optimizer_cls=torch.optim.Adam,
    ) -> dict:
        """Same contract as ``MPSSurrogate.fit``: the caller owns the loss."""
        weights = weights_init.clone().detach().requires_grad_(True)
        optimizer = optimizer_cls([weights], lr=lr)
        history = []
        for _ in range(epochs):
            optimizer.zero_grad()
            loss = loss_fn(weights)
            loss.backward()
            optimizer.step()
            history.append(float(loss.detach()))
        return {"weights": weights.detach(), "loss_history": history}
