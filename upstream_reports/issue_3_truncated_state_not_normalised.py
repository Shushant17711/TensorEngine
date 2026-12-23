"""default.tensor: expectation values from a truncated MPS are not normalised.

Run: uv run python upstream_reports/issue_3_truncated_state_not_normalised.py
"""

import pennylane as qml

N = 6


def truncated_chain(chi):
    dev = qml.device("default.tensor", wires=N, method="mps", max_bond_dim=chi)

    @qml.qnode(dev)
    def circuit():
        for i in range(N - 1):
            qml.RY(0.9, wires=i)
            qml.RY(0.7, wires=i + 1)
            qml.CNOT([i, i + 1])
        return qml.expval(qml.Identity(0)), qml.expval(qml.PauliZ(N - 1))

    return [float(v) for v in circuit()]


if __name__ == "__main__":
    print("PennyLane", qml.version())
    for chi in (8, 2, 1):
        identity, z = truncated_chain(chi)
        print(
            f"max_bond_dim={chi}:  <I> = {identity:.4f}   <Z> = {z:+.4f}   <Z>/<I> = {z / identity:+.4f}"
        )
