"""How the bond dimension a circuit needs grows with its width (PREREGISTRATION.md, addendum 2).

For random weights and inputs, find the smallest chi whose truncated state has mean fidelity
>= 0.99 with the exact state. No training and no data, so this is a property of the circuit
family alone. Writes results/scaling.json, results/scaling.md and results/scaling.svg.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pennylane as qml
import torch

from dequant_engine.general_surrogate import GeneralSurrogate, max_useful_chi
from targets.model_03_mps_classifier.reimplementation import two_qubit_block

THRESHOLD = 0.99


def chain(n):
    def f(w, x):
        for q in range(n):
            qml.RX(np.pi * x[q], wires=q)
        for layer in range(2):
            for q in range(n):
                qml.RY(w[layer, q], wires=q)
            for q in range(n - 1):
                qml.CNOT([q, q + 1])
        return qml.expval(qml.PauliZ(n - 1))

    return f, (2, n)


def mps_classifier(n):
    def f(w, x):
        for q in range(n):
            qml.RY(np.pi * x[q], wires=q)
        for i in range(n - 1):
            two_qubit_block(w[i], [i, i + 1])
        return qml.expval(qml.PauliZ(n - 1))

    return f, (n - 1, 6)


def tree(n):
    def f(w, x):
        for q in range(n):
            qml.RY(np.pi * x[q], wires=q)
        active, i = list(range(n)), 0
        while len(active) > 1:
            for a, b in zip(active[::2], active[1::2], strict=True):
                two_qubit_block(w[i], [a, b])
                i += 1
            active = active[1::2]
        return qml.expval(qml.PauliZ(active[0]))

    return f, (n - 1, 6)


def qcnn(n):
    def f(w, x):
        for q in range(n):
            qml.RY(np.pi / 2 * x[q], wires=q)
            qml.RY(w[q], wires=q)
        active, i = list(range(n)), n
        while len(active) > 1:
            for a, b in zip(active[::2], active[1::2], strict=True):
                qml.CRZ(w[i], [a, b])
                i += 1
            active = active[1::2]
        return qml.expval(qml.PauliZ(active[0]))

    return f, (2 * n - 1,)


def circuit_centric(n):
    def f(w, x):
        for q in range(n):
            qml.RY(np.pi * x[q], wires=q)
        qml.StronglyEntanglingLayers(w, wires=range(n))
        return qml.expval(qml.PauliZ(0))

    return f, (2, n, 3)


def zz_map(n):
    def f(w, x):
        for _ in range(2):
            for q in range(n):
                qml.Hadamard(q)
            for q in range(n):
                qml.RZ(2 * x[q], wires=q)
            for i, j in itertools.combinations(range(n), 2):
                qml.IsingZZ(2 * (np.pi - x[i]) * (np.pi - x[j]), wires=[i, j])
        for q in range(n):
            qml.RY(w[q], wires=q)
        return qml.expval(qml.PauliZ(0))

    return f, (n,)


FAMILIES = {
    "variational chain": (chain, (4, 6, 8, 10, 12), 1.0),
    "MPS classifier": (mps_classifier, (4, 6, 8, 10, 12), 1.0),
    "QCNN": (qcnn, (4, 8), 1.0),
    "tree classifier": (tree, (4, 8), 1.0),
    "circuit-centric": (circuit_centric, (4, 6, 8, 10, 12), 1.0),
    "ZZ feature map": (zz_map, (4, 6, 8, 10, 12), 2 * np.pi),  # the paper samples x from (0, 2 pi]
}


def needed_chi(builder, n, x_max, draws, points, seed=0) -> dict:
    f, shape = builder(n)
    g = torch.Generator().manual_seed(seed)
    fid: dict[int, list[float]] = {}
    chis = [2**i for i in range(n // 2 + 1)]
    for _ in range(draws):
        w = 2 * torch.pi * torch.rand(shape, generator=g, dtype=torch.float64)
        x = x_max * torch.rand((points, n), generator=g, dtype=torch.float64)
        exact, _ = GeneralSurrogate(f, n, None, w, x[0]).state(w, x)
        for chi in chis:
            approx, _ = GeneralSurrogate(f, n, chi, w, x[0]).state(w, x)
            overlap = (exact.conj() * approx).flatten(1).sum(1).abs() ** 2
            fid.setdefault(chi, []).extend(overlap.tolist())
    mean = {c: float(np.mean(v)) for c, v in fid.items()}
    return {
        "n": n,
        "ceiling": max_useful_chi(n),
        "needed_chi": next(c for c in chis if mean[c] >= THRESHOLD),
        "mean_fidelity": mean,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--draws", type=int, default=10, help="random weight vectors per point")
    ap.add_argument("--points", type=int, default=4, help="random inputs per weight vector")
    a = ap.parse_args()
    out = {}
    with torch.no_grad():
        for name, (builder, sizes, x_max) in FAMILIES.items():
            out[name] = [needed_chi(builder, n, x_max, a.draws, a.points) for n in sizes]
            print(name, [(r["n"], r["needed_chi"], r["ceiling"]) for r in out[name]], flush=True)
    (ROOT / "results/scaling.json").write_text(json.dumps(out, indent=1))
    sizes = (4, 6, 8, 10, 12)
    lines = [
        "# Bond dimension needed as circuits get wider",
        "",
        (
            f"Smallest χ with mean fidelity ≥ {THRESHOLD}, over {a.draws} random weight vectors and {a.points} inputs each. "
            "Generated by `scripts/run_scaling.py`."
        ),
        "",
        "| Circuit family | " + " | ".join(f"n = {n}" for n in sizes) + " |",
        "|---|" + "---|" * len(sizes),
        "| *exact for any state* | " + " | ".join(f"*{max_useful_chi(n)}*" for n in sizes) + " |",
    ]
    for name, rows in out.items():
        by_n = {r["n"]: r["needed_chi"] for r in rows}
        lines.append(f"| {name} | " + " | ".join(str(by_n.get(n, "–")) for n in sizes) + " |")
    (ROOT / "results/scaling.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
