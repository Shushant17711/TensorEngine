"""Measure chi* for every model with one gate-matched surrogate (PREREGISTRATION.md, addendum 2).

Writes results/battery.json and results/battery.md. Takes a few minutes on a laptop CPU.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from dequant_engine.general_surrogate import GeneralSurrogate, max_useful_chi
from targets.data.breast_cancer_loader import load_breast_cancer_8
from targets.data.iris_loader import load_iris_binary, train_test_split
from targets.model_01_vqc_chain.reimplementation import make_parity_dataset, vqc_circuit
from targets.model_02_qcnn_pooling.reimplementation import qcnn_circuit
from targets.model_03_mps_classifier.reimplementation import mps_classifier_circuit
from targets.model_04_ttn_classifier.reimplementation import ttn_classifier_circuit
from targets.model_05_circuit_centric.reimplementation import circuit_centric_circuit
from targets.model_06_zz_feature_map.entangling_readout import weight_shape as shape_6b
from targets.model_06_zz_feature_map.entangling_readout import zz_entangling_circuit
from targets.model_06_zz_feature_map.reimplementation import zz_feature_map_circuit

TOLERANCE = 0.01  # unchanged from the original protocol: one-sided, on training accuracy


def parity(seed):
    x, y = make_parity_dataset(16, 4)
    return x, y, x, y  # all 16 bit strings; there is nothing left to hold out


def iris(seed):
    return train_test_split(*load_iris_binary(1, 2), test_frac=0.4, seed=seed)


def breast_cancer(seed):
    x, y = load_breast_cancer_8()
    xtr, ytr, xte, yte = train_test_split(x, y, test_frac=0.4, seed=seed)
    return xtr[:120], ytr[:120], xte, yte


def zz_task(seed, n=4, per_split=80, gap=0.3):
    """The paper's construction: label by a random circuit of the same family, drop unclear points."""
    g = torch.Generator().manual_seed(10_000 + seed)
    teacher = 2 * torch.pi * torch.rand(shape_6b(n), generator=g, dtype=torch.float64)
    f = GeneralSurrogate(
        zz_entangling_circuit, n, None, teacher, torch.zeros(n, dtype=torch.float64)
    )
    x = 2 * torch.pi * torch.rand((6000, n), generator=g, dtype=torch.float64)
    with torch.no_grad():
        out = f(teacher, x)
    half = per_split  # balanced classes: per_split points of each, split in two
    pos, neg = x[out > gap][:half], x[out < -gap][:half]
    if min(len(pos), len(neg)) < half:
        raise RuntimeError(f"seed {seed}: only {len(pos)}/{len(neg)} points clear the gap")
    k = half // 2
    xtr, xte = torch.cat([pos[:k], neg[:k]]), torch.cat([pos[k:], neg[k:]])
    ytr = np.r_[np.ones(k), -np.ones(k)]
    return xtr.numpy(), ytr, xte.numpy(), ytr.copy()


BATTERY = {
    # name: (circuit, qubits, weight shape, data, dataset label, lr, epochs)
    "1 variational chain": (vqc_circuit, 4, (2, 4), parity, "parity", 0.2, 100),
    "2 QCNN": (qcnn_circuit, 8, (15,), breast_cancer, "breast cancer", 0.2, 60),
    "3 MPS classifier": (mps_classifier_circuit, 4, (3, 6), iris, "Iris", 0.2, 50),
    "4 tree classifier": (
        ttn_classifier_circuit,
        8,
        (7, 6),
        breast_cancer,
        "breast cancer",
        0.2,
        60,
    ),
    "5 circuit-centric": (circuit_centric_circuit, 4, (2, 4, 3), iris, "Iris", 0.2, 60),
    "6 ZZ feature map": (zz_feature_map_circuit, 4, (8,), iris, "Iris", 0.2, 60),
    "6b ZZ map, entangling readout": (
        zz_entangling_circuit,
        4,
        shape_6b(4),
        zz_task,
        "the paper's own",
        0.1,
        200,
    ),
}


def accuracy(pred, y) -> float:
    return float((torch.sign(pred) == torch.sign(y)).double().mean())


def run_seed(circuit, n, shape, data, lr, epochs, seed) -> dict:
    xtr, ytr, xte, yte = (torch.as_tensor(np.asarray(a), dtype=torch.float64) for a in data(seed))
    init = (
        2
        * torch.pi
        * torch.rand(shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    )
    row = {"seed": seed, "chi": {}}
    chis = [2**i for i in range(n // 2 + 1)]
    assert chis[-1] == max_useful_chi(n)
    for chi in [None, *chis]:
        model = GeneralSurrogate(circuit, n, chi, init, xtr[0])
        fit = model.fit(
            init, lambda w, m=model: torch.mean((m(w, xtr) - ytr) ** 2), lr=lr, epochs=epochs
        )
        with torch.no_grad():
            score = {
                "train": accuracy(model(fit["weights"], xtr), ytr),
                "test": accuracy(model(fit["weights"], xte), yte),
            }
        if chi is None:
            row["reference"] = score
        else:
            row["chi"][chi] = score
    row["chi_star"] = next(
        c for c in chis if row["chi"][c]["train"] >= row["reference"]["train"] - TOLERANCE - 1e-9
    )
    for name, clf in (("logistic", LogisticRegression(max_iter=5000)), ("rbf_svm", SVC())):
        clf.fit(xtr, ytr)
        row[name] = {"train": float(clf.score(xtr, ytr)), "test": float(clf.score(xte, yte))}
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--only", help="run only the models whose name contains this")
    ap.add_argument("--out", type=Path, default=ROOT / "results/battery.json")
    a = ap.parse_args()
    results = {}
    for name, (circuit, n, shape, data, label, lr, epochs) in BATTERY.items():
        if a.only and a.only not in name:
            continue
        rows = [run_seed(circuit, n, shape, data, lr, epochs, s) for s in range(a.seeds)]
        results[name] = {"qubits": n, "ceiling": max_useful_chi(n), "data": label, "seeds": rows}
        print(name, "chi* per seed:", [r["chi_star"] for r in rows], flush=True)
    a.out.write_text(json.dumps(results, indent=1))
    a.out.with_suffix(".md").write_text(table(results))
    print(table(results))


def table(results: dict) -> str:
    lines = [
        "# One surrogate, every model",
        "",
        (
            "Generated by `scripts/run_battery.py` from `battery.json`. Test accuracy, mean over seeds. "
            "χ\\* follows the preregistered rule (training accuracy within 0.01 of the reference). "
            "At the ceiling the surrogate is exact, so a χ\\* there means no compression was found."
        ),
        "",
        (
            "| Model | Data | Quantum reference | χ=1 | χ=2 | Logistic regression | RBF SVM "
            "| χ\\* median | χ\\* per run | runs below ceiling | ceiling |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, r in results.items():
        rows, ceiling = r["seeds"], r["ceiling"]
        stars = sorted(x["chi_star"] for x in rows)
        columns = [
            [x["reference"]["test"] for x in rows],
            [x["chi"][1]["test"] for x in rows],
            [x["chi"][2]["test"] for x in rows],
            [x["logistic"]["test"] for x in rows],
            [x["rbf_svm"]["test"] for x in rows],
        ]
        cells = [name, r["data"], *(f"{statistics.mean(c):.3f}" for c in columns)]
        cells += [f"{statistics.median(stars):g}", " ".join(map(str, stars))]
        cells += [f"{sum(s < ceiling for s in stars)}/{len(stars)}", str(ceiling)]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
