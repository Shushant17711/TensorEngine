# DequantEngine

When someone reports that a quantum classifier works, the natural question is whether it needed to be quantum. DequantEngine takes a trained [PennyLane](https://pennylane.ai) model, builds a classical tensor network with the same structure, and turns up the network's capacity (its bond dimension, χ) until it is as accurate as the original. The point where it catches up is called **χ\***.

A small χ\* means a small classical model does the same job.

## Results

Every circuit is trained 10 times, and so is its classical copy at each χ, with the same data, starting weights and optimiser. Accuracy is on held-out data.

| Circuit | Task | Quantum | Copy at χ = 2 | χ\* | Could it be compressed? |
|---|---|---|---|---|---|
| Variational chain | parity | 1.000 | 1.000 | 2 of 4 | **yes**, 10 of 10 runs |
| [MPS classifier](targets/model_03_mps_classifier/reimplementation.py), Huggins et al. 2019 | Iris | 0.932 | 0.932 | 2 of 4 | **yes**, 10 of 10 |
| [Tree classifier](targets/model_04_ttn_classifier/reimplementation.py), Huggins et al. 2019 | breast cancer | 0.899 | 0.899 | 2 of 16 | **yes**, 10 of 10 |
| [QCNN with pooling](targets/model_02_qcnn_pooling/reimplementation.py) | breast cancer | 0.792 | 0.424 | 4 of 16 | **yes**, 10 of 10 |
| [Circuit-centric classifier](targets/model_05_circuit_centric/reimplementation.py), Schuld et al. 2020 | Iris | 0.930 | 0.943 | 2 of 4 | sometimes, 6 of 10 |
| [ZZ feature map](targets/model_06_zz_feature_map/entangling_readout.py), Havlíček et al. 2019 | its own | 0.911 | 0.624 | 4 of 4 | **no**, 0 of 10 |

"2 of 4" means χ\* is 2 where 4 would represent any state exactly. χ\* is the median over runs. [Full table](results/battery.md), including a second ZZ version that never learned Iris.

- **On ordinary data, the entanglement mostly wasn't needed.** Nor were the qubits: on breast cancer, plain logistic regression scores 0.903, level with the tree classifier and well ahead of the QCNN.
- **The tool can also say no.** On the task its authors designed for it, the ZZ feature map loses its accuracy at any compression, and logistic regression and an RBF support vector machine are close to guessing (0.522 and 0.547).

### Which circuits stay easy as they grow?

![Bond dimension needed against qubits: the ZZ feature map and circuit-centric classifier need the maximum at every size, up to 64 at 12 qubits, while the two chains stay at 4 and 2](results/scaling.svg)

With random weights, the two chain circuits need the same small χ at 4 qubits and at 12. The ZZ feature map and the circuit-centric classifier need the largest possible χ at every size, so the cost of copying them this way doubles with every two qubits. The two circuit families behave differently in training, though: the circuit-centric classifier *can* be complicated, but Iris doesn't make it so. ([Numbers](results/scaling.md))

### Corrections to earlier versions

This README used to say the MPS classifier has χ\* = 1 and the QCNN has χ\* = 2. Both were wrong. The first came from 16 training points and two runs; with 60 points and 10 runs it's 2, which is what I predicted before starting. The second came from a surrogate that copied the circuit's shape but not its gates. With its own gates, the QCNN needs 4.

## Three things found along the way

**Qubit numbering can fake a result.** PennyLane's tensor-network simulator follows the order in which qubits are numbered. An 8-qubit circuit that pairs 0–7, 1–6, 2–5 and 3–4 seems to need χ ≈ 8. Renumber the qubits so that partners sit side by side and it needs 2. DequantEngine works out that order before it measures anything.

**Two bugs in PennyLane's `default.tensor` device**, both of which return wrong output without an error: [#10169](https://github.com/PennyLaneAI/pennylane/issues/10169) (wire order ignored) and [#10170](https://github.com/PennyLaneAI/pennylane/issues/10170) (batched calls return the wrong shape).

**Truncated results from that device aren't normalised.** Cap the bond dimension and even the expectation value of the identity falls below 1, as low as 0.11 on one circuit here, so every output shrinks. It isn't reported upstream yet.

Scripts that reproduce all three are in [`upstream_reports/`](upstream_reports).

## Check your own circuit

```python
import pennylane as qml
import torch
from dequant_engine import GeneralSurrogate


def circuit(weights, x):
    for q in range(4):
        qml.RY(torch.pi * x[q], wires=q)
    qml.StronglyEntanglingLayers(weights, wires=range(4))
    return qml.expval(qml.PauliZ(0))


weights, x = torch.rand(2, 4, 3), torch.rand(100, 4)  # 100 data points at once
for chi in (1, 2, 4):
    copy = GeneralSurrogate(circuit, 4, chi, weights, x[0])
    print(chi, copy(weights, x).shape)  # train it with copy.fit(...)
```

It runs your circuit's own gates and compresses the state after each entangling one, so it works for any circuit shape. It holds the full state, so it's meant for circuits up to about 14 qubits.

## Run it

You need Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Shushant17711/TensorEngine.git && cd TensorEngine
uv sync --group dev
uv run pytest
scripts/reproduce.sh     # every number on this page
```

## How to read this

This isn't an argument that quantum models are fake. Tensor-network simulation of shallow circuits is well known, and `default.tensor` already does it. What's added here is the matching, the sweep and the reporting, so that the comparison can be made the same way for every model.

Predictions were written down in [PREREGISTRATION.md](PREREGISTRATION.md) before each round of runs, and [results/verdicts.md](results/verdicts.md) says which held: three of the six for this round did. The variational chain and the QCNN were used to build the tool, so they don't count as independent tests.

The trained circuits have 4 or 8 qubits, where any of them can be simulated exactly. "Can't be compressed" therefore means this method found no shortcut at that size. It isn't evidence of a quantum advantage. Two planned studies aren't done: predicting χ\* from a circuit's structure, and comparing training cost and memory. Known problems are in [LIMITATIONS.md](LIMITATIONS.md), the `NOTES_WEEK*.md` files are the lab notebook, and [PROJECT_BRIEF.md](PROJECT_BRIEF.md) is the original plan.

Closest related work: Shin, Teo and Jeong, *Dequantizing quantum machine learning models using tensor networks*, Phys. Rev. Research 6, 023218 (2024).

[MIT](LICENSE)
