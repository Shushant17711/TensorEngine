# DequantEngine

When someone reports that a quantum classifier works, the natural question is whether it needed to be quantum. DequantEngine takes a trained [PennyLane](https://pennylane.ai) model, builds a classical tensor network with the same structure, and turns up the network's capacity (its bond dimension, χ) until it is as accurate as the original. The point where it catches up is called **χ\***.

A small χ\* means a small classical model does the same job.

## Results

| Model | Circuit shape | Does a classical model catch up? | χ\* |
|---|---|---|---|
| [Variational chain](targets/model_01_vqc_chain/sweep_results.md) (pilot) | chain | yes, 3 of 3 seeds | 2 |
| [QCNN with pooling](targets/model_02_qcnn_pooling/sweep_results.md) (pilot) | tree | yes, 3 of 3 seeds | 2 † |
| [MPS classifier](targets/model_03_mps_classifier/sweep_results.md), Huggins et al. 2019 | chain | yes, 2 of 2 seeds | 1 |
| [Tree classifier](targets/model_04_ttn_classifier/sweep_results.md), Huggins et al. 2019 | tree | yes, 3 of 3 seeds | 2 † |
| [Circuit-centric classifier](targets/model_05_circuit_centric/sweep_results.md), Schuld et al. 2020 | tangled | can't tell yet | – |
| [ZZ feature map](targets/model_06_zz_feature_map/sweep_results.md), Havlíček et al. 2019 | tangled | can't tell yet | – |

† The tree surrogate copies the circuit's shape but not its individual gates, so this is a weaker claim than the chain results: some small tree-shaped classical model matches the accuracy. Models 2 and 4 have identical tables for that reason.

The MPS classifier is the surprise. I predicted χ\* ≈ 2 and got 1, which means no entanglement at all. That says as much about the benchmark (two classes of Iris) as about the circuit: the task is too easy to need it.

The last two circuits entangle their qubits in loops that neither surrogate can represent. They're reported as "not applicable" rather than as a quantum win.

## Two things found along the way

**Qubit numbering can fake a result.** PennyLane's tensor-network simulator follows the order in which qubits are numbered. An 8-qubit circuit that pairs 0–7, 1–6, 2–5 and 3–4 seems to need χ ≈ 8. Renumber the qubits so that partners sit side by side and it needs 2. DequantEngine works out that order before it measures anything:

```python
import pennylane as qml
from dequant_engine import parse_qnode

dev = qml.device("default.qubit", wires=8)

@qml.qnode(dev)
def circuit():
    for a, b in [(0, 7), (1, 6), (2, 5), (3, 4)]:
        qml.Hadamard(a)
        qml.CNOT([a, b])
    return qml.expval(qml.PauliZ(0))

print(parse_qnode(circuit).summary())
# CircuitTopology: 8 wires, 8 gates, 0 trainable params, 4 entangling pairs,
# path-decomposable after reordering to [7, 0, 1, 6, 2, 5, 3, 4]
```

**Two bugs in PennyLane's `default.tensor` device**, both of which return wrong output without an error: [#10169](https://github.com/PennyLaneAI/pennylane/issues/10169) (wire order ignored) and [#10170](https://github.com/PennyLaneAI/pennylane/issues/10170) (batched calls return the wrong shape). Scripts that reproduce them are in [`upstream_reports/`](upstream_reports).

## Run it

You need Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Shushant17711/TensorEngine.git && cd TensorEngine
uv sync --group dev
uv run pytest
scripts/reproduce.sh     # every number in the table, about 20–25 minutes on a CPU
```

## How to read this

This isn't an argument that quantum models are fake. Tensor-network simulation of shallow circuits is well known, and `default.tensor` already does it. What's added here is the matching, the sweep and the reporting, so that the comparison can be made the same way for every model.

Predictions for models 3 to 6 were written down in [PREREGISTRATION.md](PREREGISTRATION.md) before any training. Models 1 and 2 were used to build the tool, so they don't count as independent tests. The models are small, with few seeds, and two planned studies aren't done: predicting χ\* from a circuit's structure, and comparing training cost and memory. Known problems are in [LIMITATIONS.md](LIMITATIONS.md), the `NOTES_WEEK*.md` files are the lab notebook, and [PROJECT_BRIEF.md](PROJECT_BRIEF.md) is the original plan.

Closest related work: Shin, Teo and Jeong, *Dequantizing quantum machine learning models using tensor networks*, Phys. Rev. Research 6, 023218 (2024).

[MIT](LICENSE)
