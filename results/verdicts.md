# Addendum 2: which predictions held

Predictions are in [PREREGISTRATION.md](../PREREGISTRATION.md); numbers are in [battery.md](battery.md) and [scaling.md](scaling.md).

| # | Prediction | Result |
|---|---|---|
| P1 | Chains need χ ≤ 4 at every size | **Held.** 4 for the variational chain and 2 for the MPS classifier, from 4 to 12 qubits |
| P2 | Trees with their own gates: χ\* ≤ 2 | **Did not hold.** The tree classifier's median is 2 (6 of 10 runs, the rest at 8). The QCNN's is 4, and no run was below 4 |
| P3 | ZZ feature map needs at least half the ceiling at every size | **Held.** It needs the full ceiling at every size tried |
| P4 | Models 5 and 6 on Iris: χ\* ≤ 2 | **Partly.** Model 5: 6 of 10 runs, the rest at the ceiling. Model 6: 8 of 10, but its reference only reaches 0.580 on test data, so catching up with it means little |
| P5 | Model 6b on its own task: at the ceiling in most runs | **Held.** 10 of 10 |
| P6 | Logistic regression matches or beats every quantum reference | **Did not hold.** It does on breast cancer (0.903 against 0.899 and 0.792). On Iris the MPS classifier (0.932) and circuit-centric classifier (0.930) are ahead of it (0.907), though level with an RBF support vector machine (0.930) |
