**Status: draft, not filed.** Reproduced on PennyLane 0.45.1 and quimb 1.15.0, 2026-12-22.

## Title
`default.tensor` (method="mps") returns unnormalised expectation values once `max_bond_dim` truncates

## Summary

When `max_bond_dim` discards Schmidt values, the state is not rescaled, and `qml.expval` returns
⟨ψ|O|ψ⟩ without dividing by ⟨ψ|ψ⟩. The expectation value of the identity drops below 1, and every
other expectation value shrinks towards 0 by the same factor. There is no warning.

For anyone sweeping `max_bond_dim`, this mixes two effects: the state getting less accurate, and
the output getting smaller. A model trained on such outputs sees both.

## Reproduction

`uv run python upstream_reports/issue_3_truncated_state_not_normalised.py`

```
max_bond_dim=8:  <I> = 1.0000   <Z> = -0.6739   <Z>/<I> = -0.6739
max_bond_dim=2:  <I> = 1.0000   <Z> = -0.6739   <Z>/<I> = -0.6739
max_bond_dim=1:  <I> = 0.7321   <Z> = -0.5556   <Z>/<I> = -0.7588
```

On the circuits in this repo ⟨I⟩ went as low as 0.11 (the 4-qubit ZZ feature map at bond dimension 1).

## Possible fixes

Rescale after truncation, divide by the norm in `expval`, or say in the `max_bond_dim`
documentation that results are not normalised.
