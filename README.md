# Budo

**An auditable physics engine.** Every simulation step returns not just the new state, but an honest report of what was approximated, where, how much, and whether the result can be trusted.

Most physics engines return a state and stay silent about their own error. Budo's core primitive is the **`StepReport`** — the approximation accounting is the product, not an afterthought.

## Status — v0.3 (two solvers, one contract)

- **Solver 1**: `XPBDSoftOnRigid` — soft spring chain on a rigid circle.
  Symplectic Euler, per-step `StepReport`, cumulative-drift trust check.
- **Solver 2**: `RigidContactSolver` — two rigid circles colliding.
  Position projection, scalar restitution, tangential-friction gap named.
  Same `StepReport` contract, same honesty discipline.
- `grad(equation)` for the symplectic step, verified against finite
  differences. ✅
- `grad(computation)` and `grad(continuous)` raise `GradientSemanticsError`
  pointing to `SPEC.md`. ✅
- **What this proves**: the audit contract isn't a one-off. A different
  solver, a different physics domain, the same report structure.
- Next: matplotlib demo showing both scenes with a shared audit panel,
  then `grad(equation)` for the contact solver.