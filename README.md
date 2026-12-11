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

## Quickstart

Install Budo and run one of the existing demos:

```bash
pip install -e .
python -m examples.soft_on_rigid
```

### Visual demo

```bash
pip install -e ".[viz]"
python -m examples.visual_demo --scene soft
python -m examples.visual_demo --scene circles
```

Use `+` and `-` to change the timestep, `r` to reset the scene, and `q` to
quit. The audit panel turns red when a step is not trustworthy.