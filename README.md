# Budo

**An auditable physics engine.** Every simulation step returns not just the
new state, but an honest report of what was approximated, where, how much,
and whether the result can be trusted.

Most physics engines return a state and stay silent about their own error. Budo's core primitive is the **`StepReport`** — the approximation accounting is the product, not an afterthought.

## Status — v0.4 (contact gradient, thesis stated)

- **Thesis** stated explicitly in [SPEC.md](SPEC.md): the error is part of
  the output.
- **Solver 1**: `XPBDSoftOnRigid` — soft spring chain on a rigid circle.
  Symplectic Euler, per-step `StepReport`, cumulative-drift trust check.
- **Solver 2**: `RigidContactSolver` — two rigid circles colliding.
  Position projection, scalar restitution, tangential-friction gap named.
- Both solvers return per-step `StepReport`s with named approximations,
  conservation drift, and trust status.
- **Gradients**:
  - `grad(equation)` for symplectic step (v0.2), verified against finite
    differences.
  - `grad(equation)` for contact restitution (v0.4), verified against finite
    differences. Boundary conditions reported as `equation_partial`.
  - `grad(computation)` and `grad(continuous)` raise named errors pointing
    to SPEC.md.
- **Test suite**: 18 tests pass, including finite-difference and boundary
  condition checks for the contact gradient.
- Next: unified `World.step()` API (v0.5) that both solvers honor, then
  multi-material coupling (v0.6).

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