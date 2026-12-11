# Budo

**An auditable physics engine.** Every simulation step returns not just the new state, but an honest report of what was approximated, where, how much, and whether the result can be trusted.

Most physics engines return a state and stay silent about their own error. Budo's core primitive is the **`StepReport`** — the approximation accounting is the product, not an afterthought.

---

## Status — v0.2 (gradient contract)

- `grad(equation)` implemented for the symplectic step, verified against
  finite differences in `tests/test_gradient.py`. ✅
- `grad(computation)` and `grad(continuous)` raise `GradientSemanticsError`
  pointing to `SPEC.md`. ✅
- Contact projection gradient is a **named gap**: `grad_equation(...)` returns
  `gradient_object="equation_partial"` and `partial=True` when the step
  includes contact, rather than silently dropping the term. ✅
- Next: `grad(equation)` w.r.t. parameters other than `k`, and populating
  `StepReport.gradient_object` from inside `XPBDSoftOnRigid.step`.