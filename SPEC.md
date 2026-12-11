# Budo — an auditable physics engine

Budo is a physics engine whose core primitive is not the body, the solver,
or the gradient — it is the **approximation report**. Every step must
declare what it gave up, where, how much, and when that's valid.

## Design commitments (v0.1)

1. No solver merges unless it returns a `StepReport`.
2. Every `Approximation` carries a measured or estimated `magnitude`
   and a `valid_when` predicate.
3. Conservation quantities (energy, momentum) are reported as
   (before, after, drift) per step — not hidden.
4. Gradient semantics are explicit. v0.1 implements `grad(equation)` only.
   `grad(computation)` and `grad(continuous)` are *named gaps*, not silent
   defaults.

## Non-goals for v0.1

- 3D
- Performance
- More than one solver
- More than two material types (rigid circle, soft spring-mass)

## Why this exists

Existing engines return states. Budo returns states *and* an honest account
of how each state was approximated. If the report is wrong, the engine has
failed — see `tests/test_audit.py`.