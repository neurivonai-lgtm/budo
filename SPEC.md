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
## Gradient semantics (v0.2)

There are three mathematically distinct objects people mean when they say
"the gradient of a physics simulation":

1. `grad(computation)` — the derivative of the finite sequence of floating-point
   operations the engine actually executed. This is what reverse-mode autodiff
   through the solver returns. It is exact for the code, but the code
   approximates physics, so this gradient approximates the physics gradient.

2. `grad(equation)` — the derivative of the *converged* discrete equation the
   solver is trying to satisfy, not the iteration path used to reach it.
   For symplectic Euler, this is the derivative of the update map evaluated
   at the fixed point of the step, treating the step as a single algebraic
   operation. This is the useful gradient for parameter estimation and
   inverse problems.

3. `grad(continuous)` — the derivative of the continuous-time dynamics that
   the discrete solver approximates. This is what you want for transfer to
   the real world. It is the hardest to compute and is generally not what
   reverse-mode autodiff returns.

Most differentiable physics engines return (1) and call it "the gradient."
Budo's position: the API must force the user to state which one they want,
and the engine must report which one it actually computed.

### What v0.2 implements

- `grad(equation)` for the symplectic Euler step only.
- `grad(computation)` and `grad(continuous)` raise `NotImplementedError`
  with a message explaining what would be required.

The contact projection gradient is a **named gap**. When `grad(equation)`
is requested for a step that includes contact, the `StepReport.gradient_object`
is set to `"equation_partial"` and `trustworthy` is `False`, with the reason
"contact gradient not implemented." This is the same honesty discipline as
the rest of the engine: don't silently return a partial answer.