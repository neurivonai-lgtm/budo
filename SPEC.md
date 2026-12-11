# Budo — an auditable physics engine

## Thesis

Every physics engine knows a great deal about its own error. Every integrator
has a stability limit. Every contact solver has a residual. Every coupling
between materials has an inconsistency. None of it is in the output. You find
out by watching the simulation explode, and you spend the next hour guessing
which approximation broke.

Budo's position is that **the error is part of the output**. Not a debug log,
not a threshold you can tune — a first-class return value from every step,
declared by the solver, measured against reality, and enforced by a test
suite that fails when the report diverges from what actually happened.

This is not a performance claim. Budo will always be slower than engines
that hide their approximations. It is a *trust* claim: if Budo tells you a
step is trustworthy, a test in this repo verifies that claim on the same
code path you are running. If it tells you a step is not trustworthy, the
reason is specific and readable.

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

The contact projection gradient for the soft-chain solver is a **named gap**.
When `grad_equation(..., has_contact=True)` is requested, the returned
`GradientResult` is marked `equation_partial` and carries a reason. This is the
same honesty discipline as the rest of the engine: don't silently return a
partial answer.

### v0.4 addition: grad(equation) for contact restitution

`grad_equation_contact_restitution(a, b, restitution)` returns the derivative
of post-collision velocities with respect to the restitution coefficient `e`.
The circles are evaluated at the collision state, before the restitution
impulse is applied; the returned value contains velocity derivatives in the
order `[dv_ax/de, dv_ay/de, dv_bx/de, dv_by/de]`.

**Analytic form** (single step, approaching contact, penetration > 0):

    n = (b_pos - a_pos) / ||b_pos - a_pos||   (unit normal, a -> b)
    v_n = (b_vel - a_vel) . n                  (pre-collision, < 0 for approaching)
    d(impulse)/de = -v_n / (1/m_a + 1/m_b)
    dv_a'/de = -(1/m_a) * d(impulse)/de * n
    dv_b'/de = +(1/m_b) * d(impulse)/de * n
    dx_a'/de = dx_b'/de = 0                   (positions don't depend on e in one step)

**Named gaps** (reported, not silently skipped):

- At the contact boundary (`|penetration| < boundary_eps`, default `1e-3 m`),
  the step map is discontinuous. The returned gradient has
  `gradient_object="equation_partial"`, `partial=True`, and a reason giving
  the distance to the boundary.
- Multi-step gradient (chaining through several collisions) is not implemented.
  The gradient is per-step only.
- Gradient of position w.r.t. e is exactly zero in one step (velocity update
  does not feed back into position until the next step). This is stated in
  the result's `note` field rather than silently omitted.

When there is no contact or the bodies are separating, restitution has no
effect on the velocity update and the reported derivative is zero. Restitution
must be in `[0, 1]`, masses must be positive, and `boundary_eps` must be
positive.