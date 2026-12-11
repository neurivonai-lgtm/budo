"""Gradient semantics for Budo.

Implements grad(equation) reverse-mode through the symplectic Euler step.
The other two gradient objects are named gaps, not silent defaults.

See SPEC.md "Gradient semantics" for what each mode means and why the
distinction matters.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..materials import SoftSpringMass


class GradientSemanticsError(NotImplementedError):
    """Raised when a gradient mode is requested that v0.2 does not implement."""


@dataclass
class GradientResult:
    """The output of a gradient computation.

    `gradient_object` is the name of the mathematical object whose derivative
    was computed. It is NOT always "the gradient" — it is a specific one of
    the three semantics defined in SPEC.md.

    `partial` is True when some part of the step (e.g. contact projection)
    was excluded because its gradient is not implemented. In that case the
    result must not be treated as a complete gradient.
    """
    value: list[float]
    gradient_object: str          # "computation" | "equation" | "continuous" | "equation_partial"
    partial: bool
    reasons: list[str]

    def __post_init__(self):
        if not self.partial and self.gradient_object.endswith("_partial"):
            raise ValueError("gradient_object names a partial result but partial=False")
        if self.partial and not self.reasons:
            raise ValueError("partial gradient must carry at least one reason")


def grad_equation_symplectic(
    soft: SoftSpringMass,
    dt: float,
    *,
    has_contact: bool,
) -> GradientResult:
    """grad(equation) of the symplectic Euler step w.r.t. spring stiffness k.

    The step is, per mass i:
        v_i' = v_i + dt * F_i(x) / m
        x_i' = x_i + dt * v_i'

    This is an algebraic map from (x, v) to (x', v'). `grad(equation)` is the
    derivative of that map with respect to the parameter k, treating the
    map as a single operation (not the iterative path used to evaluate it).

    For a chain of n masses with spring forces F_i = k * (x_{i+1} - x_i - rest)
    (and the mirrored force on mass i+1), the derivative of x_i' w.r.t. k is:

        dx_i'/dk = dt * (dv_i/dk + (dt/m) * dF_i/dk)

    where dv_i/dk = (dt/m) * dF_i/dk (from the velocity update), and
    dF_i/dk is the spring stretch for the spring(s) touching mass i.
    """
    n = len(soft.positions)
    if n < 2:
        raise ValueError("need at least 2 masses to have a spring force")

    # Stretches: d_i = x_{i+1} - x_i - rest, for i in [0, n-2]
    stretches = [
        soft.positions[i + 1] - soft.positions[i] - soft.rest
        for i in range(n - 1)
    ]

    # dF_i/dk for each mass. F_i = k * (d_i - d_{i-1}) with boundary terms.
    # dF_i/dk = d_i - d_{i-1}  (with d_{-1} = d_{n-1} = 0)
    dF_dk = [0.0] * n
    for i in range(n):
        left = stretches[i - 1] if i - 1 >= 0 else 0.0
        right = stretches[i] if i < n - 1 else 0.0
        dF_dk[i] = right - left

    # dv_i/dk = (dt / m) * dF_i/dk
    dv_dk = [(dt / soft.m) * dF_dk[i] for i in range(n)]

    # dx_i'/dk = dt * dv_i'/dk, where v_i' = v_i + dt * F_i / m
    # so dv_i'/dk = dv_i/dk (initial) + (dt/m) * dF_i/dk
    # but for grad(equation) we differentiate the *updated* velocity map:
    #   v_i' = v_i + dt * F_i(x) / m
    #   x_i' = x_i + dt * v_i'
    # d(x_i')/dk = dt * d(v_i')/dk = dt * (dt/m) * dF_i/dk
    dx_dk = [dt * dv_dk[i] for i in range(n)]

    reasons: list[str] = []
    partial = False
    gradient_object = "equation"

    if has_contact:
        # The position projection is a nonlinear clamp. Its gradient is
        # not implemented in v0.2. Do not silently drop it.
        partial = True
        gradient_object = "equation_partial"
        reasons.append(
            "contact projection gradient not implemented in v0.2; "
            "result excludes the projection term"
        )

    return GradientResult(
        value=dx_dk,
        gradient_object=gradient_object,
        partial=partial,
        reasons=reasons,
    )


def grad_equation(
    soft: SoftSpringMass,
    dt: float,
    *,
    has_contact: bool = False,
) -> GradientResult:
    """Public entry point for grad(equation). Currently dispatches to
    the symplectic implementation. If a future solver needs its own
    grad(equation), dispatch on solver type here."""
    return grad_equation_symplectic(soft, dt, has_contact=has_contact)


def grad_computation(*_args, **_kwargs):
    raise GradientSemanticsError(
        "grad(computation) is not implemented in v0.2. "
        "It would require reverse-mode autodiff through the exact sequence of "
        "floating-point operations the solver executed, which is not the same "
        "object as grad(equation). See SPEC.md."
    )


def grad_continuous(*_args, **_kwargs):
    raise GradientSemanticsError(
        "grad(continuous) is not implemented in v0.2, and is unlikely to be "
        "implemented without a separate adjoint solver. It is the derivative "
        "of the continuous-time dynamics, not of the discrete step. See SPEC.md."
    )