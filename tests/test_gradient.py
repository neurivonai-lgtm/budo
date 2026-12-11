"""Tests for gradient semantics.

The critical test is test_grad_equation_matches_finite_difference:
if the reported gradient does not match a finite-difference approximation,
the engine has failed — same honesty discipline as test_audit.py.
"""
import pytest

from budo.materials import SoftSpringMass
from budo.solvers.gradient import (
    GradientSemanticsError,
    grad_computation,
    grad_continuous,
    grad_equation,
)


def make_soft(k=100.0):
    return SoftSpringMass(
        positions=[0.9, 1.2, 1.5, 1.8],
        velocities=[0.0, 0.0, 0.0, 0.0],
        k=k,
        rest=0.2,
        m=0.1,
    )


def _apply_step(soft, dt):
    """One symplectic Euler step, as in XPBDSoftOnRigid.step (no contact)."""
    n = len(soft.positions)
    forces = [0.0] * n
    for i in range(n - 1):
        d = soft.positions[i + 1] - soft.positions[i] - soft.rest
        f = soft.k * d
        forces[i] += f
        forces[i + 1] -= f
    for i in range(n):
        soft.velocities[i] += dt * forces[i] / soft.m
        soft.positions[i] += dt * soft.velocities[i]


def test_grad_equation_matches_finite_difference():
    """The reported dx/dk must match a central finite difference."""
    soft = make_soft(k=100.0)
    dt = 0.005

    result = grad_equation(soft, dt, has_contact=False)

    # Finite difference: perturb k by +/- eps and measure change in x'.
    eps = 1e-4

    def x_prime_after_step(k_value):
        s = make_soft(k=k_value)
        _apply_step(s, dt)
        return list(s.positions)

    x_plus = x_prime_after_step(100.0 + eps)
    x_minus = x_prime_after_step(100.0 - eps)
    fd = [(xp - xm) / (2 * eps) for xp, xm in zip(x_plus, x_minus)]

    for analytic, numeric in zip(result.value, fd):
        assert abs(analytic - numeric) < 1e-6, (
            f"grad(equation) mismatch: analytic={analytic}, fd={numeric}"
        )


def test_grad_equation_is_marked_equation():
    soft = make_soft()
    result = grad_equation(soft, 0.005, has_contact=False)
    assert result.gradient_object == "equation"
    assert result.partial is False
    assert result.reasons == []


def test_grad_equation_with_contact_is_partial():
    soft = make_soft()
    result = grad_equation(soft, 0.005, has_contact=True)
    assert result.gradient_object == "equation_partial"
    assert result.partial is True
    assert any("contact" in r for r in result.reasons)


def test_grad_computation_raises_named_error():
    with pytest.raises(GradientSemanticsError, match="grad\\(computation\\)"):
        grad_computation()


def test_grad_continuous_raises_named_error():
    with pytest.raises(GradientSemanticsError, match="grad\\(continuous\\)"):
        grad_continuous()