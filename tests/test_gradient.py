"""Tests for gradient semantics.

The critical test is test_grad_equation_matches_finite_difference:
if the reported gradient does not match a finite-difference approximation,
the engine has failed — same honesty discipline as test_audit.py.
"""
import pytest

from budo.materials import RigidCircle, SoftSpringMass
from budo.solvers.gradient import (
    GradientSemanticsError,
    grad_computation,
    grad_continuous,
    grad_equation,
    grad_equation_contact_restitution,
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


def make_contact_pair(penetration=0.1, separating=False):
    a = RigidCircle(
        x=-(1.0 - penetration) / 2.0,
        y=0.0,
        vx=-0.3 if separating else 0.6,
        vy=0.2,
        r=0.5,
        m=2.0,
    )
    b = RigidCircle(
        x=(1.0 - penetration) / 2.0,
        y=0.0,
        vx=0.4 if separating else -0.5,
        vy=-0.1,
        r=0.5,
        m=3.0,
    )
    return a, b


def _post_collision_velocities(a, b, restitution):
    """Independent restitution map at fixed, overlapping circle positions."""
    dx, dy = b.x - a.x, b.y - a.y
    distance = (dx * dx + dy * dy) ** 0.5
    if a.r + b.r <= distance:
        return [a.vx, a.vy, b.vx, b.vy]
    nx, ny = (dx / distance, dy / distance) if distance >= 1e-9 else (1.0, 0.0)
    vn = (b.vx - a.vx) * nx + (b.vy - a.vy) * ny
    if vn >= 0.0:
        return [a.vx, a.vy, b.vx, b.vy]
    impulse = -(1.0 + restitution) * vn / (1.0 / a.m + 1.0 / b.m)
    return [
        a.vx - impulse * nx / a.m,
        a.vy - impulse * ny / a.m,
        b.vx + impulse * nx / b.m,
        b.vy + impulse * ny / b.m,
    ]


def test_contact_restitution_gradient_matches_finite_difference():
    a, b = make_contact_pair(penetration=0.1)
    restitution = 0.6
    result = grad_equation_contact_restitution(a, b, restitution)
    eps = 1e-6
    plus = _post_collision_velocities(a, b, restitution + eps)
    minus = _post_collision_velocities(a, b, restitution - eps)
    finite_difference = [(p - m) / (2.0 * eps) for p, m in zip(plus, minus)]

    assert a.r + b.r - abs(b.x - a.x) > 0.0
    relative_normal_velocity_numerator = (
        (b.vx - a.vx) * (b.x - a.x)
        + (b.vy - a.vy) * (b.y - a.y)
    )
    assert relative_normal_velocity_numerator < 0.0
    assert not result.partial
    assert result.gradient_object == "equation"
    assert "position derivatives are zero" in result.note
    assert any(abs(value) > 0.0 for value in finite_difference)
    for analytic, numeric in zip(result.value, finite_difference):
        assert analytic == pytest.approx(numeric, abs=1e-9)


def test_contact_restitution_gradient_reports_boundary_as_partial():
    a, b = make_contact_pair(penetration=5e-4)
    result = grad_equation_contact_restitution(a, b, 0.6)

    assert result.partial
    assert result.gradient_object == "equation_partial"
    assert any("distance=0.0005 m" in reason for reason in result.reasons)


def test_contact_restitution_gradient_is_zero_without_contact():
    a, b = make_contact_pair(penetration=-0.1)
    result = grad_equation_contact_restitution(a, b, 0.6)

    assert result.value == [0.0, 0.0, 0.0, 0.0]
    assert not result.partial
    assert result.gradient_object == "equation"
    assert "no contact" in result.note


def test_contact_restitution_gradient_is_zero_while_separating():
    a, b = make_contact_pair(penetration=0.1, separating=True)
    result = grad_equation_contact_restitution(a, b, 0.6)

    assert result.value == [0.0, 0.0, 0.0, 0.0]
    assert not result.partial
    assert "separating" in result.note