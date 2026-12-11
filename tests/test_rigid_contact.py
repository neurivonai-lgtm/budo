"""Honesty tests for the rigid contact solver. Same discipline as
test_audit.py: the report must match reality, not just be non-empty.
"""
import math

from budo.materials import RigidCircle
from budo.solvers.rigid_contact import RigidContactSolver


def make_world():
    a = RigidCircle(x=-1.0, y=0.0, vx=0.5, vy=0.0, r=0.3, m=1.0)
    b = RigidCircle(x=+1.0, y=0.0, vx=-0.5, vy=0.0, r=0.3, m=1.0)
    return {"a": a, "b": b}


def test_report_has_contact_approximations_when_colliding():
    world = make_world()
    solver = RigidContactSolver()
    # step until they touch
    rep = None
    for _ in range(500):
        rep = solver.step(world, 0.005)
        names = {ap.name for ap in rep.approximations}
        if "iteration_capped_projection" in names:
            break
    assert rep is not None
    names = {ap.name for ap in rep.approximations}
    assert "iteration_capped_projection" in names
    assert "scalar_restitution" in names
    assert "no_tangential_friction" in names


def test_no_contact_reports_no_contact():
    world = {
        "a": RigidCircle(x=-1.0, y=0.0, vx=0.0, vy=0.0, r=0.1, m=1.0),
        "b": RigidCircle(x=+1.0, y=0.0, vx=0.0, vy=0.0, r=0.1, m=1.0),
    }
    solver = RigidContactSolver()
    rep = solver.step(world, 0.005)
    names = {ap.name for ap in rep.approximations}
    assert "no_contact_detection" in names
    assert "iteration_capped_projection" not in names


def test_energy_does_not_explode_after_collision():
    """After contact, energy should not grow past 5% of before-contact energy."""
    world = make_world()
    solver = RigidContactSolver()
    energies = []
    for _ in range(400):
        rep = solver.step(world, 0.005)
        if "iteration_capped_projection" in {ap.name for ap in rep.approximations}:
            energies.append(rep.conservation["energy"])
    assert energies, "expected at least one contact step"
    for before, after, drift in energies:
        assert after <= before * 1.05, f"energy grew by >5%: {before}->{after}"


def test_residual_penetration_decreases_with_iterations():
    """More iterations => smaller residual penetration, per the report."""
    world_lo = make_world()
    world_hi = make_world()

    def residual_after_collision(world, iterations):
        solver = RigidContactSolver(iterations=iterations)
        for _ in range(500):
            rep = solver.step(world, 0.005)
            for ap in rep.approximations:
                if ap.name == "iteration_capped_projection":
                    return ap.magnitude
        return None

    lo = residual_after_collision(world_lo, iterations=2)
    hi = residual_after_collision(world_hi, iterations=12)
    assert lo is not None and hi is not None
    assert hi < lo, f"more iterations should reduce residual: lo={lo}, hi={hi}"