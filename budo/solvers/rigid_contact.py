"""Rigid circle-circle contact solver with honest StepReports.

This exists to prove the StepReport contract generalizes: a completely
different solver, same audit discipline.

XPBD-style position projection for two circles in 2D. Penetration depth is
resolved iteratively; each step reports what was approximate and by how much.
"""
from __future__ import annotations

import math

from ..core import Approximation, StepReport
from ..materials import RigidCircle


class RigidContactSolver:
    """Two rigid circles, elastic-ish collision via position projection.

    The collision model is deliberately simple so the approximations are
    easy to name honestly:
      - Restitution is applied as a scalar, not derived from material.
      - Penetration is resolved in `iterations` projections, so residual
        penetration is real and reported.
      - Tangential friction is not modeled.
    """

    def __init__(self, iterations: int = 8):
        self.iterations = iterations

    def step(self, world, dt: float) -> StepReport:
        rep = StepReport()
        rep.dt = dt
        a: RigidCircle = world["a"]
        b: RigidCircle = world["b"]

        e_before = a.kinetic_energy() + b.kinetic_energy()

        # --- integrate (symplectic Euler, no external forces) ---
        a.x += a.vx * dt
        a.y += a.vy * dt
        b.x += b.vx * dt
        b.y += b.vy * dt

        rep.add(Approximation(
            name="symplectic_euler_integration",
            where=("rigid", "translation"),
            magnitude=max(abs(a.vx), abs(a.vy), abs(b.vx), abs(b.vy)) * dt * dt,
            valid_when=lambda: dt < 0.05,
            note="first-order symplectic; energy oscillates, does not monotonically drift",
        ))

        # --- collision detection ---
        dx = b.x - a.x
        dy = b.y - a.y
        dist = math.hypot(dx, dy)
        r_sum = a.r + b.r
        penetration = r_sum - dist

        if penetration <= 0.0:
            # No contact. Nothing to resolve; report the (zero) interaction.
            rep.add(Approximation(
                name="no_contact_detection",
                where=("contact", "a", "b"),
                magnitude=0.0,
                valid_when=lambda: True,
                note="circles are not overlapping; contact solver did not run",
            ))
            rep.record_conservation("energy", e_before,
                                    a.kinetic_energy() + b.kinetic_energy())
            return rep

        # --- position projection (XPBD-style) ---
        # Normalize; if dist is ~0 (perfect overlap), pick an arbitrary axis.
        if dist < 1e-9:
            nx, ny = 1.0, 0.0
            dist = 1e-9
        else:
            nx, ny = dx / dist, dy / dist

        total_mass = a.m + b.m
        residual = penetration
        for _ in range(self.iterations):
            # Mass-weighted split: heavier body moves less.
            corr_a = residual * (b.m / total_mass) * 0.5
            corr_b = residual * (a.m / total_mass) * 0.5
            a.x -= nx * corr_a
            a.y -= ny * corr_a
            b.x += nx * corr_b
            b.y += ny * corr_b
            residual *= 0.5  # each iteration halves the remaining overlap

        rep.add(Approximation(
            name="iteration_capped_projection",
            where=("contact", "a", "b"),
            magnitude=max(residual, 0.0),
            valid_when=lambda: self.iterations >= 6,
            note="residual penetration after iterations; raise iterations to reduce",
        ))

        # --- restitution (scalar, not material-derived) ---
        # Project relative velocity onto normal, apply coefficient of restitution.
        rel_vx = b.vx - a.vx
        rel_vy = b.vy - a.vy
        v_n = rel_vx * nx + rel_vy * ny

        RESTITUTION = 0.8
        rep.add(Approximation(
            name="scalar_restitution",
            where=("contact", "a", "b"),
            magnitude=abs(1.0 - RESTITUTION),
            valid_when=lambda: 0.0 <= RESTITUTION <= 1.0,
            note="restitution is a global constant, not per-material",
        ))

        if v_n < 0.0:  # approaching
            impulse = -(1.0 + RESTITUTION) * v_n / (1.0 / a.m + 1.0 / b.m)
            a.vx -= impulse / a.m * nx
            a.vy -= impulse / a.m * ny
            b.vx += impulse / b.m * nx
            b.vy += impulse / b.m * ny

        rep.add(Approximation(
            name="no_tangential_friction",
            where=("contact", "a", "b"),
            magnitude=abs(rel_vx * -ny + rel_vy * nx),  # tangential rel speed
            valid_when=lambda: True,  # always "valid"; the magnitude is the cost
            note="tangential velocity is unchanged by the collision; not physical",
        ))

        # --- conservation report ---
        e_after = a.kinetic_energy() + b.kinetic_energy()
        rep.record_conservation("energy", e_before, e_after)

        # Cumulative drift on the solver instance (same pattern as xpbd.py)
        if not hasattr(self, "_cumulative_drift"):
            self._cumulative_drift = 0.0
        self._cumulative_drift += (e_after - e_before)
        rep.cumulative_energy_drift = self._cumulative_drift

        # Trust check: restitution != 1 legitimately loses energy, so we
        # only flag *gaining* energy above a threshold, or losing more than
        # what restitution alone would account for.
        gained = e_after - e_before
        max_legit_loss = abs(1.0 - RESTITUTION) * max(e_before, 1e-9)
        if gained > 0.05 * max(e_before, 1e-9):
            rep.trustworthy = False
            rep.reasons.append(
                f"energy gain {gained:+.3e} exceeds 5% (position projection added energy)"
            )
        elif -gained > max_legit_loss * 5.0:
            rep.trustworthy = False
            rep.reasons.append(
                f"energy loss {-gained:+.3e} far exceeds restitution-expected loss"
            )

        return rep