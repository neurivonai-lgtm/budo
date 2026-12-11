"""XPBD for a soft spring-mass chain resting on a rigid circle.
Approximations are reported, not hidden."""
from ..core import StepReport, Approximation
from ..materials import RigidCircle, SoftSpringMass

class XPBDSoftOnRigid:
    def __init__(self, iterations: int = 10):
        self.iterations = iterations

    def step(self, world, dt: float) -> StepReport:
        rep = StepReport()
        rep.dt = dt
        soft: SoftSpringMass = world["soft"]
        rigid: RigidCircle = world["rigid"]

        e_before = soft.energy() + rigid.kinetic_energy()

        # --- forces ---
        n = len(soft.positions)
        forces = [0.0] * n
        for i in range(n - 1):
            d = soft.positions[i+1] - soft.positions[i] - soft.rest
            f = soft.k * d
            forces[i] += f
            forces[i+1] -= f

        # --- symplectic Euler: update velocity THEN position using new velocity ---
        for i in range(n):
            soft.velocities[i] += dt * forces[i] / soft.m
            soft.positions[i] += dt * soft.velocities[i]

        rep.add(Approximation(
            name="symplectic_euler_integration",
            where=("soft", "chain"),
            magnitude=dt * max((abs(f) for f in forces), default=0.0) / soft.m * dt,
            valid_when=lambda: dt < 0.05,
            note="first-order symplectic; energy oscillates, does not monotonically drift",
        ))

        # --- XPBD-style position projection against rigid circle ---
        for _ in range(self.iterations):
            for i in range(n):
                dx = soft.positions[i] - rigid.x
                pen = rigid.r - abs(dx)
                if pen > 0:
                    soft.positions[i] += (1 if dx >= 0 else -1) * pen * 0.5
        rep.add(Approximation(
            name="iteration_capped_projection",
            where=("contact", "soft_chain", "rigid"),
            magnitude=1.0 / self.iterations,
            valid_when=lambda: self.iterations >= 8,
            note="stiffness approximate; raise iterations to reduce",
        ))

        # --- conservation report with per-second drift rate ---
        e_after = soft.energy() + rigid.kinetic_energy()
        rep.record_conservation("energy", e_before, e_after)
        drift_rate = abs(e_after - e_before) / (dt * max(abs(e_before), 1e-9))
        if drift_rate > 1.0:
            rep.trustworthy = False
            rep.reasons.append(
                f"energy drift rate {drift_rate:.2f}/s exceeds 1.0/s"
            )

        return rep