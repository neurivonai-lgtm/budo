from dataclasses import dataclass

@dataclass
class RigidCircle:
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    r: float = 0.5
    m: float = 1.0

    def kinetic_energy(self) -> float:
        return 0.5 * self.m * (self.vx**2 + self.vy**2)

@dataclass
class SoftSpringMass:
    """Chain of masses connected by springs. 1D-ish for v0.1."""
    positions: list[float]   # x only, y fixed
    velocities: list[float]
    k: float = 100.0
    rest: float = 0.2
    m: float = 0.1

    def energy(self) -> float:
        ke = 0.5 * self.m * sum(v*v for v in self.velocities)
        pe = 0.0
        for i in range(len(self.positions) - 1):
            d = self.positions[i+1] - self.positions[i] - self.rest
            pe += 0.5 * self.k * d * d
        return ke + pe