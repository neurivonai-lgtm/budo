"""Core primitives. This file is the engine's contract."""
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class Approximation:
    name: str
    where: tuple
    magnitude: float
    valid_when: Callable[[], bool]
    note: str = ""

    def is_valid(self) -> bool:
        return bool(self.valid_when())


@dataclass
class StepReport:
    dt: float | None = None
    approximations: list[Approximation] = field(default_factory=list)
    conservation: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    gradient_object: str | None = None
    trustworthy: bool = True
    reasons: list[str] = field(default_factory=list)

    def add(self, approx: Approximation) -> None:
        self.approximations.append(approx)
        if not approx.is_valid():
            self.trustworthy = False
            self.reasons.append(f"{approx.name} invalid at {approx.where}")

    def record_conservation(self, name: str, before: float, after: float) -> None:
        self.conservation[name] = (before, after, after - before)

    def summary(self) -> str:
        lines = [f"trustworthy={self.trustworthy}"]
        if self.dt is not None:
            lines.append(f"  dt={self.dt:.3e}")
        for a in self.approximations:
            lines.append(
                f"  approx {a.name} @ {a.where}: |err|~{a.magnitude:.3e} valid={a.is_valid()}"
            )
        for k, (b, a, d) in self.conservation.items():
            lines.append(f"  conserve {k}: {b:.6f} -> {a:.6f} (drift {d:+.3e})")
        if self.reasons:
            for r in self.reasons:
                lines.append(f"  reason: {r}")
        return "\n".join(lines)