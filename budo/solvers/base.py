from abc import ABC, abstractmethod
from ..core import StepReport

class Solver(ABC):
    """Every solver MUST return a StepReport. That is the contract."""
    @abstractmethod
    def step(self, world, dt: float) -> StepReport: ...