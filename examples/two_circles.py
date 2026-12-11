"""Two circles collide. The audit panel tells you when the collision is
trustworthy and why.

Set DT to 0.005 to watch a clean collision. Set it to 0.2 to watch the
solver flag itself as untrustworthy.
"""
import math
import time

from budo.materials import RigidCircle
from budo.solvers.rigid_contact import RigidContactSolver


def render(a, b, width=50, height=5):
    """ASCII 2D canvas. y increases downward for display only."""
    grid = [["."] * width for _ in range(height)]

    def place(body, ch):
        cx = int((body.x + 2.0) / 4.0 * width)
        cy = int((body.y + 1.0) / 2.0 * height)
        cx = max(0, min(width - 1, cx))
        cy = max(0, min(height - 1, cy))
        grid[cy][cx] = ch

    place(a, "a")
    place(b, "b")
    return "\n".join("".join(row) for row in grid)


def main():
    a = RigidCircle(x=-1.0, y=0.0, vx=0.5, vy=0.0, r=0.3, m=1.0)
    b = RigidCircle(x=+1.0, y=0.0, vx=-0.5, vy=0.0, r=0.3, m=1.0)

    world = {"a": a, "b": b}
    solver = RigidContactSolver(iterations=8)
    DT = 0.005  # try 0.2 to see the trust check fire

    print("Budo — rigid contact, audited. Try DT=0.2 to see failure.\n")
    for frame in range(400):
        rep = solver.step(world, DT)
        if frame % 15 == 0:
            print(render(a, b))
            print(rep.summary())
            print()
            time.sleep(0.03)

        # stop once they've separated and moved apart
        if frame > 100 and (b.x - a.x) > 3.0:
            print("-- separated, stopping --")
            break


if __name__ == "__main__":
    main()