"""Budo demo: a soft spring chain resting on a rigid circle.
Every step prints the audit panel — that panel is the point."""
import time
from budo.materials import RigidCircle, SoftSpringMass
from budo.solvers.xpbd import XPBDSoftOnRigid

def render(soft, rigid, width=40):
    row = ["."] * width
    for p in soft.positions:
        i = int((p + 2.0) / 4.0 * width)
        i = max(0, min(width - 1, i))
        row[i] = "o"
    ri = int((rigid.x + 2.0) / 4.0 * width)
    ri = max(0, min(width - 1, ri))
    row[ri] = "O"
    return "".join(row)

def main():
    rigid = RigidCircle(x=0.0, y=0.0, r=0.5)
    soft = SoftSpringMass(positions=[1.2, 1.4, 1.6, 1.8],
                          velocities=[0.0, 0.0, 0.0, 0.0])
    world = {"rigid": rigid, "soft": soft}
    solver = XPBDSoftOnRigid(iterations=10)
    dt = 0.005

    print("Budo — auditable physics. Toggle iterations to see drift change.\n")
    for frame in range(600):
        rep = solver.step(world, dt)
        if frame % 20 == 0:
            print(render(soft, rigid))
            print(rep.summary())
            print()
            time.sleep(0.02)

if __name__ == "__main__":
    main()