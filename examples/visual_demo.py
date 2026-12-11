"""Live matplotlib demo of Budo scenes and their per-step audit reports."""
import argparse

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle

from budo.materials import RigidCircle, SoftSpringMass
from budo.solvers.rigid_contact import RigidContactSolver
from budo.solvers.xpbd import XPBDSoftOnRigid


def make_simulation(scene):
    if scene == "soft":
        rigid = RigidCircle(x=0.0, y=0.0, r=0.5)
        soft = SoftSpringMass(
            positions=[0.9, 1.2, 1.5, 1.8],
            velocities=[0.0, 0.0, 0.0, 0.0],
            k=100.0,
            rest=0.2,
            m=0.1,
        )
        return {"rigid": rigid, "soft": soft}, XPBDSoftOnRigid(iterations=10)

    a = RigidCircle(x=-1.0, y=0.0, vx=0.5, vy=0.0, r=0.3, m=1.0)
    b = RigidCircle(x=1.0, y=0.0, vx=-0.5, vy=0.0, r=0.3, m=1.0)
    return {"a": a, "b": b}, RigidContactSolver(iterations=8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=("soft", "circles"), default="soft")
    args = parser.parse_args()

    dt = 0.005
    trustworthy = True
    world, solver = make_simulation(args.scene)

    fig = plt.figure(figsize=(12, 6))
    grid = fig.add_gridspec(1, 2, width_ratios=(3, 2))
    ax = fig.add_subplot(grid[0, 0])
    panel = fig.add_subplot(grid[0, 1])
    ax.set_xlim(-2.0, 2.0)
    ax.set_ylim(-1.25, 1.25)
    ax.set_aspect("equal")
    ax.set_title("Simulation")
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    panel.set_xticks([])
    panel.set_yticks([])
    for spine in panel.spines.values():
        spine.set_visible(False)
    report_text = panel.text(
        0.04,
        0.96,
        "Waiting for first step...",
        transform=panel.transAxes,
        va="top",
        family="monospace",
        fontsize=9,
        color="white",
        wrap=True,
    )

    if args.scene == "soft":
        rigid_artist = Circle((0.0, 0.0), 0.5, facecolor="#4c78a8", alpha=0.65)
        ax.add_patch(rigid_artist)
        chain_line, = ax.plot([], [], color="#f58518", linewidth=1.5)
        masses, = ax.plot([], [], "o", color="#f58518", markersize=8)
        artists = (rigid_artist, chain_line, masses)
    else:
        body_a = Circle((0.0, 0.0), 0.3, facecolor="#4c78a8", alpha=0.8)
        body_b = Circle((0.0, 0.0), 0.3, facecolor="#e45756", alpha=0.8)
        ax.add_patch(body_a)
        ax.add_patch(body_b)
        artists = (body_a, body_b)

    def update_title():
        fig.suptitle(
            f"Budo visual demo | scene={args.scene} | dt={dt:.4f} | trust={trustworthy}"
        )

    def update(_frame):
        nonlocal world, solver, trustworthy
        rep = solver.step(world, dt)
        trustworthy = rep.trustworthy
        panel.set_facecolor("#2ca02c" if rep.trustworthy else "#d62728")
        report_text.set_text(rep.summary())
        update_title()

        if args.scene == "soft":
            positions = world["soft"].positions
            chain_line.set_data(positions, [0.8] * len(positions))
            masses.set_data(positions, [0.8] * len(positions))
        else:
            for artist, body in zip(artists, (world["a"], world["b"])):
                artist.center = (body.x, body.y)
        return (*artists, report_text)

    def on_key(event):
        nonlocal dt, world, solver
        if event.key in ("+", "plus"):
            dt = min(0.5, dt * 2.0)
        elif event.key == "-":
            dt = max(1e-4, dt / 2.0)
        elif event.key == "r":
            world, solver = make_simulation(args.scene)
        elif event.key == "q":
            plt.close(fig)
            return
        update_title()

    fig.canvas.mpl_connect("key_press_event", on_key)
    update_title()
    _animation = FuncAnimation(
        fig, update, interval=30, blit=False, cache_frame_data=False
    )
    plt.show()


if __name__ == "__main__":
    main()
