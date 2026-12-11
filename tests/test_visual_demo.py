"""Smoke test for the visual demo.

Runs headless (Agg backend) so CI doesn't need a display.
The assertion is deliberately minimal: the demo constructs, one step
returns a StepReport, and the trust toggle behaves as documented in README.

Behavioral truth-check (matches README claim): at dt=0.005 the symplectic
step is trusted; at dt=0.08 it is not.
"""
import matplotlib
matplotlib.use("Agg")  # must be set before any pyplot import

import pytest


def test_visual_demo_imports_and_steps():
    from examples.visual_demo import make_simulation

    world, solver = make_simulation("soft")
    rep = solver.step(world, 0.005)
    assert rep is not None
    assert rep.summary()  # non-empty
    assert rep.dt == pytest.approx(0.005)


def test_visual_demo_trust_toggles_with_dt():
    """This test *is* the README claim: increasing dt flips trust.

    If this test fails, the README is lying. That is the point.
    """
    from examples.visual_demo import make_simulation

    for scene in ("soft", "circles"):
        world, solver = make_simulation(scene)
        trusted_rep = solver.step(world, 0.005)
        world2, solver2 = make_simulation(scene)
        untrusted_rep = solver2.step(world2, 0.08)

        assert trusted_rep.trustworthy, (
            f"{scene}: expected trustworthy at dt=0.005, got reasons "
            f"{trusted_rep.reasons}"
        )
        assert not untrusted_rep.trustworthy, (
            f"{scene}: expected UNtrustworthy at dt=0.08 but got trusted. "
            f"The README claims the audit panel turns red when dt increases. "
            f"If this test passes falsely, Budo is lying about its own demo."
        )