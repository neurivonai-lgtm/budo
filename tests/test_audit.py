"""If the report lies, the engine has failed. These tests enforce that."""
from budo.materials import RigidCircle, SoftSpringMass
from budo.solvers.xpbd import XPBDSoftOnRigid

def make_world():
    rigid = RigidCircle(x=0.0, y=0.0, r=0.5)
    soft = SoftSpringMass(positions=[1.2, 1.4, 1.6, 1.8],
                          velocities=[0.0]*4)
    return {"rigid": rigid, "soft": soft}

def test_report_is_returned():
    rep = XPBDSoftOnRigid().step(make_world(), 0.005)
    assert rep is not None
    assert len(rep.approximations) >= 2
    assert "energy" in rep.conservation

def test_energy_drift_reported_matches_measured():
    w = make_world()
    solver = XPBDSoftOnRigid()
    for _ in range(100):
        rep = solver.step(w, 0.005)
    before, after, drift = rep.conservation["energy"]
    assert abs((after - before) - drift) < 1e-12  # report is honest

def test_invalid_approximation_flips_trust():
    w = make_world()
    solver = XPBDSoftOnRigid(iterations=2)  # below valid_when threshold
    rep = solver.step(w, 0.05)              # also dt too large
    assert rep.trustworthy is False
    assert any("invalid" in r or "drift" in r for r in rep.reasons)