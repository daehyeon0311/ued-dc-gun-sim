"""User-supplied electrode profile files."""

import os

import numpy as np
import pytest

from uedgun import profiles
from uedgun import solve_model as sm
from uedgun.femm_interface import check_model


def test_shipped_examples_match_the_generator(tmp_path):
    written = profiles.write_examples(str(tmp_path))
    for p in written:
        shipped = profiles.load_profile(os.path.basename(p))   # profiles/
        fresh = profiles.load_profile(p)
        np.testing.assert_allclose(shipped, fresh, atol=1e-6)


def test_examples_are_valid():
    assert profiles.validate_cathode(
        profiles.load_profile("example_cathode_profile.csv")) == []
    assert profiles.validate_anode(
        profiles.load_profile("example_anode_profile.csv"),
        gap_mm=11.4, aperture_mm=8.0) == []


def test_loader_handles_comments_header_and_semicolons(tmp_path):
    f = tmp_path / "p.csv"
    f.write_text("# a comment\nz_mm,r_mm\n0,0  # trailing\n-0.1;1\n-0.4,2\n")
    a = profiles.load_profile(str(f))
    assert a.shape == (3, 2)
    assert a[2].tolist() == [-0.4, 2.0]


@pytest.mark.parametrize("body, msg", [
    ("0,0\n0,1\n", "at least 3"),
    ("0,0\n0,-1\n0,2\n", "negative radius"),
    ("0,0\n0,1\nabc,2\n", "cannot parse"),
])
def test_loader_rejects_bad_files(tmp_path, body, msg):
    f = tmp_path / "bad.csv"
    f.write_text(body)
    with pytest.raises(ValueError, match=msg):
        profiles.load_profile(str(f))


def test_missing_profile_gives_a_helpful_error():
    with pytest.raises(FileNotFoundError, match="docs/profiles.md"):
        profiles.load_profile("does_not_exist.csv")


def test_cathode_validation_catches_non_monotonic_radius():
    bad = np.array([[0, 0], [-0.1, 2], [-0.2, 1]])
    assert profiles.validate_cathode(bad)


def test_anode_validation_checks_tip_against_gap():
    a = profiles.example_anode()
    assert profiles.validate_anode(a, gap_mm=11.4, aperture_mm=8.0) == []
    assert profiles.validate_anode(a, gap_mm=12.0, aperture_mm=8.0)


def test_model_uses_a_user_supplied_profile(tmp_path):
    # a flatter dome: the model must pick it up through the config key
    p = profiles.save_profile(str(tmp_path / "my_cathode.csv"),
                              profiles.example_cathode(nose_R=40.0))
    m_default, _, _ = sm.build_model("pasmans_cad")
    m_user, _, _ = sm.build_model("pasmans_cad",
                                  overrides={"cad_cathode_profile": p})
    assert check_model(m_user, strict=True) == []

    def z_at(model, r_target):
        best = None
        for e in model.edges:
            if e.name.startswith("cathode"):
                for (r, z) in e.sample(21):
                    if best is None or abs(r - r_target) < abs(best[0] - r_target):
                        best = (r, z)
        return best[1]

    assert z_at(m_user, 5.0) > z_at(m_default, 5.0)     # flatter -> less sag
