"""The package must import cleanly on a machine without FEMM / pyFEMM."""

import os
import subprocess
import sys

import pytest

from uedgun import femm_interface as fi

SRC = os.path.join(os.path.dirname(os.path.dirname(__file__)), "src")

MODULES = [
    "asis_field", "astra_beamline", "astra_study", "beam_shape",
    "cathode_flat_study", "compare_femm_poisson", "export_astra",
    "extend_field_table", "extract_results", "femm_interface",
    "final_design", "geometry_builder", "machine_figure", "mesh_convergence",
    "parameter_sweep", "particle_tracking", "pasmans_benchmark", "paths",
    "plot_results", "profiles", "run_astra", "solenoid_field", "solve_model",
    "summary_figures", "superfish_export", "ued_beamline",
]


def test_all_modules_import_without_pyfemm(tmp_path):
    code = ("import sys, importlib; sys.modules['femm'] = None\n"
            "import matplotlib; matplotlib.use('Agg')\n"
            f"for m in {MODULES!r}:\n"
            "    importlib.import_module('uedgun.' + m)\n"
            "import uedgun.femm_interface as fi; assert fi.femm is None\n"
            "print('ok')\n")
    env = dict(os.environ, PYTHONPATH=SRC, MPLBACKEND="Agg",
               UEDGUN_ROOT=str(tmp_path))     # some drivers mkdir on import
    r = subprocess.run([sys.executable, "-c", code], env=env,
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip().endswith("ok")


def test_femm_session_fails_clearly_without_pyfemm(monkeypatch):
    monkeypatch.setattr(fi, "femm", None)
    with pytest.raises(RuntimeError, match="pyFEMM is not installed"):
        with fi.FemmSession():
            pass
