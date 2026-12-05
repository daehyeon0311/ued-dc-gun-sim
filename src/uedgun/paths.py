"""
paths.py
========
Every directory the project reads from or writes to, defined in one place.

The project root is, in order of preference,

1. the ``UEDGUN_ROOT`` environment variable, if set;
2. the repository checkout that contains this package (``src/uedgun`` ->
   two levels up), recognised by its ``config/`` folder;
3. the current working directory.

External programs are located through environment variables so that nothing
machine-specific is hard-coded:

``UEDGUN_ASTRA_BIN``   folder holding ``Astra.exe`` and ``generator.exe``
                       (default: ``<root>/astra/bin``)
``SFDIR``              Poisson Superfish installation folder -- the same
                       variable the LANL programs themselves use (default:
                       the installer's standard ``LANL`` folder on the
                       system drive)
``UEDGUN_FEMM_EXE``    FEMM executable, only used by ``run_all.ps1`` checks
"""

from __future__ import annotations

import os

_HERE = os.path.dirname(os.path.abspath(__file__))


def _default_root() -> str:
    env = os.environ.get("UEDGUN_ROOT")
    if env:
        return os.path.abspath(env)
    repo = os.path.dirname(os.path.dirname(_HERE))
    if os.path.isdir(os.path.join(repo, "config")):
        return repo
    return os.getcwd()


ROOT = _default_root()
CONFIG_DIR = os.path.join(ROOT, "config")
PROFILE_DIR = os.path.join(ROOT, "profiles")
RESULTS_DIR = os.path.join(ROOT, "results")
FEMM_DIR = os.path.join(ROOT, "femm_models")
SUPERFISH_DIR = os.path.join(ROOT, "superfish")
ASTRA_DIR = os.path.join(ROOT, "astra")
REPORTS_DIR = os.path.join(ROOT, "reports")

ASTRA_BIN = os.environ.get("UEDGUN_ASTRA_BIN", os.path.join(ASTRA_DIR, "bin"))
SUPERFISH_EXE_DIR = os.environ.get(
    "SFDIR",
    os.path.join(os.environ.get("SystemDrive", "C:") + os.sep, "LANL"),
).rstrip("/\\")


def ensure(path: str) -> str:
    """Create ``path`` if needed and return it."""
    os.makedirs(path, exist_ok=True)
    return path
