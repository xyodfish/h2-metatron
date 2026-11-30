import os

if os.environ.get("XEE_SUPERMIMIC_STANDALONE") != "1":
  from mjlab.utils.lab_api.tasks.importer import import_packages

  _BLACKLIST_PKGS = ["utils", ".mdp"]

  import_packages(__name__, _BLACKLIST_PKGS)

  # ``config`` is a namespace package and is skipped by the generic importer.
  # Keep H2 tasks available to both train.py and the studio without side imports.
  from .gmt.config import h2 as _h2  # noqa: E402,F401
  from .gmt.config import x1 as _x1  # noqa: E402,F401
