"""Immutable robot-contract selection for SuperMimic processes."""

from __future__ import annotations

import os


EMBODIMENT = os.environ.get("XEE_SUPERMIMIC_EMBODIMENT", "x1")
if EMBODIMENT == "h2":
  from .robot_h2 import *  # noqa: F403
elif EMBODIMENT == "x1":
  from .robot import *  # noqa: F403
else:
  raise ValueError(f"Unknown SuperMimic embodiment: {EMBODIMENT}")
