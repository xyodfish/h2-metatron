"""External motion-dataset locations shared by training, replay and tests."""

from __future__ import annotations

import os
from pathlib import Path


XEE_MOTION_ROOT = Path(
    os.environ.get("XEE_MOTION_ROOT", "/media/xiayu/xee-motion")
).expanduser().resolve()
DATASET_ROOT = Path(
    os.environ.get(
        "XEE_SUPERMIMIC_DATASET_ROOT",
        XEE_MOTION_ROOT / "motion_datasets/x1_supermimic",
    )
).expanduser().resolve()

MOTION_DIR = DATASET_ROOT / "lafan40/motions"
FINETUNE_FIXED_V6_DIR = DATASET_ROOT / "finetune_full_fixed_v6"
FINETUNE_STAND_TRACK_DIR = DATASET_ROOT / "finetune_full_fixed_v6_stand_track"
MIGRATED_DATASETS = {
    "lafan40",
    "finetune_full_fixed_v6",
    "finetune_full_fixed_v6_stand_track",
}


def resolve_motion_path(path: str | Path) -> Path:
    """Resolve old repository-relative dataset paths against xee-motion."""
    path = Path(path).expanduser()
    if not path.is_absolute() and len(path.parts) >= 2:
        if path.parts[0] == "data" and path.parts[1] in MIGRATED_DATASETS:
            return DATASET_ROOT.joinpath(*path.parts[1:]).resolve()

    return path.resolve()
