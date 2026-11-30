"""Replay the six common motion identities using the retained native AnyBody controllers."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .asset_audit import DEFAULT_CONTRACT, resolve_asset_root
from .p6_validate import CLIPS, HORIZON, save


def compare(output):
    asset_root = resolve_asset_root(None)
    root = asset_root / "experiments/h2_anybody_v1"
    sys.path.insert(0, str(root))
    from render_stage2_full5_case_suite import Case, DEFAULT_SOURCE, _extract_case
    from render_stage2_cartesian_tracking import collect

    checkpoints = json.loads(DEFAULT_CONTRACT.read_text())["baselines"]
    stage2 = asset_root / checkpoints["anybody_stage2_160k"]["path"]
    stage3 = asset_root / checkpoints["anybody_stage3_12k"]["path"]
    with np.load(DEFAULT_SOURCE) as data:
        names = data["clip_names"].astype(str).tolist()
        for case, suffix in CLIPS["train"].items():
            (index,) = [i for i, name in enumerate(names) if name.endswith(suffix)]
            folder = output / "anybody"
            motion = folder / "motions" / f"{case}.npz"
            if not all(
                motion.with_name(motion.stem + end).is_file()
                for end in (
                    ".npz",
                    ".foot_pos_b.npz",
                    ".hand_pos_b.npz",
                    ".site_quat_b.npz",
                )
            ):
                _extract_case(
                    DEFAULT_SOURCE,
                    data,
                    Case(index, case, case, suffix, HORIZON),
                    folder,
                )
            for actor, residual in [
                ("stage2_student", None),
                ("stage3_latent", stage3),
            ]:
                dest = folder / f"{case}_{actor}.json"
                if dest.exists():
                    continue
                args = argparse.Namespace(
                    run_dir=stage2.parent,
                    checkpoint=stage2,
                    stage3_checkpoint=residual,
                    motion=motion,
                    mode="full",
                    controller=actor,
                    steps=HORIZON,
                    seed=43,
                    deterministic_validation=True,
                )
                r = collect(args)
                err = np.linalg.norm(
                    r["target_keypoints"] - r["actual_keypoints"], axis=-1
                )
                # Use the same five observable endpoints for this secondary comparison.
                failures = np.where(
                    (err.max(-1) > 0.25) & (np.arange(len(err)) >= 4)
                    | r["abnormal_terminated"]
                )[0]
                n = int(failures[0]) + 1 if len(failures) else len(err)
                save(
                    dest,
                    dict(
                        actor=actor,
                        clip=suffix,
                        steps=n,
                        completed=not len(failures),
                        seconds=n / 50,
                        error_cm=(100 * err[:n].mean(0)).tolist(),
                        note="native AnyBody env, five-endpoint 25 cm cutoff or abnormal termination",
                    ),
                )
                print(dest, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    compare(p.parse_args().output)
