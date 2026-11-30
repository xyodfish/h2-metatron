"""Audit external H2 assets before implementation or training."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONTRACT = REPOSITORY_ROOT / "config" / "contract.json"
DEFAULT_ASSET_ROOT = REPOSITORY_ROOT / "runtime_deps"


def resolve_asset_root(explicit: Path | None = None) -> Path:
    candidate = explicit
    if candidate is None:
        configured = os.environ.get("H2_METATRON_ASSET_ROOT")
        candidate = Path(configured) if configured else DEFAULT_ASSET_ROOT

    resolved = candidate.expanduser().resolve()
    if not (resolved / "rl_training" / "mjlab").is_dir():
        raise FileNotFoundError(
            f"invalid H2 runtime asset root: {resolved}; pass --asset-root or "
            "set H2_METATRON_ASSET_ROOT"
        )

    return resolved


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def require(actual: Any, expected: Any, label: str) -> None:
    if actual != expected:
        raise ValueError(f"{label}: expected {expected!r}, got {actual!r}")


def check_file(asset_root: Path, spec: dict[str, Any], key: str = "path") -> dict[str, Any]:
    path = (asset_root / spec[key]).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)

    digest_key = "sha256" if key == "path" else key.replace("path", "sha256")
    digest = sha256(path)
    require(digest, spec[digest_key], f"sha256({path})")
    return {"path": str(path), "sha256": digest, "size_bytes": path.stat().st_size}


def audit_teacher(
    asset_root: Path, contract: dict[str, Any]
) -> tuple[dict[str, Any], tuple[str, ...]]:
    spec = contract["teacher"]
    evidence = check_file(asset_root, spec)
    checkpoint = torch.load(evidence["path"], map_location="cpu", weights_only=False)
    require(checkpoint.get("iteration"), spec["iteration"], "teacher iteration")
    args = checkpoint.get("args", {})
    require(args.get("embodiment"), spec["embodiment"], "teacher embodiment")
    require(args.get("hist"), spec["history_frames"], "teacher history")
    require(args.get("goal_frames"), spec["reference_frames"], "teacher goals")

    robot = checkpoint.get("robot", {})
    joints = tuple(robot.get("joint_names", ()))
    require(len(joints), spec["internal_action_dim"], "teacher joint count")
    require(robot.get("control_dt"), 1.0 / spec["control_hz"], "teacher control_dt")

    action = checkpoint.get("action_contract", {})
    action_spec = contract["action_contract"]
    require(action.get("version"), action_spec["version"], "teacher action version")
    require(tuple(action.get("joint_names", ())), joints, "teacher action joint order")
    require(action.get("sha256"), action_spec["sha256"], "teacher action hash")

    state = checkpoint.get("pi", {})
    expected_shapes = {
        "enc.0.weight": (2048, 770),
        "enc.8.weight": (32, 256),
        "dec.0.weight": (2048, 1082),
        "dec.8.weight": (31, 256),
        "obs_norm.mean": (105,),
        "goal_norm.mean": (770,),
    }
    for name, shape in expected_shapes.items():
        if name not in state:
            raise ValueError(f"teacher policy tensor missing: {name}")

        require(tuple(state[name].shape), shape, f"teacher tensor {name}")

    evidence.update(
        iteration=int(checkpoint["iteration"]),
        joint_count=len(joints),
        control_dt=float(robot["control_dt"]),
        policy_tensor_count=len(state),
    )
    return evidence, joints


def audit_motion(
    asset_root: Path, contract: dict[str, Any], teacher_joints: tuple[str, ...]
) -> dict[str, Any]:
    spec = contract["motion_data"]
    evidence = check_file(asset_root, spec)
    evidence["families"] = check_file(asset_root, spec, "families_path")
    with np.load(evidence["path"], allow_pickle=False) as motion:
        required = {
            "clip_names",
            "foot_contacts",
            "fps",
            "joint_names",
            "lengths",
            "q",
            "root_pos",
            "root_quat",
        }
        missing = sorted(required.difference(motion.files))
        if missing:
            raise ValueError(f"motion pack is missing {missing}")

        lengths = np.asarray(motion["lengths"], dtype=np.int64)
        joints = tuple(str(value) for value in motion["joint_names"].tolist())
        require(joints, teacher_joints, "motion/teacher joint order")
        require(len(lengths), spec["clip_count"], "motion clip count")
        require(int(lengths.sum()), spec["valid_frames"], "motion valid frames")
        require(float(motion["fps"]), float(spec["fps"]), "motion fps")
        require(tuple(motion["q"].shape[-1:]), (len(joints),), "motion q joints")
        require(
            tuple(motion["foot_contacts"].shape),
            (*motion["q"].shape[:2], 2),
            "motion foot contacts",
        )

    evidence.update(
        clip_count=len(lengths),
        valid_frames=int(lengths.sum()),
        fps=float(spec["fps"]),
        joint_count=len(joints),
    )
    return evidence


def audit_h2_code(
    asset_root: Path, contract: dict[str, Any], teacher_joints: tuple[str, ...]
) -> dict[str, Any]:
    selected = os.environ.get("XEE_SUPERMIMIC_EMBODIMENT")
    if selected not in (None, "h2"):
        raise ValueError(
            "asset audit requires XEE_SUPERMIMIC_EMBODIMENT=h2, "
            f"but the process selected {selected!r}"
        )

    os.environ["XEE_SUPERMIMIC_EMBODIMENT"] = "h2"
    os.environ["XEE_SUPERMIMIC_STANDALONE"] = "1"
    mjlab_root = asset_root / "rl_training" / "mjlab"
    sys.path.insert(0, str(mjlab_root))
    try:
        from src.tasks.supermimic.robot_contract import (
            EMBODIMENT,
            JOINT_NAMES,
            TRACKED_BODIES,
        )
    finally:
        sys.path.pop(0)

    recipe = contract["metatron_recipe"]
    require(EMBODIMENT, "h2", "runtime embodiment")
    require(tuple(JOINT_NAMES), teacher_joints, "runtime/teacher joint order")
    missing_bodies = sorted(set(recipe["conditionable_bodies"]).difference(TRACKED_BODIES))
    if missing_bodies:
        raise ValueError(f"conditionable bodies are absent from H2 FK: {missing_bodies}")

    require(recipe["sensor_joint_count"], len(JOINT_NAMES), "sensor joint count")
    require(recipe["reduced_sensor_dim"], 2 * len(JOINT_NAMES) + 6, "reduced sensor dim")
    require(recipe["current_fk_dim"], 5 * 9, "five-body FK dim")
    require(
        recipe["current_state_dim"],
        recipe["current_fk_dim"] + recipe["reduced_sensor_dim"] + len(JOINT_NAMES),
        "current state dim",
    )
    require(
        recipe["history_token_dim"], recipe["current_state_dim"] + 1, "history token dim"
    )
    return {
        "embodiment": EMBODIMENT,
        "joint_count": len(JOINT_NAMES),
        "conditionable_bodies": recipe["conditionable_bodies"],
        "current_state_dim": recipe["current_state_dim"],
        "history_token_dim": recipe["history_token_dim"],
    }


def gpu_evidence() -> dict[str, Any]:
    if not torch.cuda.is_available():
        return {"available": False}

    properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    return {
        "available": True,
        "name": properties.name,
        "total_memory_bytes": properties.total_memory,
        "capability": [properties.major, properties.minor],
    }


def audit(contract_path: Path, asset_root: Path, *, runtime_only: bool = False) -> dict[str, Any]:
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    require(
        contract.get("schema"),
        "xee.h2-metatron-v1-preparation-contract.v1",
        "contract schema",
    )
    teacher, joints = audit_teacher(asset_root, contract)
    motion = audit_motion(asset_root, contract, joints)
    code_contract = audit_h2_code(asset_root, contract, joints)
    action = check_file(asset_root, contract["action_contract"])
    if runtime_only:
        alignment = check_file(asset_root, contract["motion_data"], "alignment_path")
        require(json.loads(Path(alignment["path"]).read_text())["motion_sha256"],
                motion["sha256"], "motion alignment")
        return dict(teacher=teacher, motion_data=motion, alignment=alignment,
                    h2_code_contract=code_contract, action_contract=action, gpu=gpu_evidence())
    baselines = {
        name: check_file(asset_root, spec)
        for name, spec in contract["baselines"].items()
    }
    world_model = check_file(asset_root, contract["world_model_candidate"])
    return {
        "schema": "xee.h2-metatron-v1-preparation-audit.v1",
        "contract": str(contract_path.resolve()),
        "asset_root": str(asset_root),
        "asset_audit_passed": True,
        "ready_for_implementation": True,
        "ready_for_long_training": False,
        "teacher": teacher,
        "motion_data": motion,
        "h2_code_contract": code_contract,
        "action_contract": action,
        "baselines": baselines,
        "world_model_candidate": world_model,
        "gpu": gpu_evidence(),
        "remaining_training_gates": contract["required_training_gates"][1:],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--asset-root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--runtime-only", action="store_true")
    args = parser.parse_args()
    result = audit(args.contract.resolve(), resolve_asset_root(args.asset_root), runtime_only=args.runtime_only)
    payload = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output is None:
        print(payload, end="")
        return

    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(payload, encoding="utf-8")
    os.replace(temporary, output)


if __name__ == "__main__":
    main()
