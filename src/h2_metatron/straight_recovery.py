"""On-policy five-target straight-start recovery refinement in nominal MJLab."""
import argparse
import json
import os
from pathlib import Path

import torch

from .checkpoint import restore_rng_state, save_training_checkpoint
from .mjlab_runtime import H2MetatronMJLabRuntime
from .model import MetatronStudent
from .p5_train import _append_jsonl, _atomic_json
from .training_batch import concatenate_batches, index_batch


def split_clips(motion):
    train, held = [], []
    for index, name in enumerate(motion.names):
        parts = Path(name).parts
        if len(parts) < 3 or parts[-3] != "WEIZMANN" or "StraightShort" not in parts[-1]:
            continue
        if int(motion.clip_len[index]) <= 150:
            continue
        if parts[-2] in {"66", "67", "68"}:
            train.append(index)
        elif parts[-2] in {"69", "70"}:
            held.append(index)
    if not train or not held:
        raise ValueError("missing straight-start split")
    return train, held


@torch.no_grad()
def evaluate(rt, held):
    ids = torch.arange(rt.num_envs, device=rt.device)
    clips = torch.tensor(held, device=rt.device)[ids % len(held)]
    rows = []
    for actor in ("teacher", "prior"):
        rt.evaluation_actor = actor
        rt.generator.manual_seed(43)
        torch.manual_seed(43)
        rt.env.reset(ids, rt.motion.clip_start[clips])
        lengths = torch.zeros_like(ids)
        active = ids < len(held)
        finished = torch.zeros_like(active)
        for step in range(150):
            _, _, tr = rt.collect_step_with_transition()
            lengths += active
            if step == 149:
                finished = active & ~tr["term"]
            active = active & ~tr["done"]
            if not active.any():
                break
            done_ids = tr["done"].nonzero().flatten()
            if len(done_ids):
                rt.env.reset(done_ids, rt.motion.clip_start[clips[done_ids]])
        for i, clip in enumerate(held):
            rows.append(dict(clip=rt.motion.names[clip], actor=actor,
                             seconds=int(lengths[i]) / 50, completed=bool(finished[i])))
    return rows


def summarize(directory, base, update, rows, checkpoint):
    student = [row for row in rows if row["actor"] == "prior"]
    score = [sum(row["completed"] for row in student),
             sum(row["seconds"] for row in student) / len(student)]
    current = dict(base=base, update=update, completed=score[0], mean_seconds=score[1],
                   score=score, cases=student)
    best_path = directory / "best.json"
    best = json.loads(best_path.read_text()) if best_path.exists() else None
    if best is None or score > best["score"]:
        temporary = directory / ".best.next"
        temporary.unlink(missing_ok=True)
        os.link(checkpoint, temporary)
        temporary.replace(directory / "best.pt")
        _atomic_json(current, best_path)
        best = current
    report = ["# H2 五点输入直行补训", "",
              f"原权重第 {base} 轮。最近评估补训 {update} 轮，走满 3 秒 {score[0]}/6，平均 {score[1]:.2f} 秒。",
              f"最佳权重 best.pt 对应补训 {best['update']} 轮，走满 {best['completed']}/6，平均 {best['mean_seconds']:.2f} 秒。",
              "", "| 留出轨迹 | 最佳权重（秒） | 最近权重（秒） |", "|---|---:|---:|"]
    for a, b in zip(best["cases"], student, strict=True):
        report.append(f"| {a['clip'].split('WEIZMANN/')[-1]} | {a['seconds']:.2f} | {b['seconds']:.2f} |")
    temp = directory / ".report.next"
    temp.write_text("\n".join(report) + "\n")
    temp.replace(directory / "RESULTS.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--target-updates", type=int, default=5000)
    args = parser.parse_args()
    if args.target_updates < 1 or args.target_updates % 50:
        parser.error("--target-updates must be a positive multiple of 50")
    args.output.mkdir(exist_ok=True, parents=True)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(42)
    model = MetatronStudent().cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-5, fused=True)
    rt = H2MetatronMJLabRuntime(model, num_envs=64, evaluation_actor="prior")
    train, held = split_clips(rt.motion)
    contract = dict(parent=str(args.parent.resolve()), train=[rt.motion.names[i] for i in train],
                    held=[rt.motion.names[i] for i in held], seed=42, envs=64, rollout=32,
                    epochs=1, minibatch=256, learning_rate=3e-6, teacher_envs=16, max_updates=5000, correction_band_m=[0.08, 0.25], correction_weight=3,
                    actor="five_point_prior", teacher="H2 SuperMimic 80k")
    manifest = args.output / "run_contract.json"
    if manifest.exists() and json.loads(manifest.read_text()) != contract:
        raise ValueError("straight recovery contract mismatch")
    _atomic_json(contract, manifest)
    latest = args.output / "latest.pt"
    source = latest if latest.exists() else args.parent
    saved = torch.load(source, map_location="cpu", weights_only=False, mmap=True)
    if latest.exists() and saved["contract"] != contract:
        raise ValueError("invalid recovery checkpoint")
    model.load_state_dict(saved["model"])
    optimizer.load_state_dict(saved["optimizer"])
    for group in optimizer.param_groups:
        group["lr"] = contract["learning_rate"]
    offset = saved["runtime_state"].get("recovery_update", 0)
    base = saved["completed_updates"] - offset
    restore_rng_state(saved["rng_state"])
    del saved
    ids = torch.arange(rt.num_envs, device=rt.device)
    pool = torch.tensor(train, device=rt.device)
    def reset_train(indices):
        chosen = pool[torch.randint(len(pool), (len(indices),), device=rt.device)]
        jitter = torch.where(indices % 4 == 1, torch.randint(150, (len(indices),), device=rt.device),
                             torch.randint(6, (len(indices),), device=rt.device))
        rt.env.reset(indices, rt.motion.clip_start[chosen] + jitter)

    teacher_mask = ids % 4 == 0
    if args.target_updates < offset:
        raise ValueError("target precedes the saved update")
    _atomic_json(dict(target_updates=args.target_updates, evaluation_interval=1000,
                      stop_on_evaluation=False, resumed_update=offset), args.output / "schedule.json")
    for episode in range(offset, args.target_updates + 1):
        checkpoint_due = episode in (0, 10) or episode % 50 == 0
        if episode % 1000 == 0 or episode == args.target_updates:
            path = args.output / f"heldout_{episode:04d}.json"
            if not path.exists():
                model.eval()
                rows = evaluate(rt, held)
                _atomic_json(dict(parent_iteration=base, recovery_update=episode, cases=rows), path)
                print(path, [(r["seconds"], r["completed"]) for r in rows if r["actor"]=="prior"], flush=True)
            rows = json.loads(path.read_text())["cases"]
            summarize(args.output, base, episode, rows, latest if episode else args.parent)
        if episode == args.target_updates:
            break
        model.eval()
        rt.evaluation_actor = "prior"
        torch.manual_seed(110000 + episode)
        rt.generator.manual_seed(210000 + episode)
        if checkpoint_due or episode == offset:
            reset_train(ids)
        batches, weights = [], []
        max_age = 0
        for _ in range(32):
            with torch.no_grad():
                positions = rt.kinematics.forward(*rt.env.state()[:6])[0][:, :14]
                error = (positions - rt.motion.body_p[rt.env.f, :14]).norm(dim=-1).amax(-1)
                max_age = max(max_age, int(rt.env.ep_step.max()))
                corrective = ~teacher_mask & (rt.env.ep_step > 0) & (error >= .08) & (error < .25)
                batch, _, tr = rt.collect_step_with_transition(teacher_execution_mask=teacher_mask)
                batches.append(batch)
                weights.append(1 + corrective.float() * 2)
                done_ids = (tr["done"] | (rt.env.ep_step >= 150)).nonzero().flatten()
                if len(done_ids):
                    reset_train(done_ids)
        batch = concatenate_batches(batches)
        weight = torch.cat(weights)
        model.train()
        for _ in range(contract["epochs"]):
            for idx in torch.randperm(len(weight), device=rt.device).split(256):
                selected = index_batch(batch, idx)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = model(selected.prior, selected.episode_noise, selected.posterior)
                    target = selected.expert_raw_action
                    error = (out.action.float() - target).square().mean(-1)
                    loss = (error * weight[idx]).sum() / weight[idx].sum()
                    loss += .25 * (out.privileged_action.float() - target).square().mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 50, error_if_nonfinite=True)
                optimizer.step()
        update = episode + 1
        _append_jsonl(dict(recovery_update=update, parent_iteration=base, samples=len(weight),
                           max_episode_step=max_age, corrective_samples=int((weight > 1).sum()), loss_last=float(loss.detach())),
                      args.output / "metrics.jsonl")
        if update == 10 or update % 50 == 0:
            save_training_checkpoint(latest, model, optimizer,
                                     completed_updates=base + update, contract=contract,
                                     runtime_state={"recovery_update": update})


if __name__ == "__main__":
    main()
