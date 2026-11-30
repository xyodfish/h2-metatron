"""Build the P6 report from complete fixed-case rollouts."""
import json
from pathlib import Path
from statistics import mean

from .p6_validate import CLIPS, save


def metrics(rows):
    return dict(
        completed=sum(r["completed"] for r in rows),
        total=len(rows),
        seconds=mean(r["seconds"] for r in rows),
        visible_cm=mean(r["visible_error_cm"] for r in rows),
        body_cm=[mean(r["error_cm"][i] for r in rows) for i in range(5)],
    )


def report(root):
    groups = {}
    pairs = {}
    lines = [
        "# H2 Metatron P6 仿真验收",
        "",
        "每组 6 条动作，从首帧开始。每条分别测试 31 种非空目标组合，最长 3 秒。完成表示走到窗口末尾且未触发异常终止。误差先按每条实际运行帧取平均，再对用例等权平均。提前失败会缩短统计窗口，请结合完成数阅读。",
        "",
        "|动作来源|环境|策略|五点完成|全部组合完成|五点时长 (s)|五点误差 (cm)|",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for split in CLIPS:
        for domain in ("nominal", "randomized"):
            by_actor = {}
            for actor in ("teacher", "11000_31", "12820_31", "11000_29", "12820_29"):
                key = f"{split}_{domain}_{actor}"
                rows = json.loads((root / f"{key}.json").read_text())["rows"]
                assert len({(r["case"], r["mask"]) for r in rows}) == 186
                by_actor[actor] = {(r["case"], r["mask"]): r for r in rows}
                full = [r for r in rows if r["mask"] == 31]
                all_stats, five = metrics(rows), metrics(full)
                groups[key] = dict(
                    all=all_stats,
                    five=five,
                    cases=full,
                    by_count={
                        n: metrics([r for r in rows if r["mask"].bit_count() == n])
                        for n in range(1, 6)
                    },
                )
                lines.append(
                    f'|{split}|{domain}|{actor}|{five["completed"]}/6|{all_stats["completed"]}/186|{five["seconds"]:.2f}|{five["visible_cm"]:.1f}|'
                )
            for ep in ("11000", "12820"):
                a, b = (by_actor[f"{ep}_{d}"] for d in (31, 29))
                pairs[f"{split}_{domain}_{ep}"] = dict(
                    lost=sum(a[k]["completed"] and not b[k]["completed"] for k in a),
                    gained=sum(b[k]["completed"] and not a[k]["completed"] for k in a),
                    max_duration_change_s=max(
                        abs(a[k]["seconds"] - b[k]["seconds"]) for k in a
                    ),
                )
    baselines = [
        json.loads(p.read_text()) for p in sorted((root / "anybody").glob("*.json"))
    ]
    assert len(baselines) == 12
    save(
        root / "summary.json",
        dict(
            schema="h2_metatron_p6_v1",
            groups=groups,
            head_freeze_pairs=pairs,
            native_anybody=baselines,
            export_parity=json.loads((root / "export_parity.json").read_text()),
        ),
    )
    lines += [
        "",
        "## 五点输入，留出动作，标准环境",
        "",
        "|动作|教师 (s)|11k (s)|12.82k (s)|",
        "|---|---:|---:|---:|",
    ]
    for case in CLIPS["heldout"]:
        values = [
            next(
                r["seconds"]
                for r in groups[f"heldout_nominal_{a}"]["cases"]
                if r["case"] == case
            )
            for a in ("teacher", "11000_31", "12820_31")
        ]
        lines.append("|" + case + "|" + "|".join(f"{x:.2f}" for x in values) + "|")
    lines += [
        "",
        "## AnyBody 对照",
        "",
        "在 AnyBody 原环境使用相同六个训练动作和五点输入，25 cm 截断或异常终止。重定向、模型跟踪点及终止实现有差异，仅作参考。",
        "",
        "|动作|Stage2 160k (s)|Stage3 12k (s)|",
        "|---|---:|---:|",
    ]
    for case, clip in CLIPS["train"].items():
        lines.append(
            "|"
            + case
            + "|"
            + "|".join(
                f'{next(r["seconds"] for r in baselines if r["clip"]==clip and r["actor"]==a):.2f}'
                for a in ("stage2_student", "stage3_latent")
            )
            + "|"
        )
    lines += [
        "",
        "## 适用范围",
        "",
        "单个随机种子、固定起始帧、短时仿真。域随机化改变仿真参数，沿用评估初始姿态。教师使用完整参考，目标掩码仅改变其评分。29 表示把头部两维固定于校准中立位，仍使用同一 H2 仿真模型。独立留出动作和训练动作的类别不完全相同。当前权重仅作为仿真候选，未通过通用五点跟踪验收。",
        "",
        "逐目标误差、终止原因、关节指令平滑度见同目录逐组 JSON。summary.json 另含冻结头部后每组丢失与新增的成功用例数及导出一致性。",
    ]
    (root / "REPORT_ZH.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    report(Path("artifacts/p6"))
