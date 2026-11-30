import json, statistics as st
from pathlib import Path

p = Path("runs/h2_metatron_p5_initial_pelvis_seed42")
g = [json.loads(f.read_text()) for f in sorted(p.glob("evaluation_general_*.json"))]
held = json.loads((p / "evaluation_heldout_end_comparison.json").read_text())
doc = [
    "# 初始骨盆版 H2 Metatron 训练终点评估",
    "",
    "12,820 次更新，420,085,760 条真实 MJLab 样本。以下均为标准仿真环境、五点输入、固定首帧及单个种子。完成指到达 3 秒且没有异常终止。平均误差先在每例实际执行帧上平均，再对用例等权平均。",
    "",
    "## 训练期间的固定评估",
    "",
    "|轮次|完成 /16|平均时长（秒）|五点平均误差（厘米）|留出直行完成 /6|站立伸手完成 /4|",
    "|---:|---:|---:|---:|---:|---:|",
]
for d in g:
    rows = [r for r in d["cases"] if r["actor"] == "prior" and len(r["visible"]) == 5]
    count = lambda rows: sum(x["completed"] for x in rows)
    doc.append(
        f"|{d['iteration']}|{count(rows)}|{st.mean(x['seconds'] for x in rows):.2f}|{st.mean(x['visible_error_cm'] for x in rows):.2f}|{count([x for x in rows if x['case'].startswith('straight_')])}|{count([x for x in rows if 'metatron_hold/' in x['case']])}|"
    )
doc += [
    "",
    "## 训练集外六条动作复测",
    "",
    "从独立动作包读取，核对该包与训练包的动作名无交集。使用同一初态、31 维动作和五点输入。教师和特权学生可看完整参考。",
    "",
    "|动作|教师（秒）|特权学生 12820（秒）|五点学生 12820（秒）|五点学生 9000（秒）|",
    "|---|---:|---:|---:|---:|",
]
for k in held[0]["cases"]:
    doc.append(
        "|" + k + "|" + "|".join(f"{x['cases'][k]['seconds']:.2f}" for x in held) + "|"
    )
for x in held:
    r = list(x["cases"].values())
    print(
        x["actor"],
        x["epoch"],
        count(r),
        round(st.mean(v["seconds"] for v in r), 2),
        [v["seconds"] for v in r],
    )
doc += [
    "",
    "[终点固定评估](evaluation_general_012820.json) · [9,000 轮固定评估](evaluation_general_009000.json) · [独立复测各点误差](evaluation_heldout_end_comparison.json)",
]
(p / "END_EVALUATION_ZH.md").write_text("\n".join(doc) + "\n")
