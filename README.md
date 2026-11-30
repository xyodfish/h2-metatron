# H2 Metatron

Unitree H2 的正式 Metatron 训练主线。目标是从稀疏时序任务空间目标生成稳定、自然、可部署的31关节控制动作。

[![播放 H2 五点跟踪最终展示](docs/media/h2-metatron-showcase.jpg)](https://cdn.jsdelivr.net/gh/xyodfish/h2-metatron@c973b3803d9f/docs/media/h2-metatron-showcase.mp4)

[▶ 播放最终展示（40 秒，MP4）](https://cdn.jsdelivr.net/gh/xyodfish/h2-metatron@c973b3803d9f/docs/media/h2-metatron-showcase.mp4) · 9k 五点学生的 10 段仿真动作。左侧为机器人实际动作，右侧叠加参考鬼影和五点轨迹。

GitHub 提供源码、评估记录和展示视频。权重、动作包和可搬迁运行环境保存在本地项目目录。[换机、评估和重做最终视频](docs/REPRODUCTION_ZH.md)

**项目于 2026-11-30 收尾，保留 9,000 轮五点学生作为仿真基线。** [最终展示、评估结论与保留文件](docs/FINAL_RESULTS_ZH.md)

## 五点目标怎样变成关节动作

目标是骨盆、双腕、双踝相对**初始骨盆**的位置轨迹。学生结合目标、关节读数与 IMU 观测，用支撑脚估计身体位姿，并输出 31 个关节的位置控制目标。这样定义坐标后，用户拖动的三维目标与控制器使用同一个起始参考系。

训练时，H2 SuperMimic 教师读取完整动作参考，在学生经历的状态上给出关节动作作为监督。学生在 MJLab 里执行自己的动作，训练样本也包含走偏后的状态。评估同时记录五点位置误差、动作持续时间和物理终止；留出直行仍是该版本的主要短板。

## 固定边界

- 方法基线：NVIDIA ProtoMotions commit `13de0cccd06f53ce5c9cf9ec7d1932c7da73610f`；
- Teacher：H2 SuperMimic 80k；
- 内部训练动作：31D `h2-asymmetric-bounded-target-v2`；
- 29D输出仅作为部署投影，必须单独验证；
- 第一版正确闭环不依赖World Model；
- AnyBody只作为冻结评估基线。

## 运行收尾版本

从项目根目录执行。迁移时请带上整个目录，动作库、权重及五份按哈希校验的动作校准与分组文件须一并复制，校验值列在 [SHA-256 清单](portable/SHA256SUMS)。

```bash
./scripts/restore-environment.sh
./scripts/h2-python -m h2_metatron.asset_audit --runtime-only
./scripts/h2-python scripts/reproduction/h2_metatron_weekend_heldout.py
```

正式训练使用 1024 个真实 MJLab 环境、32 步、BF16 和 fused Adam，共完成 12,820 次更新。复现指南列出了重新训练的独立运行名、固定评估和渲染命令。[历史执行计划](docs/PLAN_ZH.md)
