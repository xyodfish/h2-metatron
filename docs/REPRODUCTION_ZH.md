# H2 Metatron 换机复现

## 搬哪些文件

**传整个 h2-metatron 目录。** 本地 Git 提交保存代码、文档、H2 场景、MJLab 源码和评估记录。环境包、9k 学生、80k 教师、动作 NPZ、视频和轨迹随目录交付。单独克隆 Git 后，还须按 [SHA-256 清单](../portable/SHA256SUMS) 补齐这些文件。原始成片及其校验值见[收尾报告](FINAL_RESULTS_ZH.md)。

从项目的上一级目录运行以下命令，把主机名与目标路径替换成实际值。已解压的 Python 环境须在目标路径重新展开。

```bash
rsync -a --info=progress2 --exclude='/.h2-env/' h2-metatron/ user@host:~/Workspace/h2-metatron/
```

| 位置 | 内容 |
|---|---|
| `runtime_deps/rl_training/mjlab/` | H2 官方 XML 与网格、SuperMimic 任务与算法代码、原始 80k 教师 checkpoint |
| `runtime_deps/experiments/h2_supermimic_v1/` | 完整训练包（3,110 段）、validation 和 heldout 包、训练采样家族、各包的地面对齐数据、31 维动作范围 |
| `runtime_deps/mjlab_core/` | 实际安装的 MJLab 1.2.0 源码、包资源、元数据和许可证 |
| `portable/h2-linux-x86_64.tar.gz` | 可重定位的 Linux Python 环境。含 PyTorch、MuJoCo、MuJoCo Warp、Warp、MJLab 和渲染依赖 |
| `runs/h2_metatron_p5_initial_pelvis_seed42/` | 保留的 9k 完整 checkpoint、评估、训练记录、对比视频和最终视频。原始最终展示候选轨迹在 `final_showcase/candidates.json` |
| `scripts/reproduction/` | 本轮评估、诊断、选片和渲染脚本 |

## 新机器准备

验证平台为 Ubuntu 22.04.5 x86_64、glibc 2.35、RTX 4090 24 GB、NVIDIA 驱动 580.178.04。环境中为 Python 3.11.15、PyTorch 2.12.1 + CUDA 13.0、MuJoCo 3.10.0、MuJoCo Warp 3.10.0.1、Warp 1.14.0。建议先在同类 Linux 和支持 CUDA 13 的驱动上复现。主机需要可用的 NVIDIA EGL、ffmpeg（libx264）、Noto CJK 字体。训练使用 torch.compile，还需系统 C/C++ 编译器。Ubuntu 可安装 `ffmpeg fonts-noto-cjk build-essential libegl1`，NVIDIA 驱动和 EGL 组件由主机提供。复现本次正式 P5 需要额外空间用于保存新权重。完整目录约 5 GiB，解包环境另外约 6.5 GiB。

从项目根目录运行。恢复脚本先校验迁移清单，再解压到当前目录下的 `.h2-env`，执行 conda-unpack，最后显示 Python、MJLab 和 GPU。重复使用同一环境时直接执行 h2-python；若迁移时已有旧前缀，请另选空目录展开。

```bash
nvidia-smi
./scripts/restore-environment.sh
./scripts/h2-python -m h2_metatron.asset_audit --runtime-only
./scripts/h2-python -m pytest -q
```

`scripts/h2-python` 固定使用项目内的 H2 资产和独立任务入口，隔离用户 site-packages。可通过 `H2_PYTHON=/绝对路径/bin/python` 指定另一个兼容环境。motion pack 内的原机器路径用作片段名称，运行从本地 NPZ 取帧。教师 ground alignment 与 action bounds 按本地路径加载，仍校验教师、动作定义、机器人及动作库的一致性。AnyBody 和旧世界模型属于历史对照，收尾版 P5 为真实 MJLab 采样，复现本页命令无需这两套权重。

## 评估保留的 9k

```bash
run=runs/h2_metatron_p5_initial_pelvis_seed42
mkdir -p runs/reproduction
./scripts/h2-python -m h2_metatron.general_validation "$run/model_009000.pt" --output runs/reproduction/fixed_9k.json
./scripts/h2-python scripts/reproduction/h2_metatron_weekend_heldout.py
```

前者复测固定面板，后者用独立的六条 heldout 动作比较教师、完整参考学生和五点学生，输出 `runs/reproduction/heldout_9k.json`。原始历史报告同时比较过 12,820 轮，结果仍在收尾目录中。

## 从策略重新生成最终视频

以下命令实时采集 9k 五点学生，再对 40 次回放选片，最后渲染 10 段。每段同时显示实际动作及参考鬼影、目标点和实测点。画面保留大偏差后继续运动的效果，固定评估仍沿用当时的标准终止条件。

```bash
./scripts/h2-python scripts/reproduction/h2_final_show.py
./scripts/h2-python scripts/reproduction/h2curate.py
./scripts/h2-python scripts/reproduction/h2_final_render.py
```

新成片及选片清单位于 `runs/reproduction/final_showcase/`。只想按收尾当天的原始轨迹重做画面时，可直接指定已归档的 40 次采集结果。

```bash
H2_SHOWCASE_CANDIDATES=runs/h2_metatron_p5_initial_pelvis_seed42/final_showcase/candidates.json \
  ./scripts/h2-python scripts/reproduction/h2_final_render.py
```

## 从头重训

使用有用户 systemd 会话的 Linux 主机。启动器默认创建独立的 `h2_metatron_p5_initial_pelvis_reproduction_seed42`，后续在该运行名下恢复；收尾时保留的 9k 来自另一运行。1024 环境、32 步、两次 mini-epoch、12,820 次更新。没有用户 systemd 的 GPU 容器可在持久终端里执行 `./run_p5_formal.sh worker`。

```bash
./run_p5_formal.sh start
./run_p5_formal.sh status
./run_p5_formal.sh logs
```

## 历史脚本和复现边界

| 脚本 | 用途与所需输入 |
|---|---|
| `metatron_teacher_offset_probe.py`、`metatron_teacher_offset_probe2.py`、`metatron_check_p0.py`、`metatron_check_hold.py` | 教师平移、初始骨盆估计及站立持点诊断。用 scripts/h2-python 执行对应脚本 |
| `h2_end_report_gen.py` | 从保存的逐轮 JSON 重建原运行目录的终点 Markdown |
| `render_metatron_weekend.py`、`metatron_forward_walk.py`、`seven_h2.py` | 原来的教师／9k／12.82k 对比和采集流程。重新采齐三栏需要原 12.82k；该权重已按收尾决定删除 |
| `metatron_walk_movie.py`、`seven_render.py` | 用原运行目录中保留的 forward 或 seven_straights 轨迹重做行走对比，输出到历史脚本定义的视频路径 |
| `seven_render_build.py` | 当时生成七段渲染脚本的构造程序，移植版生成到 runs/reproduction/ |

评估与成片均为标称仿真。同一 GPU 上重新采集也可能有微小数值差异。首次在另一台机器运行时，可以先比较 9k 在独立六例上的存活时长（依次为 3.00、3.00、0.26、0.58、0.10、0.40 秒），再比较逐点误差和视频。本次验证采取同一主机上的独立项目路径与重新解压的环境；其他 GPU、驱动和操作系统仍需在目标机验证。

## 2026-11-30 搬迁验证记录

在同一台 RTX 4090 上把项目放到新的目录，并从交付的压缩包解压到新的 Python 前缀。35 项仓库测试通过。9k 在固定面板完成 7/16，独立动作包六例的执行时长逐例与原报告一致。训练入口用独立 smoke 运行完成了 16 条真实 MJLab 样本、2 次优化器更新，并写出新 checkpoint。另从 9k 重新采集、选片和渲染成功；用归档轨迹重新渲染的视频同为 998 帧、39.92 秒，和原片逐帧 SSIM 为 0.9989。分发用 9k 和原片继续以收尾时记录的 SHA-256 为准。

环境包来自实际使用的 AMP_mjlab 前缀，使用 conda-pack 0.9.2 生成。打包排除了机器本地的 editable 注册项与 Anaconda 用量令牌；setuptools 的旧 conda 元数据已被 pip 安装替代，打包使用现有环境文件。独立恢复、物理回放和训练更新均使用归档环境实际验证。
