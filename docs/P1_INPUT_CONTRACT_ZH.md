# H2 Metatron P1 输入合同

本合同对应 NVIDIA ProtoMotions commit
`13de0cccd06f53ce5c9cf9ec7d1932c7da73610f` 的 Metatron/MaskedMimic
输入语义，并适配 H2 的 31 关节、14 个 tracked bodies。

## Deployable prior

prior 只能读取真机可获得的传感器、历史动作和显式任务目标：

| 输入 | shape | 语义 |
|---|---:|---|
| current sensor | `144` | 五体 FK `45` + `q/qd/gyro/gravity` `68` + 上一动作 `31` |
| history | `5 x 145` | previous-only lag `8/4/3/2/1`，每个 token 增加 age |
| global target | `5 x 60` | 五点相对当前身体的 position/rotation |
| global mask | `5 x 14` | 五体 translation/rotation + pelvis translation/rotation submask |
| local target | `5 x 45` | 每个目标帧自身 pelvis-heading/ground 坐标 |
| local mask | `5 x 10` | 五体 translation/rotation |
| style pose | `5 x 45` | 无时间戳、逐帧自锚定的五体 pose |
| style velocity | `5 x 30` | 同一 heading 下的五体线速度/角速度 |
| style mask | `5 x 11` | 五体 translation/rotation + velocity bit |
| velocity command | `2 + 1 mask` | 0.5 秒 reference pelvis 平均 XY 速度 |

global、local 和 style 都是独立 episode plan。五个 task target slot 带 time-to-go；style
不暴露采样时间。mask 后隐藏值为零。官方 global/local grounding 会先使用完整参考姿态的
最低 body 高度，再施加可见 mask：隐藏 body 的 XY/姿态不能泄漏，但高度可以改变统一地面
基准。这是固定官方语义，测试中显式保留，不应误报为泄漏缺陷。

## Privileged posterior

posterior 只在训练期读取：

| 输入 | shape | 语义 |
|---|---:|---|
| `max_coords_obs` | `208` | 当前 14 body 的局部 maximal-coordinate state |
| `mimic_target_poses` | `2352` | offset `1/2/5/7/12/18/25` 的完整未来 pose/velocity |
| concatenated | `2560` | 官方 posterior encoder 的输入 |

每个未来 body 为 24D：anchor-relative position `3`、current-body-relative position
`3`、anchor-relative rotation `6`、current-body-relative rotation `6`、相对线速度 `3`、
相对角速度 `3`。官方 Metatron posterior 不额外注入 contact bit；接触标签保留给数据、
reward 或后续明确设计，不静默改变固定 posterior 结构。

## 统一边界

`src/h2_metatron/input_builder.py` 是 MotionLib 到模型输入的唯一合同边界：

1. global/local/style/privileged future 均在这里按 clip end 截断；
2. prior 与 posterior 使用不同 dataclass，prior 不发布 privileged 字段；
3. 正式 H2 `MotionLib + Kinematics` 已通过小型 packed-clip 集成测试；
4. 正式 3110 clip 数据仍只读保存在 `xee-teleop-rl`，测试不会生成候选训练资产。
