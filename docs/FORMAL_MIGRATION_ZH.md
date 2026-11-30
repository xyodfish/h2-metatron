# H2 Metatron v1 正式迁移合同

产品目标更新于 2026-11-23。以下 P0～P6 实施记录对应原实验。

## 1. 最终目标

训练一个面向 Unitree H2 的冻结全身执行策略。运行时输入可以是 pelvis、双手、双脚任意 1～5 个时序笛卡尔目标，也可以附加速度、朝向和动作风格；未指定身体部位由策略补全。输出进入 H2 的物理关节目标合同。

本路线的完成标准是正式 MJLab 闭环能力和可部署 inference checkpoint，不是网络能前向、单批 loss 能下降或短视频能播放。

### 产品输入与验收口径（2026-11-23）

开始一次跟踪时，以当时的骨盆位置为原点，固定该时刻的坐标轴，记为 P0。整次跟踪共用 P0，机器人行走或转身时坐标轴保持固定。五个可拖动点分别对应骨盆、双腕、双踝。在三维视图中拖动任一点，将其新位置转换成 P0 坐标，即得到该点的跟踪目标；松手后目标保持，直到下次更新。骨盆自身也可从初始位置向目标移动。

实际点也需要用 P0 表达。关节正运动学给出各点相对当前骨盆的位姿；再用当前骨盆相对 P0 的估计位姿变换到 P0。部署没有高精度外部定位源，浮动骨盆的平移不能由单帧关节角独立确定。可用支撑脚约束、关节历史与 IMU 估计，滑脚、换脚会引入漂移；具体估计器和精度尚未验证。

验收通过三维拖点入口，对照同一 P0 下的目标点、估计实际点和仿真真值点。机器人向前迈步或转身时，未再拖动的目标在 P0 下应保持原值。分别记录真实跟踪误差和位姿估计误差。原 P6 权重及世界坐标评估属于已有实验，尚未按此入口验收。

训练、拖点指令和指标定义以[初始骨盆坐标合同](INITIAL_PELVIS_CONTRACT_ZH.md)为准。

## 2. 官方依据

唯一官方源码基线固定为 NVIDIA ProtoMotions：

- repository：`https://github.com/NVlabs/ProtoMotions.git`
- commit：`13de0cccd06f53ce5c9cf9ec7d1932c7da73610f`
- Student：`examples/experiments/metatron/g1_student.py`
- Teacher：`examples/experiments/metatron/g1_teacher.py`
- license：Apache-2.0

H2实现保留官方方法的不可删减机制：deployable prior、privileged residual posterior、共享decoder、64D spherical latent、循环KL、10% Teacher rollout、posterior Student on-policy distillation、相邻动作和solution feature约束。

## 3. 为什么在现有MJLab移植

官方Student要求Teacher和Student完全共享机器人关节/身体顺序、动作映射、PD、控制限幅、仿真时序、reset noise和domain randomization。现有H2 SuperMimic 80k不是ProtoMotions checkpoint，不能直接传给官方G1训练入口。

因此正式实现是在已经验证的H2 MJLab plant内移植官方Student机制，而不是把Teacher包装成一个形状相同但语义不同的ProtoMotions checkpoint。这样保留现有SuperMimic闭环能力和动作合同，也避免重新训练一个较弱Teacher。

## 4. 固定Teacher与数据

Teacher：

```text
rl_training/mjlab/logs/supermimic/
h2_supermimic_contactrepair_headtracked_fromzero_130k_seed42/
ckpt_080000.pt
SHA256 af317a776bccae43f217313975f2a84dfa25204850a4169c11a76924484c435d
```

正式motion pack：

```text
experiments/h2_supermimic_v1/derived/
h2_supermimic_train_contact_repair_v1.npz
SHA256 5d80a9b37dec75a78603f8f868835e11d02f928e5422071ea4a01045fa964c1e
```

数据为3110条clip、1,683,232个有效50Hz帧、31个H2关节，包含二值双脚接触标签。

## 5. 动作合同

训练内部严格保持Teacher的31D raw action和`h2-asymmetric-bounded-target-v2`物理目标映射。Student不能在训练时静默丢弃`head_pitch/head_yaw`，否则Student执行状态和Teacher标签不再来自同一plant。

产品29D输出只允许作为部署投影：冻结头部目标后，必须在相同初态、相同motion、相同随机种子下，与31D策略做paired MJLab评估。未经该门禁不得宣称29D部署等价。

## 6. 官方Student配置

- conditionable bodies：`pelvis`、`left/right_wrist_yaw_link`、`left/right_ankle_pitch_link`；
- global/local future goals：5个槽位；
- history lags：8、4、3、2、1；
- modalities：global target、local target、unordered style、velocity；
- token width：1024；
- Transformer：6层、4头、FFN 4096、SiLU、无dropout；
- latent：64D unit sphere；
- Adam：`2e-5`；
- mini epochs：2；
- gradient clip：50；
- Teacher rollout：episode级10%；
- KL：`1e-4 → 1e-2`，epoch 500～2000循环；
- prior mean unit-norm：0.001；
- previous privileged action loss：0.05；
- previous solution feature loss：0.001。

## 7. WM边界

现有H2 WM保留为候选加速器，不进入第一条正确性路径。只有在Metatron真实访问分布上通过正向多步误差和动作梯度保真门禁后，才允许启用短WM rollout或可微BPTT。旧Stage3失败不能证明BPTT方法错误，也不能作为跳过新分布校准的理由。

## 8. 长训门禁

以下全部通过后，才把`long_training_allowed`改为`true`：

1. 不可变资产、hash、joint/body order审计通过；
2. prior/posterior/shared decoder与固定官方commit逐项对齐；
3. H2 noisy sensor observation、历史时序、目标mask和time-to-go合同通过；
4. Teacher action label、Student执行action与31D物理`q_des`逐元素一致；
5. 完成一次真实MJLab rollout和一次optimizer update；
6. prior-only inference不加载Teacher或privileged observation；
7. 4090显存、环境数、有效batch和迭代速度已记录；
8. checkpoint原子保存、resume、inference导出和TMTStudio注册通过。

## 9. 固定对照

AnyBody Stage2 160k和Stage3 12k只作为不可变评估基线，不作为Metatron初始化权重。正式比较至少覆盖full-five、任意1～5点mask、站立、直行、转向、动作跟踪、异常触地和摔倒统计。

## 10. 已确认接入面

| 职责 | 现有H2实现 | Metatron处理 |
|---|---|---|
| MJLab闭环plant | `src/tasks/supermimic/env.py::TrackingSim` | 原样复用，不另造简化动力学 |
| 动作压缩与q_des | `src/tasks/supermimic/action_contract.py::AsymmetricTargetContract` | Teacher与Student共用 |
| 冻结Teacher | `src/algorithms/supermimic/networks.py::Policy` | 每一步产生31D监督标签 |
| 参考运动/FK | `motion.py::MotionLib`、`kinematics.py::Kinematics` | 生成privileged future和五点目标 |
| noisy proprioception | 关节编码器、IMU、上一动作和`Kinematics` | 新建sensor-only builder，不复用含参考信息的`MDP.obs` |
| prior/posterior/shared decoder | 尚无 | 按固定ProtoMotions commit移植 |
| 稀疏目标mask/time-to-go | 尚无 | 必须实现并做逐字段合同测试 |
| checkpoint/export/TMTStudio | 尚无 | 单次真实update通过后接入 |

必须显式设置`XEE_SUPERMIMIC_EMBODIMENT=h2`。该模块默认值是X1；不显式选择会加载错误的30关节合同。H2 Teacher原有观测为105维、每帧reference goal为77维，但该105维观测末尾含依赖参考轨迹的相对根姿态，不能直接成为deployable prior。Metatron sensor-only current token固定为45维五体FK、68维关节/IMU状态和31维上一动作，共144维；history token另加1维age，共145维。资产审计会阻止H2/X1和维度错配。

## 11. 后续执行计划

### P0：固定输入资产与基线（已完成）

产物：

- 固定ProtoMotions commit、H2 SuperMimic 80k Teacher、正式motion pack和31D动作合同；
- 固定AnyBody Stage2 160k、Stage3 12k作为不可变对照；
- `contract.json`、`audit_preparation.py`和`preparation_audit.json`。

通过条件：所有文件hash、H2 joint order、body name、观测维度、goal维度与GPU检查通过。当前已经通过。

### P1：实现H2 Metatron输入合同

要实现：

1. deployable prior输入：45D五体FK、68D关节/IMU、31D上一动作，以及历史lag `8/4/3/2/1`；
2. 五个目标身体：pelvis、双腕、双踝；
3. 五个future slot以及每个body/property独立mask；
4. global position/orientation、local target、velocity、style和time-to-go；
5. privileged posterior输入：完整未来root、全身关节、body pose/velocity和接触信息；
6. episode reset、motion末端截断和坐标系重锚定。

产物：输入构造模块、逐字段维度说明、坐标系说明和合同测试。

通过条件：同一批状态经过独立计算路径得到相同五点位置/姿态；mask为0时对应目标数值不影响prior输出；未来帧不能越过clip边界；prior输入不包含仿真真值或完整参考轨迹。

### P2：移植官方Student网络与loss

要实现：

1. 1024维token编码器；
2. 6层、4头、FFN 4096的Transformer；
3. deployable prior mean/logvar；
4. privileged residual posterior mean/logvar；
5. 64D spherical latent采样；
6. prior/posterior共用31D action decoder；
7. action蒸馏、循环KL、prior单位范数、相邻privileged action和solution feature loss。

产物：正式Student模型、loss模块和官方配置逐项对照表。

通过条件：网络结构、latent处理、loss系数和KL schedule与固定官方commit一致；prior与posterior确实进入同一个decoder；反向传播后每条应训练路径都有有限梯度。

### P3：接入H2 Teacher和真实MJLab rollout

要实现：

1. 冻结加载SuperMimic 80k Teacher；
2. episode级10%执行Teacher，其余执行posterior Student；
3. 无论执行哪一方，每一步都记录Teacher的31D监督action；
4. Teacher action、Student action共用同一`squash → q_des → MJLab`路径；
5. reset noise、domain randomization、控制频率和PD合同保持Teacher配置。

产物：正式trainer、rollout buffer、原子checkpoint和resume入口。

通过条件：完成至少一次真实MJLab rollout和一次optimizer update；Teacher单独执行时与原checkpoint replay逐元素对齐；Student训练路径不存在静默29D投影；保存后恢复得到一致的下一批输出。

### P4：容量与速度定标

依次测量256、512、1024、2048环境，不预先假定2048一定最优。每档记录：

- 峰值显存；
- simulation FPS、samples/s和每update秒数；
- rollout、Teacher推理、Student前反向和optimizer各自耗时；
- 有效batch size及是否发生OOM或数值异常。

选择规则：使用不触发OOM、没有明显吞吐回落且为checkpoint/export保留显存余量的最大档。该结果决定正式环境数和训练耗时；在此之前不虚报总训练时间。

当前结论：1024环境、32步、minibatch 1024、BF16、fused Adam和默认
`torch.compile`为单卡候选；再加入真实锚定、最长4步的WM imagination后，实测端到端
吞吐为3,212 transitions/s。WM独立seed门禁、误差边界和失败回退见
`P4_ACCELERATION_ZH.md`。

### P5：正式训练

只有P1～P4全部通过，才把`long_training_allowed`改为`true`并注册TMTStudio。正式训练不中途改网络合同，保留可恢复checkpoint，并按以下阶段观测：

1. posterior闭环是否稳定、Teacher action蒸馏是否下降；
2. prior/posterior差距是否随KL课程缩小；
3. prior-only闭环是否保持站立、行走和转向；
4. full-five稳定后再评估任意1～5点mask，而不是重新训练另一套网络。

checkpoint选择不依据单一training reward，而依据固定validation集合的笛卡尔误差、存活率、异常触地率、动作平滑度和prior/posterior差距。

### P6：正式验证与部署导出

固定测试矩阵：

- 站立手部动作、站立全身动作；
- 直行、转向、横移和速度变化；
- full-five以及任意1～5点组合；
- seen motion与held-out motion；
- nominal与domain-randomized环境。

对比对象：SuperMimic Teacher、AnyBody Stage2 160k、AnyBody Stage3 12k和Metatron prior-only。

最终门禁：

1. prior-only推理不加载Teacher、posterior或完整参考轨迹；
2. 输出仍为训练时的31D动作合同；
3. 29D部署投影经过paired MJLab测试后单独发布；
4. TMTStudio显示真实版本、checkpoint、训练进度和五点笛卡尔指标；
5. 生成固定case对比视频并保留机器可读validation JSON。

## 12. 当前立即执行顺序

当前不再回到AnyBody Stage3调参。WM仅按P4已经通过的短程真实锚定合同接入：

```text
P1 输入合同
  → P2 Student网络/loss
  → P3 Teacher + MJLab真实update
  → P4 256～2048环境定标
  → 开启P5正式长训
  → P6 prior-only验证与部署导出
```

WM不能替代真实MJLab最终验证。若真实validation退化，保留Student权重并关闭imagination，
继续真实rollout，不从头训练。
