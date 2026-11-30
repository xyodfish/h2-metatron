# H2 Metatron执行计划

## 最终目标

训练一个可落地的H2策略：运行时只使用传感器状态、历史动作和稀疏时序任务空间目标，补全未指定的全身运动，并输出31D H2物理关节目标。

部署现场没有根位置定位，产品以固定在初始骨盆坐标系中的笛卡尔目标为准。当前权重与下列 P0～P6 条目记录原实验进度；新口径见[正式合同](FORMAL_MIGRATION_ZH.md)。

训练、拖点指令和指标定义以[初始骨盆坐标合同](INITIAL_PELVIS_CONTRACT_ZH.md)为准。

## 初始骨盆版本执行顺序（2026-11-23）

下表是当前工作计划。后面的 P0～P6 勾选记录属于旧版实验。

|顺序|交付物与判定方式|当前状态|
|---|---|---|
|1. 定义目标和评分|一次跟踪固定初始骨盆坐标系；区分目标到真值、目标到估计、估计到真值。共享编码和位置评分有单元测试。|合同和基础函数已完成|
|2. 接入实际输入|每个环境独立记录初始骨盆；用关节、IMU 和支撑信息估计后续位姿。训练、拖点和导出复用同一个五点输入构造器。在移动、转身、换脚和重置时核对目标保持与估计漂移。|11 月 27 日已接入正式训练，实机部署待验收|
|3. 确定教师与标签|与第 2 项并行。在固定目标下分别测前后左右偏移、站立及换脚后的误差变化。先检查完整参考动作，再检查拖动后保持的目标是否有对应标签。若教师不能区分并纠正偏差，先解决教师或参考生成，再蒸馏。|11 月 27 日已验证水平纠偏和站立伸手四例；任意三维拖点仍待验证|
|4. 开通用学生训练|从新 run 初始化，沿用官方基础学生及蒸馏损失。用真实 MJLab 建立基线，固定留出动作和拖点用例选权重，记录真实步数、耗时、误差和提前终止。世界模型加速另行对照，旧 WM 权重已清理。|11 月 27 日已开训，运行记录见文末|
|5. 导出和验收|从同一输入构造器导出先验策略，在三维视图实际拖点，验证位置保持、放开后的残余误差、到达时间、失败原因与仿真真值。|待训练后验收|

## P0：资产与基线（完成）

- 固定官方ProtoMotions commit、SuperMimic 80k Teacher、3110条motion和动作合同；
- 固定AnyBody Stage2 160k、Stage3 12k评估基线；
- 所有大资产继续由`xee-teleop-rl`只读提供并进行hash校验。

## P1：H2输入合同（完成）

- 纯传感器current token：五体FK、31关节位置/速度、IMU角速度/重力、上一动作；
- previous-only history token，lag固定为`8/4/3/2/1`；
- global/local/style/velocity四类目标；
- 五个future slot，body/property独立mask和time-to-go；
- privileged posterior完整未来输入；
- 禁止把SuperMimic观测中依赖参考轨迹的6维相对根姿态送入prior。

通过条件：坐标、shape、history时序、mask、clip末端和privileged隔离测试全部通过。global stream按官方实现先使用完整参考姿态的最低body高度做grounding，再施加可见mask；因此隐藏body的XY/姿态不能泄露，但其高度仍参与统一地面基准，这一例外必须单独测试。

当前实现状态：

- [x] 144D sensor-only current token；
- [x] 145D previous-only history token与`8/4/3/2/1`顺序；
- [x] dense/intermediate/sparse episode target plan；
- [x] 五个future slot、body/property mask、anchor submask和clip末端截断；
- [x] global/local target和velocity command纯张量构造；
- [x] 真实H2 MJCF/Kinematics集成检查；
- [x] style pose/velocity stream；
- [x] privileged posterior current/future（官方`max_coords_obs + mimic_target_poses`，不额外注入contact）；
- [x] 连接H2 MotionLib张量合同的统一input builder；
- [x] prior字段隔离和完整P1合同测试。

## P2：官方Student网络与loss（完成）

- 1024D token、6层4头Transformer、64D spherical latent；
- deployable prior、privileged residual posterior、共享31D decoder；
- action蒸馏、循环KL、prior单位范数和时间一致性loss。

通过条件：结构/系数与固定官方commit逐项一致，所有训练路径梯度有限。

当前实现状态：生产配置可实例化（106,108,639参数），小型同构配置已完成全路径
有限梯度测试；逐项对齐见`P2_MODEL_CONTRACT_ZH.md`。

## P3：Teacher与MJLab闭环（正确性门禁完成）

- 冻结SuperMimic 80k；
- episode级10%执行Teacher，其余执行posterior Student；
- 每步记录Teacher 31D标签；
- Teacher和Student共用相同`squash → q_des → MJLab`路径。

通过条件：真实rollout和optimizer update通过；Teacher replay对齐；checkpoint可原子保存并精确恢复。

当前实现状态：

- [x] 固定hash加载SuperMimic 80k，校验robot signature、31D joint order与action bounds；
- [x] 复用Teacher保存的motion alignment、randomization、sampler state、PD与50Hz控制合同；
- [x] noisy q/qd/gyro/projected-gravity进入prior，reference-relative 6D姿态不进入prior；
- [x] episode级10% Teacher执行，posterior Student执行其余episode，每步均保留Teacher raw 31D标签；
- [x] Teacher与Student共用唯一`raw → tanh → asymmetric target → q_des`路径；
- [x] 正式106M Student在真实MJLab完成rollout、两次mini-epoch和4个optimizer step；
- [x] Teacher loader与仓库`PolicyReplay`的raw/processed action逐元素一致；
- [x] 原子checkpoint保存后恢复，固定batch输出逐元素一致；prior-only不产生privileged输出；
- [x] smoke产物隔离在`artifacts/p3_smoke/`，不允许被正式训练选择。

2026-11-18最小真实门禁使用4环境、2控制步、8样本：0 termination、0 done，
`q_des`最大差异为0，最大梯度范数约0.797。包含独立Teacher replay实例时峰值显存约
6.73 GiB；这一数值不是正式容量结论。详细证据见`P3_MJLAB_GATE_ZH.md`。

边界：checkpoint门禁验证了模型、optimizer、normalizer、RNG和固定batch输出恢复；
与原SuperMimic trainer一致，MJLab物理世界在进程重启时重建，而不是序列化GPU仿真内存。
正式run selector、周期checkpoint和监督进程在P4定标后接入P5入口。

## P4：容量与加速定标（完成）

已测量256、512、1024和2048环境。正式候选为1024环境、32步、minibatch 1024、
BF16、fused Adam及默认`torch.compile`。独立训练并门禁了当前Metatron分布的H2 WM，
只允许“1个真实MJLab锚点 + 最多4个imagined steps”。端到端吞吐从FP32的1,973
transitions/s提高到3,212 transitions/s；详细误差、失败方案和恢复规则见
`P4_ACCELERATION_ZH.md`。

## P5：正式长训（已通过启动门禁）

P1～P4已经通过，正式入口完成了1024环境精确路径update、原子checkpoint和进程重建恢复门禁；`long_training_allowed`已打开。正式run为`h2_metatron_p5_wm4_seed42`，目标12820 updates（420,085,760 transitions），并注册TMTStudio。训练状态中的真实MJLab指标用于在线诊断；任何best权重晋级仍必须经过固定validation的笛卡尔误差、存活率、异常触地率、动作平滑度及prior/posterior差距选择。

## P6：验证与导出

覆盖站立、直行、转向、横移、速度变化、full-five、任意1～5点、seen/held-out motion及domain randomization。prior-only导出不得加载Teacher、posterior或完整参考轨迹；29D部署投影单独做paired MJLab门禁。

## 执行顺序

```text
P1 输入合同
  → P2 Student网络/loss
  → P3 Teacher + MJLab真实update
  → P4 256～2048环境定标
  → P5正式长训
  → P6 prior-only验证与部署导出
```

WM不得替代真实validation，也不得自由滚动超过4步。P5若真实指标退化，可在保留Student
checkpoint的情况下把imagination ratio降为0并继续真实rollout。

### 第 1433 轮后的通用 P5 续训（2026-11-20）

从通用 P5 v2 的第 1433 轮模型、优化器和采样器接续。直行专项的 20,000 轮权重单独保留作对照。官方基线仍为 ProtoMotions `13de0cc` 的 `examples/experiments/metatron/g1_student.py`、`protomotions/agents/supervised/agent.py` 和 `masked_mimic_model.py`。保留回合级 10% 教师执行、其余 posterior 执行、逐状态教师标签、共享 decoder、原蒸馏损失和 KL 课程。五点 prior 独立执行仅用于评估。

1024 个 MJLab 环境中 896 个沿用通用 motion 采样，128 个从 13 段直行的开头采样，使用相同的教师、学生、目标掩码采样和 loss。128 个环境只提供真实 MJLab 样本。WM4 从通用环境扩展最多四步。每轮仍使用 32,768 个样本。训练记录包含实际使用的通用样本、真实直行样本，以及其中学生控制且最大身体位置误差在 8–25 cm 的非初始状态数。

在第 1433 轮保存固定评估基线，之后每 1000 轮及最后一轮在 MJLab 使用同一组动作和输入重测。12 段中包含站立、直行、转向和侧走。原先用来排错的直行保留为训练内参考，其余面板片段从此次续训采样中排除，但可能在早期通用训练中见过。教师、posterior 和五点 prior 都有对照。另测四种固定部分目标组合。报告保留每段持续时间、是否完成、五个部位的平均误差、非足触地终止、关节目标相邻帧变化。评估结果用于比较，长训按设定轮数继续。这里是 P5 标称仿真诊断，速度变化、随机化鲁棒性、所有掩码组合和部署投影属于后续验证。

### 2026-11-27 初始骨盆版通用 P5 已启动

正式 run 为 `h2_metatron_p5_initial_pelvis_seed42`。以新学生权重初始化，目标为 12,820 次更新。
1024 个 MJLab 环境每轮产生 32,768 条真实样本。832 个环境用于通用采样，128 个用于直行起步，64 个用于站立伸手后保持。手部参考由静态全身姿态和平滑肩关节运动生成，原始动作库保留。教师使用 SuperMimic 80k，在水平走偏时修正参考速度和短期位移，在新增站立持点样本上用有界手臂逆运动学修正手腕。新增持点任务覆盖左右手各四个沿可达弧线的位移。任意三维交互仍待验收。

本轮学生以支撑脚运动学和 IMU 估计骨盆运动，每回合重置原点。目标、仿真实际位置与估计位置使用同一初始坐标系。训练日志分别记录实际五点跟踪误差、估计五点跟踪误差、五点估计误差。通用动作沿用原目标采样。新增伸手任务仅提供当前可见的位置指令。历史记录上一步执行的原始动作。导出接口在该合同下使用独立位置/姿态掩码；实机传感器接入和部署验收属于 P6。

启动前实测中，站立饮水和直行在前后左右各 10 cm 的偏移下做了 3 秒教师对照。站立纠偏组四方向均存活，其中一个方向仍有 18 cm 末端骨盆误差。直行纠偏组三个方向存活，原教师两个方向存活。左右手四个固定位置命令在 3 秒时均存活；加入手腕反馈后活动手的末帧误差由 11.8–18.0 cm 降至 2.6–7.7 cm。这些数字描述教师。学生每 500 轮保存，每 1000 轮按固定动作和四个留出伸手幅度单独评估。评估中的伸手动作共用站姿，留出的是位移幅度。

训练由 `run_p5_formal.sh` 启动，指标和数字权重位于 `runs/h2_metatron_p5_initial_pelvis_seed42`。[开训前教师对照与位姿估计记录](../artifacts/initial_pelvis_start/)
