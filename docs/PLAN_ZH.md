# H2 Metatron执行计划

## 最终目标

训练一个可落地的H2策略：运行时只使用传感器状态、历史动作和稀疏时序任务空间目标，补全未指定的全身运动，并输出31D H2物理关节目标。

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
