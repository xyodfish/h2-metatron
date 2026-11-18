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

## P3：Teacher与MJLab闭环（当前）

- 冻结SuperMimic 80k；
- episode级10%执行Teacher，其余执行posterior Student；
- 每步记录Teacher 31D标签；
- Teacher和Student共用相同`squash → q_des → MJLab`路径。

通过条件：真实rollout和optimizer update通过；Teacher replay对齐；checkpoint可原子保存并精确恢复。

## P4：容量定标

依次测量256、512、1024和2048环境的显存、simulation FPS、samples/s、每update时间及各阶段耗时，选择稳定且保留安全显存的最大吞吐配置。

## P5：正式长训

P1～P4全部通过后才允许把`long_training_allowed`改为`true`并注册TMTStudio。权重依据固定validation的笛卡尔误差、存活率、异常触地率、动作平滑度及prior/posterior差距选择。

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

第一版正确闭环不接World Model。WM只在真实Metatron prior-only已经稳定后进入独立加速门禁。
