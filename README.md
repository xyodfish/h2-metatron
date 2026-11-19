# H2 Metatron

Unitree H2 的正式 Metatron 训练主线。目标是从稀疏时序任务空间目标生成稳定、自然、可部署的31关节控制动作。

本仓库只保存实现、配置、测试、训练元数据和小型评估产物。现有Teacher、motion pack、AnyBody基线和World Model仍由`xee-teleop-rl`只读提供，不复制进本仓库。

## 固定边界

- 方法基线：NVIDIA ProtoMotions commit `13de0cccd06f53ce5c9cf9ec7d1932c7da73610f`；
- Teacher：H2 SuperMimic 80k；
- 内部训练动作：31D `h2-asymmetric-bounded-target-v2`；
- 29D输出仅作为部署投影，必须单独验证；
- 第一版正确闭环不依赖World Model；
- AnyBody只作为冻结评估基线。

## 外部资产

默认从相邻目录`../xee-teleop-rl`读取，也可以显式指定：

```bash
export XEE_TELEOP_RL_ROOT=/home/xiayu/Workspace/xee-teleop-rl
```

运行资产审计：

```bash
XEE_SUPERMIMIC_EMBODIMENT=h2 \
PYTHONPATH="$XEE_TELEOP_RL_ROOT/rl_training/mjlab:src" \
/home/xiayu/miniconda3/envs/AMP_mjlab/bin/python -m h2_metatron.asset_audit \
  --output artifacts/preparation_audit.json
```

正式P5训练由可恢复的systemd user unit运行：

```bash
./run_p5_formal.sh start
./run_p5_formal.sh status
./run_p5_formal.sh logs
```

默认合同为1024环境、32步、WM4、BF16、fused Adam、12820 updates。停止信号会在当前update边界保存原子checkpoint；恢复时重建MJLab物理世界并恢复模型、optimizer、normalizer、RNG、目标采样generator和motion sampler状态。

资产审计通过只代表可以开始实现，不代表允许长训。详细门禁见[执行计划](docs/PLAN_ZH.md)。
