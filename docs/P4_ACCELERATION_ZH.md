# P4 容量、精度与 World Model 加速结论

日期：2026-11-18

## 1. 结论

正式候选配置为：1024 环境、32 步、minibatch 1024、2 mini-epochs、BF16、
fused Adam、`torch.compile(mode="default")`。在此基础上加入固定批形状的
`1 个真实 MJLab 锚点 + 最多 4 个 WM imagined steps`。

这不是用 WM 完全替换 MJLab。每个 imagined window 都从当前真实状态重新开始，
超过 4 步不进入训练 buffer；正式 validation 仍只使用真实 MJLab。

## 2. 实测速度

同一张 RTX 4090、同一 1024×32 样本 update：

| 配置 | 端到端 transitions/s | 420,085,760 transitions 等比例耗时 |
|---|---:|---:|
| FP32 基线 | 1,973 | 59.1 h |
| BF16 + fused Adam | 2,652 | 44.0 h |
| 再加 `torch.compile` | 2,890 | 40.4 h |
| 再加 4-step WM imagination | **3,212** | **36.3 h** |

最终方案相对 FP32 提升约 62.8%，相对已经编译的无 WM 配置再提升约 11.1%。
WM profile 中 32,768 个样本由 7,168 个真实样本和 27,596 个 imagined 样本构成，
rollout 为 2.98 s，update 为 7.22 s，峰值显存约 11.0 GB。

上述 36.3 h 是按公开 G1 epoch 6410 与公开 2048×32 recipe 推出的
420,085,760 transitions 做等比例预算，不是 H2 已经必须训练到该样本数的结论。

## 3. WM 选择与精度门禁

旧 AnyBody WM 虽然动力学单步比 MJLab 快约 40～50 倍，但直接用于 Metatron 时分布失配：

- 一步关节角 RMS：0.0301 rad；
- 7 步关节角 RMS：0.0979 rad；
- Teacher observation RMS：约 0.89。

因此没有直接启用旧权重。新 WM 复用其动力学主干，但重新校准 normalizer，清零从未训练过的
context 输入列，并使用当前 Metatron 的真实 `state/q_des/xi` 训练 2,000 updates。
保存点中选择 `world_model_001900.pt`，SHA256 为
`4a8237702b5fd72a08409203407c8e4aea087546eb221408740f8b2e6541960c`。

独立 seed=43、256 环境的真实 rollout 门禁：

| horizon | 关节角 RMS | 14 刚体位置误差 | Teacher raw action RMS 偏差 |
|---:|---:|---:|---:|
| 1 | 0.0085 rad | 0.34 cm | 0.105 |
| 2 | 0.0149 rad | 0.64 cm | 0.114 |
| 4 | 0.0214 rad | 1.17 cm | 0.120 |
| 7 | 0.0262 rad | 1.90 cm | 0.134 |

据此只批准 1～4 步短程 imagination。7 步结果只作为测量，不进入正式配置。

## 4. 已排除的伪提速与失败方案

- 缩短 rollout 或减少训练样本只会改变“每 update 秒数”，不算等量训练提速；
- 2 mini-epochs 是官方训练语义，未改成 1；
- `max-autotune` 在 RTX 4090 上长时间搜索并多次超过 kernel 资源限制，已排除；
- imagined batch 若按有效环境裁剪为不同形状，会触发 `torch.compile` 重编译，rollout 曾退化到
  12.96 s；正式实现固定 1024 前向，只在写入 buffer 时应用有效 mask，rollout 恢复到 2.98 s；
- 单纯把 `env.step()` 换成 WM 的理论收益有限，因为反向更新仍占 7.22 s。

## 5. 正式训练约束

1. 每个 imagined window 前必须有真实 MJLab 锚点；
2. horizon 不得超过 4；
3. 固定 validation 只跑真实 MJLab，并分别显示 real/imagined 样本数；
4. checkpoint selector 不得依据 imagined reward；
5. 若真实 validation 的存活率、异常触地率或笛卡尔误差退化，立即把 imagination ratio 降为 0，
   保留同一 Student checkpoint 从真实 rollout 继续，而不是重头训练。

P4 证明了容量、速度和短程 WM 误差可用；它尚未替代 P5 正式 trainer、resume、validation、
TMTStudio 注册及 prior-only 能力门禁。
