# H2 Metatron P3：Teacher与真实MJLab闭环门禁

日期：2026-11-18

## 1. 本阶段证明什么

P3只证明正式H2 Teacher、Metatron Student和真实MJLab之间的训练接口已经接通：

```text
SuperMimic 80k full-reference Teacher ──> 31D raw label
Metatron privileged posterior ─────────> 31D raw candidate
                         两者共用
raw / temperature → tanh → asymmetric joint span → physical q_des → MJLab
```

它不证明未训练Student已经具有跟踪能力，也不允许开启正式长训。容量、吞吐和正式运行
恢复入口仍需经过P4/P5。

## 2. 已固定的有效路径

- Teacher：`ckpt_080000.pt`，SHA256
  `af317a776bccae43f217313975f2a84dfa25204850a4169c11a76924484c435d`；
- Teacher观测：105D，仅供冻结Teacher使用；
- Student prior：noisy q、qd、gyro、projected gravity、五体FK、上一动作与previous-only history；
- Student posterior：14个跟踪body的当前完整状态与7个未来offset；
- Teacher标签：squash前31D raw action，与Student decoder输出语义一致；
- plant输入：Teacher和Student都只调用一次`MDP.policy_action()`，随后进入同一个
  `TrackingSim.step()`；
- motion加载：使用Teacher checkpoint保存的packed motion、family map与ground alignment，
  不使用未对齐的简化加载路径；
- episode状态：目标plan、Teacher/Student执行选择和VAE noise在episode内固定，reset后重采样。

P3接线时补齐了一个训练前接口缺口：P1原先只能由root rotation重新计算projected
gravity。现在可以显式传入与Teacher同源的noisy projected gravity，因此prior不会绕过
IMU noise。该修改发生在正式训练前，没有需要废弃的既有Metatron权重。

## 3. 真实门禁结果

执行命令：

```bash
XEE_SUPERMIMIC_EMBODIMENT=h2 PYTHONPATH=src \
/home/xiayu/miniconda3/envs/AMP_mjlab/bin/python -m h2_metatron.p3_gate \
  --num-envs 4 --rollout-steps 2 --minibatch-size 4
```

门禁使用正式`MetatronModelConfig`，共106,108,639个可训练参数，不是缩小网络。

| 项目 | 结果 |
|---|---:|
| 真实MJLab环境 | 4 |
| 控制步 | 2 |
| 训练样本 | 8 |
| termination / done | 0 / 0 |
| raw action到`q_des`最大差异 | 0 |
| mini epochs / optimizer steps | 2 / 4 |
| 最大gradient norm | 约0.797 |
| checkpoint恢复后输出最大差异 | 0 |
| prior-only privileged输出 | 无 |
| 峰值显存（含额外Teacher replay实例） | 约6.73 GiB |

冻结Teacher通过仓库原有`PolicyReplay`入口另建实例，在相同初态和goal上比较：raw action
与processed action均逐元素一致，并完成一个真实控制步且未失败。

## 4. checkpoint语义

原子checkpoint保存：

- Student全部参数与normalizer buffer；
- Adam optimizer状态；
- `completed_updates`；
- Python、NumPy、Torch CPU/CUDA RNG；
- hash固定的Teacher、motion与action训练合同；
- Metatron episode采样generator状态。

门禁保存后主动扰动模型参数，再通过正式loader恢复；同一固定batch的posterior输出逐元素
一致。smoke checkpoint名含`.smoke.pt`并位于git忽略的`artifacts/p3_smoke/`，不得被
正式run selector采用。

MJLab/MuJoCo-Warp物理内存不写入checkpoint。进程重启时重建world，这与现有
SuperMimic trainer的恢复语义一致；因此这里的“精确恢复”指训练状态与固定输入输出，
不声称从GPU仿真的同一个物理微步继续。

## 5. 下一门禁

P4依次运行256、512、1024、2048环境，至少记录：

- 初始化后与update峰值显存；
- rollout samples/s；
- Teacher推理、Student前向、反向和optimizer耗时；
- termination、非有限值与OOM；
- 每个配置的有效rollout steps和minibatch size。

只有P4选出稳定容量并接好正式run/checkpoint selector后，才允许修改
`long_training_allowed`并启动P5。
