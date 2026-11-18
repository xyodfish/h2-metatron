# H2 Metatron P2 模型与 Loss 合同

本实现逐项对应固定 ProtoMotions commit
`13de0cccd06f53ce5c9cf9ec7d1932c7da73610f`。用于对齐的官方文件及 SHA256
保存在 `config/official_source_hashes.json`，不跟随上游 `main` 漂移。

## Prior

- current、history、global、local、style、velocity 分别编码成 1024D token；
- current 1 token、history 5 token、global 5 token、local 5 token、pooled style 1
  token、velocity 1 token，共 18 token；
- goal value 归一化，mask 与 time-to-go 不归一化；
- style 五帧先分别编码，再对可见帧 masked mean；
- Transformer 为 1024D、6 层、4 头、FFN 4096、SiLU、dropout 0，读取第一个
  current token 的输出；
- prior mean/logvar 各使用 `1024 -> 512 -> 256 -> 128 -> 64` MLP。

## Posterior 与共享 Decoder

- posterior 输入为 P1 固定的 2560D privileged tensor；
- posterior trunk 为三层 1024 SiLU，输出 residual mean 与 posterior logvar；
- `privileged_mu = prior_mu + encoder_mu`；
- prior 与 posterior 使用同一份 episode noise；
- Gaussian sample 之后投影到 64D unit sphere，零向量确定性回退为第一维 1；
- latent 经 `64 -> 512 -> 256 -> 128 -> 64` 得到 solution feature；
- solution feature 与 144D current sensor 进入唯一共享的三层 1024 decoder，输出
  31D raw action；训练阶段不做 29D 投影。

## Loss

- posterior raw action 对 frozen Teacher 31D raw action 做 MSE；
- residual posterior 对 learned prior 做解析 Gaussian KL；
- KL 系数从 epoch 500 的 `1e-4` 线性到 epoch 2000 的 `1e-2`，包含端点并循环；
- prior mean 单位范数 penalty 系数 `0.001`；
- 当前 posterior action 对上一有效 step 的 stop-gradient target，系数 `0.05`；
- 当前 posterior solution feature 对上一有效 step 的 stop-gradient target，系数
  `0.001`；跨 reset pair 无效。

## 验证证据

- 生产配置可实例化：`106,108,639` 个 trainable parameters；
- 生产配置确认为 6 层 Transformer、2560D posterior、31D action；
- 小型同构配置完成 prior-only、posterior 和完整 loss backward；
- prior、Transformer、posterior、residual head、solution encoder、共享 decoder 均有
  非空且有限梯度；
- P0–P2 当前共 24 项测试通过。

这证明 P2 的结构和确定性数学合同成立，不证明 MJLab 闭环、Teacher action 对齐或长训
已经可用；这些属于 P3/P4 门禁。
