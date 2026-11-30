# P6 仿真推理接口

本页记录旧世界坐标接口。以初始骨盆为固定参考系的拖点目标接口见[正式合同](FORMAL_MIGRATION_ZH.md)，此处两份导出尚未按该接口验收。

训练、拖点指令和指标定义以[初始骨盆坐标合同](INITIAL_PELVIS_CONTRACT_ZH.md)为准。

artifacts/p6/prior_011000.ts 和 prior_012820.ts 可用 torch.jit.load(path, map_location=device).eval() 加载。在 torch.inference_mode() 下按下表顺序调用，50 Hz。外部需要提供状态估计、正运动学和传感器历史。

|输入|形状|含义|
|---|---|---|
|current|B×144|45 维 FK、68 维本体感知、31 维上步动作，遵循 sensor_contract|
|history|B×5×145|训练时的历史特征，滞后 8、4、3、2、1 步|
|robot_xyz, robot_rotation|B×5×3，B×5×3×3|当前五点的世界位置（米）和旋转矩阵|
|robot_ground|B×1|当前机器人 14 个跟踪刚体中心的最低世界高度（米）|
|target_xyz, target_rotation|B×5×5×3，B×5×5×3×3|按时间槽、身体点排列的世界位置和旋转矩阵|
|target_ground|B×5×1|命令源独立提供的目标地面高度，平地评估取零|
|visible|B×5×5|每个时间槽各点的位置和姿态是否可见|
|times|B×5|各槽距当前时刻的秒数|
|calibration|B×31|按训练关节顺序给定的关节校准偏移（弧度）|

除 visible 为 bool 外均为 float32。五点顺序为骨盆、左腕、右腕、左踝、右踝。返回 (raw, qdes)，均为 B×31，qdes 为已校准、限幅的关节目标角（弧度）。训练关节顺序及限位由 config/contract.json 的 action_contract 引用及其 SHA-256 锁定。此次只验证了 MJLab 仿真，29 维冻结头部仅作对照。

通过 PYTHONPATH=src python -m h2_metatron.p6_validate artifacts/p6 heldout 复现留出测试，train 切换至训练集，--randomized 打开物理随机化。已有完整分组文件会跳过。export_parity.json 使用一致的高度输入单独核对序列化前后的数值误差。P6 闭环测试使用命令给出的平地高度，与 P5 使用完整参考估算高度的评估有所区别。
