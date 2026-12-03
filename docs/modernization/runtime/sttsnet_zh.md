# STTSNet：双周期网格 Transformer

STTSNet 已接入统一 train/evaluate/resume，复用公共 grid_cpt DataBundle、train_loop、评估和安全检查点。新运行时无需 einops；旧数学源码仍保留用于参考对照。

## 输入与网络

forward 只读取 X，返回 `[B,H,N,O]` Tensor，不持有 scaler/logger/device，不读取 y。网格形状、真实节点顺序、特征 F 和目标 O 来自只读元信息，预测步数来自 output_window。

默认采样最近 10 帧和前 4 周同刻，period=0，每段从近到远。有效历史长 14，与任务请求窗口分开记录；grid_cpt 默认预测一步。采样、有效历史和协议偏离写入日志与 runtime_info.json。多步输出头及融合参数覆盖全部 H×O。

保留可选残差卷积、patch 嵌入、位置向量、PreNorm 多头注意力/FFN 残差块、序列/均值池化、预测头与逐格融合。默认保留原 JSON 预设的 patch=8×8、dim=128、depth=2、head=2、MLP=512、drop_prob=0.1、pre_conv=false、shortcut=true、seq_pool=true。网格必须被 patch 整除，小网格需显式缩小 patch。

通道按 **特征→周期时间** 展开，patch 内按 **行→列→通道** 展开。序列池化是 softmax(pool_logits/sqrt(dim))；注意力概率不额外 dropout，保留原投影、嵌入和 FFN dropout。原生 SDPA 与旧显式注意力已核对前向和全部梯度。

F 可以大于 O：全部历史观测进入 Transformer，shortcut 仅累加前 O 个目标通道，再扩展到每个预测步。公共数据层仅归一化前 O 个目标观测，其余观测保留原值。要求正 closeness/trend、period=0；原 x_ext 没有参与网络，现对外部/打包日历/已知未来特征开关明确报错。graph 必须为 none，无需 .rel。

## 保留的目标语义与有意变化

- 原训练/验证损失是归一化尺度 MSE。新配置显式使用 normalized_mse；真实零参与损失，仅排除非有限目标，并保留原始 y_raw 判断。
- 默认 minmax11 仅拟合原始时间轴训练区间，修复旧私有归一化包含验证期的问题。目标窗口互斥，历史允许使用已知前序观测。原始数据不再被私自裁剪为非负值，y_raw 保持原值。
- 公共 MAE/RMSE 和预测导出使用原尺度及 evaluation.mask_value（任务默认 0）；loss/val_loss 为归一化 MSE。跨模型比较使用同一协议的原尺度指标。旧专用 test executor 直接评估归一化数组的行为已更正。
- 保留旧网络 **仅 eval 时对归一化预测做 ReLU**。minmax11 下评估预测下界为训练 min/max 中点；standard 下为训练均值。此行为与训练阶段不同，已显式记录与测试，未擅自替换网络输出函数。
- 修复趋势分支误用 close_head：各支按自身 head 划分，dim 必须整除。
- 删除没有 CLS token 却额外分配的一格位置向量，以及被覆盖的重复 iLayer；保留实际生效的正态融合权重初始化。
- 卷积 BN 对真实单格单样本尾批使用公共安全回退，不补假样本；所有输出保留 batch、时间和目标维。

## 学习率与检查点

默认 Adam lr=0.005、weight_decay=5e-5、800 轮预算、patience=50。新增公共 cosine_factor 调度器，interval=epoch，保留原公式和每组 base_lr 比例：

```text
lr(epoch) = base_lr * (((1 + cos(epoch*pi/T_max))/2) * (1-final_factor) + final_factor)
```

默认 final_factor=0.01，未指定 T_max 时取 training.epochs；此时续训修改 epochs 会被拒绝。显式固定 T_max 后允许增加训练轮数，曲线由固定值决定。超出 T_max 仍按上述原公式计算。示例固定 T_max=3，用于训练两轮后续训至第三轮。

best.pt 是安全 Tensor state_dict，包含节点顺序 buffer；last.pt 保存模型、BN、Adam、调度、AMP、早停、最佳模型和全部 RNG/加载器状态。独立评估不创建优化器或训练记录器。输入身份变化在权重覆盖前拒绝；源文件仅按路径/大小/修改时间校验版本，不哈希内容。

## 运行示例

示例覆盖 1200 小时、3 个观测/2 个目标、2×3 网格、patch=1×3、两层双支、不同头数、小隐藏宽度、预测两步；最近 10 帧和前 4 周的默认历史长度完整保留。相对路径以 sttsnet.json 所在目录为基准。

```text
python <仓库>/tools/make_runtime_fixture.py --directory <示例目录> --model STTSNet
python <仓库>/run_model.py train --config <示例目录>/sttsnet.json --set training.epochs=2 --set runtime.exp_id=train
python <仓库>/run_model.py evaluate --config <示例目录>/sttsnet.json --checkpoint <示例目录>/runs/train/checkpoints/best.pt --set runtime.exp_id=evaluated
python <仓库>/run_model.py train --config <示例目录>/sttsnet.json --resume <示例目录>/runs/train/checkpoints/last.pt --set runtime.exp_id=resumed
python <仓库>/run_model.py train --config <示例目录>/sttsnet.json --set runtime.exp_id=continuous
```

## 实际验收范围

41 项专项和 2 项迁移表检查通过：六组旧完整网络预测/全部输入与参数梯度/BN（含默认宽度/周期、卷积、均值池化、单头、不同头数、eval），独立 patch/池化、特征分组 shortcut、多目标/额外观测/多步/无标签/混批/float64；训练 minmax11/真实 ID/四周和半小时周期/目标互斥/未来隔离/原始缓存；真实零与 NaN 的归一化目标和原尺度指标，两种 scaler 的 Dropout/BN/Adam/调度/最佳模型/早停/全部 RNG 精确续训；原余弦曲线/不同参数组/预算拒绝；真实单格尾批 CPU AMP、Windows spawn；禁止 einops 等可选导入的原生冷前向和反向。

[CLI 记录](sttsnet-cli-validation.json) 的五条命令通过。预测 [239,2,6,2]，独立预测/指标一致；第三轮共 9 次参数更新，续训与连续训练完整状态逐项相等。归一化 MSE 和每步原尺度 MAE 独立复算。训练缓存 miss，评估/续训/连续对照 hit。短训练仅证明功能；STTSNet 的 CUDA/MPS 和真实城市完整精度未认证。
