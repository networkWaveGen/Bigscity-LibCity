# FOGS：四帧融合图、显式趋势目标与完整运行时

FOGS 已接入统一 train/evaluate/resume，包含完整四帧图网络、训练区间画像、时间约束 Node2Vec/实际 Gensim 学习图、趋势目标和单一可训练偏置。前置组件见 [commit67 说明](fogs-preprocessing_zh.md)，本页说明后续完整模型交付。

## 模型与输入

标准 nn.Module 的 forward 接收 Tensor 字典，只返回 [B,H,N,O] 预测，不读取 y，也不持有 scaler/logger/device。X 是历史观测，history_features 是从已知历史和训练先验得到的原尺度基线 [B,N,O]；future_features 是真实 UTC 未来时间槽 [B,H,1]，不含未来流量或目标位置值。

保留 First_FC、三组 STSGCL、各时间窗口独立的 STSGCM/GLU 或 ReLU、逐层第二帧池化、扩张门控卷积、时间/空间嵌入及逐预测步输出头。默认三块各 [64,64,64]、首层 64、输出隐藏 128、GLU、mask/时间/空间嵌入开启。实际四帧图和时间卷积每块缩短 3 帧，要求 input_window >= 3*块数+1。旧 strides=3 与固定四帧构造不一致，不保留这个无效开关。

修复原代码把 Conv1d 用于二维卷积核和四维输入的问题，改为对应 Conv2d。每块 max 池化的各层宽度必须相等；不同块之间可以不同，门控残差卷积输出按该块实际宽度配置。输出支持任意预测步 H、目标通道 O、额外历史观测 F，以及 batch=1、单节点；不再按预测长度重排历史或无条件 squeeze。

融合图只在根模型保存一份 buffer，每次前向只计算一次 graph*mask，全部图层显式复用；移除逐层设备复制与重复 mask 计算。保留原全局初始化：多维参数 Xavier normal gain=0.0003，一维 uniform；原 mask 也被此初始化覆盖，因此不会误改为邻接权重初始化。

## 数据与目标语义

模型使用命名 fogs 协议，增加 data.target_mode 和 data.baseline，任务共享的切分、窗口与评估指标不被模型预设偷偷覆盖。默认 input_window 仍是任务的 12，output_window 仍是任务的 2；原参考配置的 12→12 可由用户显式指定，并记录协议偏离。示例显式使用 12→3。

- 时间轴先确定互斥目标窗口；归一化和画像仅使用训练前缀。画像按真实 UTC 星期/时隙、有限非零值分组，支持实际采样间隔，不把行号当时刻、不写死 288、不丢弃训练末尾不足一周的数据。
- 历史基线依次取最近有限非零观测、当天当前及更早时隙的最近非零训练先验、正数常量（data.baseline.constant 默认 5）。只改本次输入副本的最后目标通道，不改原始观测或 y_raw。先验前向查找表按绑定的先验预计算，样本仅查表和查历史；三个集合共享准备结果。
- 原实现截断为第一观测通道；本实现支持 F>O 和多目标。只有前 O 个观测使用目标归一化器，其余观测保留原值。原专用 Dataset 没有使用外部特征开关，本实现明确拒绝外部/打包日历/known_future_columns 配置，时间偏置使用独立的已知未来时隙。
- 输入归一化器属于数据层，类型/统计量写入只读 input_layout。日内拟合先验以 Float32 buffer 随模型保存；应用时先复制到 CPU，再转换计算精度，避免在设备上强制 Float64。独立评估和续训绑定检查点中的先验，防止重新计算的先验悄悄改变预测。

| data.target_mode / model.trend_embedding | 训练目标 | forward 与公共评估 |
| --- | --- | --- |
| trend / false（默认） | L1(预测相对趋势, (原始目标-基线)/基线) | (1+趋势)*原尺度基线，输出原尺度 |
| trend / true | 上述趋势 L1 + L1(偏置, (目标趋势-预测趋势)*基线) | 原尺度趋势还原 + 同一模型偏置 |
| level / false | 反归一化预测与原始目标的 SmoothL1(beta=1) | forward 返回归一化水平预测，公共损失/导出负责反归一化 |

training.loss.name 固定 fogs，训练只排除非有限目标，包含真实零。验证 loss 是原尺度 MAE，使用 training.loss.validation_mask_value（默认 0，可为 null）；公共 MAE/RMSE 按独立的 evaluation.mask_value 聚合。训练损失与验证 loss 的单位和组合不同，已在上述表中说明。

偏置只由模型的 trend_bias_embeddings 持有并优化，使用第一真实预测时隙，按 H×N×O 展开；可用一天实际时隙数，跨午夜也不越界。level 模式不允许 trend_embedding。修复旧执行器另建未训练偏置、y_timeslot_train 错用历史时隙、只按输入 T 处理标签、self.scaler 命名错误，以及 level 模式仍被 Dataset 改写成趋势目标的问题。

## 图拟合、缓存和检查点

默认保留训练周画像 Gaussian 时间相似度、起点约束的 p/q 游走、实际 Gensim skip-gram、移位余弦 top-k/行归一化和四帧融合。图通道默认 0，时间/学习邻居各 10，时间/学习图默认无向，重采样预算 20。图输入可以 binary 或 weighted；切换类型会补齐适用的 FOGS 默认参数，保留新类型的显式覆盖。空间融合块使用对称二值路图，游走可以使用实际权重/方向。

默认拟合 dimensions=128、num_walks=10、walk_length=25、window=10、epochs=10、p=q=1、subsample=0.001。修复旧 workers=0：使用 1 个 worker 保证实际训练与确定性；多 worker 需要关闭 runtime.deterministic。仅未缓存的新训练需要 embeddings 可选组；基础运行不强制安装 Gensim。

原始点缓存与学习图缓存分离，神经网络宽度/预测窗/基线常量变化不重拟合学习图；未来数据变化会使来源缓存失效，但相同训练前缀仍拟合相同图。读取禁止 pickle，检验图 dtype/有限值/主对角/学习图方向/完整四帧块结构和诊断字段；损坏时重建。源文件只检查路径/大小/修改时间，不哈希内容。实际路网边与权重进入输入说明，改变它们后在覆盖检查点权重前拒绝。

训练初始化器通过公共 cached_preprocessing 隔离并恢复 RNG；缓存命中、新训练使用缓存、独立评估和续训均不需要 Gensim 拟合。local_graph、graph_ready、baseline_profile、唯一偏置及所有神经参数进入 best.pt；last.pt 保存完整 Adam、MultiStepLR、AMP、计数、早停、最佳模型和全部 RNG/加载器状态。独立评估不创建训练组件。

## 运行与实际验收

示例保留完整三块、每块三层图操作，显式使用小宽度 4、三个观测/两个目标、4 个真实 ID（含孤立节点）、12→3、可训练偏置，时间/学习邻居均限制为 1。

```text
python <仓库>/tools/make_runtime_fixture.py --directory <示例目录> --model FOGS
python <仓库>/run_model.py train --config <示例目录>/fogs.json --set runtime.exp_id=train
python <仓库>/run_model.py evaluate --config <示例目录>/fogs.json --checkpoint <示例目录>/runs/train/checkpoints/best.pt --set runtime.exp_id=evaluated
python <仓库>/run_model.py train --config <示例目录>/fogs.json --resume <示例目录>/runs/train/checkpoints/last.pt --set training.epochs=3 --set runtime.exp_id=resumed
python <仓库>/run_model.py train --config <示例目录>/fogs.json --set training.epochs=3 --set runtime.exp_id=continuous
```

71 项相关检查通过：40 项模型/生命周期、29 项前置组件和 2 项清单检查。本批新增 40 项模型及 2 项查表补充；旧网络对照使用有实际幅度的受控权重，核对五组完整预测/全部输入与参数梯度，避免微小初始化掩盖深层错误。包含默认深度/宽度、独立有向 GLU/ReLU 公式、不同块宽、多目标/预测窗/额外观测/单样本/单节点/float64/无标签；三种目标的独立损失及全部梯度、NaN/零/全缺失、真实 ID/目标互斥/未来隔离/训练统计、预计算查表不重复扫描、RNG/缓存/损坏结构/实际路网拒绝、检查点先验归属；三种模式/归一化/偏置组合的完整训练、无 Gensim 缓存短训/独立评估/精确续训、单样本尾批及单节点 CPU AMP、Windows spawn。

[实际 CLI](fogs-cli-validation.json) 五条命令通过：预测 [10,3,4,2]，独立预测/指标一致，原尺度 MAE 独立复算约 9.424855；第三轮共 9 次优化器更新，续训与连续训练完整状态逐项相等。原始缓存复用，独立评估不拟合图，续训使用检查点，连续对照复用图缓存。小夹具短训证明功能，未声明论文精度或 FOGS 的 CUDA/MPS 实测认证。完整回归见 [累计报告](remaining-validation.json)。
