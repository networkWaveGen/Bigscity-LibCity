# DSTAGNN 新运行时

DSTAGNN 已接入原生模型、点数据适配、训练前缀运输图初始化和公共训练循环。前置图算法与有意修订见 [构图说明](dstagnn-graphs_zh.md)；本页说明完整模型的计算、配置及实际验收范围。

## 网络与原实现的关系

保留默认四个时空块、时间残差注意力、空间注意力、K 阶注意力图卷积、每块 3/5/7 三支门控时间卷积、跨块拼接及 128 维预测头。默认 K=3、图/时间宽度 32、空间嵌入 512、注意力宽度 32 和三个时间头；Dropout 保持 .05。参数初始化分布仍为多维 Xavier uniform、一维 uniform；删除无效参数后不宣称相同种子产生与旧代码完全相同的初始权重。

时间注意力保留旧代码实际使用的 **查询时间轴归一化**（原 B,F,H,T,T 的 dim=3）；空间注意力保留按源节点的列归一化，再按原方向进行图传播。不能把这两处都换成末轴 softmax 并称为等价迁移。空间 softmax/加权支持对全部时间共享，新实现每块每阶只计算一次，时间传播批量计算，避免逐时间步重复计算相同注意力。

旧前向临时创建的 LayerNorm 没有注册或训练，其仿射始终为 1/0。现在使用无仿射的 `F.layer_norm` 保留有效计算，支持 float64 和设备迁移；未把它改成额外可训练参数。删除未使用的后续块时间嵌入、残差卷积和池化模块；图、相关矩阵和谱支持只在根模型保存一份 buffer。

修复以下有效范围之外的旧维度问题：

- 输入特征维度来自元数据，后续块使用真实时间卷积输出宽度，避免 `初始特征数 × 隐层宽度` 的错误 reshape。跨块时间分数的特征数不同时取前一块特征均值再广播；默认单特征到隐层的广播保持原计算。
- 支持图卷积与时间卷积不同宽度；仅在确需相加时设置显式投影，保留原先按输入特征数选择内外残差的规则。
- 预测头支持独立 H 和多目标 O，输出始终为 `[B,H,N,O]`，不无条件 squeeze。保留全部三支 GTU，因此历史长度必须至少 7。
- 矩阵 Chebyshev 递推是 commit69 的明确算法修正，与旧逐元素递推不逐值相同；参考对照只修正这一处谱支持和动态 LayerNorm 的 dtype。

`forward(dict)` 仅使用 `X`，只返回 Tensor，不持有 scaler、logger、device 或训练标签。额外观测、历史日历和历史 `.ext` 可以进入 X；没有已知未来特征融合分支，显式非空 `known_future_columns` 会在读数据前拒绝。公共数据层生成的未来日历不被网络读取。

## 数据、运输图和检查点

默认 `data.graph.name=none` 对应原 AG 模式，不要求 `.rel`；`binary` 或 `weighted` 对应原 G 模式，使用真实预定义路图的谱支持。两种模式仍需要训练前缀拟合的相关图 R。`data.graph.transport` 默认 `period_steps=0, channel=0, sparsity=.01, constraint_budget=1000000`；0 周期按实际采样间隔推导一天，完整 UTC 周期必须存在。通道只能选择原始领先目标观测。

运输图只读取切分点之前的原始目标观测，包含有效零值并明确处理缺测。A/R 的独立安全 NPZ 缓存不依赖网络宽度、K、预测/历史窗口和种子；G 模式切换不重新拟合相同 A/R；K 改变只重新生成谱支持。缓存检查二值 dtype、维度、每行邻居数量、R 支持范围及周期/求解诊断，损坏时重建。源文件只检查路径、大小和修改时间，不做内容哈希。

只有未缓存的新训练调用实际运输求解器。缓存短训、独立评估和续训不导入或调用 `scipy.optimize`；常数成本与单点运输有精确解析路径。默认小图的 `floor(N*.01)` 可以为零，空图谱支持有有限定义，不悄悄增加邻居。具体求解容差、零流量、二值 R 和内存边界见前置说明。

根模型的 `basis_adjacency`、`transport_adjacency`、`relevance`、`cheb_support`、`graph_ready` 随 best.pt 安全权重保存；last.pt 还保存公共优化器、调度、早停、最佳模型、进度和 RNG/加载器状态。初始化器隔离拟合的 RNG，恢复时不重拟合图。真实 node_ids 和 G 模式实际边/权重写入输入说明；改变路网含义后，在覆盖权重之前拒绝加载。

## 训练目标与共享协议

默认保留 Adam、lr=.0001、100 epochs、禁用早停、不启用学习率衰减。使用原尺度 `huber(delta=1)`，与原 SmoothL1(beta=1) 相同；训练和验证 loss 包含真实零值，只排除非有限目标。公共 MAE/RMSE 使用独立的 `evaluation.mask_value`，默认排除零；因此 loss 与公开指标的样本掩码可能不同。

归一化仅拟合训练区间，历史输入缺失值在归一化前补原始零，`y_raw` 保持原值；目标窗口时间互斥、允许历史跨切分边界。默认不覆写共享的 12→2、.6/.2/.2 切分和评估口径；需要原论文窗口时必须由用户显式设置。

## 运行与实际验证

示例使用 120 小时数据、四个真实且打乱的节点 ID、三个观测/两个目标、12→3，保留四块和每块全部三支 GTU，仅缩小宽度。示例显式 `.5` 稀疏度以获得非空图；默认 `.01` 小图零邻居另有验证。

```text
python <仓库>/tools/make_runtime_fixture.py --directory <示例目录> --model DSTAGNN
python <仓库>/run_model.py train --config <示例目录>/dstagnn.json --set runtime.exp_id=train
python <仓库>/run_model.py evaluate --config <示例目录>/dstagnn.json --checkpoint <示例目录>/runs/train/checkpoints/best.pt --set runtime.exp_id=evaluated
python <仓库>/run_model.py train --config <示例目录>/dstagnn.json --resume <示例目录>/runs/train/checkpoints/last.pt --set training.epochs=3 --set runtime.exp_id=resumed
python <仓库>/run_model.py train --config <示例目录>/dstagnn.json --set training.epochs=3 --set runtime.exp_id=continuous
```

**107 项相关检查通过**：56 项模型/数据/生命周期，49 项前置图和 2 项清单。六组有实际幅度的旧完整网络预测/全部有效梯度（含默认四块/32/512），独立查询轴时间注意力与跨特征残差、列空间归一化/有向传播和全部梯度；多目标、多观测、不同宽度、单节点/单样本、短历史、K=1、float64、无标签/批次隔离；物理完整周期、真实 ID、切分互斥、未来隔离、NaN/零目标和原尺度 SmoothL1 梯度；跨窗口/宽度/K/种子/G 选择的缓存复用、真实拟合参数失效、六种结构/诊断损坏重建和路网身份保护；两种 scaler/AG-G 组合的完整训练、禁止求解器导入后的缓存训练、独立评估和 Dropout/Adam/StepLR 精确恢复，以及真实单样本尾批/单节点 CPU AMP、Windows spawn 和默认完整网络。

[五条实际 CLI](dstagnn-cli-validation.json) 从仓库外执行通过：初训实际进行六次 LP，预测 `[22,3,4,2]`，独立预测/指标一致；原尺度 SmoothL1 复算约 **12.492161**，公开逐步 MAE/RMSE 独立核对。第三轮 24 次更新，续训与连续训练的模型、优化器、调度、AMP、计数、早停、最佳模型和全部 RNG/加载器状态逐项相同；独立评估不创建训练产物。

小夹具短跑用于功能和恢复验收，不宣称论文精度或 DSTAGNN 的 CUDA/MPS 实测认证。完整累计回归见 [机器报告](remaining-validation.json)。
