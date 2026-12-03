# MultiSPANS 新运行时

MultiSPANS 已接入原生模型、点数据、真实静态图初始化与公共训练循环。使用 LibCity 实际的 Infomap 层级路径；不把它宣称为完整复现论文全部结构熵机制。谱视图和层级组件的修订见 [前置说明](multispans-preprocessing_zh.md)。

## 保留的有效网络

默认嵌入宽度 64、三个 ST 层、八个注意力头；时间核 1/2/3/6、stride=1，保留 0～3 跳的图特征拼接、alpha=0 和 tanh。复制填充继续使用原 Python `round` 的左右分配，隐藏时间长度为 ceil(T/stride)。图传播方向仍为原 `bntc,nm->bmtc`，采用一次准备的行归一化 A+I，不在每次前向从 NumPy 搬运邻接矩阵。

保留时间→空间 Transformer 的顺序，以及原查询的位置注入：时间 Transformer 的 query=x+npe，空间 Transformer 的 query=x1+tpe，key/value 不额外加位置。默认 attention scale 是 1/sqrt(embed_dim)，不是 head_dim；lsa 的可学习初值仍为 1/sqrt(head_dim)。保留各层查询残差、postnorm、4 倍宽 FFN、所有有效 Dropout、ST 层外残差与 skip 求和。空间注意力保持 O(B*T*H*N²) 的稠密计算，真实数据的大规模吞吐留待测量。

skip_conv_flag/residual_conv_flag 可分别开启；默认均关闭，和原模型预设相同。删除原 STpatch 中从未调用的 Norm、最后一层输出不再消费的外层 residual_conv、未使用的日嵌入及禁用日历时的时间嵌入。这些删除有逐参数梯度对照，不把未使用参数算作已验证的计算。

保留转置时间卷积→tanh→时间 Linear→特征 Linear 的预测头。按实际 H/隐藏长度计算上采样和精确裁剪，支持 H 大于隐藏时间长度、不同 stride、多观测/多目标、单节点/单时刻和 batch=1。输出始终为 `[B,H,N,O]`。BatchNorm 使用公共真实单值回退；普通批次的输出、梯度及运行统计与原 BN 对照。也支持 LayerNorm。

## 注意力与位置修复

可见掩码仍为 True，不改成相反含义。FP16/BF16 注意力矩阵运算使用 FP32；屏蔽在温度缩放后执行，避免 lsa 变为负数时重新放开被屏蔽的键，也避免对无穷掩码求温度梯度。完全没有可见键的局部行，权重和 value 上下文为零；不沿用旧有限哨兵带来的均匀全图泄漏。输出投影的正常 bias 仍保留。非掩码位置的 NaN 不会被静默清零。

空间位置支持实际旧路径中的 laplacian/centrality。原始谱基固定为 buffer，投影 Linear 保持可训练；中央度的两个 lookup 保持可训练并补齐尾部孤立节点。重复谱、方向、缺失谱列等有意数值修订沿用前置说明，不宣称与错误旧值逐位相同。

时间位置支持原有 null、zero/zeros、normal/gauss、uniform、lin1d/exp1d、lin2d/exp2d、sincos；保持有效旧数值与可学习开关，补齐奇数宽度、常量及单元素的有限定义，去掉初始化打印。冻结表使用 buffer，可学习表使用 Parameter。

普通 forward 只返回预测 Tensor，不读取 y，不持有 scaler/logger/device，不写文件。原 sstore_attn 的前向文件输出替换为显式纯方法 `forward_with_attention(batch)`，返回预测和每层空间 scores/weights，布局 B,Q,K,T,H；模块不保留这些批次张量。无效的 block_forward_mode（原代码只实现 0）、未生效的 Spe_learnable 不再作为预设参数；目标维度从数据元信息取得，不能用 outfeat_dim 覆写标签含义。

## 明确的历史日历与数据语义

`data.features.calendar_embedding=true` 启用整数历史 `history_features[B,T,2]`，列为 UTC 星期/时隙。当前网络保留原实际使用的时间 lookup，星期没有另建原先未使用的 lookup；需要星期观测时可显式使用公共 day_in_week 特征。时隙数由实际采样间隔推导，嵌入宽度为 embed_dim，按 i*conv_stride 选择每个 patch 的时刻，修复原固定 288×64 和 stride>1 的长度错误。

历史观测、历史 .ext、公共打包时间特征均按元信息明确计入 X，不再盲目减掉最后八列。`load_external` 仅表示加载历史 .ext；不作为模型日历开关。没有已知未来融合支路，非空 known_future_columns 在读数据前拒绝。日历只从历史时间轴取，不读取未来标签。

使用公共有限点适配：输入 NaN 在归一化前补原始零，归一化仅拟合训练区间，y_raw 不变，目标窗口时间互斥。默认原尺度 masked_mae 包含所有有限且非零目标，公开 MAE/RMSE 使用独立评估配置。保留公共 12→2、.6/.2/.2 和评估口径；原通用执行器的 Adam/.01/100 epochs/禁早停作为训练默认，示例显式使用 .001。

## 静态缓存、检查点与依赖

社区标签和谱基使用两个独立的安全 NPZ 缓存；只依赖实际路网配置、geo/rel/config 的路径/大小/mtime。更换网络宽度、头数、窗口、stride、实验种子和未来观测不重拟合；社区 seed/trials 变化只重拟合社区，谱 rank 变化只重拟合谱。标签缓存校验完整分区、细化关系、规范编号和诊断；谱缓存校验 dtype/维度、孤立/不足补零、正特征值、正交性、特征方程和诊断，校验不重新求特征分解。来源不做内容哈希。

根模型只持有一份传播支持、完整度数、固定谱基和各头可见掩码，连同 static_ready 随 best.pt 保存；last.pt 保存公共优化器、调度、BN、最佳模型、早停、全部 RNG/加载器及进度。可变深度标签留在预处理缓存，模型权重保存固定 N×N×H 掩码。实际路网边和权重进入输入说明，在覆盖权重前拒绝改变路网含义的加载。

只有未缓存、非空网络且启用社区的新训练需要 `infomap>=2.16,<3`。缓存训练、独立评估和续训不导入 Infomap、不重求谱；关闭掩码且使用 centrality 时两类重预处理都不需要。原生实现无需 PyG/einops，multispans 可选组现仅保留 Infomap；其他模型的 transformer 组不受此影响。

## 示例与实际验收

发布示例保留三层、四核、三跳，显式小宽度 16/四头、stride=2、skip/residual、小时级日历嵌入，三个观测/两个目标、四个真实 ID（含孤立节点），12→3。

```text
python <仓库>/tools/make_runtime_fixture.py --directory <示例目录> --model MultiSPANS
python <仓库>/run_model.py train --config <示例目录>/multispans.json --set runtime.exp_id=train
python <仓库>/run_model.py evaluate --config <示例目录>/multispans.json --checkpoint <示例目录>/runs/train/checkpoints/best.pt --set runtime.exp_id=evaluated
python <仓库>/run_model.py train --config <示例目录>/multispans.json --resume <示例目录>/runs/train/checkpoints/last.pt --set training.epochs=3 --set runtime.exp_id=resumed
python <仓库>/run_model.py train --config <示例目录>/multispans.json --set training.epochs=3 --set runtime.exp_id=continuous
```

**121 项相关检查通过**：79 项模型/数据/生命周期、40 项前置图、2 项清单。八组有实际幅度的旧完整网络对照（统一已验证的静态输入）：默认 64/三层/八头、skip/residual、无 GC、stride/长预测、LayerNorm/可学习时间位置、lsa、日历；全部有效输入/参数梯度和 BN 统计。独立多核填充/方向/多跳/全部梯度、S/T 注意力/缩放/空行及负/零温度梯度、四种转置卷积裁剪、原位置值/奇数/单值、无标签/批次隔离和无文件副作用；真实日历 patch 索引、历史 .ext、真实 ID/零值/互斥、独立缓存复用/损坏/参数失效和路网保护；两种 scaler/空间位置的 Dropout/Adam/StepLR 精确恢复，冷进程阻止 Infomap/PyG/einops 后的评估、缓存训练和续训，真实尾批及单节点单时刻 CPU AMP、Windows spawn 与默认完整网络。

[五条实际 CLI](multispans-cli-validation.json) 通过：初训实际 Infomap，预测 `[10,3,4,2]`，独立预测/指标相同，原尺度 masked MAE 复算约 **6.392884**，逐步 MAE/RMSE 独立核对；第三轮九次更新，连续/续训全部有效状态逐项相同，评估没有训练产物。小夹具用于功能验收，不宣称论文精度或 MultiSPANS 的 CUDA/MPS 实测认证。累计完整回归见 [报告](remaining-validation.json)。
