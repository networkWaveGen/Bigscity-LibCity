# 旧依赖与模型后续迁移登记

本表依据当前源码与 pyproject.toml 登记替代步骤与已完成结果，不要求运行基础预测模型时安装其他模型的可选依赖。全模型逐项状态在 [model-migration.csv](model-migration.csv)。

| 模型/组件 | 当前源码依赖 | 具体处理步骤与验收门槛 |
| --- | --- | --- |
| GeoSAN | 原 TorchText Field 与 NLTK 已移除，geosan 可选组已删除 | 已用标准库词频表、固定 PAD=0/词频降序/词典序同频规则、字符串滑窗与 pad_sequence 替代。静态 POI 建词表，训练访问统计隔离；修复经纬度和 KNN 弧度、有限候选/访问耗尽回退，保留加权二元目标。已接入原生模型、采样 step 与公共训练，覆盖四种旧有效前向/梯度、采样分布、全词表排名、精确续训；显式阻止 TorchText/NLTK 导入后实际短训通过。具体协议差异见 models_zh.md。 |
| Node2Vec、DeepWalk | embeddings 组的 gensim>=4.4,<5（NumPy 2 兼容） | 已接入独立外部训练回调，保留 Gensim skip-gram 后端；稀疏游走/有界缓存/流式语料，安全 Tensor 向量权重与真实 node_ids。完成固定游走、Gensim 直接数值对照、跨进程确定性及实际 CLI；无需 PyTorch 优化器，独立评估不导入 Gensim。不声明验证/调参/完整续训能力，不保存或加载 Gensim pickle。 |
| GeomGCN | 新运行时已移除 DGL 依赖，旧数学源码作为参考保留 | 原生 PyTorch 边分区消息聚合、完整有向入度归一化与静态 buffer；保留 LibCity 的两分区属性自编码器，不新增论文的几何邻域预处理。修复诱导子图混边、结果未写回及非默认拼接维度。已覆盖独立稠密公式/全部梯度、16 种合并设置、完整训练/评估/精确续训、稀疏图、空图与 CPU AMP；实际阻止 DGL 导入后完成生命周期。 |
| STMGAT | 新运行时已移除 DGL，旧源码保留参考 | 原生有向入邻域 softmax/index_add、单份边 buffer、逐头 ELU 后平均与连续两层 GAT；默认宽度、独立公式/全部梯度、修正旧时间网络、长历史/多目标、精确续训均已验收。禁止 DGL 导入后的 CPU AMP 和未安装 DGL 环境的四条 CLI 通过，见 stmgat_zh.md。 |
| GMAN | embeddings 组，仅新训练的冷空间拟合 | 确定性 Node2Vec 流式游走与安全 NPZ 缓存；SE buffer 随 best/last 保存。缓存命中、独立评估和神经网络续训不导入 Gensim；首次拟合用 NumPy-2 兼容 Gensim>=4.4,<5。直接后端数值/缓存/RNG 隔离、禁止 Gensim 导入的冷评估/精确恢复与实际 CLI 均已验证，见 gman_zh.md。 |
| DMVSTNet | dtw 组，仅新训练的冷 FastDTW 拟合 | 已接入完整网格模型与公共生命周期；训练区间周期、归一化 LINE 概率、有界负采样和安全缓存见 semantic-preprocessing_zh.md。向量/就绪标记随检查点保存，缓存命中、独立评估与神经网络续训无需 FastDTW；显式 exact 后端的冷训练也不导入 FastDTW。两种 scaler 的精确恢复和实际 CLI 已验证，见 dmvstnet_zh.md。 |
| STAGGCN | dtw 组，仅启用语义分支且未缓存的新近似拟合 | 已用原生 PyTorch 实现入邻域注意力，修复旧未定义 scatter/边二次索引/批次边错位，无需 torch_scatter/PyG。训练区间 DTW 图随安全权重保存，关闭语义分支、exact 冷拟合、缓存命中、独立评估和神经网络续训不导入 FastDTW。完整生命周期和实际 CLI 通过，见 staggcn_zh.md。 |
| FOGS | embeddings 组，仅未缓存新训练的实际 skip-gram 拟合需要 Gensim | 已完成完整四帧网络、趋势/偏置或水平目标、数据与生命周期。图和日内先验随权重保存，缓存短训、独立评估及续训无需 Gensim；40 项模型、29 项前置及 2 项清单检查通过，五条实际 CLI 与连续/续训完整状态一致。旧组件范围见 fogs-preprocessing_zh.md，当前模型见 fogs_zh.md。 |
| DSTAGNN | SciPy 优化器仅未缓存新训练的非平凡运输问题按需加载 | 已完成完整四块/三支 GTU 网络、点数据、真实运输初始化与公共训练。A/R 和谱支持随安全权重保存，缓存短训/独立评估/续训不导入求解器。107 项相关、两种归一化/AG-G 精确续训及五条实际 CLI 通过；查询轴时间注意力保留，矩阵递推修正单独说明，见 dstagnn_zh.md。 |
| STWave | dtw 与 wavelet>=1.8,<2 可选组，仅未缓存冷拟合需要对应后端 | 已完成完整双频网络、数据/独立缓存/安全静态 buffer 与双目标公共训练；55 项模型、61 项前置及 2 项清单检查通过，五条实际 CLI 与完整状态精确续训通过。缓存新训练、关闭缓存的独立评估/续训无需 PyWavelets、FastDTW 或求谱；未缓存 exact 后端不导入 FastDTW。明确谱/邻居/裁剪修订及 O(L²) 取舍见 stwave_zh.md。 |
| PDFormer | pdformer 组的 fastdtw==0.3.4、tslearn>=0.10,<0.11；仅未缓存的新训练拟合需要 | 已接入完整三路注意力、真实模式传播、显式课程/翻转和四份独立缓存。新增 57 项、相关 166 项及五条实际 CLI 通过；模式/位置/掩码随安全权重保存，冷缓存或关闭缓存的评估/续训无需 tslearn、Numba、FastDTW 或求谱。真实 KShape/Soft-DTW 保留，空簇明确拒绝，核心依赖不降级；见 pdformer_zh.md，前置验收保留在 pdformer-preprocessing_zh.md。 |
| STGODE | ode 组负责实际积分；dtw 组仅语义图冷近似拟合 | 已保留真实 torchdiffeq 求解，隔离环境验证 0.2.5 的 Euler/RK4/dopri5、独立矩阵解/全部梯度、工作 FP32、完整短训与精确恢复。图随安全权重保存，评估/续训无需 FastDTW；默认与显式非空语义图的七条 CLI 通过。未用简化公式替代求解器，见 stgode_zh.md。 |
| STGNCDE | ode 组的真实 torchdiffeq；训练/评估/续训均需要 | 完整双向量场、自然样条和自适应图已接入；保留默认实际 adjoint RK4，控制系数显式支持输入梯度，另有直接求导/Euler/dopri5。43 项新增、74 项含样条和五条 CLI 通过；构造/导入仍懒加载，缺少后端明确报错，不用简化公式替代求解器，见 stgncde_zh.md。 |
| STTSNet | 新运行时已移除 einops，旧数学源码保留参考 | 原生 patch、SDPA 与特征/周期分组，完整双支网络及公共训练接入；六组旧前向/全部梯度/BN、归一化 MSE、训练区间归一化、精确续训、单格尾批 CPU AMP/spawn 与五条 CLI 通过。禁止 einops 导入的冷前向/反向通过，见 sttsnet_zh.md。 |
| MultiSPANS | multispans 组仅 Infomap>=2.16,<3，未缓存且启用社区的新训练需要 | 已完成完整多尺度网络、独立静态缓存、检查点及公共生命周期；原生路径无需 PyG/einops，已从该组移除。121 项相关检查与五条 CLI 通过；冷评估/缓存训练/精确恢复无需后端或求谱，谱与空行修订见 multispans_zh.md。 |
| 旧 Hyperopt/Ray 管线 | 旧 Executor 与 tuning.py | 新 run_hyper.py 已使用统一运行时和标准库有限搜索。旧内部接口及 tune 依赖别名已在阶段五删除；后端选型仍留在后续讨论，不添加新的调参框架。 |

37 个特殊交通 Dataset 的深度整理、Common 变体合并、多机多卡、LLM 与分发形式继续按方案延后。阶段四按五类任务的代表组合验收，CSV 的 pending 条目明确不是“新运行时已支持”。
