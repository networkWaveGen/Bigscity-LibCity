# GMAN 原生迁移与检查点内的空间嵌入

GMAN 已接入统一 train/evaluate/resume。保留全空间注意力、因果时间注意力、门控融合、时空嵌入与历史到未来变换注意力、编码/解码残差和预测头 Dropout。forward 只接收 X 与显式整数历史/未来日历，返回 [B,H,N,O]，不读取 y、不持有 scaler/logger/device 或原始邻接矩阵。

## 原问题与修复

旧 GMANDataset 构造时就调用 Node2Vec/Gensim，固定 8 个 worker、未显式稳定随机种子，缓存只靠数据集/参数文件名且写到全局 libcity/cache。图变化和实际节点 ID 未完整约束缓存。模型每次前向从 NumPy 复制 SE，再从 y 读取未来时间；时间槽按 points_per_hour×24 推导，非整小时频率不正确。input_fc 按 output_dim 构造，却可能截取更多历史观测/外部列。one-hot 强制 float32、因果 mask 绑定构造 device，单节点/尾批 BN 会失败。

新数据适配复用整数 CalendarWindows 和完整原子时钟，未来日历独立传入，不与目标混合；日时间槽按实际 time_intervals 推导，要求为一天的正整数约数，默认不包含星期嵌入，也可通过 model.params.add_day_in_week 启用。输入宽度为全部历史数值列，输出宽度为元数据 output_dim；历史 NaN 补零、原始 NaN/0 目标、互斥目标窗口和训练区间 scaler 均复用公共规则。

GMAN 的 FC 保留原 Conv2d → 仅在激活层启用的 BN(eps=1e-3) → ReLU 顺序，无激活层不添加 BN；门控空间投影无 bias、时间投影有 bias。K 条独立头轴与每头 D/K 宽度通过公共 reshape 助手管理，标准 SDPA 保留空间全连接、时间下三角和变换注意力的方向/缩放，避免按 batch 拼头及逐批构造重复大 mask。两次预测头 Dropout 默认 0.1；所有 BN 复用单统计值回退。关闭 batch_norm 或 temporal_causal 时有显式参数，默认保留两者。

## 空间嵌入生命周期

空间向量 SE 与 spatial_ready 注册为模型 buffer。新训练构造后尚未准备 SE，直接前向会明确报错；训练初始化器在首个神经网络 epoch 前拟合或复用 Node2Vec，然后调用公共 train_loop。它仅从给定静态路图构造带权有向游走，不接触交通观测或未来目标；原 p=2、q=1、skip-gram/negative sampling 保持。节点按真实 geo_id 的矩阵位置映射到内部词元，包含孤立节点；孤立节点缺少上下文，其向量仅保留 Gensim 初始化，诊断明确记录。

复用公共 WalkCorpus 的有界 alias 缓存和可重放流，不把全部游走存进列表；使用 Gensim>=4.4,<5，固定词元初始化散列与独立种子。默认 workers=1；需要多个 worker 时须显式 runtime.deterministic=false。初始化前后恢复实验的 Python/NumPy/Torch/设备 RNG，保证嵌入缓存命中与首次拟合不会改变神经网络 Dropout 轨迹。

嵌入缓存使用安全 NPZ（allow_pickle=false）及原子替换，保存向量、后端版本和诊断。按图配置、嵌入参数、种子隔离，仅用 config.json/.geo/.rel 的路径、大小和修改时间失效；不哈希源文件内容。交通窗口、训练 batch 和 .dyna 观测变化不要求重拟合静态嵌入；损坏形状/非有限向量会重建。原始点缓存仍独立复用。实际图边/权重/节点 ID 与生成参数进入只读输入定义，改变静态图后会在覆盖 SE 前拒绝不匹配的推理权重。

best.pt/last.pt 都包含 SE 和就绪标记。独立评估直接从安全权重恢复，不创建优化器或训练产物；完整续训恢复 SE、BN、Dropout RNG、优化器/调度器/早停等状态。两者均不调用 Gensim，也不依赖旧嵌入缓存存在。新训练的嵌入缓存命中时也不导入 Gensim；仅首次或缓存失效的拟合需要 embeddings 可选组。Gensim 预处理本身完成后原子保存缓存，神经网络训练支持从最近完整 epoch 的 last.pt 恢复，不保存/加载 Gensim pickle。

训练初始化诊断写入 training/spatial-embedding.json，并同步到 runtime_info.json 的 split.spatial_embedding_preprocessing；公共入口在运行完成后刷新运行摘要。首次通常为 miss、缓存复用为 hit，神经网络续训为 checkpoint。缓存开关关闭时每次新训练都会重新拟合，独立评估/续训仍使用权重内 SE。

## 配置与使用

默认 L=5、K=8、D=64、bn_decay=0.1，启用 BN 与因果时间注意力。data.graph.spatial_embedding 默认 dimensions=64、p=2、q=1、num_walks=100、walk_length=80、window_size=10、epochs=1000、workers=1、subsample=0.001。保留原 1000 轮嵌入预算，首次拟合可能较慢，可显式调整；发布示例缩小预算。嵌入 dimensions 与模型隐藏 D 独立，SE_fc 显式完成投影。

默认神经网络 100 轮、batch_size=4、Adam 0.001，原尺度 masked_mse(0)，验证后 Plateau(factor=0.7,patience=5)、早停 10。共享任务切分/窗口/指标不被预设覆盖。data.features.time_in_day/day_in_week/known_future_columns 必须关闭，专用整数日历直接提供未来已知时刻；load_external 可用于历史外部观测。图可按公共 binary/weighted/distance/inverse_distance 配置，spatial_embedding 参数独立于原始数组缓存。

```powershell
python -m pip install -e ".[embeddings]"
python tools/make_runtime_fixture.py --directory ../gman-demo --model GMAN
python run_model.py train --config ../gman-demo/gman.json --set runtime.exp_id=train
python run_model.py evaluate --config ../gman-demo/gman.json --checkpoint ../gman-demo/runs/train/checkpoints/best.pt --set runtime.exp_id=evaluate
python run_model.py train --config ../gman-demo/gman.json --resume ../gman-demo/runs/train/checkpoints/last.pt --set training.epochs=3 --set runtime.exp_id=resumed
```

示例使用 60 小时、4 个真实 ID 节点（有向环与孤立节点）、3 个历史数值/2 个目标和实际 24 槽日历，5 步历史预测 3 步。小网络 L=1、K=3、D=6，空间向量 4 维，Node2Vec 为每节点 3 条 8 步游走、窗口 2、2 轮、关闭词频下采样，便于验证真实拟合。空间嵌入只在训练前准备，不改变标准神经网络参数更新语义。

## 验证与范围

新增 28 项专项，四组原网络预测/全部参数及输入梯度/BN 对照（默认五层、星期开关、多目标、显式非因果、单节点），独立逐头时间因果公式/未来梯度/样本隔离，Node2Vec 游走与直接 Gensim 数值一致，拟合 RNG 隔离/缓存复用/观测变化不重拟合/参数变化复用原始缓存/损坏重建，两种 scaler 的实际训练与禁止 Gensim 导入的冷缓存评估/精确续训，Dropout/BN/Adam/metric 调度/早停/最佳模型/RNG/加载器逐项相等，独立嵌入宽度/静态所有权/无标签无 RNG，图权重变化拒绝，CPU AMP/无 BN/真实单样本尾批、Windows spawn 和 14 类配置错误。SSTBAN/配置相关合计 75 项通过，完整回归 **1455 passed，0 failed，0 errors，0 skipped**，见 [汇总](remaining-validation.json)。

实际仓库外四条命令通过，预测 [10,3,4,2]，独立预测/指标一致，第三轮累计 9 次更新、原始缓存 miss/hit/hit；嵌入首次拟合、评估不重拟合、续训从 checkpoint 恢复。原尺度 masked MSE 复算约 50.335180，与评估一致，见 [CLI](gman-cli-validation.json)。本批依据 LibCity 的 PyTorch 计算及[作者项目](https://github.com/zhengchuanpan/GMAN)接入，未宣称真实城市论文精度或 CUDA/MPS 全模型认证；空间/时间注意力的平方成本保留。
