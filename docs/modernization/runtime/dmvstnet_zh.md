# DMVSTNet 完整网格迁移与训练区间语义向量

DMVSTNet 已接入统一 train/evaluate/resume。模型为标准 nn.Module，保留三层局部 CNN、局部投影、LSTM、LINE 语义向量投影与输出层；forward 只返回 [B,H,N,O]，不持有 scaler/logger/device，不读取 y，不在构造或推理期间训练嵌入。

## 原问题与修复

旧网格循环使用 range(padding,H-padding)，对边界不输出；取块位置相对输出又偏移 padding，小网格可能全为零。新实现依据 .geo 的真实 row_id/column_id 把任意 geo_id 顺序映射到完整矩形，零填充后对每个实际单元提取居中的局部块，再恢复原节点顺序。local_image_size 必须为正奇数，包含单格/单帧和比图更大的局部块。

训练 CNN 保留逐物理单元、行优先的 BatchNorm 统计与更新顺序；不把节点直接混入 BN 批次以改变训练数学。LSTM 没有跨样本归一化，可把独立节点放到同一序列批次。评估 BN 使用固定统计量，将局部 CNN 分为每批至多 256 张图块，避免一次展开全部节点/时间的隐藏激活；原始局部块使用 unfold 视图按节点选取。单统计值训练 BN 使用公共运行统计量回退，不伪造重复样本。

旧多步预测从 y 取未来非目标列。新输入是 X 历史观测，以及显式 history_features/future_features；日历与声明为 known_future_columns 的外部量按真实预测时间推进，其余观测与未知未来天气保持最后已知值。历史外部列按名字记录，防止日历/外部同名歧义；目标只供公共损失与评估使用。预测长度可超过输入长度。输出目标仍为元信息指定的前 O 列。

旧模型构造即拟合语义向量，数据流程用全部时序、错误概率与不完整尾批。commit62 的 [共享 DTW/LINE 组件](semantic-preprocessing_zh.md) 现通过 prepare_dmvstnet 和独立训练初始化器接入：用原始训练前缀、指定观测列拟合物理周期画像，默认一周和 FastDTW；LINE 默认保留 32 维二阶、5 负样本、batch=5、2 轮、SGD 0.025/momentum=0.9/Nesterov，二阶返回原约定上下文向量。模型结构中删除无作用的 graph_embedding_dim，向量宽度由 data.graph.line.dimensions 明确控制。

## 数据、缓存和检查点

数据层复用按真实 ID/坐标/UTC 对齐的 grid_window，目标时间窗口互斥，scaler 仅拟合原始训练区间，保留原始 NaN 与零值目标。默认沿用原 minmax01；默认原尺度 MSE 只排除非有限值，零值参与损失。任务基准的默认窗口、切分与评估掩码不由模型预设改写；指标按任务基准掩码计算，和训练 MSE 的零值规则区别明确。

原始网格数组与语义向量分别缓存。语义缓存按训练边界、语义参数、种子与 config/.geo/.grid（或 .dyna）的路径/大小/修改时间失效，不哈希源文件。修改未来观测会重查来源并重建语义缓存，但训练前缀不变时向量完全相同；改变神经网络宽度、窗口或外部天气无需重新拟合语义向量。改变 LINE 参数则重新拟合，仍复用原始数组。损坏向量形状会重建；整个初始化保护实验的 Python/NumPy/Torch/可用设备 RNG。

semantic_embedding 和 semantic_ready 注册为 buffer，随 best.pt/last.pt 安全保存。新模型尚未准备向量时明确拒绝前向；新训练在公共 train_loop 前拟合或复用缓存。独立评估和完整续训直接恢复 buffer，不导入 FastDTW，也不依赖语义缓存仍存在。选择 graph.backend=exact 时，冷训练同样无需 FastDTW。完整续训保留 BN、Adam、调度、最佳模型、早停、随机状态与 DataLoader 状态，语义初始化诊断不写进 TrainState 改变训练语义。

训练诊断写入 training/semantic-embedding.json 和运行完成后刷新的 runtime_info.json/split.semantic_embedding_preprocessing，记录真实训练边界、周期形状/有限计数、边数、后端与 LINE 更新数。典型状态为 miss、hit 或 checkpoint。单独评估不创建优化器、检查点或 training 目录。

## 配置与使用

默认局部块 5、CNN 32、投影 64、LSTM 32、语义投影 6；Adam 0.001、weight_decay=1e-6、100 轮、早停 50、无默认调度/梯度裁剪，保留原有效设置。data.graph.name 为 semantic_dtw，默认 period_steps=0（一周）、channel=0、backend=fastdtw、radius=1、threshold=0.83。默认周期要求采样间隔整除一周，且训练区间每节点/相位有有限观测；不以未来观测补缺。显式指定较短周期属于实验选择，必须随配置记录。

```powershell
python -m pip install -e ".[dtw]"
python tools/make_runtime_fixture.py --directory ../dmvstnet-demo --model DMVSTNet
python run_model.py train --config ../dmvstnet-demo/dmvstnet.json --set runtime.exp_id=train
python run_model.py evaluate --config ../dmvstnet-demo/dmvstnet.json --checkpoint ../dmvstnet-demo/runs/train/checkpoints/best.pt --set runtime.exp_id=evaluate
python run_model.py train --config ../dmvstnet-demo/dmvstnet.json --resume ../dmvstnet-demo/runs/train/checkpoints/last.pt --set training.epochs=3 --set runtime.exp_id=resumed
```

发布示例为 60 小时、2×3 乱序真实 ID 网格、3 个观测/2 个目标、4 步预测 3 步；使用显式 4 步语义周期、4 维向量和小 CNN/LSTM，便于短训。数据目录可以只读，缓存/实验目录独立。首次默认近似拟合安装 dtw 可选组；已有向量缓存或权重时无需此后端。

## 验证与限制

新增 33 项专项：五组修正旧网格循环与未来输入后的完整预测/全部参数和输入梯度/BN 对照，含默认 32/64/32/6、异形网格、多目标、长预测、单格、外部量及超过 256 图块的评估；边界非零输出、真实位置置换、样本独立、float64/无标签/无 RNG；原始训练前缀、未来隔离、原始和语义缓存独立/参数变化/损坏、初始化 RNG；两种 scaler 的训练/独立评估与逐项精确续训；禁止 FastDTW 导入的冷评估/恢复及精确后端冷训练；NaN/零值 MSE 独立复算；真实单样本尾批 CPU AMP/BN 回退、Windows spawn、14 类配置拒绝和默认共享基准。

仓库外公开夹具、训练、独立评估与续训四条命令通过，预测 [10,3,6,2]，独立预测/指标一致，第三轮累计 9 次更新，原始缓存 miss/hit/hit；语义画像 [6,4] 只用前 36 帧，实际 FastDTW/LINE 拟合，后续评估与续训不重拟合，见 [CLI 记录](dmvstnet-cli-validation.json)。

另补齐迁移表生成脚本中 11 个已迁移模型的既有验证登记，避免 KeyError；保持 STMGAT 已移除 DGL 的依赖声明，增加生成结果与已交付 CSV 的一致性检查。完整回归记录在 [机器报告](remaining-validation.json)。共享预处理本身的独立 DTW/概率/LINE 数学验证另有 41 项。本批不声称旧错误数据流程数值等价、真实城市论文精度或全硬件认证；默认周周期 DTW 与稠密语义图仍有节点对成本，训练 CNN 保留逐单元 BN 开销。
