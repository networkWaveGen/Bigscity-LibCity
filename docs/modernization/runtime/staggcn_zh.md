# STAGGCN 三分支、原生注意力与训练区间语义图

STAGGCN 已接入统一 train/evaluate/resume，保留时间注意力/TCN、空间图、DTW 语义图三个可选择分支。模型是标准 nn.Module，forward 只读历史 X 并返回 [B,H,N,O]；不持有 scaler/logger/device，不读取 y，不在构造或评估时拟合 DTW。

## 原问题与明确修复

旧源码注释掉 torch_scatter 导入，softmax 和聚合却继续调用未定义的 scatter。GAT 先按边取投影，再把节点 ID 用于第二次边轴索引，注意力不再对应实际端点。更重要的是把 B×N 个节点直接展开，却只传入一份 N 节点的边，只有首个样本有正确路网，其余样本大多只有自动自环。

新 GAT 使用原生 scatter_reduce/index_add，以 [B,N,heads,width] 表示节点投影，源/目标各取一次，按目标的入邻域做稳定 softmax、加权汇总、逐头平均后加输出 bias。图保持 [2,E]，广播应用于每个独立样本，不复制 B 份边，也不让样本之间连接。每个节点只有一条自环，孤立节点也有有效入邻域。保留 LibCity 实际的投影/注意力初始化及空间 3/3/3/1、语义 3/3/3/3 的四层头数。这对应[作者模型使用的 GAT 结构](https://github.com/RobinLu1209/STAG-GCN/blob/master/Models.py)和 [PyG 入邻域/头平均语义](https://github.com/pyg-team/pytorch_geometric/blob/master/torch_geometric/nn/conv/gat_conv.py)，不依赖这两个图扩展包运行。

旧自适应图通路调用 F.dropout 时没有 training 参数，eval 仍随机丢弃特征。所有 Dropout 现明确跟随模型模式，独立评估与普通预测不消耗 RNG。语义分支原先对历史输入 detach/clone，阻断输入梯度；现与空间分支共享一次序列投影，恢复正常输入梯度并去掉重复复制。保留 LibCity 的两图独立分支，不把作者单特征版本的先后改写输入关系当作新接口要求；修正旧实现的预测和梯度对照明确记录这些差异。

时间分支仍把 N×F 作为全局历史注意力的嵌入维度，之后按节点应用因果 TCN，输出投影到 O×graph_dim；空间/语义分支各保留四次 GAT、自适应行 softmax、特征门控和残差。提取共同的图分支循环以减少重复，保留各阶段 tanh/leaky_relu/relu 顺序；未启用的分支不构造无用参数。MHA 不返回未使用的注意力矩阵。TCN 改用现代 parametrizations.weight_norm，保留实际生效的 Conv1d/下采样初始化；不继续执行旧 weight_norm 后不会修改 weight_g/v 的 weight.data 初始化。去掉相同卷积在 Sequential 中的重复注册路径；kernel_size=1 时不执行会返回空序列的 :-0 切片。

## 图和数据生命周期

默认路图为双向二值图，以实际 .geo ID 与 .rel 对齐。关闭空间分支时，解析后的 graph.name 为 none，不要求 .rel 存在；模型不构建无用路图参数。时间注意力的 N×历史特征数必须整除 atten_head，仅启用时间分支时检查；不自动补节点或改变注意力宽度。路图的真实节点 ID 和规范化自环后的实际边进入输入说明，改变路网时在覆盖检查点图之前拒绝不匹配权重。

原 DTW 数据集平均了全部原始时间、按行号取周期，并把 pickle 写成 .npz。新流程复用 [训练区间周期/DTW 组件](semantic-preprocessing_zh.md)，只用原始训练目标列、真实 UTC 时钟与采样间隔；默认星期一锚定的一周、FastDTW radius=1、exp(-distance/std)>0.83 二值语义图。channel 可选择前 O 个原始目标观测，不能误选日历或外部列；NaN 只排除在该相位平均之外，真实零值保留，训练区间缺少任一节点/相位时明确拒绝，不借用未来观测。

数据层沿用连续 point window、目标时间互斥切分、训练区间 scaler 与原始 y_raw；只给历史输入补零，目标 NaN/零值不被覆盖。默认 standard，训练损失是原尺度有限值 MAE，零值参与；评估 MAE/RMSE 指标仍遵循任务基准的掩码。这是直接多步模型，时间/外部特征作为历史列使用，不读取未来目标。

独立训练初始化器在首轮前拟合或复用语义图，随后调用公共 train_loop。原始数组缓存不包含语义参数；语义缓存按训练边界、周期/通道/后端/阈值以及 config/.geo/.dyna 的路径、大小、修改时间失效，不哈希源文件。改变窗口、模型宽度、随机种子或路图不重算确定性 DTW；改变语义参数会重算，仍复用原始数组。未来观测变动触发来源重查，但相同训练前缀得到相同语义图。损坏缓存会重建，所有实验 RNG 在命中、拟合或异常后恢复。

road_graph/semantic_graph 是固定形状的布尔 buffer，semantic_ready 同步保存到安全 best.pt/last.pt；稀疏边缓存不是持久状态，在初始化或加载权重后从图生成一次，并随模型设备迁移。普通前向不重复扫描稠密图，也不依赖外部缓存。独立评估和神经网络续训直接恢复图，不导入 FastDTW；关闭语义分支也不要求完整周历史或可选后端。显式 backend=exact 的新训练可不安装 FastDTW、PyG、torch_scatter。

诊断写入 training/semantic-graph.json 和 runtime_info.json/split.semantic_graph_preprocessing，记录训练边界、相位有限计数、实际图边数/后端。完整续训恢复 Dropout RNG、现代权重参数化、SGD 动量、学习率调度、最佳模型、早停和 DataLoader 状态；独立评估不创建优化器、检查点或 training 目录。

## 默认配置和示例

默认 graph_dim=32、tcn_dim=[10]、atten_head=3、choice=[1,1,1]、kernel_size=2，TCN dropout=0.2、自适应分支 dropout=0.1。atten_head 只控制时间注意力，GAT 头数保留原设计。SGD 0.001/momentum=0.9、100 轮、MultiStep [5,20,50]/gamma=0.5、早停 50，无默认梯度裁剪；模型预设不改写共享窗口、切分与指标。

```powershell
python -m pip install -e ".[dtw]"
python tools/make_runtime_fixture.py --directory ../staggcn-demo --model STAGGCN
python run_model.py train --config ../staggcn-demo/staggcn.json --set runtime.exp_id=train
python run_model.py evaluate --config ../staggcn-demo/staggcn.json --checkpoint ../staggcn-demo/runs/train/checkpoints/best.pt --set runtime.exp_id=evaluate
python run_model.py train --config ../staggcn-demo/staggcn.json --resume ../staggcn-demo/runs/train/checkpoints/last.pt --set training.epochs=3 --set runtime.exp_id=resumed
```

示例为 60 帧、4 个乱序真实 ID 节点（含孤立点）、3 个原始观测/2 个目标，加一个历史时间列，4 步预测 3 步。N×F=16，因此显式选 atten_head=2；graph_dim=3、双层 TCN [2,3]，三分支均开启，4 步语义周期用于短例。实际数据默认周周期需要足够训练历史；缩短周期属于明确的实验配置选择。

## 验证与范围

新增 40 项专项：三组独立入邻域/逐头公式和全部梯度；六组修正旧边、批次、Dropout 与输入梯度后的完整网络/全部梯度对照，含默认宽度、多目标、所有分支/仅时间/双图/仅语义、单节点单帧、长预测与 kernel=1；无标签、样本独立、无评估 RNG、保存图所有权和边缓存重建。覆盖训练前缀/未来隔离/缓存损坏/跨窗口宽度种子路图复用、真实路图权重保护、原始 NaN/零值独立 MAE、两种 scaler 的精确 Dropout/SGD/调度/最佳模型/RNG/加载器续训；禁止三类可选导入的精确冷训练、关闭语义分支、独立评估与恢复；真实单样本尾批 CPU AMP、Windows spawn、现代权重路径、默认基准与配置/元数据错误。

仓库外夹具、训练、独立评估及续训四条命令通过，预测 [10,3,4,2]，独立预测与指标完全一致；第三轮累计 9 次参数更新，原始缓存 miss/hit/hit。画像 [4,4] 仅用前 36 帧，得到含 10 条边的语义图；评估不拟合，续训使用 checkpoint，见 [CLI 记录](staggcn-cli-validation.json)。完整回归汇总在 [机器报告](remaining-validation.json)。

本批不声称旧错误数据流程数值等价、真实城市论文精度或 CUDA/MPS 专项认证。全局时间注意力的嵌入参数随 N×F 增长，双自适应图和 DTW 仍有稠密节点对成本；没有通过删掉这些模型组成来降低迁移难度。
