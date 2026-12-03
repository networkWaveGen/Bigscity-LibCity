# STGODE 双图六路网络与真实 ODE 求解

STGODE 已接入统一 train/evaluate/resume。默认保留空间/语义各三路、每路两个 STGCNBlock、每块两段 [64,32,64] 时间卷积、ODE、节点通道 BN，以及跨六路取最大值的预测头。forward 只读历史 X，返回 [B,H,N,O]，不持有 scaler/logger/device，不读取 y。

## 原问题与修复

旧 TemporalConvNet 的条件表达式把整项残差计算放在 downsample 分支中；输入/输出同宽时直接返回 ReLU(x)，卷积完全没有执行。默认网络中 temporal2 和后续同宽 temporal1 因此包含大量无效层。新实现始终计算 network(x)+residual，保留各卷积的初始化、膨胀、因果裁剪、激活、Dropout 和残差约定。同一卷积不再同时通过临时 self.conv 和 network 重复注册；kernel_size=1 时不执行 :-0 空切片。

ODE 时间算子不再写死为 12，而按实际 input_window 创建；输出头扩展到 H×O，支持多个目标和输入/输出窗口不等长。保留原节点通道 BatchNorm2d(num_nodes) 语义，真实单统计值尾批用公共运行统计量回退，不补重复样本。

空间图与语义图作为根模型 buffer 各保存一份，显式传入各块，不在每个 ODEFunc 留一份普通 Tensor 图引用。初始常量驱动保留原 detach 语义，但只存在于本次积分的局部闭包中，不把上一批输入存到模块 x0。节点 sigmoid 系数、特征 W diag(clamp(d)) Wᵀ 与时间算子均保留；同一次积分预先计算这些参数算子，多个 RHS 调用继续共享可微图，不反复构造。

跨路最大值改为逐路合并，避免一次 stack 六份输出。保持 torch.max 的首个胜者梯度规则，包括有限值并列、无穷值和第一个 NaN 的传播；不使用会在并列时平分梯度或忽略坏分支的替代规则。

## 求解器与精度

仍使用真实 [torchdiffeq.odeint](https://github.com/rtqichen/torchdiffeq)，没有把默认 Euler 情况改写成另一个固定网络。默认 method=euler、积分区间 [0,6]、step_size=null、rtol=1e-7、atol=1e-9：固定网格使用两个端点，保留原一大步 Euler 行为。可以显式选择 rk4 或 dopri5；前两种可设正 step_size，自适应方法拒绝无作用的固定步长。求解参数随 resolved_config 保存，本次隔离环境验证的 torchdiffeq 为 0.2.5。

卷积可使用 AMP，ODE 内部对半精度状态提升到 FP32，临时关闭自动混合精度，最后恢复输入类型；float64 调用保持双精度。这样没有用 BF16 的表示精度去满足自适应求解器的小误差容限。保留原直接反向求导方式，不新增 adjoint 模式。ODE 库仅在实际积分时加载，新训练会在昂贵的 DTW 拟合前检查它是否安装；普通 GRU 等模型无需导入该库。

默认 Euler 的样本计算相互独立。自适应求解器按整体误差选择时间步，同一数学系统在不同批量组合下可能出现容限范围内的数值差异；不把所有求解器都描述为跨批量逐位一致。

## 两种图核与数据边界

图规则按 LibCity STGODE 数据集定义保留，和 DMVSTNet/STAGGCN 的相似度公式不同。空间距离在有限已知边上计算 mean/std，然后使用 exp(-z²/sigma2²)，保留不小于 thres2 的权重；默认 sigma2=10、thres2=0.5、路图有向。缺失边保持零，不把原始 inf 送入模型。距离列来自明确配置/数据元信息或唯一属性，兼容只读元信息冻结后的单列名元组；无属性关系按单位距离。按真实 geo_id 映射，重复关系最后一条生效；显式双向设置沿用逐关系双向写入，self_loops 可显式设为权重 1。负值、非有限记录、未知 ID、多属性歧义明确拒绝；常量距离使用单位相似度，空图保持空，避免除零。

旧数据集定义了空间高斯方法，但是否调用还依赖通用 calculate_weight_adj 开关。新 stgode_distance 类型明确执行该处理，避免默认路径把原始距离/缺失 inf 当成网络支持矩阵。

语义图仅使用原始训练前缀的指定目标列，按真实 UTC 日相位平均有限观测，默认一天、FastDTW radius=6。使用所有训练相位的有效观测，不依赖原始第一行是否午夜，不丢弃尾部部分日，也不取未来观测补齐缺相位。默认采样间隔必须整除一天；显式 period_steps 可选择其他物理周期。先取成对 DTW 距离，再对整个距离矩阵中心化/标准化，使用 exp(-z²/sigma1²)>thres1 的二值核，默认 sigma1=0.1、thres1=0.6。没有擅自换成近邻核、强制自环或新增归一化。

这种中心化语义核在小数据上可能得到空图，空图合法；相同画像/距离全零时明确使用有限单位相似度。为复用基础计算，将共享 DTW 工具拆出原始距离矩阵函数，既有 DMVSTNet/STAGGCN 的权重公式保持不变，且 STGODE 无需构造无用的其他相似度矩阵。

交通数据仍按目标时间互斥切分，scaler 仅拟合训练区间，输入缺失值补零，保留原始 NaN 和零值目标。默认原尺度 Huber(delta=1)，只排除非有限目标、包含零；评估指标继续遵循任务基准掩码。时间/外部列可作为历史特征，直接多步头不读取未来标签或未来观测。

## 三层缓存与检查点

原始时序、空间支持、训练语义支持分别缓存。原始数组不因图参数变化重读；空间缓存依赖 config/.geo/.rel 和空间核参数；语义缓存依赖 config/.geo/.dyna、语义核和训练边界。改变路网只重建空间图，改变语义核只重算 DTW，改变窗口/网络宽度/随机种子可复用图。缓存使用安全 NPZ 和原子替换，只检查源文件路径、大小、修改时间，不做文件内容哈希。形状/类型/非有限支持或无效诊断会重建；关闭缓存也验证构建结果。初始化保护 Python/NumPy/Torch/可用设备 RNG，冷 ODE 库导入另外验证未改变实验 RNG。

空间图的真实节点、非零边及实际权重进入输入说明；改变支持权重时在覆盖模型 buffer 前拒绝不匹配 best.pt。best.pt/last.pt 都保存 A_sp_hat、A_se_hat、semantic_ready。独立评估和神经网络续训直接恢复语义图，不再需要 FastDTW 或旧语义缓存；仍需 ODE 后端做积分。显式 exact 的新图拟合无需 FastDTW。训练报告在 training/semantic-graph.json，并同步到运行完成后的 runtime_info.json；独立评估不创建训练组件或 training 目录。

公共循环负责 Huber、Adam、学习率调度、裁剪、最佳模型、早停和完整恢复。默认 200 轮、batch=32、Adam 0.01/eps=1e-8/weight_decay=0.01、StepLR 每 50 轮乘 0.5、梯度裁剪 5、关闭早停。预设不改写共享预测窗口、切分及评估协议。

## 运行示例与实际验证

```powershell
python -m pip install -e ".[ode,dtw]"
python tools/make_runtime_fixture.py --directory ../stgode-demo --model STGODE
python run_model.py train --config ../stgode-demo/stgode.json --set runtime.exp_id=train
python run_model.py evaluate --config ../stgode-demo/stgode.json --checkpoint ../stgode-demo/runs/train/checkpoints/best.pt --set runtime.exp_id=evaluate
python run_model.py train --config ../stgode-demo/stgode.json --resume ../stgode-demo/runs/train/checkpoints/last.pt --set training.epochs=3 --set runtime.exp_id=resumed
```

示例保留六路/每路双块及默认 Euler/time=6，缩小 channels=[3,2,3]、head_width=3；60 小时、4 个乱序真实 ID（含孤立点）、3 个原始观测/2 个目标、5 步预测 3 步。日画像 [4,24] 只用前 36 帧。默认语义核在这个小例子得到 0 条边，空间图有 3 条边；另显式使用 `--set data.graph.semantic.sigma=1.0`，得到 6 条语义边，并分别完成训练、独立评估、续训。默认值/原核没有修改；这两组短跑不能用于判断参数优劣或论文精度。

共七条仓库外命令通过，两组预测均为 [10,3,4,2]，独立预测/指标完全一致，第三轮各累计 9 次更新；原始与空间缓存复用，语义图只在新拟合时构建，评估不拟合，续训来自 checkpoint，见 [CLI 记录](stgode-cli-validation.json)。

新增 49 项专项：四种 Euler/多步 Euler/RK4/自适应方案的独立 Kronecker 增广矩阵解与全部梯度；四组修正旧同宽残差后的完整网络/全部梯度/BN，包含默认六路双块 [64,32,64]、多目标、任意历史、单节点单帧、长预测和多块 RK4；同宽卷积有效性/因果性、最大值首胜/NaN/Inf 梯度；独立两种高斯核、缺边/常量/空图、真实 ID/重复与无效关系；三层缓存命中不读完整数据、独立失效/损坏/未来隔离/RNG；初始时钟缺口下按声明间隔拟合日画像、原始 NaN/零 Huber、真实路权保护；两种 scaler 和三求解器的精确续训、ODE FP32 与两次前向局部状态、真实单样本尾批 CPU AMP、Windows spawn、可选后端隔离及配置拒绝。此前与既有两模型/DTW 合计 162 项相关检查也已通过，最终完整回归见 [机器报告](remaining-validation.json)。

本批为 CPU 功能和数值验收，不宣称 CUDA/MPS 专项认证或真实城市论文精度。稠密图、可训练特征/时间算子以及真实数值求解的计算成本保留；没有通过省去网络分支、卷积或求解器来降低迁移难度。
