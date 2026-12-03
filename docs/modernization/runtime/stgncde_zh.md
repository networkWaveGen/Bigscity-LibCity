# STGNCDE 完整运行时接入

commit78 在 commit77 的自然三次样条上接入完整 STGNCDE：保留两个向量场、可学习自适应图、真实 torchdiffeq 求解和原预测头。标准 `nn.Module.forward(dict[str, Tensor])` 只返回 `[B,H,N,O]`，复用公共训练、验证、独立评估及安全检查点。迁移清单为 **91/100**；剩余九条为七个第 8 节延期 Common 变体和两个开发模板，全部未延期实际模型已接入；后续 commit80 的 [最终交付审计](final_acceptance_zh.md) 也已完成。

## 原问题与修复

| 原问题 | 本批处理 |
| --- | --- |
| 继承旧模型接口并持有 scaler/logger/device；完整模型未接入新运行时 | 实现纯 `nn.Module`，注册新模型及 JSON 预设；使用公共点窗口、train_loop、原尺度 masked MAE、评估和完整续训，没有新增复制训练循环。 |
| `predict` 固定构造 12 个时刻，不能运行其他历史长度；双精度网络仍用 Float32 时间轴 | 时间 buffer 按实际 Tin 构建，要求 Tin>=2，随模型设备/类型移动；时间单位保持原来的采样步 0..Tin-1，不擅自改为秒。AMP 下样条及全部积分使用 FP32，Float64 模型保持双精度时钟与积分。 |
| 旧缺失值样条无法执行，直接补零会改变控制导数 | 接入已独立验收的自然三次样条：保留缺失端点最近观测、内部自然插值和全缺失零路径。历史缺失不被数据适配层抹去，原始目标 NaN/0 独立保留，详见 [前置说明](stgncde-spline_zh.md)。 |
| 旧 adjoint 路径拒绝带梯度控制，输入 Jacobian 不可用 | 默认仍使用原来的真实 adjoint RK4；显式把需要梯度的四份控制系数交给 `odeint_adjoint(adjoint_params=...)`。梯度覆盖控制、初始投影及两个向量场，不静默切换到直接模式，也不返回伪梯度。 |
| 每次 RHS 都重新准备同一自适应图；cheb_k=1 仍构造两个支持矩阵 | 直接求导模式在单次前向内复用可微支持/权重/偏置；adjoint 模式在反向重新构图，避免重用已释放的计算图。Chebyshev 支持严格为 K 个，K=1 只传播恒等支持。 |
| 构造模型时重置全局 Python/NumPy/Torch 种子并改变 cuDNN；根 node_embeddings 未参与计算 | 初始化遵循外部 runtime.seed，不重置随机库或后端设置。保留原 Xavier/Uniform 参数初始化方式，删除未使用的根节点参数、default_graph 和未启用分支；保留真正参与计算的 func_g.node_embeddings。 |
| 训练从不读取路网，仍可能让无关 .rel 阻塞启动 | data.graph 明确为 none，自适应图从参数学习；没有 .rel 也能完成训练/评估/续训。实际节点 ID 仍由公共读取器对齐并纳入安全输入定义。 |

## 完整计算与梯度语义

输入在每个节点上增加显式历史时间通道，拟合自然三次样条 `X(t)`，从首时刻控制分别投影得到 h0/z0。保留原方程：

```text
dh/dt = f(h) · dX/dt
dz/dt = g(z) · f(h) · dX/dt
```

f 保留 Linear/ReLU、多隐藏层和 Tanh；g 保留 Linear/ReLU、节点自适应 Chebyshev 卷积及输出 Hhidden×Hhidden 的 Tanh 矩阵。自适应邻接仍为 softmax(ReLU(E·Eᵀ))，Chebyshev 使用矩阵乘法递推。最后 z 的 Conv2d 头输出预测窗×目标维，未用普通 ODE、单向量场或简化递推替代。

默认求解设置为 `method=rk4, adjoint=true, rtol=1e-7, atol=1e-9, step_size=null`。求解器收到完整历史时刻列表，不能只传首尾并让 RK4 走一个大步。支持显式 Euler/RK4 固定步长及 dopri5 自适应求解；非法方法、类型、非正容差以及自适应方法的固定 step_size 在读数据前拒绝。

`solver.adjoint=false` 使用实际离散求解的普通自动微分，`true` 使用连续伴随法；两者在有限步长的非线性问题上可能有不同梯度，配置不会被静默改变。测试分别核对原伴随实现、直接求导及可解析控制。双精度旧网络参考仅对齐其硬编码 Float32 时钟；原始 Float32 默认网络另行不改时钟对照，不能把精度修正称为旧混合精度路径逐值相等。

模型推理不读取 y、不抽随机数、不保存跨前向控制或隐状态。时间与恒等支持注册 buffer；临时系数和耦合向量场只属于本次前向。训练默认保持 Adam/.001/eps1e-8/weight_decay.001、200 轮、batch64、StepLR(50,.3)、裁剪 5、早停 20；共享预测窗及切分不被旧 horizon=12 预设覆盖。

## 数据、依赖与命令

复用原子点读取器的真实 ID/UTC 对齐、原始数组缓存、目标时间互斥窗口和训练区间 scaler。所有历史数值/外部通道可作为控制，声明的未来观测列明确拒绝，模型不使用未来标签或未来协变量。数据时钟仍用于切分和连续性检查。

`pip install -e '.[ode]'` 安装真正的 torchdiffeq，本环境实际模块版本为 0.2.5。模型导入、配置和构造保持懒加载；**训练、独立评估和续训的积分都需要该可选依赖**，不像静态预处理后端可以在推理时移除。缺少后端时明确提示安装该组，不影响普通模型。

在源码外执行，`<repo>` 为本仓库绝对路径：

```text
python <repo>/tools/make_runtime_fixture.py --directory ./cde-example --model STGNCDE
python <repo>/run_model.py train --config ./cde-example/stgncde.json --set runtime.exp_id=train
python <repo>/run_model.py evaluate --config ./cde-example/stgncde.json --checkpoint ./cde-example/runs/train/checkpoints/best.pt --set runtime.exp_id=evaluated
python <repo>/run_model.py train --config ./cde-example/stgncde.json --resume ./cde-example/runs/train/checkpoints/last.pt --set training.epochs=3 --set runtime.exp_id=resumed
python <repo>/run_model.py train --config ./cde-example/stgncde.json --set training.epochs=3 --set runtime.exp_id=continuous
```

## 验收范围

新增 **43 项模型/求解器/数据/生命周期检查**，与 31 项样条合计 **74 项通过**：七组完整旧网络与全部有效梯度（含默认 64/64/10/两层、原 Float32、对齐 Float64、深层/多阶、三种求解器、NaN 控制）；独立节点循环 Chebyshev K=1/2/4 和全部梯度；真实直接/伴随 RK4/dopri5 与矩阵指数闭式解的状态/参数/初态梯度；两个模式的控制端点恒等式和全部控制梯度；短历史/长预测/多变量/单节点/原始缺失、无标签无 RNG；真实 ID/ext/互斥与未来观测改变不影响训练更新；两种 scaler、原始 NaN/0、无 .rel 的训练/独立评估与完整精确续训；两个模式的 CPU AMP、单样本尾批/Windows spawn；无全局种子/cuDNN 修改、可选依赖隔离及 16 类配置拒绝。

五条仓库外实际命令通过，见 [CLI 记录](stgncde-cli-validation.json)。预测 `[22,3,4,2]`，训练后与独立评估预测/指标一致；原尺度 masked MAE 独立复算约 **87.794907**，逐步 MAE/RMSE 一致。三轮 **15 次更新** 的连续/续训模型、Adam、学习率、AMP、训练计数、最佳权重、早停及全部 RNG/加载器状态逐项相同。独立评估没有训练产物。

该示例是小宽度、两轮训练的功能验收，指标不表示收敛质量或论文精度；没有声称所有城市数据、全部 CUDA/MPS 或性能认证。完整回归与后续交付审计状态见 [执行记录](remaining-work_execution_zh.md)。
