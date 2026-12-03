# PDFormer 完整运行时接入

本批在 commit75 的真实预处理组件上接入完整 PDFormer。模型继承标准 `nn.Module`，普通 `forward(dict[str, Tensor])` 只返回 `[B,H,N,O]` 预测；复用公共训练、评估、最佳权重及完整续训。它不是用简化 Transformer 代替 PDFormer。模型迁移表从 89/100 更新为 90/100；本期仍有 STGNCDE 和最终交付验收。

以上为 commit76 的批次边界；STGNCDE 已在 commit78 接入，commit80 的 [最终交付验收](final_acceptance_zh.md) 已完成，当前清单为 91/100。

## 原问题与处理

| 原问题 | 本批处理 |
| --- | --- |
| 模型持有 scaler/device；图掩码、模式中心和谱位置没有统一随权重保存 | scaler 留在显式损失组件。中心、两个掩码、位置编码及就绪标记注册 buffer；完整推理只读取模型状态与输入，不做聚类、DTW 或求谱。 |
| 旧预处理与模型没有接入新数据、训练和检查点接口 | `prepare_pdformer` 复用真实 ID/UTC 原子读取、目标时间互斥切分和训练区间 scaler；静态初始化后调用公共 `train_loop`。完整续训从检查点恢复，独立评估不初始化优化器、训练记录器或预处理。 |
| 多变量 DTW、模式聚类、谱和路径处理的失效条件不同 | 分为四份独立安全 NPZ 缓存，使用配置身份与来源路径/大小/修改时间；不哈希源文件。逐项验证形状、类型、有限值、诊断身份、簇占用、谱方程和路径/掩码一致性，损坏只重建对应组件。 |
| 旧位置编码对有向谱取实部，孤立节点会跳过过多谱模；dist 分支访问未定义掩码 | 使用明确的 `max(A,A.T)` 谱视图、非平凡实特征模、重复子空间规范化、孤立/不足维度补零；地理注意力仍保留入向有向关系。distance 邻域以原始距离单位配置阈值，保留零成本边，不可达始终屏蔽。 |
| 课程步数保存在模型普通变量中，未进入完整检查点 | 根据 `TrainState.batches_seen` 直接推导监督步数。训练第一微批增加到 `initial_level+1`，每 `step_size` 个微批增加一步，最多 H；验证和独立评估始终预测并评估全部 H 步。 |
| 随机谱翻转由旧执行器维护，训练随机状态不明确 | 训练 step 每微批在传入设备上生成一份列符号，显式传给 `forward_with_laplacian`；不原地修改静态位置。检查点保存设备 RNG，普通预测不生成翻转。 |
| 旧时间编码依赖尾部浮点日历；时间位置表固定 100 帧；按浮点比例截断分头宽度 | 历史日历使用 UTC 整数 weekday/minute_of_day，minute 按实际时钟取整，不把采样槽误当分钟；星期/分钟开关独立。位置表按实际历史长度构建，分头宽度使用整数头数×head_dim。所有实际历史数值通道显式参与数值嵌入。 |
| 通用 warmup_cosine 与旧 PDFormer 学习率曲线不同 | 新增明确的 epoch 调度 `warmup_restart_cosine`，保留原未减去 warmup 的余弦相位、周期重启、绝对最小/初始学习率和周期衰减；默认 T_max=300。未显式给定 T_max 时禁止续训改变隐式训练预算。 |

## 保留的完整网络

保留六层默认编码器、时间／地理／语义三路注意力、每目标模式嵌入与传播、skip 卷积、Tin→H 与 skip→O 解码顺序、pre/post LayerNorm、MLP、Dropout 和逐样本 DropPath。时间路保留原来的**全历史双向注意力**，没有擅自改为局部或因果注意力。模式上下文只加到地理 key，缩放仍为 `head_dim**-0.5`；最终按时间、地理、语义拼接。

低精度注意力的打分、softmax、加权使用 FP32；完全被屏蔽的邻域加权为零。固定静态浮点 buffer 默认 Float32，随模型 `.to(device/dtype)` 迁移；支持 Float64 核对。没有把 scaler、logger 或设备字符串挂在模型中。

默认保持 AdamW、学习率 .001、权重衰减 .05、300 轮、梯度裁剪 5、早停 50 和课程间隔 1562。共享测评协议的历史／预测窗和切分不由模型预设覆盖，用户可以显式配置。旧源码没有被自动当作新运行时的可用模型。

## 数据、拟合及依赖边界

- 多变量 DTW 读取训练范围内完整物理周期的**全部原始观测列**；历史 ext 不混入 DTW。模式候选读取前 O 个历史观测列，历史缺测先补零再使用训练 scaler；原尺度目标的 NaN／零值不被覆盖。
- 保持真实 tslearn KShape／TimeSeriesKMeans(metric=softdtw)，不静默减少簇数、不换算法、不生成伪中心。常值或过于相似的数据无法形成非空簇时明确报错，应由用户调整簇数或提供信息足够的训练数据。新小夹具包含可区分的升降形状。
- 四份缓存分别为训练 DTW、模式中心、Laplacian 位置与地理最短路。隐藏宽度不触发重新拟合；改变历史长度仅影响模式；语义邻居数只影响廉价掩码；位置维数仅影响谱；地理阈值仅影响地理缓存。
- 训练初始化恢复 Python／NumPy／Torch RNG。成功拟合或载入静态检查点后释放原始观测视图，避免它跟随 worker 或占用整个训练生命周期；失败保留可重试输入。
- 未缓存的新训练需要 `pip install -e '.[pdformer]'`；显式 exact DTW 不需要 FastDTW，但真实聚类仍需 tslearn。缓存新训练、关闭缓存的独立评估及完整续训不导入 tslearn、Numba、FastDTW，也不调用 eigensolver。
- 原始路网边、权重与实际节点 ID 进入检查点输入定义；道路含义改变时拒绝直接套用旧权重，包含原始零成本距离边。

谱视图、distance 邻域、实际历史协变量、分钟取整与课程状态恢复是明确修订；旧错误或泄漏预处理不作为数值等价目标。GPU 上翻转使用设备 RNG，未声称与旧 CPU 随机序列逐值相同。

## 实际验证

新增 **57 项专项检查通过**：六组完整旧网络的输出、全部有效参数／输入梯度（含默认 64/256/六层、随机深度与 Dropout、独立日历开关）；独立逐行注意力与空邻域梯度、逐时间历史模式、长于 100 帧和单节点／单时刻；显式课程与翻转、原始 NaN/0 掩码和未监督步梯度；八类损坏缓存、六类组件失效、真实 ID/ext/分钟相位/目标互斥/未来隔离；两种 scaler 的完整精确恢复；两种真实聚类方法、显式 exact DTW、单样本尾批 CPU AMP 与 Windows spawn；18 类无效配置在读取数据前拒绝。

仓库外实际五条 CLI 通过，见 [机器记录](pdformer-cli-validation.json)。预测形状 `[22,3,4,2]`，训练后与独立评估预测／指标一致；原尺度 masked MAE 独立复算约 **8.081681**，逐预测步 MAE/RMSE 另行核对。续训至第三轮与连续三轮的模型、AdamW、调度器、AMP、训练计数、最佳权重、早停及全部 RNG／加载器状态逐项相等，累计 **12 次更新**。独立评估不创建训练产物。

这是小型原子夹具的功能和数值验收，没有声称真实城市论文精度、全模型 CUDA/MPS 实测或性能认证。稠密注意力、DTW 及真实聚类的计算成本保留。

## 可复现命令

在源码目录外运行，以下 `<repo>` 为本仓库绝对路径：

```text
python <repo>/tools/make_runtime_fixture.py --directory ./pdformer-example --model PDFormer
python <repo>/run_model.py train --config ./pdformer-example/pdformer.json --set runtime.exp_id=train
python <repo>/run_model.py evaluate --config ./pdformer-example/pdformer.json --checkpoint ./pdformer-example/runs/train/checkpoints/best.pt --set runtime.exp_id=evaluated
python <repo>/run_model.py train --config ./pdformer-example/pdformer.json --resume ./pdformer-example/runs/train/checkpoints/last.pt --set training.epochs=3 --set runtime.exp_id=resumed
python <repo>/run_model.py train --config ./pdformer-example/pdformer.json --set training.epochs=3 --set runtime.exp_id=continuous
```
