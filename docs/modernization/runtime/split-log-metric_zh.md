# 道路切分身份、log 归一化与任务指标修复

基于 commit87 `6798a61` 核查三个报告，均确认存在。修复分别提交，未改写历史，未添加 co-author，未做源文件内容哈希校验。

| 编号 | Commit | 提交标题 | 修改内容 |
| --- | --- | --- | --- |
| commit88 | `cff1c57` | fix: bind road checkpoints to supervised node partitions | 道路检查点约束种子与实际训练/验证/测试节点分组。 |
| commit89 | `2e64885` | fix: keep log normalization differentiable for tensors | Tensor 的 log/exp 使用 PyTorch，保留梯度、设备及精度。 |
| commit90 | `ad20d7a` | fix: reject unsupported masked metrics outside traffic tasks | 非交通任务拒绝未定义的 masked_ 名称，直接评估入口也校验。 |
| commit91 | 本次验收提交 | docs: record split identity log scaler and metric contract fixes | 复现、测试、运行证据与当前主线文档同步。 |

## 1. 道路重构检查点未约束实际节点分组

GAT、ChebConv、GeomGCN 共用 `prepare_reconstruction()`，按种子随机划分监督节点。原检查点未保存分组，`scaler=none` 时归一化状态又完全相同，17→18造成原训练节点进入新测试集，旧权重仍可评估和续训。此问题不只影响 GAT。

现在把 `split_seed` 和完整 `node_indices={train,val,test}` 写入只读 `DatasetMetadata.input_layout`，同时写入运行摘要。通用 `data_state` 和纯权重输入规格因此包含实际成员：换种子、保持种子却改变节点分组、缺少分组身份，都会被拒绝。没有改变节点切分算法、图的传导式使用方式或训练目标。

新增9项：三模型分别验证换种子的独立评估和续训拒绝；同种子GAT验证模型/优化器/调度/AMP/早停/最佳模型/随机与加载器状态完整恢复；同种子但成员被改写、旧文件缺少分组身份均拒绝。续训拒绝发生在恢复模型、更新参数及写出新检查点之前。

**旧道路重构检查点缺少节点分组身份时，需要重新训练。** 不自动猜测旧分组，也不改写已有文件。该限制同时适用于 `best.pt` 和 `last.pt`，包括旧标准归一化文件；新文件以相同种子和相同分组正常评估/续训。

见 [数据适配器](../../../libcity/data/road_reconstruction.py) 和 [回归测试](../../../tests/test_runtime_road_split_identity.py)。

## 2. log 归一化对带梯度 Tensor 调用 NumPy

旧 `LogScaler` 的两条路径都调用 NumPy。GRU 训练在原尺度计算损失，`inverse_transform(prediction)` 会触发带梯度 Tensor 的隐式 NumPy 转换并报错，CPU以外的设备同样不适用。

现在按输入类型分派：Tensor 使用 `torch.log(data+eps)` / `torch.exp(data)-eps`，NumPy 输入保留原公式。没有 detach、CPU搬运、NumPy转换或修改 eps；反归一化保留可微性，Tensor 的 dtype/device 不变。

新增7项：Float32/Float64、两种eps的正反变换和独立解析梯度；NumPy公式及NaN保持；真实GRU训练、独立评估和精确续训。另在真实CUDA上使用log归一化与Float16 AMP完成13轮、实际参数更新和完整状态恢复。

见 [归一化器](../../../libcity/utils/normalization.py) 和 [回归测试](../../../tests/test_runtime_log_scaler.py)。

## 3. 配置接受评估器未实现的指标名称

旧配置对所有任务移除 `masked_` 后校验，任务评估器却不移除。排名第2时，`masked_Recall@2` 落入NDCG分支得到约0.63093；ETA的 `masked_MAE` 和道路重构指标则可能 `KeyError`。

非交通任务当前没有定义 `masked_` 的掩码语义，本次在配置阶段明确拒绝这些名称；交通预测现有 `masked_MAE/MSE/RMSE/MAPE/R2/EVAR` 保留。任务和道路评估器在执行前也校验实际支持的名称，直接调用 Python 评估函数时同样报明确 `ValueError`，未知排名名称不再进入NDCG分支。

新增18项：12种跨轨迹/ETA/LINE/道路模型的错误配置；合法交通masked指标；第2名的 `Recall@2=1`、`MRR@2=0.5`、`NDCG@2≈0.63093` 各自正确；直接评估的非法排名、ETA与道路名称明确报错。使用普通 `Recall@2`、`MAE` 等已有名称即可，不将未定义的masked名称悄悄当作别名。

见 [配置](../../../libcity/config/runtime.py)、[任务评估](../../../libcity/executor/task_evaluation.py)、[道路评估](../../../libcity/executor/road_reconstruction.py) 和 [回归测试](../../../tests/test_runtime_task_metric_contract.py)。

## 验证

- 修复前34项：30失败、4通过，实际暴露三个报告。
- 修复后新增34项，与既有接口/任务/道路/检查点测试合计 **122项通过**。
- 完整CPU回归：**2305项通过，0失败、0错误、0跳过**。
- 受影响的GAT/ChebConv/GeomGCN发布配置原样生成并完成12条CLI命令。
- 真实CUDA：log-GRU、scaler=none的GAT完成Float16 AMP、独立评估及精确续训：GRU13轮/GAT25轮，分别21/12次实际参数更新；初始训练阶段也均有实际更新。
- 无12个可选模块的最小环境，五类任务9条CLI再次通过。

机器证据见 [本轮报告](split-log-metric-validation.json)、[CUDA记录](split-log-metric-cuda.json)、[道路示例](split-log-metric-examples.json) 和 [完整CPU](final-clean-validation.json)。历史其他示例/五模型CUDA/系统只读/实数据/搜索记录保留真实执行版本，本轮没有将其全部重跑；方案第8节仍延期。
