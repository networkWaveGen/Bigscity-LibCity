# DCRNN、LINE、STGCN 三项补充问题修复

本轮基于 commit83 `161bc77` 核查用户报告，三个问题均可复现。每项独立新增提交，不改写历史，不添加 co-author，不做源文件内容哈希校验。

| 编号 | Commit | 提交标题 | 修改内容 |
| --- | --- | --- | --- |
| commit84 | `117c554` | fix: preserve DCRNN weighted sparse edge alignment | 保持道路坐标与权重成对；拒绝检查点中的错配支持图。 |
| commit85 | `b024c0b` | fix: bind LINE sample partitions to checkpoint seed | 将切分/负采样种子加入数据身份，约束续训与独立评估。 |
| commit86 | `6dc5fd6` | fix: preserve STGCN multivariate rollout channel layout | 保留完整历史通道，分别更新预测目标与已知未来特征。 |
| commit87 | 本次验收提交 | docs: record weighted graph sampling and rollout fixes | 本说明、完整回归与实际运行证据、主线映射同步。 |

## 1. DCRNN 加权道路的坐标与权重错配

原 `supports()` 将 COO 坐标重新排序，却沿用未排序的 `matrix.data`。不等权有向路网的随机游走图因此可能把一条道路的权重用在另一条道路上；程序能运行，图扩散和预测却不正确。旧的等权小夹具未暴露此问题。

现在把原始 COO 坐标与权重直接共同传入 PyTorch，再由 `coalesce()` 同步排序、合并重复边。保留三种滤波器、Float32 图缓冲区及此前的 AMP 保护，没有修改模型学习参数或扩散公式。

检查点也可能保存了旧的错误图。新增 DCRNN 加载前校验：每个保存的支持图必须与当前原子路网生成的支持图具有相同坐标和相符权重，否则在加载参数前报错，要求使用正确支持图重新训练。不能靠覆盖图缓冲区修复已经用错误图学到的权重。图正确的旧检查点仍可加载；没有改写任何已有检查点文件。

新增6项检查：三种滤波器与独立 NumPy 密集公式一致（不等权、有向边、孤立节点）；实际稀疏乘法一致；无序重复 COO 边正确求和；正确检查点跨 Float32/Float64 可加载，错配图在任何参数被替换前拒绝。

代码：[支持图与加载校验](../../../libcity/model/traffic_speed_prediction/runtime_dcrnn.py)，测试：[DCRNN 回归](../../../tests/test_runtime_dcrnn_supports.py)。

## 2. LINE 更换种子造成训练边进入新测试集

LINE 按 `runtime.seed` 打乱正边、切分集合并生成负样本。原续训契约比较了数据配置、元信息和归一化状态，却没有记录实际采样种子。小型原子路网中，17→18确实使3条原训练正边进入新测试集，旧程序仍接受续训。

现在将 `sampling_seed` 写入 LINE 的只读 `input_layout` 和切分摘要。已有通用 `data_state`、权重输入规格会携带这一字段：

- 续训时，种子改变会在恢复模型/优化器、更新参数和写出续训检查点前被拒绝。
- 独立评估时，种子改变也会因输入规格不一致而被拒绝，避免更换测试集合后继续评估旧权重。
- 相同种子的训练、独立评估与精确续训仍正常；其他任务的续训设置没有因此被统一收紧。

旧 LINE 的 `last.pt` / `best.pt` 没有 `sampling_seed`，无法证明使用了哪份切分和负样本，因此运行时会拒绝自动续训或独立评估。请重新训练并生成带采样身份的新检查点；不要手工给旧检查点补字段来绕过校验。

新增3项检查：实际证明训练边进入新测试集并在优化器更新前拒绝；更换种子的独立评估被拒绝；缺少采样身份的旧完整检查点被拒绝。原有同种子精确续训检查继续通过。

代码：[道路数据适配](../../../libcity/data/task_bundles.py)，测试：[LINE 回归](../../../tests/test_runtime_line_sampling_resume.py)。

## 3. STGCN 多变量滚动预测的通道错误

原实现把下一帧直接拼成“预测目标 + future_features”。例如历史是“速度、拥堵程度、时间”，只预测速度时，未来特征只有时间，拼出的两通道无法放回三通道历史。若只有额外观测、没有时间特征，还会错误地要求必须提供 `future_features`。

现在从最后一帧完整历史克隆下一帧：目标槽位填预测值；仅将元数据 `future_feature_indices` 声明的槽位填已知未来特征；其他不可提前获知的观测保留最近历史值。这与已有 GRU 的滚动策略一致，支持非连续/非自然顺序的未来特征索引。输入通道数始终不变，不读取未来拥堵真值或目标标签，不修改调用者输入。

新增6项检查：真实原子数据的单/双目标和有/无日历四种组合，逐步观察滚动历史中的各通道；非连续、不同顺序的已知未来索引及缺失特征报错；完整训练、独立评估和与连续训练一致的续训。还核对标签污染不影响推理及反向梯度有限。

代码：[STGCN 滚动预测](../../../libcity/model/traffic_speed_prediction/runtime_stgcn.py)，测试：[多变量回归](../../../tests/test_runtime_stgcn_multivariate.py)。

## 验证与记录版本

- 修复前先执行13项复现检查：12项失败、1项通过，分别暴露错误支持图、未经拒绝的采样变更和通道错误；随后另补2项 DCRNN 检查点保护检查。
- 新增15项检查；与原有图模型、AMP、任务、来源及权重契约检查合计 **63项通过**。
- 修复后完整 CPU 回归：**2271项通过，0失败、0错误、0跳过**。
- 当前代码实际 CUDA 五模型 Float16 AMP、独立评估及完整精确续训通过；公开 LINE 配置原样生成并完成训练/评估/续训，4条命令通过。
- 当前最小环境实际缺少12个可选模块，五类任务9条命令仍通过，含本次修改的 LINE。

最终机器记录见 [本轮报告](reported-issues-validation.json)、[LINE 发布示例](reported-issues-line-example.json)、[完整 CPU](final-clean-validation.json)、[实际 CUDA](final-cuda-validation.json) 和 [最小环境](final-minimal-validation.json)。既有系统只读/实数据/搜索报告保留原实际执行版本；本轮没有把历史运行写成最新代码重跑。方案第8节仍延期。
