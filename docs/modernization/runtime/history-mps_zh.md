# 基础交通历史缺失值与 MPS 指标精度修复

基于 GitHub commit91 `d5999b6` 核查。本轮分别修复、追加提交，保留已有历史，不加 co-author，不做源文件内容哈希校验。

| 编号 | Commit | 标题 | 内容 |
| --- | --- | --- | --- |
| commit92 | `00052c1` | fix: impute missing point history while preserving native CDE controls | 默认窗口历史NaN在原尺度补零，保留标签/缓存及STGNCDE原生缺失控制。 |
| commit93 | `f77518b` | fix: transfer MPS metric tensors before Float64 accumulation | MPS指标先转CPU再升Float64，覆盖通用预测、风险、ETA、道路重构。 |
| commit94 | 本次验收提交 | docs: record missing history and MPS metric fixes | 本说明、当前回归与运行证据、主线映射同步。 |

## 1. NaN 历史输入导致基础模型训练失败

已实际复现：只将最早一条速度历史置NaN、训练目标全部有限，GRU/STGCN/DCRNN使用standard归一化均报 `Training/evaluation prediction contains non-finite values`。原 `TrafficWindows` 直接把缺失值交给模型，已有有限输入适配器没有覆盖默认点数据入口。

现在在取窗口的局部副本上，先将历史NaN补为原始尺度零，再对目标通道归一化；因此standard对应 `(0-mean)/scale`，并非归一化后补零。额外历史观测采用相同处理，Inf继续明确拒绝。不会修改共享原始历史、原始缓存、`y/y_raw` 中的NaN或真实零，也不会用未来值插补。scaler仍只按训练区间的有限原始目标拟合。

含NaN的数据在元信息和运行摘要中记录 `input_missing_observations=raw_zero_before_scaling`，供检查点输入规格和续训校验约束语义；全有限数据不额外添加该字段，原有有限数据检查点保持相同输入契约。旧含NaN实验缺少该语义标记时，不应强行续训，应重新训练。

STGNCDE需要让自然三次样条接收原生缺失控制，不能被统一补零覆盖。因此为它显式注册 `prepare_control_traffic`，保留NaN进入样条；原有控制插值和伴随求导逻辑未改。其余基础点数据模型使用默认有限窗口路径。

新增12项：GRU/STGCN/DCRNN在none/standard下与额外GRU-log的训练/独立评估/精确续训；原始NaN/零目标与未知观测保持、训练区间统计及未来变更隔离；暖缓存保留NaN而窗口有限；Inf拒绝；STGNCDE注册入口仍保留NaN。

见 [数据窗口](../../../libcity/data/traffic_bundle.py)、[注册表](../../../libcity/model/runtime_registry.py)、[回归测试](../../../tests/test_runtime_missing_history.py)。

## 2. 在 MPS 上直接构造 Float64 指标张量

官方明确说明MPS不能创建Float64，要求Double的计算应在CPU执行；设置MPS fallback也不能解决类型分配限制。见 [PyTorch官方说明](https://docs.pytorch.org/docs/2.15/notes/mps.html#double-precision-types)。原通用指标先在原设备 `.double()`，在MPS上必然与此限制冲突；ETA、道路和风险指标存在同类调用。

新增公共 `metric_tensor()`：先detach；若设备是MPS，先转CPU；随后转换Float64。CPU/CUDA继续使用原设备上的Float64统计路径，归约结果保持在CPU累加。通用预测、风险排名/回归、ETA误差和道路重构全部采用此入口；与误差一起运算的目标及掩码也在同一设备，避免迁移后出现新的设备混用。

新增10项：CPU精度及detach；single/average与零掩码的预测指标；风险排名和回归；ETA与道路指标。受限Tensor在CPU存储数据，但声明MPS设备，并禁止设备内Double，用于验证必须先迁移再转换以及数值一致性。

**受限Tensor是路径模拟，不是MPS实机测试。** 本机Windows没有可用MPS；本轮修复确定的指标层代码冲突，不将静态/模拟检查写成Metal端到端认证，也不承诺全模型MPS算子覆盖。

见 [公共指标入口](../../../libcity/evaluator/runtime_metrics.py)、[风险指标](../../../libcity/evaluator/runtime_risk.py)、[ETA指标](../../../libcity/executor/task_evaluation.py)、[道路指标](../../../libcity/executor/road_reconstruction.py)、[回归测试](../../../tests/test_runtime_metric_devices.py)。

## 验证与范围

- 隔离导出原commit91源码后执行相同22项检查：19失败、3通过；另实际复现三基础模型standard训练错误。
- 新增22项，与数据/缓存/时间切分/控制样条/风险/任务/道路相关检查共 **136项通过**。
- 完整CPU回归：**2327项通过，0失败、0错误、0跳过**。
- 真实CUDA：NaN最早历史、standard归一化的GRU/STGCN/DCRNN分别21/8/20次实际更新，初始训练亦有19/7/18次更新；训练/独立评估/13轮精确续训通过。
- 发布示例选取GRU/STGNCDE/STWave/GAT/RNN/DeepTTE/GSNet，从仓库外执行绝对路径CLI；最小依赖环境五类任务再次检查。实际结果见机器报告。
- MPS硬件不可用，未执行实机测试；方案第8节继续延期。

证据：[本轮汇总](history-mps-validation.json)、[CUDA](history-mps-cuda.json)、[发布配置](history-mps-examples.json)、[完整CPU](final-clean-validation.json)。历史其他记录保留实际执行版本，不伪称本轮全部重跑。
