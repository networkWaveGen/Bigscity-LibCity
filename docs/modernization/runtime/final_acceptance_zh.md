# LibCity 现代化方案最终执行与验收

**结论：`runtime-architecture-plan_zh.md` 第 1～7 节及主线收尾事项已完成验收；第 8 节延期事项保持延期。** 本页对应commit97补充验收，实际代码基于commit96 `e22500b`。缺失教师标签仅在解码器反馈中处理，原始监督和掩码保留；独立ASTGNN AMP掩码溢出也已修复，见 [本轮说明](teacher-missing_zh.md)。前轮 [NaN历史/MPS](history-mps_zh.md)、[道路/log/指标](split-log-metric_zh.md) 和 [模型问题](reported-issues_zh.md) 保留。MPS未做实机认证；commit97只更新文档和证据。

原清单 100 条任务—模型记录中，**91 条已迁移，89 个运行入口**；其余为七个明确延期的 Common 变体和两个开发模板。84 个神经模型入口均为 `nn.Module`，另有两个外部训练算法和三个直接评估算法。各条目的数据/训练入口、验证/续训能力、依赖和真实验证级别见 [迁移 CSV](model-migration.csv)，不能把模板或延期项算作仍未完成的实际模型。

## 方案逐项核对

| 方案要求 | 实际交付及证据 |
| --- | --- |
| 固定基线、分支和可复现前向 | `6ddc6ee` 已确认是当前分支祖先；历史 131 项基线与固定 GRU 权重/输入/目标/掩码/输出保存在 [baseline](baseline/environment.json) 和 [GRU 对照](baseline/gru.json)。阶段一、二的 CPU/CLI/API/扩展记录见 [执行记录](execution_zh.md)。 |
| 七个顶层目录职责、源码 CLI 与包内入口 | config/data/model/executor/evaluator/pipeline/utils 保留明确职责；run_model.py/run_hyper.py 只处理参数并调用包内入口。默认循环、辅助 step、独立 train、外部训练与直接评估均有实际模型和回归覆盖。 |
| 三层数据/实验配置、五个区块、优先级和组件切换 | 元信息只读；任务基准与模型适配分开；五区块合并、selector 整块替换、配置文件相对路径、importlib.resources 和 JSON 轻量校验由 `test_runtime_config_data.py` 验证。另实际解析所有 89 个预设，未发现预设改写各自任务默认窗口/切分/评估规则。见 [契约核查](final-contract-validation.json)。 |
| 优化器分组/冻结、三种调度、早停与记录器 | `components.py` 和 `train.py` 统一实现；step/epoch/metric、无有效目标不更新、累积尾批、min/max、早停、TensorBoard 可选及精确恢复由 `test_runtime_engine.py`、`test_runtime_graph_models.py`、`test_runtime_tasks.py` 和模型专项覆盖。 |
| CPU/CUDA/MPS 设备接口、AMP、梯度累积/裁剪与 TrainState | 设备显式传入，统一搬运批次；TrainState 保存 stage/epoch/batches_seen/optimizer_steps/最佳值/任务状态。CPU 完整回归、实际 CUDA AMP 验收见下；Windows无MPS；本轮修正共享指标在MPS上直接构造Double的代码冲突，通过受限Tensor验证迁CPU后转换的顺序，尚未做MPS实机端到端验证。 |
| 模型标准接口、无标签预测、辅助训练分离 | 84 个神经入口均为标准 Module；检查工厂源码没有持有 self.device/scaler/logger，静态 Tensor 随 buffer 保存，forward/辅助方法和纯推理由各模型专项及实际生命周期覆盖。所有 89 个工厂实际解析成功。 |
| 原子输入、DataBundle/只读 DatasetMetadata、任务适配 | 保留 .geo/.rel/.dyna/.ext 输入；批次为 Tensor 字典，五类任务均实际生成/训练或直接评估；变长轨迹、ETA 秒单位/JSON、道路向量、地图匹配输出由专项和公开示例覆盖。 |
| 历史/已知未来/目标分离、目标时间互斥、训练区间 scaler、原始掩码 | 独立数据语义提交为 `f9f75b0`，当前 `test_runtime_timeline.py` 验证窗口互斥、前序历史、未来信息隔离和 CRANN；各迁移模型另检查训练前缀拟合、真实节点 ID、原始 NaN/0。METR-LA 当前短跑另行复算原尺度指标。 |
| 五类任务与所有未延期模型覆盖 | 100 条记录与任务清单逐项匹配，生成器可重现 CSV，全部实际模型已迁移；[2368 项完整回归](final-clean-validation.json) 及 [67 份公开配置](final-examples-validation.json) 共同证明实际能力，不以导入成功代替训练验收。 |
| 统一调参、独立 trial、仅验证选优、最后一次测试 | 实际执行发布的 hyper_example.json 四组候选，四份独立配置/目录/权重；每个 trial 没有 eval 测试产物，唯一 selected-test 评估一次。见 [搜索记录](final-search-validation.json)；数据预处理变更/max Recall/拒绝不支持任务等另由 `test_runtime_tuning.py` 覆盖。Optuna/Ray 选型仍延期。 |
| train/evaluate/resume 入口、独立缓存/输出、完整产物 | 67 份配置共 **264 条实际命令**，含 197 次实验运行；逐项检查 **1472 个产物路径存在**，包括 resolved_config/runtime_info/run.log、metrics.jsonl、best/last、eval JSON/CSV 和按任务导出。独立评估不创建训练组件产物。 |
| 安全权重与完整状态续训 | 活跃检查点工具两处 torch.load 均显式 weights_only=True，旧后缀拒绝；best 为纯权重，last 保存优化器/调度/AMP/早停/最佳状态/任务及全部 RNG。CPU 模型专项和 CUDA 五模型均逐项比较连续/续训完整状态；没有以最终预测相近代替恢复正确。 |
| 切换默认入口、清理旧实现、更新文档 | 旧 ConfigParser、Batch、registry 工厂、Executor、pipeline/tuning 和旧检查点入口已移除；历史数学源码/配置只作参考。当前 README、依赖安装、示例和模型清单已同步；历史阶段报告明确保留当时范围与数量。 |
| 干净 CPU、仓库外绝对路径、系统只读、实数据、可用 GPU | 分别有独立安装/完整测试、全部公开 CLI、16 个实际拒写探针与七个场景、METR-LA 207 节点、RTX 5060 五模型的记录，见下。源码和原始数据权限未改动，临时副本权限已恢复并重新检查。 |

## 最终实际结果

- **干净 CPU：2368 passed，0 failed，0 errors，0 skipped。** 使用不继承系统包的独立 venv（本轮复用原隔离环境），已安装源码和完整测试需要的可选组，pip check 通过。Python3.12.13、PyTorch2.15.0+cpu、NumPy2.5.5；PyWavelets 模块/发行版本均为1.8.0。精确版本、安装命令和 XML 见 [记录](final-clean-validation.json)。commit78/79/82/86/90/93/95的2246/2253/2256/2271/2305/2327/2364项完整记录保留为历史；本次新增37项反馈与4项AMP检查包含在2368项中。
- **公开示例：67/67，264 条命令通过。** 按能力实际训练、独立评估和续训，覆盖五类任务；外部训练/直接算法按声明处理。全部声明的产物都存在，见 [记录](final-examples-validation.json)。原序列始于commit78，后续已分批重验；本轮五份教师训练配置在commit95完成20条CPU命令，commit96只修正这些配置不使用的ASTGNN注意力。逐模型保留实际版本；当前选中记录264条命令/197次运行/1472产物，各轮累计328条命令，不表示本轮重跑全部67份或做过MPS实测。
- **系统只读：16 个拒写探针、七个场景通过。** Git 跟踪源码副本与七份原子数据分别施加原生 Windows 当前身份继承的 deny Write/Delete，五类任务加 PDFormer/STGNCDE 从仓库外以绝对路径运行。缓存/输出独立可写；实际导入来自只读副本。结束后恢复权限，已有文件可写探针再次通过，见 [记录](final-readonly-validation.json)。此项、实数据与搜索保留原实际执行版本；后续修复没有改变只读路径/写出行为，GRU实数据与搜索路径也未修改。最小环境已在commit95重新运行，五类任务9条命令通过。没有声称另跑了一次只读完整 pytest。
- **核心依赖独立运行：五类任务通过。** 实际最小环境没有 TensorBoard/einops/Ray/Hyperopt/DGL/TorchText/torchdiffeq/PyWavelets/tslearn/Gensim/Infomap/FastDTW，仍完成 GRU/RNN/DeepTTE/LINE 的训练/独立评估与 HMMM 直接评估，见 [记录](final-minimal-validation.json)。
- **真实 CUDA：五模型 Float16 AMP 与完整精确恢复通过。** RTX5060、Python3.11.1、PyTorch2.10.0+cu128；GRU/STGCN/DCRNN/TGCN/STGNCDE 至第13轮分别有21/8/20/20/52次实际更新。连续训练和续训的模型、优化器、调度、GradScaler、最佳/早停及全部随机/加载器状态逐项相同；钩子确认输入、参数、缓冲区在 CUDA，见 [记录](final-cuda-validation.json)。校准时的全部跳过更新没有被当成训练成功。
- **实数据：METR-LA 前七天、207节点、12→12步。** 保留commit79源码单轮短训及独立评估一致的历史记录，导出 `[393,12,207,1]`；原尺度 masked MAE 独立复算 **8.680611**，12 个预测步 MAE/RMSE 均核对，见 [记录](final-metr-la-validation.json)。沿用先前归档转换的规则五分钟时钟/未使用坐标占位，没有假称恢复原始 archive 时间戳或真实几何。
- **有限搜索：四个候选、一次测试评估。** 只按验证分数选择最佳配置，见 [记录](final-search-validation.json)。

本轮另在commit90真实CUDA上运行log归一化GRU与scaler=none的GAT：分别续训至13/25轮，实际更新21/12次，初始训练阶段也有19/11次更新；模型/优化器/调度/AMP/早停/最佳/RNG/加载器与数据身份逐项相同。见 [本轮硬件记录](split-log-metric-cuda.json)。上述五模型记录保留实际commit86，没有改写成在commit90重跑。

本轮commit93另通过NaN最早历史、standard归一化的GRU/STGCN/DCRNN实际CUDA检查：13轮分别21/8/20次更新，初始阶段19/7/18次更新，完整连续/续训状态相同，见 [本轮CUDA记录](history-mps-cuda.json)。十项指标设备测试使用CPU存储的受限Tensor验证顺序；Windows本机无MPS，这些结果不代表Metal硬件测试。

本轮commit96的DCRNN/ASTGNN/Seq2Seq在真实CUDA Float16 AMP下使用NaN监督标签，解码器输入有限；教师阶段第6轮中断后完整恢复，ASTGNN还完成微调阶段。见 [本轮CUDA记录](teacher-missing-cuda.json)，三模型实际更新59/67/63次。CPU检查另核对原始目标、有效监督计数、全缺失零权重、因果前缀及随机状态。

## 最终新增修复与提交

| 编号 | 内容 |
| --- | --- |
| commit75 `3955c6a` | PDFormer 训练区间 DTW、真实聚类和模式前置组件。 |
| commit76 `364a6c6` | PDFormer 完整三路注意力、静态状态、课程/随机翻转及精确恢复。 |
| commit77 `eebc5a9` | STGNCDE 可微自然三次样条和独立数学验收。 |
| commit78 `ede2561` | STGNCDE 完整双向量场、真实伴随/直接求解与标准训练；所有未延期实际模型迁移完成。 |
| commit79 `73a71ee` | 最终 GPU 验收发现的 DCRNN 稀疏 Half 内核错误；图扩散 FP32、密集投影继续 AMP，见 [修复说明](dcrnn-amp_zh.md)。 |
| commit80 `6044ddd` | 最终逐项验收、机器报告、当前用法/依赖文档和方案勾选同步。 |
| commit81 `bc42129` | 补齐中文版 README 的当前入口/迁移数量、完整测试依赖和验收链接，与英文说明一致。 |
| commit82 `cb81bbc` | 同类核查修复 TGCN 稀疏 Half 内核错误，保留密集 AMP；31项相关检查与真实20次更新精确续训，见 [修复说明](tgcn-amp_zh.md)。 |
| commit83 `161bc77` | 当时新增代码后的2256项完整CPU、五模型实际CUDA汇总，以及全部最终文档/版本说明同步。 |
| commit84 `117c554` | 修复DCRNN加权道路支持图与旧错配图加载。 |
| commit85 `b024c0b` | 固定LINE切分/负采样种子身份，拒绝换种子续训与评估。 |
| commit86 `6dc5fd6` | 修复STGCN多变量滚动通道，保持未知观测历史值。 |
| commit87 `6798a61` | 当时2271项完整回归、五模型CUDA、公开LINE和最小环境复验及说明同步。 |
| commit88 `cff1c57` | 道路检查点约束实际训练/验证/测试节点及种子。 |
| commit89 `2e64885` | Tensor的log归一化保留梯度、设备与dtype。 |
| commit90 `ad20d7a` | 非交通masked名称与直接评估非法指标明确拒绝。 |
| commit91 `d5999b6` | 当时2305项完整回归、两个新CUDA组合、道路公开示例与文档同步。 |
| commit92 `00052c1` | 默认点数据历史NaN在原尺度补零，STGNCDE保留原生控制。 |
| commit93 `f77518b` | MPS指标先迁CPU再Float64，覆盖四条共享评估路径。 |
| commit94 `25658df` | 当时2327项完整回归、NaN历史三模型CUDA与代表CLI；MPS仅受限路径回归。 |
| commit95 `f28a176` | 十个入口的缺失教师反馈保护，标签与掩码保持。 |
| commit96 `e22500b` | 独立修复ASTGNN Half注意力掩码溢出。 |
| commit97 本次验收提交 | 2368项完整回归、真实NaN标签三模型CUDA及CLI证据。 |

完整逐批修改与前序提交映射见 [主线执行记录](remaining-work_execution_zh.md)。所有交付均为正常新增提交，不重写已发布历史，不加 co-author；没有进行源文件内容哈希校验。

## 复验与范围

普通运行只安装实际模型需要的组。完整回归显式安装测试所需后端：

```text
python -m pip install -e '.[dev,dtw,embeddings,ode,statistics,transformer,multispans,wavelet,pdformer]'
python -m pip check
python -m pytest -q
```

精确已验证版本列在 final-clean-validation.json 的 constraints 中。公开训练/评估/续训命令见 [示例](../../../examples/README.md)。

第8节的 YAML/TOML、强类型 Schema 深化、37 个特殊 Dataset 的深度整理、七组 Common 合并、调参后端选型、wheel/Docker 分发、多机多卡和重型 LLM 集成继续延期；AgentCity 不在本轮范围。小夹具/短训练证明功能和数学/状态契约，不承诺论文精度、所有超参数组合的性能、全模型 GPU 或不可用的 MPS 硬件认证。
