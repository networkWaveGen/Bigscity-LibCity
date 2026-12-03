# 缺失标签的教师强制反馈修复

检查基线为 commit94 `25658df`。三个报告均实际复现：DCRNN默认课程学习、ASTGNN教师阶段、Seq2Seq开启教师强制后报非有限预测；同一原子数据关闭DCRNN课程学习可训练。

| 编号 | Commit | 提交标题 | 内容 |
| --- | --- | --- | --- |
| commit95 | `f28a176` | fix: keep missing teacher labels out of decoder feedback | 只替换解码器反馈中的非有限标签分量，保留原始监督与掩码；覆盖同类入口。 |
| commit96 | `e22500b` | fix: bound ASTGNN attention masks to the logits dtype | CUDA扩展验证发现的独立Half掩码溢出，使用可表示的掩码常量。 |
| commit97 | 本次验收提交 | docs: record missing teacher feedback and AMP validation | 修复说明、当前回归和硬件/CLI证据、主线映射同步。 |

## 原因与反馈规则

上一轮解决的是历史 `X` 中的NaN；`y/y_raw` 中的缺失标签必须保留，以便计算有效监督数。本轮确认，训练入口直接将这些 `y` 作为下一步解码器输入，NaN会传播到后续仍有有效目标的位置。只屏蔽当前缺失位置的损失不能阻止这种传播。

新增轻量 `teacher_feedback(target, fallback)`，逐元素选择：有限标签仍按原策略反馈；NaN/Inf分量才采用因果回退值。函数不修改目标、不重新归一化、不detach预测，也不增加随机采样。有限零标签仍按原反馈策略使用；是否从损失中排除零，继续由原始目标及loss配置决定。

- DCRNN、Seq2Seq、TrafficRNN/TrafficLSTM及同类逐步解码，在缺失分量使用当前模型预测；其他节点和通道仍使用有效教师标签。
- ASTGNN维持原并行教师解码。初始输入为最后历史观测，后续只前向保持此前可用标签；连续缺失前缀退回初始历史，不读取未来标签，也不改成逐步重跑整个Transformer。
- 核查中确认MegaCRN、GTS、CCRNN、STG2Seq、ToGCN存在同类入口，一并使用相同反馈函数；ToGCN继续保留原有未知观测保持、已知未来特征和输入投影。

`y/y_raw` 仍保留NaN和真实零，传给loss的对象没有被填补。测试核对有效监督计数；全部标签缺失时，预测仍有限，但loss权重为零，原训练循环继续负责跳过无监督更新。推理接口仍不读取标签。既有有限标签计算与随机采样次数保持原语义。

代码：[公共反馈](../../../libcity/model/runtime_teacher.py)、[DCRNN](../../../libcity/model/traffic_speed_prediction/runtime_dcrnn.py)、[ASTGNN](../../../libcity/model/traffic_flow_prediction/runtime_astgnn.py)、[Seq2Seq](../../../libcity/model/traffic_speed_prediction/runtime_seq2seq.py)。

## 独立发现的 ASTGNN Half 掩码溢出

CUDA AMP验证在修复标签反馈后暴露另一问题：共享注意力函数把 `-1e9` 填入Half logits，超出其可表示范围。它与缺失标签无关，因此单独提交commit96。

掩码值改为 `max(-1e9, torch.finfo(scores.dtype).min)`。Float32/Float64以及可表示该值的BFloat16保留原常量；Half使用有限最小值。没有更改注意力结构、因果掩码或模型参数。四种dtype与独立密集公式对照，验证掩码概率为零及反向有限。

见 [实际注意力函数](../../../libcity/model/traffic_flow_prediction/ASTGNN.py) 和 [精度回归](../../../tests/test_runtime_astgnn_amp_mask.py)。

## 验证

- 教师反馈37项修复前32失败、5通过；包含三个实际原子数据训练错误和关闭DCRNN课程学习的成功对照。
- 新增37项反馈检查与相关既有检查合计180项通过：十个训练入口的部分分量/整步缺失、有限梯度、零/NaN目标不变、真实解码器反馈、AST因果前缀、全缺失零权重、随机状态不变、真实训练/独立评估/完整续训。
- Half掩码四种dtype修复前1失败、3通过；修复后连同原ASTGNN训练回归13项通过，与前述集合有重叠，不相加当作独立总数。
- commit95完整回归2364项通过；加入独立AMP修复后，最终完整回归 **2368项通过，0失败、0错误、0跳过**。
- 真实RTX5060 CUDA Float16 AMP：DCRNN/Seq2Seq训练12轮，ASTGNN教师12轮加微调1轮；从教师阶段第6轮中断后续训，与连续训练的模型/优化器/调度/GradScaler/早停/最佳权重/RNG/加载器及数据身份逐项相同。钩子确认实际CUDA解码器输入有限，初始中断阶段亦有实际更新。
- 五份相关公开配置在commit95完成20条训练/评估/续训CLI；它们不使用ASTGNN共享注意力，报告保留实际版本。最小依赖环境五类任务9条CLI再次通过。未声称重跑所有67份配置或完成MPS实机认证。

完整结果见 [本轮报告](teacher-missing-validation.json)、[CUDA记录](teacher-missing-cuda.json)、[公开配置](teacher-missing-examples.json)、[完整CPU](final-clean-validation.json) 和 [新增回归](../../../tests/test_runtime_teacher_missing.py)。已发布提交不改写，不添加co-author，不做源文件内容哈希校验；方案第8节仍延期。
