# TGCN 同类 CUDA AMP 稀疏投影修复

在 DCRNN 修复后的同类调用核查中，TGCNCell.graph_project 也在真实 CUDA Float16 AMP 下复现 `addmm_sparse_cuda not implemented for Half`。道路 ChebConv 的稀疏传播已有 autocast 保护；本批补齐 TGCN，保留 DCRNN 已有修复。

修复只覆盖历史/隐状态拼接和稀疏图传播：临时禁用当前输入设备的 autocast，Float16/BFloat16 输入提升 Float32，Float64 保留原精度，支持图匹配工作类型。退出该区域后，学习到的密集权重投影仍使用外部 AMP。没有关闭整模型 AMP，也没有改变图归一化、门控、正则项、参数、预测形状或续训协议。

新增 **3 项专项检查**：Float64 的完整投影和全部输入/状态/权重/偏置梯度与独立逐节点密集公式一致；两种低精度输入在 CPU AMP 下观察真实稀疏调用，确认接收 Float32、autocast 已关闭、反向有限。连同 DCRNN 精度检查和既有六个基础预测模型的参考/生命周期回归，共 **31 项通过**，见 [专项报告](tgcn-amp-validation.json)。

真实 RTX5060、PyTorch2.10.0+cu128 的 TGCN Float16 AMP 至第13轮有 **20次实际更新**，连续训练与中断续训的模型、优化器、学习率、GradScaler、最佳权重、早停及全部随机/加载器状态逐项相同，前向钩子确认输入/参数/缓冲区都在 CUDA。验证不将全部跳过更新当作训练成功。

commit82修复后的完整CPU回归已完成 **2256项通过，0失败/错误/跳过**，五模型实际CUDA Float16 AMP和精确续训重新汇总通过，见 [最终验收](final_acceptance_zh.md)。此前2253项属于修复前历史记录；没有用专项检查替代扩大验收，也不声称论文精度或全参数组合性能。
