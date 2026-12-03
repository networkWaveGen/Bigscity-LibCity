# DCRNN CUDA AMP 稀疏乘法修复

最终硬件验收发现的新问题，独立追加提交，不改写此前迁移提交。

## 问题与原因

在真实 RTX 5060、PyTorch 2.10.0+cu128 上启用 CUDA Float16 AMP，DCRNN 在 `DiffusionLinear.forward` 的 `torch.sparse.mm(graph,x0)` 报错：`NotImplementedError: addmm_sparse_cuda not implemented for Half`。静态图和历史虽然是 Float32，外部 autocast 仍会把稀疏乘法降为 Half；该受支持版本的 CUDA 稀疏 COO 内核没有 Half 实现。CPU 上原先的验证无法证明这条 CUDA 路径可用。

## 修复

仅将拼接和图扩散放入当前输入设备的 `autocast(enabled=False)` 区域；Float16/BFloat16 扩散输入提升 Float32，图支持匹配工作类型，Float64 仍保留 Float64。离开该区域后，学习到的密集投影继续参与调用者的 AMP，未关闭整模型混合精度。显式匹配投影参数类型，以支持低精度模型参数。

保留原来的支持矩阵、Chebyshev 递推与跨支持顺序、参数和输出形状，没有替换稀疏算法、修改损失/课程学习或改变训练计数。没有新增依赖，也没有更改旧 commit。

## 验证

- 新增 **7 项检查**：扩散深度 0/1/2 与独立逐节点密集公式、全部输入/参数梯度逐项对照，保持 Float64；两种低精度输入、两个扩散深度在 CPU AMP 中观察真实稀疏调用，强制验证内核接收 Float32 且 autocast 已关闭，并验证反向有限。
- 连同既有图模型/课程训练检查 **15 项通过**。记录见 [专项报告](dcrnn-amp-validation.json)。
- 实际 CUDA Float16 AMP 的 GRU、STGCN、DCRNN、STGNCDE 四个完整生命周期通过；DCRNN 至第 13 轮有 **20 次实际更新**，中断续训与连续训练的模型、优化器、调度、GradScaler、训练计数、最佳权重、早停及全部 RNG/加载器状态逐项相同。前向钩子确认输入、参数和缓冲区均在 CUDA。完整最终硬件报告另见 `final-cuda-validation.json`。

硬件检查保留默认 GradScaler 初值，让短数据经过正常溢出校准后再验证实际更新；未把全部跳过更新算作训练通过。上述数字仅为功能与恢复验收，不是精度或性能基准。

commit78 的旧完整 CPU 回归为2246项；加入同类TGCN修复后，独立干净环境已完成 **2256项完整回归，0失败/错误/跳过**，并补齐实际硬件和交付审计，见 [最终验收](final_acceptance_zh.md) 与 [主线执行记录](remaining-work_execution_zh.md)。
