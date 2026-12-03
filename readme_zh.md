> 现代化改造分支：LibCity 方案的非延期主线已完成。参见[源码用法与依赖](docs/modernization/runtime/README_zh.md)、[最终逐项验收](docs/modernization/runtime/final_acceptance_zh.md)和[当前模型迁移表](docs/modernization/runtime/model-migration.csv)；第8节延期事项及 AgentCity 不在本轮范围。

![](https://bigscity-libcity-docs.readthedocs.io/en/latest/_images/logo.png)

------

[![ACM SIGSpatial](https://img.shields.io/badge/ACM%20SIGSPATIAL'21-LibCity-orange)](https://dl.acm.org/doi/10.1145/3474717.3483923) [![Python](https://img.shields.io/badge/Python-3.11%2B-blue)](https://www.python.org/) [![Pytorch](https://img.shields.io/badge/Pytorch-2.6%2B-blue)](https://pytorch.org/) [![License](https://img.shields.io/badge/License-Apache%202.0-blue)](./LICENSE.txt) [![star](https://img.shields.io/github/stars/LibCity/Bigscity-LibCity?style=social)](https://github.com/LibCity/Bigscity-LibCity/stargazers) [![fork](https://img.shields.io/github/forks/LibCity/Bigscity-LibCity?style=social)](https://github.com/LibCity/Bigscity-LibCity/network/members)

# LibCity（阡陌）

[主页](https://libcity.ai/) | [文档](https://bigscity-libcity-docs.readthedocs.io/zh_CN/latest/#) | [数据集](https://github.com/LibCity/Bigscity-LibCity-Datasets) | [会议论文](https://dl.acm.org/doi/10.1145/3474717.3483923) | [长文论文](https://arxiv.org/abs/2304.14343) | [论文列表](https://github.com/LibCity/Bigscity-LibCity-Paper) | [实验工具](https://github.com/LibCity/Bigscity-LibCity-WebTool) | [EA&B论文](https://arxiv.org/abs/2308.12899) | [英文版](https://github.com/LibCity/Bigscity-LibCity/blob/master/readme.md)

LibCity 是一个统一、全面、可扩展的代码库，为交通预测领域的研究人员提供了一个可靠的实验工具和便捷的开发框架。 我们的库基于 PyTorch 实现，并将与交通预测相关的所有必要步骤或组件包含到系统的流水线中，使研究人员能够进行全面的对比实验。 我们的库将有助于交通预测领域的标准化和可复现性。

LibCity 目前支持以下任务：

* 交通状态预测
  * 交通流量预测
  * 交通速度预测
  * 交通需求预测
  * 起点-终点（OD）矩阵预测
  * 交通事故预测
* 轨迹下一跳预测
* 到达时间预测
* 路网匹配
* 路网表征学习

## Features

* **统一性**：LibCity 构建了一个系统的流水线以在一个统一的平台上实现、使用和评估交通预测模型。 我们设计了统一的时空数据存储格式、统一的模型实例化接口和标准的模型评估程序。

* **全面性**：复现覆盖 9 个交通预测任务的 74 个模型，形成了全面的模型库。 同时，LibCity 收集了 52 个不同来源的常用数据集，并实现了一系列常用的性能评估指标和策略。

* **可扩展性**：LibCity 实现了不同组件的模块化设计，允许用户灵活地加入自定义组件。 因此，新的研究人员可以在 LibCity 的支持下轻松开发新模型。

## LibCity News

[![new](https://github.com/RUCAIBox/RecBole/raw/master/asset/new.gif)](https://github.com/RUCAIBox/RecBole/blob/master/asset/new.gif) **04/12/2024**: 我们推出了LibCity算法库的MindSpore版本—M-LibCity v0.1。目前版本已支持包括交通状态预测、轨迹下一跳预测及到达时间预测等9项关键的交通预测任务。除此之外，M-LibCity还支持在GPU/NPU等多种后端上利用多卡并行对训练和推理进行加速。详细信息和进一步资源，请访问此[链接](https://github.com/LibCity/M-LibCity)。

[![new](https://github.com/RUCAIBox/RecBole/raw/master/asset/new.gif)](https://github.com/RUCAIBox/RecBole/blob/master/asset/new.gif) **11/04/2023**: 我们基于LibCity提出的创意项目"纵横"荣获第九届中国研究生智慧城市技术与创意设计大赛一等奖！ [Weixin](https://mp.weixin.qq.com/s/rAiTaVtnG9Kub_BBW502qw)

[![new](https://github.com/RUCAIBox/RecBole/raw/master/asset/new.gif)](https://github.com/RUCAIBox/RecBole/blob/master/asset/new.gif)**08/24/2023:** 我们发表了题为 *Unified Data Management and Comprehensive Performance Evaluation for Urban Spatial-Temporal Prediction [Experiment, Analysis & Benchmark]* 的论文，包括（1）城市时空数据的统一存储格式，（2）城市时空预测模型的技术发展路线图，（3）使用 18 个模型和 20 个数据集进行的广泛实验和性能评估。[[Paper]](https://arxiv.org/abs/2308.12899).

[![new](https://github.com/RUCAIBox/RecBole/raw/master/asset/new.gif)](https://github.com/RUCAIBox/RecBole/blob/master/asset/new.gif)**06/20/2023:** 我们发布了2015年11月采集的北京轨迹数据集，包括1018312条轨迹。我们从OpenStreetMap获得了相应的路网数据，并对轨迹数据进行了预处理，得到了与路网相匹配的北京轨迹数据集，我们相信这个数据集可以促进城市轨迹挖掘任务的发展。**请参考此[链接](https://github.com/aptx1231/START)获取数据，并保证此数据仅用于研究目的**。

[![new](https://github.com/RUCAIBox/RecBole/raw/master/asset/new.gif)](https://github.com/RUCAIBox/RecBole/blob/master/asset/new.gif) **06/04/2023**: LibCity 荣获第三届中国科学开源软件创意大赛**二等奖**！[Weixin](https://mp.weixin.qq.com/s?__biz=MzA3NzM4OTc4Mw==&mid=2454775999&idx=1&sn=881a31468c5cd472ed72967b487837cf&chksm=88f68207bf810b1157ac622ae0beba0a1f2ca8ece38fa5c743c4e082c30d9e27d23b92b61530&scene=126&sessionid=1687198811#rd)

[![new](https://github.com/RUCAIBox/RecBole/raw/master/asset/new.gif)](https://github.com/RUCAIBox/RecBole/blob/master/asset/new.gif) **04/27/2023**: 我们发表了一篇题为 *LibCity： A Unified Library Towards Efficient and Comprehensive Urban Spatial-Temporal Prediction*的长文，其中提供了 LibCity 的更多详细信息。[[Paper]](https://arxiv.org/abs/2304.14343).

[![new](https://github.com/RUCAIBox/RecBole/raw/master/asset/new.gif)](https://github.com/RUCAIBox/RecBole/blob/master/asset/new.gif) **11/19/2022**: 我们在LibCity上开发的基于自注意力机制的交通流预测模型**PDFormer**被**AAAI2023**接受，详情请查看此[链接](https://github.com/BUAABIGSCity/PDFormer)。

[![new](https://github.com/RUCAIBox/RecBole/raw/master/asset/new.gif)](https://github.com/RUCAIBox/RecBole/blob/master/asset/new.gif) **08/05/2022**: 我们为LibCity开发了一个**实验管理工具**，允许用户在一个可视化的界面中完成实验。代码库的链接是[这里](https://github.com/LibCity/Bigscity-LibCity-WebTool)。一些中文介绍：[Weixin](https://mp.weixin.qq.com/s?__biz=MzA3NzM4OTc4Mw==&mid=2454773897&idx=1&sn=e09cc3fc7dd772a579dd10730f8fadd8&chksm=88f68a31bf810327849442c6af4bf59d5042dfb9871247239a49f070dbeb9f321b41706da157&scene=126&&sessionid=1669002707#rd), [Zhihu](https://zhuanlan.zhihu.com/p/550605104)

**04/27/2022**: 我们发布了LibCity **v0.3**的第一个版本，最新版本支持9种时空预测任务，涵盖60多个预测模型和近40个城市时空数据集。

**11/24/2021**: 我们在知乎提供了一些LibCity的介绍性教程（中文）, [link1](https://zhuanlan.zhihu.com/p/401186930), [link2](https://zhuanlan.zhihu.com/p/400814990), [link3](https://zhuanlan.zhihu.com/p/400819354), [link4](https://zhuanlan.zhihu.com/p/400821482), [link5](https://zhuanlan.zhihu.com/p/401190615), [link6](https://zhuanlan.zhihu.com/p/436191860)....

**11/10/2021**: 我们提供一份文件，详细描述了LibCity所定义的[原子文件](https://bigscity-libcity-docs.readthedocs.io/zh_CN/latest/user_guide/data/atomic_files.html)的格式。你可以在此下载[英文版](https://libcity.ai/A-Unified-Storage-Format-of-Traffic-Data-Atomic-Files-in-LibCity.pdf)和[中文版](https://libcity.ai/LibCity%E4%B8%AD%E4%BA%A4%E9%80%9A%E6%95%B0%E6%8D%AE%E7%BB%9F%E4%B8%80%E5%AD%98%E5%82%A8%E6%A0%BC%E5%BC%8F-%E5%8E%9F%E5%AD%90%E6%96%87%E4%BB%B6.pdf)，了解详情。

**11/07/2021**: 我们在ACM SIGSPATIAL 2021 Local Track上做了一个演讲，介绍LibCity。你可以在这里下载[LibCity演讲幻灯片（中文）](https://libcity.ai/LibCity-城市时空预测深度学习开源平台.pdf)和[LibCity基础教程幻灯片（中文）](https://libcity.ai/LibCity-中文Tutorial.pptx)。

**11/07/2021**: 我们在ACM SIGSPATIAL 2021 Main Track上做了一个演讲，介绍LibCity。以下是[演讲视频（英文）](https://www.bilibili.com/video/BV19q4y1g7Rh/)和[演讲幻灯片（英文）](https://libcity.ai/LibCity-Presentation.pdf)。

## Overall Framework

![](https://bigscity-libcity-docs.readthedocs.io/en/latest/_images/framework.png)

* **Configuration Module**: 负责管理框架中涉及的所有参数。
* **Data Module**: 负责加载数据集和数据预处理操作。
* **Model Module**: 负责初始化基线模型或自定义模型。
* **Evaluation Module**: 负责通过多个指标评估模型预测结果。
* **Execution Module**: 负责模型训练和预测。

## Installation

本分支从源码安装，要求 Python 3.11+、PyTorch 2.6+、NumPy 2；实际版本范围见 [pyproject.toml](pyproject.toml)。先获取本仓库的 refactor/libcity-modernization 分支，再执行以下命令。示例不依赖预先下载的数据，输出写到仓库外。

## Quick-Start

```powershell
python -m pip install -e .
python tools/make_runtime_fixture.py --directory ../libcity-demo
python run_model.py train --config ../libcity-demo/gru.json --set runtime.exp_id=train
python run_model.py evaluate --config ../libcity-demo/gru.json --checkpoint ../libcity-demo/runs/train/checkpoints/best.pt --set runtime.exp_id=evaluate
python run_model.py train --config ../libcity-demo/gru.json --resume ../libcity-demo/runs/train/checkpoints/last.pt --set training.epochs=3 --set runtime.exp_id=resumed
python run_hyper.py --config ../libcity-demo/gru.json --space hyper_example.json --max-trials 4
```

入口使用 train/evaluate 子命令和五区块 JSON，不再接受旧扁平参数。JSON 相对路径以配置文件所在目录为准。Python 调用 `libcity.pipeline.experiment.run_experiment`；超参搜索只比较验证集，选定模型后测试一次。

当前支持 **89 个运行时入口、91 个任务—模型条目**，覆盖五类任务；原清单剩余九条仅为七个明确延期的 Common 变体和两个开发模板，全部未延期实际模型均已迁移。67 份公开模型配置已完成264条实际命令；保留的参考源码不构成第二套执行入口。详见 [完整迁移表](docs/modernization/runtime/model-migration.csv)、[可运行示例](examples/README.md) 与 [最终验收](docs/modernization/runtime/final_acceptance_zh.md)。

数据按目标时间窗口互斥切分，归一化只拟合训练区间；原子文件格式保留。一次实验的配置、日志、指标、best.pt、last.pt、预测均写入独立运行目录。best.pt 为纯权重，last.pt 为完整安全续训状态，旧检查点格式不自动兼容。

## TensorBoard Visualization

默认不依赖 TensorBoard。安装 `python -m pip install -e '.[tensorboard]'`，训练时追加 `--set runtime.tensorboard=true`，之后运行 `tensorboard --logdir ../libcity-demo/runs/train/tensorboard`。独立评估不创建训练 writer。

完整回归会验证可选后端，安装 `python -m pip install -e '.[dev,dtw,embeddings,ode,statistics,transformer,multispans,wavelet,pdformer]'` 后运行 `python -m pytest -q`；普通模型只需自身组件。独立新CPU环境2368项通过，RTX5060五个代表模型的Float16 AMP与完整精确续训通过，系统只读/实数据/有限搜索均有实际记录；没有声称不可用的MPS或全模型精度认证。详见 [最终验收](docs/modernization/runtime/final_acceptance_zh.md)。

## Reproduced Model List

LibCity 中所复现的全部模型列表见[文档](https://bigscity-libcity-docs.readthedocs.io/zh_CN/latest/user_guide/model.html)，在这里你可以看到模型的简称和对应的论文及引用文献。

## Tutorial

下列上游资料作为参考索引，当前分支的接口以本地使用指南和 examples 为准。

为了方便用户使用 LibCity，我们为用户提供了一些入门教程：

- 我们在 ACM SIGSPATIAL 2021 Main Track 以及 Local Track 上都进行了演讲，相关的演讲视频和Slide见我们的[主页](https://libcity.ai/#/tutorial)（中英文）。
- 我们在文档中提供了入门级教程（中英文）。
  - [Install and quick start](https://bigscity-libcity-docs.readthedocs.io/en/latest/tutorial/install_quick_start.html)  & [安装和快速上手](https://bigscity-libcity-docs.readthedocs.io/zh_CN/latest/tutorial/install_quick_start.html)
  - [Run an existing model in LibCity](https://bigscity-libcity-docs.readthedocs.io/en/latest/tutorial/run_model.html) & [运行LibCity中已复现的模型](https://bigscity-libcity-docs.readthedocs.io/zh_CN/latest/tutorial/run_model.html)
  - [Add a new model to LibCity](https://bigscity-libcity-docs.readthedocs.io/en/latest/tutorial/add_model.html)  & [在LibCity中添加新模型](https://bigscity-libcity-docs.readthedocs.io/zh_CN/latest/tutorial/add_model.html)
  - [Tuning the model with automatic tool](https://bigscity-libcity-docs.readthedocs.io/en/latest/tutorial/hyper_tune.html) & [使用自动化工具调参](https://bigscity-libcity-docs.readthedocs.io/zh_CN/latest/tutorial/hyper_tune.html)
  - [Visualize Atomic Files](https://bigscity-libcity-docs.readthedocs.io/en/latest/tutorial/data_visualization.html) & [原子文件可视化](https://bigscity-libcity-docs.readthedocs.io/zh_CN/latest/tutorial/data_visualization.html)
- 为了便于国内用户使用，我们在知乎上提供了入门教程（中文）。
  - [LibCity：一个统一、全面、可扩展的交通预测算法库](https://zhuanlan.zhihu.com/p/401186930)
  - [LibCity入门教程（1）——安装与快速上手](https://zhuanlan.zhihu.com/p/400814990)
  - [LibCity入门教程（2）——运行LibCity中已复现的模型](https://zhuanlan.zhihu.com/p/400819354)
  - [LibCity入门教程（3）——在LibCity中添加新模型](https://zhuanlan.zhihu.com/p/400821482)
  - [LibCity入门教程（4）—— 自动化调参工具](https://zhuanlan.zhihu.com/p/401190615)
  - [北航BIGSCity课题组提出LibCity工具库：城市时空预测深度学习开源平台](https://zhuanlan.zhihu.com/p/436191860)

## Contribution

LibCity 主要由北航智慧城市兴趣小组 ([BIGSCITY](https://www.bigcity.ai/)) 开发和维护。 该库的核心开发人员是 [@aptx1231](https://github.com/aptx1231) 和 [@WenMellors](https://github.com/WenMellors)。

若干共同开发者也参与了模型的复现，其贡献列表在 [贡献者列表](./contribution_list.md) 。

如果您遇到错误或有任何建议，请通过 [提交issue](https://github.com/LibCity/Bigscity-LibCity/issues) 的方式与我们联系。您也可以通过发送邮件的方式联系我们，邮箱为bigscity@126.com。

## Cite

该工作已被ACM SIGSPATIAL 2021接收。如果您认为LibCity对您的科研工作有帮助，请引用我们的[论文](https://dl.acm.org/doi/10.1145/3474717.3483923)。

```
@inproceedings{10.1145/3474717.3483923,
  author = {Wang, Jingyuan and Jiang, Jiawei and Jiang, Wenjun and Li, Chao and Zhao, Wayne Xin},
  title = {LibCity: An Open Library for Traffic Prediction},
  year = {2021},
  isbn = {9781450386647},
  publisher = {Association for Computing Machinery},
  address = {New York, NY, USA},
  url = {https://doi.org/10.1145/3474717.3483923},
  doi = {10.1145/3474717.3483923},
  booktitle = {Proceedings of the 29th International Conference on Advances in Geographic Information Systems},
  pages = {145–148},
  numpages = {4},
  keywords = {Spatial-temporal System, Reproducibility, Traffic Prediction},
  location = {Beijing, China},
  series = {SIGSPATIAL '21}
}
```

对于新发布的长文，请这样引用：

```
@article{libcitylong,
  title={LibCity: A Unified Library Towards Efficient and Comprehensive Urban Spatial-Temporal Prediction},
  author={Jiang, Jiawei and Han, Chengkai and Jiang, Wenjun and Zhao, Wayne Xin and Wang, Jingyuan},
  journal={arXiv preprint arXiv:2304.14343},
  year={2023}
}
```

## License

LibCity 遵循 [Apache License 2.0](https://github.com/LibCity/Bigscity-LibCity/blob/master/LICENSE.txt) 协议。

## Stargazers

[![Stargazers repo roster for @LibCity/Bigscity-LibCity](https://reporoster.com/stars/LibCity/Bigscity-LibCity)](https://github.com/LibCity/Bigscity-LibCity/stargazers)

## Forkers

[![Forkers repo roster for @LibCity/Bigscity-LibCity](https://reporoster.com/forks/LibCity/Bigscity-LibCity)](https://github.com/LibCity/Bigscity-LibCity/network/members)
