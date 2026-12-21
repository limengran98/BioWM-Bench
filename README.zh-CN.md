![BioWM-Bench 生物世界模型评测，23 个实验来源，8 项任务，19 种方法，406 项评测设置](docs/assets/biowm.svg)

<p align="center">
  <a href="README.md">English</a> &nbsp;·&nbsp;
  <a href="#八项任务">八项任务</a> &nbsp;·&nbsp;
  <a href="#快速开始">快速开始</a> &nbsp;·&nbsp;
  <a href="reports/README.md">结果索引</a> &nbsp;·&nbsp;
  <a href="docs/external-benchmark.md">评测自己的模型</a> &nbsp;·&nbsp;
  <a href="scripts/README.md">复现与检查</a>
</p>

**生物世界模型能预测接下来的变化吗？看到新观测后能改进预测吗？它能据此选择下一次测量吗？** BioWM-Bench 分别检验这三种能力。在每项比较中，模型与参照用相同的留出结果评分。

我们从 **23 个实验来源**出发，根据实验能提供的输入、能核对的结果和 **19 种方法**各自的适用范围，确定了 **182 个来源与方法的组合**。同一组合可以支持多项任务，也可以在不同条件下接受检验，共得到 **406 项评测设置**。

**0.6.0 版** 合入 Devo、CellFlow、ExtraTrees 和 RBF-KRR 的 56 项评测，其中 24 项为群体分布预测、32 项为跨条件迁移。公开 [406 项设置的未舍入得分](reports/expanded/settings_406.csv)、[1,595 组配对得分](reports/expanded/paired_1595.csv)、[训练适配代码](scripts/flow/README.md)和[逐来源接入清单](docs/access.csv)。

## 八项任务

| 任务 | 实验要回答的问题 | 来源数 | 方法数 | 设置数 | 文件编号 |
|:---|:---|---:|---:|---:|:---:|
| **A** · 单细胞轨迹 | 同一个细胞的信号接下来怎样变化？ | 13 | 8 | 104 | `A1` |
| **B** · 细胞群体 | 群体中不同细胞状态的分布会怎样变化？ | 6 | 8 | 48 | `A2` |
| **C** · 蛋白水平 | 根据早期轨迹，能否预测最后测得的蛋白水平？ | 1 | 3 | 3 | `A3` |
| **D** · 预测更新 | 多看到一次测量，能把预测误差降低多少？ | 10 | 8 | 80 | `A4` |
| **E** · 跨条件迁移 | 换到新的实验条件，预测还能有多准？ | 6 | 11 | 55 | `B` |
| **F** · 反馈校正 | 用已知结果上的误差做校正，能改善后续预测吗？ | 1 | 2 | 2 | `C` |
| **G** · 测量选择 | 预算有限时，下一次应测哪个组、拍哪个位置？ | 4 | 10 | **98** | `D` |
| **H** · 测量时刻选择 | 只能拍摄一次时，何时拍摄能捕获更多信号峰？ | 2 | 8 | **16** | `H` |
| **合计** | **来源与方法分别去重** | **23** | **19** | **406** | |

**155** 项预测 · **137** 项适应与泛化 · **114** 项测量决策

[19 种方法的任务分布](reports/README.md#method-coverage) · [原有 238 项统计](reports/reconstruction/paired_statistics.tsv) · [96 项成像位置选择](reports/decision_expanded/summary.csv) · [98 项决策索引](reports/decision_expanded/decision_index.csv) · [16 项时刻选择](reports/decision_expanded/timing_settings.csv)

## 上一轮拍到的图像能帮助选择下一轮拍摄的位置吗？

假设显微镜每轮只能给一个位置多拍一张图。我们回放了三个来源的 **43 批**成像记录，在所有位置上检验后续四帧的预测。按模型预测的变化幅度选点时，**24 个来源与预测器组合**的平均误差均低于均匀随机选择，降幅为 **0.025% 至 4.811%**。

| 多轮选择 · 每轮一个位置 | 优于随机 | 用上次补测结果排序后进一步改善 |
|:---|---:|---:|
| 优先选择预测变化最大的位置 | **24/24** | **17/24** |
| 优先选择 GRU、TCN 和 Transformer 分歧最大的位置 | 23/24 | 6/24 |

最后一列仅在排序时遮住上一次补测结果。各策略始终用各自取得的全部观测做预测。同一批观测在不同预算和策略下重复使用。[决策实验报告](reports/decision_expanded/README.md)列出了 GRU 主要比较、两档预算的结果和离线回放的局限。

[配对差值与折间标准差](reports/decision_expanded/contrasts.csv) · [逐折分数](reports/decision_expanded/folds.csv) · [离线核验](scripts/README.md#measurement-decisions)

## 轨迹预测最准的模型，能选出最好的拍摄时刻吗？

在两项研究中，GRU 的平均轨迹误差都最低。让八种模型根据预测轨迹选择拍摄时刻时，捕获信号峰最多的都是 Latent ODE。

| 实验 | GRU | Latent ODE | 固定时刻 | 根据刺激日程直接选时 |
|:---|---:|---:|---:|---:|
| optoFGFR | 52.87% | 53.72% | 35.67% | **69.75%** |
| 酵母应激 | 64.23% | 80.12% | 91.04% | **91.12%** |

表中为清晰峰的平均命中率。酵母实验中，按训练数据选定的固定时刻已经能捕获大部分信号峰。[评分方法](reports/README.md#measurement-timing) · [各重复的分数](reports/decision_expanded/timing_replicates.csv)

```bash
python -m biowm benchmark reference --paper-task H
```

## 快速开始

使用 **Python 3.10 或更新版本**。查询成绩和运行评分示例只依赖 NumPy。

```bash
git clone https://github.com/limengran98/BioWM-Bench.git
cd BioWM-Bench
python -m pip install .
biowm benchmark summary
biowm benchmark methods
biowm benchmark support
biowm benchmark reference --paper-task E --source O09 --method CellFlow --groups
biowm benchmark reference --paper-task D --source S04 --method B03
```

最后一行查询 GRU 在 S04 上更新 ERK 信号预测的结果。看过新读数后，GRU 在三个留出采集日上的平均归一化绝对误差为 **0.1457**。如果沿用最后一次读数，误差为 **0.2290**。在[配对统计表](reports/reconstruction/paired_statistics.tsv)中搜索 `F150`，还可以看到直接预测未来四帧的岭回归误差为 **0.2113**，以及各组误差差值的均值和标准差。

> 用 `--paper-task` 查询论文里的 A–H，用 `--task` 查询文件里的原编号。例如 `--paper-task D` 和 `--task A4` 都表示预测更新。[归档的 v0.1.0 安装包](release-assets/v0.1.0/)仅支持原编号。 运行 `biowm benchmark reference --paper-task G --source S05 --method B03` 可查看一个组合的四项位置选择设置。给 `benchmark summary` 或 `benchmark reference` 加上 `--archive-v1` 可查看原有目录。

### 给自己的预测打分

[43 个任务与来源组合](docs/access.csv)按数据获取方式和可提交内容分列。**主命令行提供 30 个组合，覆盖 15 项研究**。另外两条路径需要使用仓库中的脚本。所有评测在本地运行，没有隐藏测试服务器。

| 入口 | 可用范围 | 数据与限制 |
|---|---|---|
| [主命令行](docs/external-benchmark.md) | 8 项任务。包括 A 的 13 个来源和 D 的 10 个来源 | 6 个组合使用随包数据，5 个组合读取源档案，另 19 个组合需要根据原始研究文件生成采集清单 |
| [群体与迁移脚本](docs/population-submissions.md) | B 和 E 共 13 个 RNA 方案，新增 10 个不同组合 | 需自备与归档划分匹配的矩阵。O09 的 E 与主命令行有重叠。提交初始预测，评分器按既定规则使用反馈 |
| [成像选点脚本](docs/location-policies.md) | G 的 S05、S06、S07，共 96 项设置 | 直接用仓库内的回放数据提交新策略，八个预测器固定 |

使用 `biowm benchmark support --json` 查看主命令行和附加脚本的范围。安装包不含所有研究的原始数据，也不包含历史模型权重。[核验说明](reports/expanded/README.md)记录了成绩与接口的检查方法。旧版 350 项设置可通过 `--archive-v2` 查询。

以下示例直接使用仓库中的 S04 数据包。

```bash
python -m zipfile -e release-assets/v0.1.0/s04-a1-a4-v1.zip work/
biowm benchmark baseline --paper-task D --bundle work/s04-a1-a4-v1 \
  --output work/persistence
biowm benchmark score --paper-task D --bundle work/s04-a1-a4-v1 \
  --predictions work/persistence --model persistence-v1 \
  --track controlled --output work/score.json
```

两次预测都针对未来相同的四帧。看到新读数前，参照误差应为 **0.321961**，看到后为 **0.228993**。接入自己的模型时，可参考 [NumPy 示例](examples/s04_linear.py)和[输入输出格式与评分说明](docs/external-benchmark.md)。

## 怎样读结果

同一设置内按留出组等权平均。A 至 G 比较平均误差，越低越好。H 比较平均命中率，越高越好。先看每项任务中模型与原参照的差异，再看加入其他简单预测器后，结论是否仍然成立。[结果索引](reports/README.md)列出了八项任务的对照和胜出数。

**群体预测（B）。** 在 48 项设置中，5 项的模型误差低于沿用最近一次实测分布的误差，15 项低于按训练集平均变化外推的误差。仅 1 项同时优于两种参照。[查看各任务对照](reports/expanded/overview.csv)

预测更新（D）的额外降幅为正，表示模型的误差降幅大于持续预测的误差降幅，更新后的误差仍可能更高。

同一个采集组可能被多种方法使用，A 与 D 也共享部分预测终点。请按任务比较，并结合[置信区间](reports/reconstruction/paired_intervals.tsv)和[来源级汇总](reports/reconstruction/by_source.csv)判断结果能否推广。

## 仓库导航

| 入口 | 内容 |
|---|---|
| [`biowm/`](biowm/) · [`configs/`](configs/) | 评分器、模型实现、数据来源和评测协议 |
| [`examples/`](examples/) · [`release-assets/`](release-assets/v0.1.0/) | 模型示例、S04 数据包、归档文件及校验值 |
| [`reports/`](reports/README.md) | 逐任务和逐方法结果、配对比较与补充实验 |
| [`scripts/`](scripts/README.md) · [`tests/`](tests/) | 复现命令、统计校验和集群运行脚本 |
| [来源审计](docs/implementation-audit.md) · [开发记录](docs/development-history.zh-CN.md) | 任务适用性、早期候选组合和集群复跑说明 |

各来源的数据使用条款不同。再分发前请查阅[数据登记表](configs/datasets.json)、[随包数据的来源及授权说明](biowm/panels/NOTICE.md)和 [S04、S07 的来源说明](docs/external-benchmark.md)。
