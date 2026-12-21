# 输入历史、已知计划与预测起点消融

本目录保留 CCI H100 首跑与独立复跑通过核验的候选结果。表格按来源、留出折和实验方案记录误差。A1 使用冻结前缀和测试窗口，A2 使用冻结的目标快照与评分细胞。正式评测索引沿用原协议。

## A1 的输入信息

用 B03 在 M05、S04 和 S02 上比较完整输入历史、只保留最后实测帧以及保持当前值。M05 上完整历史与仅末帧的折均 nMAE 分别为 0.6190 和 0.6262，保持当前值为 0.5256。S04 上三项分别为 0.1457、0.2612 和 0.2290。[逐折结果](a1-folds.csv) · [核验汇总](verified-summary.json)

S02 补齐五个原留出折上的二乘二消融。提供已记录的未来输入计划后，仅末帧的折均 nMAE 从 0.1292 降至 0.1054，完整历史的 nMAE 从 0.1242 降至 0.0924。在同样提供计划时，加入历史继续降低 nMAE，峰时 MAE 从 3.02 分钟降至 2.57 分钟。峰时只对目标完整且具有满足突出度条件的唯一内部峰值轨迹评分。[S02 逐折结果](followup/a1-s02-factorial-folds.csv) · [核验汇总](followup/verified-summary.json)

## 群体预测（论文任务 B，文件标识 A2）

模型和参照从最近一次实测分布出发，按来源和方法比较平均能量距离。在全部 24 项设置中，直接沿用最近一次实测分布的平均能量距离均低于模型。正式设置见[核验结果](../verified-results.md)及[配对统计表](../../reports/reconstruction/paired_statistics.tsv)。

本目录中的训练记录与逐组文件保留了开发过程，供核对模型输入与评分样本。正式结果可用 `python -m biowm benchmark reference --paper-task B` 获取。

## 复跑核验

四个实验入口保留冻结协议、CUDA 运行锁和逐折结果。使用原运行目录执行 `python -m scripts.verify_forecast_information <运行目录>`，随后加上 `--followup` 核验 S02 第四个方案和 State 多起点拟合。核验比较首跑与独立复跑的协议、运行锁及汇总，并逐折比较新拟合的 checkpoint 张量。两个命令生成本目录的 CSV 与 JSON。[A1 输入消融](../../scripts/ablate_a1_history.py) · [A2 锚点核对](../../scripts/compare_a2_matched_origins.py) · [A2 多起点拟合](../../scripts/fit_a2_state_origins.py) · [核验入口](../../scripts/verify_forecast_information.py)
