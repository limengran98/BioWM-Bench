# BioWM-Bench 开发记录与复跑说明

> 本页保留早期的来源审计、排队记录和集群命令。525 格表示立项时的候选组合，进度只代表当时的快照。当前评测范围见[项目首页](../README.zh-CN.md)，按任务核对结果请查看[结果索引](../reports/README.md)。

BioWM-Bench 用实测细胞轨迹和组学数据评估生物动态预测、干预泛化及观测更新。当前协议为 `2.0-draft.1`。正式进度按 **35 个候选来源 × 15 个方法（B01–B15）共 525 格**计算。每格至少有一个适用的真实数据任务通过独立复跑才计为完成。所有格子都保留。3 种简单参照单独报告。

## 用自己的模型测评

外部评分器覆盖 **A1 同细胞轨迹预测**和 **A4 观测更新**的 S04 与 S07，沿用中文结果报告冻结的采集日留出折。先从公开原始归档生成任务数据，再提交自己的预测文件。CPU 评分器输出各采集日成绩、跨采集日均值和标准差，以及模型相对同信息对照的额外收益。[快速开始、预测格式与基线成绩](../docs/external-benchmark.md) · [安装包和数据下载](../release-assets/v0.1.0)

**完整参考成绩**覆盖报告的 23 个来源、15 种方法、142 个来源与方法组合，以及八项任务的 350 项评测设置。安装后运行 `biowm benchmark reference` 可导出 JSON，也可用 `--task A4 --source S04 --method B03` 筛选。[成绩目录与逐组证据](../docs/external-benchmark.md#reference-catalog-for-the-full-report)

## 2026 年 12 月 6 日的候选组合核查

**已完成 142/525 格（27.05%）**。核对日期 `2026-12-06`。涉及 23 个独立来源，覆盖全部 15 种正式方法。三个简单参照共完成 52 个参照 × 来源组合。

| 当前状态 | 格数 |
| --- | ---: |
| 已完成独立复跑 | 142 |
| 已评分，待复跑核对 | 0 |
| 已有验收任务，待适配或运行 | 0 |
| 数据已归档，待字段、分组或任务审计 | 51 |
| 已有公开子集，待核覆盖 | 16 |
| 缺所需数据 | 24 |
| 暂无已登记的兼容任务 | 292 |

| 文件 | 用途 |
| --- | --- |
| [525 格完成度](../docs/benchmark-index/source-method-progress.csv) | 每格的状态、兼容性原因、已验收任务和已复跑任务 |
| [候选来源统计](../docs/benchmark-index/candidate-source-coverage.csv) | 35 个来源的计划字节数、归档覆盖和来源验收状态 |
| [数据 × 任务 × 方法矩阵](../docs/benchmark-index/data-task-method.csv) | 正式方法的适用范围、运行状态、协议和逐折证据索引 |
| [简单参照](../docs/benchmark-index/simple-references.csv) | `mean`、`persistence` 和 `linear_trend` 的运行记录 |
| [已核验结果](../docs/verified-results.md) | 按任务报告与持久性参照的逐折配对、覆盖范围及解读 |
| [数据目录](../configs/datasets.json) · [获取清单](../configs/acquisition.json) | 上游版本、来源与文件大小、获取入口和资产缺口 |
| [方法目录](../configs/methods.json) · [运行配置](../configs/method_runtimes.json) | B01–B15 的入口、上游提交、依赖和资产 |
| [测评协议](../configs/protocol.json) · [规模盘点](../docs/implementation-audit.md) | A1–A4、B、C、D 及 QC 的划分、可见信息和评分规则 |

### 当前归档

2026-11-30 的正式数据源清单中，已核定大小的归档共校验 **420.50/420.53 GB（99.99%）**，共 3,640/3,652 个文件。35 个来源中有 32 个完成当前清单的校验，含 S10、S11、S15 三个公开子集和 O11 协调版。

- Tahoe-100M（O09）已验收全部 3,395 个文件（339.95 GB），完成全量身份核对并冻结 14 个逐板留出折。[Tahoe 冻结收据](../docs/benchmark-index/tahoe-frozen-plate-membership.json)
- S09 的 `Data_files.zip` 和 `SourceData.zip` 均通过发布校验和 ZIP 完整性检查，合计 5.38 GB。[S09 归档与划分审计](../docs/implementation-audit.md#s09-的前缀划分与重复留出)
- S13 的 ROI 定量 ZIP 已恢复，并按 Dryad 发布 SHA-256 及 ZIP CRC 验收。正式划分仍待核对逐 ROI 的动物分组与刺激时刻。M08、M09 和 S12 仍缺正式评测所需的实测归档。[S13 恢复收据](../docs/benchmark-index/s13-source-recovery.json)

### 暂无兼容任务的格子

当前 292 格由已登记的任务、预测对象和干预范围筛得。其中 21 格对应的归档仍不完整或尚未取得。所有格子保留在 525 格内，新增合法任务或适配后重新计算。

| 当前拦截原因 | 格数 |
| --- | ---: |
| 22 个有单细胞轨迹任务、部分另有配对任务的来源 × B09–B15，均未登记群体或终点任务 | 154 |
| 9 个只登记了群体或终点任务的来源 × B01–B08，加 O06 未登记逐细胞连续预测的 5 格 | 77 |
| O05 当前只登记同细胞配对任务，与 12 个方法缺兼容任务 | 12 |
| 5 个只登记终点任务的来源 × B09、B10，缺可用的群体时间任务 | 10 |
| S15 目前只登记测量校正 QC × 15 个预测方法 | 15 |
| 8 个来源 × B12、B14、B15，缺已登记的适用遗传扰动任务 | 24 |

例如，O08 的实测细胞表有 `Cell`、`Well`、`Drug1`、`Drug2`，支持组合药物终点评分。表里没有跨时点重复测量同一细胞的记录，双药标签也不是基因靶点。S15 的样例则在全程平滑后按整条 CDK2 轨迹筛选。若要支持正式前缀预测，需核实未平滑的帧、谱系及独立分组。

M04 登记实测群体任务 A2 后移出 B09、B10、B11、B13 四格。S09 核实 ERK 采样间隔和重复分组后登记 A1，移出 B01、B02、B04、B06、B08 五格。S09 的已核验 A1 任务采用癌系 ERK 前缀与三个独立重复留出。

S08 的 A1 覆盖 6 个采集日、48 份原始追踪表、57,861,445 条记录和 12,840,888 个有真值的预测窗口。两折各留出一个 STE1 和两个 BEAS2B 的完整采集日。B01 和三种简单参照已通过独立复跑，B02–B05 已通过两折 H100 复跑。轨迹 ID 统计包含追踪片段。 S08 的 B07 已完成两个 H100 首跑与独立复跑，逐折归一化 MAE 为 0.043888 和 0.014552。[复跑核验](../docs/benchmark-index/s08-a1-b07-verification.json)

S01 的 B02–B06 和 B08 已通过两折 H100 复跑。S02 的 B02–B06 和 B08 已在全部 66 份记录上通过五折 H100 复跑。S02 用五个发布重复组做留出，统一使用 15 分钟历史窗、15 分钟预测窗和预先可见的记录输入。每折按视野汇总。

Latent ODE（B06）已在 S04、S05 和 S06 完成 H100 独立复跑。S04 各折归一化 MAE 为 0.1528、0.1347、0.1663，S06 为 0.2897、0.2137、0.2639、0.2536。

Latent SDE（B08）也已在 S04 的三折、S05 的两折和 S06 的四折通过 H100 独立复跑。S05 两折的归一化 MAE 为 0.2397、0.2105。O08 的 State（B13）沿用 CPA 的三折整孔留出、已见成分条件及 0、1、2 孔支持预算。20 个可评分组合的逐折预算 AUC 为 1.7001、1.5264、1.4287，指标和权重通过独立复跑，各折训练均值参照与 CPA 完全相同。另外 5 个组合的成分覆盖继续保留在冻结协议中。

M05 的 A1 采用图 1E 中 12 份明确以 0.5 分钟采样的核与胞质荧光矩阵。按作者注明的两次采集合并视野后轮流留出。逐帧扣背景并计算比值，保留缺测掩码。500 列有读数的轨迹中，457 列产生 2,530 个有真值的窗口。B01 与三种参照已通过独立复跑，B02–B08 已通过 H100 复跑。B01 两折的归一化 MAE 为 0.5256、0.6578，持久性参照为 0.4606、0.5907。其余图源和图一其他记录保留在全量归档中，继续核对时间轴、配对及时间序列预处理。[M05 论文与测量方法](https://doi.org/10.1016/j.cels.2020.08.009)

M07 的 A1 使用发布归档的荧光前缀，29,709 条轨迹按七个完整采集日留出。B01 与持久性参照的 H100 首跑及独立复跑覆盖 1,620,744 个窗口，七折的归一化 MAE 均以持久性参照较低。[M07 验收收据](../docs/benchmark-index/m07-a1-acceptance.json)

M07 的 B04 七折 H100 首跑与独立复跑已逐折核对，指标和权重一致。折均 nMAE 为 0.07437，持久性参照为 0.08007，七折中五折的模型误差更低。[B04 验收收据](../docs/benchmark-index/m07-a1-b04-verification.json)

S07 的 A1 覆盖四个采集日、20,268 条轨迹和 227,966 个有真值的窗口，B02–B08 已通过 H100 复跑。M01 的 B07、B08 和 M02 的 B06、B08 均已通过六折 H100 复跑。O07 的 TxPert（B14）和 O10 的 State（B13）均通过 H100 复跑和同协议 CPU 核对。O10 的 CPA（B11）在三个供体留出折的指标和 checkpoint 张量均通过 H100 独立复跑。各结果的范围以冻结协议和索引为准。

State 的 A2 适配使用已发布的群体快照，以采样时刻为连续协变量，从头拟合群体预测。O01 与 O02 都复用了已有的整时点留出协议。B04 的 CUDA 因果卷积已核对前向输出、梯度及因果性，并在 S06 的四个采集日留出折通过复跑。S15 的公开样例目前用于 QC。作者生成脚本沿谱系拼接、平滑整条轨迹，并按全程 CDK2 统计筛选。正式前缀预测需要核对未平滑记录与分组键。[S15 数据发布](https://doi.org/10.5281/zenodo.14218154)

CPA（B11）的 A2 适配保留原生剂量编码器，用第一个观测群体作为起点，将实测时距作为连续剂量。O01 与 O02 沿用冻结的整时点留出，O03 沿用重复及时间同时留出，M04 沿用整采集日留出与未来时距分离。CPA 从头拟合，内层验证只用外层训练数据。O03 的 guide 标签用于评估分组。

四个来源的 CPA 两折指标与权重均通过 H100 独立复跑。O01 两折能量距离为 6.2155、4.6042，O02 为 10.3239、6.0502，O03 为 3.0547、3.6878，M04 为 2.0740、2.1936。O03 的 50 个查询和 M04 的 361 个查询均沿用已有参照。两者的持久性参照在各自两折中均低于 CPA。

M04 的 A2 选择覆盖全部 31 个采集日的共同报告背景，归档中共有 200 个对应井/视野，184 个井产生 361 个可评分查询。训练快照最多距首帧 67.74 分钟，评分从 89.97 分钟后开始，使用每个井的实测时间。B09、B10、B13 的两折指标和权重均通过 H100 独立复跑。B09 的两折能量距离为 7.9638、7.7318，B10 为 2.6416、1.4043，B13 为 64.5773、1.6998，持久性参照为 1.9437、1.7492，数值越低越好。[M04 发布数据](https://doi.org/10.17632/gfjz9zktjw.1)

O06 的 A2 使用同一发布池的 3,863 条经标签与 RNA 质控的实测记录。按作者标签映射留出 6 小时和 16 小时，各折只用更早的实测群体。四种方法的 H100 首跑和复跑逐折一致。各折训练和查询细胞的条形码互不重叠，发布文件未提供逐细胞供体分组。[O06 验收收据](../docs/benchmark-index/o06-a2-acceptance.json)

## 本地检查

从仓库根目录运行。目录检查使用 Python 标准库。

```bash
python3 -m biowm validate
python3 -m biowm summary
python3 -m biowm storage
python3 -m biowm show B07
python3 -m biowm matrix --source O04
```

`matrix` 输出来源、任务和方法的兼容性。Git 中的评测索引另有 `execution_status` 字段。索引内的协议、指标和 checkpoint 路径相对于本地 `runs/`，当前 Git 快照提供这些路径及复跑状态。

## 运行和复跑

本地持久数据默认位于 `persistent/biowm-share/payload`。通过 `BIOWM_PAYLOAD` 选择已准备的其他目录。数据文件、权重、checkpoint、运行缓存与备份保存在 Git 之外。已有本机环境包可用 [持久存储说明](storage.md) 的入口恢复。

以下示例在已安装 NumPy、pandas、SciPy 和 PyTorch 的 Python 3.10+ 环境中执行 S06。运行前需具备经过校验的 S06 归档及获取清单。

```bash
export BIOWM_PAYLOAD="${BIOWM_PAYLOAD:-$PWD/persistent/biowm-share/payload}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

for run in a1-figure3-v1 a1-figure3-v1-replay; do
  python3 -m biowm.s06_benchmark \
    --manifest "$BIOWM_PAYLOAD/data/manifests/S06.json" \
    --output "$BIOWM_PAYLOAD/runs/S06/$run"
done

python3 -m biowm.evidence \
  --payload "$BIOWM_PAYLOAD" \
  --output "$BIOWM_PAYLOAD/runs/index"
```

运行目录保存 `run-spec.json`、环境锁、逐折指标和 checkpoint。证据生成器核对独立复跑的冻结协议、指标和 checkpoint 张量。[方法运行配置](../configs/method_runtimes.json) 给出原生方法额外依赖；[H100 入口](../scripts/run_h100_perturbation.sh) 接收已准备的本地权重与运行环境。归档的计划字节数和当前校验状态保存在本地 `data/manifests/`。

`biowm.prefix_models` 可在已验收的 M01、M02、M05、S01、S04、S05、S06、S07 和 S08 前缀协议上运行 B02–B08。S01 按已发布的条件重复工作簿评分，S05 按生物重复采集组汇总逐井指标。以下命令复用 M01 的数据校验与留出划分，并在 H100 上独立运行两次 B03。首次运行使用新输出目录。核对已发布的历史结果时，按运行协议中的源码哈希选用对应 Git 版本。

```bash
for run in a1-sfp1-B03-h100 a1-sfp1-B03-h100-replay; do
  python3 -m biowm.prefix_models --method B03 \
    --manifest "$BIOWM_PAYLOAD/data/manifests/M01.json" \
    --baseline "$BIOWM_PAYLOAD/runs/M01/a1-sfp1-v1" \
    --output "$BIOWM_PAYLOAD/runs/M01/$run"
done
```

S02 的动作条件评测入口为 `biowm.s02_models`。传入 `--manifest "$BIOWM_PAYLOAD/data/manifests/S02.json"`、`--baseline "$BIOWM_PAYLOAD/runs/S02/a1-binary-v1"` 及 B02–B08 中的 `--method`。原运行和复跑各使用一个新 `--output` 目录，复跑目录名以 `-replay` 结尾。入口会逐项验证出版表中的二值输入序列和五折分组。

M05 的 B01 和参照入口为 `biowm.m05_benchmark`，参数为 `--manifest "$BIOWM_PAYLOAD/data/manifests/M05.json"` 和 `--output "$BIOWM_PAYLOAD/runs/M05/a1-figure1e-v1"`。用独立目录 `a1-figure1e-v1-replay` 复跑。B02–B08 的 `--baseline` 指向这份 B01 协议目录。

在已准备好的 State H100 环境中，`python3 -m biowm.population_state --inputs "$BIOWM_PAYLOAD/runs/O02/a2-kcl-v1" --output "$BIOWM_PAYLOAD/runs/O02/a2-kcl-v1/B13-time-h100"` 运行 O02 的两折 A2。用独立输出目录 `B13-time-h100-replay` 执行复跑。

O06 用 `python3 -m biowm.o06_benchmark --manifest "$BIOWM_PAYLOAD/data/manifests/O06.json" --output "$BIOWM_PAYLOAD/runs/O06/a2-endpoint-pool-v1"` 冻结两折。在已配置的 CCI H100 环境执行 `bash scripts/run_o06_h100.sh B09 B10 B11 B13`，各方法依次保存首跑和独立复跑。

O04 用 `python3 -m biowm.o04_benchmark --manifest "$BIOWM_PAYLOAD/data/manifests/O04.json" --output "$BIOWM_PAYLOAD/runs/O04/a2-timecourse-wells-v1"` 准备两折。准备使用 Python 3.11+ 和 rdata 1.1.0。模型运行目录位于准备目录下，B09、B10、B11 通过 `biowm.o04_models --method <方法 ID>` 运行，B13 使用 `biowm.population_state`。模型入口都接收 `--inputs` 和 `--output`，实跑与复跑分别写入 `Bxx-time-h100` 和 `Bxx-time-h100-replay`。

同一 O04 获取清单可用 `biowm.o04_pulse` 冻结 B 的五折，输出到 `runs/O04/b-pulse-duration-v1`。在对应的 H100 环境中，用 `biowm.o04_pulse_models --method B11` 或 `--method B13` 运行，`--inputs` 指向准备目录，每次运行写到新的子目录，复跑加 `-replay` 后缀。

O03 的 A2 准备入口为 `biowm.o03_benchmark`。传入 `--manifest "$BIOWM_PAYLOAD/data/manifests/O03.json"` 和 `--output "$BIOWM_PAYLOAD/runs/O03/a2-untargeted-v1"`。在配置好的 State H100 环境中，用 `biowm.o03_state` 执行两折评估，参数 `--inputs` 指向准备目录，`--output` 分别为其中的 `B13-h100` 和 `B13-h100-replay`。每折只用训练重复的 6、12 小时数据选 128 个基因并拟合。有真值的 18 小时查询属于留出的另一个重复。

同一 O03 准备目录支持 `biowm.o03_flows --method B09` 和 `--method B10`，复跑分别使用 `B09-h100-replay` 和 `B10-h100-replay`。两种连续模型都在观测到的 6 小时间隔上拟合，评分时从可见群体向前积分 12 小时。guide 标签用于配对和汇总，模型输入为表达矩阵与真实时间。两种方法现在共用按特征维度初始化的群体训练实现。复跑历史 M04 结果可用与其冻结源码哈希一致的 `c07617c`。

O03 的 B 准备入口为 `biowm.o03_perturbation`。传入同一 O03 清单，将 `--output` 指向 `runs/O03/b-untargeted-v1`。GEARS 使用 `biowm.o03_gears` 和已核验的 `--go-graph`，scLAMBDA 使用 `biowm.o07_sclambda`、`--embeddings`、`--sha256` 及 `--device cuda`。两者的 `--inputs` 都指向 B 准备目录，`--output` 分别指向各自的 H100 运行目录和 `-replay` 目录。依赖和资产路径见方法配置。

TxPert 使用 `biowm.o07_txpert`、`--graph-dir`、`--graph-sha256` 和 `--device cuda`，并复用同一 O03 B 准备目录。H100 环境的 `PYTHONPATH` 需包含项目内的 `txpert-h5py` 依赖。O08 的 CPA 可用 `scripts/run_h100_perturbation.sh B11` 复跑，环境使用 `torch==2.0.0+cu118` 和 `torchaudio==2.0.1+cu118`。H100 三折预算 AUC 为 7.6311、7.3458、8.1980，逐折权重与指标均通过独立复跑，本地比对记录保留 CPU 分数及文件指纹。索引已切换到 H100，已核对的两份 CPU 运行目录已清理。

CPA 的 A2 入口接收 `--inputs` 和 `--output`。使用 O08 同一套 CPA CUDA 环境，从仓库根目录执行。O02 使用同一模块和 `runs/O02/a2-kcl-v1`，M04 使用 `biowm.m04_cpa` 和 `runs/M04/a2-well-clock-v1`，O03 使用 `biowm.o03_cpa` 和 `runs/O03/a2-untargeted-v1`。

```bash
store="$PWD/persistent/biowm-share"
input="$store/payload/runs/O01/a2-a549-v1"
cpa_python="${BIOWM_RUNTIME_ROOT:-/tmp/biowm-share/runtime}/cpa/bin/python"
export PYTHONPATH="$store/runtime-cache/cpa-h100/cuda-site:$PWD"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMBA_CACHE_DIR="$store/runtime-cache/cpa-h100/numba"
for run in B11-elapsed-h100 B11-elapsed-h100-replay; do
  "$cpa_python" -B -m biowm.population_cpa --inputs "$input" --output "$input/$run"
done
```

O10 的 CPA 使用同样的 CUDA 环境，模块为 `biowm.o10_cpa`，准备目录为 `runs/O10/b-controlled-donor-v1`，运行及复跑子目录为 `B11-donor-h100` 和 `B11-donor-h100-replay`。该入口由训练供体拟合，从留出供体的 PBS 对照预测，并沿用原有 0、4、8 组支持预算。O08 的 State 使用与 `biowm.o03_state` 相同的 H100 环境，运行 `biowm.o08_state`，在 `runs/O08/b-combinations-v1` 中使用 `B13-combination-h100` 和 `B13-combination-h100-replay`。历史 O08 复跑使用与其冻结源码哈希匹配的 `1ff1b05`。

M04 的准备入口为 `biowm.m04_benchmark`，读取采集清单及通过 SHA-256 验证的 `prfmodel==0.2.0` wheel。将准备结果放在 `runs/M04/a2-well-clock-v1`。在对应的 H100 环境中，用 `python3 -m biowm.m04_state --inputs <准备目录> --output <准备目录>/B13-well-clock-h100` 运行 State，或用 `biowm.m04_scnode` 运行 scNODE。两次运行分别使用新输出目录，复跑的目录名以 `-replay` 结尾。

M04 的 MIOFlow 入口为 `biowm.m04_mioflow`，复用同一个 `--inputs`，独立运行分别写入 `B10-h100` 和 `B10-h100-replay`。先在训练视野拟合 GAGA，再用原生最优传输与能量正则训练。使用每个已验收的训练视野与时间对一遍，保留实测时距和逐折评分。冻结的 PHATE 参数在两折都出现 MDS 收敛提示，逐折日志保留该提示。运行需要将项目持久化的 B10 固定版本、MIOFlow 依赖和轨迹依赖放入 `PYTHONPATH`。[MIOFlow 方法论文](https://papers.neurips.cc/paper_files/paper/2022/hash/bfc03f077688d8885c0a9389d77616d0-Abstract-Conference.html)

本地续传后，用 `python3 scripts/publish_share.py configs/acquisition.json --staging "$BIOWM_PAYLOAD" --local-manifests` 汇总原位取得的文件和校验回执。

M04 的 79 份主文件已解码 2,528 个井/视野、164,295 个群体快照和 27,555,759 条逐帧检测。每个视野内的 ID 仅出现一帧，同细胞前缀评测仍需跨帧身份。全量核对保存在本地 `data/manifests/M04.clock-audit.json` 和 `data/manifests/M04.population-coverage.json`。S14 的发布信号使用了全程逐像素中位数，A1 仍需原始影片或可按时点重建的 ROI 轨迹。S15 的公开整包已经校验，包含主清单中的三个样例和五份校正结果。

S11 的三个公开图源包共有 34 张工作表和 1,532 个轨迹列，核对出 113 对重复或重叠列。原研究从全程影片的平均图确定测量区域。正式 A1 需要逐帧可重建的 ROI 比值和独立采集映射。覆盖和重复关系保存在本地 `data/manifests/S11.contents-audit.json`。[S11 论文的 FRET ratio image analysis](https://link.springer.com/article/10.15252/msb.20156458)

M06 主 ZIP 的 35 份数据表和 36 份汇总表已索引。16 份数据表带有实验、视野和帧字段，其中一对完全重复。配套 R 脚本也已通过发布校验值核对。脚本表明瞬时生长率读取下一帧，正式评测需使用下一帧作为它的可见时间。当前帧总核数来自本帧。原始追踪 CSV 仍需取得。核对保存在本地 `data/manifests/M06.contents-audit.json`。[M06 归档](https://doi.org/10.5281/zenodo.10471016)

O03 已连接六份标准文库的表达矩阵和 guide 标签。共 123,141 个细胞，其中 92,958 个有对应 guide，59,662 个为单 guide。两折 A2 各评估全套 25 个类别。State 将训练中观测到的六小时转移连续应用两次，18 小时预测的能量距离为 1.8857、3.7234，持久性参照为 0.8889、1.1339。两折权重、预测样本和指标均通过 H100 复跑。细胞按文库标识区分，合并文库和标准文库的重叠细胞不重复统计。富集面板与 C 继续独立验收。逐库统计保存在 `data/manifests/O03.barcode-audit.json`。[O03 GEO 来源](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE250558)

O03 的 scNODE 和 MIOFlow 使用同样的 50 个查询和相同的评分抽样。两折能量距离分别为 3.9566、4.3388 和 8.1831、16.2899。两个方法均通过 H100 独立复跑。MIOFlow 第二折有 38,400 个负输出，保留原始预测和逐类别统计。

O04 的两份未过滤矩阵有 57,741 和 81,650 个细胞，基因、细胞坐标和逐细胞 UMI 总数均与元数据一致。图 1 的注释对象含 Timecourse 的 12 孔、6,266 个细胞以及 Pulse 的 18 孔、5,846 个细胞。原始表按作者脚本的阈值能逐细胞重建这 30 孔。额外两个第 7 天标签孔按同一规则保留 442 和 296 个细胞，合计与 Timecourse 论文报告数的差额 738 一致。第 7 天仍保留在归档审计中。审计由 `scripts/audit_o04_cohorts.R` 和 `scripts/audit_o04_counts.py` 生成，本地结果为 `data/manifests/O04.counts-audit.json` 和 `data/manifests/O04.figure1-wells.csv`。[O04 GEO 归档](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE239731) · [图 1 采样设计](https://elifesciences.org/articles/92091/figures)

O04 的正式 A2 逐折留出 Timecourse 第 4 天和第 5 天的两个整孔。训练使用各目标日前所有已采样群体，并在训练折内选择 128 个基因。每个目标孔固定抽取 128 个细胞评分。B09、B10、B11、B13 的两折能量距离依次为 5.1728/5.8776、2.3674/1.9905、21.4118/7.9602、1.2716/1.0798，持久性参照为 0.4822/0.1627，两折跑分和权重均通过 H100 独立复跑核对。该结果衡量一个培养批次内的时间外推。

O04 的 Pulse 使用第 5 天统一终点。在每折留出一种时长的三个整孔，轮流以一孔查询并按预定顺序揭示另两孔，预算为 0、1、2 孔。每孔固定取 64 个细胞，128 个特征由训练孔选择。模型和训练均值参照采用同一支持更新规则，按揭示孔的平均残差校准。B11、B13 和训练均值在 1–4 天暴露时长插值的预算 AUC 分别为 10.5084、1.2535、8.9200，在 5 天暴露时长外推分别为 9.8820、1.4339、9.4652。误差越低越好。两种方法的 5 折指标和权重均通过 H100 独立复跑。15 个查询均来自同一培养批次。

O07 的已知目标跨采集池审计核出 125 个目标，在两个训练采集标签、一个查询池和两个支持池中各有至少 12 个匹配对照可用的细胞。审计见本地 `data/manifests/O07.seen-target-pools-audit.json`，训练与正式评分待完成。

O11 的公开 RNA 和蛋白矩阵逐行配对了全部 218,331 个细胞，两个模态分别有 23,712 和 24 个特征。两个测量来自同次采样，三种检测条件各覆盖 248 个目标标签。发布的顺序行 ID 缺采集分组，表中也没有供体、生物重复或采集时钟。正式留出分组仍需原发布的采集映射。核对保存在本地 `data/manifests/O11.barcode-audit.json`。[公开 scPerturb 版](https://zenodo.org/records/10044268) · [O11 原论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC8376399/)

O03 的 B 覆盖全部 23 个遗传目标和两个重复方向，共 46 个目标×重复查询。训练用 12 小时的已见目标。18 小时支持来自训练侧重复的另一份文库，18 小时查询来自另一个重复。以原始预测和加入一份支持数据后的能量距离计算预算 AUC。按查询等权，GEARS 为 1.0483，scLAMBDA 为 4.6006，训练均值参照为 6.1983。GEARS 从零样本 0.9393 升到有支持时的 1.1574，`ID4` 在默认 GO 图中使用自环。两种方法均通过全部六折独立复跑。

同一 O03 B 协议下，TxPert 的预算 AUC 为 5.1080，零样本误差 5.2148，有一份支持时为 5.0012。六折已通过 H100 独立复跑。全部 23 个目标均评分，其中 7 个在缩至目标面板的 GO 图后没有跨基因边。

S09 从已保留的断点中恢复了 14 个可独立核验 ZIP 成员。MCF10A 的 ERK、蛋白终点及采集索引三个表包含 71,459 条逐行匹配记录、3 个重复、242 个重复×视野和 48 个处理标签。论文给出 6 分钟采样间隔，发布表有 190 帧。`scripts/audit_s09_prefix.py` 按 15 小时已测历史和 24 分钟预测窗核出 53,542 个细胞和 481,878 个有真值的窗口，结果位于本地 `data/manifests/S09.prefix-audit.json`。已核验的 A1 使用癌系 ERK 前缀。已核验的 A3 使用原始蛋白强度，在各训练折拟合尺度并保留固定的配对目标。[S09 原论文](https://doi.org/10.1038/s41467-025-58348-7)

S13 的作者 R 脚本包已核验发布 MD5 和 11 个 ZIP 成员。作者代码读取秒级观测时钟，另行加载刺激切换时刻，可选的中心平滑会读取下一行。主包已验收，续审聚焦未平滑的 Fura Red 比值对应的动物分组、刺激时刻与采集中断。核对保存在本地 `data/manifests/S13.author-companion-audit.json`。[S13 主数据](https://doi.org/10.5061/dryad.j0zpc86jc) · [作者脚本](https://doi.org/10.5281/zenodo.7776210)

S12 的 Zenodo 公开包已核验 MD5 及全部 28 个 ZIP 成员。实验分析笔记本引用包外的 p53 数值轨迹和条件表，论文注明实测数据可向作者申请。审计保存在本地 `data/manifests/S12.release-audit.json`。[S12 公开包](https://doi.org/10.5281/zenodo.13338246)

M09 的两份公开 MATLAB 模拟归档分别有 54 和 58 组输入–响应数据。CellDissect 软件包的六份样例 MAT 文件包含分割图像、标签或统计量。冻结划分仍缺实测单细胞轨迹及配套的观测时钟、输入程序和独立采集批次。[M09 发布内容审计](../docs/benchmark-index/m09-release-content-audit.json) · [复算入口](../scripts/audit_m09_release.py) · [M09 论文](https://doi.org/10.1016/j.isci.2020.101565)

## 新来源接入

1. 在数据目录登记来源、上游版本、许可和资产。相关模态、处理版本和子实验沿用同一个独立来源 ID。
2. 先冻结实验、采集日或真实时间分组，再构建预测请求。通过 [数据接口](../biowm/interfaces.py) 按可见时间和通道传入历史与允许的动作。评分标签由评估器持有。
3. 固定训练内归一化、特征选择和主指标。分别训练原始运行与复跑，校验逐折配置、指标和权重，再刷新索引。
4. 提交代码、配置、说明和小型索引。新下载、预训练参数、评测文件和本机恢复包由 [.gitignore](../.gitignore) 管理在工作站或约定的存储位置。
