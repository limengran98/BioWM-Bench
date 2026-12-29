# 建设规模与适配估算

对应研究方案 V2.0 的接入前盘点。正式进度以 35 个候选来源 × 15 个方法为分母。[525 格完成度](benchmark-index/source-method-progress.csv)记录独立复跑和待处理原因。

| 统计项 | 登记数 |
| --- | ---: |
| 纵向干预 | 17 |
| 真实时间群体组学 | 4 |
| 同细胞配对或历史到终点 | 3 |
| 动力学辅助 | 1 |
| 终点扩展 | 4 |
| 高不确定性候补 | 3 |
| 组织与测量扩展 | 3 |
| 独立候选来源 | 35 |
| 正式方法 | 15（12 核心、3 拓展） |
| 自研项目 | 3 |
| 简单预测参照 / 选择策略 / 更新策略 | 3 / 4 / 7 |

独立原始来源、独立实验、条件、动作程序、细胞、真实配对、样本、预测窗口和任务实例各有字段。原表的报告规模逐项保留，待核实的字段为 `null`。结果保留不适用、未运行、缺少真值等状态。

## 来源分组复核

S03 的作者绘图脚本把第 167 列作为腔室条件标签。主矩阵 11,267 条轨迹包含 75 个标签，采样间隔为 6 分钟，跨标签未发现精确复用的完整轨迹。原论文的发布流程按整个记录的轨迹质量筛选，独立采集也未与腔室标签建立对应。[S03 腔室审计](benchmark-index/s03-chamber-audit.json)

S03 的 Zenodo v1.1 发布包通过发布校验，22 个文件均与已固定的作者 GitHub 版本逐项一致。七个公开提交的文件目录合计也是这 22 个路径。独立采集组映射和筛选前轨迹仍待取得。[Zenodo 发布包](https://doi.org/10.5281/zenodo.6626195) · [作者仓库固定版本](https://github.com/tay-lab/Sequential_NF-kB_stim/tree/c4f448e1cc4444f4b9d721d4cf27eaf5e899ca40)

S03 的峰值表按作者掩码从 11,267 条轨迹中排除两条含 NaN 的记录，得到 11,265 行。22,968 个带帧号的峰值均与主轨迹对应帧精确相等，10,260 个峰值行可唯一连回主表。八份伴随矩阵按同一 6 分钟时距进行核对，允许整体正比例缩放、基线偏移和整数帧平移，未找到至少 22 帧的逐细胞对应。S03 的八格仍需独立采集组及筛选前轨迹。 [峰值和伴随表核验](benchmark-index/s03-feature-lineage-audit.json) · [作者归档](https://doi.org/10.5281/zenodo.6626195)

S03 的四份出版附件已核对。两个单轨 AVI 各有 88 帧，均在首帧显示预测起点后较晚的轨迹，右半区红色轨迹与首帧的逐帧像素交并比均大于 0.95。视频说明关联到 34 和 41 两个条件编号，公开数值表有 83 个采样帧。75 个条件编号组成三套各 24 种顺序及一个对照的设计，论文图 1 另外报告每个条件有两个独立重复。逐细胞到独立采集的映射及筛选前轨迹仍缺。[出版附件与数值表核验](benchmark-index/s03-publisher-attachment-audit.json) · [原论文图 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC10794069/#F1)

S10 的 27 个发布记录均已连到 MACKtrack 配置公开的作者采集索引，共 9 个采集日、11,545 条轨迹。新补的记录 274 有 374 条轨迹，采集日为 2015-06-24。论文表 S2 主分析区的 29 个记录在索引中覆盖 12 个采集日。索引中 310、311 均配置读取 255 帧，表 S2 各报告 249 帧。正式前缀评测仍需要筛选前轨迹、逐帧实测时钟和独立生物制备分组。 [采集索引复核](benchmark-index/s10-acquisition-registry-audit.json) · [原 26 个记录日期核验](benchmark-index/s10-acquisition-date-audit.json)

S10 后续归档 `Exp_data_Ade.mat` 通过 Dryad SHA-256。9,180 条轨迹的 `Name` 字段将 21 个记录编号归入 7 个日期，与原 `nfkb.mat` 的 9 个采集日无交集。作者报告排除了分裂或移出视野的细胞。归档中有 56 条轨迹的 `FrameOut` 小于 139，而 139 列值均有限。冻结正式留出前，需要确认导出列与原始帧的关系、起点可见的入组规则，以及日期对应的生物重复。[后续归档核对](benchmark-index/s10-followup-archive-audit.json) · [Dryad 发布](https://doi.org/10.5061/dryad.8cz8w9h3d) · [作者处理说明](https://escholarship.org/content/qt16j1b6cr/qt16j1b6cr_noSplash_1a5cc2912d164df3967fb8257020f068.pdf)

S10 原论文表 S2 的主分析区有 29 个记录编号、12,203 条轨迹。作者 `nfkb.mat` 有 27 个记录编号、11,545 行，其中 8,695 行的 255 列均有限。两处共有 26 个编号，各编号的细胞数均不同。原表给 310 和 311 各列出 249 帧，数值导出的第 250 至 255 列仍各有 3,252 和 3,040 个有限值，需要取得列到实际采集时钟的对应。表 S2 另有两个编号也出现在后续 Dryad 归档中，两边的细胞数均不同。正式留出需要细胞级对应、可用历史时钟和生物重复映射。[逐编号比对](benchmark-index/s10-publisher-experiment-audit.json) · [原论文表 S2](https://www.ebi.ac.uk/biostudies/files/S-EPMC8184127/NIHMS1708596-supplement-4.xlsx)

S10 发布方另有 23,268 条 98 帧轨迹。与原 `nfkb.mat` 的 11,545 条及带日期 Dryad 归档的 9,180 条比对，同采样间隔下允许整数帧平移及正比例强度变换和基线偏移。至少 80 个共同有限帧的核对未取得逐细胞对应。合成正、负平移对照均恢复，另一个只匹配短窗、长窗被改动的对照被排除。不同采样、非线性变换及实测批次的关系仍需独立证据。 [匹配审计](benchmark-index/s10-affine-archive-crosswalk.json) · [伴随发布](https://doi.org/10.17632/hcg272hzyd.1)

S10 的 27 个发布记录有 2,630,160 个可核对的累积积分增量，均与 5 分钟数值步长相符。编号 310 和 311 有 11 个一小时区间的列边界与固定 12 列分段不同，同一组恢复边界也能复算三小时积分。18 个公开脚本修订中，有两个修订的默认输出字段、维度和派生计算与归档数值特征相容。数值导出网格已有证据，原始采集时刻、筛选前信号和独立采集批次仍缺。[数值时钟审计](benchmark-index/s10-export-clock-audit.json) · [处理脚本历史](https://github.com/brookstaylorjr/MACKtrack/commits/master/Utilities/nfkbmetrics.m)

S10 采集索引将原 MAT 和论文主表合并后的 30 个记录归入 12 个原始影片目录。同目录另列 33 个记录。这 63 个索引记录中，未发现两个记录请求同一目录的同一视野与帧。冻结划分时，同目录记录需保留在同一组，并继续核对独立生物制备。

S10 的 27 个归档记录按采集日期和按原始影片目录分组得到完全相同的 9 组。论文主表的 29 个记录，以及两个清单合并后的 30 个记录，两种分组也各得到相同的 12 组。现有索引可用来避免将同一影片目录拆到不同折。正式评测仍需核实生物制备、原始帧时钟和筛选前轨迹。[影片目录与日期划分复核](benchmark-index/s10-interpolated-prefix-audit.json)

编号 310 和 311 在采集索引中设置每小时 11.55 帧。其 1,104 条轨迹的有限值均符合线性插值到每小时 12 帧的公式，其余记录的 7,678 条完整轨迹均未匹配这一插值。按名义时钟计算，255 个导出时点中有 251 个依赖标签时刻之后的原帧，最大延后约 5.13 分钟。255 个预测截点中有 245 个应排除末尾 1 个导出值，另有 6 个应排除末尾 2 个。独立修改截点之后的合成源帧逐点验证了这组边界。正式评测仍需筛选前轨迹、实测帧时钟和生物制备归属。 [插值与影片分组审计](benchmark-index/s10-interpolated-prefix-audit.json) · [复算脚本](../scripts/audit_s10_interpolated_prefix.py) · [作者插值代码](https://github.com/brookstaylorjr/MACKtrack/blob/50d2ef6c6fc8e5a132d23019198ad2dcf84caa40/Utilities/nfkbmetrics.m#L60)

O11 补核 pertpy 的两个公开 H5AD。原始计数版的 218,331 个细胞与现有 RNA、蛋白的索引顺序一致。处理版覆盖其中 126,966 个细胞。两版均提供三种培养条件及一种建库协议，仍缺独立采集分组。[观察字段核对](benchmark-index/o11-pertpy-archive-audit.json) · [pertpy 发布入口](https://pertpy.scverse.org/en/stable/_modules/pertpy/data/_datasets.html)

O11 的 Broad 原发布清单将六个 RNA 子文件列为整表的上传分片。原论文方法报告该多模态筛选每种条件使用一块培养板，同一论文的存活筛选另列了测序重复。两个公开 H5AD 的 218,331 个细胞按三种条件连续排列，并共享一个建库协议值。五个 B、C 组合仍需细胞到独立采集组的映射。[发布与采集单位审计](benchmark-index/o11-release-replicate-audit.json) · [Broad 文件清单](https://singlecell.broadinstitute.org/single_cell/study/SCP1064) · [原论文方法](https://ccsp.hms.harvard.edu/wp-content/uploads/2021/10/Frangieh-2021.pdf#page=12)

O11 协调代码将 guide 列表改用分号后，目标标签仍按逗号解析。逐行复算得到与 RNA、蛋白两表相同的 218,331 个发布标签。按发布的 guide 注释，有 57,218 个细胞涉及多个不同的报告目标，18,258 个带至少一个报告目标的细胞被标为对照，均出现在多 guide 记录中。公开处理版的 126,966 个细胞与本地 `MOI == 1` 子集逐行同序。原 `RNA_metadata.csv` 的公开预览有六列，仍缺细胞到独立采集的交叉表，五格继续待审计。[标签核验](benchmark-index/o11-label-integrity-audit.json) · [处理版成员核验](benchmark-index/o11-pertpy-archive-audit.json)

O05 的作者 Zenodo 1.0.0 发布包中，1,012 行元数据支持 12 个顺序配对，包括 9 个 ASPC 和 3 个 RAW。论文图 4 报告的 12 个质控通过配对包括 8 个 ASPC 和 4 个 RAW。公开元数据的 9 个 ASPC 配对均属同一测序批次，采集日期字段为空。正式划分仍缺逐对质控与独立采集的对应表。[O05 作者发布审计](benchmark-index/o05-author-release-audit.json) · [论文图 4](https://pmc.ncbi.nlm.nih.gov/articles/PMC9402441/#Fig4)

O05 的 GEO 样本元数据与作者代码包的 1,012 个样本逐一对应，批次、配对标签和采样顺序一致。GEO 也记录 9 个 ASPC 和 3 个 RAW 候选配对。18 个 ASPC 配对样本都只有同一个批次，缺实际采集日期。论文图 4 的最终质控组成是 8 个 ASPC 与 4 个 RAW，A3 的同设计独立采集映射仍待取得。[GEO 样本系列](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE141064) · [论文图 4](https://pmc.ncbi.nlm.nih.gov/articles/PMC9402441/#Fig4)

O05 用公开计数表重算作者整合流程的检出基因数，并按发布元数据重核对线粒体比例与唯一比对比例。66 个有配对编号的样本都通过这三项，完整顺序配对仍为 9 个 ASPC、3 个 RAW。对发布黑名单使用脚本引用的字段或按首列解释基因 ID，两种口径的配对数相同。图 4 最终成员由下文单独核定，独立采集映射仍待取得。[质控复核](benchmark-index/o05-integration-qc-audit.json) · [作者分析归档](https://doi.org/10.5281/zenodo.6611232)

O05 的 GEO 原始工作簿与作者 CSV 按 1,012 个样本连接，批次、配对标签和提取顺序逐项一致。第四个含两条记录的 RAW 标签 `31_44` 的两个样本在两份表里都标为第 1 次提取。下文用图示定位复核了该对的身份和次序。配套表的提取编号能对上全部 9 个 ASPC 候选，生物采集组仍待核实。[顺序冲突审计](benchmark-index/o05-integration-qc-audit.json) · [GEO 发布](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE141064)

O05 的 1,012 个 GEO 文库与 NCBI RunInfo 和 ENA 逐项对上测序运行、测序实验、SRA 样本及 BioSample，归属同一档案提交。ENA 采集日期和 NCBI 受试来源字段均为空。论文报告摘要记载五次实验均含单次及连续取样，作者回复另注明 ASPC 采用同一处理批次。O05 的三格 A3 据此保留待审计。[测序档案核对](benchmark-index/o05-run-provenance-audit.json) · [报告摘要，第 2 页](https://www.ebi.ac.uk/biostudies/files/S-EPMC9402441/41586_2022_5046_MOESM2_ESM.pdf#page=2) · [公开评议，第 37 页](https://www.ebi.ac.uk/biostudies/files/S-EPMC9402441/41586_2022_5046_MOESM3_ESM.pdf#page=37)

O05 用图 2f、2g 的坐标、着色和图 4d 的矢量点绘制顺序核对作者元数据，随后将扩展图 8a 的 24 个红点投影回图 4d。三种颜色阈值与两种可行的元数据顺序对齐均返回相同的 8 对 ASPC 和 4 对 RAW，已逐对给出 GEO 编号。RAW `31_44` 在图中的先后为 `GSM6073107`、`GSM6073133`，两条发布记录的顺序字段都为 `1`。12 对中只有两对 RAW 有日期，8 对 ASPC 均缺逐对采集日期。该对应恢复了图中样本及方向，独立采集组仍待核实。[图示成员核对](benchmark-index/o05-figure4-membership-audit.json) · [论文图 4 与扩展图 8](https://pmc.ncbi.nlm.nih.gov/articles/PMC9402441/#Fig4)

O05 将图示 12 对、24 个样本逐一连接到 GEO 的 30,452 行计数表，24 列彼此不同。作者仓库的 101 个可达提交与 71 个历史文件路径只提供两张样本元数据表。图示 8 对 ASPC 同属处理批次 9_4、测序运行 NXT0735，补充表中的 16 个提取编号均与配对标签一致。有完整顺序但未入图的 ASPC 候选为 `141_168`。两对 RAW 分别有 2019-03-07 和 2019-03-12 的样本日期，另两对同属 9_4、日期缺失。已固定公开配对成员，正式折继续等待逐对独立采集标识。[独立采集证据](benchmark-index/o05-acquisition-group-audit.json) · [作者仓库固定版本](https://github.com/DeplanckeLab/Live-seq/tree/6633d4d468f56031ea197474e09921088d878512)

M04 的 Mendeley 发布页列出的 79 个 MAT 文件与验收清单的名称及大小逐项相符。独立的 Zenodo 软件包说明将 ND2 图像作为上游输入，包内为分析软件。M04 现有同细胞评测仍需跨帧映射或源图像。[M04 发布核对](benchmark-index/m04-publisher-audit.json)

M04 的 Zenodo Cell Finder v1 压缩包与固定 Git 提交逐成员一致，共 25 个文件。出版方 XLSX 含 104 条菌株资料，79 份 MAT 文件名中的 52 种候选别名均能在表中查到。18 页补充 PDF 逐对象检索后没有找到嵌入文件。论文说明延时显微原片需向作者申请。B01–B08 仍需跨帧身份或原始 ND2。 [附件与别名核验](benchmark-index/m04-release-supplement-audit.json) · [原论文数据说明](https://www.sciencedirect.com/science/article/pii/S2211124723004370)

M04 在 3 个发布文件的 96 个视野、600,642 条检测上，用作者引用的追踪流程从质心重建候选轨迹。384 次截断复算中，已观测检测的前驱关联一致。按完整轨迹长度至少 12 条记录选出 13,008 个预测起点观测，其中 8,950 个在当时还不足 12 条记录。该数量反映用全程长度筛选时引入的未来信息。原期刊数据说明、作者仓库和后续论文均注明原始延时影像按需获取。正式同细胞评测仍需原图或经独立核验的跨帧轨迹。[追踪与截断复算](benchmark-index/m04-tracking-prefix-audit.json) · [复算脚本](../scripts/audit_m04_tracking_prefix.py) · [后续论文数据说明](https://pmc.ncbi.nlm.nih.gov/articles/PMC11284393/) · [原期刊数据说明](https://www.sciencedirect.com/science/article/pii/S2211124723004370) · [作者仓库](https://github.com/mccleanlab/TF_light_sweep#instructions)

M06 的期刊图 6、图 7 附件共八个文件，文件内容均与 Zenodo 对应成员一致。四张逐帧主表保留到视野粒度，正式 A1 和 A4 需要脚本引用的逐核追踪 CSV。[M06 发布核对](benchmark-index/m06-publisher-audit.json)

M06 图 6 和图 7 的六张主表共有 7,735 行，去重后为 7,259 个实验 × 视野 × 帧。这些帧时刻均等于固定帧间隔与视野偏移之和，相对时间另加实验内恒定偏移。作者 R 脚本的两处阀门关联按绝对时间差选择最近记录，因此可能选中图像采集后的事件。受影响的发布行需用原始阀门日志核对。正式逐细胞评测仍需原始轨迹及实测时间证据。[时钟与阀门核验](benchmark-index/m06-source-clock-audit.json) · [作者代码和数据](https://doi.org/10.5281/zenodo.10471016)

M06 的采集编号对应实验，视野是实验内的技术重复。相邻帧号中有 281 对实测间隔大于 6 分钟。22,797 对可核对的 `N.Cells.Tracked.In.t+1` 都与下一观测帧的对应计数吻合，作者代码也用下一帧计算新生细胞数和瞬时生长率。当前帧总计数可用于视野级分析。同细胞评测仍缺逐核追踪，A2 群体分布评测仍缺单细胞样本或分布。[计数与时钟审计](benchmark-index/m06-frame-count-audit.json) · [作者归档](https://zenodo.org/records/10471016) · [采集方法](https://elifesciences.org/articles/88750v1)

M06 的六组视野表与汇总表共十二个文件在期刊附件和 Zenodo 中逐字节一致。图 6 补充图 1b 的 152 行均可由同一实验、条件和帧的公开视野重建细胞数、均值和样本标准差。图 7b 的 595 行中，88 行的区间端点非有限值，507 行可数值核对，其中 388 行的区间与同一行的均值、标准差和细胞数代入作者脚本公式所得结果有差异，17 行的均值落在所给区间之外。图 6c、6d 和 7c 的 1,035 个有限区间均可按同一公式复算。这些区间使用细胞数作分母，正式评测仍需原始轨迹或单细胞分布及独立采集分组。 [汇总统计审计](benchmark-index/m06-summary-statistics-audit.json) · [复算脚本](../scripts/audit_m06_summary_statistics.py) · [论文图 7](https://pmc.ncbi.nlm.nih.gov/articles/PMC10990491/#fig7)

S12 后续共振研究公开了六份实测数值矩阵，原作者的两份图表笔记本确认逐行读取为细胞轨迹。固定版本共含 1,053 行轨迹和 287,094 个有限观测值。后续论文将采集条件定义为基础稳态，原 S12 的正式条目针对另一批采集。六个矩阵均缺逐行采集编号。原计划八格仍待逐细胞轨迹、实测时钟和独立采集映射。 [S12 后续发布审计](benchmark-index/s12-followup-release-audit.json) · [复算脚本](../scripts/audit_s12_followup_release.py) · [后续论文](https://doi.org/10.1016/j.cels.2025.101514)

S13 已从 Dryad v7 官方版本包恢复 123,435,557 字节的 ROI 定量归档。S13 的 75 个 ROI 工作簿均可按文件名与索引连接，覆盖 36 个索引日期。78 对原始通道中，76 对的秒级时钟与 ROI 列一致。其中一张名为 `Fura_ratio` 的表实际存放 488 通道。44 个 ROI 的 50,248 个比值与作者 Excel 缓存相符，最大绝对差约 `5e-10`。另有一对缺失一个通道帧，一对的结合通道重复了 739 行同值记录。索引所列单个工作簿字节数与归档成员有差别，主 ZIP 与 v7、v9 的发布哈希一致。[工作簿审计](benchmark-index/s13-source-recovery.json)

S13 的三张 `Excel_fura_ratio_combined` 表共 1,844 行。已用公式引用或逐 ROI 的比值核对，把 92,365 个值追溯到 6 段原始电影。有 182 行沿用了另一段电影的文件名、帧号和时钟，复用同一显示键的比值不同。另有 149 行使用了拼接时钟。冻结预测窗口时须使用原始双通道的电影名和实测时钟，将三个拼接边界作为断点。正式划分仍待逐 ROI 动物分组及刺激切换记录。[合并表溯源收据](benchmark-index/s13-combined-clock-audit.json) · [原数据发布](https://doi.org/10.5061/dryad.j0zpc86jc)

两份按动物汇总的补充工作簿均包含 78 个品系、性别和编号标签。原始索引的 75 个 ROI 工作簿中，41 个文件名含可与汇总表精确对齐的完整标签。45 个对齐标签中，35 个跨工作簿复用。CASTF1 和 CASTF3 各在索引里跨两个日期，其中一份工作簿的索引日期为 2022-02-18，两个原始通道的影片名和 OOXML 创建日期均指向 2021-11-04。另一份工作簿的原始影片名与工作簿标题标注的动物组合也不同。文件名与索引日期需要同采集记录核对，逐 ROI 动物映射仍待确认。 [标签与日期审计](benchmark-index/s13-animal-label-audit.json) · [复算入口](../scripts/audit_s13_animal_labels.py) · [原论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC10547476/)

442 个有限的作者 MATLAB 片段中，325 个能与 Excel 的逐帧时钟匹配，277 个还在比值上唯一对应原始轨迹。这些片段跨 10 份工作簿、220 个电影 × ROI 和 27 个作者分析区间。作者的 R 程序要求人工输入 ROI 分组范围，并单独保存每次液体切换的时间表。正式划分仍需这两份采集记录。[片段审计及作者字段证据](benchmark-index/s13-source-recovery.json) · [作者 MATLAB 附件](https://doi.org/10.5281/zenodo.6540721) · [作者 R 附件](https://doi.org/10.5281/zenodo.7776210)

S13 的两份示例 XLS 和一份 MATLAB 输出共 13 条带标签的观测，已在三个影片中各唯一对应到原 ROI 的连续行，并用两个原始通道的逐帧比值复算出相同均值。10 条还有作者点数据文件支持，共恢复七个分析区间。有四处相邻区间共用一个边界帧。该帧是分析区间的一部分，确认实际刺激切换仍需事件日志；正式划分还需逐 ROI 动物分组。[标签与原始通道复算](benchmark-index/s13-labelled-interval-audit.json) · [复算脚本](../scripts/audit_s13_labelled_intervals.py) · [作者分析包](https://doi.org/10.5281/zenodo.6540721)

S11 的四个论文附片包均为单轨 MP4。图例说明视频展示的是精选细胞。正式前缀预测仍需原始分通道帧或按前缀计算的 ROI 轨迹，以及独立采集映射。[论文与补充材料](https://link.springer.com/article/10.15252/msb.20156458)

S11 的三个图源工作簿均无嵌入图像、附加对象或查询表，唯一外部关系为图 4 的相对 Excel 链接。图 1D 源 PDF 由两个 8 位索引色终点图像组成，四段附片各含一个视频轨。Lenus 的作者稿封面回指已核对的 UCD 记录。正式前缀评测仍需独立采集映射和可逐帧读取的原始通道。[容器核验](benchmark-index/s11-figure-container-audit.json) · [出版社附件](https://link.springer.com/article/10.15252/msb.20156458#Sec25)

S11 的正式论文说明，细胞分割所用掩膜来自时间平均图像栈。因此，用公开轨迹评估任意较早预测起点时，仅截断轨迹时间轴无法保证分割过程只见到当时的帧。正式评测需要原始通道或已证实可在预测起点重建的 ROI 观测，以及独立采集组对应。[论文 FRET 图像分析](https://link.springer.com/article/10.15252/msb.20156458)

S11 的图 4 工作簿内嵌外部链接缓存。链接列出 16 个工作表名，其中一表有 5,331 个缓存单元格，包括 30 个细胞列标题及 171 个时间点。每个缓存值均与已发布工作表的同一坐标精确相等。该缓存提供的是已发布轨迹副本，正式留出仍需独立采集映射和可从观察前缀生成的 ROI 信号。[缓存核对](benchmark-index/s11-figure4-link-cache-audit.json) · [出版社图 4 数据](https://static-content.springer.com/esm/art%3A10.15252%2Fmsb.20156458/MediaObjects/44320_2015_BFMSB156458_MOESM10_ESM.zip)

S11 的作者评议回复确认图 1G 和图 2 使用同一批轨迹。图 1 源工作簿共有 422 列完整且彼此不同的轨迹，其中 111 个表内编号跨表复用。三份公开 PDF 补充附件均已核对，逐细胞到独立采集的对应仍待取得。源表还含 62 对相邻时间点数值完全相等的观测，原始分通道帧可用于核对这些重复值。[作者回复，第 11 页](https://static-content.springer.com/esm/art%3A10.15252%2Fmsb.20156458/MediaObjects/44320_2015_BFMSB156458_MOESM7_ESM.pdf#page=11) · [附件与工作簿核验](benchmark-index/s11-figure2-lineage-audit.json)

S11 图 2A 在 ETH 存档论文中保留了 307 条矢量曲线。用 0 至 62 分钟的共同网格逐条比对，每条都能唯一连到图 1 源工作簿中的一个细胞列，四组 ±2 或 ±4 分钟的错位对照均未匹配。两个高剂量工作表各 111/111 条出现在图 2A，两个低剂量工作表分别为 30/100 和 55/100 条。图 2C 的 20 个柱段与图 2A 计数所得比例比较，有 10 个相差超过 0.1 个百分点，最大差 1.14 个百分点。图 2C 的图注称结果代表三次实验，现有附件缺这两面板之间及逐细胞到独立采集的对应表。正式前缀评测仍需原始成像通道或由观测前缀重建的 ROI。 [图 2 来源核验](benchmark-index/s11-figure2-membership-audit.json) · [复算脚本](../scripts/audit_s11_figure2_membership.py) · [出版社图注](https://link.springer.com/article/10.15252/msb.20156458/figures/3)

S11 三份图源工作簿的 1,532 条轨迹共确认 113 对数值复用。其中 112 对连接图 3 和图 4G，共有 4,510 个完全相同的观测。图 4G 对应观测的表格时间较图 3 早 2、4 或 6 分钟，另有 35 对的本地细胞编号不同。图 4D 同一工作表还含一对整条 171 帧完全相同的轨迹。正式划分应将已核对的复用对放在同组，仍需实测时钟、独立采集归属和可按观测前缀处理的原始图像。 [跨图来源与时钟审计](benchmark-index/s11-cross-figure-clock-audit.json) · [复算脚本](../scripts/audit_s11_cross_figure_clocks.py)

S14 的 Mendeley v1 清单只列出已归一化的轨迹。BioStudies 补充包中的两段 AVI 各 80 帧，均为带标注的对照与处理拼接片段。正式前缀预测仍需带采集和 ROI 标识的原始影片，或按当时可见数据计算的 ROI 信号。[Mendeley v1 文件清单](https://data.mendeley.com/public-api/datasets/ddsj9pjhf6/files?folder_id=root&version=1) · [BioStudies 补充包](https://www.ebi.ac.uk/biostudies/studies/S-EPMC6927338)

S14 后续研究成像表 `20201222.mat` 的 SHA-256 与发布清单一致。最大的轨迹表有 1,235 条记录、870 个神经元 ID、34 个采集日与视野组合，覆盖 2020 年的 10 个采集日。早期表的 2017 年四个采集日在后续轨迹表和影片元数据表均未出现。930 条带有起止帧记录的轨迹中，756 条能按采集日、视野和相同起止帧序列唯一匹配影片。后续论文同样用整部影片的时间中位数作像素基线，并按影片中观察到的响应选择 ROI。正式前缀评测仍需原始影像或按当时可见观测生成的 ROI 信号。[MAT 审计](benchmark-index/s14-followup-mat-audit.json) · [发布档案](https://doi.org/10.17632/mwxrm8g5jz.1) · [论文成像分析，第 5 页](https://repositorio.uca.edu.ar/bitstream/123456789/17413/1/retinal-basis-light.pdf#page=5)

S14 后续论文数据集中有两份公开采集工作簿。其中一份记录了原四个采集日的六条影片条目，原发布 625 条轨迹的刺激开关帧序列逐日吻合。公开清单的 833 个文件中未见相应影片名或数据别名，六条条目没有动物 ID。正式评测仍需可从观测前缀复现的信号及 ROI 到影片的映射。[后续论文数据](https://doi.org/10.17632/mwxrm8g5jz.1) · [原始发布](https://doi.org/10.17632/ddsj9pjhf6.2)

S14 的 2019 年 v1 附件通过出版方 SHA-256 校验，唯一数据矩阵的 194 条轨迹与 v2 的 `movie_1_data` 各有一个逐帧完全相同的对应。新版的 625 个 `mouse_id` 值都与采集日期相同。这个版本对应补充了四个采集日的已发布轨迹索引，正式前缀预测仍需原始帧或只按观测历史生成的 ROI，以及可追溯的采集分组。 [版本逐行比对](benchmark-index/s14-release-version-audit.json) · [论文处理步骤](https://pmc.ncbi.nlm.nih.gov/articles/PMC6927338/#S10)

S14 早期发布的 194 个细胞全部且恰好对应新版中同时通过作者两项响应分数筛选、具有聚类标签及完整稀疏主成分的细胞。这些分数使用刺激后的观测，早期发布的成员范围因此依赖后续响应。新版同一行有两部完整影片的记录共 619 条，其中 193 条属于早期发布。作者公开仓库唯一提交的完整文件树含三份分析脚本，构表依赖的采集表和上游数据对象未收入该仓库。[论文的细胞筛选方法](https://pmc.ncbi.nlm.nih.gov/articles/PMC6927338/#S10) · [版本与筛选复算](benchmark-index/s14-release-version-audit.json) · [作者聚类代码](https://github.com/FellerLabCodeShare/ipRGC-development-project/blob/1c0f16c5cda9a290168292cc7657c9d8ba0729ad/clusterCells.m)

O06 的终点 A2 已验收四个方法。追踪 A3 的四类文库经条形码规范化后对齐 3,223 个细胞。作者两版代码均把 HTO 用作条件标签，分泌捕获的先后顺序由另一组字段标注。公开 GEO 文库元数据只提供组织和细胞类型字段，三个 A3 方法仍待供体或独立采集组的映射。[GEO 记录](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE200690) · [作者分析代码](https://doi.org/10.5281/zenodo.7515637)

O06 原始测序归档的 14 个 run 已逐项与 8 个 GEO 文库对齐。追踪部分有 7 个 run，其中四个 RNA run 共享同一 GEO 文库、SRA experiment 和 BioSample，其余三个 run 分别对应 HTO、表面蛋白和细胞因子文库。RunInfo 的供体字段均为空，逐细胞独立采集分组仍需来源映射。[NCBI BioProject](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA826085) · [测序记录核对](benchmark-index/o06-tracing-run-audit.json)

O06 的图 6b、c 源表提供 2,965 个唯一细胞条形码的两个分泌窗口标签。逐条匹配 GEO 后，2,965 个细胞均同时出现于追踪实验的四类文库。扩展图 7a 的条形码集完全一致，扩展图 7c 和 8c 的 1,804 个细胞逐个共享同一聚类标签。出版方报告第 2 页确认追踪多组学共使用三个阵列。A3 的 B03、B05、B07 仍需逐细胞阵列或供体归属及独立采集证据。 [图源追踪审计](benchmark-index/o06-publisher-tracing-audit.json) · [论文图源](https://link.springer.com/article/10.1038/s41592-023-01841-y)

O06 的作者同行评审回复明确记录，终点 0、1、6、16 小时的细胞来自同一供体，按条件标记后混池测序。10 小时分泌追踪的三个多组学阵列单列，图 5 展示四个流式时间点。A2 的两折按时间留出。A3 的三个方法仍需每个条形码的阵列或供体来源。 [追踪回复第 12 页](https://static-content.springer.com/esm/art%3A10.1038%2Fs41592-023-01841-y/MediaObjects/41592_2023_1841_MOESM3_ESM.pdf#page=12) · [终点回复第 16 页](https://static-content.springer.com/esm/art%3A10.1038%2Fs41592-023-01841-y/MediaObjects/41592_2023_1841_MOESM3_ESM.pdf#page=16)

M07 的两条 CCI H100 队列由常驻脚本记录进程、逐折落盘和复跑核验。只有连续两次确认队列和训练进程均已退出，才会从已完成折接续一次。[M07 续跑监测器](../scripts/watch_m07_h100.py)

M07 B02 的七个采集日留出首跑已评分，等折 nMAE 均值 0.078745，样本方差 0.00005904。持久性参照均值 0.080066，B02 在 5 / 7 折误差更低。独立 H100 复跑已启动，完整证据核验待复跑齐备。[运行证据索引](benchmark-index/data-task-method.csv)

## S09 的前缀划分与重复留出

S09 的两份数值主包已独立验收，共 5,376,715,494 字节。`Data_files.zip` 和 `SourceData.zip` 的 MD5 与 Figshare v1 固定值一致，分别有 64 和 17 个 ZIP 目录条目通过归档检查。两份文件均已生成 SHA-256，来源清单状态为 `acquired`。从完整主包重算的三份癌细胞 MATLAB 文件 SHA-256，与 CCI 候选评测锁定的输入一致。[发布归档](https://doi.org/10.6084/m9.figshare.27047617.v1) · [验收工具](../scripts/verify_download_completion.py)

已核对 Figshare v1 的作者分析代码。补充数据 2 的主流程在导出前调用 `filter_data.m`，用第 190 帧是否有值决定整条轨迹的保留。两个 Excel 导出函数还根据派生 ERK 特征和终点染色的缺失删行。四张补充数据 2 工作簿逐行均为 83,520 条记录，前 151 帧连续可见的 73,145 条轨迹也全部具备 190 帧。严格的 A1 前缀评测需要筛选前的轨迹。A3 重复留出需要原始强度或在训练重复上单独拟合的归一化，因为发布脚本合并三个重复拟合了校正。[Figshare v1 数据与代码](https://doi.org/10.6084/m9.figshare.27047617.v1)

已从发布主包逐成员核验三个筛选前重复。以下计数以进入前缀预测时可见的 151 帧为分母。

| 重复 | 井 | 前 151 帧完整 | 前缀完整且缺第 190 帧 |
| --- | ---: | ---: | ---: |
| 1 | 96 | 40,536 | 3,739 |
| 2 | 96 | 59,339 | 5,955 |
| 3 | 96 | 58,510 | 5,952 |

共 158,385 条轨迹符合前缀条件，其中 15,646 条（9.88%）会被末帧筛选排除。输入资格只使用前 151 帧和预测起点的观测，未来缺测只参与评分掩码。候选运行按重复保存九个起点的可见窗口数、可评分窗口数和实测目标数。[复核脚本](../scripts/audit_s09_cancer_input.py)

三个癌细胞重复的 288 个井均有与 ERK 轨迹对齐的免疫荧光坐标数组。前 151 帧连续可见的 158,385 条 ERK 轨迹中，41,604 条（26.27%）在 11 个免疫荧光帧里都没有同时有限的 X、Y 坐标，其中 26,032 条仍观测到了最后一帧 ERK。作者的 `putbackmoviedata.m` 把完整的影片 ERK 数组放回用 NaN 填补的配对结构。坐标覆盖用于审计，A1 的资格只取 ERK 前缀。[发布归档](https://doi.org/10.6084/m9.figshare.27047617.v1) · [复核脚本](../scripts/audit_s09_cancer_input.py)

第三个重复通过 ZIP CRC32、SHA-256 和 96 个井的核对后，S09 A1 的 B01 候选评测在 CCI 按整重复留出完成三折首跑及独立复跑。两次运行的冻结划分、标准化参数、逐折指标和 checkpoint 张量一致。三个重复共 1,370,225 个窗口满足资格，其中 1,366,677 个窗口有实测目标。下表为报告指标乘以各折训练标准差后得到的原始 EKAR 比值单位 MAE。各折中保持当前值的误差均最低。[候选实现](../biowm/s09_benchmark.py)

| 留出重复 | 可评分窗口 | 训练标准差 | B01 | 训练均值 | 保持当前值 | 线性趋势 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 350,720 | 192.582 | 0.026911 | 0.035902 | **0.001920** | 0.002886 |
| 2 | 511,699 | 70.807 | 0.062891 | 0.065543 | **0.055464** | 0.098223 |
| 3 | 504,258 | 191.393 | 0.078175 | 0.095042 | **0.076021** | 0.113463 |

第二、第三重复里，绝对值大于 10 的观测分别占 0.0335% 和 0.0466%，却分别贡献 99.9999% 和 99.9994% 的组内离均差平方和。阈值用于诊断，候选运行保留了所有符合可见性规则的观测。固定已复跑验证的预测值，改用训练重复的 IQR 除以标准正态 IQR 作为尺度，原训练标准差为该尺度的 5,264–15,578 倍。三折等权的稳健尺度 MAE 为 B01 4.318、保持当前值 3.404，保持当前值在三个留出重复中仍各自最低。本次敏感性分析只改变误差单位，结果仍放在候选评测中。[比值分布审计](../scripts/audit_s09_cancer_input.py) · [评分尺度复核](../scripts/audit_s09_score_scale.py)

CCI 使用相同留出重复、预测窗口和 B01 超参数，交叉比较标准差或 IQR 训练尺度，以及原值或缩尾后的训练值。缩尾界限是每折训练重复的第 0.1 和 99.9 百分位，仅应用于用于拟合的输入与目标。三个新拟合设置共九个模型，独立复跑的指标和权重张量一致。表中 MAE 使用未经缩尾的测试数据，以原始 EKAR 比值计量。[拟合敏感性脚本](../scripts/audit_s09_fit_sensitivity.py)

| 留出重复 | 原 B01 | 仅更换训练尺度 | 仅缩尾训练值 | 更换尺度与缩尾 | 保持当前值 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.026911 | 0.026911 | 0.003421 | 0.003412 | **0.001920** |
| 2 | 0.062891 | 0.062891 | 0.060726 | 0.060723 | **0.055464** |
| 3 | 0.078175 | 0.078175 | **0.073669** | 0.073704 | 0.076021 |
| 三折等权 | 0.055993 | 0.055993 | 0.045939 | 0.045946 | **0.044468** |

仅更换训练尺度时，三个留出重复的原始单位 MAE 变化均小于 `1e-8`。训练值缩尾使三折等权 MAE 下降 18.0%，该设置在重复 3 改善了保持当前值的误差，三折等权 MAE 仍高 3.3%。[拟合敏感性脚本](../scripts/audit_s09_fit_sensitivity.py)

### CCI H100 验证

S09 A1 在原有三折上用 H100 拟合并评分 B01 与 B03，逐折权重、指标和评分窗口数通过独立复跑核对。三折等权的原始比值 MAE 为保持当前值 0.044468、B01 0.055993、B03 0.379923。B03 的误差主要来自留出重复 1（0.997803）。[A1 H100 入口](../biowm/s09_h100.py)

S09 A1 的 B04 和 B05 在相同三折上也通过 H100 独立复跑。逐折误差、评分窗口数和模型权重完全一致。三折等权的原始比值 MAE 分别为 B04 9.600418、B05 0.195633、保持当前值 0.044468。B04 和 B05 都使用原冻结前缀和训练尺度。后续 H100 队列将 B02、B06、B07、B08 分到两个并行任务流，每种方法按折保存首跑和复跑产物。[A1 H100 入口](../biowm/s09_h100.py) · [后续队列](../scripts/run_s09_remaining_h100.sh)

同一 S09 A1 候选划分上的 B02 已完成 H100 三折首跑和独立复跑。权重、指标和评分窗口逐折一致。按原训练尺度标准化后，三折等权 nMAE 为 B02 0.000631521、保持当前值 0.000396825，B02 在一折低于保持当前值。三折分别评分 350,720、511,699 和 504,258 个窗口。[A1 H100 入口](../biowm/s09_h100.py)

B06 在同一 S09 A1 候选划分上完成三折 H100 首跑和独立复跑，逐折权重、指标与评分窗口一致。按原训练尺度计算的三折等权 nMAE 为 B06 0.001220587、保持当前值 0.000396825。三个留出组中保持当前值的误差均更低。[A1 H100 入口](../biowm/s09_h100.py)

B08 在同一 S09 A1 候选划分上完成 H100 三折首跑和独立复跑。模型权重、指标和固定评分窗口逐折一致。按原训练尺度计算的三折等权 nMAE 为 B08 0.001638495、保持当前值 0.000396825。三个留出组中保持当前值的误差均更低。[A1 H100 入口](../biowm/s09_h100.py)

CCI 的 S09 候选队列可用常驻监测器接续。监测器连续两次核对协调锁、目标训练进程和逐方法验收收据，确认队列已空且仍有未验收方法后调用原 H100 入口，从完整折继续。每次接续的结果写入 `A1.remaining-h100-watch.json`。[CCI 接续监测器](../scripts/watch_s09_remaining_h100.py)

S09 A3 使用作者跨重复校正前的蛋白强度。三个重复的 288 个井分别按原始影片细胞索引核对，蛋白列由作者的通道及染色轮次表确定。116,781 个细胞前 151 帧 ERK 连续可见，且至少有一项同轮坐标和实测强度均可用的终点。19 个读出均纳入三折 H100 首跑和独立复跑。保留原始强度的正负号，拟合所用的变换参数只来自训练重复。[A3 H100 入口](../biowm/s09_paired.py) · [原始配对输入与冻结划分](benchmark-index/s09-a3-source-audit.json)

S09 A3 的 B03、B05 和固定步长 B07 共享冻结的 151 帧可见 ERK 历史、19 项读出和三个整采集重复留出折。归一化从训练重复拟合，评分按实测配对、井、读出和留出重复聚合。三个方法均通过 H100 首跑、独立复跑及存档权重重评分，已纳入正式索引。固定步长 B07 的三个复跑折共用 2,044,312 个细胞 × 读出评分对。[A3 正式验收](benchmark-index/s09-a3-acceptance.json) · [B07 验收收据](benchmark-index/s09-a3-b07-fixed-acceptance.json) · [固定步长运行入口](../scripts/run_s09_paired_fixed_b07_h100.sh)

在逐井、逐读出和逐重复等权的候选比较中，训练中位数、最后一帧岭回归和包含历史的岭回归的标准化 MAE 分别为 1.222119、1.320076 和 1.323076。标记 pERK 的核信号在重复 2 有 14,794 / 39,358 个配对值为负，重复 1 和 3 分别为 7 / 27,255 与 2 / 41,249。结果对应发布数据中校正前的测量尺度。[A3 读出与评分流程](../biowm/s09_paired.py)

O03 的 B11 CPA 和 B13 State 已纳入 B 任务正式索引。冻结协议以 12 小时样本拟合，18 小时支持和查询来自不同重复。两种模型沿用同一公开 GO 图，在 CCI H100 上首跑和独立复跑的六折指标及模型权重一致。按折等权的预算 AUC 为配对对照 0.972301、B13 1.993659、训练均值 6.197107、B11 10.593461，越低越好。B11 的验证样本取自 12 小时拟合库。[验收收据](benchmark-index/o03-b-go-acceptance.json) · [GPU 基线](../biowm/o03_b_h100.py) · [B11 H100 入口](../biowm/o03_b_cpa.py) · [B13 H100 入口](../biowm/o03_b_state.py)

S09 的 A1 筛选前癌细胞队列已纳入正式索引。三个独立采集重复共 288 井，留出集有 1,366,677 个评分窗口。B01–B08 均通过三个整重复留出折的 H100 独立复跑。A3 和 B 按各自任务审核。[A1 验收收据](benchmark-index/s09-a1-acceptance.json) · [B07 三折核验](benchmark-index/s09-a1-b07-verification.json) · [正式证据导入入口](../scripts/publish_s09_a1.py)

## 预测输入与起点消融

CCI H100 已核验 A1 输入历史与计划消融、A2 预测锚点消融，以及 S02 二乘二和 B13 State 多起点拟合的后续实验。实验说明、六份逐折或汇总数据以及复跑核验入口集中在同一个目录。[预测消融结果](forecast-information/README.md)

S06 B06 同起点 A4 复用 A1 的权重和四个冻结留出折。两种视图保有同一批双通道轨迹和相同四帧未来真值，揭示视图仅增加预测起点的两项观测。CCI H100 的两轮评分逐折一致，覆盖 12 个采集日和 298,880 个评分窗口。揭示后等折 nMAE 为 B06 0.255202、匹配持久性 0.282390，模型在 4/4 折和 10/12 采集日误差更低。采集日配对差均值 0.027188，样本标准差 0.025168。模型揭示评分复现 A1，H100 持久性与原参照的汇总差异最大为 3.56×10⁻¹⁰。[逐日及逐折验收](benchmark-index/s06-a4-b06-acceptance.json) · [H100 评分入口](../scripts/run_s06_a4.py)

## Tahoe 的板号、剂量与训练重叠审计

固定版本的六份轻量元数据已分别核对发布校验值。14 块板各有 96 个唯一样本，其中每板两份为 DMSO 对照。非对照记录共有 379 个处理标签和 1,137 种药物剂量条件，剂量单位均为 `uM`。去掉标签首尾空格后，非对照处理可全部连接药物表。1,137 种条件中，981 种仅出现在一块板，152 种出现在两块板，3 种出现在三块板，1 种出现在全部 14 块板。板留出评测需要显式记录训练和查询之间的条件覆盖；每块板的 DMSO 可用于板内对照。[固定发布版本](https://huggingface.co/datasets/tahoebio/Tahoe-100M/tree/349e2a55f5538a3e73b32a06c6bdd8e9e87011e8) · [元数据审计工具](../scripts/audit_tahoe_metadata.py)

截至此次审计，从 2,711 个已验证的表达分片汇总到 76,516,663 行，覆盖 14 块板。每板选取一个分片核对样本、板号、处理标签和细胞系连接，得到 395,143 行、724 个样本 ID、50 个实测细胞系 ID，未发现重复细胞标识。注释表的范围为 102 个 Cellosaurus ID。完整的 `obs_metadata.parquet` 尚在待验收清单，正式子集划分等待完整的细胞身份核对。[元数据审计工具](../scripts/audit_tahoe_metadata.py) · [发布数据卡](https://huggingface.co/datasets/tahoebio/Tahoe-100M)

Arc Institute 的 ST-HVG-Tahoe 和 ST-SE-Tahoe 均由发布方标记为 Tahoe 训练产物。两份模型卡列出了各自的 few-shot 和 zero-shot 检查点，并给出了测试细胞背景。O09 使用这些权重时应记录来源重叠，纳入开放预训练成绩。受控成绩使用对应的隔离训练数据。[ST-HVG-Tahoe 模型卡](https://huggingface.co/arcinstitute/ST-HVG-Tahoe) · [ST-SE-Tahoe 模型卡](https://huggingface.co/arcinstitute/ST-SE-Tahoe)

对 14 个逐板留出折逐一比较查询样本和其余 13 块板。1,316 个非对照样本中，329 个在其余板具有相同处理剂量条件，951 个具有已见处理标签但剂量条件未见，36 个处理标签未见。最后一组全部来自 plate13。plate6 和 plate14 各自的 94 个非对照样本均有跨板相同条件，plate4 的 94 个样本中仅一个有相同条件。总体分数需和按板、按条件覆盖分层的结果一起解读。新标签组目前只涉及一块查询板，板和标签效应无法从这个分组单独区分。[板留出覆盖审计工具](../scripts/audit_tahoe_plate_splits.py)

审计时的 2,715 个已验收表达分片共含 76,629,559 行，投影列均通过样本、板号、处理标签及细胞系连接检查。观察到的 65,555 个处理样本与细胞系组合，在查询板上均能找到同细胞系的两个 DMSO 样本。其中 16,067 个还能在至少一块训练板找到相同剂量条件、同细胞系及两个 DMSO 样本。覆盖计数使用当时已验收的分片，完整细胞标识核对和正式划分仍待完成。[板留出覆盖审计工具](../scripts/audit_tahoe_plate_splits.py)

随后对 2,722 个已验收表达分片做全局标识排序。76,827,127 个表达行的 `BARCODE_SUB_LIB_ID` 均不同，零标识跨板、跨样本或跨细胞系重复。定版数据卡将该字段定义为细胞标识及观测元数据的连接键。上述结论覆盖此次已验收的表达数据。其余表达分片和独立的 `obs_metadata.parquet` 双向标识核对仍待完成。[细胞标识审计工具](../scripts/audit_tahoe_cell_ids.py) · [发布数据卡](https://huggingface.co/datasets/tahoebio/Tahoe-100M/blob/349e2a55f5538a3e73b32a06c6bdd8e9e87011e8/README.md)

细胞标识审计的 `--watch` 模式在观测文件验收后复算 SHA-256，并与当时已验收的表达分片做双向标识核对。全量表达文件验收后自动复核两侧唯一数、重复数及各自未匹配数。进度和结果分别写入 `O09.cell-identity-progress.json` 与 `O09.cell-identity-audit.json`，并记录固定发布版本。[自动细胞标识核对工具](../scripts/audit_tahoe_cell_ids.py)

固定版 `obs_metadata.parquet` 已按发布 SHA-256 验收，共 100,648,790 条唯一细胞标识。质量标签为 `full` 的有 95,624,334 条，`minimal` 有 5,024,456 条。将 2,862 个已验收表达分片的 80,778,494 条记录逐条连接到观测文件，全部匹配到 `full` 组，板号、样本和细胞系均一致。此次表达快照未覆盖的观测标识包括 14,845,840 条 `full` 和 5,024,456 条 `minimal`。全量对账将分别报告两个质量组的剩余标识。[核对工具](../scripts/audit_tahoe_cell_ids.py) · [Arc 数据说明](https://github.com/ArcInstitute/arc-virtual-cell-atlas/blob/main/tahoe-100M/README.md)

完整观测表的板号、样本、处理标签、精确剂量和细胞系均通过连接核对。按 `full` 组中至少一个细胞计覆盖，14 个逐板留出折共有 65,618 个处理样本与细胞系组合，均可在查询板匹配该细胞系的两个 DMSO 样本。其中 16,132 个组合在其他训练板也有同剂量、同细胞系及两个 DMSO 样本，较部分表达分片审计多 65 个。完整表达分片验收后将用其标识核对这套覆盖。[板留出审计工具的 `--observations` 模式](../scripts/audit_tahoe_plate_splits.py)

在观测审计中加入 `--membership` 可生成候选成员清单，记录每折的 13 块训练板与 1 块查询板、1,344 个样本的板号和精确剂量，以及每个样本中各细胞系的 `full` 质量细胞计数。清单固定输入元数据哈希和发布版本，生成文件的 SHA-256 写入审计收据。14 个板留出折和 95,624,334 条观测的成员计数已独立复核。后续正式评分在全量表达身份核对后接续。[候选成员清单生成入口](../scripts/audit_tahoe_plate_splits.py)

全量核对覆盖 3,388 个表达分片。95,624,334 个表达标识全部与 `full` 观测组匹配，无重复标识或板号、样本、细胞系错配。观测表另有 5,024,456 个 `minimal` 标识。独立从表达分片读取板号、样本、处理标签和细胞系后，重算的 14 折覆盖计数与观测元数据完全一致。

已冻结逐板留出的组成员关系。每折用 13 块板作训练成员、1 块板作查询成员，共核对 1,344 个唯一的样本。冻结收据记录各折样本和细胞数，并绑定获取、身份、两侧覆盖与成员清单的 SHA-256。B 与 C 的支持预算、评分输入和方法适配仍需各自确定。预训练重叠按原有隔离规则记录。[冻结收据](benchmark-index/tahoe-frozen-plate-membership.json) · [核对与冻结入口](../scripts/audit_tahoe_plate_splits.py)

Tahoe 已见条件的 Task B 候选在 CCI H100 完成全部 14 个查询板的两项参照和独立复跑。各组的拟合、支持与查询分属不同板，基因面板只用各折拟合细胞确定。板等权预算 AUC 为同细胞系 DMSO 1.622874、同条件训练均值 8.573377。[逐折结果与复现](tahoe-b-pilot.md)

Tahoe 的 Task C 固定揭示在 CCI H100 核验了 14 折，并将 B11 和 B13 纳入正式索引。每折有独立的查询板、旧任务板和两个反馈板，拟合来自其余板。两次揭示后分别报告查询预算 AUC 和旧任务变化。[结果与复现](tahoe-c-feedback.md)

Tahoe 的 Task D 学习型离线回放已在 CCI H100 正式验收 14 折。每折从两个独立反馈板冻结 32 条候选，在第三个查询板比较等预算的随机顺序和优先覆盖顺序。CPA、State 和同细胞系 DMSO 初始参照均已复跑，选择顺序对三种初始预测的结果各异。[逐折结果与复现](tahoe-d-learning.md) · [学习型验收收据](benchmark-index/tahoe-d-acceptance.json)

Tahoe Task B 的受控 State/B13 候选与两项参照共用冻结的 14 折和评分输入。独立复跑逐折分数和权重一致，板等权预算 AUC 为 State 2.493757、DMSO 1.622874、训练均值 8.573377。[分折结果与复现](tahoe-b-state.md)

Tahoe Task B 的原生 CPA/B11 采用独立验证板，保持与 State 相同的拟合、支持、查询和特征。在 CCI H100 核验 14 折，板等权预算 AUC 为 CPA 14.815163。支持更新在 14 折均降低了 CPA 的查询误差。[分折结果与复现](tahoe-b-cpa.md)

Tahoe 的已见剂量代表子集 B 已纳入正式索引。14 个独立查询板共 224 个查询组，底层固定数据版本为 CC0-1.0。B11 和 B13 的 H100 首跑与独立复跑逐折通过核验。全量评测另行审核。[代表子集验收收据](benchmark-index/tahoe-b-acceptance.json) · [发布许可](https://huggingface.co/datasets/tahoebio/Tahoe-100M)

## 数据大小与总量

核查日期为 2026-11-20。按官方归档文件、公开树元数据或 HTTP HEAD 的字节数求和。GB 使用十进制，GiB 使用二进制。总量口径是拟接入的公开数值文件、处理包和必要元数据，按文件当前存放形式计量。原始测序、按申请获取的原图、解压副本和转换缓存另计。已有归档中的重复格式和派生件按表中所选口径处理。跨研究的样本复用仍待源数据验收。

| 口径 | 已知总量 |
| --- | ---: |
| 35 项候选的基准主包 | **420.53 GB**（420,528,628,616 B，391.65 GiB） |
| 基准主包加已列出的额外处理归档 | **521.35 GB**（521,353,315,390 B，485.55 GiB） |
| 再加 S13 原始显微电影与索引 | **602.81 GB**（602,811,446,880 B，561.41 GiB） |
| 基准主包去掉 Tahoe-100M 和 Parse 10M，仅看其余来源 | **36.21 GB**（36,214,286,075 B，33.73 GiB） |
| 方案首批 8 项的基准主包 | **3.24 GB**（3,243,532,869 B，3.02 GiB） |

35 项均列在下表。29 项已取得所选原发布包字节数，S10、S11 和 S15 按已公开的子集计，O11 按有同一研究来源的 scPerturb 协调版计。S12 和 M09 的实测包容量待核。S10、S11、S15 的全量实测覆盖和 O11 Broad 原发布格式的大小继续单列。 [S10 作者仓库](https://github.com/Adewunmi91/information_theory/tree/9fe3d81a55b156296576537c3d8698e35580a603/channel_capacity) · [S12 原论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC11894796/) · [M09 原论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC7549069/) · [O11 协调版](https://zenodo.org/records/10044268)

### 分类小计

| 目录 | 候选数 | 有主包字节数 | 主包字节数 | 额外处理字节数 |
| --- | ---: | ---: | ---: | ---: |
| S · 哺乳动物信号及扩展 | 15 | 14 | 13,264,436,402 | 398,103,882 |
| M · 微生物响应 | 9 | 8 | 17,226,280,619 | 1,886,751,177 |
| O · 组学与终点 | 11 | 11 | 390,037,911,595 | 98,539,831,715 |

### 主要容量差异与可选子包

- **Tahoe-100M** 的 3,388 个矩阵分片为 337.645 GB，七份通用元数据为 2.302 GB，主包合计 **339.947 GB**。预计算 pseudobulk DE 有 1,026 个文件，合计 88.860 GB。再计五份仓库文档和教程，整个 4,427 文件版本为 428.807 GB。O09 和 O10 合计约占基准主包体量的 91.4%。 [文件清单](https://huggingface.co/datasets/tahoebio/Tahoe-100M/tree/349e2a55f5538a3e73b32a06c6bdd8e9e87011e8)
- **Parse 10M** 的 2026-02-03 主包为 **44.368 GB**。Pseudobulk 与 DEG 文件另有 9.567 GB，三个一起为 53.935 GB。 [文件清单](https://www.parsebiosciences.com/datasets/10-million-human-pbmcs-in-a-single-experiment/)
- **S13 胰岛钙动态**的定量包为 123.436 MB，四个原始电影 TAR 与索引另有 **81.458 GB**。 [文件清单](https://doi.org/10.5061/dryad.j0zpc86jc)
S13 的完整日历复核覆盖 75 个工作簿，其中 61 份可从对齐的原片名读到唯一日期，共 25 个日期。索引与原片名有 7 处日期冲突，其中 4 处的工作簿名和 OOXML 创建日期均支持原片名。频谱补充表的 509 行、85 个动物标签字符串和八个品系均标 `2021-07-29`，该日可从原片名核对的三份原始工作簿均标 B6。这一日期列无法连接样本与采集日。 [日历审计](benchmark-index/s13-movie-calendar-audit.json) · [复算入口](../scripts/audit_s13_movie_calendar.py)

S13 的 75 份 NIS 定量工作簿没有隐藏工作表、批注或外部链接。14 份补充工作簿的 7 处链接留有 4 份不重复的外部表缓存，内容为蛋白名称、基因 ID、临床资料或按动物汇总的蛋白量。Dryad 确认列出 16,930 字节的独立影片索引，文件行仅提供下载入口，复测返回 HTTP 403。八格仍需逐 ROI 动物归属和实测阶段切换时刻。 [工作簿及索引审计](benchmark-index/s13-workbook-container-audit.json) · [Dryad 发布](https://datadryad.org/dataset/doi:10.5061/dryad.j0zpc86jc)

按索引与原片日期相符、工作簿和原片均标注同一品系筛出 52 个工作簿、25 个采集日、八个品系。冻结整品系留出候选，55 段均使用对齐的原始通道比值，按原始帧号检测断点并保留实测时间。输入为最近 8 个连续已记录帧，评分预测后 4 个帧。按帧号中断、非递增时钟和大于原片中位帧间隔 1.5 倍的间隔断开，实际从起点到第 4 个目标帧为 34.65–56.68 秒。各折无品系或原片日期交叉。 [冻结候选](benchmark-index/s13-strain-prefix-run-spec.json) · [H100 入口](../scripts/run_s13_strain_prefix_h100.sh)

候选的 B01 及三个简单参照通过 CCI H100 独立复跑，共 610,989 个可评分窗口。先按 ROI、电影和采集日汇总，再对八个留出品系等权。B01 在 6/8 个品系 nMAE 低于匹配持久性，整体均值分别为 0.016920 和 0.016425。持久性减 B01 的配对均差为 −0.000495，样本标准差 0.001572。按各折训练尺度换回原始比值单位后，品系均值 MAE 仍由持久性略低，0.073112 对 0.074015。该候选按文件名证据筛组，逐 ROI 动物对应和刺激切换记录仍待补齐，S13 的原正式条目继续待审计。 [候选独立复跑](benchmark-index/s13-strain-prefix-candidate.json) · [研究原文](https://pmc.ncbi.nlm.nih.gov/articles/PMC10547476/)

- **首批可按附件裁剪**。如果 O04 只取 Timecourse 和 Pulse 的未过滤计数、哈希、元数据及一份合并标注表，相应文件为 395.829 MB，首批合计 1.906 GB。上表按下载完整 O04 处理归档计。 [文件清单](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE239nnn/GSE239731/suppl/)
- **O03 可单取 untargeted**。六份标准文库矩阵、六份匹配 guide 表和 feature reference 共 491.709 MB。上表按同时含标准与合并矩阵的作者归档计。 [文件清单](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE250nnn/GSE250558/suppl/)
- **O01 可单取 A549**。六份 A549 附件合计 229.716 MB，上表按父归档计。 [文件清单](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE131nnn/GSE131351/suppl/)

### 35 项逐项明细

主包列保留精确字节数。额外处理包列只列该来源可选增量。论文或原表的生物规模沿用原有记录。配置同时保留分组字节数、文件名、原始电影和其他未计入的附档。

| 来源 | 参考资料记录的规模 | 主包字节数 | 额外处理字节数 | 容量依据、范围和数据接入难度 |
| --- | --- | ---: | ---: | --- |
| S01 NFκB：巨噬细胞极化 | 论文报告6×8=48条件，每条件2个生物重复，68,056个细胞，每条98帧 | 185,761,152 | +173,626,962 | 难度中。版本 1。下载清单实际列出 100 个 XLSX。主包计轨迹和 QC，预计算特征单列。 [官方大小](https://data.mendeley.com/datasets/gkxzb5hcmk/1) |
| S02 Opto-ERK：随机光输入 | 公开Source Data v1.1 ZIP约723.6MB；细胞/实验/程序总数待字段核 | 723,609,060 | — | 难度中。Source Data v1.1。 [官方大小](https://zenodo.org/records/7808385) |
| S03 NFκB：顺序刺激记忆 | 24种顺序×3个剂量层=72个主条件；论文初始数据集超过10,000个细胞；图示来自2个独立重复，完整重复结构仍待文件核 | 14,362,879 | +28,226,362 | 难度中。主包是顺序刺激核心轨迹。其余数值附件含补充实验和派生表，单列为可选包。 [官方大小](https://github.com/tay-lab/Sequential_NF-kB_stim/tree/c4f448e1cc4444f4b9d721d4cf27eaf5e899ca40) |
| S04 ERK：光输入 × RNAi | RNAi筛查50个MAPK蛋白；Data.zip约129MB（早期公开版本）；总细胞/实验数待核 | 135,132,607 | +95,996,601 | 难度高。使用版本 2 的 Data.zip。独立 CODEX 附件单列，脚本和其他附件留在记录中。 [官方大小](https://data.mendeley.com/datasets/st36dd7k23/2) |
| S05 p38 + NFκB：双通路 | 4刺激×6剂量，每条件2个生物重复；AllDataSets.mat约1.9GB | 1,871,169,430 | — | 难度中。作者数值 MAT。 [官方大小](https://zenodo.org/records/8274567) |
| S06 ERK + Akt：GPCR响应 | 论文报告约68,000个细胞；图级数据与脚本ZIP合计约96.4MB | 94,717,280 | — | 难度高。六个图源 ZIP 含数据和脚本。完整逐细胞轨迹覆盖需独立验收。 [官方大小](https://zenodo.org/records/5836623) |
| S07 NFκB：空间输入 | 公开代码与数据ZIP约45.0MB；细胞/程序/重复总数待核 | 44,984,439 | — | 难度高。原发布包将数值和代码打在一起。 [官方大小](https://zenodo.org/records/6858118) |
| S08 RTK：细胞系与药物背景 | 公开Source Data ZIP约4.5GB；细胞/独立实验数待核 | 4,531,386,188 | — | 难度高。作者公共 Source Data ZIP。 [官方大小](https://zenodo.org/records/15282876) |
| S09 ERK历史 → 蛋白终点 | 两份 Figshare v1 数值 ZIP 已按发布校验值验收 | 5,376,715,494 | — | 分析代码另计，原显微图像按申请持有。 [发布归档](https://doi.org/10.6084/m9.figshare.27047617.v1) |
| S10 NFκB：Six Codons | 论文报告 12,203 条单细胞轨迹。已校验文件含 27 个实验编号、11,545 条实测轨迹，每条 255 帧。 | 85,551,133 | — | 难度高。原 Mendeley DOI 返回记录不存在。作者仓库的 `nfkb.mat` 保留实测子集，整套轨迹及重复映射待取得。 [作者文件](https://github.com/Adewunmi91/information_theory/blob/9fe3d81a55b156296576537c3d8698e35580a603/channel_capacity/nfkb.mat) |
| S11 ERK：生长因子脉冲 | 3 份图源 ZIP 含 1,532 个轨迹列，查得 113 对在共同窗口精确重叠，其中 112 对跨图 3 和图 4 | 7,229,951 | — | 4 段公开附片为制作好的展示视频，UCD 存档的原件目录只有论文与勘误 PDF。前缀评测仍需原始通道或按帧计算的 ROI 信号，以及独立采集映射。 [出版附件](https://link.springer.com/article/10.15252/msb.20156458#Sec25) [UCD 存档](https://hdl.handle.net/10197/9781)
| S12 p53：周期驱动 | Zenodo v1.0 软件包 2,916,505 字节，28 个文件已校验；实测轨迹数量待核 | 待核 | — | 已核对软件归档的 7 个笔记本。模拟汇总笔记本生成大量数值输出，实测分析依赖包外 TXT 和条件表。BioStudies 列出两份 PDF 附件。论文说明实测数据可向作者申请。 [软件归档](https://doi.org/10.5281/zenodo.13338246) [论文](https://doi.org/10.1016/j.cels.2024.09.001) [BioStudies 附件](https://www.ebi.ac.uk/biostudies/studies/S-EPMC11894796) |
| S13 胰岛 Ca²⁺：遗传背景 | 8遗传品系、4刺激条件；定量raw_data.zip约123.44MB，原始电影另有大体积文件无需先下载 | 123,435,557 | — | 难度中。Dryad v9。基准主包计 ROI 定量 ZIP。四个原始显微电影 TAR 与电影索引单列。 [官方大小](https://doi.org/10.5061/dryad.j0zpc86jc) |
| S14 视网膜 Ca²⁺：光响应 | 待核；论文说明电子表格逐细胞记录trace、trial、统计量及实验metadata | 11,227,960 | — | 难度高。Mendeley v2 的神经元记录 MAT。 [官方大小](https://data.mendeley.com/datasets/ddsj9pjhf6/2) |
| S15 ERK-KTR：CDK2校正 | 待核；仅确认example datasets与分析代码公开 | 59,153,272 | +100,253,957 | 难度待核。公开 QC 样例。三份源测量 MAT 入主包，五份作者校正结果独立列为可选参照。论文的全量轨迹仍未知。 [已知子集](https://github.com/tiho9814/matlab_KTR_correction/tree/a251a6edf1c2a81a99dff6f61b1c64adcbaed02c) |
| M01 Granados：酵母环境响应 | 10种TF；主应激类型比较有2个生物重复，Sfp1相关实验有6个不同日期重复（不可推广为所有条件6重复）；整体细胞数待文件汇总 | 117,023,876 | — | 难度中。爱丁堡仓储页面内的原始 bitstream sizeBytes，七份数值 JSON。 [官方大小](https://datashare.ed.ac.uk/items/82d65e34-a1a2-4a8d-9bc7-b72d14b80111) |
| M02 Julou：碳源切换与记忆 | 官方归档称36个独立实验；处理数据压缩包111.4MB；条件xlsx 51.7KB | 111,493,706 | — | 难度中。处理后的实验包和条件表。IDR 原图像按另一口径。 [官方大小](https://zenodo.org/records/3894719) |
| M03 Bergen：双TF与生长恢复 | 两套公开逐细胞xlsx；各标明3个replicate；37与43/45时间点；文件约301.4KB和451.6KB；细胞总数未核 | 771,109 | — | 难度低。出版社 API 指向的两份 v2 XLSX。 [官方大小](https://elifesciences.org/articles/82017) |
| M04 Msn2：14种光输入程序 | 12种reporter strains × 14种光程序；3个生物重复；论文每条件约100–600细胞的汇总，不据此推算全研究精确细胞总数 | 9,565,513,867 | — | 难度高。论文主记录的 79 个 MAT。配套协议数据与脚本单列在排除口径，避免把同研究入口相加。 [官方大小](https://data.mendeley.com/datasets/gfjz9zktjw/1) |
| M05 Crz1：光控动态解码 | 未核实完整细胞数/程序数，不填推算值 | 7,039,114,265 | — | 难度高。作者发布的 14 个图源和验证 ZIP。包内含不同模态及衍生分析，保留逐文件容量。 [官方大小](https://data.mendeley.com/datasets/jxjnjmmj83/1) |
| M06 HOG × 葡萄糖：双输入相位 | Zenodo含253.3KB R脚本和1.8MB数据zip；归档说明Data.xxx为全部样本值，Summary.Data.xxx为重复均值/SD；总细胞数/程序数未核 | 1,755,233 | — | 已验收期刊 16 份图源 ZIP。77 张表覆盖 Zenodo 的全部 71 个成员，另有 5 张生长和存活汇总表。逐帧评测仍需带细胞标识的原始追踪表。 [Zenodo 归档](https://zenodo.org/records/10471016) [期刊附件清单](https://api.elifesciences.org/articles/88750) |
| M07 Deep MPC：光控表达 | 4次训练采集和3次验证采集；15,898条训练单细胞时序与13,811条验证单细胞时序；每时点8个特征；datasets.zip 357.6MB，experiments.zip 1.4GB | 357,636,847 | +1,886,751,177 | 难度高。主包按 V2 首批开环预测口径。闭环处理包和复图附件作为额外归档，权重单列。 [官方大小](https://zenodo.org/records/8114649) |
| M08 E. coli：重复暴露与生存 | 官方记录8个浓度条件；总归档32.98MB；两大CSV为8.52MB与24.31MB；未核细胞总数 | 32,971,716 | — | 难度高。Dryad v3 文件清单，含单细胞和独立 bulk 表。 [官方大小](https://doi.org/10.5061/dryad.rr4xgxdbj) |
| M09 HOG：变化输入（实测待核） | 两份模拟 MAT 分别含 54 和 58 组，OSF 软件有六份图像分割样例 MAT。实测轨迹总数待核 | 待核 | — | 配套笔记本生成模拟训练和测试表，原论文补充视频展示模型拟合和预测。仍需与时钟、输入程序和采集批次配对的实测逐细胞轨迹。 [发布内容审计](benchmark-index/m09-release-content-audit.json) · [论文](https://doi.org/10.1016/j.isci.2020.101565) |
| O01 sci-fate：真实时间 RNA | 原论文报告 6,680 个通过质控的细胞；GSE131351 处理数据总包 300.4 MB。A549 样本 GSM3770930 提供全量与新生计数矩阵及两套细胞注释。 | 314,961,920 | — | 难度中。父 GEO 归档含 A549 及技术验证附件。 文件名带 RAW.tar，文件体量口径是 GEO 处理附件。 [官方大小](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE131nnn/GSE131351/suppl/) |
| O02 scNT-seq：神经元激活 | 原论文约 55,000 个细胞指整项研究，不能全部计为神经元时间序列；GSE141851 共 38 个样本条目，处理数据总包约 164.6 MB。 | 172,615,680 | — | 难度高。父 GEO 归档含神经元与 mESC 等子实验。 文件名带 RAW.tar，文件体量口径是 GEO 处理附件。 [官方大小](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE141nnn/GSE141851/suppl/) |
| O03 RAF1：时间分辨 Perturb-seq | 六份标准文库 123,141 个细胞，其中 59,662 个单 guide，25 个目标或对照类别均纳入 A2 | 1,015,881,808 | +112,839,394 | 难度高。主包含标准和富集文库，以及 guide 标签。两个独立重复交替留出，按 6、12、18 小时的实测时钟评测。 [官方大小](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE250nnn/GSE250558/suppl/) |
| O04 sci-Plex glia：诱导与撤除 | 两组时间设计共 12,850 个质控细胞、30 孔：Timecourse 7,004，Pulse 5,846；另有 92 化合物，药物筛选过滤后 265 孔。GEO 处理数据总包约 1.6 GB。 | 1,732,874,240 | — | 难度高。GEO 同一归档含 Timecourse、Pulse 和筛选等子实验。 文件名带 RAW.tar，文件体量口径是 GEO 处理附件。 [官方大小](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE239nnn/GSE239731/suppl/) |
| O05 Live-seq：同细胞配对 RNA | 论文共 588 个 Live-seq 样本，跨 5 次实验，包含单次与连续取样，不能写成 588 条轨迹；另有 554 个传统 scRNA 对照细胞。分化配对示例中 44 个细胞尝试连续取样，8 对通过质控，共 16 个转录组。 | 11,080,955 | — | 难度高。GEO 处理计数表和配对相关元数据。SRA 原测序单列在本统计范围外。 [官方大小](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE141nnn/GSE141064/suppl/) |
| O06 TRAPS-seq：分泌历史 | GSE200690 共 8 个样本条目，为两组实验的 mRNA、HTO、表面蛋白和 cytokine 四类文库；不是 8 个独立生物条件。公开处理包约 85.8 MB，MTX/TSV；本轮未确认可用细胞总数。 | 89,958,400 | — | 难度高。GEO 归档带两组实验的多模态文库。 文件名带 RAW.tar，文件体量口径是 GEO 处理附件。 [官方大小](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE200nnn/GSE200690/suppl/) |
| O07 PerturbSci-Kinetics | GEO：699 条 sgRNA，覆盖 228 个基因及控制；公开处理包约 515.9 MB。GSM6752591_on_target_cell_metadata.csv.gz 约 5.6 MB，另有 nascent、whole、sgRNA 矩阵及条形码。细胞总数未在本轮主源核实。 | 540,948,480 | — | 难度高。GEO 归档带全量、新生 RNA 及 sgRNA 等处理表。 文件名带 RAW.tar，文件体量口径是 GEO 处理附件。 [官方大小](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE218nnn/GSE218566/suppl/) |
| O08 ComboSciPlex：组合药物 | CPA 原论文直接报告 63,378 个细胞、32 个药物/组合条件；GEO 96 样本条目。计数矩阵约 343.4 MB，细胞 metadata 1.1 MB，基因 metadata 420.4 KB。 | 361,604,778 | — | 难度中。三份独立处理附件。 [官方大小](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE206nnn/GSE206741/suppl/) |
| O09 Tahoe-100M | 原作者预印本与数据卡：约 1 亿 transcriptomic profiles、50 个癌细胞系、约 1,100 个 small-molecule perturbations。1,100 不能直接写成 1,100 种不同药物；需区分药物和药物-剂量组合。 | 339,946,739,020 | +88,859,715,303 | 难度很高。锁定作者官方版本。主包计全部矩阵分片及七份通用元数据。预计算 pseudobulk DE 目录单独计，根目录文档和教程可核算整库。 [官方大小](https://huggingface.co/datasets/tahoebio/Tahoe-100M/tree/349e2a55f5538a3e73b32a06c6bdd8e9e87011e8) |
| O10 Parse 10M：供体与细胞因子 | 官方来源：约 1,000 万细胞、12 供体、90 细胞因子、1092 个条件。官方 H5AD 约 41 GB、pseudobulk 约 6 GB、DEG 文件约 3.2 GB。 | 44,367,603,521 | +9,567,277,018 | 难度很高。Parse 官网链接指向的 2026-02-03 S3 发布。主包计全量 H5AD ZIP，pseudobulk 与 DEG 另计。 [官方大小](https://www.parsebiosciences.com/datasets/10-million-human-pbmcs-in-a-single-experiment/) |
| O11 Perturb-CITE-seq：RNA/蛋白 | 原论文约 218,000 个细胞、20 个表面蛋白；248 个目标基因、744 条目标 guide，加控制后约 750 项 guide 扰动。不能将约 750 guide 写成约 750 基因。 | 1,483,642,793 | — | 难度很高。使用 scPerturb v1.3 的 RNA 与蛋白 H5AD 作预算。v1.0 的两份文件哈希相同，合并计数。Broad 公开清单列 16 项，共 7,263,597,140 字节，合计含完整矩阵和分片。公开展示的 218,331 个细胞缺独立采集映射，原注释表的下载与直读均返回 401。 [Broad 清单](https://singlecell.broadinstitute.org/single_cell/api/v1/site/studies/SCP1064) [协调版](https://zenodo.org/records/10044268) |

总量可在仓库根目录执行 `python3 -m biowm storage` 重算。主包字节数来自归档元数据，本轮没有下载数据或运行实验。

## 方法适配

人日为接通首个适用任务并建立可复现配置的工程估算。假设本地源数据包已验收，人员熟悉 Python 和对应模态。工作量含输入格式、官方环境、统一推理接口和协议检查。实际训练、数据清理、完整矩阵复跑和算力排队另计。

| ID | 方法 | 阵容 | 难度 | 工程人日 | 主要适配点 |
| --- | --- | --- | --- | ---: | --- |
| B01 | ARX | 核心 | 低 | 2–4 | 规则时钟、离散滞后及递推。 |
| B02 | 受控线性高斯状态空间模型 | 核心 | 中 | 4–7 | 控制矩阵、缺失观测、前缀 Kalman filter 与协方差。 |
| B03 | 动作条件GRU | 核心 | 低 | 3–5 | 动作、时间间隔、掩码与滚动回归头。 |
| B04 | 动作条件TCN | 核心 | 中 | 4–7 | 因果重采样、感受野、前缀长度对齐。 |
| B05 | 动作条件Transformer | 核心 | 中 | 5–8 | 因果注意力、未来已定动作、长度及算力配额。 |
| B06 | Latent ODE | 核心 | 高 | 7–12 | 动作条件漂移、ODE-RNN前缀及求解器统一。 |
| B07 | Neural CDE | 核心 | 高 | 7–12 | 前缀控制路径、插值与动作条件预测头。 |
| B08 | Latent SDE | 核心 | 很高 | 10–16 | 随机积分、观测过程、前缀后验与采样开销。 |
| B09 | scNODE | 核心 | 中 | 5–8 | 无配对群体；联合扰动条件另做扩展。 |
| B10 | MIOFlow | 核心 | 高 | 7–12 | 训练集表征、时间外推和基因空间解码版本。 |
| B11 | CPA | 核心 | 高 | 7–12 | 组合剂量与协变量；A2 用时间协变量对照。 |
| B12 | GEARS | 核心 | 高 | 7–12 | 仅遗传扰动的匹配终点；基因图、对照和符号映射。 |
| B13 | State | 拓展 | 很高 | 10–16 | 权重和训练暴露审计、资源预算及基因空间映射。 |
| B14 | TxPert 公开图版本 | 拓展 | 很高 | 9–15 | 公开图版本与合法HVG拟合，遗传扰动和跨细胞系。 |
| B15 | scLAMBDA | 拓展 | 高 | 7–12 | 对数表达、基因嵌入版本、多细胞系入口。 |

自研分别为 BioWM-Dynamics、VCell-Loop 和 BioWM-Lab。简单参照覆盖训练均值、持久化和简单趋势，随机选样归入选择策略。消融、超参数、模型尺寸和随机种子沿用原算法编号。任务和方法的完整适用性可用 `python3 -m biowm matrix` 检查。阵容调整在方案指定的冻结里程碑登记。

## 模型权重、训练显存与检查点预算

核查日期为 2026-11-20。模型尚未接入，下面是架构参数和运行预算。动态模型按最多 16 个输入通道、8 个输出通道、128–256 步、每批约 32–64 个窗口估算。组学模型按 2,000–5,000 个训练集选定特征计算，普通组学模型每批约 64–256 个细胞，图模型每批约 16–32 个细胞，scLAMBDA 保留其数百细胞批量的估算范围。GPU 侧假设按批读取稀疏数据，支持的模块用混合精度，求解器或数值敏感部分用 FP32。State 单列官方发布文件。磁盘用十进制 MB、GB，显存用 GiB。

| 方法 | 单次模型参数 | 单份 FP32 权重或官方文件 | 单卡显存预算 | 估算依据 |
| --- | ---: | ---: | ---: | --- |
| B01 ARX | 20–4,000 | ≤0.016 MB | CPU | 线性系数、1–16 阶滞后 |
| B02 线性高斯状态空间模型 | 1,000–20,000 | 0.004–0.08 MB | CPU | 16–64 维状态，含转移、观测及噪声参数 |
| B03 动作条件 GRU | 0.156–0.608 M | 0.62–2.43 MB | 2–6 GiB | 两层，隐藏宽度 128–256。[GRU 参数形状](https://docs.pytorch.org/docs/stable/generated/torch.nn.GRU.html) |
| B04 动作条件 TCN | 0.09–0.56 M | 0.36–2.24 MB | 2–6 GiB | 4–6 个双卷积块，宽度 64–128，卷积核 3。[参考 TCN](https://github.com/locuslab/TCN) |
| B05 动作条件 Transformer | 0.80–4.80 M | 3.2–19.2 MB | 3–10 GiB | 按单堆栈估算。4–6 层，宽度 128–256，前馈宽度 4 倍 |
| B06 Latent ODE | 0.04–0.40 M | 0.16–1.60 MB | 2–8 GiB | 16–64 维潜状态，加前缀编码器和受控漂移 |
| B07 Neural CDE | 0.04–0.70 M | 0.16–2.80 MB | 3–10 GiB | 16–64 维潜状态，向量场输出取决于状态宽度与控制通道数 |
| B08 Latent SDE | 0.08–0.90 M | 0.32–3.60 MB | 4–12 GiB | 含漂移、扩散和前缀后验，显存随求解步数和同时采样条数增加 |
| B09 scNODE | 0.20–1.30 M | 0.80–5.20 MB | 4–12 GiB | 以作者 50 维潜空间为参照，估计不同表达维数下的 VAE 和漂移网络。[论文](https://academic.oup.com/bioinformatics/article/40/Supplement_2/ii146/7749071) |
| B10 MIOFlow | 0.03–1.20 M | 0.12–4.80 MB | 4–12 GiB | GAGA/潜空间 ODE，范围含低维 PCA 路径和较宽的表达解码。[作者实现](https://github.com/KrishnaswamyLab/MIOFlow) |
| B11 CPA | 1.50–5.50 M | 6–22 MB | 4–16 GiB | 256 维量级的编码、解码和扰动表示，含剂量或协变量分支。[作者实现](https://github.com/theislab/CPA/blob/main/cpa/_model.py) |
| B12 GEARS | 0.65–3.60 M | 2.6–14.4 MB | 8–24 GiB | 以 64–128 隐藏宽度估算表达基因与扰动字典、每基因解码器。[作者模型](https://github.com/snap-stanford/GEARS/blob/master/gears/model.py) |
| B13 State | ST 依发布配置，SE-600M 文件含 715,062,442 个 FP32 参数 | ST 约 0.48–1.12 GB／个，SE-600M 权重 2.860 GB | ST 推理约 8–16 GiB，冻结 SE 后分阶段运行约 16–32 GiB，全量微调预留 48–80 GiB 档 | 公开 ST 文件为序列化 checkpoint。使用与发布配置匹配的输入和权重。[SE 元数据](https://huggingface.co/api/models/arcinstitute/SE-600M) · [ST-Parse](https://huggingface.co/arcinstitute/ST-HVG-Parse/tree/main/zeroshot/split_0/checkpoints) · [ST-Tahoe](https://huggingface.co/arcinstitute/ST-SE-Tahoe/tree/main/zeroshot/state_generalization_zeroshot_X_state/checkpoints) |
| B14 TxPert 公开图版 | 约 5–15 M | 20–60 MB／训练权重，作者多配置 checkpoint ZIP 为 291.709 MB | 8–24 GiB | 按 5,000 表达特征、512 解码宽度和公开 GAT/Exphormer 配置估算。图与数据缓存另计。[作者配置](https://github.com/valence-labs/TxPert/tree/main/configs) · [Zenodo 文件清单](https://zenodo.org/api/records/15420279) |
| B15 scLAMBDA | 约 4–9 M | 16–36 MB | 4–12 GiB | 2,000–5,000 表达特征、30 潜维、512 隐藏宽度，冻结预计算基因嵌入。嵌入表另计。[模型代码](https://github.com/gefeiwang/scLAMBDA/blob/main/sclambda/networks.py) |

训练显存为单机预算区间。ARX 和线性状态空间可在 CPU 跑。GEARS 和 TxPert 的图张量、连续时序模型的求解和采样、State 的注意力和批量会改变峰值。按单方法顺序运行，24 GiB 是核心组小批量配置的规划档。State 的全量微调单独排算力，开放预训练的 ST/SE 需按同一发布配置比对，复用一次权重文件即可。若选用 SE-600M，作者还列有 410,886,729 字节的蛋白嵌入文件。三条自研线的网络尺寸未冻结，暂无法估算其参数或权重。 [State 文件清单](https://huggingface.co/arcinstitute/SE-600M/tree/main)

### 磁盘预算如何随实验数变化

FP32 推理权重按每参数 4 B，BF16/FP16 权重按 2 B。常规 FP32 Adam 可恢复 checkpoint 按模型参数和两份优化器状态约 12 B/参数。每个 run 保留一份 best 权重和一份 last 可恢复 checkpoint，按约 16 B/参数。训练中另有梯度、激活和工作缓冲，原生 AMP 仍可保留 FP32 权重及优化器状态。日志、图数据、训练缓存和预测表独立计。 [Adam 状态](https://docs.pytorch.org/tutorials/recipes/zero_redundancy_optimizer.html) · [AMP 保存与恢复](https://docs.pytorch.org/tutorials/recipes/recipes/amp_recipe.html)

| 统计范围 | 模型文件与 checkpoint 占用 |
| --- | ---: |
| 12 个核心各留一份 FP32 权重 | **约 14–78 MB** |
| 15 个外部方法各留一套运行文件，含一个 ST 发布 checkpoint、TxPert 公开 checkpoint ZIP | **约 0.8–1.6 GB** |
| 上一行另留 SE-600M 权重及随附蛋白嵌入 | **约 4.1–4.8 GB** |
| 当前规划兼容矩阵，使用 O09/O10 以外来源，12 个核心按方法×来源训练，3 个种子 | **约 2.1–12.5 GB** |
| 同一批来源的核心方法各按方法×来源×任务单独训练，3 个种子 | **约 5.4–32.2 GB** |
| 首批 8 项，核心按方法×来源训练，3 个种子 | **约 0.5–3.1 GB** |

按方法×来源计的估算有 206 个拟兼容组合，每个组合使用一个划分。按任务拆开时有 554 个拟兼容组合，首批按方法×来源计 59 个。三种训练口径都按 `3 × Σ(组合数 × 参数量 × 16 B)` 计算，部分候选尚待数据验收。多划分、调参保留及任务 C 的每轮快照会增加 checkpoint 占用。State 若单独微调多个分支，各次保存的 checkpoint 也需纳入。

O09/O10 之外的 **36.13 GB** 公开数据主包与核心的按方法×来源 checkpoint 合计约 **38–49 GB**。预测和缓存可额外成为大头。例如一个 10 万细胞 × 5,000 基因的 FP32 稠密矩阵本身就是 2 GB，另落盘一份真值就再加 2 GB。这里估算的是存储和单次训练资源，未下载模型权重或启动实验。
