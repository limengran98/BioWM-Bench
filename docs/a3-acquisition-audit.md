# O05 与 O06 的 A3 配对及采集来源核验

## O05 Live-seq

论文图 4 报告 8 对 ASPC 和 4 对 RAW。论文用单独的追踪条码测序确认 ASPC 配对。公开计数表中，9 对顺序明确的 ASPC 候选只有 4 对在两次采样中均检出 EGFP，另外 5 对仅一次检出。18 个 ASPC 样本的公开采集日期字段均为空。公开测序目录的 1,012 个运行均登记为转录组 RNA-Seq。B03、B05 和 B07 的正式划分仍需最终条码配对及独立采集映射。[原论文图 4 与方法](https://pmc.ncbi.nlm.nih.gov/articles/PMC9402441/) · [GEO 发布](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE141064) · [核验收据](benchmark-index/o05-figure4-pair-provenance.json)

论文图 4e 的 16 个轴标签将 8 个 ASPC 配对写作 `Cell1` 至 `Cell8` 的采样前后记录。出版社登记的 5 份补充工作簿均已下载并核对，内容为基因层面的结果，表 3 和表 4 的基因编号完全重合，共 364 个。图中编号、GEO 样本编号与独立采集组的对应关系仍待取得。[出版版论文，第 5 页](https://infoscience.epfl.ch/server/api/core/bitstreams/9bacdc6e-abaa-4a46-b311-b2dd6f8e6c35/content#page=5) · [补充文件目录](https://www.ebi.ac.uk/biostudies/studies/S-EPMC9402441) · [文件与哈希核验](benchmark-index/o05-figure4-pair-provenance.json)

## O06 TRAPS-seq

EndTimePoint 和 Tracing 中，能对齐 RNA、HTO、表面蛋白和细胞因子四类文库的条码分别有 4,875 和 3,223 个。两套实验共享 7 个去除 10x 后缀的条码字符串，这 7 个字符串对应的原始 RNA 计数向量逐一存在差异，两套矩阵的 36,601 行基因轴顺序一致。跨设计的合并需要将实验设计和条码共同作为连接键。

O06 的四个 Tracing RNA 运行来自同一个 GEO 文库、SRA 测序实验和 BioSample。每个运行只抽取其公开第一读取文件起始 2 MiB，四个前缀共有 2,705 个已发布细胞，其中 2,459 个也有两个采样窗口的标签。两个独立复算确认了相同的文件片段与匹配数量。按 RNA 测序运行划分会将同一个细胞送入不同的留出组。正式 A3 仍需逐细胞对应到物理阵列或供体。[ENA 测序实验](https://www.ebi.ac.uk/ena/browser/view/SRX14835578) · [前缀与跨平台元数据核验](benchmark-index/o06-tracing-run-prefix-audit.json)

追踪代码在两版作者归档中都读取 `PhenoSeqFiltered.rds`，两版归档均只提供分析代码。公开追踪文库和条件标签可支持同一设计内的多模态连接。B03、B05 和 B07 的正式划分仍需细胞到独立采集组的映射。[GEO 发布](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE200690) · [作者代码归档](https://doi.org/10.5281/zenodo.7759288) · [核验收据](benchmark-index/o06-cross-design-barcode-audit.json)
