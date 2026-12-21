# Tahoe Task B 已见条件候选评测

CCI H100 完成一个逐板留出折的首跑和独立复跑。两个进程的运行锁、冻结输入引用及分组分数逐字节相同。独立从源分片重建的矩阵和运行清单也逐字节一致。[机器可读结果](benchmark-index/tahoe-b-reference.json) · [全量分板收据](benchmark-index/tahoe-frozen-plate-membership.json)

## 样本与评分

在 14 个冻结查询板中，预先按元数据统计可匹配的精确剂量和细胞系，要求每组的拟合、支持、查询各来自不同板。七个板的最佳支持板有 48 个可配组，另外七个有 96 个。候选按覆盖度选择查询与支持板，平局按确定性哈希排序。在 `plate3` 查询和 `plate13` 支持的组合上，从两个已见条件各抽八个条件与细胞系组，共核对 2,496 个唯一细胞。每个处理组抽 32 个细胞，每个支持或查询的 DMSO 样本抽 16 个细胞。基因面板只用拟合细胞确定，保留检出率最高的 128 个基因。表达值按每个细胞全基因计数做万分比归一化后取 `log1p`。

查询板的同细胞系 DMSO 是两个预算均可用的参照输入。预算 1 从独立支持板揭示每组一次已测处理样本，以支持测量和相应参照的均值残差更新预测。使用经验能量距离，各组等权，数字越低越好。

| 参照 | 预算 0 | 预算 1 | 预算 AUC |
| --- | ---: | ---: | ---: |
| 同条件训练均值 | 9.073023 | 9.118336 | 9.095680 |
| 同细胞系 DMSO | 1.822088 | 2.403365 | 2.112726 |

在这一个查询板与两种已见条件上，DMSO 参照的误差更低。在两项参照上，加上来自支持板的均值残差后，查询误差均上升。当前证据属于候选评测，覆盖范围限于本折的 16 组。

## 14 折扩展

同一规则已扩展至全部 14 块冻结查询板。每板独立确定支持板及每组的拟合板，再按哈希抽取 16 组，共 224 个查询组、7,168 个唯一查询处理细胞。七折涵盖一个精确剂量条件，七折涵盖两个。原来的 `plate3` 逐字节复用，其余 13 折均在 CCI H100 新跑并独立复跑。折间可共享拟合或支持数据。[14 折核验与逐折分数](benchmark-index/tahoe-b-plate-folds.json)

| 参照 | 板等权预算 0 | 板等权预算 1 | 板等权预算 AUC | 支持更新后误差下降的板 |
| --- | ---: | ---: | ---: | ---: |
| 同条件训练均值 | 8.427823 | 8.718931 | 8.573377 | 4/14 |
| 同细胞系 DMSO | 1.258583 | 1.987164 | 1.622874 | 0/14 |

同细胞系 DMSO 的预算 AUC 在这 14 折均更低，应用本次均值残差更新后，14 折的 DMSO 查询误差均上升。这个比较限定于入选的已见剂量条件、两种参照和该更新规则。

## 全部可配组的扩展

在相同的 14 个查询板和支持板上，按已冻结的拟合、支持、查询分配规则纳入全部 1,008 个可配条件与细胞系组。其中七板各 48 组，七板各 96 组。扩展保留原 224 个查询组和每板由原拟合样本确定的 128 个基因。从发布分片重建输入时校对共有样本及矩阵。参照复跑验收还逐项核对共有组在两个反馈预算的分数。CPA 的独立验证在各查询折有 48 个可配组。14 个留出查询板的两个参照均通过 H100 独立复跑，原 224 组在两个预算下的逐组分数完全复现。 [冻结计划](benchmark-index/tahoe-b-all-eligible-plan.json) · [扩展参照验收](benchmark-index/tahoe-b-all-eligible-reference.json)

| 参照 | 预算 0 | 预算 1 | 预算 AUC | 配对差的板间样本标准差 | 支持更新后误差下降的板 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 同条件训练均值 | 8.585587 | 8.884063 | 8.734825 | 0.583419 | 4/14 |
| 同细胞系 DMSO | 1.272080 | 1.988913 | 1.630497 | 0.187256 | 0/14 |

DMSO 参照的 AUC 在 14 板均低于同条件训练均值。加入支持板残差后，它的查询误差在 14 板均上升，板等权误差增加 0.716833。

State 和 CPA 均完成了这 14 板 1,008 组的 CCI H100 首跑与独立复跑。两个方法的逐板权重张量和评分分别复现。下表按查询板等权，误差差值为模型减同板 DMSO 的预算 AUC。折间标准差以 14 个板配对差计算，各折的拟合或支持数据可以重叠。 [State 核验](benchmark-index/tahoe-b-all-eligible-state.json) · [CPA 核验](benchmark-index/tahoe-b-all-eligible-cpa.json) · [板级配对数据](benchmark-index/tahoe-b-all-eligible-comparison.json)

| 方法 | 预算 0 | 预算 1 | 预算 AUC ↓ | 相对 DMSO 的配对均差 ± 样本标准差 | 胜过 DMSO | 胜过训练均值 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| State | 2.415351 | 2.611475 | 2.513413 | 0.882916 ± 0.311457 | 0/14 | 14/14 |
| CPA | 8.117976 | 6.963231 | 7.540603 | 5.910107 ± 0.405943 | 0/14 | 14/14 |

CPA 加入支持后在 14/14 板改善，板均误差下降 1.154745，配对差样本标准差 0.455398。State 在 6/14 板改善，板均误差上升 0.196124，配对差样本标准差 0.494537。

只比较两套协议共有的原 224 个查询组时，CPA 的板均 AUC 从原协议的 14.815163 降到扩展协议的 7.458054，改善 14/14 板。State 从 2.493757 升到 2.522702，改善 5/14 板。共有组的查询细胞和表达矩阵相同。扩展协议纳入了更多拟合组，CPA 的独立验证也由每折 8 或 16 组增至 48 组。原 224 组和扩展 1,008 组各自保留验收记录，沿用同一来源 × 任务 × 方法计数。 [扩展正式验收](benchmark-index/tahoe-b-all-eligible-acceptance.json) · [逐任务索引](benchmark-index/data-task-method.csv)

```bash
bash scripts/run_tahoe_b_plate_folds.sh --all-eligible-groups
bash scripts/run_tahoe_state.sh B-all-eligible
bash scripts/run_h100_perturbation.sh B11 O09 B-all-eligible
../miniconda3/envs/ops-reporter/bin/python -B -m scripts.publish_o09_b \
  --payload "$PWD/persistent/biowm-share/payload" --all-eligible
```

## 复现 14 折

在 CCI 的 H100 环境中运行脚本。阶段完成后保留独立评分和核对收据，同一命令可复核已完成的结果或接续缺失的阶段。

```bash
bash scripts/run_tahoe_b_plate_folds.sh
```

## 复现单折候选

从项目根目录生成候选输入，再在可见 H100 的 CCI 上执行两次评分和比较。输入目录已有冻结产物时可直接从评分命令开始。

```bash
payload="$PWD/persistent/biowm-share/payload"
run="$payload/pilot-runs/O09/b-known-condition-plate-v1"
../miniconda3/envs/ops-image/bin/python -B scripts/prepare_tahoe_b_pilot.py \
  --payload "$payload" --output "$run/inputs"
for phase in primary replay; do
  ../miniconda3/envs/ops-reporter/bin/python -B -m biowm.o09_b_reference \
    --inputs "$run/inputs" --output "$run/$phase"
done
../miniconda3/envs/ops-reporter/bin/python -B -m biowm.o09_b_reference --verify-root "$run"
```
