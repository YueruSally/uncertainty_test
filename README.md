# 2026 年 11 月 30 日实验结果 · Excel 版

S0–S8 的 P80 和 P90 主表使用用户提供的 `0.8.xlsx` 和 `0.9.xlsx`。每个工作簿的上半表以基础 NSGA-II 为参照，下半表以改进版 NSGA-II 为参照。两张原图和两份 Excel 位于 `source_excel/`。

## 正式结果位置

| 实验 | 目录 | 文件或取数规则 |
|---|---|---|
| P80 S0–S8 | `01_main_alpha08/results/generated/` | `S0_S8_vs_standard.csv`、`S0_S8_vs_adapted.csv`，来自 0.8.xlsx |
| P90 S0–S8 | `02_reeval_alpha09/results/generated/` | `S0_S8_vs_standard.csv`、`S0_S8_vs_adapted.csv`，来自 0.9.xlsx |
| P80 S9–S11 | `01_main_alpha08/results/generated/` | `S9_S11_vs_standard.csv`、`S9_S11_vs_adapted.csv`，沿用原包 |
| 消融 | `03_ablation/results/generated/` | `ABLATION_alpha08.csv`、`ABLATION_alpha09.csv`，分别取对应工作簿 S0–S8 下半表中的四个方法 |
| 网络扩展 | `04_network_expansion/results/generated/` | 沿用原包 |
| CV 敏感性 | `05_cv_sensitivity/results/generated/` | 沿用原包 |

## 新增、替换和归档

1. 将两份 Excel 和两张原图添加到 `source_excel/`。四张 S0–S8 CSV 用 Excel 的第 4–17 行及第 22–35 行替换。P80 下半表的 Excel 百分数转换为百分比点数值，例如 0.0337 对应 CSV 中的 3.37（即 3.37%）。P80 的胜／平／负沿用 Excel 原列，P90 原表无此列。
2. 将原来四张 S0–S8 汇总表、两张消融表和其历史核对记录移到 `archive/original_release/` 下原相对路径。新表沿用原文件名，便于查找及替换。
3. 将原 P80 `NUMERIC_SUMMARY.csv` 完整归档，正式目录中的同名表只保留 S9–S11（Table6）。原 P90 的 `NUMERIC_SUMMARY.csv` 整份归档。
4. 所有 `results/raw/` 原始记录保留在原目录。旧版审计、原 README、包清单以及历史版本的状态文件随旧表归档。代码、配置、模型与原搜索记录仍供复现原实验。文件级清单见 `CHANGES.csv`。

如果已有旧包的解压目录，直接使用本新版解压目录即可。若要手动更新旧目录，先按 `CHANGES.csv` 中的“归档”行备份原文件，再复制对应新增或替换文件。P90 的旧数值汇总需要从正式目录移出，P80 的数值汇总要用新版同名文件替换。原 ZIP 无需改动。

## 待核对口径

- `EXCEL_CROSS_TABLE_CHECK.csv` 列出两张参照表之间同一方法的平均 HV 或搜索时间不一致的字段，并标示 Excel 单元格。转录保留各原表的数值。例如，P90 的 C Transformer 在上半表为 0.616080，在下半表为 **0.632780**。
- 0.8.xlsx 另含 S9–S11 附表，其部分区间与原包不同。本版按已确定的范围，仅以 Excel 替换 S0–S8，S9–S11 的正式表沿用原包。
- 四张 Excel 口径主表和两张消融表是直接转录与提取。原 `make_tables.py` 从逐运行数据重生成时会输出原实验口径。复现原统计时请使用独立输出目录。
- 置信水平 0.5 / 0.8 / 1 的网格结果未收入本版。原实验的版本说明见 `archive/original_release/README.md`。
