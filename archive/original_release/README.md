# 五组已完成实验的代码与表格

这是只复制整理的发布目录。原代码、模型、结果未修改；本次没有搜索、训练或方案复评。
主实验默认 CCP (0.8,0.8,0.8)。100/1,000/5,000 是独立复评场景数，均用于同一次搜索完成后的最终可行非支配解集；不是搜索检查点。
搜索预算上限为5,000，保留原终止规则，实际为4,999或5,000；完整决策保留路径及份额。

|目录|内容|本包数据状态|
|---|---|---|
|01_main_alpha08|P80 主实验 S0–S8/S9–S11|完整逐运行数据及四张重生成表|
|02_reeval_alpha09|P90 最终解独立复评|已从41导入逐运行数据并生成结果表|
|03_ablation|随机替换、全零阈值|P80、P90均已生成并核对与主表一致|
|04_network_expansion|S0/S7/S10，大小网络，三种方法|共同边界逐运行数据及重生成表|
|05_cv_sensitivity|S0，基准及8种单分量CV扰动|已从41导入逐运行数据并生成结果表|

置信水平网格（0.5/0.8/1）实验尚在进行，本包不包含该实验结果或运行入口。
`PACKAGE_STATUS.json` 是数据完整性的最终依据；`complete_on_41.py` 在新目录补齐缺失记录并生成最终ZIP，不触发实验。

## 安装和生成表格

使用Python 3.10。仅生成表格需要 `python3 -m pip install numpy==1.23.5`；完整搜索/复评依赖见requirements.txt（原41环境版本，安装需匹配操作系统）。

```bash
python3 -B 01_main_alpha08/make_tables.py --out /tmp/main_tables_new
python3 -B 02_reeval_alpha09/make_tables.py --out /tmp/p90_tables_new
python3 -B 04_network_expansion/make_tables.py --out /tmp/network_tables_new
python3 -B 05_cv_sensitivity/make_tables.py --out /tmp/cv_tables_new
```

输出路径必须不存在，不覆盖原表。默认输出各实验 `results/generated/`。
消融表从01/02重新生成的表逐行提取，自动核对完全一致，不使用截图值。
`common/table_engine.py`为共享统计程序；`common/expanda/`为运行必需的冻结底层模块，内部目录名称含b5000/q90不代表发布结果使用旧检查点。
每个实验的`code/run.py`调用common，不重复复制核心代码。仅01/04显式`--mode search`会进行新搜索，本次未执行。
01/04的`code/inputs.zip`是无损归档的实例、最终决策、归属关系及逐解P80值，保留原字节；不包含逐场景三目标数组。首次明确调用复现入口时解压到common/inputs。

## 统计口径

P80为第ceil(0.8n)小，即80/800/4000；P90复评仍取90/900/4500，不混用置信水平。
主实验按实例，合并所有方法、种子和三组复评值确定固定边界；网络实验按配置合并大小网络、三种方法、两实例和三种子及三组复评值定界。
共同参考点(1.1,1.1,1.1)，HV除以1.331；同一方法平均HV和搜索时间不随参照方法变化。
配对提升=100*(HV_method-HV_reference)/HV_reference；先平均种子，再平均实例，配置等权。
95%区间采用50,000次层级bootstrap：配置固定，配置内重抽实例，实例内重抽配对种子；沿用源报告的固定随机种子。
时间为保存的完整搜索时间（秒，样本标准差ddof=1），不含复评或本次整理。本包表格不报告胜/平/负。
CV结果只有5,000场景复评；其目标值和准时率为每次运行先平均全部最终方案，再对种子和实例平均，不能称为折中方案结果。

## 可核查性与限制

`CODE_VERIFICATION.md`列出新评估协议的代码位置；`CHECKS.json`记录39个数据包种子检查。
`AUDIT_DIFFERENCES.csv`逐项列出截图与重生成结果的不同；`AUDIT_REPORT.md`区分错位、人工填写差异和边界口径变化。
原始来源路径、哈希见`COPY_SOURCES.json`、`MANIFEST.csv`和各实验protocol.json；代码源版本见PROVENANCE.json。
本包复用冻结模型和紧凑输入可重放P80主实验/网络搜索及复评。它不是无外部训练数据的全训练仓库：原监督状态、训练轨迹和P90/CV逐场景数组按大小要求未打包；不承诺离线从零重训所有模型。
未打包原始目录列在各实验README；使用41原数据或下载对应目录后才能从头复现相关采集/训练。
全部文件清单及大小见FILE_LIST.txt、FOLDER_SIZES.csv。SHA-256清单不包含自身，ZIP校验另存 `.zip.sha256`。


## 41 补齐完成

本包已从41导入完成的α=0.9和CV原始逐运行记录。五组结果已全部重新生成；完整性状态见PACKAGE_STATUS.json。没有执行搜索、训练或方案复评。
