> **Excel 版结果说明**。正式结果以根目录 README 的来源规则为准。下文保留原实验协议及旧包的复现入口。

# P90样本外复评

S0–S8每配置2实例×3种子，14方法，共756次已存搜索。不重新优化。
种群250，搜索预算5,000（实际终止4,999或5,000），S0–S8、网络、CV搜索种子993001/993002/993003，S9–S11实际为264000001/264000002/264000003；CCP α=.9。
运行 `python3 -B 02_reeval_alpha09/make_tables.py --out /tmp/02_reeval_alpha09_tables_new` 可从逐运行CSV生成表格，不会启动搜索/训练/复评。
`results/raw/`是原文件复制；`results/generated/`是make_tables生成；`code/protocol.json`记录来源和统计参数。
本机缺失的记录必须先通过根目录complete_on_41.py补齐；脚本遇到缺失会停止，不以截图或旧口径替代。
核心代码调用根目录common，模型在common/models。01/04 code/run.py默认显示帮助，显式--mode才会执行；使用--check只做导入检查。

未打包的逐场景原始数据、采集/训练文件原目录：`/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_standard_nsga2_alpha09_v1`。
P90原复评包：`/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_final_front_oos_hv_full_v1_20261126T133631290126Z`。
CV公共随机数场景：`/home/lunet/cokt2/uncertainty-learning-components/expanda/transformer_ppo_runs/diagnostics/ccp_cv_s0_p80_stage1_v1/instances/`。
按需在41通过VS Code下载原目录，或使用有权限的scp/rsync；这些路径是来源，不应在本机假设已经存在。
结果表不报告W/T/L；均值与区间不由更换平局容差改变。
