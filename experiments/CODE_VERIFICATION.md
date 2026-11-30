# 第一步核对：通过

1. 完整搜索：common/search.py:64–74，预算5,000，允许原停止规则4,999/5,000；只读最终final_feasible_nondominated.json。common/search.py:78–81删除对外运行记录中的检查点HV字段。
2. 完整决策：common/reevaluate.py:23–35读取最终决策与成员归属；common/reporting.py:83–97为每次搜索固定同一成员ID，在三组场景取值计算HV。
3. 独立场景：common/reevaluate.py:46–60，按实例包seeds生成，所有decisions共用该组；CHECKS.json核对全部39包：优化seed不在三组fresh种子中，三组种子彼此不同、非嵌套。
4. P80：common/search.py:21、66，common/release_common.py:7，common/REPRODUCE.json:2–18。common/reevaluate.py:62取第80/800/4000小值。
5. 共同边界与HV：common/reporting.py:76–81合并同bounds_unit所有组所有场景；47–56归一化、参考点1.1、除以1.331。主实验bounds_unit为实例；网络为S0/S7/S10，跨大小网络和三方法。
6. 网络公共随机数：common/reevaluate.py:39–54，以大网络为主生成，小网络投影共有弧/口岸；57核对已存场景摘要。results/raw/SCENARIO_PAIR_CHECKS.csv为此前逐数组核对结果。

