# 源码模块

| 文件 | 职责 |
|---|---|
| checks.py | CSV 读取、模式识别、基线与规则/统计检查 |
| agent.py | 五步控制器、证据状态、HTML/Markdown 与独立自检及报告重建 |
| plotting.py | 数据质检图与评测图 |
| make_benchmark.py | 可复现校准/留出分离、注入基准 |
| evaluate.py | 匹配标签、精确率/召回率/F1/误报率、结果输出 |
| real_cases.py | 实际 A4/A5 文件扫描 |
| prepare_heart.py | UCI 无表头数据转 CSV |
| test_agent.py | 6 项独立回归测试 |

运行方式见上一级 README.md。所有临时样本与逐条实际数据证据默认写入 .work/，原始输入只读，禁止将 .work/ 提交至课程仓库。
