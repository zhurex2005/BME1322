# 数据说明

项目使用公开课程数据和个人作业生成的实验日志；不将原始数据或注入后的 CSV 提交至 project/。评测样本和参考统计由脚本在 .work/ 中重建。

## 1. Heart Disease（Cleveland 子集）

- 引用：Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). *Heart Disease* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X
- 官方地址：https://archive.ics.uci.edu/dataset/45/heart+disease
- 许可：CC BY 4.0（UCI 数据集页面）。
- 本次使用个人 Assignment 4 的本地 `assignment4-data/heart_cleveland.csv`，303 行、14 列（13 特征与目标列 num）；实际核查 ca 有 4 个缺失、thal 有 2 个缺失。
- 字段含义与离散编码来自 UCI 数据说明；trestbps 原单位 mmHg，chol 原单位 mg/dL。规则仅作数据一致性检查，不作为临床正常值判断。
- 复现：下载官方数据集后解压，找到 Cleveland 的 `processed.cleveland.data`，用 `python -X utf8 src/prepare_heart.py --input <路径>/processed.cleveland.data --out .work/heart_cleveland.csv` 转为有表头 CSV；或直接使用课程 Assignment 4 同格式数据集。将转换文件通过 --heart 传入评测命令。原始行顺序需一致以精确复现固定种子结果。

## 2. Assignment 5 训练日志

- 源：朱乐天本人课程 Assignment 5 运行产物（本地 `assignment5/runs/*/log.csv`）。
- 本次读取 22 个文件，每个 40 行，共 880 行；字段 epoch、train_loss、val_acc、val_macro_f1、lr、seconds。
- 获取：若已有 Assignment 5 产物，使用上述路径；其 main.py 提供 `python main.py --stage train` 运行入口，按该作业的数据与环境重跑才可重建日志（需要训练时间）。本项目不重训模型，不要求日志才能复现主评测。
- 许可：个人课程作业产物，仅用于本课程项目。本项目不提交原始日志。
- 用途：验证对真实日志字段的适配及绘图功能；无逐格人工标签，不能据此宣称真实数据检测准确率。

## 3. 可复现注入基准

`src/make_benchmark.py` 对源数据的 297 条完整记录按随机种子 1322 分为 178 条校准、119 条留出；校准数据仅用于参考分布。留出池生成 20 份每份 30 行的 CSV，同一文件内无放回抽样，文件间可能共享记录。

- 10 份未注入文件，用作正常文件误报率估计。
- 10 份注入文件，每份 4 个缺失、3 个异常（非法类别、显著数值错误、10% 的细微偏移各 1 个）、3 个单位混用（mmHg 转 kPa 或 mg/dL 转 mmol/L）；注入坐标互不重复，共 100 处。
- 生成 .work/benchmark/reference.json、files/、ground_truth.json。检测器只读取 CSV 和 reference.json，不读取 ground_truth.json；评测器在检测完成后与标签匹配。
- 注入数据是合成错误，并非患者真实错误标注。单次测试和特定字段范围不足以代表所有现实错误。
