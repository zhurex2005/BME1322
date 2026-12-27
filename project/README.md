# 实验数据质检与整理助手（Data Quality Agent）

BME1322 人工智能（2026 秋）课程最终项目  
成员：朱乐天（2023531081，单人组，已获教师同意）

本项目帮助学生与助教检查实验 CSV 和训练日志：识别缺失值、缺失字段、异常编码或离群值、疑似单位错误；生成可追溯的 Markdown/HTML 质检报告与图表。原始输入不修改；单位与离群值仅作质检提示，不是医学诊断。

![系统架构](figures/architecture.svg)

## 1. 环境

- 本次运行：Windows，Python 3.11.4，pandas 2.3.3，NumPy 2.4.1，Matplotlib 3.10.8。
- 建议 Python 3.10+，CPU 即可；不需 GPU、在线 LLM 或 API 密钥。
- 自项目目录 `project/` 运行：

```powershell
python -m pip install -r requirements.txt
```

## 2. 数据

详见 [data.md](data.md)。本机沿用同级课程目录的 `assignment4-data/heart_cleveland.csv` 与 `assignment5/runs/*/log.csv`，默认脚本会向上查找；也可使用参数显式指定路径。原始数据与生成的评测样本不提交。

如另行在 UCI 下载了无表头的 `processed.cleveland.data`：

```powershell
python -X utf8 src/prepare_heart.py --input <文件路径>/processed.cleveland.data --out .work/heart_cleveland.csv
```

## 3. 复现实验

在 `project/` 下执行：

```powershell
python -X utf8 src/test_agent.py
python -X utf8 src/evaluate.py --seed 1322
python -X utf8 src/real_cases.py
```

换电脑或文件不在默认位置时：

```powershell
python -X utf8 src/evaluate.py --heart "D:/数据/heart_cleveland.csv" --seed 1322
python -X utf8 src/real_cases.py --heart "D:/数据/heart_cleveland.csv" --logs "D:/assignment5/runs"
```

若使用 prepare_heart.py 转换后的数据，将 --heart 指向 .work/heart_cleveland.csv。若无法获得原 Assignment 5 训练日志，主评测仍可复现；日志案例仅作补充功能验证。

也可运行 `run_all.ps1`（PowerShell，按需传入 -Heart 和 -Logs）。

- 固定随机种子：1322。
- 校准/留出记录按 60%/40% 分离，测试文件从留出池内抽样；每个文件内部不重复抽样，不同文件可能共用记录。
- 20 份文件、100 个已知注入问题，10 份未注入文件。
- 测试和主评测本机约数秒，实际案例扫描因绘图约十几秒至几十秒；耗时因环境不同。
- 预期结果：基线 TP/FP/FN = 40/0/60，F1≈0.5714；智能体 = 88/0/12，F1≈0.9362，正常文件误报率 0/10。

## 4. 单文件交互演示

主评测已生成基准数据后：

```powershell
python -X utf8 src/agent.py --input .work/benchmark/files/dirty_00.csv --out .work/demo --step
```

每个阶段按 Enter 继续，操作的是实时程序而非预录结果。最终在 Windows 打开 HTML 报告：

```powershell
Start-Process .work/demo/report.html
```

也可去掉 --step 一次运行全部阶段。默认读取 .work/benchmark/reference.json；若该文件不存在，Heart 模式仍可检测缺失和编码错误，但不会执行依赖独立参考分布的异常/单位判断。--schema 可显式指定 heart、log、generic；generic 仅检查缺失值。

实验日志案例（本机相对路径）：

```powershell
python -X utf8 src/agent.py --input ../../assignment5/runs/cnn_s0/log.csv --out .work/log_demo
```

## 5. 输出与目录

```text
project/
├── README.md
├── proposal.md
├── report.md
├── data.md
├── ai-usage.md
├── video-script.md
├── requirements.txt
├── run_all.ps1
├── src/                # 全部源码、回归测试、数据转换
├── figures/            # 报告相对路径引用
├── results/
│   ├── results.csv     # 主结果
│   ├── per_type.csv     # 分类型结果
│   ├── per_file.csv     # 分文件结果
│   ├── evaluation_cases.csv # 漏检和误报坐标
│   ├── audit_runs.csv   # 自检次数
│   ├── real_cases.csv   # 真实数据扫描汇总
│   ├── test-results.txt # 回归测试日志
│   ├── summary.json
│   └── figures/
└── .work/              # 本地临时生成、不提交，包含数据、完整报告
```

正式提交还需添加 `video.mp4`（1920×1080，不超过 3 分钟，屏幕录制和本人讲解，真实运行不少于 30 秒）。视频分镜见 [video-script.md](video-script.md)。

`.work/demo/` 内生成 step1_schema.json、step2_findings.json、draft.md、selfcheck.json、trace.json、report.md、report.html、quality.png、data_overview.png，可核查反馈修正过程。正式提交仅保留源代码、聚合结果及报告所需证据，避免提交原始 CSV。

## 6. 已知边界

这是面向已知字段模式的规则/统计智能体，不是通用数据清洗或医疗决策模型；不会自动修复源数据，缺少标签的真实文件只能报告检测到的疑似问题。相较仅查缺失的基线，优势的一部分来自更完整的检测规则，而非单独归因给智能体流程。详见 [report.md](report.md)。
