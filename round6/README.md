# BlackJack Round 6

实验比较指定的 Flex 与 Quint-HR。官方环境及两个提交目录保持原样。第三方策略复制到隔离工作目录运行，保留代码及模型哈希，不复制身份文件。项目无 Git 提交和远端推送。本届正式截止时间已经过去，本轮研究结论按假设赛程解释。

## 读结果

- [重点结论](reports/executive_summary.md)与[完整报告](reports/final_report.md)只使用达到冻结样本数的分析分片。还在运行时会写明实际完成量。
- [预注册](manifest.md)锁定场景、权重、样本、种子、置信区间和等效门槛。
- [架构](reports/architecture_comparison.md)、[消融](reports/ablation_report.md)、[复杂度](reports/complexity_report.md)和[残局](reports/case_studies.md)分别展开。
- `results/shards` 里每个任务都有独立 CSV、结束标记、SHA-256、失败原因和块级耗时。轨迹抽样只有每 16 对中的 1 对，完整比赛主指标使用所有有效样本。汇总和压缩的原始表在 results，曲线同时保存为 PNG 和矢量 PDF。
- `logs/` 中有监督进程、子任务错误和时长。部分故障复查详见 [engineering.md](engineering.md)。

## 快速复现

需 Linux/WSL、Python 3.12、NumPy、Torch 和 Matplotlib，编译报告需 XeLaTeX 与 CTeX。实测 WSL 的 CPU Torch 及 NumPy 具体版本与资产文件一起记录。源码运行时只需要提交原依赖。关闭外部工作进程时请先查看 PID，分片通过原子写盘支持按同一配置续跑。不要同时起第二套同阶段进程。

```bash
python -m round6.probe --sandbox ~/bj6-runtime --count 30
python -m round6.tests --sandbox ~/bj6-runtime
bash round6/status.sh
```

完整执行与续跑保持相同设计。

```bash
bash round6/run_all.sh all
bash round6/resume.sh primary
bash round6/resume.sh league
```

可分开运行 `primary`、`league` 和 `extensions`。设置 `BJ6_MAIN_JOBS`、`BJ6_LEAGUE_JOBS`、`BJ6_EXT_JOBS` 仅调整并行负载。设置 `BJ6_PYTHON` 选择 Python。运行统计脚本时先确认阶段达到了计划行数。

```bash
python -m round6.cases --sandbox ~/bj6-runtime --jobs 2
python -m round6.module_cases --sandbox ~/bj6-runtime --jobs 2
python -m round6.watch --once
```

`python -m round6.watch` 会监视完整阶段，生成统计、图片及 Markdown。大规模评测尚未完成时生成明确标注进度的 PDF。所有冻结阶段和残局复核完成后生成 `reports/final_report.pdf`。WSL 会优先寻找本机 XeLaTeX，并支持通过 `BJ6_XELATEX` 显式选路径。座次与方法假设见预注册，官方未详尽说明的分桌细节见正式报告。

本机长期运行使用分开的 WSL 进程。`logs/watcher.log` 记录各阶段计数、负载、可用内存与磁盘空间。已有 PID 文件的任务可由 `python -m round6.watch --recover` 按同一配置最多重试两次。计划停止后台任务时，先创建 `logs/stop_auto_resume` 关闭自动重试。最终报告、阶段数和图件校验哈希写入 `results/delivery_validation.json`。

