# VisDrone 行人多目标追踪实验

这里保存了 AutoDL 实例上 VisDrone 行人追踪实验的原始输出，以及 2026 年 12 月 4 日整理的九组实验分析。实验覆盖 640 和 960 输入尺寸、跟踪器对照、遮挡恢复、模块消融和逐配对缓冲 IoU。

## 查看结果

- [服务器原始结果](results/)按 AutoDL 的目录名归档了 `/root/autodl-tmp/results` 下的 42 个一级子目录和 1,833 个文件，包括逐帧轨迹、检测缓存、运行日志、训练权重和输出视频。工作簿是额外添加的本地汇总文件。[逐文件 SHA-256 清单](autodl-results.sha256)可在仓库根目录用 `sha256sum -c autodl-results.sha256` 校验。Git 不记录空目录。
- 可从[单序列 640](results/one_seq_640/)、[单序列 960](results/one_seq_960/)、[短时丢失恢复审计](results/short_lost_recovery_960_audit/)和[验证集跟踪器对照](results/val_960_tracker_comparison/)进入对应实验。[服务器脚本](server-scripts/)保留了实例工作目录顶层的七个 Python 脚本。

- [实验数据工作簿](results/第四章_多目标追踪实验数据.xlsx)汇总了主表、历轮消融、逐视频结果、遮挡事件、机制诊断和新增配对明细。
- [歧义门控实验结论](output/歧义门控缓冲验证_20261204/实验结论.md)比较了固定缓冲、级联、单侧门控和双侧门控。[实验口径](output/歧义门控缓冲验证_20261204/实验口径.md)给出了各组的候选准入和排序规则。
- [九组实验的中文整理](output/)包含逐视频指标、事件记录和实验结论。[公共脚本](scripts/)包含检测缓存生成、基线追踪、遮挡诊断和恢复策略评估。

下表摘自[验证集指标](output/歧义门控缓冲验证_20261204/val/metrics.json)与 [test-dev 指标](output/歧义门控缓冲验证_20261204/test-dev/metrics.json)。HOTA 和 IDF1 按百分制报告，IDSW 为身份切换次数。

| 数据划分 | 方法 | HOTA ↑ | IDF1 ↑ | IDSW ↓ |
| --- | --- | ---: | ---: | ---: |
| val | ByteTrack + GMC | 38.698 | 48.960 | 165 |
| val | 逐配对切换缓冲 | 39.340 | 50.287 | 152 |
| test-dev | ByteTrack + GMC | 27.739 | 33.915 | 967 |
| test-dev | 逐配对切换缓冲 | 28.439 | 35.027 | 879 |

## 回放条件

原始 Shell 脚本沿用实验服务器的 Linux 路径。重新计算指标需要准备对应的 VisDrone2019-MOT 序列及标注和实验使用的 Ultralytics 代码，并将检测缓存、参考轨迹的路径指向对应实验目录。服务器保存的训练权重位于 [results/train](results/train/)。

例如，歧义门控的入口为 `output/歧义门控缓冲验证_20261204/validate_ambiguity_buffer.py`。在其他机器运行时，把 `scripts/`、`遮挡前运动验证_20261204/`、`重现候选门控验证_20261204/` 和 `论文模块组合验证_20261204/` 加入 Python 模块搜索路径，按同目录 `run.sh` 的参数指定代码、数据、检测缓存和参考轨迹，并将输出指向新的空目录。
