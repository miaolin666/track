# VisDrone 行人多目标追踪实验

这里保存了 AutoDL 实例上 VisDrone 行人追踪实验的原始输出，以及 2026 年 12 月 4 日整理的九组实验分析。实验覆盖 640 和 960 输入尺寸、跟踪器对照、遮挡恢复、模块消融和逐配对缓冲 IoU。

## 数据保存位置

**AutoDL 原始结果保存在 `/root/autodl-tmp/results/`，在本仓库中打开 [results/](results/) 即可按相同目录名查找。** 2026 年 12 月 11 日归档时，共核对了 42 个一级子目录、1,833 个原始文件。另附的[第四章实验数据表](results/第四章_多目标追踪实验数据.xlsx)由这些实验整理而成，单独计数。后续在服务器上运行的新实验以服务器目录为准。

| 想查看的内容 | 仓库入口 |
| --- | --- |
| 同一视频在 640、960 输入尺寸下的检测缓存、逐帧轨迹、输出视频及指标 | [640 输入](results/one_seq_640/) · [960 输入](results/one_seq_960/) |
| 验证集跟踪器对照、test-dev 上的 ByteTrack + GMC 结果 | [验证集对照](results/val_960_tracker_comparison/) · [test-dev 结果](results/testdev_960_bytetrack_gmc/) |
| 短时丢失后如何接回轨迹、哪些恢复配对发生错误 | [短时恢复](results/short_lost_recovery_960/) · [逐配对审计](results/short_lost_recovery_960_audit/) |
| 模块消融、缓冲参数和歧义门控 | [模块组合](results/paper_module_factorial_20261204/) · [参数微调](results/paper_module_tuning_20261204/) · [歧义门控](results/ambiguity_buffer_20261204/) |
| 行人检测器训练记录及权重 | [20 轮训练](results/train/aps_person_640_e20/) · [权重文件](results/train/aps_person_640_e20/weights/) |
| 论文主表、逐视频结果、遮挡事件及九组实验的中文结论 | [第四章工作簿](results/第四章_多目标追踪实验数据.xlsx) · [中文实验整理](output/) |
| 实例上实际保存的七个顶层 Python 脚本，以及本地使用的恢复拟合、回放和评估工具 | [服务器脚本](server-scripts/) · [公共脚本](scripts/) |

## 逐配对缓冲实验

各组使用相同的 APS-YOLO 960 行人检测缓存。逐配对方法在 ByteTrack 首轮高分关联中，根据轨迹侧与检测侧的竞争情况，在 0.10 和 0.20 两个缓冲尺度间选择。HOTA 和 IDF1 按百分制报告，IDSW 为身份切换次数。[实验口径](output/歧义门控缓冲验证_20261204/实验口径.md) · [验证集原始指标](results/ambiguity_buffer_20261204/val/metrics.json) · [test-dev 原始指标](results/ambiguity_buffer_20261204/test-dev/metrics.json)

| 数据划分 | 方法 | HOTA ↑ | IDF1 ↑ | IDSW ↓ |
| --- | --- | ---: | ---: | ---: |
| val | ByteTrack + GMC | 38.698 | 48.960 | 165 |
| val | 固定 0.20 缓冲 | 39.497 | 50.675 | 156 |
| val | 逐配对切换缓冲 | 39.340 | 50.287 | 152 |
| test-dev | ByteTrack + GMC | 27.739 | 33.915 | 967 |
| test-dev | 固定 0.20 缓冲 | 28.384 | 35.077 | 897 |
| test-dev | 逐配对切换缓冲 | 28.439 | 35.027 | 879 |

与固定 0.20 缓冲相比，逐配对方法在 val 和 test-dev 上分别减少 4 次和 18 次身份切换。HOTA 在 val 上下降 0.157，在 test-dev 上提高 0.055，两个划分的 IDF1 均略低。[完整消融与遮挡事件分析](output/歧义门控缓冲验证_20261204/实验结论.md)

## 校验原始文件

克隆仓库后，可在 Linux 或 Git Bash 的仓库根目录运行下列命令。它按[服务器 SHA-256 清单](autodl-results.sha256)逐个核验 1,833 个文件。

```bash
sha256sum -c autodl-results.sha256 --quiet
```

## 回放条件

原始 Shell 脚本沿用实验服务器的 Linux 路径。重新计算指标需要准备对应的 VisDrone2019-MOT 序列及标注和实验使用的 Ultralytics 代码，并将检测缓存、参考轨迹的路径指向对应实验目录。服务器保存的训练权重位于 [results/train](results/train/)。

例如，歧义门控的入口为 `output/歧义门控缓冲验证_20261204/validate_ambiguity_buffer.py`。在其他机器运行时，把 `scripts/`、`遮挡前运动验证_20261204/`、`重现候选门控验证_20261204/` 和 `论文模块组合验证_20261204/` 加入 Python 模块搜索路径，按同目录 `run.sh` 的参数指定代码、数据、检测缓存和参考轨迹，并将输出指向新的空目录。
