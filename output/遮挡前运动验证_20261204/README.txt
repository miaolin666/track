遮挡前历史观测与行人重现关联的验证

远端目录
/root/autodl-tmp/results/pre_occlusion_motion_20261204/

运行方式
首次运行在远端实验目录下执行 bash run.sh。复跑前将脚本复制到新的实验目录，并修改 run.sh 中的 STUDY 指向该目录。
run.sh 使用同一套 ByteTrack 参数和 APS-YOLO 960 检测缓存，对 val 和 test-dev 回放。
复现还需要远端同目录保存的 compare_visdrone_botsort.py、diagnose_visdrone_occlusion.py、run_visdrone_baseline.py 和 sweep_visdrone_bytetrack.py。
将完整结果拉回后，可从本目录执行 python summarize_motion.py . 重新生成诊断汇总。

文件说明
val 和 test-dev 子目录保存 metrics.json 及 events.csv。完整的逐帧轨迹在远端各分支子目录中。
metrics.json 保存 TrackEval 整序列及逐视频指标。
events.csv 保存其遮挡前后有无有效检测、原轨迹状态和四种预测的候选代价及整序列事件结局。
diagnostic_summary.json 汇总按原始跟踪状态做的局部候选审计、历史观测误差及完整回放结果。

实验口径
常规卡尔曼轨迹仍用于状态更新。试验组仅在高分关联时用历史拟合的中心计算 Lost 轨迹的代价，预测框宽高和原代价计算公式沿用基线。
历史位置通过每帧平移补偿累计变换到共同坐标系。普通拟合、稳健拟合及质量加权拟合使用相同近邻历史和时间条件。
质量加权依据与较早历史的宽高差异及检测分数下降。它是观测质量的代理，受姿态、透视、尺度变化影响。
标注仅用于评估和事件诊断。局部候选审计固定基线状态，整序列对照允许此前匹配改变之后的轨迹状态，两组数值分别解释。
同 ID 恢复率使用同一批遮挡前后都有匹配检测的事件作分母。候选审计进一步要求原 ID 已建立、首次重现是高分框、原轨迹为 Lost 且具有足够历史。
