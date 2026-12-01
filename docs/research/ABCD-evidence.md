# 实验取舍与复核入口

[返回 A–D 研究主线](ABCD.md)

主文采用能改变后续研究决策、能区分至少两种解释、或能给出可复验交付结果的实验。失败的原尺度学生进入主文，因为它直接决定 D 转向。多组相近的调参结果放在下表，保留反例与失败条件。

| 进入正文的实验 | 解决的选择 | 定位原表 |
|---|---|---|
| A｜旧规则重放，再在两域交叉评估两种训练配方 | 判断 1×+1.5× 为什么曾经胜出，为什么 1.5× 能成为新的局部参照 | [两种子保护线](../../outputs/scale_tradeoff_20261129/historical_guards.csv) · [配方 × 队列](../../outputs/scale_tradeoff_20261129/recipe_domain.csv) |
| B｜保持视野只改采样；固定低分辨率信息量再改变网络输入 | 区分窗口范围、已有采集信息和计算网格的作用 | [等视野，筛选 single_scale_matched_field / D1](../../outputs/scale_mechanism_transfer_20261128/factorial_contrasts.csv) · [低分辨率与还原图](../../outputs/resolution_transfer_20261129/means.csv) |
| B｜统一窗口、对齐误报；交叉交换概率图和阈值 | 约束模型间差异的解释。IDRiD 融合减单放大的 −4.64 点可分为换概率图 −2.96、换阈值 −1.68；分解依赖概率刻度 | [模型差](../../outputs/scale_mechanism_transfer_20261128/summary.csv) · [交换实验](../../outputs/scale_tradeoff_20261129/threshold_swap.csv) |
| C｜冻结权重跨域，在原图、降采样图及还原图上分别比较 | 区分尺度收益的迁移、最优组合的迁移、源阈值的迁移 | [图配对差](../../outputs/resolution_transfer_20261129/paired.csv) · [源方案冻结](../../outputs/scale_mechanism_transfer_20261128/transport.csv) |
| D｜原尺度学生与等预算常规续训 | 检验教师纠错能否直接教给 1×，并保住外域检出 | [两复核折，筛选 confirmation / continue](../../outputs/training_scale_d_20261129/pooled.csv) |
| D｜同精度交叉改变输入倍率、压缩层范围、保留方差 | 区分必须保留的放大计算、可压缩参数、后端加速 | [尺度对照](../../outputs/model_closure_20261201/means.csv) · [层与方差](../../outputs/model_closure_20261201/layer_factorial.csv) · [同精度耗时](../../outputs/adaptive_scale_20261129/latency_summary.csv) |
| D｜单分支、同权重双尺度、同尺度双权重、融合与换种子 | 判断性能增益能否归因于续训，再核对新增及丢失的原参考点 | [分支与种子](../../outputs/model_closure_20261201/paired.csv) · [逐点转移](../../outputs/model_closure_20261201/point_changes.csv) · [两个实际交付包及教师的 414 次测时](../../outputs/model_closure_20261201/latency.csv) |

## 支持性消融与停止推进的路线

| 实验及去向 | 它留下的证据 |
|---|---|
| 掩膜并集，历史起点 | PR #22 的 2× 掩膜并集在增加误报时提高召回，对齐误报后相对降阈值的优势不确定。它促使后续同时报冻结阈值和同预算结果。PR #23 的双尺度采用概率平均，两项实验分别保留。[PR #22](https://github.com/Yileina-Monv/retinal-vessel-study/pull/22) · [PR #23](https://github.com/Yileina-Monv/retinal-vessel-study/pull/23) |
| 插值核、编码特征替换，机制消融 | 等视野结论对所测插值核较稳定。将放大特征投回原生网格的局部实验同时改变重采样和解码分辨率，对某一层的因果归因仍不充分。[受控差值](../../outputs/scale_mechanism_transfer_20261128/factorial_contrasts.csv) · [局部特征干预](../../outputs/scale_mechanism_transfer_20261128/feature_interventions.csv) |
| nnU-Net 的 2× 中心裁块混训，停止该配方 | 九对配对权重中，混训的双尺度模型相对标准 1× 在两域均未达到远区和 Dice 保护要求。该变换同时改变视野、尺度与插值，结果适用于这一具体配方。[分种子验收](../../outputs/multiscale_day2_20261128/guards.csv) |
| 冻结主干、末级细网格与空间加权，停止该路线 | 四种末级修正都守住远区与 Dice，均未同时改善两域病灶细召回。[四组结构验收](../../outputs/spatial_correction_20261129/criteria.csv) |
| RGB 选区、窄深层蒸馏、减少窗口，保留作设计过程 | 选择少量窗口会遗漏细点；窄深层可以通过蒸馏挽回部分细召回，但相对放大教师远区仍下降。最终保留全部放大窗口，用训练响应选择卷积内部秩。相同秩下特征重建更准确，最终细召回的独立改善仍不明确。[逐轮模型指标](../../outputs/adaptive_scale_20261129/means.csv) · [内部秩](../../outputs/adaptive_scale_20261129/final_ranks.csv) · [对照特征误差](../../outputs/adaptive_scale_20261129/feature_replay.csv) |
| 融合权重、预算、删一标定图、局部对比度、分辨率扰动，作为稳健性检查 | 删一标定图可使 IDRiD 个别折的冻结增益换号。模拟 75% 线性分辨率后性能模型的同预算增益仍为 +3.54、+1.65 点。低对比度组优势主要见于 MAPLES，尚不能作为逐图尺度选择器。[五档预算与融合权重](../../outputs/scale_tradeoff_20261129/budget_sweep.csv) · [D 的预算与分支](../../outputs/model_closure_20261201/means.csv) · [删一标定图](../../outputs/model_closure_20261201/threshold_sensitivity.csv) · [模拟退化](../../outputs/model_closure_20261201/resolution_summary.csv) · [对比度分组](../../outputs/model_closure_20261201/visibility.csv) |
| Little W-Net、FSG-Net，作为外部参照 | 在同一批图、同一 15/千预算下可比较具体系统。两套公开模型使用 DRIVE 权重及各自输入流程，项目模型使用 FIVES 初始化和 IDRiD 微调；训练暴露与推理预算不同，无法据此裁定架构上限或 SOTA。[Little W-Net 逐图配对](../../outputs/external_vessel_anchor_20261129/paired_per_image.csv) · [FSG-Net 逐图配对](../../outputs/fsg_anchor_20261129/paired_per_image.csv) |

## 如何独立复核正文

在本 PR 的仓库根目录运行 `python docs/research/check_abcd.py`。仅需 Python 标准库。脚本从按图计数、分母、成对比较及耗时表重新计算主结果，检查 D 的域内分工、无目标图、重复外域图聚合、误报预算和参考点净变化。它复算的是提交的测量记录；从 RGB 重新产生概率图还需要相应数据、权重和运行环境。

读 CSV 时，`means.csv` 的召回一般是 0–1 比例，配对差在 `paired.csv` 中以百分点表示。A–C 分辨率表中 `enlarge` 指单 1.5× 减 1×，`advantage` 指单 1.5× 减 1×+1.5×。D 表中的 `matched` 为评分图同预算 D1，`D1` 为冻结阈值召回，`reference`、`compact1.5`、`mix_standard` 对应正文的三个模型。D 主比较区间使用一百万次按图配对重抽；区间条件于当前权重，不含训练、标定与多轮筛选的不确定性。[D 逐图计数](../../outputs/model_closure_20261201/per_image.csv) · [主比较区间](../../outputs/model_closure_20261201/primary_interval.csv)
