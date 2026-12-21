# 历史 Colab 与 Drive 材料

2026-12-19 UTC 补记。9 月的下载笔记本保留了完整两份 MAPLES 标注包的摘要，现已重新取回并核对全部 198 份所需标注。下面的 138 张指有配套眼底彩照的旧归档。见标注与彩照分开核对的记录（私有目录 `MAPLES核对.md`）。

这里保留了 2026 年 11 月的两条复用路线。PR #26 的本次复算只使用固定 U-Net 权重。历史 nnU-Net 训练和回放使用旧环境，另行保留。建议新实验先从 PR26 入口（私有目录 `README.md`） 开始。

## 能恢复的原资料

- Drive 镜像（私有目录 `drive/`） 收录 23 个文件，共 826,428,612 字节。文件清单（私有目录 `recovery/verified_drive.json`） 列出每个文件的大小、SHA-256 及本机或云端来源。本机能按历史分卷还原的文件已与云端摘要比对。
- 旧 Colab 脚本（私有目录 `.work/colab_stagecheck/runner/`） 来自 study_runner.zip。按 资产清单（私有目录 `.work/colab_stagecheck/runner/assets.json`） 核对 16 项输入，拼回 FIVES 初始模型及 nnU-Net 的分卷。解包后的工作目录（私有目录 `.work/colab_stagecheck/work/`） 有图像、已经配准的标注、角网格定义、模型和旧评估输入。
- 五份旧 notebook 保留未改动的下载版。旧的下载检查笔记本可能包含过期的签名链接，不要公开原始输出。旧启动笔记本可能申请 GPU 或启动训练，本次没有执行训练。日常复查使用本次的 实验入口（私有目录 `实验入口.ipynb`）。
- 复原的 138 张 MAPLES 有 110 张旧训练图和 28 张旧开发图。每张都核对了 RGB、血管、出血、视野和合并不确定区。IDRiD 最初 54 张有三个互不重叠的开发折，另 27 张不在旧折里，但已在这次研究中使用。

## 追溯旧划分

| 对象 | 来源 |
|---|---|
| MAPLES Train 110 / Dev 28 | maples_split.json（私有目录 `.work/colab_stagecheck/runner/maples_split.json`） |
| IDRiD 第 0 折，36 / 18 | split.json（私有目录 `.work/training_check/outputs/refined_idrid_20261121/split.json`） |
| IDRiD 第 1 折，36 / 18 | split.json（私有目录 `.work/training_check/outputs/refined_idrid_20261121/fold_1/split.json`） |
| IDRiD 第 2 折，36 / 18 | split.json（私有目录 `.work/training_check/outputs/refined_idrid_20261121/fold_2/split.json`） |
| 按原脚本重新计算并逐份核对的结果 | verified_partitions.json（私有目录 `recovery/verified_partitions.json`） |

这些文件仅用于追溯旧数据。三折与本机以前保存的文件逐字节一致，三个开发折共 54 张。上述所有图像均已出现在历史研究或本次复算中。不能通过重排旧折获得新独立验证。若需要核对匿名编号，私有 key.csv（私有目录 `available219/.work/scale_bc_20261217/key.csv`） 仅在本人授权环境内使用。

## 运行情况

| 核对项 | 状态 |
|---|---|
| MAPLES 的数据、初始化与掩膜 | 通过（私有目录 `logs/precheck-maples.log`） |
| IDRiD U-Net 三折、原包和初始化 | 通过（私有目录 `logs/precheck-idrid-unet.log`） |
| IDRiD nnU-Net 三折和 nnunetv2 2.6.2 | 通过（私有目录 `logs/precheck-idrid-nnunet.log`） |
| 旧 nnU-Net 的 36 张训练用预处理缓存 | 144 个文件摘要（私有目录 `recovery/nn_cache_sources.json`），已核对 npz、npy 数据和分割数组，pkl 只复制和取摘要 |
| nnU-Net 第 0 折、种子 2027 的固定阈值回放 | 18 张逐图复核（私有目录 `recovery/nnunet_recheck.json`） 与旧回放记录一致。和最早保存的二值图相比有 235 个像素翻转，单图最多 21 个 |

上述检查均未重新训练。旧程序使用 `AI临床应用\outputs\nnunet_scale_20261121\env\Scripts\python.exe`，当前 #26 使用 `AI临床应用\.venv\Scripts\python.exe`。旧脚本 `train_entry.py` 有 `--check-only` 选项，IDRiD 检查也会写出 split.json，所以本次用隔离的 training_check 目录保留结果。若要试改旧训练方案，请在新目录运行，勿直接改归档。旧环境、原笔记本和 nnU-Net 不放入 #26 精简离线包。
