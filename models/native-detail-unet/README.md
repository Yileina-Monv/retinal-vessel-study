# 原尺度细血管 U-Net

输入一张原始大小的 RGB 眼底图，输出同尺寸二值血管掩膜。推理使用一份 7,762,081 参数的 U-Net，512×512 滑窗、步长 256。第一、第二个编码块均保留原始特征网格。交付实例为联合训练第 1 折、追加训练种子 61206，固定阈值 0.625。

[下载最终模型和推理代码（ZIP）](https://github.com/Yileina-Monv/retinal-vessel-study/releases/download/native-detail-unet-20261206/NativeDetailUNet-fold1.zip) · [两折、三种子复核报告与逐图证据](evidence/report.md)

安装 Python、PyTorch、NumPy、Pillow，解压模型包，在解压目录运行以下命令。默认使用可用的 CUDA 设备，CPU 可用 `--device cpu` 指定。

```shell
python infer.py --image fundus.png --out vessels.png
```

ZIP 的 SHA-256 为 `736e9e3b8fb97473f01fea88d03171ce445352379a0181b789070dff7e64fb07`。包内 `model.pt` 的 SHA-256 为 `de06747cfcf18680e5ea98daf0de2be174f08fa34f7e47c580503625b78f9069`。本目录提供同包的模型定义、推理入口与标定配置，包内另含滑窗推理依赖。

与相同训练配方的普通 U-Net 相比，两折、三种子平均的同误报出血邻域细血管召回，IDRiD 由 39.64% 提至 46.90%，MAPLES 由 53.25% 提至 63.84%。MAPLES 仅 15 张有效图，配对区间跨零。HRF 45 张原图的同误报细血管中心召回提高 2.22 个百分点，全图 Dice 下降 0.70 个百分点。研究评估以图像为单位，患者独立性尚未核实，官方 IDRiD Test27 保持封存。
