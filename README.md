# R35_1228_LUNA

高偏转离轴透镜近场预测，波长 1061.8 nm，输出柱顶上方 532 nm 的 Ex、Ey 复场。

[最优模型权重](models/plain/model.pt) · [推理脚本](angle.py) · [完整报告](报告.md) · [逐片指标](results/summary.csv)

## 柱顶上方 532 nm 的 Ex 误差

| 版图 | 用途 | S64r | R35_1228_LUNA |
|---|---|---:|---:|
| T59，59° | 独立测试 | 18.071% | **11.610%** |
| OA50，50° | 历史回测 | 12.437% | **9.804%** |
| V56，56° | 验证 | 21.142% | **12.485%** |

误差为整面去照明 Ex 复场相对 L₂。各版图均采用 x 偏振正入射。

![Ex 单胞误差分布及按角度分组的结果](results/Ex532.png)

## 版本来源

- 发布名为 **R35_1228_LUNA**。权重来自 R33-Plain 第 280 步，训练与选型记录保留原实验编号。
- [权重](models/plain/model.pt) 与单独发布的 `R35_1228_LUNA.pt` 内容一致。模型配置见 [chosen.json](models/chosen.json)。
- R34 为后续扩充的数据集。本次只更名，未将新增样本用于微调。

## 推理与复核

安装 NumPy、SciPy 和 PyTorch 后，在本目录运行。输出文件名须未被占用。

```bash
sha256sum -c SHA256SUMS
python -B angle.py data/T59.npy R35_1228_LUNA_T59.npy
python -B check_predictions.py
```

输入为 27×27 或 61×61 满阵柱宽矩阵，单位 nm。输出为去照明场，顺序为 [分量, y, x]。第 0 个分量是 **Ex**，第 1 个为 Ey。详细指标见[报告](报告.md)。

权重 SHA-256 为 `f2c1949529fe09646ca64572b764d35c7618194d85e87e8ac4e14b78d54d51b1`。
