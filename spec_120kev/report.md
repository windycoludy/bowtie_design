# 近距能谱平面分析结果

## 结论

本次模拟发射 2,100,000,000 个 120 keV 电子，近平面记录到 18,736 个 gamma，产额为 8.92e-06 gamma/e⁻；到达平面的平均光子能量约 44.6 keV，累计能量通量为 3.97e-07 MeV/e⁻。全局计数的统计不确定度约 0.7%。

能量通量最高的分区位于 x=+1.59 mm、y=+4.77 mm，为 2.6e-08 MeV/e⁻；最低分区位于 x=-4.77 mm、y=-1.59 mm，为 2.33e-08 MeV/e⁻，高低比约 1.12。

## 模拟条件

- 电子能量：120 keV
- 电子数：2,100,000,000
- 近平面距焦点：100 mm
- 近平面半张角：3.639461°
- 近平面尺寸：12.7212 × 12.7212 mm
- 空间分区：4×4
- 能谱范围：0–120 keV，2 keV/bin
- 分区谱绘图 bin 宽：3 keV/bin（原始 2 keV/bin）
- 探测平面能量通量二维图：4×4 bin

## 图表

![通量空间分布](figures/fluence_position.png)

左侧为各分区能量通量，顶部和右侧为边缘剖面。

![探测平面能量通量二维图](figures/energy_fluence_2d.png)

横坐标为探测平面 X (mm)，纵坐标为 Y (mm)，共 4×4 个 bin，颜色为每入射电子的能量通量（MeV/e⁻/bin）。

![分区能谱](figures/spectra_by_position.png)

每个子图对应一个空间分区：横轴能量（按 3 keV/bin 合并显示），纵轴为该分区的光子计数。

![总能谱](figures/spectrum_total.png)

总能谱：横轴能量、纵轴光子计数（Counts/bin），保留原始能量分辨率。

## 各分区能量通量

单位：MeV/e⁻。行为 y 坐标，列为 x 坐标。

| y (mm) | x=-4.77 | x=-1.59 | x=+1.59 | x=+4.77 |
| --- | --- | --- | --- | --- |
| +4.77 | 2.45e-08 | 2.59e-08 | 2.6e-08 | 2.58e-08 |
| +1.59 | 2.54e-08 | 2.46e-08 | 2.43e-08 | 2.37e-08 |
| -1.59 | 2.33e-08 | 2.39e-08 | 2.41e-08 | 2.52e-08 |
| -4.77 | 2.48e-08 | 2.45e-08 | 2.59e-08 | 2.58e-08 |

## 诊断

- gamma 穿越事件：18,736
- 成功分箱：18,733
- 落在近平面外：3
- 能量越界：0

## 数据来源

- 原始相空间数据：ROOT，是唯一原始真相；本报告所有数值和图片均现场由其计算。
- 参数来源：本文件顶部 `CONFIG`（显式指定，不从 json 读取；需与 `spectrum_simulate.py` 的 `CONFIG` 保持一致）。
- ROOT：plane_gamma.root

## GATE 外部能谱

- 文件：`spectrum_for_gate.txt`
- 共 56 个能量 bin，两列：能量 (MeV, bin 中心) / 权重 (光子数)。
- 用途：作为 `xray_water_cylinder.py` 中 `GenericSource` 的输入（`energy.type = "spectrum_discrete"`，`np.loadtxt(..., unpack=True)` 读入 energies / weights）。
- 权重为该能量 bin 的光子数，GATE 内部按 CDF 归一化，无需手工归一。

最终产物为本 `report.md`、`figures/` 中的图片与 `spectrum_for_gate.txt`；不生成需要再次用代码转换的 npy/npz 中间文件。
