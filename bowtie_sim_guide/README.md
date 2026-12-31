# 1D 蝴蝶结滤波片（扇束方向变厚 / 纵向柱状拉伸）仿真方案

## 0. 目标几何定义

- **扇束（trans-axial / fan-angle）方向**：厚度 \(L_{BT}(u)\) 随射线角 \(u\) 变化，中心薄、向两侧增厚。
- **垂直于扇束的方向（患者纵轴 / cone 方向）**：厚度基本恒定，即 2D 截面沿 z 方向**柱状拉伸**。
- 这正是专利 **US20220031266A1** 对 "1D bowtie filter" 的定义：厚度沿单一方向非恒定（bow-shaped），垂直方向 "substantially constant"。
- 注意：Elekta XVI 原厂滤片是铝制楔形对称体（2 mm 中心 → 30 mm 边缘，R129 mm），属于**扇束方向变化、纵向恒定**的 1D 类；BJR 2013 那篇因 offset 几何做的是**半片**（内侧恒厚、外侧变厚），不是本目标。

## 1. 推荐流程：先解析设计，再 MC 验证

**不要直接在 GATE 里试错调参。** 先按解析公式算出厚度曲线，再仿真验证：

1. 假定物体为水圆柱（直径 \(D\)），用 Beer–Lambert + 平方反比修正使探测器通量 \(I(u)=I(0)\)：

\[
L_{BT}(u)=t_0+\frac{\bar\mu_{Obj}}{\bar\mu_{BT}}\left[D-2\sqrt{(D/2)^2-(FAD\sin u)^2}\right]-\frac{2\ln(\cos u)}{\bar\mu_{BT}}
\]

（来源：Zhang et al., BJR 2013, Eq.(7)；\(\bar\mu_{Obj}\approx0.206\ \mathrm{cm^{-1}}\) 水、\(\bar\mu_{BT}\approx0.750\ \mathrm{cm^{-1}}\) Al @ 60 keV 有效能量；\(t_0\) 为等效基础厚度，BJR 文中 Al 取 4.0 mm。）
2. 采样 \(u\) 得 \((x(u),y(u))\)，用多项式拟合截面曲线，沿 z 拉伸成柱体。
3. 把该 STL/GDML 几何放进 GATE，算通量、散射、剂量。
4. 比较"平片 vs 新滤片"的 flood profile、SPR、剂量、CNR，迭代 \(D\) 或 \(t_0\)。

## 1.1 多直径人群约束下的 C² Bowtie 优化

`water_phantom_path_length.py` 不再手填轮廓厚度，而是由 100 keV 统一能谱、几何与病人直径谱直接优化下游面。直径谱取 7 个离散水圆柱 140/175/210/245/280/315/350 mm，按高斯 `exp(−(D−220)²/(2·50²))` 加权（放疗病人头颈到体部）；等中心 FOV = `SOD·DETECTOR_WIDTH/SDD ≈ 304 mm`，超出者为截断扫描，模体内均匀性统计只覆盖视野内像素。

**曲线参数化（C² 保证）**：下游面法向厚度 `T(u)`，`u=(y_exit/Y_max)²`，用 `PROFILE_BSPLINE_INTERIOR_KNOTS` 个内部节点的三次 B 样条表示。内部简单节点天然 C²；`u` 是 `y` 的偶函数，中心自动 `T′(0)=0` 且 `T″` 连续；控制增量非负、总和不超过 `BOWTIE_MAX_RAY_THICKNESS_MM−t0` 保证单调与剂量上限。上游面距源 `BOWTIE_DISTANCE_FROM_SOURCE_MM`，下游面由出射点定义，最终用 `ray_spline_path_length` 精确求交校验（与优化中向量化牛顿法偏差 < 2e-7 mm）。

**两个独立目标**：bowtie 同时承担两项功能，对应两个彼此独立的目标函数项。

1. **预硬化（模体内，CT 重建均匀性）**：`J = Σw·U + THICKNESS_PENALTY_WEIGHT·平均铝厚`（当前 0.05），其中 `U=max/min−1` 为各直径在"水路径 > 20 mm 且离切线 0.9 倍以内"像素上的**等效衰减系数** `μ_eff = −ln(S/S_air)/L_water` 不均匀度（`S_air` 为带 bowtie 的空气信号）。以 `μ_eff` 而非绝对信号 `S` 为目标，是因为 CT 重建用空气归一化透射 `−ln(S/S_air)`：压平绝对信号会让边缘归一化透射过高、导致反向杯状（V4 用绝对信号目标时边缘铝厚顶到 30 mm，280 mm 模体实测从 +15.5% 杯状翻转为 −10.8% 反向杯状）。原先的 `0.2·max(w·U)` 鲁棒性项与 `0.002·控制增量二阶差平方和` 曲率项在解中占比仅 0.14% 与 0.4%，已删除。
2. **动态范围压缩（全视野空气/模体中心信号比例，防饱和/光子饥饿）**：直接约束 `max_D [S_D.max()/S_D.min()] ≤ BOWTIE_DYNAMIC_RANGE_MAX`（当前 60 倍，取人群各直径的最坏值；`S_D` 为直径 `D` 水模的全视野探测器信号）。无 bowtie 时 Ø280 mm 水模约 409 倍，加 bowtie 后压到 60 倍（约 6.8 倍压缩），使空气区不饱和、中心区不光子饥饿。中心厚度取 `BOWTIE_BASE_THICKNESS_MM = 3 mm`，仅靠边缘加厚压低高信号区。这个量就是探测器灰度动态范围本身，无需借空气边缘/中心比间接表达。

**为何把 t0 从 1 mm 提到 3 mm（能谱硬化饱和）**：Al 滤过对能谱的硬化随厚度趋于饱和，水 `μ_eff` 对 Al 厚的导数从 t=1 mm 的 −19%/mm 衰减到 t=30 mm 的 −0.25%/mm；在边缘 30 mm 时把中心从 1 mm 提到 3 mm，中心水 `μ_eff` 从 0.0332 降到 0.0270，中心-边缘相对差由 64% 缩到 34%，因此更容易在全视野内兼顾动态范围与预硬化一致性。xcist 实测（重建 cupping，正=杯状、负=反向杯状）：200 mm 无 bowtie +8.1%、V10 +4.4%、V11 +3.0%；280 mm 无 bowtie +15.5%、`t0=1/边缘30`（V4）−10.8% 反向、`t0=3/边缘30`（V9）−1.6%、V10（边缘 25.85 mm）+2.8%、V11（边缘 26.43 mm，动态范围上限直接取 60 倍）+0.8%，均为无反向杯状的安全小幅杯状，中心计数也从 128/546 提高到 152/643。

两目标可同时满足：预硬化作用在模体内，动态范围约束取全视野最大/最小信号，由边缘加厚同时压低高信号区，两者通过样条厚度耦合而非像素区完全分离。V5 只做预硬化（边缘 3.50 mm，Ø280 mm 动态范围 163.7 倍，未压），V11 两目标联合后边缘 26.43 mm、Ø280 mm 409→60 倍、Ø210 mm 28.7 倍、Ø245 mm 41.5 倍。另加边缘斜率上下界 `BOWTIE_EDGE_MIN_SLOPE_MM_PER_MM·(y_exit/Y_max) ≤ dT/dy_exit ≤ BOWTIE_EDGE_MAX_SLOPE_MM_PER_MM`（当前 0.6 / 6.0 mm/mm）：下界从中心 0 线性增长到边缘该值，硬保证边缘持续上升不出现水平平台，上界限制空气区加厚过陡，仍保持 C²。能谱、直径谱、动态范围上限或几何一改，曲线自动重算，并打印逐直径权重、`μ_eff` 不均匀度、`μ_eff` 边缘/中心与全视野动态范围作为匹配度指标。静态滤片无法消除各直径水-空气切线的 √ 奇点，故只看视线内模体内与边缘/中心的一致性。

模型入射谱读取 `../../spec_100kev/tungsten_tar12_al0.8_100kV.dat`（与 `../xray_water_cylinder.py` 同一文件），xraylib 提供水、铝、CsI 的能量相关衰减/吸收系数；源空间强度均匀，保留反平方与斜入射几何修正。运行 `python water_phantom_path_length.py` 写 `bowtie_design_results.csv`、`bowtie_smooth_profile.csv` 与 6 张诊断 PNG；`bowtie_compare.py` 与 `export_bowtie_stl.py` 直接消费轮廓 CSV。CSV 中 `al_filter_ray_path_mm` 是射线等效铝厚，`bowtie_smooth_profile.csv` 的 `filter_exit_y_mm` 与 `downstream_thickness_mm` 是下游面实体轮廓坐标，配合距源 `BOWTIE_DISTANCE_FROM_SOURCE_MM` 的入口平面拉伸为 CAD。CsI 响应是平均能量沉积近似，不含散射、光学扩散与噪声。

## 2. GATE 里怎么搭这个滤波器

GATE 基于 Geant4，底层完全一样；用宏脚本即可，不用写 C++。

**几何**（官方文档 `defining_a_geometry.html` 确认可用形状：`box, sphere, cylinder, ellipsoid, cone, eltub, hexagone, polycone, trap, trpd, wedge, tessellated, TetMeshBox`）：
- `polycone` 文档标注 "not yet implemented"，不可依赖；`trpd` 只是梯形拉伸。
- **推荐**：外部用 Python/CAD 把第 1 节得到的 2D 截面沿 z 拉伸，导出 STL，用 GATE 的 `tessellated` 载入：

```gate
/gate/world/daughters/name Bowtie
/gate/world/daughters/insert tessellated
/gate/Bowtie/geometry/setPathToSTLFile data/bowtie_1D.stl
/gate/Bowtie/setMaterial Aluminum
/gate/Bowtie/placement/setTranslation 0 0 0 mm
```

注意：一个 `tessellated` 体积只能指定**一种材料**（官方文档明确）；滤波器本体和支架要分成不同体积。也可用 `wedge`/`trpd` 分段近似曲线，或写 C++ 用 `G4ExtrudedSolid` 精确挤出。

**射线源**：GATE 支持能谱文件定义 X 射线球管，按 step-and-shoot 逐角度改变源/探测器位置；具体源命令见官方 `source` 章节。

**记录量**（官方 actor 名已从 `tools_to_interact_with_the_simulation_actors.html` 核实）：

```gate
/gate/actor/addActor PhaseSpaceActor   MyActor
/gate/actor/addActor EnergySpectrumActor SpecActor
/gate/actor/addActor FluenceActor      Detector
/gate/actor/addActor DoseActor         DoseActor
/gate/actor/MyActor/attachTo           DetectorPlane
```

- `PhaseSpaceActor` → 导出粒子位置/方向/能量，等价 BJR 的 phase space；
- `EnergySpectrumActor` → 各位置能谱，看束硬化；
- `FluenceActor` → 探测器通量图（flood image）；
- `DoseActor` → 模体内剂量分布。

**后处理**：GATE 不做平板校正/预处理，需自己用 Python 完成：暗场扣除 → flood 归一化 → \(-\ln(I/I_0)\) → 按需要加实测 MTF/NPS → 重建。

## 3. 其他更方便的做法

| 方法 | 适用场景 | 代价 |
|---|---|---|
| **解析公式 + 短 MC 验证**（推荐起步） | 设计阶段扫 \(D\)、材料、\(t_0\) | 最快；BJR、Liu 2014 都这么设计 |
| **EGSnrc/BEAMnrc + 解析衰减掩膜**（BJR hybrid） | 要完整投影链 + 散射分离 + 探测器 MTF/NPS | 比纯 MC 快；需 EGSnrc 环境 |
| **GATE 纯 MC** | 最终验证、复杂几何、散射精度 | 最慢；要给足光子数避免统计噪声 |
| **TOPAS**（Geant4 封装） | 要 ICRP 标准人体模体 | 需授权；比裸 Geant4 省事 |

注意：动态 bowtie（如液体填充、可动补偿体）要用另外的设计和目标函数，见文献 3、4。

## 4. 文献与专利（来源已核验）

1. **Zhang G, Marshall N, Jacobs R, Liu Q, Bosmans H.** Bowtie filtration for dedicated cone beam CT of the head and neck: a simulation study. *Br J Radiol.* 2013;86:20130002. DOI: [10.1259/bjr.20130002](https://doi.org/10.1259/bjr.20130002) — 本地 PDF 全文已读；给出 Eq.(7) 解析设计、BEAMnrc/EGSnrc hybrid 仿真、MTF/NPS 频域滤波、剂量与 SPR 结果。
2. **Boone JM.** Method for evaluating bow tie filter angle-dependent attenuation in CT: theory and simulation results. *Med Phys.* 2010;37(1):40-48. DOI: [10.1118/1.3264616](https://doi.org/10.1118/1.3264616) — 经 Europe PMC/OSTI 核验；COBRA 方法表征 bowtie 角度相关衰减。
3. **Liu F, Yang Q, Cong W, Wang G.** Dynamic Bowtie Filter for Cone-Beam/Multi-Slice CT. *PLoS ONE.* 2014;9(7):e103054. DOI: [10.1371/journal.pone.0103054](https://doi.org/10.1371/journal.pone.0103054) — PMC 全文核验；液体高衰减体 + 缩小版物体补偿体，解析设计（单能 100 keV），**未用 MC**。
4. **Lin X, Zhuo W, Liu H, Xie T.** Potential of Fluid Dynamic Bowtie Filter for Dose Reduction and Image Quality Improvement of Cone-Beam CT. *Applied Sciences.* 2022;12(18):9346. DOI: [10.3390/app12189346](https://doi.org/10.3390/app12189346) — Crossref 核验题录；流体动态 bowtie。
5. **US20220031266A1** "CBCT comprising a beam shaping filter"，申请 2019-09-19、公开 2022-02-03，状态：2024-08-09 放弃 — Patents-Review 核验；明确定义 1D bowtie：厚度沿单一方向非恒定、垂直方向基本恒定（即本目标几何）。发明人 D. Schaefer 等；受让人该页未列，未核验。
6. GATE 官方文档：`defining_a_geometry.html`、`tools_to_interact_with_the_simulation_actors.html`（opengate.readthedocs.io，页面更新 2026-10-15）— 几何形状列表、STL `tessellated`、actor 名称均来自该文档。

**未完全核验**：CN110353712B（Google Patents 检索摘要可见"中心凹型、厚度从中心至边缘变化"的 CT 滤波片，但全文抓取超时，仅作线索）。
