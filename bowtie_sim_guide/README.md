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

## 1.1 多色谱像素信号与滤片厚度反求

`water_phantom_path_length.py` 按脚本顶部「参数区」逐探测器像素计算水路径、经水衰减后的多色谱信号。**设计原则借鉴 CN122398349A：先算全补偿，再只对补偿量乘欠补偿比例，最后加 t0**（文献公式 `L_BT = scale×[(μ_obj/μ_BT)(D−L_obj)+2ln(cosθ)/μ_BT]+t0`；本脚本用本机 120 kVp 多色谱正向求解代替单能 μ，只借鉴"全补偿→缩放→加 t0"的思路）。`UNDERCOMPENSATION_SCALE=0.5`、`BOWTIE_BASE_THICKNESS_MM=1` mm；边缘/中心比是设计结果而非输入。过渡带参数按设计直径的切线 offset 自适应：起点 `0.28×`、终点 `1.20×` 切线 offset，D=220 mm 时为 43.604–186.876 mm（该带目前仅打印，不参与轮廓修形）；非平台区严格沿用蓝线；仅在蓝线达到峰值 95%（D=220 mm 时 `|y_exit|≈6.188 mm`）后开始逐渐平滑，至探测器半宽减 `AIR_PLATEAU_MIN_MM=10` mm 对应的 `|y_exit|≈8.206 mm` 变成平台；平台厚度在蓝线峰值上额外抬高 `PLATEAU_EXTRA_THICKNESS_MM=1.0 mm` 以加大圆角；改 `WATER_DIAMETER_MM` 后自动跟随。当前配置为水圆柱 Ø220 mm、120 kVp、W 靶、12° 靶角、Al 0.8 mm 固有滤过、1536 像素、300 μm CsI。

**实体轮廓的几何定义（2026-12-08 非平台区贴蓝线+近平台抬高平台加大圆角版）**：逐像素全补偿量由多色谱正向求解得到——令各像素信号等于"中心水柱 + t0"参考信号，求出额外铝厚 `comp_full`，再取 `L = t0 + UNDERCOMPENSATION_SCALE×comp_full`，其法向厚度 `L*cos(theta)` 即「蓝线」。轮廓**以蓝线为唯一输入**：按 `|y_exit|` 对称化后做 PAVA 保序回归（上升段等同蓝线），再用 PCHIP 插值；**非平台区严格沿用蓝线**，只在蓝线达到峰值 95%（D=220 时 `|y_exit|≈6.188 mm`）后，用三次 Hermite 逐渐平滑至平台起点（`|y_exit|≈8.206 mm`），平台厚度比蓝线峰值额外抬高 `PLATEAU_EXTRA_THICKNESS_MM=1.0 mm` 以给圆角更多上升余量，平台段按平均斜率 1% 缓升。这样避免在蓝线内部提前改形造成驼峰。上游面取距源 100 mm 的平面（`y_entry=D*tan(theta)`），下游面由出射点定义（`y_exit=y_entry+L*sin(theta)`）；用 `ray_spline_path_length` 求交得到实际铝路径后，以它重算 `y_exit` 并重建样条，固定 2 次自洽迭代（`SELF_CONSISTENT_ITERATIONS`），残差只打印。图中蓝线与橙线共用最终自洽坐标。几何自检（保序回归单调性、有限非负厚度）在 `fit_smooth_spline_profile` 内执行；信号自检阈值按**实际边缘/中心比**缩放（局部下降 `0.005×比值`、逐像素增量 `0.2×比值`、二阶差分 `0.3×比值`），超限报错含 idx，只打印控制台。当前 Ø220 mm、t0=1 mm、scale=0.5 实跑：蓝橙厚度 RMSE **0.441637 mm**、最大差 **1.042651 mm**；求交路径 vs 理想路径最大偏差 **3.0457%**；出射点迭代残差 **0.000694 mm**；边缘/中心 **7.235782**、信号误差 0（目标即轮廓正向结果）、最大逐像素增量 **0.777608**（上限 1.447）、最大二阶差分 **0.786780**（上限 2.171）、局部下降 **0.009172**（容差 0.036）；铝等效射线路径 **1.000012–34.321416 mm**、下游面横向坐标 ±8.599256 mm。橙线在 `|y_exit|≤6.188 mm` 与蓝线最大差 **0.024305 mm**（自洽微调），仅在近平台处逐渐平滑并抬高 1 mm；该处起始斜率约 **1.47 mm/mm**（无抬高时为 0），但蓝线本身陡肩约 `18 mm/mm`，折角仍可见。实体 CAD 按此下游面曲线沿 z 拉伸并计入加工余量。滤片按中心对称假设计算，与 Zhang 2013 偏置扫描半片结构不同。

**多直径评估（同一滤片，仅控制台打印）**：比例 `(0.8, 0.9, 1.0, 1.1, 1.2)×D`，Ø200 时为 160/180/200/220/240 mm。实跑边缘/中心分别为 **2.9731 / 4.6467 / 7.2358 / 11.2310 / 17.3814**（Ø220 时为 176/198/220/242/264 mm）；非设计直径在水-空气边界仍有跳变（Ø264 最大增量 2.669×中心信号），这是静态滤片无法同时消除各直径弦长 √ 奇点的固有限制。静态滤片只对设计直径严格平缓；`--optimize` 模式已支持联合标定设计直径与比例系数。

依赖安装：`python -m pip install -r requirements.txt`。单厚度固定 scale 模式：`python water_phantom_path_length.py`（写 CSV/PNG）。二维网格标定模式：`python water_phantom_path_length.py --optimize`（只打印，不写文件；参数区 `OPTIMIZE_DESIGN_DIAMETERS_MM`、`OPTIMIZE_SCALES`、`POPULATION_DIAMETER_WEIGHTS`、`THICKNESS_PENALTY_WEIGHT` 可改）。默认人群 160/180/200/220 mm 等权重，目标 `J=Σw·(模体内max/min−1)+0.02×最大铝厚(mm)`；改用蓝线保序平滑轮廓后重跑全网格（36 组合，约 11 分钟）推荐 **D_ref=180 mm、scale=0.65**（J=1.5746、最大铝厚 35.410 mm，人群边缘/中心 2.124/3.197/4.796/7.173）；把这两个值写回 `WATER_DIAMETER_MM` 与 `UNDERCOMPENSATION_SCALE` 即切回单厚度模式。

模型使用 SpekPy 生成管谱，xraylib 提供水、铝和 CsI 的能量相关衰减/能量吸收系数。源空间强度分布假设均匀，但保留点源反平方和探测器斜入射几何修正。空场图表示无水、无 Bowtie、仅保留固定 Al 滤过的信号；模体信号图对比有水时加/不加 Bowtie 的信号，并以中心模体信号归一化，同时显示目标曲线。水路径与铝等效路径绘制在同一双 y 轴图中。逐像素 CSV 包含目标信号；Bowtie 轮廓 CSV 包含入口 y、出射 y、理想射线等效厚度、理想下游面厚度、PCHIP 下游面厚度、实际求交路径及其预测信号。图表分别保存为 `system_geometry.png`、`water_al_path_vs_pixel.png`、`vacuum_signal.png`、`signal_with_without_bowtie.png`、`bowtie_smooth_profile.png` 和 `bowtie_edge_transition.png`。CsI 响应是平均能量沉积近似，不包含光学扩散、电子噪声、能量分辨率或散射再入射。逐像素先求使信号等于"中心水柱 + t0"参考的全补偿量，再乘 `UNDERCOMPENSATION_SCALE` 并加 t0；bowtie 只能衰减，若全补偿不可达则求解器下界取 0。图表在支持图形显示的环境中弹窗显示，同时保存为 PNG。Bowtie 距源位置可通过 `BOWTIE_DISTANCE_FROM_SOURCE_MM` 修改，系统示意图中的固定滤过位置仅作标记。

CSV 中 `al_filter_ray_path_mm` 是沿射线的等效材料路径长度；`bowtie_smooth_profile.csv` 的 `filter_exit_y_mm` 与 `smooth_spline_downstream_thickness_mm` 给出下游面实体轮廓坐标（配合距源 100 mm 的入口平面），`spline_ray_path_length_mm` 是按该轮廓求交得到的实际铝路径。加入制造平滑约束或考虑纵向锥束变化前，应先核实设备能谱和探测器响应参数，并审阅计算结果。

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
