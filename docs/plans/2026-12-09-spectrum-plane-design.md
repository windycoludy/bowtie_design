# 近距能谱平面设计

日期：2026-12-09

## 目标

当前从电子打靶开始，到了真实探测器位置的命中率极低，不适合先研究打靶产生的能谱及其空间分布。本设计新增两个脚本，在靶和滤片之后、水模之前放置一个近距测量平面，用严格相同的方位和立体角代替原探测器，记录穿越光子的能量和空间位置，输出各个空间区域的能量通量谱。

## 已确认决策

- 新功能拆成两个脚本：`spectrum_simulate.py` 负责第一阶段仿真，`spectrum_analyze.py` 负责第二阶段分析；不改动原 `xray_water_cylinder.py` 的 edep 投影流程。
- 第一阶段不写任何派生分析文件或图片；第二阶段只读 ROOT 生成分析产物。
- 新脚本复用原脚本中的几何常量、靶/源配置和工具函数，避免参数漂移。
- 近平面位于滤片后、水模前，焦点后 100 mm。
- 严格保持与原探测器相同的立体角和方位；不放大视场。
- 视场由近平面半张角直接定义（默认 `3.63946°`），不读取探测器 `matrix × pixel_size_mm`。
- 空间分区为 4×4。
- 默认电子能量仍为 120 keV；能谱范围 0–120 keV，2 keV/bin，共 60 箱。
- 强度定义为能量通量，即每个空间区域、每个能量箱内穿越光子的能量和，单位 MeV/electron。
- 100 MeV 仅作为验证时的可选测试能量，通过 `--energy-keV 100000` 指定；实际生产运行仍用 120 keV。
- 不做 gamma 源自检，直接用真实电子打靶验证。
- 默认在近平面记录后终止穿越粒子；可用 `--no-kill-after-plane` 关闭用于对比。

## 几何

复用当前焦点定义：靶面几何中心在 `(0, 0, -SOD)`，电子源在其上游 30 mm 处沿 +x 入射，铝滤片在焦点后 40 mm，尺寸 40×40 mm，厚度 0.8 mm。

视场标定：
- 原探测器对应的半张角约 `3.63946°`，作为新脚本默认值写入 `near_half_angle_deg`。
- 新脚本不再读取 `matrix` / `pixel_size_mm`；半张角就是视场参数。
- 需要改变视场时直接用 `--near-half-angle`，例如 `5°`。

近平面：
- 焦点后距离：100 mm，世界坐标 `z = -SOD + 100 mm`。
- 尺寸：`2 × near_distance × tan(near_half_angle_deg) ≈ 12.72 × 12.72 mm`。
- 法线沿 +z，中心在光轴上。
- 材料 G4_Galactic，厚度取 0.01 mm，仅用于记录穿越事件。
- 4×4 分区，每区约 3.18×3.18 mm。

## 实现路线

采用 `PhaseSpaceActor + 离线分箱`，严格拆成两个阶段。

### 第一阶段 `spectrum_simulate.py`

1. 构建只包含 world、target、ebeam、al_filter 和 near_plane 的仿真；不构建水模、CsI 探测器和 DoseActor。
2. 给 near_plane 挂 `PhaseSpaceActor`：
   - `steps_to_store = "entering"`
   - attributes 至少包含 `ParticleName`、`KineticEnergy`、`Position`、`Direction`、`EventID`
   - 输出 `plane_gamma.root`
3. 默认给同一 near_plane 挂 `KillActor`，`priority = 200`（PhaseSpaceActor 为 100），保证先记录再终止粒子。
4. 只写 `raw/plane_gamma.root`、`raw/plane_gamma-near_plane_ps-metadata.json`、`raw/config.json` 和 `raw/run_summary.json`。

### 第二阶段 `spectrum_analyze.py`

1. 读取合并后的 ROOT，筛选 `gamma`。
2. 按 `Position` 在近平面上的 x/y 落入 4×4 区域。
3. 按 `KineticEnergy` 落入 0–120 keV / 2 keV 的 60 个能量箱。
4. 每个区域、每个能量箱累加光子能量，再除以 `n_primaries`，得到单位 MeV/e⁻ 的能量通量谱。
5. 直接写人类可读的 `report.md` 和 `figures/*.png`，不写 npy/npz 或分析 JSON。

## 数据与输出

目录结构：

```text
<out>/
├── raw/
│   ├── plane_gamma.root
│   ├── plane_gamma-near_plane_ps-metadata.json
│   ├── config.json
│   └── run_summary.json
├── report.md
└── figures/
    ├── fluence_position.png
    ├── energy_fluence_2d.png
    ├── spectra_by_position.png
    └── spectrum_total.png
```

- `plane_gamma.root`：PhaseSpaceActor 原始穿越事件，是唯一原始真相。
- `report.md`：直接由 ROOT 计算得到的文字结论，包括计数、产额、通量表、统计诊断和图表链接。
- `figures/*.png`：4×4 通量热图、探测平面 128×128 能量通量二维图、分区能谱和总能谱，是最终可视化产物。二维能量通量图用标准函数 `matplotlib.axes.Axes.hist2d(x, y, bins=128, weights=energy_per_e)` 直接生成，横轴 X(mm)、纵轴 Y(mm)，颜色单位 MeV/e⁻/bin；不手工计算 bin edges，也不单独落盘中间直方图。

不生成 `npy`、`npz` 或分析 JSON。它们还需要再次用代码转换，不是用户需要的最终产物。计数可作为内部诊断，但不作为主“强度”定义。

## 运行与分批

第一阶段脚本复用原脚本的自动分批逻辑：
- `CONFIG["n_primaries"]` 超过 Geant4 单次 BeamOn 上限时，使用 OpenGate split/merge 分批。
- 每批输出 ROOT，合并后再统一分箱。
- 保留 `CONFIG["max_primaries_per_run"]` 用于强制分批和测试。
- `CONFIG["energy_keV"]` 默认 120，仅验证时可设为 100000。
- 所有参数只在脚本开头的 `CONFIG` 中修改，脚本不接受命令行参数。

## 验证

只做真实电子打靶验证，不做 gamma 自检：

1. 几何自检：近平面位置、尺寸、4×4 区域边界、能量 bin edges 正确。
2. 小 n 短跑：确认输出形状为 `(4, 4, 60)` 和 `(4, 4)`，文件齐全。
3. 强制分批测试：用较小的 `CONFIG["max_primaries_per_run"]` 验证分批后 ROOT 合并和分箱结果一致。
4. 高能量验证：可选把 `CONFIG["energy_keV"]` 改为 100000 短跑，确认统计显著上升；该结果只用于测试，不作为默认生产配置。

## 非目标

- 不修改现有 edep 投影流程。
- 不加入水模透射后的能谱。
- 不引入放大立体角模式。
- 不追踪光学光子。
- 不写自定义 C++ actor。
