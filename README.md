---
AIGC:
    Label: "1"
    ContentProducer: 001191440300708461136T1XGW3
    ProduceID: 51980ccfea6bbd76f15d82dd055bb5a6_6a78fe00f21211f1b78a525400de85a5
    ReservedCode1: ihXNVvlgVjuEgkHN6o/NfBMTm3Oj32Sk6f1O8RnTxNwXcsaXShD/rLo4KlagqmeyKlAOos/ZfAuWP4tAQjc3tbAhQR9RPV7py2oo5ozzvObbPcRlAEbGstnBfSSRf58J4RIdMBZ/KKa6zLvUAdjQwnacegjyUXI/oWeCVBr5Xxd3+fB4mGIHmH7f3O4=
    ContentPropagator: 001191440300708461136T1XGW3
    PropagateID: 51980ccfea6bbd76f15d82dd055bb5a6_6a78fe00f21211f1b78a525400de85a5
    ReservedCode2: ihXNVvlgVjuEgkHN6o/NfBMTm3Oj32Sk6f1O8RnTxNwXcsaXShD/rLo4KlagqmeyKlAOos/ZfAuWP4tAQjc3tbAhQR9RPV7py2oo5ozzvObbPcRlAEbGstnBfSSRf58J4RIdMBZ/KKa6zLvUAdjQwnacegjyUXI/oWeCVBr5Xxd3+fB4mGIHmH7f3O4=
---

# Gate 10 电子束打靶 X 射线成像仿真项目

电子束打靶产生韧致辐射 → 透过水圆柱模体 → 平板探测器记录沉积能量（edep）的最小可运行工程项目。

## 1. 环境

| 项 | 值 |
|---|---|
| 运行位置 | WSL2 `Ubuntu-22.04`，用户 `ldx` |
| Python | 3.10.12，虚拟环境 `/opt/opengate/venv` |
| 依赖 | opengate 10.1.2 / opengate-core 10.1.2 / gatetools 0.12.9 |
| Geant4 数据 | `/opt/opengate/venv/lib/python3.10/site-packages/opengate_core/geant4_data`（12 个数据集，2.2 GB） |
| 额外 Python 包 | numpy、matplotlib（预览图用，缺失时自动跳过） |

项目位于 WSL 原生目录 `/home/ldx/gate_project`（文件 I/O 比 `/mnt/c` 快，且属主为 ldx）；
Windows 侧 `output/gate_project` 为同源镜像，仅用于浏览。

## 2. 项目结构

```
gate_project/
├── xray_water_cylinder.py      # 主投影 edep 仿真
├── spectrum_simulate.py        # 第一阶段：近距能谱平面仿真，只写 ROOT
├── spectrum_analyze.py         # 第二阶段：读 ROOT，分箱/归一化/绘图
├── docs/plans/                 # 设计文档
├── results_quick/              # 电子打靶烟雾测试产物
└── README.md
```

每次运行产物目录结构一致：`config.json / edep.mhd / edep.raw / edep-samples.mhd.json / edep.npy / stats.json / edep_preview.png`。

## 3. 运行

在 WSL 内激活虚拟环境后执行（也可写成 `.sh` 由 `wsl -d Ubuntu-22.04 -u ldx -- bash xxx.sh` 调用，避免 PowerShell 引号转义问题）：

```bash
source /opt/opengate/venv/bin/activate
cd /home/ldx/gate_project        # 项目根目录（WSL 内 home）
```

### 场景 A：电子束打靶（完整物理链，默认配置）

常用参数在脚本开头的 `Config` 里改，也可以用命令行覆盖：

```bash
python3 xray_water_cylinder.py
python3 xray_water_cylinder.py --n 200000
python3 xray_water_cylinder.py --n 3000000000          # 超过单次上限时自动分批
python3 xray_water_cylinder.py --n 300 --max-per-run 100 --out results_chunk_test
```

脚本只保留电子打靶；真实成像把 `n_primaries` 提到 `1e7 ~ 1e8`。Geant4 单次 `BeamOn` 使用 32 位 `G4int`，本环境上限为 `2147483647`；超过后脚本会自动调用 OpenGate 的 split/merge 分批运行并合并 `edep`。`--max-per-run` 默认 0（使用平台上限），调小可强制分批或做测试。分批模式下 Qt 可视化会自动关闭。

### 场景 B：靶后近距能谱平面（空间能量通量谱）

近距能谱平面采用**两阶段、两个脚本**：`spectrum_simulate.py` 只做仿真，`spectrum_analyze.py` 只读 ROOT 做分析。近平面用严格同方位、同立体角代替远端探测器，放在滤片后、水模前，默认焦点后 100 mm。视场由近平面半张角直接定义（默认 `3.63946°`），**不再依赖主探测器的 `matrix × pixel_size_mm`**。

两个脚本都**拒绝命令行参数**：所有主要参数只在脚本开头的 `CONFIG` 字典中修改。

```bash
# 先在 spectrum_simulate.py 开头改 CONFIG，再运行第一阶段：
# 只生成 raw/plane_gamma.root、raw/config.json、raw/run_summary.json
python3 spectrum_simulate.py

# 先在 spectrum_analyze.py 开头改 CONFIG，再运行第二阶段：
# 读 ROOT，直接生成 report.md 和 figures/*.png
python3 spectrum_analyze.py
```

`spectrum_simulate.py` 的 `CONFIG` 包含电子数、线程、电子能量、SOD、近平面距离/半张角、分区数、能谱 bin、输出目录等；`spectrum_analyze.py` 的 `CONFIG` 包含输出目录和 16 合一能谱图的显示 bin 宽 `plot_bin_width_keV`。默认分区 4×4，能谱 0–120 keV / 2 keV，分区能谱图默认 6 keV/bin。改 bin 宽只需改 `CONFIG["plot_bin_width_keV"]`，例如 `2.0`、`4.0`、`6.0`、`10.0`。

产物目录：

```text
results_spectrum/
├── raw/                      # 第一阶段：唯一原始真相与必要元数据
│   ├── plane_gamma.root
│   ├── plane_gamma-near_plane_ps-metadata.json
│   ├── config.json
│   └── run_summary.json
├── report.md                 # 第二阶段：人类可读的文字结论
└── figures/                  # 第二阶段：人类可读的图表
    ├── fluence_position.png
    ├── energy_fluence_2d.png
    ├── spectra_by_position.png
    └── spectrum_total.png
```

不再生成 `npy`、`npz` 或分析用 `json` 中间格式。ROOT 是唯一原始输入；所有数字结论都由 `spectrum_analyze.py` 现场计算后直接写进 `report.md`，图表直接写入 `figures/`。默认在 PhaseSpaceActor 记录后用 KillActor 终止穿越粒子，避免后续在真空 world 中无效输运；要关闭该功能，在 `spectrum_simulate.py` 顶部把 `CONFIG["kill_after_plane"]` 改为 `False`。严格同立体角不会提高几何接受率，统计提升主要来自跳过水模/探测器吸收和直接计数穿越光子。

## 4. 参数表

`Config` 常改项如下（命令行可覆盖）：

| 字段 | 默认 | 说明 |
|---|---|---|
| `energy_keV` | 120 | 电子能量（keV） |
| `n_primaries` | 200000 | 原粒子数；超过上限自动分批 |
| `threads` | 4 | G4 线程数 |
| `sod_mm` | 2390 | 源-物体距离（mm） |
| `sdd_mm` | 3380 | 源-探测器距离（mm） |
| `phantom_radius_mm` | 100 | 水圆柱半径（mm） |
| `matrix` | 512 | 探测器矩阵（正方形） |
| `pixel_size_mm` | 0.8398 | 像素尺寸（mm） |
| `visu` | off | off / view / tracks，一般用 `--view` / `--tracks` |
| `output_dir` | `results/` | 输出目录（留空则用脚本目录下 `results`） |
| `max_primaries_per_run` | 0 | 单次上限；0 = 自动使用 Geant4 平台上限 |

靶材/靶角/靶尺寸、水模长度、探测器材料与厚度、0.8 mm 铝滤过、生产阈值、world 尺寸等
固定配置写在 `Config` 上方的常量里（`TARGET_*`、`PHANTOM_*`、`DETECTOR_*`、`AL_FILTER_*`、
`CUT_*`、`WORLD_SIZE_MM`），需要时再改。

## 5. 几何与坐标约定

- 光轴 = **+z**（源 → 模体 → 探测器），**原点为水圆柱中心** `(0, 0, 0)`。
- 靶面几何中心（等效 X 射线焦点）在 `z = -SOD`；电子源在其上游 30 mm 处 `(x, y, z) = (-30, 0, -SOD)`。
  电子束为 **0.7 mm 直径的圆盘束斑**，沿 **+x** 平行入射，**正打靶面几何中心**。靶体中心相对焦点沿面法线反向退半个靶厚，所以靶体中心的 `z` 略小于 `-SOD`，`x` 略大于 0。
- 靶面法线 `n = (-sinθ, 0, cosθ)`（θ 为 `TARGET_ANGLE_DEG`）：`n·(+x) = -sinθ < 0`，电子从 +z 面入射；`n·(+z) = cosθ > 0`，韧致辐射光子直接向 **+z** 半空间出射。靶面与电子束轴的夹角恰为 θ。
- 水圆柱轴沿 **y**（绕 x 轴旋转 90°），中心位于 `(0, 0, 0)`。
- 固定铝滤过层：0.8 mm Al 平板，法线沿 z，横向尺寸固定 **40 × 40 mm**（`AL_FILTER_SIDE_MM`），
  位于靶面焦点沿 +z 方向 **`AL_FILTER_Z_MM = 40 mm`** 处，即世界坐标 `z = 40 - SOD`（水模之前）；厚度仍由 `AL_FILTER_THICKNESS_MM` 给定。
- 探测器为 x-y 平面薄板，中心位于 `(0, 0, SDD - SOD)`，尺寸 `matrix × pixel` × `matrix × pixel` × 厚度。
- `SOD` / `SDD` 仍分别为靶面焦点→水模中心、靶面焦点→探测器的距离；放大率 = SDD / SOD；模体在探测器上的投影尺寸 = `2 × radius × SDD / SOD`，超出探测器平面时脚本会打印警告。

## 6. 输出与统计

`edep.mhd` 为 ITK 格式（x 变化最快，列优先），脚本内置解析器转成 numpy `(1, matrix, matrix)` 并另存 `edep.npy`。

单次运行与分批运行最终输出格式相同。分批时 OpenGate 会把各批结果合并到输出目录，并额外生成：

- `jobs/`：各批原始输出、事件计数和 manifest；
- `merged_from.json`：合并来源记录。

`stats.json` 关键字段：

| 字段 | 含义 |
|---|---|
| `coordinate_origin` | 固定为 `water_cylinder_center` |
| `run_mode` | `single` 或 `chunked` |
| `platform_max_primaries_per_run` / `max_primaries_per_run` | Geant4 平台上限 / 本次采用的上限 |
| `n_chunks` / `chunk_sizes` | 分批数与每批电子数；单次运行时为 1 和 `[n_primaries]` |
| `target_face_center_z_mm` | 靶面几何中心（焦点）的 z，固定为 `-SOD` |
| `target_center_x_mm` / `target_z_mm` / `target_normal` | 倾斜靶体中心坐标与面法线；靶体中心不在 `-SOD` |
| `water_cylinder_z_mm` / `detector_z_mm` | 水模与探测器的世界 z 坐标 |
| `aluminum_filter_offset_from_target_mm` | 铝滤过片相对靶面焦点的距离（40 mm） |
| `aluminum_filter_z_mm` | 铝滤过片在世界坐标中的 z（`40 - SOD`） |
| `total_edep_MeV` / `total_edep_J` | 全探测器沉积能量 |
| `MeV_per_primary` | 单原粒子平均沉积能量（产额指标） |
| `max_edep_MeV` | 单像素最大值 |
| `hit_pixels` / `hit_fraction` | 有信号像素数与占比 |
| `magnification` | SDD/SOD |

## 7. Qt 可视化（可选）

默认不开窗、不依赖 GPU；如需看几何或轨迹，用 Geant4 原生 Qt 窗口：

```bash
source /opt/opengate/venv/bin/activate
python3 xray_water_cylinder.py --view                  # 只看几何
python3 xray_water_cylinder.py --tracks --n 5          # 窗口打开期间发射粒子并显示轨迹
```

Gate 10 的 Qt 窗口没有 GATE 9 那种“点击发射”按钮；`--tracks` 会把
`/run/beamOn N` 追加到 `sim.visu_commands`（viewer 创建之后执行），
因此粒子和轨迹会在窗口开着时实时出现，关窗后脚本才继续跑完并保存 edep。
可视化时线程数会自动强制改成 1，`--tracks` 的粒子数上限为 100。
脚本已隐藏 world box 和默认坐标轴/文字标注，避免遮挡几何。

## 8. 性能与统计建议

| 配置 | 实测耗时 | 结论 |
|---|---|---|
| electron, 2e5 e-, 32×32×20 mm | 7.7 s | 总 edep 0.60 MeV，23/1024 像素有信号 |

- 韧致辐射光子产额量级约 `1e-2/电子`，且各向发射，只有小立体角进入探测器 → 成像通常需要 `n = 1e7 ~ 1e8`，可调 `threads` 并行加速。
- 探测器和模体均为大体素（mm 级），生产阈值默认 0.1 mm 足够；靶内必须用 `CUT_TARGET_MM = 0.005` 量级，否则低能韧致光子被截断、产额严重偏低。
- 0.8 mm Al 滤过对 120 keV 几乎透明（μ/ρ ≈ 0.015 cm²/g，透射 ≈ 99.7%），在低统计下看不出差异属正常；20 keV 时理论透射 ≈ 48%，已用它验证滤过片生效（实测 5.35 → 2.76 MeV，64×64×4 mm、2e5 光子）。
- 同一 Python 进程只能创建一个 `SimulationEngine`，多组参数请分进程运行或在 `sim.run()` 时使用 `start_new_process=True`。

## 9. 已知限制

- 只保留电子打靶这一种源；韧致谱由靶和物理列表决定，不在源端直接给能谱。
- 滤过层目前只有固定一片 0.8 mm Al、横向 40 × 40 mm（布喇格式/楔形补偿、bowtie 等未建模），位置在靶面焦点前方 40 mm。
- 仅记录沉积能量，未做光学串扰、闪烁体光产额与电子学噪声建模。
- CsI 探测器默认只记 `edep`，`dose`（Gy）接口已关闭，如需可改 `dose.dose.active = True`。
*（内容由AI生成，仅供参考）*
