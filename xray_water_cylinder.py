#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
电子束打靶 → X 射线投影仿真（Gate 10 / Geant4）
=================================================
模拟内容
  1. 光子源：加载统一能谱 .dat（xcist 同款，keV + 相对强度），
     以 GenericSource 的 spectrum_discrete 方式按能量抽样
  2. 发射模型：焦点处直径 0.8 mm 的圆形发射窗口（点源近似），方向在朝 +Z 的前向锥内
     均匀抽样（iso + theta），锥半张角 = atan(探测器半对角 / SDD)，恰好覆盖探测器
  3. 水圆柱模体：圆柱轴沿 y（垂直于光轴），受 SOD 控制
  4. 平板探测器：SOD / SDD 控制距离，像素尺寸与矩阵大小可配
  5. 固定滤过已包含在第一阶段能谱中（避免二次滤过）；本阶段按 use_bowtie
     开关决定是否加载 bowtie 滤过片（STL），上游面距源 100 mm
  6. 记录沉积能量：DoseActor 输出每个探测器像素内的能量沉积（MeV）

输出（只有一种数据格式）
  edep.mhd + edep.raw : DoseActor 原生的 MetaImage 格式（mhd 头部 + raw 数据，二者共同
                        构成一份数据)，即探测器像素沉积能量图；不另存 npy/json 中间文件
  edep_preview.png    : 同一份沉积能量的预览图（图表产物）

坐标系约定（右手系，单位在内部统一换算到 mm）
  +z : 系统光轴，源 → 探测器方向（X 射线出射方向）
  +x : 电子束入射方向（垂直于光轴）
  +y : 竖直方向（水模圆柱轴）
  原点 : 水圆柱中心；靶面几何中心（焦点）在 z = -SOD，探测器在 z = SDD - SOD

参数配置
  常改参数在下方 Config 数据类中，可用命令行覆盖
  （--n / --threads / --out / --max-per-run）。
  固定配置（靶、材料、滤过、阈值等）在 Config 上方的常量区。
  用法：python xray_water_cylinder.py
        python xray_water_cylinder.py --view
  --n 超过 Geant4 单次 BeamOn 上限时自动分批，并用 OpenGate split/merge 合并结果。
  快速验证用 --view（打开窗口发射少量粒子看轨迹）。
"""

from __future__ import annotations

import os
import re
import shutil
import sys
import time
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation as Rot

# Geant4 Qt 可视化在 WSLg 下的平台设置：Qt6 打包版自带 wayland 插件不完整
# （缺 xdg-shell，且 xkb 不可用），必须强制走 X11(xcb)，否则窗口是黑屏。
# 这里用赋值而不是 setdefault：即使终端里预设了 QT_QPA_PLATFORM=wayland 也覆盖掉。
# 必须在 opengate_core 加载 Qt 之前设置，故放在 import opengate 之前。
os.environ["QT_QPA_PLATFORM"] = "xcb"

# WSLg 下 Qt 默认走 GLX 时 OpenGL 视口是全黑的；强制用软件渲染 + xcb 的 EGL 后端。
os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"
os.environ["QT_XCB_GL_INTEGRATION"] = "xcb_egl"

# WSL 没有系统 fontconfig / 字体，Qt 窗口会把文字画成方框。
# 用项目自带的 fonts.conf（指向 Windows 字体 + matplotlib 的 DejaVu）。
# 同样强制赋值，避免终端里残留的错误 FONTCONFIG_FILE。
_fonts_conf = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts.conf")
if os.path.exists(_fonts_conf):
    os.environ["FONTCONFIG_FILE"] = _fonts_conf

import opengate as gate
import opengate_core as gate_core

# ----------------------------------------------------------------------------
# 物理常量
# ----------------------------------------------------------------------------
mm = gate.g4_units.mm
deg = gate.g4_units.deg
keV = gate.g4_units.keV
MeV = gate.g4_units.MeV
s = gate.g4_units.s


def platform_max_primaries_per_run() -> int:
    """单次 Geant4 BeamOn() 能接收的最大事件数（G4int 上限）。"""
    return int(gate_core.GateSourceManager.GetPlatformMaxPrimariesPerRun())


# ----------------------------------------------------------------------------
# 固定配置：这些一般不改，要改直接改下面的常量
# ----------------------------------------------------------------------------
TARGET_MATERIAL = "G4_W"
TARGET_ANGLE_DEG = 12.0
TARGET_SIZE_MM = (15.0, 15.0, 5)     # 靶面横向(x) × 靶面纵向(y) × 厚度(z)，局部坐标，单位 mm
SOURCE_TO_TARGET_MM = 30.0
ELECTRON_SPOT_MM = 0.7                # 电子束斑直径，平行束（第一阶段用）
FOCAL_SPOT_MM = 0.8                    # 第二阶段光子源圆形发射窗口直径（0.8 mm 点源）

PHANTOM_MATERIAL = "G4_WATER"
PHANTOM_LENGTH_MM = 200.0

DETECTOR_MATERIAL = "G4_CESIUM_IODIDE"
DETECTOR_THICKNESS_MM = 0.6

AL_FILTER_MATERIAL = "G4_Al"
AL_FILTER_THICKNESS_MM = 0.8
AL_FILTER_Z_MM = 40.0                 # 滤过片相对靶面焦点沿 +z 方向 40 mm（靶前方）
AL_FILTER_SIDE_MM = 40.0              # 滤过片横向尺寸固定 40 × 40 mm

# Bowtie 滤过片（STL tessellated 体）：前表面距源 100 mm，铝材质
BOWTIE_MATERIAL = "G4_Al"
BOWTIE_FRONT_DISTANCE_MM = 100.0

CUT_TARGET_MM = 0.005
CUT_DEFAULT_MM = 0.1
WORLD_SIZE_MM = 6000.0


# ----------------------------------------------------------------------------
# 参数：只保留经常需要改的项
# ----------------------------------------------------------------------------
@dataclass
class Config:
    energy_keV: float = 100.0
    n_primaries: int = 200_0000000
    threads: int = 7
    sod_mm: float = 2390.0
    sdd_mm: float = 3380.0
    phantom_radius_mm: float = 100.0
    matrix: int = 512               # 探测器矩阵（正方形）
    pixel_size_mm: float = 0.8398
    visu: str = "off"               # off | view
    output_dir: str = "200mm_withbowtie"
    spectrum_file: str = "spec_100kev/tungsten_tar12_al0.8_100kV.dat"  # 统一能谱（靶角+固有过滤+kVp）
    use_bowtie: bool = True   # False = 不建 bowtie 体积，做无滤过对照
    bowtie_file: str = "bowtie_sim_guide/bowtie_gate_z_L40mm.stl"  # export_bowtie_stl.py 的直接产物
    max_primaries_per_run: int = 0  # 0 = 使用平台上限；调小可强制分批

    def validate(self) -> None:
        if self.max_primaries_per_run < 0:
            raise ValueError("max_primaries_per_run 不能为负数")
        if self.n_primaries < 0:
            raise ValueError("n_primaries 不能为负数")
        if self.visu not in ("off", "view"):
            raise ValueError("visu 只能是 off / view")
        if self.sdd_mm <= self.sod_mm:
            raise ValueError("SDD 必须大于 SOD（探测器在水模之后）")

        fov = self.matrix * self.pixel_size_mm
        projected = 2.0 * self.phantom_radius_mm * self.sdd_mm / self.sod_mm
        if projected > fov:
            print(f"[warn] 水模投影 {projected:.1f} mm 超出探测器视野 {fov:.1f} mm，"
                  "调大 Config.matrix 或 pixel_size_mm", flush=True)
        if self.n_primaries < 1_000_000:
            print(f"[note] 打靶模式产额很低，n={self.n_primaries} 统计会很差；"
                  "可先把 --n 调大", flush=True)


def _target_geometry(cfg: "Config") -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """返回 (旋转矩阵, 靶面法线, 靶面中心, 靶体中心)，长度单位均为 mm。

    靶面几何中心（等效 X 射线焦点）固定在 (0, 0, -SOD)；靶体中心相对它
    沿 -n 退回半个靶厚，使电子束从 30 mm 上游正打靶面中心。
    """
    rot = Rot.from_euler("y", -TARGET_ANGLE_DEG, degrees=True)
    normal = rot.apply([0.0, 0.0, 1.0])
    face_center = np.array([0.0, 0.0, -cfg.sod_mm], dtype=float)
    body_center = face_center - (TARGET_SIZE_MM[2] / 2.0) * normal
    return rot.as_matrix(), normal, face_center, body_center


def plan_chunks(total: int, max_per_run: int) -> list[int]:
    """把总粒子数尽量均匀拆成每批不超过 max_per_run 的整数列表。"""
    if total <= 0:
        return [0]
    if max_per_run < 1:
        raise ValueError("max_per_run 必须 >= 1")
    if total <= max_per_run:
        return [total]
    n_chunks = (total + max_per_run - 1) // max_per_run
    base, remainder = divmod(total, n_chunks)
    return [base + 1] * remainder + [base] * (n_chunks - remainder)


def clean_chunk_outputs(out_dir: str) -> None:
    """分批运行前清理本脚本可能产生的旧结果，避免 merge 拒绝已有文件。"""
    campaign_dir = os.path.join(out_dir, "jobs")
    if os.path.isdir(campaign_dir):
        shutil.rmtree(campaign_dir)
    stale = (
        "edep.mhd", "edep.raw", "edep-samples.mhd.json", "merged_from.json",
        "edep_preview.png",
    )
    for name in stale:
        path = os.path.join(out_dir, name)
        if os.path.exists(path):
            os.remove(path)


# ----------------------------------------------------------------------------
# 探测器朝向说明
# ----------------------------------------------------------------------------
# 探测器是垂直于光轴的平板：面法线沿 z，像素平面为 x-y。
#   Box size = [matrix*pixel, matrix*pixel, thickness]  → x 方向宽、y 方向高


# ----------------------------------------------------------------------------
# 外部能谱加载（GATE 的 spectrum_discrete 方式）
# ----------------------------------------------------------------------------
def _load_spectrum(path: str) -> tuple[np.ndarray, np.ndarray]:
    """读取统一能谱（xcist .dat），返回 (energies_MeV, weights)。

    统一格式：第 1 行空，第 2 行是 bin 数，之后每行 ``能量keV,相对强度``，
    末行可选靶角。与 xcist 共用同一份文件，不再支持旧的 MeV 两列 txt。

    GATE GenericSource 的 ``energy.type = "spectrum_discrete"`` 需要离散能量
    ``spectrum_energies``（MeV）与对应权重 ``spectrum_weights``；权重由 GATE
    内部按 CDF 归一化，无需手工归一。
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"找不到能谱文件：{path}")

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    if len(lines) < 2 or not lines[0].isdigit() or "," not in lines[1]:
        raise ValueError(
            f"能谱格式不正确：{path}\n"
            "需要统一格式（第 1 行空，第 2 行 bin 数，之后每行 能量keV,相对强度）")

    n_bins = int(lines[0])
    rows = [ln.split(",") for ln in lines[1:1 + n_bins]]
    if len(rows) != n_bins:
        raise ValueError(f"能谱 bin 数不符：声明 {n_bins}，实际 {len(rows)}（{path}）")
    energies_keV = np.array([float(r[0]) for r in rows], dtype=float)
    weights = np.array([float(r[1]) for r in rows], dtype=float)
    print(f"[能谱] {n_bins} bins，{energies_keV.min():g}–{energies_keV.max():g} keV"
          f"（{os.path.basename(path)}）", flush=True)
    return energies_keV * 1e-3 * MeV, weights


# ----------------------------------------------------------------------------
# 仿真构建
# ----------------------------------------------------------------------------
def build_simulation(cfg: Config, out_dir: str) -> gate.Simulation:
    sim = gate.Simulation()
    sim.verbose_level = "WARNING"
    sim.number_of_threads = int(cfg.threads)
    sim.output_dir = out_dir

    # --- 世界 -------------------------------------------------------------
    sim.world.size = [WORLD_SIZE_MM * mm] * 3
    sim.world.material = "G4_Galactic"

    # 焦点（等效 X 射线源点）固定在 z = -SOD；本阶段只做光子输运，
    # 电子打靶与钨靶已在第一阶段完成，因此不再建靶。
    _, _, target_face_center, _ = _target_geometry(cfg)

    # --- 源：外部能谱光子点源 --------------------------------------------
    # 能谱与 xcist 共用同一份统一格式 .dat（keV + 相对强度），_load_spectrum 自动识别。
    # GATE 加载外部能谱的标准做法：energy.type = "spectrum_discrete"，
    # 把 np.loadtxt 读出的两列分别赋给 spectrum_energies / spectrum_weights。
    energies_MeV, weights = _load_spectrum(cfg.spectrum_file)
    src = sim.add_source("GenericSource", "xray_spectrum")
    src.particle = "gamma"
    src.energy.type = "spectrum_discrete"
    src.energy.spectrum_energies = energies_MeV
    src.energy.spectrum_weights = weights
    # 圆形发射窗口（直径 0.8 mm，点源近似）：在焦点处 x-y 平面圆面内均匀布点。
    src.position.type = "disc"
    src.position.radius = (FOCAL_SPOT_MM / 2.0) * mm
    src.position.translation = (target_face_center * mm).tolist()
    # 前向锥：半张角 α = atan(探测器半对角 / SDD)，恰好覆盖整个探测器。
    # GATE 的 iso 方向约定 z = -cosθ（θ=0 指向 -Z），故朝 +Z 需 θ∈[180°-α, 180°]。
    detector_side_mm = cfg.matrix * cfg.pixel_size_mm
    half_diagonal_mm = 0.5 * detector_side_mm * np.sqrt(2.0)
    theta_max_deg = float(np.degrees(np.arctan(half_diagonal_mm / cfg.sdd_mm)))
    src.direction.type = "iso"
    src.direction.theta = [(180.0 - theta_max_deg) * deg, 180.0 * deg]
    src.direction.phi = [0.0, 360.0 * deg]
    src.number_of_primaries = int(cfg.n_primaries)

    # --- Bowtie 滤过片：STL tessellated 体（由 cfg.use_bowtie 控制）--------
    # STL 本地坐标（mm）：上游面 Z=0、+Z 指向探测器；横向 X∈±8.55，
    # 挤出 Y∈±20；厚度沿 +Z 为 1–34.5 mm（中心薄、边缘厚）。
    # origin_at_cog=False：不做重心平移，本地原点即上游面中心；
    # translation 把本地原点放到 z = -SOD + 100 mm，即前表面距源 100 mm。
    # 关闭时整段跳过，世界内只剩水模与探测器，用于加/不加滤过的对照仿真。
    if cfg.use_bowtie:
        bowtie = sim.add_volume("Tesselated", "bowtie")
        bowtie.file_name = cfg.bowtie_file
        bowtie.material = BOWTIE_MATERIAL
        bowtie.origin_at_cog = False
        bowtie.translation = [0, 0, (float(target_face_center[2])
                                     + BOWTIE_FRONT_DISTANCE_MM) * mm]
        bowtie.mother = "world"

    # --- 水圆柱模体：轴沿 y，中心在原点 ------------------------------------
    phantom = sim.add_volume("Tubs", "water_cylinder")
    phantom.rmin = 0
    phantom.rmax = cfg.phantom_radius_mm * mm
    phantom.dz = PHANTOM_LENGTH_MM * mm / 2.0      # Geant4 Tubs：dz 为半高
    phantom.material = PHANTOM_MATERIAL
    phantom.translation = [0, 0, 0]
    phantom.rotation = Rot.from_euler("x", 90, degrees=True).as_matrix()  # 圆柱轴 z → y
    phantom.mother = "world"

    # 说明：固定铝滤过片放在第一阶段（能谱仿真）中，本阶段能谱已含滤过，
    # 因此不再重复插入铝板，避免二次滤过。

    # --- 平板探测器 --------------------------------------------------------
    det_width = cfg.matrix * cfg.pixel_size_mm * mm
    det_thick = DETECTOR_THICKNESS_MM * mm

    detector = sim.add_volume("Box", "detector")
    detector.size = [det_width, det_width, det_thick]
    detector.material = DETECTOR_MATERIAL
    detector.translation = [0, 0, (cfg.sdd_mm - cfg.sod_mm) * mm]
    detector.mother = "world"

    # --- Qt 可视化：给部件上色、标出源位置 --------------------------------
    # 官方文档：GenericSource.visualization 只在 visu_type="qt" + 单线程下生效。
    if cfg.visu != "off":
        # 隐藏 world box：color 第 4 个分量是可见性/透明度，0 = 不画。
        sim.world.color = [1.0, 1.0, 1.0, 0.0]
        visu_colors = {
            "water_cylinder": [0.20, 0.55, 0.95, 0.55],  # 水模：半透明蓝
            "detector": [0.95, 0.75, 0.15, 1.00],        # 探测器：黄
            "bowtie": [0.90, 0.45, 0.10, 1.00],          # bowtie：橙
        }
        volumes = sim.volume_manager.volumes
        for name, color in visu_colors.items():
            if name in volumes:
                volumes[name].color = color
        src.visualization.count = 500
        src.visualization.color = "red"
        src.visualization.size = 4
        # 源位置标记球：r=5 mm 红色，便于在 6 m world 里一眼找到发射点。
        # 仅可视化时添加；球内为真空（同 world 材料），对光子输运无影响。
        marker = sim.add_volume("Sphere", "source_marker")
        marker.rmin = 0
        marker.rmax = 5.0 * mm
        marker.material = "G4_Galactic"
        marker.translation = (target_face_center * mm).tolist()
        marker.color = [1.0, 0.0, 0.0, 1.0]
        marker.mother = "world"

    # --- 沉积能量记录 ------------------------------------------------------
    dose = sim.add_actor("DoseActor", "detector_edep")
    dose.attached_to = "detector"
    dose.size = [int(cfg.matrix), int(cfg.matrix), 1]
    dose.spacing = [cfg.pixel_size_mm * mm, cfg.pixel_size_mm * mm, DETECTOR_THICKNESS_MM * mm]
    dose.edep.active = True
    dose.dose.active = False        # 只需能量沉积，不算剂量（Gy）
    dose.counts.active = False
    dose.edep.output_filename = "edep.mhd"
    # edep 单位：MeV（Gate DoseActor 默认）

    # --- 物理 --------------------------------------------------------------
    pm = sim.physics_manager
    pm.physics_list_name = "G4EmLivermorePhysics"    # 低能光子输运

    # 生产阈值：本阶段只有光子输运（无靶），按默认 cut 设置各体积的二次粒子产生阈值。
    cut_default = CUT_DEFAULT_MM * mm
    try:
        cut_volumes = ["world", "water_cylinder", "detector"]
        if cfg.use_bowtie:
            cut_volumes.append("bowtie")
        for vol in cut_volumes:
            for particle in ("e-", "gamma", "e+"):
                pm.set_production_cut(vol, particle, cut_default)
    except Exception as exc:      # 不同小版本接口差异时降级为默认 cut
        print(f"[warn] 设置生产阈值失败，使用默认值：{exc}", flush=True)

    return sim


# ----------------------------------------------------------------------------
# MHD 读取（ITK 元数据头 + 原始二进制，无额外依赖）
# ----------------------------------------------------------------------------
_DTYPE_MAP = {
    "MET_FLOAT": np.float32,
    "MET_DOUBLE": np.float64,
    "MET_SHORT": np.int16,
    "MET_USHORT": np.uint16,
    "MET_INT": np.int32,
    "MET_UINT": np.uint32,
    "MET_CHAR": np.int8,
    "MET_UCHAR": np.uint8,
}


def read_mhd(mhd_path: str) -> tuple[np.ndarray, dict]:
    """读取 .mhd/.raw，返回 (array, meta)；array 形状为 (nz, ny, nx)。"""
    with open(mhd_path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()

    def grab(key: str, default=None):
        m = re.search(rf"^{key}\s*=\s*(.+?)$", text, flags=re.MULTILINE)
        return m.group(1).strip() if m else default

    dims = [int(v) for v in grab("DimSize", "1 1 1").split()]
    dims = (dims + [1, 1])[:3]
    spacing = [float(v) for v in grab("ElementSpacing", "1 1 1").split()]
    dtype = _DTYPE_MAP[grab("ElementType", "MET_FLOAT").upper()]
    msb = grab("ElementByteOrderMSB", "False").lower().startswith("true")
    data_file = grab("ElementDataFile", "")
    if not os.path.isabs(data_file):
        data_file = os.path.join(os.path.dirname(os.path.abspath(mhd_path)), data_file)

    raw = np.fromfile(data_file, dtype=np.dtype(dtype).newbyteorder(">" if msb else "<"))
    nx, ny, nz = dims
    # ITK 为列优先（x 变化最快）存储：先按 (nx, ny, nz) 重排，再转成 numpy 的 (nz, ny, nx)
    arr = raw.reshape((nx, ny, nz)).transpose(2, 1, 0)
    meta = {
        "dim_size": dims,
        "spacing_mm": spacing,
        "element_type": grab("ElementType"),
        "data_file": data_file,
    }
    return arr, meta


# ----------------------------------------------------------------------------
# 结果汇总
# ----------------------------------------------------------------------------
def summarize(edep_zyx: np.ndarray, cfg: Config, elapsed: float) -> dict:
    """edep_zyx: (1, matrix, matrix) 单位 MeV；只汇总终端打印需要的量。"""
    plane = np.squeeze(edep_zyx)
    total_mev = float(plane.sum())
    nz = int(np.count_nonzero(plane))
    return {
        "elapsed_s": round(elapsed, 1),
        "total_edep_MeV": total_mev,
        "total_edep_J": total_mev * 1.602176634e-13,
        "MeV_per_primary": total_mev / max(cfg.n_primaries, 1),
        "max_edep_MeV": float(plane.max()),
        "hit_pixels": nz,
        "hit_fraction": nz / plane.size,
    }


def save_preview(plane: np.ndarray, path: str) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 5.4), dpi=130)
        im = ax.imshow(plane, cmap="inferno", origin="lower")
        ax.set_xlabel("u (x, pixel)")
        ax.set_ylabel("v (y, pixel)")
        ax.set_title("Detector energy deposition (MeV)")
        fig.colorbar(im, ax=ax, shrink=0.85)
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)
        return True
    except Exception as exc:
        print(f"[warn] 预览图保存失败：{exc}", flush=True)
        return False


# ----------------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------------
def parse_args(argv=None) -> Config:
    """命令行覆盖 Config 中的常用项。"""
    import argparse

    p = argparse.ArgumentParser(description="Gate 10 锥束 X 射线成像仿真")
    p.add_argument("--view", action="store_true",
                   help="打开 Qt 窗口，发射几十个粒子并显示轨迹（opengate 推荐用法）")
    p.add_argument("--n", type=int, default=None, help="光子数（普通仿真模式的事件数）")
    p.add_argument("--threads", type=int, default=None, help="线程数（可视化时强制为 1）")
    p.add_argument("--out", default=None, help="结果输出目录")
    p.add_argument("--spectrum", default=None,
                   help="统一能谱 .dat 路径（默认 spec_100kev/tungsten_tar12_al0.8_100kV.dat）")
    p.add_argument("--no-bowtie", dest="use_bowtie", action="store_false",
                   help="不加载 bowtie 滤过片，做无滤过对照（默认启用）")
    p.add_argument("--max-per-run", type=int, default=None,
                   help="单次 BeamOn 的粒子数上限；默认 Geant4 G4int 上限。"
                        "超过时自动分批并用 OpenGate 合并结果")
    a = p.parse_args(argv)

    cfg = Config()
    if a.view:
        cfg.visu = "view"
        if a.n is None:
            cfg.n_primaries = 30
        if a.out is None:
            cfg.output_dir = "view_output"   # 避免覆盖真实的 200mm 结果
    if a.n is not None:
        cfg.n_primaries = a.n
    if a.threads is not None:
        cfg.threads = a.threads
    if a.out:
        cfg.output_dir = a.out
    if a.spectrum:
        cfg.spectrum_file = a.spectrum
    if not a.use_bowtie:
        cfg.use_bowtie = False
        if a.out is None:
            cfg.output_dir = "200mm_nobowtie"   # 避免覆盖有 bowtie 的结果
    if a.max_per_run is not None:
        cfg.max_primaries_per_run = a.max_per_run
    return cfg


def _after_run_hook(engine) -> None:
    """事件跑完后刷新视图并停留，让累积的轨迹可见。

    opengate 的 visu_commands 里的 flush 发生在事件之前；事件跑完后如果不
    再 flush，轨迹只画在缓冲区里看不到。这里在 run 结束后 flush 并停留等待回车。
    """
    mgr = getattr(engine, "g4_ui", None)
    if mgr is not None:
        mgr.ApplyCommand("/vis/viewer/flush")
    print("\n轨迹已绘制：查看窗口后按回车结束并保存结果...", flush=True)
    try:
        input()
    except EOFError:
        pass


def main() -> int:
    cfg = parse_args()
    cfg.validate()

    platform_limit = platform_max_primaries_per_run()
    requested_limit = cfg.max_primaries_per_run
    if requested_limit <= 0:
        max_per_run = platform_limit
    else:
        max_per_run = min(requested_limit, platform_limit)
        if requested_limit > platform_limit:
            print(f"[warn] --max-per-run {requested_limit:,} 超过平台上限 "
                  f"{platform_limit:,}，已按平台上限截断。", flush=True)
    if max_per_run < 1:
        raise ValueError("max_per_run 必须 >= 1")

    chunk_sizes = plan_chunks(cfg.n_primaries, max_per_run)
    chunked = len(chunk_sizes) > 1
    if chunked and cfg.visu != "off":
        print("[warn] 超过单次上限时自动分批，分批模式不支持 Qt 可视化；"
              "已关闭可视化。", flush=True)
        cfg.visu = "off"

    _, _, source_center, _ = _target_geometry(cfg)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    if not os.path.isabs(cfg.spectrum_file):
        cfg.spectrum_file = os.path.join(script_dir, cfg.spectrum_file)
    if cfg.use_bowtie and not os.path.isabs(cfg.bowtie_file):
        cfg.bowtie_file = os.path.join(script_dir, cfg.bowtie_file)
    out_dir = cfg.output_dir or os.path.join(script_dir, "results")
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    cfg.output_dir = out_dir

    spec_energies, spec_weights = _load_spectrum(cfg.spectrum_file)
    detector_side_mm = cfg.matrix * cfg.pixel_size_mm
    half_diagonal_mm = 0.5 * detector_side_mm * np.sqrt(2.0)
    theta_max_deg = float(np.degrees(np.arctan(half_diagonal_mm / cfg.sdd_mm)))

    print("=" * 72, flush=True)
    print(f"源：外部能谱光子源 × {cfg.n_primaries:,}（{cfg.energy_keV:g} keV 命名）"
          f"；能谱 {spec_energies.size} bins，"
          f"{spec_energies.min()*1000:.1f}–{spec_energies.max()*1000:.1f} keV", flush=True)
    print(f"能谱文件：{cfg.spectrum_file}", flush=True)
    if chunked:
        print(f"分批：单次上限 {max_per_run:,}，拆为 {len(chunk_sizes)} 批："
              f"{', '.join(f'{n:,}' for n in chunk_sizes)}；"
              "使用 OpenGate split/merge 自动合并。", flush=True)
    else:
        print(f"运行：单次 BeamOn（上限 {max_per_run:,}）", flush=True)
    print(f"发射：直径 {FOCAL_SPOT_MM:g} mm 圆形窗口（点源近似）位于焦点 "
          f"z = {source_center[2]:g} mm；前向锥 θ∈[{180.0 - theta_max_deg:.3f}°,180°]，"
          f"半张角 {theta_max_deg:.3f}°（覆盖探测器半对角 "
          f"{half_diagonal_mm:.1f} mm @ SDD {cfg.sdd_mm:g} mm）", flush=True)
    print(f"几何：SOD {cfg.sod_mm} mm / SDD {cfg.sdd_mm} mm / 放大率 "
          f"{cfg.sdd_mm / cfg.sod_mm:.2f}×；水模中心为原点"
          f"（源 z = {source_center[2]:g} mm，探测器 z = {cfg.sdd_mm - cfg.sod_mm:g} mm）",
          flush=True)
    print(f"模体：水圆柱 r={cfg.phantom_radius_mm} mm / 长 {PHANTOM_LENGTH_MM} mm，"
          "中心在 (0, 0, 0)", flush=True)
    print("滤过：固定铝滤过已包含在第一阶段能谱中", flush=True)
    if cfg.use_bowtie:
        print(f"bowtie：已启用 {os.path.basename(cfg.bowtie_file)}，前表面 z = "
              f"{source_center[2] + BOWTIE_FRONT_DISTANCE_MM:g} mm"
              f"（距源 {BOWTIE_FRONT_DISTANCE_MM:g} mm），{BOWTIE_MATERIAL}", flush=True)
    else:
        print("bowtie：未启用（无滤过对照）", flush=True)
    print(f"探测器：{cfg.matrix}×{cfg.matrix} 像素 × {cfg.pixel_size_mm} mm "
          f"= {cfg.matrix * cfg.pixel_size_mm:.1f}×{cfg.matrix * cfg.pixel_size_mm:.1f} mm，"
          f"{DETECTOR_MATERIAL} {DETECTOR_THICKNESS_MM} mm", flush=True)
    print(f"输出：{out_dir}", flush=True)
    print("=" * 72, flush=True)

    # Gate/Geant4 的源可视化不支持多线程，开可视化时强制单线程
    if cfg.visu != "off" and cfg.threads != 1:
        print(f"提示：启用可视化时线程数由 {cfg.threads} 强制改为 1"
              "（Geant4 源可视化不支持多线程）。", flush=True)
        cfg.threads = 1

    sim = build_simulation(cfg, out_dir)

    # --- Geant4 原生 Qt 可视化（可选） -------------------------------------
    if cfg.visu != "off":
        sim.visu = True
        sim.visu_type = "qt"
        # 去掉 Geant4 默认加的坐标轴和 X/Y/Z 文字标注。
        sim.visu_commands = [
            c for c in sim.visu_commands
            if not c.startswith("/vis/scene/add/axes")
            and not c.startswith("/vis/scene/add/text")
        ]
        print("可视化：Qt（已隐藏 world box 和坐标轴）", flush=True)

        # opengate 推荐用法：轨迹靠 visu_commands 开启；发射由正常 sim.run() 完成。
        # 事件跑完后在 user_hook_after_run 里 flush + 停留，才能看到累积的轨迹。
        sim.visu_commands = list(sim.visu_commands) + [
            "/vis/scene/endOfEventAction accumulate",
            # 只画 gamma：次级电子在水模/探测器内部起步，混进来会让人误判轨迹起点
            "/vis/filtering/trajectories/create/particleFilter",
            "/vis/filtering/trajectories/particleFilter-0/add gamma",
            "/vis/scene/add/trajectories smooth",
        ]
        # 用红色点云标出源位置（焦点处 0.8 mm 窗口），便于确认轨迹起点
        src_obj = sim.source_manager.sources.get("xray_spectrum")
        if src_obj is not None:
            try:
                src_obj.visualization.count = 500
                src_obj.visualization.color = "red"
                src_obj.visualization.size = 5
            except Exception as exc:
                print(f"[warn] 源位置标记设置失败：{exc}", flush=True)
        sim.user_hook_after_run = _after_run_hook
        print(f"\n可视化：跑 {cfg.n_primaries} 个事件并累积轨迹；"
              "跑完后窗口保持打开，按回车结束。", flush=True)
        print("说明：只画 gamma 轨迹；红色球标出源位置（焦点 z = "
              f"{source_center[2]:g} mm，直径 0.8 mm 圆形窗口）。\n"
              "      水模/探测器内部起始的短轨迹是散射产生的次级光子，"
              "初级轨迹的起点都汇聚在红色小球处。", flush=True)

    if chunked:
        clean_chunk_outputs(out_dir)
        sim.max_primaries_per_run = max_per_run
        sim.run_timing_intervals = [
            (i * s, (i + 1) * s) for i in range(len(chunk_sizes))
        ]
        sources = list(sim.source_manager.sources.values())
        if len(sources) != 1:
            raise RuntimeError(f"分批模式要求恰好 1 个源，实际有 {len(sources)} 个")
        sources[0].number_of_primaries = chunk_sizes

    t0 = time.time()
    if chunked:
        sim.run(
            number_of_jobs=len(chunk_sizes),
            campaign_dir=os.path.join(out_dir, "jobs"),
            split_policy="split_in_time_total",
            merge_after_run=True,
            cleanup_after_run=False,
        )
    else:
        sim.run(start_new_process=False)
    elapsed = time.time() - t0

    # --- 取回沉积能量 ------------------------------------------------------
    edep_path = os.path.join(out_dir, "edep.mhd")
    if not os.path.exists(edep_path):
        cands = [f for f in os.listdir(out_dir) if f.endswith(".mhd") and "edep" in f]
        if cands:
            edep_path = os.path.join(out_dir, cands[0])
    edep, _ = read_mhd(edep_path)

    stats = summarize(edep, cfg, elapsed)
    if chunked:
        print(f"分批合并完成：{len(chunk_sizes)} 批结果已由 OpenGate 合并；"
              f"各批原始输出在 {os.path.join(out_dir, 'jobs')}", flush=True)

    plane = np.squeeze(edep)
    png = os.path.join(out_dir, "edep_preview.png")
    save_preview(plane, png)

    print("-" * 72, flush=True)
    print(f"耗时              : {stats['elapsed_s']} s", flush=True)
    print(f"总沉积能量        : {stats['total_edep_MeV']:.6g} MeV "
          f"({stats['total_edep_J']:.4g} J)", flush=True)
    print(f"单电子沉积能量    : {stats['MeV_per_primary']:.6g} MeV/primary", flush=True)
    print(f"最大像素沉积能量  : {stats['max_edep_MeV']:.6g} MeV", flush=True)
    print(f"有信号像素        : {stats['hit_pixels']} / {plane.size} "
          f"({stats['hit_fraction'] * 100:.2f}%)", flush=True)
    print(f"图像数组形状      : {edep.shape} (z, v, u)；文件：edep.mhd（数据在 edep.raw）", flush=True)
    if os.path.exists(png):
        print(f"预览图            : {png}", flush=True)
    print("-" * 72, flush=True)
    print("提示：本阶段为纯光子输运，按能谱抽样能量、前向锥内均匀发射；"
          "锥半张角由探测器半对角/SDD 决定，已覆盖整个探测器。", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
