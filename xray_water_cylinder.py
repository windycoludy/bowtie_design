#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
电子束打靶 → X 射线投影仿真（Gate 10 / Geant4）
=================================================
模拟内容
  1. 电子束打靶：mono 能量电子沿 +x 入射倾斜钨靶（阳极靶角可调），产生韧致辐射 X 射线
  2. 靶材靶角：target_angle 为靶面与电子束轴的夹角（典型 7~15 deg）
  3. 水圆柱模体：圆柱轴沿 y（垂直于光轴），受 SOD 控制
  4. 平板探测器：SOD / SDD 控制距离，像素尺寸与矩阵大小可配
  5. 固定滤过层：靶面焦点前方 40 mm 处插入 40×40 mm、0.8 mm 厚铝板
  6. 记录沉积能量：DoseActor 输出每个探测器像素内的能量沉积（MeV）图像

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
        python xray_water_cylinder.py --view / --tracks
  --n 超过 Geant4 单次 BeamOn 上限时自动分批，并用 OpenGate split/merge 合并结果。
  快速验证几何可用 --view / --tracks 并把 --n 调小。
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import time
from dataclasses import asdict, dataclass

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
ELECTRON_SPOT_MM = 0.7                # 电子束斑直径，平行束

PHANTOM_MATERIAL = "G4_WATER"
PHANTOM_LENGTH_MM = 200.0

DETECTOR_MATERIAL = "G4_CESIUM_IODIDE"
DETECTOR_THICKNESS_MM = 0.6

AL_FILTER_MATERIAL = "G4_Al"
AL_FILTER_THICKNESS_MM = 0.8
AL_FILTER_Z_MM = 40.0                 # 滤过片相对靶面焦点沿 +z 方向 40 mm（靶前方）
AL_FILTER_SIDE_MM = 40.0              # 滤过片横向尺寸固定 40 × 40 mm

CUT_TARGET_MM = 0.005
CUT_DEFAULT_MM = 0.1
WORLD_SIZE_MM = 6000.0


# ----------------------------------------------------------------------------
# 参数：只保留经常需要改的项
# ----------------------------------------------------------------------------
@dataclass
class Config:
    energy_keV: float = 120.0
    n_primaries: int = 200_000
    threads: int = 4
    sod_mm: float = 2390.0
    sdd_mm: float = 3380.0
    phantom_radius_mm: float = 100.0
    matrix: int = 512               # 探测器矩阵（正方形）
    pixel_size_mm: float = 0.8398
    visu: str = "off"               # off | view | tracks
    output_dir: str = "200mm"
    max_primaries_per_run: int = 0  # 0 = 使用平台上限；调小可强制分批

    def validate(self) -> None:
        if self.max_primaries_per_run < 0:
            raise ValueError("max_primaries_per_run 不能为负数")
        if self.n_primaries < 0:
            raise ValueError("n_primaries 不能为负数")
        if self.visu not in ("off", "view", "tracks"):
            raise ValueError("visu 只能是 off / view / tracks")
        if self.sdd_mm <= self.sod_mm:
            raise ValueError("SDD 必须大于 SOD（探测器在水模之后）")
        if not 0 < AL_FILTER_Z_MM < self.sod_mm - self.phantom_radius_mm:
            raise ValueError("铝滤过片必须在靶前方、水模之前（调整 AL_FILTER_Z_MM）")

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
        "edep.npy", "edep_preview.png", "stats.json",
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

    # --- 靶：倾斜钨靶（靶角 = 靶面与电子束轴夹角）-------------------------
    # 靶面几何中心（等效 X 射线焦点）固定在 z = -SOD；电子源在其上游 30 mm 处，
    # 电子束沿 +x 正打靶面中心。绕 y 轴旋转 -θ 后法线 n = (-sinθ, 0, cosθ)：
    # n·beam = -sinθ < 0，电子从 +z 面入射；n·(+z) = cosθ > 0，光子向 +z 出射。
    # 靶体中心需相对焦点沿 -n 退回半个靶厚，因此不在 z = -SOD。
    target_rot, _, target_face_center, target_body_center = _target_geometry(cfg)
    target = sim.add_volume("Box", "target")
    target.size = [v * mm for v in TARGET_SIZE_MM]
    target.material = TARGET_MATERIAL
    target.translation = (target_body_center * mm).tolist()
    target.rotation = target_rot
    target.mother = "world"

    # --- 源：0.7 mm 圆盘束斑，沿 +x 平行入射 --------------------------------
    # 圆盘默认法线沿 z；绕 y 转 90° 后法线沿 x，正对电子束方向。
    beam = sim.add_source("GenericSource", "ebeam")
    beam.particle = "e-"
    beam.energy.type = "mono"
    beam.energy.mono = cfg.energy_keV * keV
    beam.position.type = "disc"
    beam.position.radius = ELECTRON_SPOT_MM / 2.0 * mm
    beam.position.rotation = Rot.from_euler("y", 90, degrees=True).as_matrix()
    beam.position.translation = (
        (target_face_center - np.array([SOURCE_TO_TARGET_MM, 0.0, 0.0])) * mm
    ).tolist()
    beam.direction.type = "momentum"
    beam.direction.momentum = [1, 0, 0]
    beam.number_of_primaries = int(cfg.n_primaries)

    # --- 水圆柱模体：轴沿 y，中心在原点 ------------------------------------
    phantom = sim.add_volume("Tubs", "water_cylinder")
    phantom.rmin = 0
    phantom.rmax = cfg.phantom_radius_mm * mm
    phantom.dz = PHANTOM_LENGTH_MM * mm / 2.0      # Geant4 Tubs：dz 为半高
    phantom.material = PHANTOM_MATERIAL
    phantom.translation = [0, 0, 0]
    phantom.rotation = Rot.from_euler("x", 90, degrees=True).as_matrix()  # 圆柱轴 z → y
    phantom.mother = "world"

    # --- 固定滤过：铝板，横向 40 × 40 mm，厚度由 AL_FILTER_THICKNESS_MM 给定
    # 位置固定在靶面焦点沿 +z 方向 40 mm，即世界坐标 z = 40 - SOD。
    al_filter = sim.add_volume("Box", "al_filter")
    al_filter.size = [AL_FILTER_SIDE_MM * mm, AL_FILTER_SIDE_MM * mm,
                      AL_FILTER_THICKNESS_MM * mm]
    al_filter.material = AL_FILTER_MATERIAL
    al_filter.translation = [0, 0, (AL_FILTER_Z_MM - cfg.sod_mm) * mm]
    al_filter.mother = "world"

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
            "target": [0.75, 0.75, 0.80, 1.00],         # 钨靶：灰白
            "water_cylinder": [0.20, 0.55, 0.95, 0.55],  # 水模：半透明蓝
            "al_filter": [0.20, 0.85, 0.65, 0.45],       # 铝片：半透明青绿
            "detector": [0.95, 0.75, 0.15, 1.00],        # 探测器：黄
        }
        volumes = sim.volume_manager.volumes
        for name, color in visu_colors.items():
            if name in volumes:
                volumes[name].color = color
        beam.visualization.count = 500
        beam.visualization.color = "red"
        beam.visualization.size = 4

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
    pm.physics_list_name = "G4EmLivermorePhysics"    # 低能电子/光子，含韧致辐射

    # 生产阈值：靶内必须足够小，否则韧致光子被截断、X 射线产额严重偏低
    cut_target = CUT_TARGET_MM * mm
    cut_default = CUT_DEFAULT_MM * mm
    try:
        for particle in ("e-", "gamma", "e+"):
            pm.set_production_cut("target", particle, cut_target)
        cut_volumes = ["world", "water_cylinder", "al_filter", "detector"]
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
def summarize(edep_zyx: np.ndarray, cfg: Config, elapsed: float,
              run_info: dict | None = None) -> dict:
    """edep_zyx: (1, matrix, matrix) 单位 MeV"""
    plane = np.squeeze(edep_zyx)
    total_mev = float(plane.sum())
    nz = int(np.count_nonzero(plane))
    _, target_normal, target_face_center, target_body_center = _target_geometry(cfg)
    stats = {
        "elapsed_s": round(elapsed, 1),
        "n_primaries": cfg.n_primaries,
        "energy_keV": cfg.energy_keV,
        "target_material": TARGET_MATERIAL,
        "target_angle_deg": TARGET_ANGLE_DEG,
        "sod_mm": cfg.sod_mm,
        "sdd_mm": cfg.sdd_mm,
        "coordinate_origin": "water_cylinder_center",
        "target_face_center_z_mm": float(target_face_center[2]),
        "target_center_x_mm": float(target_body_center[0]),
        "target_z_mm": float(target_body_center[2]),
        "target_normal": [float(v) for v in target_normal],
        "water_cylinder_z_mm": 0.0,
        "detector_z_mm": cfg.sdd_mm - cfg.sod_mm,
        "magnification": round(cfg.sdd_mm / max(cfg.sod_mm, 1e-9), 3),
        "pixel_size_mm": cfg.pixel_size_mm,
        "matrix": [cfg.matrix, cfg.matrix],
        "detector_material": DETECTOR_MATERIAL,
        "detector_thickness_mm": DETECTOR_THICKNESS_MM,
        "aluminum_filter_material": AL_FILTER_MATERIAL,
        "aluminum_filter_thickness_mm": AL_FILTER_THICKNESS_MM,
        "aluminum_filter_offset_from_target_mm": AL_FILTER_Z_MM,
        "aluminum_filter_z_mm": AL_FILTER_Z_MM - cfg.sod_mm,
        "electron_spot_mm": ELECTRON_SPOT_MM,
        "total_edep_MeV": total_mev,
        "total_edep_J": total_mev * 1.602176634e-13,
        "mean_edep_MeV_per_pixel": total_mev / plane.size,
        "max_edep_MeV": float(plane.max()),
        "hit_pixels": nz,
        "hit_fraction": nz / plane.size,
        "MeV_per_primary": total_mev / max(cfg.n_primaries, 1),
    }
    if run_info:
        stats.update(run_info)
    return stats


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
                   help="只打开 Qt 窗口看几何；关闭窗口后脚本继续跑完并保存结果")
    p.add_argument("--tracks", action="store_true",
                   help="打开 Qt 窗口并在窗口期间发射粒子、实时显示轨迹；"
                        "未指定 --n 时默认 5 个")
    p.add_argument("--n", type=int, default=None, help="电子数")
    p.add_argument("--threads", type=int, default=None, help="线程数（可视化时强制为 1）")
    p.add_argument("--out", default=None, help="结果输出目录")
    p.add_argument("--max-per-run", type=int, default=None,
                   help="单次 BeamOn 的粒子数上限；默认 Geant4 G4int 上限。"
                        "超过时自动分批并用 OpenGate 合并结果")
    a = p.parse_args(argv)

    cfg = Config()
    if a.tracks:
        cfg.visu = "tracks"
        if a.n is None:
            cfg.n_primaries = 5
    elif a.view:
        cfg.visu = "view"
        if a.n is None:
            cfg.n_primaries = 1
    if a.n is not None:
        cfg.n_primaries = a.n
    if a.threads is not None:
        cfg.threads = a.threads
    if a.out:
        cfg.output_dir = a.out
    if a.max_per_run is not None:
        cfg.max_primaries_per_run = a.max_per_run
    return cfg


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

    run_info = {
        "run_mode": "chunked" if chunked else "single",
        "platform_max_primaries_per_run": platform_limit,
        "max_primaries_per_run": max_per_run,
        "n_chunks": len(chunk_sizes),
        "chunk_sizes": chunk_sizes,
    }

    _, _, target_face_center, target_body_center = _target_geometry(cfg)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = cfg.output_dir or os.path.join(script_dir, "results")
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    cfg.output_dir = out_dir

    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, ensure_ascii=False, indent=2)

    print("=" * 72, flush=True)
    print(f"源：{cfg.energy_keV} keV e- × {cfg.n_primaries:,} → {TARGET_MATERIAL} 靶"
          f"（靶角 {TARGET_ANGLE_DEG}°，靶厚 {TARGET_SIZE_MM[2]} mm）", flush=True)
    if chunked:
        print(f"分批：单次上限 {max_per_run:,}，拆为 {len(chunk_sizes)} 批："
              f"{', '.join(f'{n:,}' for n in chunk_sizes)}；"
              "使用 OpenGate split/merge 自动合并。", flush=True)
    else:
        print(f"运行：单次 BeamOn（上限 {max_per_run:,}）", flush=True)
    print(f"电子束：斑直径 {ELECTRON_SPOT_MM:g} mm，沿 +x 平行入射，"
          f"正打靶面几何中心 (0, 0, {target_face_center[2]:g})", flush=True)
    print(f"几何：SOD {cfg.sod_mm} mm / SDD {cfg.sdd_mm} mm / 放大率 "
          f"{cfg.sdd_mm / cfg.sod_mm:.2f}×；水模中心为原点"
          f"（靶面焦点 z = {target_face_center[2]:g} mm，"
          f"靶体中心 z = {target_body_center[2]:g} mm，"
          f"探测器 z = {cfg.sdd_mm - cfg.sod_mm:g} mm）", flush=True)
    print(f"模体：水圆柱 r={cfg.phantom_radius_mm} mm / 长 {PHANTOM_LENGTH_MM} mm，"
          "中心在 (0, 0, 0)", flush=True)
    print(f"滤过：{AL_FILTER_MATERIAL} {AL_FILTER_THICKNESS_MM} mm"
          f"（靶面焦点前方 {AL_FILTER_Z_MM:g} mm，世界 z = {AL_FILTER_Z_MM - cfg.sod_mm:g} mm）",
          flush=True)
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
        print(f"可视化：{cfg.visu}（Qt，已隐藏 world box 和坐标轴）", flush=True)

        # Gate 10 的 Qt 窗口是 viewer，没有“点击发射”按钮；/run/beamOn 必须
        # 放在 visu_commands 末尾（viewer 创建后执行），轨迹才会实时画进窗口。
        if cfg.visu == "tracks":
            n_events = max(1, min(int(cfg.n_primaries), 100))
            sim.visu_commands = list(sim.visu_commands) + [
                "/vis/scene/endOfEventAction accumulate 100",
                "/vis/scene/add/trajectories smooth",
                f"/run/beamOn {n_events}",
            ]
            print(f"\n可视化：Qt 窗口打开期间发射 {n_events} 个事件，轨迹逐条累积显示。"
                  "关闭窗口后脚本继续跑完并保存 edep 结果。", flush=True)
        else:
            print("\n可视化：Qt 窗口显示几何（鼠标左键旋转/滚轮缩放/中键平移）。"
                  "看轨迹请用 --tracks；关闭窗口后脚本才继续跑完。", flush=True)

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
    edep, meta = read_mhd(edep_path)
    np.save(os.path.join(out_dir, "edep.npy"), edep)

    stats = summarize(edep, cfg, elapsed, run_info)
    with open(os.path.join(out_dir, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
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
    print(f"图像数组形状      : {edep.shape} (z, v, u)；文件：edep.mhd / edep.npy", flush=True)
    if os.path.exists(png):
        print(f"预览图            : {png}", flush=True)
    print("-" * 72, flush=True)
    print("提示：韧致辐射光子产额约 1e-2/电子，且向各向发射（前向集中），"
          "只有很小立体角进入探测器；成像需把 --n 提到 1e7~1e8。", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
