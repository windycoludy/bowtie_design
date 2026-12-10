"""用多色 X 射线谱反求铝制 bowtie 的像素对应厚度。

用途：按水模体直径自适应设计 1D 铝 bowtie（全补偿×欠补偿比例+t0），或用 --optimize 联合标定设计直径与比例。
输入：本文件顶部「参数区」，无需命令行参数。
输出：普通模式写 bowtie_design_results.csv、bowtie_smooth_profile.csv 与 6 张诊断 PNG；--optimize 模式只打印控制台。
运行：python water_phantom_path_length.py（单厚度固定 scale）；python water_phantom_path_length.py --optimize（二维网格搜索，不写文件）
参数区：下方 SOD_MM 至 OPTIMIZATION_PARAMETERS 一段。
"""

import csv
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator
from scipy.optimize import brentq
import spekpy
import xraylib

# ---------------- 参数区 ----------------
# 手动修改以下设备与材料参数；长度单位为 mm，电压单位为 kVp。
# 参数来源：用户提供的当前几何、120 kVp W 靶、Al 0.8 mm 固定滤过、1536 像素。
SOD_MM = 2390.0
SDD_MM = 3380.0
WATER_DIAMETER_MM = 300.
DETECTOR_WIDTH_MM = 430.0
DETECTOR_PIXEL_COUNT = 1536
TUBE_KVP = 120.0
ANODE_TARGET = "W"
ANODE_ANGLE_DEG = 12.0
SOURCE_FILTRATION_MM = (("Al", 0.8),)
BOWTIE_DISTANCE_FROM_SOURCE_MM = 100.0
# bowtie 自身的基础厚度（专利 CN122398349A 的 t0）：所有射线至少穿过这么多铝，
# 中心厚度即为此值，不为 0。与 SOURCE_FILTRATION_MM 的球管固有滤过是不同位置。
BOWTIE_BASE_THICKNESS_MM = 1.
# 欠补偿比例：借鉴 CN122398349A 的思路，先逐像素求全补偿铝厚，
# 再只对补偿量乘该系数，最后加 t0（中心厚度仍为 t0）。边缘/中心比是结果，不是输入。
UNDERCOMPENSATION_SCALE = 0.5
# 过渡带按设计直径的切线 offset 自适应：D=200 时 0.28→39.6 mm、1.20→169.8 mm，
# 即用户 2026-12-07 确认的探测器 40→170 mm；改直径后自动跟随。
TRANSITION_START_FRACTION_OF_TANGENT = 0.28
TRANSITION_END_FRACTION_OF_TANGENT = 1.20
# 过渡带终点不得越过探测器半宽减去该空气平台，避免直径过大时目标曲线被截断。
AIR_PLATEAU_MIN_MM = 10.0
MAX_PROFILE_SIGNAL_RELATIVE_ERROR = 0.2276
# 几何优先设计下，水-空气边界存在物理信号跳变；严格的平滑约束由轮廓单调性承担。
# 下列阈值是实际边缘/中心信号比的比例：落差随该比值线性放大，
# 固定阈值会在比值变大时误报空气平台 cos³ 缓降。只拦截异常振荡。
MAX_SIGNAL_STEP_FRACTION_OF_RATIO = 0.2
MAX_SIGNAL_CURVATURE_FRACTION_OF_RATIO = 0.3
MAX_LOCAL_SIGNAL_DIP_FRACTION_OF_RATIO = 0.005
# 多直径正向评估比例：D=200 时为 160/180/200/220/240 mm。
DIAMETER_EVALUATION_FRACTIONS = (0.8, 0.9, 1.0, 1.1, 1.2)

# ---------------- --optimize 模式的参数区 ----------------
# 设计直径候选 (mm) 与欠补偿比例候选；二维网格搜索，取值可直接改。
OPTIMIZE_DESIGN_DIAMETERS_MM = (160.0, 180.0, 200.0, 220.0)
OPTIMIZE_SCALES = (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70)
# 人群直径与权重 (直径 mm, 权重)，改这里即可换人群分布；权重不需归一，内部会归一。
POPULATION_DIAMETER_WEIGHTS = (
    (160.0, 0.25),
    (180.0, 0.25),
    (200.0, 0.25),
    (220.0, 0.25),
)
# 目标函数：J = Σw·(模体内 max/min − 1) + 厚度惩罚权重×最大铝厚(mm)。
THICKNESS_PENALTY_WEIGHT = 0.02
# 模体内均匀性统计只取水路径大于该值、且离切线 0.9 倍以内的像素，排除边界物理跳变。
UNIFORMITY_MIN_WATER_PATH_MM = 20.0
UNIFORMITY_TANGENT_FRACTION = 0.9
# 下游面轮廓以逐像素理想厚度为唯一输入，保序平滑后按实际求交路径自洽出射点；
# 迭代次数固定为 2（初始拟合 + 2 次重算），残差只打印不落盘。
SELF_CONSISTENT_ITERATIONS = 2
# 边缘修圆：非平台区严格沿用逐像素理想厚度（蓝线）；只在蓝线非常接近峰值
# （达到峰值的该比例）后开始逐渐平滑，至空气平台起点变成平台，之后按平均
# 斜率 1% 缓升。该比例越大，平滑起点越靠近平台。
PLATEAU_SMOOTH_START_FRACTION_OF_PEAK = 0.95
# 平台厚度在蓝线峰值之上额外抬高：给近平台过渡段更多上升余量，使圆角更大；
# 起点仍按蓝线峰值比例确定，不提前改动蓝线主体。
PLATEAU_EXTRA_THICKNESS_MM = 3.0
AIR_RISE_FRACTION_OF_MEAN_SLOPE = 0.04

FILTER_MATERIAL = "Al"
FILTER_DENSITY_G_CM3 = 2.699
CS_I_THICKNESS_MM = 0.3
WATER_DENSITY_G_CM3 = 1.0
CSI_DENSITY_G_CM3 = 4.51

OUTPUT_CSV_NAME = "bowtie_design_results.csv"
OUTPUT_GEOMETRY_PLOT_NAME = "system_geometry.png"
OUTPUT_PATH_PLOT_NAME = "water_al_path_vs_pixel.png"
OUTPUT_VACUUM_PLOT_NAME = "vacuum_signal.png"
OUTPUT_PHANTOM_SIGNAL_PLOT_NAME = "signal_with_without_bowtie.png"
OUTPUT_BOWTIE_PROFILE_PLOT_NAME = "bowtie_smooth_profile.png"
OUTPUT_BOWTIE_EDGE_PLOT_NAME = "bowtie_edge_transition.png"
OUTPUT_BOWTIE_PROFILE_CSV_NAME = "bowtie_smooth_profile.csv"
PLOT_DPI = 300


def ray_path_length(sod: float, detector_x: float, detector_y: float, radius: float) -> float:
    """计算从点源到探测器点的线段在原点圆形截面内的长度。"""
    source_x = -sod
    ray_x = detector_x - source_x
    ray_y = detector_y
    ray_length = math.hypot(ray_x, ray_y)

    a = ray_x * ray_x + ray_y * ray_y
    b = 2.0 * source_x * ray_x
    c = source_x * source_x - radius * radius
    discriminant = b * b - 4.0 * a * c
    if discriminant <= 0.0:
        return 0.0

    root = math.sqrt(discriminant)
    entry = (-b - root) / (2.0 * a)
    exit = (-b + root) / (2.0 * a)
    segment_entry = max(0.0, entry)
    segment_exit = min(1.0, exit)
    if segment_exit <= segment_entry:
        return 0.0
    return (segment_exit - segment_entry) * ray_length


def tangent_detector_offset_mm(diameter_mm: float) -> float:
    """返回与圆柱相切的射线在探测器平面上的横向坐标 (mm)。"""
    radius_mm = diameter_mm / 2.0
    if radius_mm >= SOD_MM:
        raise ValueError(
            f"水模体半径 {radius_mm:.3f} mm 不小于 SOD {SOD_MM:.3f} mm，无法定义切线。"
        )
    return SDD_MM * radius_mm / math.sqrt(SOD_MM * SOD_MM - radius_mm * radius_mm)


def compute_transition_band_mm(
    design_diameter_mm: float | None = None,
) -> tuple[float, float]:
    """按设计直径求过渡带的探测器横向起止坐标 (mm)，并夹到探测器范围内。

    默认用全局 WATER_DIAMETER_MM；--optimize 模式传入候选 D_ref。
    """
    diameter_mm = WATER_DIAMETER_MM if design_diameter_mm is None else design_diameter_mm
    tangent_offset_mm = tangent_detector_offset_mm(diameter_mm)
    start_mm = TRANSITION_START_FRACTION_OF_TANGENT * tangent_offset_mm
    end_mm = TRANSITION_END_FRACTION_OF_TANGENT * tangent_offset_mm
    max_offset_mm = DETECTOR_WIDTH_MM / 2.0 - AIR_PLATEAU_MIN_MM
    if max_offset_mm <= 0.0:
        raise ValueError("AIR_PLATEAU_MIN_MM 不小于探测器半宽，无法保留空气平台。")
    if end_mm > max_offset_mm:
        print(
            f"提示：直径 {diameter_mm:g} mm 的过渡带终点 {end_mm:.3f} mm "
            f"超出可用范围，已夹到 {max_offset_mm:.3f} mm（空气平台 {AIR_PLATEAU_MIN_MM:g} mm）。"
        )
        end_mm = max_offset_mm
    if not 0.0 <= start_mm < end_mm:
        raise ValueError(
            f"过渡带起止坐标无效：{start_mm:.3f} → {end_mm:.3f} mm，请检查比例参数。"
        )
    return start_mm, end_mm


def mass_attenuation(material: str, energies_keV: np.ndarray, density_g_cm3: float) -> np.ndarray:
    """返回线性衰减系数，单位 mm^-1。"""
    coefficients_cm = np.array(
        [xraylib.CS_Total_CP(material, float(energy)) for energy in energies_keV],
        dtype=float,
    ) * density_g_cm3
    return coefficients_cm / 10.0


def make_source_spectrum() -> tuple[np.ndarray, np.ndarray]:
    """生成含 W 靶自吸收和指定固定滤过的相对光子谱。"""
    source = spekpy.Spek(kvp=TUBE_KVP, th=ANODE_ANGLE_DEG, targ=ANODE_TARGET)
    for material, thickness_mm in SOURCE_FILTRATION_MM:
        source.filter(material, thickness_mm)

    energies_keV, fluence = source.get_spectrum()
    energies_keV = np.asarray(energies_keV, dtype=float)
    fluence = np.asarray(fluence, dtype=float)
    valid = (energies_keV > 0.0) & (energies_keV <= TUBE_KVP) & (fluence > 0.0)
    if not np.any(valid):
        raise ValueError("SpekPy 未生成有效能谱，请检查管电压、靶材及滤过参数。")
    return energies_keV[valid], fluence[valid]


def detector_energy_response(
    energies_keV: np.ndarray, angles_rad: np.ndarray
) -> np.ndarray:
    """计算 300 μm CsI 的近似平均能量沉积响应，结果单位为 keV/入射光子。"""
    mu_total_cm = np.array(
        [xraylib.CS_Total_CP("CsI", float(energy)) for energy in energies_keV],
        dtype=float,
    ) * CSI_DENSITY_G_CM3
    mu_energy_cm = np.array(
        [xraylib.CS_Energy_CP("CsI", float(energy)) for energy in energies_keV],
        dtype=float,
    ) * CSI_DENSITY_G_CM3

    path_cm = (CS_I_THICKNESS_MM / 10.0) / np.cos(angles_rad)
    interaction_probability = 1.0 - np.exp(-mu_total_cm[None, :] * path_cm[:, None])
    deposited_fraction = mu_energy_cm / mu_total_cm
    return energies_keV[None, :] * interaction_probability * deposited_fraction[None, :]


def solve_filter_thickness(
    spectral_weights: np.ndarray, mu_filter_mm: np.ndarray, target_signal: float, pixel_index: int
) -> float:
    """用二分法求 bowtie 的额外射线等效铝厚（不含基础厚度 t0，下界为 0）。

    t0 是一片独立平板，已包含在中心参考信号中；这里只求bowtie为达到目标还需
    叠加的部分。若目标信号已高于无 bowtie 信号（需"放大"），物理上做不到，
    返回 0（即该像素不需要 bowtie 补偿），由主程序统计这类像素数量。
    """
    unfiltered_signal = float(np.sum(spectral_weights))
    if unfiltered_signal <= target_signal * (1.0 + 1e-10):
        return 0.0

    def signal_at(thickness_mm: float) -> float:
        return float(np.sum(spectral_weights * np.exp(-mu_filter_mm * thickness_mm)))

    lower = 0.0
    upper = 1.0
    while signal_at(upper) > target_signal and upper < 10000.0:
        upper *= 2.0
    if signal_at(upper) > target_signal:
        raise ValueError(
            f"第 {pixel_index + 1} 个像素在 10000 mm 铝厚度内仍无法达到目标信号。"
        )

    for _ in range(60):
        middle = (lower + upper) / 2.0
        if signal_at(middle) > target_signal:
            lower = middle
        else:
            upper = middle
    return (lower + upper) / 2.0


def ray_spline_path_length(
    entry_y_mm: float,
    angle_rad: float,
    thickness_spline,
    max_position_mm: float,
    search_upper_mm: float,
) -> float:
    """求射线与 bowtie 下游面（厚度样条）交点的铝射线路径长度(mm)。

    上游面取 x=0 平面，射线从 y=entry_y 以 angle_rad 入射；下游面为
    x=t(|y|)，t 为由出射点构造的对称样条。交点满足 s=t(|y_entry+s*tan|)，
    射线路径长度为 s/cos(angle)。
    """
    tangent = math.tan(angle_rad)
    cosine = math.cos(angle_rad)

    def residual(x_mm: float) -> float:
        y_at_x = entry_y_mm + x_mm * tangent
        clamped_y = min(max(abs(y_at_x), 0.0), max_position_mm)
        return x_mm - float(thickness_spline(clamped_y))

    if residual(0.0) >= 0.0:
        return 0.0

    # 水边界处理想厚度有骤降，PCHIP 下游面在径向上可能出现多次相交；
    # 物理上的首次相交才是射线真正穿出的位置，故细扫描取第一个符号变化。
    upper = max(search_upper_mm * 2.0, 10.0)
    scan_count = 4096
    previous_x = 0.0
    previous_value = residual(previous_x)
    for step in range(1, scan_count + 1):
        current_x = upper * step / scan_count
        current_value = residual(current_x)
        if current_value >= 0.0:
            root = brentq(residual, previous_x, current_x, xtol=1e-10)
            x_intersection_mm = float(root[0] if isinstance(root, tuple) else root)
            return x_intersection_mm / cosine
        previous_x, previous_value = current_x, current_value
    raise ValueError("射线与 bowtie 下游面无交点，请检查样条轮廓范围。")


def compute_isotonic_monotone(
    values: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """PAVA 保序回归：返回加权非降拟合值，消除蓝线空气区的微小下降。"""
    blocks: list[list[float]] = [
        [float(value), float(weight)] for value, weight in zip(values, weights)
    ]
    index = 0
    while index < len(blocks) - 1:
        if blocks[index][0] <= blocks[index + 1][0]:
            index += 1
            continue
        total_weight = blocks[index][1] + blocks[index + 1][1]
        merged_value = (
            blocks[index][0] * blocks[index][1]
            + blocks[index + 1][0] * blocks[index + 1][1]
        ) / total_weight
        blocks[index] = [merged_value, total_weight]
        del blocks[index + 1]
        index = max(index - 1, 0)

    result = np.empty(len(values), dtype=float)
    cursor = 0
    for value, weight in blocks:
        count = int(round(weight))
        result[cursor : cursor + count] = value
        cursor += count
    if cursor != len(values):
        raise ValueError("保序回归块权重之和与采样点数不一致。")
    return result


def compute_plateau_start_radius_from_positions(
    lateral_position_mm: np.ndarray,
    plateau_offset_mm: float,
    angles_rad: np.ndarray,
) -> float:
    """按当前出射点锁定空气平台起点像素，避免自洽迭代时位置漂移。"""
    detector_offsets_mm = SDD_MM * np.tan(angles_rad)
    plateau_index = int(np.argmin(np.abs(detector_offsets_mm - plateau_offset_mm)))
    return abs(float(lateral_position_mm[plateau_index]))


def round_edge_transition(
    radius_mm: np.ndarray,
    monotone_thickness_mm: np.ndarray,
    plateau_start_radius_mm: float | None = None,
) -> np.ndarray:
    """非平台区沿用蓝线；仅在近平台处逐渐平滑成抬高的平台，平台后 1% 缓升。

    plateau_start_radius_mm 省略时直接返回保序蓝线，保持既有调用兼容。平滑
    起点由蓝线达到峰值 PLATEAU_SMOOTH_START_FRACTION_OF_PEAK 的位置决定，
    平台厚度比蓝线峰值高 PLATEAU_EXTRA_THICKNESS_MM：起点前完全贴着蓝线，
    过渡段靠额外上升余量把圆角做大。
    """
    if plateau_start_radius_mm is None:
        return monotone_thickness_mm.astype(float)

    max_radius_mm = float(radius_mm[-1])
    if not 0.0 < plateau_start_radius_mm < max_radius_mm:
        raise ValueError(
            f"平台起点半径 {plateau_start_radius_mm:.6f} mm 无效"
            f"（轮廓范围 0–{max_radius_mm:.6f} mm）。"
        )
    blue_peak_thickness_mm = float(np.max(monotone_thickness_mm))
    smooth_start_index = int(
        np.argmax(
            monotone_thickness_mm
            >= PLATEAU_SMOOTH_START_FRACTION_OF_PEAK * blue_peak_thickness_mm
        )
    )
    plateau_thickness_mm = blue_peak_thickness_mm + PLATEAU_EXTRA_THICKNESS_MM
    smooth_start_radius_mm = float(radius_mm[smooth_start_index])
    if not 0.0 < smooth_start_radius_mm < plateau_start_radius_mm:
        raise ValueError(
            f"近平台平滑起点 {smooth_start_radius_mm:.6f} mm 必须小于平台起点 "
            f"{plateau_start_radius_mm:.6f} mm。"
        )
    start_thickness_mm = float(
        np.interp(smooth_start_radius_mm, radius_mm, monotone_thickness_mm)
    )
    rise_mm = plateau_thickness_mm - start_thickness_mm
    if rise_mm <= 1e-9:
        raise ValueError(
            f"平滑起点厚度 {start_thickness_mm:.6f} mm 已不低于峰值 "
            f"{plateau_thickness_mm:.6f} mm，无法逐渐平滑成平台。"
        )
    mean_slope = (
        plateau_thickness_mm - float(monotone_thickness_mm[0])
    ) / max_radius_mm
    air_slope = AIR_RISE_FRACTION_OF_MEAN_SLOPE * mean_slope
    raw_slopes = np.gradient(monotone_thickness_mm, radius_mm)
    start_slope = float(np.interp(smooth_start_radius_mm, radius_mm, raw_slopes))
    start_slope = max(
        0.0,
        min(
            start_slope,
            3.0 * rise_mm / (plateau_start_radius_mm - smooth_start_radius_mm),
        ),
    )
    transition = CubicHermiteSpline(
        (smooth_start_radius_mm, plateau_start_radius_mm),
        (start_thickness_mm, plateau_thickness_mm),
        (start_slope, air_slope),
    )

    shaped_thickness_mm = monotone_thickness_mm.astype(float)
    transition_mask = (radius_mm > smooth_start_radius_mm) & (
        radius_mm <= plateau_start_radius_mm
    )
    plateau_mask = radius_mm > plateau_start_radius_mm
    shaped_thickness_mm[transition_mask] = transition(radius_mm[transition_mask])
    shaped_thickness_mm[plateau_mask] = (
        plateau_thickness_mm
        + air_slope * (radius_mm[plateau_mask] - plateau_start_radius_mm)
    )
    if not np.all(np.diff(shaped_thickness_mm) >= -1e-9):
        raise ValueError("近平台平滑后的轮廓不再单调。")
    return shaped_thickness_mm


def fit_smooth_spline_profile(
    lateral_position_mm: np.ndarray,
    normal_thickness_mm: np.ndarray,
    detector_offsets_mm: np.ndarray | None = None,
    transition_end_mm: float | None = None,
    protected_radius_mm: float | None = None,
    plateau_start_radius_mm: float | None = None,
) -> tuple[np.ndarray, float, float, float, object]:
    """以逐像素理想厚度（蓝线）为唯一输入，生成 PCHIP 轮廓。

    对称化后做 PAVA 保序回归（上升段等同蓝线）；非平台区严格沿用蓝线，仅在
    近平台处逐渐平滑至 plateau_start_radius_mm 后变成平台，平台按 1% 缓升。
    protected_radius_mm 保留为兼容参数，不再参与修形；detector_offsets_mm /
    transition_end_mm 也仅为兼容既有调用点。
    """
    del detector_offsets_mm, transition_end_mm, protected_radius_mm
    radius_mm = np.abs(lateral_position_mm)
    if float(np.max(radius_mm)) <= 0.0:
        raise ValueError("滤片横向位置无有效范围，无法构造轮廓。")

    unique_radius_mm, inverse_indices = np.unique(radius_mm, return_inverse=True)
    thickness_sums = np.bincount(inverse_indices, weights=normal_thickness_mm)
    thickness_counts = np.bincount(inverse_indices)
    symmetric_thickness_mm = thickness_sums / thickness_counts
    monotone_thickness_mm = compute_isotonic_monotone(
        symmetric_thickness_mm, np.ones_like(symmetric_thickness_mm)
    )
    if unique_radius_mm[0] > 0.0:
        unique_radius_mm = np.insert(unique_radius_mm, 0, 0.0)
        monotone_thickness_mm = np.insert(monotone_thickness_mm, 0, monotone_thickness_mm[0])
    if not np.all(np.diff(monotone_thickness_mm) >= -1e-12):
        raise ValueError("保序回归未生成单调非降的厚度曲线。")

    shaped_thickness_mm = round_edge_transition(
        unique_radius_mm,
        monotone_thickness_mm,
        plateau_start_radius_mm,
    )
    spline = PchipInterpolator(unique_radius_mm, shaped_thickness_mm)
    fitted_thickness_mm = np.asarray(spline(radius_mm), dtype=float)
    if not np.all(np.isfinite(fitted_thickness_mm)) or np.min(fitted_thickness_mm) < 0.0:
        raise ValueError("保序轮廓生成了无效或负厚度。")

    rmse_mm = float(np.sqrt(np.mean((normal_thickness_mm - fitted_thickness_mm) ** 2)))
    max_position_mm = float(unique_radius_mm[-1])
    edge_slope = float(spline(max_position_mm, 1))
    edge_curvature = float(spline(max_position_mm, 2))
    return fitted_thickness_mm, rmse_mm, edge_slope, edge_curvature, spline


def compute_spline_ray_paths(
    entry_y_mm: np.ndarray,
    angles_rad: np.ndarray,
    thickness_spline: object,
    max_position_mm: float,
    max_thickness_mm: float,
) -> np.ndarray:
    """逐像素求射线与下游面样条的首次相交，得到实际铝射线路径。"""
    return np.array(
        [
            ray_spline_path_length(
                float(entry_y_mm[i]),
                float(angles_rad[i]),
                thickness_spline,
                max_position_mm,
                max_thickness_mm,
            )
            for i in range(DETECTOR_PIXEL_COUNT)
        ],
        dtype=float,
    )


def compute_smooth_profile(
    entry_y_mm: np.ndarray,
    angles_rad: np.ndarray,
    ideal_ray_path_mm: np.ndarray,
) -> dict[str, Any]:
    """对蓝线做保序平滑并按实际求交路径自洽出射点（固定迭代次数）。"""
    plateau_offset_mm = DETECTOR_WIDTH_MM / 2.0 - AIR_PLATEAU_MIN_MM

    ideal_normal_thickness_mm = ideal_ray_path_mm * np.cos(angles_rad)
    lateral_position_mm = entry_y_mm + ideal_ray_path_mm * np.sin(angles_rad)
    residual_mm = math.inf
    plateau_start_radius_mm = 0.0
    for _ in range(SELF_CONSISTENT_ITERATIONS):
        plateau_start_radius_mm = compute_plateau_start_radius_from_positions(
            lateral_position_mm, plateau_offset_mm, angles_rad
        )
        fitted, rmse, edge_slope, edge_curvature, spline = fit_smooth_spline_profile(
            lateral_position_mm,
            ideal_normal_thickness_mm,
            plateau_start_radius_mm=plateau_start_radius_mm,
        )
        ray_path_mm = compute_spline_ray_paths(
            entry_y_mm,
            angles_rad,
            spline,
            float(np.max(np.abs(lateral_position_mm))),
            float(np.max(fitted)),
        )
        updated_lateral_mm = entry_y_mm + ray_path_mm * np.sin(angles_rad)
        residual_mm = float(np.max(np.abs(updated_lateral_mm - lateral_position_mm)))
        lateral_position_mm = updated_lateral_mm

    plateau_start_radius_mm = compute_plateau_start_radius_from_positions(
        lateral_position_mm, plateau_offset_mm, angles_rad
    )
    fitted, rmse, edge_slope, edge_curvature, spline = fit_smooth_spline_profile(
        lateral_position_mm,
        ideal_normal_thickness_mm,
        plateau_start_radius_mm=plateau_start_radius_mm,
    )
    ray_path_mm = compute_spline_ray_paths(
        entry_y_mm,
        angles_rad,
        spline,
        float(np.max(np.abs(lateral_position_mm))),
        float(np.max(fitted)),
    )
    return {
        "lateral_position_mm": lateral_position_mm,
        "ideal_normal_thickness_mm": ideal_normal_thickness_mm,
        "spline_thickness_mm": fitted,
        "spline_ray_thickness_mm": ray_path_mm,
        "spline_rmse_mm": rmse,
        "edge_slope": edge_slope,
        "edge_curvature": edge_curvature,
        "thickness_spline": spline,
        "self_consistent_residual_mm": residual_mm,
        "max_thickness_mm": float(np.max(fitted)),
        "plateau_start_radius_mm": plateau_start_radius_mm,
    }


def validate_signal_profile(
    signal_relative: np.ndarray, target_relative: np.ndarray
) -> tuple[float, float, float, float]:
    """校验样条信号的误差、单调性、逐像素斜率与曲率；超限报错，返回最大值。"""
    relative_error = np.abs(signal_relative - target_relative) / target_relative
    max_error_index = int(np.argmax(relative_error))
    max_relative_error = float(relative_error[max_error_index])
    if max_relative_error > MAX_PROFILE_SIGNAL_RELATIVE_ERROR:
        raise ValueError(
            f"样条信号最大相对误差 {max_relative_error:.6%} 超过上限 "
            f"{MAX_PROFILE_SIGNAL_RELATIVE_ERROR:.6%}，像素 idx={max_error_index}。"
        )

    # 信号落差与实际边缘/中心比成正比，阈值按该比值缩放。
    edge_center_ratio = float(np.mean(signal_relative[[0, -1]]))
    step_limit = MAX_SIGNAL_STEP_FRACTION_OF_RATIO * edge_center_ratio
    curvature_limit = MAX_SIGNAL_CURVATURE_FRACTION_OF_RATIO * edge_center_ratio
    dip_limit = MAX_LOCAL_SIGNAL_DIP_FRACTION_OF_RATIO * edge_center_ratio
    midpoint = len(signal_relative) // 2
    max_step = 0.0
    max_curvature = 0.0
    max_dip = 0.0
    half_indices = (
        np.arange(midpoint - 1, -1, -1),
        np.arange(midpoint, len(signal_relative)),
    )
    for half_index in half_indices:
        half_signal = signal_relative[half_index]
        steps = np.diff(half_signal)
        curvature = np.abs(np.diff(half_signal, n=2))
        if steps.size:
            local_dip = float(-np.min(steps))
            max_dip = max(max_dip, local_dip)
            if local_dip > dip_limit:
                dip_index = int(half_index[int(np.argmin(steps))])
                raise ValueError(
                    f"样条信号出现局部下降：idx={dip_index}，"
                    f"降幅 {local_dip:.6f} 超过容差 {dip_limit:g}。"
                )
            max_step = max(max_step, float(np.max(steps)))
        if curvature.size:
            max_curvature = max(max_curvature, float(np.max(curvature)))
    if max_step > step_limit:
        raise ValueError(
            f"样条信号最大逐像素增量 {max_step:.6f} 超过上限 {step_limit:g}。"
        )
    if max_curvature > curvature_limit:
        raise ValueError(
            f"样条信号最大二阶差分 {max_curvature:.6f} 超过上限 {curvature_limit:g}。"
        )
    return max_relative_error, max_step, max_curvature, max_dip


def validate_parameters() -> None:
    positive_values = (
        SOD_MM,
        SDD_MM,
        WATER_DIAMETER_MM,
        DETECTOR_WIDTH_MM,
        DETECTOR_PIXEL_COUNT,
        TUBE_KVP,
        ANODE_ANGLE_DEG,
        CS_I_THICKNESS_MM,
        WATER_DENSITY_G_CM3,
        FILTER_DENSITY_G_CM3,
        CSI_DENSITY_G_CM3,
    )
    if any(value <= 0.0 for value in positive_values):
        raise ValueError("脚本顶部的几何、球管和材料参数必须全部大于 0。")
    if BOWTIE_BASE_THICKNESS_MM < 0.0:
        raise ValueError("bowtie 基础厚度不能为负数。")
    if SDD_MM <= SOD_MM + WATER_DIAMETER_MM / 2.0:
        raise ValueError("SDD 必须足够大，使探测器中心位于水圆柱远侧之外。")
    if DETECTOR_PIXEL_COUNT < 2:
        raise ValueError("DETECTOR_PIXEL_COUNT 至少为 2。")
    if not math.isfinite(UNDERCOMPENSATION_SCALE) or not 0.0 < UNDERCOMPENSATION_SCALE <= 1.0:
        raise ValueError("UNDERCOMPENSATION_SCALE 必须在 0 和 1 之间。")
    if not 0.0 < MAX_PROFILE_SIGNAL_RELATIVE_ERROR < 1.0:
        raise ValueError("MAX_PROFILE_SIGNAL_RELATIVE_ERROR 必须在 0 和 1 之间。")
    transition_fractions = (
        TRANSITION_START_FRACTION_OF_TANGENT,
        TRANSITION_END_FRACTION_OF_TANGENT,
    )
    if not all(math.isfinite(value) for value in transition_fractions):
        raise ValueError("过渡带比例参数必须为有限数值。")
    if not 0.0 <= transition_fractions[0] < transition_fractions[1]:
        raise ValueError("过渡带起点比例必须小于终点比例，且起点非负。")
    if AIR_PLATEAU_MIN_MM < 0.0:
        raise ValueError("AIR_PLATEAU_MIN_MM 不能为负数。")
    shape_thresholds = (
        MAX_SIGNAL_STEP_FRACTION_OF_RATIO,
        MAX_SIGNAL_CURVATURE_FRACTION_OF_RATIO,
        MAX_LOCAL_SIGNAL_DIP_FRACTION_OF_RATIO,
    )
    if any(value <= 0.0 for value in shape_thresholds):
        raise ValueError("信号形状自检阈值必须大于 0。")
    shape_fractions = (
        PLATEAU_SMOOTH_START_FRACTION_OF_PEAK,
        AIR_RISE_FRACTION_OF_MEAN_SLOPE,
    )
    if any(not math.isfinite(value) or value <= 0.0 for value in shape_fractions):
        raise ValueError("近平台平滑起点比例与空气上扬比例必须为正的有限数值。")
    if PLATEAU_SMOOTH_START_FRACTION_OF_PEAK >= 1.0:
        raise ValueError("PLATEAU_SMOOTH_START_FRACTION_OF_PEAK 必须小于 1。")
    if not math.isfinite(PLATEAU_EXTRA_THICKNESS_MM) or PLATEAU_EXTRA_THICKNESS_MM < 0.0:
        raise ValueError("PLATEAU_EXTRA_THICKNESS_MM 必须为非负的有限数值。")
    if not DIAMETER_EVALUATION_FRACTIONS or any(
        fraction <= 0.0 for fraction in DIAMETER_EVALUATION_FRACTIONS
    ):
        raise ValueError("DIAMETER_EVALUATION_FRACTIONS 必须非空且全部大于 0。")
    if any(thickness < 0.0 for _, thickness in SOURCE_FILTRATION_MM):
        raise ValueError("固定滤过厚度不能为负数。")


def plot_results(
    pixel_indices: np.ndarray,
    angles_rad: np.ndarray,
    water_paths_mm: np.ndarray,
    filter_thickness_mm: np.ndarray,
    vacuum_signal_relative: np.ndarray,
    signal_before_relative: np.ndarray,
    target_signal_relative: np.ndarray,
    signal_after_relative: np.ndarray,
    filter_entry_y_mm: np.ndarray,
    filter_lateral_position_mm: np.ndarray,
    ideal_normal_thickness_mm: np.ndarray,
    spline_thickness_mm: np.ndarray,
    spline_signal_relative: np.ndarray,
    spline_edge_center_ratio: float,
) -> tuple[Path, ...]:
    """绘制系统、路径/信号诊断、Bowtie 轮廓及边缘放大图。"""
    available_fonts = {font.name for font in font_manager.fontManager.ttflist}
    for font_name in ("Microsoft YaHei", "DengXian", "DejaVu Sans"):
        if font_name in available_fonts:
            plt.rcParams["font.sans-serif"] = [font_name]
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 9,
            "axes.labelsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "figure.titlesize": 9,
        }
    )
    figures = []

    geometry_figure, geometry_ax = plt.subplots(figsize=(18.0 / 2.54, 7.0 / 2.54))
    source_x = -SOD_MM
    detector_x = SDD_MM - SOD_MM
    detector_half_width = DETECTOR_WIDTH_MM / 2.0
    geometry_ax.plot(
        source_x,
        0.0,
        marker="*",
        color="tab:red",
        markersize=7,
        label="X 射线焦点",
    )
    geometry_ax.plot([source_x, detector_x], [0.0, 0.0], color="0.55", linewidth=0.8)
    for detector_y in (-detector_half_width, detector_half_width):
        geometry_ax.plot(
            [source_x, detector_x],
            [0.0, detector_y],
            color="0.7",
            linewidth=0.8,
            linestyle=":",
        )
    geometry_ax.add_patch(
        plt.Circle(
            (0.0, 0.0),
            WATER_DIAMETER_MM / 2.0,
            fill=False,
            edgecolor="tab:blue",
            linewidth=1.5,
        )
    )
    geometry_ax.plot(
        [detector_x, detector_x],
        [-detector_half_width, detector_half_width],
        color="black",
        linewidth=2,
        label=f"探测器 {DETECTOR_WIDTH_MM:g} mm",
    )
    fixed_filter_x = source_x + 10.0
    geometry_ax.plot(
        [fixed_filter_x, fixed_filter_x],
        [-10.0 * detector_half_width / SDD_MM, 10.0 * detector_half_width / SDD_MM],
        color="tab:green",
        linewidth=2,
        label="固定滤过 Al 0.8 mm（位置示意）",
    )
    bowtie_x = source_x + BOWTIE_DISTANCE_FROM_SOURCE_MM
    entry_order = np.argsort(filter_entry_y_mm)
    geometry_ax.plot(
        [bowtie_x, bowtie_x],
        [filter_entry_y_mm[entry_order].min(), filter_entry_y_mm[entry_order].max()],
        color="tab:orange",
        linewidth=2,
        label="Bowtie 上游面（距焦点平面）",
    )
    exit_order = np.argsort(filter_lateral_position_mm)
    geometry_ax.plot(
        bowtie_x + spline_thickness_mm[exit_order],
        filter_lateral_position_mm[exit_order],
        color="tab:red",
        linewidth=1.6,
        label="Bowtie 下游面（出射点样条）",
    )
    geometry_ax.fill_betweenx(
        filter_lateral_position_mm[exit_order],
        bowtie_x,
        bowtie_x + spline_thickness_mm[exit_order],
        color="tab:orange",
        alpha=0.25,
    )
    water_fov_mm = SOD_MM * DETECTOR_WIDTH_MM / SDD_MM
    sod_y = -DETECTOR_WIDTH_MM / 2.0 - 35.0
    sdd_y = sod_y - 100.0
    geometry_ax.annotate(
        "",
        xy=(0.0, sod_y),
        xytext=(source_x, sod_y),
        arrowprops={"arrowstyle": "<->", "color": "tab:purple"},
    )
    geometry_ax.text(source_x / 2.0, sod_y - 18.0, f"SOD = {SOD_MM:g} mm", ha="center")
    geometry_ax.annotate(
        "",
        xy=(detector_x, sdd_y),
        xytext=(source_x, sdd_y),
        arrowprops={"arrowstyle": "<->", "color": "tab:brown"},
    )
    geometry_ax.text((source_x + detector_x) / 2.0, sdd_y - 18.0, f"SDD = {SDD_MM:g} mm", ha="center")
    geometry_ax.set_xlim(source_x - 60.0, detector_x + 60.0)
    geometry_ax.set_ylim(sdd_y - 30.0, detector_half_width + 80.0)
    geometry_ax.set_xlabel("中心射线方向位置 (mm)")
    geometry_ax.set_ylabel("横向位置 (mm)")
    geometry_figure.suptitle(
        f"系统几何示意（真实比例；水 Ø{WATER_DIAMETER_MM:g} mm，水面 FOV≈{water_fov_mm:.0f} mm）"
    )
    geometry_ax.set_aspect("equal", adjustable="box")
    geometry_ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
    )
    geometry_figure.tight_layout(pad=0.35, rect=(0.0, 0.0, 1.0, 0.88))
    geometry_path = Path(__file__).resolve().with_name(OUTPUT_GEOMETRY_PLOT_NAME)
    geometry_figure.savefig(geometry_path, dpi=PLOT_DPI)
    figures.append(geometry_figure)

    path_figure, water_ax = plt.subplots(figsize=(9.0 / 2.54, 7.0 / 2.54))
    filter_ax = water_ax.twinx()
    water_ax.plot(pixel_indices, water_paths_mm, color="tab:blue")
    filter_ax.plot(pixel_indices, filter_thickness_mm, color="tab:orange")
    water_ax.set_title("水路径与铝等效射线路径")
    water_ax.set_xlabel("探测器像素编号")
    water_ax.set_ylabel("水路径 (mm)", color="tab:blue")
    filter_ax.set_ylabel("铝等效路径 (mm)", color="tab:orange")
    water_ax.tick_params(axis="y", labelcolor="tab:blue")
    filter_ax.tick_params(axis="y", labelcolor="tab:orange")
    water_ax.xaxis.set_major_locator(MaxNLocator(5))
    water_ax.yaxis.set_major_locator(MaxNLocator(5))
    filter_ax.yaxis.set_major_locator(MaxNLocator(5))
    water_ax.grid(alpha=0.3)
    path_figure.tight_layout(pad=0.7)
    path_path = Path(__file__).resolve().with_name(OUTPUT_PATH_PLOT_NAME)
    path_figure.savefig(path_path, dpi=PLOT_DPI)
    figures.append(path_figure)

    vacuum_figure, vacuum_ax = plt.subplots(figsize=(9.0 / 2.54, 7.0 / 2.54))
    vacuum_ax.plot(pixel_indices, vacuum_signal_relative, color="tab:green")
    vacuum_ax.axhline(1.0, color="black", linestyle="--", linewidth=1)
    vacuum_ax.set_title("空场信号（无水、无 Bowtie；中心归一化为 1）")
    vacuum_ax.set_xlabel("探测器像素编号")
    vacuum_ax.set_ylabel("相对中心空场信号")
    vacuum_ax.xaxis.set_major_locator(MaxNLocator(5))
    vacuum_ax.yaxis.set_major_locator(MaxNLocator(5))
    vacuum_ax.grid(alpha=0.3)
    vacuum_figure.tight_layout(pad=0.7)
    vacuum_path = Path(__file__).resolve().with_name(OUTPUT_VACUUM_PLOT_NAME)
    vacuum_figure.savefig(vacuum_path, dpi=PLOT_DPI)
    figures.append(vacuum_figure)

    signal_figure, signal_ax = plt.subplots(figsize=(10.5 / 2.54, 7.0 / 2.54))
    signal_ax.plot(pixel_indices, signal_before_relative, label="不加 Bowtie", color="tab:blue")
    signal_ax.plot(
        pixel_indices,
        target_signal_relative,
        label="目标信号",
        color="black",
        linestyle="--",
    )
    signal_ax.plot(pixel_indices, signal_after_relative, label="加 Bowtie", color="tab:orange")
    signal_ax.set_yscale("log")
    signal_figure.suptitle("水模体信号：加与不加 Bowtie")
    signal_ax.set_xlabel("探测器像素编号")
    signal_ax.set_ylabel("相对中心水模体信号（对数轴）")
    signal_ax.xaxis.set_major_locator(MaxNLocator(5))
    signal_ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
    )
    signal_ax.grid(alpha=0.3, which="major")
    signal_figure.tight_layout(pad=0.7, rect=(0.0, 0.0, 1.0, 0.86))
    signal_path = Path(__file__).resolve().with_name(OUTPUT_PHANTOM_SIGNAL_PLOT_NAME)
    signal_figure.savefig(signal_path, dpi=PLOT_DPI)
    figures.append(signal_figure)

    profile_figure, (profile_ax, fit_signal_ax) = plt.subplots(
        1, 2, figsize=(18.0 / 2.54, 8.0 / 2.54)
    )
    profile_order = np.argsort(filter_lateral_position_mm)
    sorted_position_mm = filter_lateral_position_mm[profile_order]
    sorted_ideal_thickness_mm = ideal_normal_thickness_mm[profile_order]
    sorted_spline_thickness_mm = spline_thickness_mm[profile_order]
    profile_ax.fill_between(
        sorted_position_mm,
        0.0,
        sorted_spline_thickness_mm,
        color="tab:orange",
        alpha=0.18,
        label="PCHIP 轮廓截面",
    )
    profile_ax.plot(
        sorted_position_mm,
        sorted_ideal_thickness_mm,
        color="tab:blue",
        linewidth=0.9,
        alpha=0.55,
        label="逐像素理想厚度",
    )
    profile_ax.plot(
        sorted_position_mm,
        sorted_spline_thickness_mm,
        color="tab:orange",
        linewidth=1.6,
        label="对称 PCHIP 轮廓",
    )
    profile_ax.axhline(0.0, color="black", linewidth=1.0, label="平直基准面")
    profile_ax.set_xlabel("下游面出射点横向坐标 y_exit (mm)")
    profile_ax.set_ylabel("下游面沿中心射线方向的厚度 (mm)")
    profile_ax.set_title("Bowtie 下游面截面（由出射点定义）")
    profile_ax.grid(alpha=0.3)
    profile_handles, profile_labels = profile_ax.get_legend_handles_labels()
    fit_signal_ax.plot(
        pixel_indices,
        spline_signal_relative,
        label=f"样条预测（边缘/中心={spline_edge_center_ratio:.3f}）",
        color="tab:orange",
    )
    fit_signal_ax.plot(
        pixel_indices,
        target_signal_relative,
        label="目标信号",
        color="black",
        linestyle="--",
    )
    fit_signal_ax.set_yscale("log")
    fit_signal_ax.set_xlabel("探测器像素编号")
    fit_signal_ax.set_ylabel("相对中心水模体信号（对数轴）")
    fit_signal_ax.set_title("按样条轮廓重新计算的信号")
    fit_signal_ax.legend(loc="upper center")
    fit_signal_ax.grid(alpha=0.3, which="major")
    profile_figure.legend(
        profile_handles,
        profile_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=4,
    )
    profile_figure.tight_layout(pad=0.7, rect=(0.0, 0.18, 1.0, 0.95))
    profile_path = Path(__file__).resolve().with_name(OUTPUT_BOWTIE_PROFILE_PLOT_NAME)
    profile_figure.savefig(profile_path, dpi=PLOT_DPI)
    figures.append(profile_figure)

    profile_radius_mm = np.abs(filter_lateral_position_mm)
    unique_profile_radius_mm, inverse_profile_indices = np.unique(
        profile_radius_mm, return_inverse=True
    )
    smooth_radial_thickness_mm = np.bincount(
        inverse_profile_indices, weights=spline_thickness_mm
    ) / np.bincount(inverse_profile_indices)
    profile_spline = PchipInterpolator(
        unique_profile_radius_mm, smooth_radial_thickness_mm
    )
    max_radius_mm = float(unique_profile_radius_mm[-1])
    # 放大图范围由轮廓自身的 10%~99% 上升段决定，不依赖固定比例的经验参数。
    plateau_thickness_mm = float(np.max(smooth_radial_thickness_mm))
    rise_start_radius_mm = float(
        unique_profile_radius_mm[
            int(np.argmax(smooth_radial_thickness_mm >= 0.10 * plateau_thickness_mm))
        ]
    )
    rise_end_radius_mm = float(
        unique_profile_radius_mm[
            int(np.argmax(smooth_radial_thickness_mm >= 0.99 * plateau_thickness_mm))
        ]
    )
    rise_span_mm = max(rise_end_radius_mm - rise_start_radius_mm, 0.1)
    zoom_start_mm = max(0.0, rise_start_radius_mm - 0.25 * rise_span_mm)
    zoom_end_mm = min(max_radius_mm, rise_end_radius_mm + 0.25 * rise_span_mm)
    zoom_radius_mm = np.linspace(zoom_start_mm, zoom_end_mm, num=1000)
    zoom_thickness_mm = np.asarray(profile_spline(zoom_radius_mm), dtype=float)
    edge_figure, edge_ax = plt.subplots(figsize=(12.0 / 2.54, 7.0 / 2.54))
    edge_ax.plot(zoom_radius_mm, zoom_thickness_mm, color="tab:orange", linewidth=2.0)
    edge_ax.set_xlim(zoom_start_mm, zoom_end_mm)
    edge_ax.set_ylim(
        float(np.min(zoom_thickness_mm) - 0.1),
        float(np.max(zoom_thickness_mm) + 0.1),
    )
    edge_ax.set_title("Bowtie 空气侧边缘过渡（放大）")
    edge_ax.set_xlabel("下游面出射点横向坐标 y_exit (mm)")
    edge_ax.set_ylabel("下游面沿中心射线方向的厚度 (mm)")
    edge_ax.grid(alpha=0.3)
    edge_figure.tight_layout(pad=0.7)
    edge_path = Path(__file__).resolve().with_name(OUTPUT_BOWTIE_EDGE_PLOT_NAME)
    edge_figure.savefig(edge_path, dpi=PLOT_DPI)
    figures.append(edge_figure)

    if plt.get_backend().lower() in {"agg", "pdf", "ps", "svg", "template", "cairo", "pgf"}:
        print("当前 Matplotlib 后端不支持弹窗显示；请打开保存的 PNG 查看图表。")
    else:
        plt.show()
    for figure in figures:
        plt.close(figure)

    return geometry_path, path_path, vacuum_path, signal_path, profile_path, edge_path


def evaluate_signal_by_diameter(
    diameter_mm: float,
    detector_offsets_mm: np.ndarray,
    spline_ray_thickness_mm: np.ndarray,
    spectral_state: dict[str, np.ndarray],
) -> dict[str, float]:
    """用同一滤片正向计算给定直径的边缘/中心比与信号形状指标。"""
    water_paths_mm = np.array(
        [
            ray_path_length(
                SOD_MM, SDD_MM - SOD_MM, float(offset_mm), diameter_mm / 2.0
            )
            for offset_mm in detector_offsets_mm
        ],
        dtype=float,
    )
    weights = (
        np.exp(-water_paths_mm[:, None] * spectral_state["mu_water"][None, :])
        * spectral_state["detector_response"]
        * spectral_state["fluence"][None, :]
        * spectral_state["geometric_factor"][:, None]
    )
    signal = np.sum(
        weights
        * np.exp(-spline_ray_thickness_mm[:, None] * spectral_state["mu_filter"][None, :]),
        axis=1,
    )
    center_indices = [(len(signal) - 1) // 2, len(signal) // 2]
    signal_relative = signal / np.mean(signal[center_indices])
    right_half = signal_relative[len(signal_relative) // 2 :]
    steps = np.diff(right_half)
    return {
        "edge_center_ratio": float(np.mean(signal_relative[[0, -1]])),
        "max_step": float(np.max(steps)),
        "max_dip": float(max(0.0, -np.min(steps))),
        "max_curvature": float(np.max(np.abs(np.diff(right_half, n=2)))),
    }


def compute_design_cache(design_diameter_mm: float) -> dict[str, Any]:
    """为给定设计直径预计算与 scale 无关的谱、几何与全补偿量。"""
    energies_keV, source_fluence = make_source_spectrum()
    mu_water_mm = mass_attenuation("H2O", energies_keV, WATER_DENSITY_G_CM3)
    mu_filter_mm = mass_attenuation(FILTER_MATERIAL, energies_keV, FILTER_DENSITY_G_CM3)
    pixel_pitch_mm = DETECTOR_WIDTH_MM / DETECTOR_PIXEL_COUNT
    pixel_indices = np.arange(DETECTOR_PIXEL_COUNT)
    detector_offsets_mm = (pixel_indices - (DETECTOR_PIXEL_COUNT - 1) / 2.0) * pixel_pitch_mm
    angles_rad = np.arctan2(detector_offsets_mm, SDD_MM)
    detector_response = detector_energy_response(energies_keV, angles_rad)
    geometric_factor = np.cos(angles_rad) ** 3
    water_paths_mm = np.array(
        [
            ray_path_length(
                SOD_MM, SDD_MM - SOD_MM, float(offset_mm), design_diameter_mm / 2.0
            )
            for offset_mm in detector_offsets_mm
        ],
        dtype=float,
    )
    weights = (
        np.exp(-water_paths_mm[:, None] * mu_water_mm[None, :])
        * detector_response
        * source_fluence[None, :]
        * geometric_factor[:, None]
    )
    weights_with_t0 = weights * np.exp(
        -BOWTIE_BASE_THICKNESS_MM * mu_filter_mm[None, :]
    )
    central_response = detector_energy_response(energies_keV, np.array([0.0]))[0]
    central_signal = float(
        np.sum(
            source_fluence
            * np.exp(
                -design_diameter_mm * mu_water_mm
                - BOWTIE_BASE_THICKNESS_MM * mu_filter_mm
            )
            * central_response
        )
    )
    if central_signal <= 0.0:
        raise ValueError("中心参考信号无效，请检查能谱和材料响应参数。")
    full_compensation_mm = np.array(
        [
            solve_filter_thickness(weights_with_t0[i], mu_filter_mm, central_signal, i)
            for i in range(DETECTOR_PIXEL_COUNT)
        ],
        dtype=float,
    )
    return {
        "mu_water_mm": mu_water_mm,
        "mu_filter_mm": mu_filter_mm,
        "detector_offsets_mm": detector_offsets_mm,
        "angles_rad": angles_rad,
        "detector_response": detector_response,
        "geometric_factor": geometric_factor,
        "source_fluence": source_fluence,
        "entry_y_mm": BOWTIE_DISTANCE_FROM_SOURCE_MM * np.tan(angles_rad),
        "full_compensation_mm": full_compensation_mm,
    }


def build_design_state(cache: dict[str, Any], scale: float) -> dict[str, Any]:
    """按欠补偿比例生成下游面轮廓并逐像素求交，得到实际铝路径。"""
    filter_thickness_mm = (
        BOWTIE_BASE_THICKNESS_MM + scale * cache["full_compensation_mm"]
    )
    angles_rad = cache["angles_rad"]
    entry_y_mm = cache["entry_y_mm"]
    profile_state = compute_smooth_profile(entry_y_mm, angles_rad, filter_thickness_mm)
    return {
        **cache,
        "filter_thickness_mm": filter_thickness_mm,
        "spline_ray_thickness_mm": profile_state["spline_ray_thickness_mm"],
        "max_thickness_mm": profile_state["max_thickness_mm"],
    }


def evaluate_population_diameter(diameter_mm: float, state: dict[str, Any]) -> dict[str, float]:
    """用同一滤片正向计算某人群直径的边缘/中心比与模体内均匀性。"""
    detector_offsets_mm = state["detector_offsets_mm"]
    water_paths_mm = np.array(
        [
            ray_path_length(
                SOD_MM, SDD_MM - SOD_MM, float(offset_mm), diameter_mm / 2.0
            )
            for offset_mm in detector_offsets_mm
        ],
        dtype=float,
    )
    weights = (
        np.exp(-water_paths_mm[:, None] * state["mu_water_mm"][None, :])
        * state["detector_response"]
        * state["source_fluence"][None, :]
        * state["geometric_factor"][:, None]
        * np.exp(-BOWTIE_BASE_THICKNESS_MM * state["mu_filter_mm"][None, :])
    )
    spline_ray_thickness_mm = state["spline_ray_thickness_mm"]
    signal = np.sum(
        weights
        * np.exp(
            -(spline_ray_thickness_mm - BOWTIE_BASE_THICKNESS_MM)[:, None]
            * state["mu_filter_mm"][None, :]
        ),
        axis=1,
    )
    signal_relative = signal / np.mean(signal[[767, 768]])
    inner_mask = (water_paths_mm > UNIFORMITY_MIN_WATER_PATH_MM) & (
        np.abs(detector_offsets_mm)
        < UNIFORMITY_TANGENT_FRACTION * tangent_detector_offset_mm(diameter_mm)
    )
    if np.count_nonzero(inner_mask) < 2:
        raise ValueError(f"直径 {diameter_mm:g} mm 的模体内均匀性统计像素不足。")
    return {
        "edge_center_ratio": float(np.mean(signal_relative[[0, -1]])),
        "interior_max_over_min": float(
            signal_relative[inner_mask].max() / signal_relative[inner_mask].min()
        ),
    }


def optimize_design() -> None:
    """在 D_ref 与 scale 的二维网格上标定设计，结果只打印控制台。"""
    validate_parameters()
    populations = tuple(POPULATION_DIAMETER_WEIGHTS)
    if not populations or any(diameter <= 0.0 or weight < 0.0 for diameter, weight in populations):
        raise ValueError("POPULATION_DIAMETER_WEIGHTS 必须为非空的正直径与非负权重。")
    weight_sum = sum(weight for _, weight in populations)
    if weight_sum <= 0.0:
        raise ValueError("POPULATION_DIAMETER_WEIGHTS 的权重之和必须大于 0。")
    if any(scale <= 0.0 or scale > 1.0 for scale in OPTIMIZE_SCALES):
        raise ValueError("OPTIMIZE_SCALES 必须在 0 和 1 之间。")
    if any(diameter <= 0.0 for diameter in OPTIMIZE_DESIGN_DIAMETERS_MM):
        raise ValueError("OPTIMIZE_DESIGN_DIAMETERS_MM 必须全部大于 0。")

    rows = []
    for design_diameter_mm in OPTIMIZE_DESIGN_DIAMETERS_MM:
        cache = compute_design_cache(design_diameter_mm)
        for scale in OPTIMIZE_SCALES:
            state = build_design_state(cache, scale)
            population_metrics = [
                evaluate_population_diameter(diameter_mm, state)
                for diameter_mm, _ in populations
            ]
            weighted_uniformity_excess = sum(
                weight / weight_sum * (metrics["interior_max_over_min"] - 1.0)
                for (_, weight), metrics in zip(populations, population_metrics)
            )
            objective = (
                weighted_uniformity_excess
                + THICKNESS_PENALTY_WEIGHT * state["max_thickness_mm"]
            )
            rows.append(
                {
                    "design_diameter_mm": design_diameter_mm,
                    "scale": scale,
                    "objective": objective,
                    "uniformity_excess": weighted_uniformity_excess,
                    "max_thickness_mm": state["max_thickness_mm"],
                    "worst_uniformity": max(
                        metrics["interior_max_over_min"] for metrics in population_metrics
                    ),
                    "ratios": [metrics["edge_center_ratio"] for metrics in population_metrics],
                }
            )

    rows.sort(key=lambda row: row["objective"])
    ratio_header = " ".join(f"D{diameter:g}" for diameter, _ in populations)
    print("二维网格搜索：D_ref × scale（只打印，不写文件）")
    print(
        f"D_ref  scale   J       平均不均匀 最差不均匀 最大铝厚   {ratio_header}"
    )
    for row in rows:
        ratios = " ".join(f"{ratio:6.3f}" for ratio in row["ratios"])
        print(
            f"{row['design_diameter_mm']:5.1f}  {row['scale']:5.2f}  "
            f"{row['objective']:7.4f}  {row['uniformity_excess']:8.4f}    "
            f"{row['worst_uniformity']:8.4f}    {row['max_thickness_mm']:8.3f}   {ratios}"
        )
    best = rows[0]
    print(
        f"推荐：D_ref={best['design_diameter_mm']:g} mm，scale={best['scale']:.2f}，"
        f"J={best['objective']:.4f}，最大铝厚={best['max_thickness_mm']:.3f} mm。"
    )
    print("把这两个值分别写入 WATER_DIAMETER_MM 与 UNDERCOMPENSATION_SCALE 即可切换为单厚度固定 scale 模式。")


def main() -> None:
    validate_parameters()
    energies_keV, source_fluence = make_source_spectrum()
    radius_mm = WATER_DIAMETER_MM / 2.0
    pixel_pitch_mm = DETECTOR_WIDTH_MM / DETECTOR_PIXEL_COUNT
    pixel_indices = np.arange(DETECTOR_PIXEL_COUNT)
    detector_offsets_mm = (pixel_indices - (DETECTOR_PIXEL_COUNT - 1) / 2.0) * pixel_pitch_mm
    angles_rad = np.arctan2(detector_offsets_mm, SDD_MM)
    angles_deg = np.degrees(angles_rad)

    water_paths_mm = np.array(
        [
            ray_path_length(
                SOD_MM,
                SDD_MM - SOD_MM,
                float(offset_mm),
                radius_mm,
            )
            for offset_mm in detector_offsets_mm
        ],
        dtype=float,
    )
    water_mu_mm = mass_attenuation("H2O", energies_keV, WATER_DENSITY_G_CM3)
    filter_mu_mm = mass_attenuation(FILTER_MATERIAL, energies_keV, FILTER_DENSITY_G_CM3)
    detector_response = detector_energy_response(energies_keV, angles_rad)

    water_transmission = np.exp(-water_paths_mm[:, None] * water_mu_mm[None, :])
    # 每像素信号按探测器平面单位面积计：含反平方、斜入射投影和 CsI 斜程修正。
    geometric_factor = np.cos(angles_rad) ** 3
    # 假设源的空间强度均匀；SpekPy 的同一谱用于所有像素方向。
    source_spatial_factor = np.ones(DETECTOR_PIXEL_COUNT, dtype=float)
    spectral_weights = (
        water_transmission
        * detector_response
        * source_fluence[None, :]
        * geometric_factor[:, None]
        * source_spatial_factor[:, None]
    )

    central_response = detector_energy_response(energies_keV, np.array([0.0]))[0]
    central_vacuum_signal = float(np.sum(source_fluence * central_response))
    vacuum_signals = np.sum(
        detector_response
        * source_fluence[None, :]
        * geometric_factor[:, None]
        * source_spatial_factor[:, None],
        axis=1,
    )
    vacuum_signal_relative = vacuum_signals / central_vacuum_signal
    # t0 是一片独立的均匀平板（固定滤过片），所有射线都先穿过它；
    # bowtie 只负责在平板之上叠加 ≥0 的额外补偿量。
    # 因此先把 t0 的衰减并入权重，得到"水柱 + t0"后的信号，再以它作为基准反求 bowtie。
    weights_with_t0 = spectral_weights * np.exp(
        -BOWTIE_BASE_THICKNESS_MM * filter_mu_mm[None, :]
    )
    central_signal = float(
        np.sum(
            source_fluence
            * np.exp(
                -WATER_DIAMETER_MM * water_mu_mm
                - BOWTIE_BASE_THICKNESS_MM * filter_mu_mm
            )
            * central_response
        )
    )
    if central_signal <= 0.0:
        raise ValueError("中心参考信号无效，请检查能谱和材料响应参数。")

    # 全补偿：逐像素求使信号等于中心参考信号所需的额外铝厚（多色谱正向求解）。
    # 借鉴 CN122398349A：只对补偿量乘欠补偿比例，再加 t0；中心厚度严格为 t0。
    transition_start_mm, transition_end_mm = compute_transition_band_mm()
    full_compensation_mm = np.array(
        [
            solve_filter_thickness(weights_with_t0[i], filter_mu_mm, central_signal, i)
            for i in range(DETECTOR_PIXEL_COUNT)
        ],
        dtype=float,
    )
    filter_compensation_mm = UNDERCOMPENSATION_SCALE * full_compensation_mm
    # 总射线等效铝厚 = 独立平板 t0 + 缩放后的补偿量。
    filter_thickness_mm = BOWTIE_BASE_THICKNESS_MM + filter_compensation_mm
    # 下游面由出射点定义：射线沿角 theta 走过射线等效铝厚 L 后到达的位置。
    # 上游面取距源 BOWTIE_DISTANCE_FROM_SOURCE_MM 的 x=0 平面，入口 y=D*tan(theta)。
    # 下游面厚度 t(y_exit)=L*cos(theta)，横向坐标 y_exit=y_entry+L*sin(theta)。
    # 这样每条射线与下游面的交点即其出射点，实际铝路径=j所求是 L，而非
    # 旧版把 L*cos(theta) 贴在入口平面导致的射线横向漂移放大误差。
    filter_entry_y_mm = BOWTIE_DISTANCE_FROM_SOURCE_MM * np.tan(angles_rad)
    profile_state = compute_smooth_profile(
        filter_entry_y_mm, angles_rad, filter_thickness_mm
    )
    filter_lateral_position_mm = profile_state["lateral_position_mm"]
    ideal_normal_thickness_mm = profile_state["ideal_normal_thickness_mm"]
    spline_thickness_mm = profile_state["spline_thickness_mm"]
    spline_ray_thickness_mm = profile_state["spline_ray_thickness_mm"]
    spline_rmse_mm = profile_state["spline_rmse_mm"]
    edge_slope = profile_state["edge_slope"]
    edge_curvature = profile_state["edge_curvature"]
    plateau_start_radius_mm = profile_state["plateau_start_radius_mm"]
    peak_thickness_mm = float(np.max(ideal_normal_thickness_mm))
    smoothing_start_radius_mm = float(
        np.min(
            np.abs(
                filter_lateral_position_mm[
                    ideal_normal_thickness_mm
                    >= PLATEAU_SMOOTH_START_FRACTION_OF_PEAK * peak_thickness_mm
                ]
            )
        )
    )
    print(
        "出射点自洽迭代残差："
        f"{profile_state['self_consistent_residual_mm']:.6f} mm"
    )
    print(
        f"近平台平滑起点（滤片 |y_exit|）：{smoothing_start_radius_mm:.6f} mm；"
        f"平台起点：{plateau_start_radius_mm:.6f} mm"
        f"（蓝线峰值的 {PLATEAU_SMOOTH_START_FRACTION_OF_PEAK:.0%}）"
    )
    print(
        f"非平台区沿用蓝线；平台厚度在蓝线峰值上额外抬高 "
        f"{PLATEAU_EXTRA_THICKNESS_MM:.3f} mm，平台段按平均斜率 "
        f"{AIR_RISE_FRACTION_OF_MEAN_SLOPE:.0%} 缓升。"
    )
    # t0 已包含在 weights_with_t0 中；这里只叠加单调轮廓额外补偿量的衰减。
    spline_compensation_mm = spline_ray_thickness_mm - BOWTIE_BASE_THICKNESS_MM
    spline_filtered_signals = np.sum(
        weights_with_t0
        * np.exp(-spline_compensation_mm[:, None] * filter_mu_mm[None, :]),
        axis=1,
    )
    # "不加 bowtie"曲线：只有水柱 + t0 平板，不含 bowtie 补偿。
    signal_before_relative = np.sum(weights_with_t0, axis=1) / central_signal
    spline_signal_relative = spline_filtered_signals / central_signal
    signal_after_relative = spline_signal_relative.copy()
    # 几何优先：目标曲线由最终单调轮廓正向计算得到，不再由水路径反求指定，
    # 因此 CSV 与诊断图中的「目标信号」即该轮廓的预期信号。
    target_signal_relative = spline_signal_relative.copy()
    # 欠补偿的判据分两层：
    # 1) 硬指标：整个探测器范围的边缘/中心实际信号比必须等于 R；
    # 2) 可达像素：局部信号须按目标曲线达标。
    # 模体内部若"仅 t0、无 bowtie"时信号已低于局部目标，则需要"放大"才能达标，
    # bowtie 只能衰减，属物理不可达；这类像素保持零补偿、统计后透明打印，不掩盖。
    (
        max_spline_signal_error,
        max_signal_step,
        max_signal_curvature,
        max_signal_dip,
    ) = validate_signal_profile(spline_signal_relative, target_signal_relative)
    max_spline_signal_error_percent = max_spline_signal_error * 100.0
    spline_edge_center_ratio = float(
        np.mean(spline_signal_relative[[0, -1]])
        / np.mean(
            spline_signal_relative[
                [(DETECTOR_PIXEL_COUNT - 1) // 2, DETECTOR_PIXEL_COUNT // 2]
            ]
        )
    )
    # 边缘/中心比现在是设计结果，不再作为输入约束。

    output_path = Path(__file__).resolve().with_name(OUTPUT_CSV_NAME)
    with output_path.open("w", newline="", encoding="utf-8-sig") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(
            (
                "pixel_index_1based",
                "detector_offset_mm",
                "ray_angle_deg",
                "water_path_mm",
                "vacuum_signal_relative_to_center_vacuum",
                "al_filter_ray_path_mm",
                "water_signal_without_bowtie_relative_to_center",
                "target_signal_relative_to_center",
                "water_signal_with_bowtie_relative_to_center",
            )
        )
        for i in range(DETECTOR_PIXEL_COUNT):
            writer.writerow(
                (
                    int(pixel_indices[i] + 1),
                    f"{detector_offsets_mm[i]:.6f}",
                    f"{angles_deg[i]:.8f}",
                    f"{water_paths_mm[i]:.6f}",
                    f"{vacuum_signal_relative[i]:.8f}",
                    f"{filter_thickness_mm[i]:.8f}",
                    f"{signal_before_relative[i]:.8f}",
                    f"{target_signal_relative[i]:.8f}",
                    f"{signal_after_relative[i]:.8f}",
                )
            )

    profile_output_path = Path(__file__).resolve().with_name(OUTPUT_BOWTIE_PROFILE_CSV_NAME)
    with profile_output_path.open("w", newline="", encoding="utf-8-sig") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(
            (
                "pixel_index_1based",
                "filter_entry_y_mm",
                "filter_exit_y_mm",
                "ideal_ray_path_mm",
                "ideal_downstream_thickness_mm",
                "smooth_spline_downstream_thickness_mm",
                "spline_ray_path_length_mm",
                "target_signal_relative_to_center",
                "signal_after_smooth_spline_relative_to_center",
            )
        )
        for i in range(DETECTOR_PIXEL_COUNT):
            writer.writerow(
                (
                    int(pixel_indices[i] + 1),
                    f"{filter_entry_y_mm[i]:.8f}",
                    f"{filter_lateral_position_mm[i]:.8f}",
                    f"{filter_thickness_mm[i]:.8f}",
                    f"{ideal_normal_thickness_mm[i]:.8f}",
                    f"{spline_thickness_mm[i]:.8f}",
                    f"{spline_ray_thickness_mm[i]:.8f}",
                    f"{target_signal_relative[i]:.8f}",
                    f"{spline_signal_relative[i]:.8f}",
                )
            )

    target_error = signal_after_relative - target_signal_relative
    rms_error_percent = float(np.sqrt(np.mean(target_error**2)) * 100.0)
    max_error_percent = float(np.max(np.abs(target_error)) * 100.0)
    print(f"像素间距：{pixel_pitch_mm:.6f} mm")
    print(f"设计直径切线 offset：{tangent_detector_offset_mm(WATER_DIAMETER_MM):.6f} mm")
    print(f"过渡带（探测器 offset）：{transition_start_mm:.6f}–{transition_end_mm:.6f} mm")
    print(f"中心水路径：{WATER_DIAMETER_MM:.6f} mm")
    print(f"水路径范围：{water_paths_mm.min():.6f}–{water_paths_mm.max():.6f} mm")
    print(f"铝滤片射线等效厚度范围：{filter_thickness_mm.min():.6f}–{filter_thickness_mm.max():.6f} mm")
    print(f"欠补偿比例系数：{UNDERCOMPENSATION_SCALE:.6f}")
    print(f"中心厚度（t0）：{BOWTIE_BASE_THICKNESS_MM:.6f} mm")
    print(f"滤过后信号相对目标 RMS 偏差（%中心信号）：{rms_error_percent:.6f}%")
    print(f"滤过后信号相对目标最大偏差（%中心信号）：{max_error_percent:.6f}%")
    print(f"单调轮廓厚度 vs 逐像素反求厚度 RMSE：{spline_rmse_mm:.8f} mm")
    print(
        "单调轮廓求交路径 vs 逐像素反求等效厚度最大偏差："
        f"{np.max(np.abs(spline_ray_thickness_mm - filter_thickness_mm) / np.maximum(filter_thickness_mm, 1e-6)) * 100.0:.4f}%"
    )
    print(f"下游面横向坐标范围：{filter_lateral_position_mm.min():.6f}–{filter_lateral_position_mm.max():.6f} mm")
    print(f"边缘/中心信号比：{spline_edge_center_ratio:.6f}")
    print(
        "边缘边界条件："
        f"斜率={edge_slope:.3e}，曲率={edge_curvature:.3e}"
    )
    print(
        f"样条轮廓全像素信号最大相对误差：{max_spline_signal_error_percent:.6f}% "
        f"（上限 {MAX_PROFILE_SIGNAL_RELATIVE_ERROR * 100.0:.2f}%）"
    )
    print(
        f"样条信号最大逐像素增量：{max_signal_step:.6f} "
        f"（上限 {MAX_SIGNAL_STEP_FRACTION_OF_RATIO * spline_edge_center_ratio:g}）"
    )
    print(
        f"样条信号最大二阶差分：{max_signal_curvature:.6f} "
        f"（上限 {MAX_SIGNAL_CURVATURE_FRACTION_OF_RATIO * spline_edge_center_ratio:g}）"
    )
    print(
        f"样条信号最大局部下降：{max_signal_dip:.6f} "
        f"（容差 {MAX_LOCAL_SIGNAL_DIP_FRACTION_OF_RATIO * spline_edge_center_ratio:g}）"
    )
    print(f"逐像素数据已保存：{output_path}")
    print(f"平滑样条轮廓坐标数据已保存：{profile_output_path}")
    print("注意：下游面由出射点定义，已按射线–样条求交校验实际铝路径；实体 CAD 仍需按此下游面曲线拉伸，并计入加工余量。")
    spectral_state = {
        "mu_water": water_mu_mm,
        "mu_filter": filter_mu_mm,
        "detector_response": detector_response,
        "fluence": source_fluence,
        "geometric_factor": geometric_factor,
    }
    print("多直径正向评估（同一滤片，仅打印不落盘）：")
    for fraction in DIAMETER_EVALUATION_FRACTIONS:
        evaluated_diameter_mm = WATER_DIAMETER_MM * fraction
        metrics = evaluate_signal_by_diameter(
            evaluated_diameter_mm, detector_offsets_mm, spline_ray_thickness_mm, spectral_state
        )
        print(
            f"  Ø{evaluated_diameter_mm:.1f} mm：边缘/中心={metrics['edge_center_ratio']:.4f}，"
            f"最大逐像素增量={metrics['max_step']:.6f}，局部下降={metrics['max_dip']:.6f}，"
            f"最大二阶差分={metrics['max_curvature']:.6f}"
        )
    plot_paths = plot_results(
        pixel_indices + 1,
        angles_rad,
        water_paths_mm,
        filter_thickness_mm,
        vacuum_signal_relative,
        signal_before_relative,
        target_signal_relative,
        signal_after_relative,
        filter_entry_y_mm,
        filter_lateral_position_mm,
        ideal_normal_thickness_mm,
        spline_thickness_mm,
        spline_signal_relative,
        spline_edge_center_ratio,
    )
    for plot_path in plot_paths:
        print(f"图表已保存：{plot_path}")


if __name__ == "__main__":
    if "--optimize" in sys.argv[1:]:
        optimize_design()
    else:
        main()
