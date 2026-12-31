"""按多直径人群约束与 C² B 样条优化 1D 铝 bowtie 的下游面轮廓。

用途：由 100 keV 统一能谱、几何与高斯加权的病人水圆柱直径谱，直接优化下游面厚度
      曲线 T(u)，u=(y_exit/Y_max)²。三次 B 样条保证内部 C²、偶函数构造保证中心
      T'(0)=0 且 T'' 连续、控制增量非负保证单调，从而全区间 C² 连续无折角。
      目标函数最小化加权模体内不均匀度 + 最坏直径稳健项 + 铝厚/曲率惩罚。
输入：本文件顶部「参数区」指定的几何、材料、直径谱与 SPECTRUM_DAT_FILE 指向的统一能谱 .dat。
输出：bowtie_design_results.csv、bowtie_smooth_profile.csv 与 6 张诊断 PNG。
运行：python water_phantom_path_length.py
参数区：下方 SOD_MM 至 PROFILE_BSPLINE_INTERIOR_KNOTS 一段。
"""

import csv
import math
from pathlib import Path
from typing import Any

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator
from scipy.interpolate import BSpline, PchipInterpolator
from scipy.optimize import brentq, minimize
import xraylib

# ---------------- 参数区 ----------------
# 手动修改以下设备与材料参数；长度单位为 mm。
# 参数来源：用户提供的当前几何与 1536 像素；入射谱直接取 GATE 第一阶段导出的能谱。
SOD_MM = 2390.0
SDD_MM = 3380.0
# 设计参考直径：只影响图里画的"水路径"和多直径评估的基准，不影响解析轮廓本身。
WATER_DIAMETER_MM = 230.
DETECTOR_WIDTH_MM = 430.0
DETECTOR_PIXEL_COUNT = 1536
# 入射能谱：与 xray_water_cylinder.py 加载的是同一份统一能谱 .dat，保证数值与 GATE 用同一条谱。
# 该谱已含 100 keV 电子打 W 靶的靶自吸收与 Al 0.8 mm 固定滤过，故此处不再另加球管滤过。
SPECTRUM_DAT_FILE = "../../spec_100kev/tungsten_tar12_al0.8_100kV.dat"
SPECTRUM_MAX_ENERGY_KEV = 100.0
BOWTIE_DISTANCE_FROM_SOURCE_MM = 150.0
# bowtie 自身的基础厚度（专利 CN122398349A 的 t0）：所有射线至少穿过这么多铝，
# 中心厚度即为此值，不为 0。与球管固有滤过（已包含在 GATE 能谱内）是不同位置。
BOWTIE_BASE_THICKNESS_MM = 2.6
# 多直径人群约束：按放疗病人体型取 7 个离散水圆柱直径，高斯权重由 D0、sigma 决定。
# 等中心 FOV = SOD*DETECTOR_WIDTH/SDD ≈ 304 mm；超过它的直径属截断扫描（全视野在水内）。
POPULATION_DIAMETERS_MM = (140.0, 175.0, 210.0, 245.0, 280.0, 315.0, 350.0)
POPULATION_GAUSSIAN_CENTER_MM = 220.0
POPULATION_GAUSSIAN_SIGMA_MM = 50.0
# 均匀性统计只取"水路径 > 该值且离水-空气切线该比例以内"的像素，排除 √ 奇点跳变。
UNIFORMITY_MIN_WATER_PATH_MM = 20.0
UNIFORMITY_TANGENT_FRACTION = 0.9
# 目标 J = Σw·U + THICKNESS_PENALTY_WEIGHT·平均铝厚。
# 其中 U 是模体内等效衰减系数 μ_eff 的不均匀度（预硬化目标）。
THICKNESS_PENALTY_WEIGHT = 0.05
# 第二个目标：探测器灰度动态范围（空气不饱和、中心不光子饥饿）。
# 直接约束全视野空气/模体中心信号比例 S.max()/S.min() ≤ 该值（取人群各直径的最坏值）：
# 无 bowtie 时 Ø280 mm 水模约 409 倍，加 bowtie 后压制到几十倍，
# 使空气区不饱和、中心区不光子饥饿；中心厚度仍为 t0，仅靠边缘加厚实现。
BOWTIE_DYNAMIC_RANGE_MAX = 65.0
# 下游面斜率上界 dT/dy_exit ≤ 该值（mm/mm）：限制空气区加厚的陡度，便于加工与保持平滑。
BOWTIE_EDGE_MAX_SLOPE_MM_PER_MM = 3.0
# 铝厚优化上限（剂量与加工约束），作用于最外通道的射线等效厚度。
BOWTIE_MAX_RAY_THICKNESS_MM = 25.0
# 最外缘最小正斜率 dT/dy_exit (mm/mm)：约束 dT/dy_exit ≥ 该值 × (y_exit/Y_max)，
# 从中心 0 线性增长到边缘该值，保证边缘持续上升、不出现水平平台；仍为 C²。
BOWTIE_EDGE_MIN_SLOPE_MM_PER_MM = 0.6
# 下游面三次 B 样条的内部节点数；三次样条简单节点天然 C²，节点越多形状自由度越高。
PROFILE_BSPLINE_INTERIOR_KNOTS = 6


FILTER_MATERIAL = "Al"
FILTER_DENSITY_G_CM3 = 2.699
# 探测器闪烁体厚度，与 xray_water_cylinder.py 的 DETECTOR_THICKNESS_MM 保持一致。
CS_I_THICKNESS_MM = 0.6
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


def mass_attenuation(material: str, energies_keV: np.ndarray, density_g_cm3: float) -> np.ndarray:
    """返回线性衰减系数，单位 mm^-1。"""
    coefficients_cm = np.array(
        [xraylib.CS_Total_CP(material, float(energy)) for energy in energies_keV],
        dtype=float,
    ) * density_g_cm3
    return coefficients_cm / 10.0


def make_source_spectrum() -> tuple[np.ndarray, np.ndarray]:
    """读取统一能谱 .dat，返回按能量升序的 (能量 keV, 权重)。

    格式与 xray_water_cylinder.py 的 _load_spectrum 一致：首个非空行是 bin 数，
    之后每行 ``能量keV,相对权重``，末行 ``0.000000e+00`` 为结束标记。
    只保留权重为正且不超过 SPECTRUM_MAX_ENERGY_KEV 的能点。
    """
    spectrum_path = Path(__file__).resolve().parent / SPECTRUM_DAT_FILE
    if not spectrum_path.exists():
        raise FileNotFoundError(
            f"找不到统一能谱文件：{spectrum_path}\n"
            "请先运行 python3 spectrum_analyze.py 生成 tungsten_tar12_al0.8_100kV.dat。"
        )
    with spectrum_path.open(encoding="utf-8", errors="ignore") as handle:
        lines = [ln.strip() for ln in handle if ln.strip()]
    if len(lines) < 2 or not lines[0].isdigit() or "," not in lines[1]:
        raise ValueError(
            f"能谱格式不正确：{spectrum_path}\n"
            "需要统一格式（首行空、第 2 行 bin 数、之后每行 能量keV,相对权重）"
        )
    n_bins = int(lines[0])
    rows = [ln.split(",") for ln in lines[1 : 1 + n_bins]]
    if len(rows) != n_bins:
        raise ValueError(f"能谱 bin 数不符：声明 {n_bins}，实际 {len(rows)}（{spectrum_path}）")
    energies_keV = np.array([float(row[0]) for row in rows], dtype=float)
    fluence = np.array([float(row[1]) for row in rows], dtype=float)
    valid = (
        (energies_keV > 0.0)
        & (energies_keV <= SPECTRUM_MAX_ENERGY_KEV)
        & (fluence > 0.0)
    )
    if not np.any(valid):
        raise ValueError(f"{spectrum_path} 中没有有效能点，请检查能谱文件。")
    order = np.argsort(energies_keV[valid])
    return energies_keV[valid][order], fluence[valid][order]


def detector_energy_response(
    energies_keV: np.ndarray, angles_rad: np.ndarray
) -> np.ndarray:
    """计算 600 μm CsI 的近似平均能量沉积响应，结果单位为 keV/入射光子。"""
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


def population_weights() -> np.ndarray:
    """返回高斯加权的 7 点水圆柱直径人群权重（归一化）。"""
    diameters = np.asarray(POPULATION_DIAMETERS_MM, dtype=float)
    weights = np.exp(
        -0.5
        * ((diameters - POPULATION_GAUSSIAN_CENTER_MM) / POPULATION_GAUSSIAN_SIGMA_MM)
        ** 2
    )
    return weights / np.sum(weights)


def solve_downstream_ray_paths(
    spline: BSpline,
    spline_derivative: BSpline,
    entry_y_mm: np.ndarray,
    angles_rad: np.ndarray,
    y_scale_mm: float,
    max_thickness_mm: float,
) -> np.ndarray:
    """向量化阻尼牛顿法求射线与下游面的首次交点，返回射线等效铝厚 (mm)。"""
    tangent = np.tan(angles_rad)
    x = np.full(entry_y_mm.size, BOWTIE_BASE_THICKNESS_MM, dtype=float)
    for _ in range(16):
        y = entry_y_mm + x * tangent
        u = np.clip((y / y_scale_mm) ** 2, 0.0, 1.0)
        residual = x - spline(u)
        derivative = 1.0 - spline_derivative(u) * 2.0 * y * tangent / y_scale_mm**2
        safe_derivative = np.where(np.abs(derivative) > 0.2, derivative, 0.2)
        x = np.clip(
            x - 0.8 * residual / safe_derivative,
            BOWTIE_BASE_THICKNESS_MM,
            max_thickness_mm,
        )
    return x / np.cos(angles_rad)


def build_optimized_profile(spectral_state: dict[str, np.ndarray]) -> dict[str, Any]:
    """以高斯加权多直径等效衰减系数均匀性为目标，优化 C² B 样条下游面轮廓。

    下游面法向厚度 T(u)，u=(y_exit/Y_max)²：三次 B 样条在内部节点天然 C²，
    u 为 y 的偶函数保证中心 T'(0)=0 且 T'' 连续，控制增量非负保证单调不减。

    目标是空气归一化后的等效衰减系数 μ_eff = -ln(S/S_air)/L_water 均匀，
    而非绝对探测器信号 S 均匀：CT 重建用的是 -ln(S/S_air)，若压平 S，
    则 bowtie 对空气的衰减会使边缘归一化透射过高、造成反向杯状（过度补偿）。
    """
    detector_offsets_mm = spectral_state["detector_offsets_mm"]
    angles_rad = spectral_state["angles_rad"]
    base_thickness_mm = BOWTIE_BASE_THICKNESS_MM
    entry_y_mm = spectral_state["entry_y_mm"]
    mu_water_mm = spectral_state["mu_water"]
    mu_filter_mm = spectral_state["mu_filter"]
    detector_response = spectral_state["detector_response"]
    source_fluence = spectral_state["fluence"]
    geometric_factor = spectral_state["geometric_factor"]

    diameter_list = np.asarray(POPULATION_DIAMETERS_MM, dtype=float)
    weights = population_weights()
    center_indices = [(DETECTOR_PIXEL_COUNT - 1) // 2, DETECTOR_PIXEL_COUNT // 2]

    water_paths = {
        diameter: np.array(
            [
                ray_path_length(
                    SOD_MM, SDD_MM - SOD_MM, float(offset_mm), diameter / 2.0
                )
                for offset_mm in detector_offsets_mm
            ],
            dtype=float,
        )
        for diameter in diameter_list
    }
    base_weights = {
        diameter: (
            np.exp(-water_paths[diameter][:, None] * mu_water_mm[None, :])
            * detector_response
            * source_fluence[None, :]
            * geometric_factor[:, None]
            * np.exp(-base_thickness_mm * mu_filter_mm[None, :])
        )
        for diameter in diameter_list
    }
    air_weights = detector_response * source_fluence[None, :] * geometric_factor[:, None]
    uniformity_masks = {
        diameter: (
            (water_paths[diameter] > UNIFORMITY_MIN_WATER_PATH_MM)
            & (
                np.abs(detector_offsets_mm)
                < UNIFORMITY_TANGENT_FRACTION
                * (diameter / 2.0 * SDD_MM / SOD_MM)
            )
        )
        for diameter in diameter_list
    }

    degree = 3
    interior_knots = np.linspace(0.0, 1.0, PROFILE_BSPLINE_INTERIOR_KNOTS + 2)[1:-1]
    knots = np.concatenate(
        ([0.0] * (degree + 1), interior_knots, [1.0] * (degree + 1))
    )
    n_control_points = len(knots) - degree - 1
    n_increments = n_control_points - 1
    max_extra_mm = BOWTIE_MAX_RAY_THICKNESS_MM - base_thickness_mm
    y_scale_mm = float(np.max(np.abs(entry_y_mm))) + BOWTIE_MAX_RAY_THICKNESS_MM * float(
        np.sin(np.max(np.abs(angles_rad)))
    )
    # 控制增量到 T'(u) 的线性映射：T'(u) = Σ Δ_j · Gd[:, j]，
    # 于是 dT/dy_exit = T'(u)·2y_exit/Y_max² ≥ s_edge·(y_exit/Y_max) 等价于 T'(u) ≥ s_edge·Y_max/2。
    slope_u_grid = np.linspace(0.0, 1.0, 41)
    derivative_basis = np.column_stack(
        [
            BSpline(knots, np.eye(n_control_points)[j], degree).derivative()(
                slope_u_grid
            )
            for j in range(n_control_points)
        ]
    )
    slope_matrix = np.cumsum(derivative_basis[:, ::-1], axis=1)[:, ::-1][:, 1:]
    min_du = BOWTIE_EDGE_MIN_SLOPE_MM_PER_MM * y_scale_mm / 2.0
    # dT/dy_exit = T'(u)·2y_exit/Y_max² = T'(u)·2√u/Y_max，作为控制增量的线性函数。
    slope_physical_scale = 2.0 * np.sqrt(slope_u_grid) / y_scale_mm

    def make_spline(increments: np.ndarray) -> BSpline:
        coefficients = np.concatenate(
            ([base_thickness_mm], base_thickness_mm + np.cumsum(increments))
        )
        return BSpline(knots, coefficients, degree)

    # 缓存最近一次求交结果，供目标函数与动态范围约束共用（SLSQP 在同一点调用两者）。
    cached_key: tuple[bytes, float] | None = None
    cached_state: tuple[float, float] = (0.0, 0.0)

    def evaluate(increments: np.ndarray) -> tuple[float, float]:
        """返回 (预硬化目标函数 J, 全视野信号动态范围 max(S.max()/S.min()))。"""
        nonlocal cached_key, cached_state
        key = (increments.tobytes(), BOWTIE_MAX_RAY_THICKNESS_MM)
        if key == cached_key:
            return cached_state
        spline = make_spline(increments)
        ray_path_mm = solve_downstream_ray_paths(
            spline,
            spline.derivative(),
            entry_y_mm,
            angles_rad,
            y_scale_mm,
            BOWTIE_MAX_RAY_THICKNESS_MM * 2.0,
        )
        filter_transmission = np.exp(
            -(ray_path_mm - base_thickness_mm)[:, None] * mu_filter_mm[None, :]
        )
        air_signal = np.sum(
            air_weights * np.exp(-ray_path_mm[:, None] * mu_filter_mm[None, :]), axis=1
        )
        excess = np.empty(diameter_list.size, dtype=float)
        dynamic_range = 0.0
        for index, diameter in enumerate(diameter_list):
            signal = np.sum(base_weights[diameter] * filter_transmission, axis=1)
            mask = uniformity_masks[diameter]
            effective_mu = -np.log(signal[mask] / air_signal[mask]) / water_paths[diameter][mask]
            excess[index] = effective_mu.max() / effective_mu.min() - 1.0
            dynamic_range = max(dynamic_range, float(signal.max() / signal.min()))
        objective_value = float(
            np.dot(weights, excess)
            + THICKNESS_PENALTY_WEIGHT * np.mean(ray_path_mm)
        )
        cached_key, cached_state = key, (objective_value, dynamic_range)
        return cached_state

    result = minimize(
        lambda increments: evaluate(increments)[0],
        np.full(n_increments, max_extra_mm / n_increments),
        method="SLSQP",
        bounds=[(0.0, max_extra_mm)] * n_increments,
        constraints=(
            {"type": "ineq", "fun": lambda increments: max_extra_mm - np.sum(increments)},
            {"type": "ineq", "fun": lambda increments: slope_matrix @ increments - min_du},
            {
                "type": "ineq",
                "fun": lambda increments: BOWTIE_EDGE_MAX_SLOPE_MM_PER_MM
                - (slope_matrix @ increments) * slope_physical_scale,
            },
            {
                "type": "ineq",
                "fun": lambda increments: BOWTIE_DYNAMIC_RANGE_MAX
                - evaluate(increments)[1],
            },
        ),
        options={"maxiter": 200, "ftol": 1e-7},
    )
    if not result.success:
        raise RuntimeError(f"bowtie 轮廓优化未收敛：{result.message}")

    spline = make_spline(result.x)
    spline_derivative = spline.derivative()
    thickness_spline = lambda y_mm: float(
        spline(np.clip((abs(float(y_mm)) / y_scale_mm) ** 2, 0.0, 1.0))
    )
    max_normal_thickness = float(np.max(spline(np.linspace(0.0, 1.0, 2001))))
    ray_path_mm = solve_downstream_ray_paths(
        spline,
        spline_derivative,
        entry_y_mm,
        angles_rad,
        y_scale_mm,
        BOWTIE_MAX_RAY_THICKNESS_MM * 2.0,
    )
    exact_ray_path_mm = compute_spline_ray_paths(
        entry_y_mm,
        angles_rad,
        thickness_spline,
        y_scale_mm,
        max_normal_thickness,
    )
    lateral_position_mm = entry_y_mm + exact_ray_path_mm * np.sin(angles_rad)
    spline_thickness_mm = np.array(
        [thickness_spline(y) for y in lateral_position_mm], dtype=float
    )
    exit_y_max_mm = float(np.max(np.abs(lateral_position_mm)))
    u_edge = (exit_y_max_mm / y_scale_mm) ** 2
    edge_slope = float(
        spline_derivative(u_edge) * 2.0 * exit_y_max_mm / y_scale_mm**2
    )
    edge_curvature = float(
        spline.derivative(2)(u_edge) * (2.0 * exit_y_max_mm / y_scale_mm**2) ** 2
        + spline_derivative(u_edge) * 2.0 / y_scale_mm**2
    )

    air_signal = np.sum(
        air_weights
        * np.exp(-exact_ray_path_mm[:, None] * mu_filter_mm[None, :]),
        axis=1,
    )
    population_metrics = []
    for diameter, weight in zip(diameter_list, weights):
        signal = np.sum(
            base_weights[diameter]
            * np.exp(
                -(exact_ray_path_mm - base_thickness_mm)[:, None]
                * mu_filter_mm[None, :]
            ),
            axis=1,
        )
        relative = signal / np.mean(signal[center_indices])
        mask = uniformity_masks[diameter]
        effective_mu = -np.log(signal[mask] / air_signal[mask]) / water_paths[diameter][mask]
        valid = water_paths[diameter] > UNIFORMITY_MIN_WATER_PATH_MM
        mu_valid = -np.log(signal[valid] / air_signal[valid]) / water_paths[diameter][valid]
        center_mu = np.median(mu_valid[len(mu_valid) // 2 - 2 : len(mu_valid) // 2 + 2])
        population_metrics.append(
            {
                "diameter_mm": float(diameter),
                "weight": float(weight),
                "uniformity_excess": float(
                    effective_mu.max() / effective_mu.min() - 1.0
                ),
                "mu_eff_edge_center": float(
                    np.mean(np.concatenate((mu_valid[:2], mu_valid[-2:]))) / center_mu
                ),
                "edge_center_ratio": float(np.mean(relative[[0, -1]])),
                "dynamic_range": float(signal.max() / signal.min()),
            }
        )
    return {
        "lateral_position_mm": lateral_position_mm,
        "spline_thickness_mm": spline_thickness_mm,
        "spline_ray_thickness_mm": exact_ray_path_mm,
        "ray_thickness_mm": ray_path_mm,
        "edge_slope": edge_slope,
        "edge_curvature": edge_curvature,
        "objective": float(evaluate(result.x)[0]),
        "population_metrics": population_metrics,
    }


def validate_parameters() -> None:
    positive_values = (
        SOD_MM,
        SDD_MM,
        WATER_DIAMETER_MM,
        DETECTOR_WIDTH_MM,
        DETECTOR_PIXEL_COUNT,
        SPECTRUM_MAX_ENERGY_KEV,
        CS_I_THICKNESS_MM,
        WATER_DENSITY_G_CM3,
        FILTER_DENSITY_G_CM3,
        CSI_DENSITY_G_CM3,
        POPULATION_GAUSSIAN_CENTER_MM,
        POPULATION_GAUSSIAN_SIGMA_MM,
        UNIFORMITY_MIN_WATER_PATH_MM,
        BOWTIE_MAX_RAY_THICKNESS_MM,
        BOWTIE_EDGE_MIN_SLOPE_MM_PER_MM,
        BOWTIE_EDGE_MAX_SLOPE_MM_PER_MM,
        BOWTIE_DYNAMIC_RANGE_MAX,
    )
    if any(value <= 0.0 for value in positive_values):
        raise ValueError("脚本顶部的几何、球管、材料和人群分布参数必须全部大于 0。")
    if BOWTIE_BASE_THICKNESS_MM < 0.0:
        raise ValueError("bowtie 基础厚度不能为负数。")
    if SDD_MM <= SOD_MM + WATER_DIAMETER_MM / 2.0:
        raise ValueError("SDD 必须足够大，使探测器中心位于水圆柱远侧之外。")
    if DETECTOR_PIXEL_COUNT < 2:
        raise ValueError("DETECTOR_PIXEL_COUNT 至少为 2。")
    if BOWTIE_MAX_RAY_THICKNESS_MM <= BOWTIE_BASE_THICKNESS_MM:
        raise ValueError("BOWTIE_MAX_RAY_THICKNESS_MM 必须大于 bowtie 基础厚度。")
    if not POPULATION_DIAMETERS_MM or any(
        diameter <= 0.0 for diameter in POPULATION_DIAMETERS_MM
    ):
        raise ValueError("POPULATION_DIAMETERS_MM 必须非空且全部大于 0。")
    if not 0.0 < UNIFORMITY_TANGENT_FRACTION <= 1.0:
        raise ValueError("UNIFORMITY_TANGENT_FRACTION 必须在 (0, 1] 内。")
    if PROFILE_BSPLINE_INTERIOR_KNOTS < 1:
        raise ValueError("PROFILE_BSPLINE_INTERIOR_KNOTS 至少为 1。")


def plot_results(
    pixel_indices: np.ndarray,
    angles_rad: np.ndarray,
    water_paths_mm: np.ndarray,
    filter_thickness_mm: np.ndarray,
    vacuum_signal_relative: np.ndarray,
    signal_before_relative: np.ndarray,
    signal_after_relative: np.ndarray,
    filter_entry_y_mm: np.ndarray,
    filter_lateral_position_mm: np.ndarray,
    spline_thickness_mm: np.ndarray,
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
    signal_ax.plot(pixel_indices, signal_after_relative, label="加 Bowtie", color="tab:orange")
    signal_ax.set_yscale("log")
    signal_figure.suptitle("水模体信号：加与不加 Bowtie")
    signal_ax.set_xlabel("探测器像素编号")
    signal_ax.set_ylabel("相对中心水模体信号（对数轴）")
    signal_ax.xaxis.set_major_locator(MaxNLocator(5))
    signal_ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
    )
    signal_ax.grid(alpha=0.3, which="major")
    signal_figure.tight_layout(pad=0.7, rect=(0.0, 0.0, 1.0, 0.86))
    signal_path = Path(__file__).resolve().with_name(OUTPUT_PHANTOM_SIGNAL_PLOT_NAME)
    signal_figure.savefig(signal_path, dpi=PLOT_DPI)
    figures.append(signal_figure)

    profile_figure, profile_ax = plt.subplots(figsize=(11.0 / 2.54, 7.0 / 2.54))
    profile_order = np.argsort(filter_lateral_position_mm)
    sorted_position_mm = filter_lateral_position_mm[profile_order]
    sorted_spline_thickness_mm = spline_thickness_mm[profile_order]
    profile_ax.fill_between(
        sorted_position_mm,
        0.0,
        sorted_spline_thickness_mm,
        color="tab:orange",
        alpha=0.18,
        label="铝实体截面",
    )
    profile_ax.plot(
        sorted_position_mm,
        sorted_spline_thickness_mm,
        color="tab:orange",
        linewidth=1.6,
        label="下游面轮廓",
    )
    profile_ax.axhline(0.0, color="black", linewidth=1.0, label="平直上游面")
    profile_ax.set_xlabel("下游面出射点横向坐标 y_exit (mm)")
    profile_ax.set_ylabel("下游面沿中心射线方向的厚度 (mm)")
    profile_ax.set_title("Bowtie 下游面截面（由出射点定义）")
    profile_ax.grid(alpha=0.3)
    profile_handles, profile_labels = profile_ax.get_legend_handles_labels()
    profile_figure.legend(
        profile_handles,
        profile_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=3,
    )
    profile_figure.tight_layout(pad=0.7, rect=(0.0, 0.14, 1.0, 1.0))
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
    spectral_state = {
        "mu_water": water_mu_mm,
        "mu_filter": filter_mu_mm,
        "detector_response": detector_response,
        "fluence": source_fluence,
        "geometric_factor": np.cos(angles_rad) ** 3,
        "detector_offsets_mm": detector_offsets_mm,
        "angles_rad": angles_rad,
        "entry_y_mm": BOWTIE_DISTANCE_FROM_SOURCE_MM * np.tan(angles_rad),
    }

    water_transmission = np.exp(-water_paths_mm[:, None] * water_mu_mm[None, :])
    # 每像素信号按探测器平面单位面积计：含反平方、斜入射投影和 CsI 斜程修正。
    geometric_factor = np.cos(angles_rad) ** 3
    # 假设源的空间强度均匀；统一能谱用于所有像素方向。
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

    # 上游面取距源 BOWTIE_DISTANCE_FROM_SOURCE_MM 的 x=0 平面，入口 y=d*tan(theta)；
    # 下游面厚度 t(y_exit)=L*cos(theta)、横向坐标 y_exit=y_entry+L*sin(theta)，
    # 因此射线与下游面的交点就是出射点，求交得到的 L 即实际铝路径。
    filter_entry_y_mm = spectral_state["entry_y_mm"]
    profile_state = build_optimized_profile(spectral_state)
    filter_thickness_mm = profile_state["ray_thickness_mm"]
    filter_lateral_position_mm = profile_state["lateral_position_mm"]
    spline_thickness_mm = profile_state["spline_thickness_mm"]
    spline_ray_thickness_mm = profile_state["spline_ray_thickness_mm"]
    edge_slope = profile_state["edge_slope"]
    edge_curvature = profile_state["edge_curvature"]
    print(
        f"轮廓：中心 {filter_thickness_mm[DETECTOR_PIXEL_COUNT // 2]:.3f} mm，"
        f"最外通道 {filter_thickness_mm[-1]:.3f} mm，"
        f"目标函数 J={profile_state['objective']:.4f}"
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
                "ray_path_mm",
                "downstream_thickness_mm",
            )
        )
        for i in range(DETECTOR_PIXEL_COUNT):
            writer.writerow(
                (
                    int(pixel_indices[i] + 1),
                    f"{filter_entry_y_mm[i]:.8f}",
                    f"{filter_lateral_position_mm[i]:.8f}",
                    f"{spline_ray_thickness_mm[i]:.8f}",
                    f"{spline_thickness_mm[i]:.8f}",
                )
            )

    print(f"像素间距：{pixel_pitch_mm:.6f} mm")
    print(f"中心水路径：{WATER_DIAMETER_MM:.6f} mm")
    print(f"水路径范围：{water_paths_mm.min():.6f}–{water_paths_mm.max():.6f} mm")
    print(f"铝滤片射线等效厚度范围：{filter_thickness_mm.min():.6f}–{filter_thickness_mm.max():.6f} mm")
    print(f"下游面横向坐标范围：{filter_lateral_position_mm.min():.6f}–{filter_lateral_position_mm.max():.6f} mm")
    print(f"边缘/中心信号比：{spline_edge_center_ratio:.6f}")
    print(f"最外缘法向厚度斜率：{edge_slope:.3f} mm/mm（曲率 {edge_curvature:.3f} /mm）")
    print(f"逐像素数据已保存：{output_path}")
    print(f"平滑样条轮廓坐标数据已保存：{profile_output_path}")
    print("注意：下游面由出射点定义，实体 CAD 按此下游面曲线拉伸，并计入加工余量。")
    print("多直径人群匹配度（同一滤片，仅打印不落盘；μ_eff 边缘/中心 <1 为反向杯状、>1 为杯状）：")
    for metrics in profile_state["population_metrics"]:
        print(
            f"  Ø{metrics['diameter_mm']:.0f} mm（权重 {metrics['weight']:.3f}）："
            f"μ_eff不均匀度={metrics['uniformity_excess']:.3f}，"
            f"μ_eff边缘/中心={metrics['mu_eff_edge_center']:.3f}，"
            f"全视野动态范围={metrics['dynamic_range']:.2f}倍"
        )
    plot_paths = plot_results(
        pixel_indices + 1,
        angles_rad,
        water_paths_mm,
        filter_thickness_mm,
        vacuum_signal_relative,
        signal_before_relative,
        signal_after_relative,
        filter_entry_y_mm,
        filter_lateral_position_mm,
        spline_thickness_mm,
    )
    for plot_path in plot_paths:
        print(f"图表已保存：{plot_path}")


if __name__ == "__main__":
    main()
