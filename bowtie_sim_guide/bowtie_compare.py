"""加载 bowtie 下游面轮廓，单直径正向计算加/不加滤波器的强度曲线。

输入：bowtie_smooth_profile.csv（由 water_phantom_path_length.py 生成）。
输出：bowtie_signal_D<直径>mm.png（一张图：加滤波器与不加滤波器两条曲线）。
运行：python bowtie_compare.py
参数区：本文件顶部 PHANTOM_DIAMETER_MM，改直径后直接重跑，文件名带直径不覆盖旧结果。
几何、能谱、材料参数及射线求交函数复用 water_phantom_path_length.py，不重复定义。
"""

import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator
from scipy.interpolate import PchipInterpolator

import water_phantom_path_length as design

# ---------------- 参数区 ----------------
# 直径单点定义：修改 water_phantom_path_length.py 的 WATER_DIAMETER_MM 后自动跟随。
PHANTOM_DIAMETER_MM = design.WATER_DIAMETER_MM
PROFILE_CSV_NAME = "bowtie_smooth_profile.csv"
OUTPUT_PLOT_PREFIX = "bowtie_signal_D"
PLOT_DPI = 300


def load_downstream_profile(csv_path: Path):
    """读取 bowtie 下游面轮廓，重建对称 PCHIP，并返回各像素入口 y。"""
    with csv_path.open(encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"轮廓 CSV 为空：{csv_path}")
    entry_y = np.array([float(row["filter_entry_y_mm"]) for row in rows])
    exit_y = np.array([float(row["filter_exit_y_mm"]) for row in rows])
    thickness = np.array(
        [float(row["downstream_thickness_mm"]) for row in rows]
    )
    ray_path_csv = np.array(
        [float(row["ray_path_mm"]) for row in rows]
    )

    # 下游面横坐标是出射点 y_exit；对称化逻辑与原脚本 fit_smooth_spline_profile 一致。
    radius = np.abs(exit_y)
    unique_radius, inverse = np.unique(radius, return_inverse=True)
    summed = np.bincount(inverse, weights=thickness)
    counts = np.bincount(inverse)
    symmetric = summed / counts
    if unique_radius[0] > 0.0:
        unique_radius = np.insert(unique_radius, 0, 0.0)
        symmetric = np.insert(symmetric, 0, float(np.min(thickness)))
    if unique_radius.size < 4:
        raise ValueError("轮廓点不足，无法构造 PCHIP。")
    spline = PchipInterpolator(unique_radius, symmetric)
    return (
        spline,
        float(np.max(unique_radius)),
        float(np.max(symmetric)),
        entry_y,
        ray_path_csv,
    )


def compute_signals(diameter_mm: float, spline, max_y: float, max_t: float, entry_y: np.ndarray):
    """正向计算单直径下逐像素的铝路径、水路径与加/不加滤波器信号。"""
    energies, source_fluence = design.make_source_spectrum()
    pixel_count = design.DETECTOR_PIXEL_COUNT
    pitch = design.DETECTOR_WIDTH_MM / pixel_count
    offsets = (np.arange(pixel_count) - (pixel_count - 1) / 2.0) * pitch
    angles = np.arctan2(offsets, design.SDD_MM)

    mu_water = design.mass_attenuation("H2O", energies, design.WATER_DENSITY_G_CM3)
    mu_filter = design.mass_attenuation(
        design.FILTER_MATERIAL, energies, design.FILTER_DENSITY_G_CM3
    )
    response = design.detector_energy_response(energies, angles)
    geometric = np.cos(angles) ** 3

    water_paths = np.array(
        [
            design.ray_path_length(
                design.SOD_MM,
                design.SDD_MM - design.SOD_MM,
                float(offset),
                diameter_mm / 2.0,
            )
            for offset in offsets
        ]
    )
    weights = (
        np.exp(-water_paths[:, None] * mu_water[None, :])
        * response
        * source_fluence[None, :]
        * geometric[:, None]
    )
    before = np.sum(weights, axis=1)

    al_paths = np.array(
        [
            design.ray_spline_path_length(
                float(entry_y[index]),
                float(angles[index]),
                spline,
                max_y,
                max_t,
            )
            for index in range(pixel_count)
        ]
    )
    after = np.sum(weights * np.exp(-al_paths[:, None] * mu_filter[None, :]), axis=1)
    return offsets, water_paths, al_paths, before, after


def plot_signals(offsets, before, after, diameter_mm: float, output_path: Path):
    """绘制加/不加滤波器曲线，归一化到不加滤波器中心，返回归一化数组。"""
    available_fonts = {font.name for font in font_manager.fontManager.ttflist}
    for font_name in ("Microsoft YaHei", "DengXian", "DejaVu Sans"):
        if font_name in available_fonts:
            plt.rcParams["font.sans-serif"] = [font_name]
            break
    plt.rcParams["axes.unicode_minus"] = False

    center_indices = [(len(offsets) - 1) // 2, len(offsets) // 2]
    reference = float(np.mean(before[center_indices]))
    before_relative = before / reference
    after_relative = after / reference
    before_center_max = float(np.max(before_relative / np.mean(before_relative[center_indices]) ))
    after_center_max = float(np.mean( np.max(after_relative)/after_relative[center_indices]) )

    figure, axes = plt.subplots(figsize=(7.0, 5.0))
    axes.plot(
        offsets, before_relative, color="tab:blue", linewidth=1.4,
        label=f"不加滤波器（中心/最大={before_center_max:.3f}）")
    axes.plot(
        offsets, after_relative, color="tab:orange", linewidth=1.4,
        label=f"加滤波器（中心/最大={after_center_max:.3f}）")
    axes.set_xlabel("探测器位置 (mm)")
    axes.set_ylabel("相对中心信号（不加滤波器中心 = 1，对数）")
    axes.set_title(f"水圆柱 Ø{diameter_mm:g} mm：加/不加 bowtie 的探测器信号")
    # axes.set_yscale("log")
    axes.xaxis.set_major_locator(MaxNLocator(7))
    axes.grid(True, which="both", alpha=0.3)
    axes.legend(loc="upper right")
    figure.tight_layout()
    figure.savefig(output_path, dpi=PLOT_DPI)
    plt.close(figure)
    return before_relative, after_relative


def main() -> None:
    if PHANTOM_DIAMETER_MM <= 0.0:
        raise ValueError("PHANTOM_DIAMETER_MM 必须大于 0。")

    profile_path = Path(__file__).resolve().with_name(PROFILE_CSV_NAME)
    spline, max_y, max_t, entry_y, ray_path_csv = load_downstream_profile(profile_path)
    offsets, water_paths, al_paths, before, after = compute_signals(
        PHANTOM_DIAMETER_MM, spline, max_y, max_t, entry_y
    )

    # 自检（只打印到控制台）：加载的轮廓求交路径应与轮廓 CSV 记录一致。
    max_difference = float(np.max(np.abs(al_paths - ray_path_csv)))
    print(f"加载轮廓自检：求交路径 vs 轮廓记录最大偏差 = {max_difference:.6f} mm")

    output_path = Path(__file__).resolve().with_name(
        f"{OUTPUT_PLOT_PREFIX}{PHANTOM_DIAMETER_MM:g}mm.png"
    )
    before_relative, after_relative = plot_signals(
        offsets, before, after, PHANTOM_DIAMETER_MM, output_path
    )
    center_indices = [(len(offsets) - 1) // 2, len(offsets) // 2]
    edge_indices = [0, -1]
    print(f"水圆柱直径：{PHANTOM_DIAMETER_MM:g} mm")
    print(
        "不加滤波器 中心/边缘 = "
        f"{np.mean(before_relative[center_indices]):.4f} / "
        f"{np.mean(before_relative[edge_indices]):.4f}"
    )
    print(
        "加滤波器   中心/边缘 = "
        f"{np.mean(after_relative[center_indices]):.4f} / "
        f"{np.mean(after_relative[edge_indices]):.4f}"
    )
    print(f"图已保存：{output_path}")


if __name__ == "__main__":
    main()
