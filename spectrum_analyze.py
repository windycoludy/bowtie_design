#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第二阶段：读取 ROOT，分析近距能谱平面数据
============================================

本阶段只消费第一阶段生成的 ROOT 相空间数据，不再运行 Geant4：

  raw/plane_gamma.root            （也兼容旧的平铺 plane_gamma.root）
  raw/run_summary.json            （可选，用于补充运行耗时等信息）

输出：

  report.md                       人类可读的分析报告（文字结论 + 图表链接）
  figures/fluence_position.png    能量通量空间分布 + 边缘剖面
  figures/energy_fluence_2d.png   探测平面 128×128 能量通量图
  figures/spectra_by_position.png 4×4 分区计数谱（横轴能量、纵轴计数）
  figures/spectrum_total.png      总能谱（横轴能量、纵轴计数）
  spectrum_for_gate.txt           GATE GenericSource 可直接加载的外部能谱（能量 MeV + 光子数权重）

ROOT 是唯一原始真相。不再生成 npy/npz 等需要再用代码转换的中间格式；
所有数值结论直接由 ROOT 现场计算后写入报告。

参数只从下方 `CONFIG` 修改，不使用命令行参数。核心参数显式写在本文件，
不从任何 json 读取；需与 `spectrum_simulate.py` 的 `CONFIG` 保持一致。
"""

from __future__ import annotations

import glob
import json
import os
import sys
from typing import Any

import numpy as np

# ----------------------------------------------------------------------------
# 主要参数：只在这里修改，拒绝命令行与 json 注入；需与 spectrum_simulate.py 的 CONFIG 一致
# ----------------------------------------------------------------------------
CONFIG = {
    "output_dir": "../spec_100kev",
    "energy_keV": 100.0,
    "n_primaries": 1_200_000_000,
    "sod_mm": 2390.0,
    "near_distance_mm": 100.0,
    "near_half_angle_deg": 3.639461342254748,
    "regions": 4,
    "bin_width_keV": 2.0,
    "plot_bin_width_keV": 3.0,
    "energy_fluence_bins": 4,
}

# 新脚本不构建水模，只用其半径判断近平面是否仍在水模之前
WATER_RADIUS_MM = 100.0


def load_json(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_run_summary(out_dir: str) -> tuple[dict[str, Any] | None, str | None]:
    for rel in ("raw/run_summary.json", "spectrum_summary.json"):
        path = os.path.join(out_dir, rel)
        if os.path.exists(path):
            return load_json(path), rel
    return None, None


def find_root_files(out_dir: str) -> list[str]:
    paths: list[str] = []
    for pattern in (
        os.path.join(out_dir, "raw", "plane_gamma*.root"),
        os.path.join(out_dir, "plane_gamma*.root"),
        os.path.join(out_dir, "raw", "jobs", "job*", "output", "plane_gamma*.root"),
        os.path.join(out_dir, "jobs", "job*", "output", "plane_gamma*.root"),
    ):
        paths.extend(glob.glob(pattern))
    return sorted(paths)


def validate_config() -> None:
    if float(CONFIG["n_primaries"]) <= 0:
        raise ValueError("CONFIG['n_primaries'] 必须 > 0，无法做每电子归一化")
    if int(CONFIG["regions"]) < 1:
        raise ValueError("CONFIG['regions'] 必须 >= 1")
    if float(CONFIG["bin_width_keV"]) <= 0:
        raise ValueError("CONFIG['bin_width_keV'] 必须 > 0")
    near_distance = float(CONFIG["near_distance_mm"])
    sod = float(CONFIG["sod_mm"])
    half_angle = float(CONFIG["near_half_angle_deg"])
    if near_distance <= 40.0:
        raise ValueError("近平面必须放在铝滤片之后")
    if near_distance >= sod - WATER_RADIUS_MM:
        raise ValueError("近平面必须放在水模之前")
    if not 0 < half_angle < 90:
        raise ValueError("near_half_angle_deg 必须在 (0, 90) 内")


def near_plane_geometry() -> dict[str, np.ndarray | float]:
    regions = int(CONFIG["regions"])
    half = float(CONFIG["near_distance_mm"]) * np.tan(
        np.deg2rad(float(CONFIG["near_half_angle_deg"])))
    return {
        "width_mm": 2.0 * half,
        "half_mm": half,
        "z_mm": float(CONFIG["near_distance_mm"]) - float(CONFIG["sod_mm"]),
        "region_edges_x_mm": np.linspace(-half, half, regions + 1),
        "region_edges_y_mm": np.linspace(-half, half, regions + 1),
    }


def iter_gamma_arrays(root_files: list[str]):
    import uproot

    for path in root_files:
        with uproot.open(path) as root_file:
            for key in root_file.keys():
                obj = root_file[key]
                if not hasattr(obj, "arrays"):
                    continue
                arrays = obj.arrays(library="np")
                if "ParticleName" not in arrays:
                    continue
                names = np.asarray(arrays["ParticleName"], dtype=str)
                mask = names == "gamma"
                if not np.any(mask):
                    continue
                yield {name: np.asarray(value)[mask] for name, value in arrays.items()}


def bin_gamma_events(root_files: list[str],
                     geo: dict[str, np.ndarray | float]) -> dict[str, Any]:
    regions = int(CONFIG["regions"])
    bin_width = float(CONFIG["bin_width_keV"])
    max_energy = float(CONFIG["energy_keV"])
    n_bins = int(np.ceil(max_energy / bin_width))
    spectrum = np.zeros((regions, regions, n_bins), dtype=np.float64)
    counts = np.zeros((regions, regions, n_bins), dtype=np.float64)
    x_edges = np.asarray(geo["region_edges_x_mm"], dtype=float)
    y_edges = np.asarray(geo["region_edges_y_mm"], dtype=float)
    fluence_x: list[np.ndarray] = []
    fluence_y: list[np.ndarray] = []
    fluence_w: list[np.ndarray] = []
    gamma_count = 0
    binned_count = 0
    outside_count = 0
    energy_overflow = 0

    for arrays in iter_gamma_arrays(root_files):
        gamma_count += int(len(arrays["ParticleName"]))
        if "KineticEnergy" not in arrays:
            continue
        energy_mev = np.asarray(arrays["KineticEnergy"], dtype=float)
        energy_kev = energy_mev * 1000.0

        pos_x = pos_y = None
        for key_x, key_y in (
            ("Position_X", "Position_Y"),
            ("PrePosition_X", "PrePosition_Y"),
            ("PostPosition_X", "PostPosition_Y"),
        ):
            if key_x in arrays and key_y in arrays:
                pos_x = np.asarray(arrays[key_x], dtype=float)
                pos_y = np.asarray(arrays[key_y], dtype=float)
                break
        if pos_x is None:
            raise RuntimeError("PhaseSpaceActor 输出中没有位置坐标分支")

        ix = np.searchsorted(x_edges, pos_x, side="right") - 1
        iy = np.searchsorted(y_edges, pos_y, side="right") - 1
        inside = ((ix >= 0) & (ix < regions) & (iy >= 0) & (iy < regions))
        outside_count += int(np.count_nonzero(~inside))

        ibin = np.floor(energy_kev / bin_width).astype(int)
        # 端点能量（恰好等于上限）归入最后一个 bin，避免被误判为溢出
        ibin[energy_kev >= max_energy] = n_bins - 1
        valid_energy = (ibin >= 0) & (ibin < n_bins)
        energy_overflow += int(np.count_nonzero(~valid_energy))

        valid = inside & valid_energy
        binned_count += int(np.count_nonzero(valid))
        np.add.at(spectrum, (iy[valid], ix[valid], ibin[valid]), energy_mev[valid])
        np.add.at(counts, (iy[valid], ix[valid], ibin[valid]), 1.0)

        fluence_x.append(pos_x[valid])
        fluence_y.append(pos_y[valid])
        fluence_w.append(energy_mev[valid])

    edges = np.arange(n_bins + 1, dtype=float) * bin_width
    return {
        "spectrum_absolute_MeV": spectrum,
        "counts_absolute": counts,
        "energy_edges_keV": edges,
        "fluence_x_mm": np.concatenate(fluence_x) if fluence_x else np.array([]),
        "fluence_y_mm": np.concatenate(fluence_y) if fluence_y else np.array([]),
        "fluence_weights_MeV": np.concatenate(fluence_w) if fluence_w else np.array([]),
        "gamma_count": gamma_count,
        "binned_count": binned_count,
        "outside_count": outside_count,
        "energy_overflow": energy_overflow,
    }


def save_figures(spectrum: np.ndarray, counts: np.ndarray, edges: np.ndarray,
                 x_edges: np.ndarray, y_edges: np.ndarray,
                 fluence_x: np.ndarray, fluence_y: np.ndarray,
                 fluence_weights: np.ndarray,
                 figures_dir: str, plot_bin_width_keV: float,
                 energy_fluence_bins: int) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    centers = 0.5 * (edges[:-1] + edges[1:])
    xc = 0.5 * (x_edges[:-1] + x_edges[1:])
    yc = 0.5 * (y_edges[:-1] + y_edges[1:])
    fluence = spectrum.sum(axis=2)
    paths: list[str] = []

    # 图1：通量空间分布 + 边缘剖面
    fig = plt.figure(figsize=(8.6, 6.4))
    gs = fig.add_gridspec(
        2, 2,
        width_ratios=(5, 1.2),
        height_ratios=(1, 5),
        wspace=0.06,
        hspace=0.06,
    )
    axm = fig.add_subplot(gs[1, 0])
    axt = fig.add_subplot(gs[0, 0], sharex=axm)
    axr = fig.add_subplot(gs[1, 1], sharey=axm)
    im = axm.pcolormesh(x_edges, y_edges, fluence, cmap="inferno", shading="flat")
    axm.set_xlabel("X (mm)")
    axm.set_ylabel("Y (mm)")
    axt.plot(xc, fluence.sum(axis=0), color="black", lw=1.2)
    axt.set_ylabel("Σy F")
    axt.tick_params(labelbottom=False)
    axr.plot(fluence.sum(axis=1), yc, color="black", lw=1.2)
    axr.set_xlabel("Σx F")
    axr.tick_params(labelleft=False)
    fig.colorbar(im, ax=axr, label="Energy fluence (MeV/e⁻)")
    path = os.path.join(figures_dir, "fluence_position.png")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    paths.append(path)

    # 图2：探测平面能量通量二维图，X/Y 为物理坐标
    fig, ax = plt.subplots(figsize=(7.6, 6.4))
    _, _, _, img = ax.hist2d(
        fluence_x, fluence_y,
        bins=energy_fluence_bins,
        range=[[x_edges[0], x_edges[-1]], [y_edges[0], y_edges[-1]]],
        weights=fluence_weights,
        cmap="viridis",
    )
    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax.set_title(
        f"Energy fluence on detection plane, "
        f"{energy_fluence_bins}×{energy_fluence_bins} bins")
    fig.colorbar(img, ax=ax, label="Energy fluence (MeV/e⁻/bin)")
    fig.tight_layout()
    path = os.path.join(figures_dir, "energy_fluence_2d.png")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    paths.append(path)

    # 图3：分区计数谱（横轴能量、纵轴计数），按指定 bin 宽合并以降低噪声
    raw_width = float(edges[1] - edges[0])
    max_energy = float(edges[-1])
    if plot_bin_width_keV <= 0:
        raise ValueError("绘图 bin 宽必须 > 0 keV")
    if plot_bin_width_keV + 1e-9 < raw_width:
        raise ValueError(
            f"绘图 bin 宽 {plot_bin_width_keV:g} keV 不能小于原始 bin 宽 {raw_width:g} keV")
    raw_centers = 0.5 * (edges[:-1] + edges[1:])
    n_new = int(np.ceil(max_energy / plot_bin_width_keV))
    new_edges = np.arange(n_new + 1, dtype=float) * plot_bin_width_keV
    new_edges[-1] = max_energy
    group = np.minimum((raw_centers / plot_bin_width_keV).astype(int), n_new - 1)
    assign = np.zeros((len(raw_centers), n_new), dtype=float)
    assign[np.arange(len(raw_centers)), group] = 1.0
    rebinned = counts @ assign
    rebinned_centers = 0.5 * (new_edges[:-1] + new_edges[1:])
    regions = counts.shape[0]
    fig, axs = plt.subplots(regions, regions, figsize=(12, 9),
                            sharex=True, sharey=True, squeeze=False)
    for iy in range(regions):
        for ix in range(regions):
            ax = axs[regions - 1 - iy, ix]
            ax.plot(rebinned_centers, rebinned[iy, ix], lw=1.2)
            ax.text(
                0.03, 0.82,
                f"x={xc[ix]:.1f}, y={yc[iy]:.1f} mm",
                transform=ax.transAxes,
                fontsize=7,
            )
            ax.grid(alpha=0.25, lw=0.5)
            ax.set_ylim(bottom=0)
    for ax in axs[-1, :]:
        ax.set_xlabel("Energy (keV)")
    for ax in axs[:, 0]:
        ax.set_ylabel("Counts / bin")
    fig.suptitle(
        f"Photon counts by position, {plot_bin_width_keV:g} keV/bin", fontsize=13)
    fig.tight_layout()
    path = os.path.join(figures_dir, "spectra_by_position.png")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    paths.append(path)

    # 图4：总能谱（横轴能量、纵轴计数），保留原始能量分辨率
    total = counts.sum(axis=(0, 1))
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.step(centers, total, where="mid", lw=1.5)
    ax.set_xlabel("Energy (keV)")
    ax.set_ylabel("Counts / bin")
    ax.set_title("Total photon spectrum (counts)")
    ax.grid(alpha=0.3, lw=0.5)
    fig.tight_layout()
    path = os.path.join(figures_dir, "spectrum_total.png")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    paths.append(path)

    return paths


def export_spectrum_txt(counts_3d: np.ndarray, edges_keV: np.ndarray,
                        out_dir: str, n_primaries: int) -> tuple[str, int]:
    """把近平面光子数谱导出为 GATE GenericSource 可直接加载的 txt。

    两列：第 1 列能量（MeV，bin 中心），第 2 列权重（该 bin 内光子数）。
    GATE 侧用 ``np.loadtxt(path, unpack=True)`` 读入后分别赋给
    ``source.energy.spectrum_energies`` / ``spectrum_weights``，
    配合 ``source.energy.type = "spectrum_discrete"`` 使用；权重无需归一化。

    注意：水模体源需要的是“光子数谱”，因此这里用 counts 而不是能量通量谱
    （能量通量按能量加权，直接当源会偏袒高能光子）。
    """
    total_counts = counts_3d.sum(axis=(0, 1))
    centers_MeV = 0.5 * (edges_keV[:-1] + edges_keV[1:]) / 1000.0
    mask = total_counts > 0
    if not np.any(mask):
        raise RuntimeError("能谱没有任何计数，无法导出 GATE 输入能谱")
    energies = centers_MeV[mask]
    weights = total_counts[mask]
    path = os.path.join(out_dir, "spectrum_for_gate.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write("# GATE GenericSource 外部能谱（spectrum_discrete）\n")
        f.write(f"# 由 spectrum_analyze.py 生成：{n_primaries:,} 个电子，"
                f"{int(weights.sum()):,} 个近平面 gamma\n")
        f.write("# 第 1 列：能量 (MeV, bin 中心)；第 2 列：权重 (该 bin 光子数，GATE 内部归一化)\n")
        f.write("# 用法：e, w = np.loadtxt(file, unpack=True); "
                "src.energy.type='spectrum_discrete'; "
                "src.energy.spectrum_energies=e; src.energy.spectrum_weights=w\n")
        for energy, weight in zip(energies, weights):
            f.write(f"{energy:.8g} {weight:.8g}\n")
    return path, int(weights.size)


def export_xcist_dat(counts_3d: np.ndarray, edges_keV: np.ndarray,
                     out_dir: str, energy_keV: float) -> tuple[str, int]:
    """导出 xcist 同款统一能谱 .dat（供 xray_water_cylinder.py 加载）。

    格式：首行空行、第 2 行 bin 数、之后每行 ``能量keV,归一化权重``
    （%.6e，权重和为 1），末行 ``0.000000e+00``。
    能量取 bin 中心（bin_width/2 起，步长 bin_width，至 energy_keV），
    仅保留计数非零的 bin，与 tungsten_tar12_al0.8_120kV.dat 一致。
    """
    total_counts = counts_3d.sum(axis=(0, 1))
    centers_keV = 0.5 * (edges_keV[:-1] + edges_keV[1:])
    mask = total_counts > 0
    if not np.any(mask):
        raise RuntimeError("能谱没有任何计数，无法导出 xcist 能谱")
    energies = centers_keV[mask]
    weights = total_counts[mask] / float(total_counts[mask].sum())
    filename = f"tungsten_tar12_al0.8_{energy_keV:g}kV.dat"
    path = os.path.join(out_dir, filename)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n")
        f.write(f"{energies.size}\n")
        for energy, weight in zip(energies, weights):
            f.write(f"{energy:.6e},{weight:.6e}\n")
        f.write("0.000000e+00\n")
    return path, int(energies.size)


def save_report(out_dir: str,
                run_summary: dict[str, Any] | None,
                run_summary_source: str | None,
                root_files: list[str], n_primaries: int,
                gamma_count: int, binned_count: int,
                outside_count: int, energy_overflow: int,
                spectrum: np.ndarray, edges: np.ndarray,
                x_edges: np.ndarray, y_edges: np.ndarray,
                total_absolute: float, plot_bin_width_keV: float,
                energy_fluence_bins: int,
                spectrum_txt_path: str | None = None,
                spectrum_txt_bins: int = 0) -> str:
    fluence = spectrum.sum(axis=2)
    xc = 0.5 * (x_edges[:-1] + x_edges[1:])
    yc = 0.5 * (y_edges[:-1] + y_edges[1:])
    total_per_e = total_absolute / float(n_primaries)
    yield_per_e = gamma_count / float(n_primaries)
    mean_kev = 1000.0 * total_absolute / gamma_count if gamma_count else 0.0
    rel_stat = 1.0 / np.sqrt(gamma_count) if gamma_count else 0.0

    max_iy, max_ix = np.unravel_index(int(np.argmax(fluence)), fluence.shape)
    min_iy, min_ix = np.unravel_index(int(np.argmin(fluence)), fluence.shape)
    max_value = float(fluence[max_iy, max_ix])
    min_value = float(fluence[min_iy, min_ix])
    ratio = max_value / min_value if min_value > 0 else float("inf")
    plane_size = float(x_edges[-1] - x_edges[0])

    if gamma_count:
        headline = (
            f"本次模拟发射 {n_primaries:,} 个 {float(CONFIG['energy_keV']):g} keV 电子，"
            f"近平面记录到 {gamma_count:,} 个 gamma，产额为 "
            f"{yield_per_e:.3g} gamma/e⁻；到达平面的平均光子能量约 "
            f"{mean_kev:.1f} keV，累计能量通量为 {total_per_e:.3g} MeV/e⁻。"
            f"全局计数的统计不确定度约 {rel_stat:.1%}。"
        )
    else:
        headline = (
            f"本次模拟发射 {n_primaries:,} 个电子，但近平面没有记录到 gamma；"
            "本报告中的通量和能谱均为零。"
        )

    lines = [
        "# 近距能谱平面分析结果",
        "",
        "## 结论",
        "",
        headline,
        "",
        f"能量通量最高的分区位于 x={xc[max_ix]:+.2f} mm、y={yc[max_iy]:+.2f} mm，"
        f"为 {max_value:.3g} MeV/e⁻；最低分区位于 x={xc[min_ix]:+.2f} mm、"
        f"y={yc[min_iy]:+.2f} mm，为 {min_value:.3g} MeV/e⁻，高低比约 {ratio:.2f}。",
        "",
        "## 模拟条件",
        "",
        f"- 电子能量：{float(CONFIG['energy_keV']):g} keV",
        f"- 电子数：{n_primaries:,}",
        f"- 近平面距焦点：{float(CONFIG['near_distance_mm']):g} mm",
        f"- 近平面半张角：{float(CONFIG['near_half_angle_deg']):.6f}°",
        f"- 近平面尺寸：{plane_size:.4f} × {plane_size:.4f} mm",
        f"- 空间分区：{int(CONFIG['regions'])}×{int(CONFIG['regions'])}",
        f"- 能谱范围：0–{float(CONFIG['energy_keV']):g} keV，"
        f"{float(CONFIG['bin_width_keV']):g} keV/bin",
        f"- 分区谱绘图 bin 宽：{plot_bin_width_keV:g} keV/bin"
        f"（原始 {float(CONFIG['bin_width_keV']):g} keV/bin）",
        f"- 探测平面能量通量二维图：{energy_fluence_bins}×{energy_fluence_bins} bin",
        "",
        "## 图表",
        "",
        "![通量空间分布](figures/fluence_position.png)",
        "",
        "左侧为各分区能量通量，顶部和右侧为边缘剖面。",
        "",
        "![探测平面能量通量二维图](figures/energy_fluence_2d.png)",
        "",
        "横坐标为探测平面 X (mm)，纵坐标为 Y (mm)，"
        f"共 {energy_fluence_bins}×{energy_fluence_bins} 个 bin，"
        "颜色为每入射电子的能量通量（MeV/e⁻/bin）。",
        "",
        "![分区能谱](figures/spectra_by_position.png)",
        "",
        f"每个子图对应一个空间分区：横轴能量（按 {plot_bin_width_keV:g} keV/bin 合并显示），"
        "纵轴为该分区的光子计数。",
        "",
        "![总能谱](figures/spectrum_total.png)",
        "",
        "总能谱：横轴能量、纵轴光子计数（Counts/bin），保留原始能量分辨率。",
        "",
        "## 各分区能量通量",
        "",
        "单位：MeV/e⁻。行为 y 坐标，列为 x 坐标。",
        "",
        "| y (mm) | " + " | ".join(f"x={v:+.2f}" for v in xc) + " |",
        "| --- | " + " | ".join("---" for _ in xc) + " |",
    ]
    for iy in reversed(range(len(yc))):
        cells = [f"{fluence[iy, ix]:.3g}" for ix in range(len(xc))]
        lines.append(f"| {yc[iy]:+.2f} | " + " | ".join(cells) + " |")

    lines.extend([
        "",
        "## 诊断",
        "",
        f"- gamma 穿越事件：{gamma_count:,}",
        f"- 成功分箱：{binned_count:,}",
        f"- 落在近平面外：{outside_count:,}",
        f"- 能量越界：{energy_overflow:,}",
    ])
    if run_summary and "killed_particles" in run_summary:
        lines.append(f"- 近平面后终止粒子：{int(run_summary['killed_particles']):,}")
    if run_summary and "elapsed_s" in run_summary:
        lines.append(f"- 仿真耗时：{run_summary['elapsed_s']} s")

    lines.extend([
        "",
        "## 数据来源",
        "",
        "- 原始相空间数据：ROOT，是唯一原始真相；本报告所有数值和图片均现场由其计算。",
        "- 参数来源：本文件顶部 `CONFIG`（显式指定，不从 json 读取；"
        "需与 `spectrum_simulate.py` 的 `CONFIG` 保持一致）。",
    ])
    if run_summary_source:
        lines.append(f"- 运行元数据：{run_summary_source}")
    for path in root_files:
        lines.append(f"- ROOT：{os.path.relpath(path, out_dir)}")
    if spectrum_txt_path:
        lines.extend([
            "",
            "## GATE 外部能谱",
            "",
            f"- 文件：`{os.path.relpath(spectrum_txt_path, out_dir)}`",
            f"- 共 {spectrum_txt_bins} 个能量 bin，两列：能量 (MeV, bin 中心) / 权重 (光子数)。",
            "- 用途：作为 `xray_water_cylinder.py` 中 `GenericSource` 的输入"
            "（`energy.type = \"spectrum_discrete\"`，"
            "`np.loadtxt(..., unpack=True)` 读入 energies / weights）。",
            "- 权重为该能量 bin 的光子数，GATE 内部按 CDF 归一化，无需手工归一。",
        ])

    lines.extend([
        "",
        "最终产物为本 `report.md`、`figures/` 中的图片与 `spectrum_for_gate.txt`；"
        "不生成需要再次用代码转换的 npy/npz 中间文件。",
        "",
    ])

    path = os.path.join(out_dir, "report.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return path


def main() -> int:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.abspath(os.path.join(script_dir, CONFIG["output_dir"]))
    figures_dir = os.path.join(out_dir, "figures")
    os.makedirs(figures_dir, exist_ok=True)

    run_summary, run_summary_source = load_run_summary(out_dir)
    validate_config()
    geo = near_plane_geometry()
    root_files = find_root_files(out_dir)
    if not root_files:
        print("[note] 没有找到 plane_gamma.root；将按零计数生成分析输出。", flush=True)

    energy_fluence_bins = int(CONFIG["energy_fluence_bins"])
    result = bin_gamma_events(root_files, geo)
    n_primaries = int(CONFIG["n_primaries"])
    spectrum_absolute = result["spectrum_absolute_MeV"]
    spectrum = spectrum_absolute / float(n_primaries)
    fluence_weights = result["fluence_weights_MeV"] / float(n_primaries)
    total_absolute = float(spectrum_absolute.sum())
    gamma_count = int(result["gamma_count"])
    x_edges = np.asarray(geo["region_edges_x_mm"], dtype=float)
    y_edges = np.asarray(geo["region_edges_y_mm"], dtype=float)

    figure_paths = save_figures(
        spectrum,
        result["counts_absolute"],
        result["energy_edges_keV"],
        x_edges,
        y_edges,
        result["fluence_x_mm"],
        result["fluence_y_mm"],
        fluence_weights,
        figures_dir,
        float(CONFIG["plot_bin_width_keV"]),
        energy_fluence_bins,
    )
    spectrum_txt_path = None
    spectrum_txt_bins = 0
    xcist_dat_path = None
    xcist_dat_bins = 0
    if gamma_count:
        spectrum_txt_path, spectrum_txt_bins = export_spectrum_txt(
            result["counts_absolute"],
            result["energy_edges_keV"],
            out_dir,
            n_primaries,
        )
        xcist_dat_path, xcist_dat_bins = export_xcist_dat(
            result["counts_absolute"],
            result["energy_edges_keV"],
            out_dir,
            float(CONFIG["energy_keV"]),
        )
    report_path = save_report(
        out_dir,
        run_summary,
        run_summary_source,
        root_files,
        n_primaries,
        gamma_count,
        int(result["binned_count"]),
        int(result["outside_count"]),
        int(result["energy_overflow"]),
        spectrum,
        result["energy_edges_keV"],
        x_edges,
        y_edges,
        total_absolute,
        float(CONFIG["plot_bin_width_keV"]),
        energy_fluence_bins,
        spectrum_txt_path,
        spectrum_txt_bins,
    )

    print("=" * 72, flush=True)
    print("[stage 2/2] 分析完成", flush=True)
    print(f"gamma 穿越事件    : {gamma_count:,}", flush=True)
    print(f"产额              : {gamma_count / float(n_primaries):.6g} gamma/e⁻", flush=True)
    print(f"总能量通量        : {total_absolute / float(n_primaries):.6g} MeV/e⁻", flush=True)
    if gamma_count:
        print(f"平均光子能量      : {1000.0 * total_absolute / gamma_count:.3f} keV", flush=True)
    print(f"分析报告          : {report_path}", flush=True)
    if spectrum_txt_path:
        print(f"GATE 能谱 txt     : {spectrum_txt_path} "
              f"（{spectrum_txt_bins} bins，供 xray_water_cylinder.py 直接加载）", flush=True)
    if xcist_dat_path:
        print(f"xcist 统一能谱    : {xcist_dat_path} "
              f"（{xcist_dat_bins} bins，供 xray_water_cylinder.py 加载）", flush=True)
    for path in figure_paths:
        print(f"图                : {path}", flush=True)
    print("未生成 npy/npz；最终产物为报告、图表与 GATE 能谱 txt。", flush=True)
    print("=" * 72, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
