"""加载加/不加 bowtie 的 edep.raw，把中心行画到一张图并计算「最大/中心」倍数。

输入：200mm_withoutbowtie/edep.raw 与 200mm_withbowtie/edep.raw（512×512，float64，小端）。
输出：edep_center_row_compare.png（一张图，两条中心行曲线，图例含各自的最大/中心倍数）。
运行：python edep_center_row_compare.py（参数见文件顶部，不使用命令行参数）。
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator

# ---------------- 参数区 ----------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIRS = {
    "不加滤波器": BASE_DIR / "200mm_withoutbowtie",
    "加滤波器": BASE_DIR / "200mm_withbowtie",
}
RAW_NAME = "edep.raw"
MATRIX_SIZE = 512       # 与 edep.mhd 的 DimSize 一致
PIXEL_SIZE_MM = 0.839   # 探测器像素尺寸 (mm)
OUTPUT_NAME = "edep_center_row_compare.png"
PLOT_DPI = 300


def load_center_row(raw_path: Path) -> np.ndarray:
    """读取 512×512 的 float64 raw 文件，返回穿过探测器中心的单行剖面。"""
    data = np.fromfile(raw_path, dtype="<f8")
    expected = MATRIX_SIZE * MATRIX_SIZE
    if data.size != expected:
        raise ValueError(f"{raw_path}: 期望 {expected} 个 double，实际 {data.size} 个")
    return data.reshape(MATRIX_SIZE, MATRIX_SIZE)[MATRIX_SIZE // 2, :]


def setup_chinese_font() -> None:
    """设置可用的中文字体，保证图例与标签正常显示。"""
    available = {font.name for font in font_manager.fontManager.ttflist}
    for font_name in ("Microsoft YaHei", "DengXian", "DejaVu Sans"):
        if font_name in available:
            plt.rcParams["font.sans-serif"] = [font_name]
            break
    plt.rcParams["axes.unicode_minus"] = False


def main() -> None:
    setup_chinese_font()

    center_index = MATRIX_SIZE // 2
    positions = (np.arange(MATRIX_SIZE) - (MATRIX_SIZE - 1) / 2.0) * PIXEL_SIZE_MM

    figure, axes = plt.subplots(figsize=(8.0, 5.0))
    for label, directory in DATA_DIRS.items():
        row = load_center_row(directory / RAW_NAME)
        center_value = float(row[center_index])
        max_value = float(np.max(row))
        ratio = max_value / center_value
        axes.plot(
            positions, row, linewidth=1.2,
            label=f"{label}（最大/中心 = {ratio:.2f}）",
        )
        print(
            f"{label}: 最大/中心 = {ratio:.4f}"
            f"（最大 {max_value:.3f} MeV，中心 {center_value:.3f} MeV）"
        )

    axes.set_xlabel("探测器位置 (mm)")
    axes.set_ylabel("能量沉积 (MeV，对数)")
    axes.set_title("加/不加 bowtie 的探测器中心行对比")
    axes.set_yscale("log")
    axes.xaxis.set_major_locator(MaxNLocator(9))
    axes.grid(True, which="both", alpha=0.3)
    axes.legend(loc="upper right")
    figure.tight_layout()

    output_path = BASE_DIR / OUTPUT_NAME
    figure.savefig(output_path, dpi=PLOT_DPI)
    plt.close(figure)
    print(f"图已保存：{output_path}")


if __name__ == "__main__":
    main()
