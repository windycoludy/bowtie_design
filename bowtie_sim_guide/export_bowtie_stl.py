"""把 bowtie 平滑轮廓导出为 GATE tessellated 体可用的 binary STL。

用途：读取 bowtie_smooth_profile.csv 的下游面曲线，沿垂直于 bowtie 截面的方向
拉伸成封闭铝实体，供 GATE 蒙特卡洛仿真导入。
输入：bowtie_smooth_profile.csv（由 water_phantom_path_length.py 生成）。
输出：bowtie_gate_z_L<挤出长度>mm.stl（binary STL，单位 mm）。
运行：python export_bowtie_stl.py
参数区：本文件顶部 EXTRUSION_LENGTH_MM 等常数。

坐标映射（右手系循环置换）：
设计 x（束流方向）→ GATE Z；设计 y（bowtie 横向）→ GATE X；
设计 z（挤出方向）→ GATE Y。
STL 本地上游面为 Z=0，下游面为 Z=t(y)；导入 GATE 时用 placement 平移到实际位置。
"""

import csv
import struct
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

import water_phantom_path_length as design

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# ---------------- 参数区 ----------------
PROFILE_CSV_NAME = "bowtie_smooth_profile.csv"
OUTPUT_STL_PREFIX = "bowtie_gate_z_L"
# 垂直于 bowtie 截面的实体挤出全长，单位 mm；用户可改，文件名会跟随。
EXTRUSION_LENGTH_MM = 40.0
# 侧向余量：最外通道的出射点正好落在实体边界上，直接切断会让它擦侧壁。
EDGE_MARGIN_MM = 4.0
STL_HEADER_ASCII = "bowtie STL, mm, local upstream Z=0, design x->GATE Z"
EDGE_DECIMALS = 5
MIN_TRIANGLE_AREA_MM2 = 1e-10
MAX_VOLUME_RELATIVE_ERROR = 1e-5


def read_profile(csv_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """读取下游面轮廓，返回按 y 升序排列的 y_exit 与正常厚度。"""
    with csv_path.open(encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"轮廓 CSV 为空：{csv_path}")
    lateral_mm = np.array([float(row["filter_exit_y_mm"]) for row in rows], dtype=float)
    thickness_mm = np.array(
        [float(row["downstream_thickness_mm"]) for row in rows], dtype=float
    )
    if not np.all(np.isfinite(lateral_mm)) or not np.all(np.isfinite(thickness_mm)):
        raise ValueError("轮廓 CSV 含非有限数值。")
    if np.min(thickness_mm) <= 0.0:
        raise ValueError("轮廓 CSV 含非正厚度。")

    unique_y_mm, inverse_indices = np.unique(lateral_mm, return_inverse=True)
    thickness_sums_mm = np.bincount(inverse_indices, weights=thickness_mm)
    thickness_counts = np.bincount(inverse_indices)
    y_mm = unique_y_mm
    thickness_mm = thickness_sums_mm / thickness_counts
    y_mm = np.concatenate(([y_mm[0] - EDGE_MARGIN_MM], y_mm, [y_mm[-1] + EDGE_MARGIN_MM]))
    thickness_mm = np.concatenate(([thickness_mm[0]], thickness_mm, [thickness_mm[-1]]))
    if y_mm.size < 2:
        raise ValueError("轮廓点不足，无法构造实体。")
    return y_mm, thickness_mm


def design_to_gate(point_design_mm: Sequence[float]) -> tuple[float, float, float]:
    """设计坐标 (x,y,z) → GATE 坐标 (X,Y,Z)=(y,z,x)。"""
    x_design_mm, y_design_mm, z_design_mm = point_design_mm
    return float(y_design_mm), float(z_design_mm), float(x_design_mm)


def append_triangle(
    triangles: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    point0_design_mm: Sequence[float],
    point1_design_mm: Sequence[float],
    point2_design_mm: Sequence[float],
) -> None:
    """按设计点顺序生成 GATE 坐标三角形，并检查面积非零。"""
    gate0 = np.asarray(design_to_gate(point0_design_mm), dtype=float)
    gate1 = np.asarray(design_to_gate(point1_design_mm), dtype=float)
    gate2 = np.asarray(design_to_gate(point2_design_mm), dtype=float)
    edge0 = gate1 - gate0
    edge1 = gate2 - gate0
    normal = np.cross(edge0, edge1)
    if np.linalg.norm(normal) / 2.0 <= MIN_TRIANGLE_AREA_MM2:
        raise ValueError("生成了退化三角形，请检查轮廓点是否重复。")
    normal /= np.linalg.norm(normal)
    triangles.append((normal, gate0, gate1, gate2))


def build_triangles(
    y_mm: np.ndarray, thickness_mm: np.ndarray, extrusion_length_mm: float
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """构造封闭 STL 三角面：两端面 + 下游面 + 上游面 + y 两侧端面。"""
    if extrusion_length_mm <= 0.0:
        raise ValueError("EXTRUSION_LENGTH_MM 必须大于 0。")
    half_length_mm = extrusion_length_mm / 2.0
    triangles: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    for index in range(y_mm.size - 1):
        y0, y1 = float(y_mm[index]), float(y_mm[index + 1])
        t0, t1 = float(thickness_mm[index]), float(thickness_mm[index + 1])
        d0 = (t0, y0, half_length_mm)
        d1 = (t1, y1, half_length_mm)
        u1 = (0.0, y1, half_length_mm)
        u0 = (0.0, y0, half_length_mm)
        append_triangle(triangles, d0, d1, u1)
        append_triangle(triangles, d0, u1, u0)

        d0_back = (t0, y0, -half_length_mm)
        d1_back = (t1, y1, -half_length_mm)
        u1_back = (0.0, y1, -half_length_mm)
        u0_back = (0.0, y0, -half_length_mm)
        append_triangle(triangles, d0_back, u1_back, d1_back)
        append_triangle(triangles, d0_back, u0_back, u1_back)

    polygon_xy: list[tuple[float, float]] = [
        (float(thickness_mm[index]), float(y_mm[index])) for index in range(y_mm.size)
    ]
    polygon_xy.extend(
        (0.0, float(y_mm[index])) for index in range(y_mm.size - 1, -1, -1)
    )

    for index, point0 in enumerate(polygon_xy):
        point1 = polygon_xy[(index + 1) % len(polygon_xy)]
        side0 = (point0[0], point0[1], -half_length_mm)
        side1 = (point1[0], point1[1], -half_length_mm)
        side2 = (point1[0], point1[1], half_length_mm)
        side3 = (point0[0], point0[1], half_length_mm)
        append_triangle(triangles, side0, side1, side2)
        append_triangle(triangles, side0, side2, side3)

    return triangles


def edge_key(point0: np.ndarray, point1: np.ndarray) -> tuple[tuple[float, ...], ...]:
    """返回忽略方向的量化边键，用于闭合性检查。"""
    key0 = tuple(float(value) for value in np.round(point0, EDGE_DECIMALS))
    key1 = tuple(float(value) for value in np.round(point1, EDGE_DECIMALS))
    return tuple(sorted((key0, key1)))


def validate_mesh(
    triangles: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    y_mm: np.ndarray,
    thickness_mm: np.ndarray,
    extrusion_length_mm: float,
) -> tuple[float, float, float]:
    """检查闭合性并校核体积，返回期望体积、实际体积与相对误差。"""
    edge_counts: dict[tuple[tuple[float, ...], ...], int] = {}
    for _, point0, point1, point2 in triangles:
        for point_a, point_b in ((point0, point1), (point1, point2), (point2, point0)):
            key = edge_key(point_a, point_b)
            edge_counts[key] = edge_counts.get(key, 0) + 1
    bad_edges = [(key, count) for key, count in edge_counts.items() if count != 2]
    if bad_edges:
        raise ValueError(
            f"STL 非闭合：{len(bad_edges)} 条边出现次数不是 2，"
            f"例如 {bad_edges[:2]}。"
        )

    cross_section_area_mm2 = float(
        0.5 * np.sum((thickness_mm[:-1] + thickness_mm[1:]) * np.diff(y_mm))
    )
    expected_volume_mm3 = cross_section_area_mm2 * extrusion_length_mm
    actual_volume_mm3 = 0.0
    for _, point0, point1, point2 in triangles:
        actual_volume_mm3 += float(np.dot(point0, np.cross(point1, point2))) / 6.0
    if expected_volume_mm3 <= 0.0:
        raise ValueError("截面面积无效，无法校核体积。")
    relative_error = abs(actual_volume_mm3 - expected_volume_mm3) / expected_volume_mm3
    if relative_error > MAX_VOLUME_RELATIVE_ERROR:
        raise ValueError(
            f"STL 体积自检失败：{relative_error:.3e} > {MAX_VOLUME_RELATIVE_ERROR:.3e}。"
        )
    return expected_volume_mm3, actual_volume_mm3, relative_error


def write_binary_stl(
    output_path: Path,
    triangles: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
) -> None:
    """写 binary STL；顶点坐标直接作为 mm，不做缩放。"""
    header = STL_HEADER_ASCII.encode("ascii", errors="replace")[:80].ljust(80, b" ")
    with output_path.open("wb") as handle:
        handle.write(header)
        handle.write(struct.pack("<I", len(triangles)))
        for normal, point0, point1, point2 in triangles:
            values = (
                float(normal[0]), float(normal[1]), float(normal[2]),
                float(point0[0]), float(point0[1]), float(point0[2]),
                float(point1[0]), float(point1[1]), float(point1[2]),
                float(point2[0]), float(point2[1]), float(point2[2]),
            )
            handle.write(struct.pack("<12fH", *values, 0))


def inspect_binary_stl(stl_path: Path) -> tuple[int, np.ndarray, np.ndarray]:
    """读回 binary STL，核对三角面数并给出 GATE 坐标包围盒。"""
    data = stl_path.read_bytes()
    if len(data) < 84:
        raise ValueError(f"STL 文件过短：{stl_path}")
    triangle_count = struct.unpack_from("<I", data, 80)[0]
    if len(data) != 84 + 50 * triangle_count:
        raise ValueError("STL 文件大小与三角面数不一致。")
    vertices = np.empty((triangle_count * 3, 3), dtype=float)
    offset = 84
    for triangle_index in range(triangle_count):
        values = struct.unpack_from("<12fH", data, offset)
        offset += 50
        vertices[triangle_index * 3 : triangle_index * 3 + 3] = np.asarray(
            values[3:12], dtype=float
        ).reshape(3, 3)
    return triangle_count, vertices.min(axis=0), vertices.max(axis=0)


def print_gate_macro(stl_path: Path, extrusion_length_mm: float) -> None:
    """打印 GATE tessellated 体宏片段与两种常见 placement。"""
    source_z_mm = -design.SOD_MM
    detector_z_mm = design.SDD_MM - design.SOD_MM
    bowtie_upstream_z_mm = source_z_mm + design.BOWTIE_DISTANCE_FROM_SOURCE_MM
    print("坐标映射：设计 x → GATE Z，设计 y → GATE X，挤出方向 → GATE Y")
    print(
        f"STL 本地坐标：上游面 Z=0，下游面 Z=t(y)，GATE Y=±{extrusion_length_mm / 2.0:.3f} mm"
    )
    print(
        f"若样品/等中心在原点、束流沿 +Z：源 Z={source_z_mm:.3f} mm，"
        f"bowtie 上游面 Z={bowtie_upstream_z_mm:.3f} mm，探测器 Z={detector_z_mm:.3f} mm"
    )
    print("GATE 宏示例（材料名按 GateMaterials.db 实际名称修改）：")
    print("/gate/world/daughters/name bowtie")
    print("/gate/world/daughters/insert tessellated")
    print(f"/gate/bowtie/geometry/setPathToSTLFile {stl_path.name}")
    print("/gate/bowtie/setMaterial Al")
    print(f"/gate/bowtie/placement/setTranslation 0 0 {bowtie_upstream_z_mm:.3f} mm")
    print("/gate/bowtie/vis/setColor orange")
    print(
        "若你把源放在原点，则改用："
        f"/gate/bowtie/placement/setTranslation 0 0 {design.BOWTIE_DISTANCE_FROM_SOURCE_MM:.3f} mm"
    )


def main() -> None:
    """读取轮廓、生成 STL、自检并打印 GATE 导入信息。"""
    script_directory = Path(__file__).resolve().parent
    csv_path = script_directory / PROFILE_CSV_NAME
    output_path = script_directory / f"{OUTPUT_STL_PREFIX}{EXTRUSION_LENGTH_MM:g}mm.stl"
    y_mm, thickness_mm = read_profile(csv_path)
    triangles = build_triangles(y_mm, thickness_mm, EXTRUSION_LENGTH_MM)
    expected_volume_mm3, actual_volume_mm3, relative_error = validate_mesh(
        triangles, y_mm, thickness_mm, EXTRUSION_LENGTH_MM
    )
    write_binary_stl(output_path, triangles)
    read_count, bbox_min, bbox_max = inspect_binary_stl(output_path)
    if read_count != len(triangles):
        raise ValueError("STL 读回三角面数与写出数量不一致。")

    print(f"轮廓 CSV：{csv_path}")
    print(f"轮廓点数：{y_mm.size}")
    print(f"下游面横向范围：{y_mm.min():.6f}–{y_mm.max():.6f} mm")
    print(f"下游面厚度范围：{thickness_mm.min():.6f}–{thickness_mm.max():.6f} mm")
    print(f"挤出全长：{EXTRUSION_LENGTH_MM:.6f} mm")
    print(f"三角面数：{len(triangles)}")
    print(f"STL：{output_path}")
    print(f"STL 包围盒 GATE X：{bbox_min[0]:.6f}–{bbox_max[0]:.6f} mm")
    print(f"STL 包围盒 GATE Y：{bbox_min[1]:.6f}–{bbox_max[1]:.6f} mm")
    print(f"STL 包围盒 GATE Z：{bbox_min[2]:.6f}–{bbox_max[2]:.6f} mm")
    print(
        f"体积自检：期望 {expected_volume_mm3:.6f} mm³，"
        f"实际 {actual_volume_mm3:.6f} mm³，相对误差 {relative_error:.3e}"
    )
    print_gate_macro(output_path, EXTRUSION_LENGTH_MM)


if __name__ == "__main__":
    main()
