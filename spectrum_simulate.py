#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第一阶段：靶后近距能谱平面仿真
================================

本阶段只负责 Geant4/OpenGate 仿真，输出原始相空间数据和运行元数据：

  raw/plane_gamma.root
  raw/plane_gamma-near_plane_ps-metadata.json
  raw/config.json
  raw/run_summary.json

不生成 fluence_spectrum.npz、fluence_map.npy、spectrum_summary.json 或任何图。
第二阶段的 ROOT 分箱、归一化和绘图由 spectrum_analyze.py 完成。

参数只从下方 `CONFIG` 修改，不使用命令行参数。
"""

from __future__ import annotations

import glob
import json
import os
import sys
import time
from dataclasses import asdict, dataclass

import numpy as np

import xray_water_cylinder as base

# 新脚本不构建水模，只用其半径判断近平面是否仍在水模之前
WATER_RADIUS_MM = 100.0


# ----------------------------------------------------------------------------
# 主要参数：只在这里修改，拒绝命令行注入
# ----------------------------------------------------------------------------
CONFIG = {
    "energy_keV": 120.0,
    "n_primaries": 2_100_000_000,
    "threads": 10,
    "sod_mm": 2390.0,
    "near_distance_mm": 100.0,
    "near_half_angle_deg": 3.639461342254748,
    "regions": 4,
    "bin_width_keV": 2.0,
    "max_energy_keV": 120.0,
    "max_primaries_per_run": 0,
    "kill_after_plane": True,
    "output_dir": "spec_120kev",
}


@dataclass
class SpectrumConfig:
    energy_keV: float
    n_primaries: int
    threads: int
    sod_mm: float
    near_distance_mm: float
    near_half_angle_deg: float
    regions: int
    bin_width_keV: float
    max_energy_keV: float
    max_primaries_per_run: int
    kill_after_plane: bool
    output_dir: str

    def validate(self) -> None:
        if self.energy_keV <= 0:
            raise ValueError("energy_keV 必须 > 0")
        if self.n_primaries < 0:
            raise ValueError("n_primaries 不能为负数")
        if self.threads < 1:
            raise ValueError("threads 必须 >= 1")
        if self.sod_mm <= 0:
            raise ValueError("SOD 必须 > 0")
        if self.regions < 1:
            raise ValueError("regions 必须 >= 1")
        if self.bin_width_keV <= 0 or self.max_energy_keV <= 0:
            raise ValueError("能谱分箱参数必须 > 0")
        if self.max_primaries_per_run < 0:
            raise ValueError("max_primaries_per_run 必须不能为负数")
        if self.near_distance_mm <= base.AL_FILTER_Z_MM:
            raise ValueError("近平面必须放在铝滤片之后")
        if self.near_distance_mm >= self.sod_mm - WATER_RADIUS_MM:
            raise ValueError("近平面必须放在水模之前")
        if not 0 < self.near_half_angle_deg < 90:
            raise ValueError("near_half_angle_deg 必须在 (0, 90) 内")


def load_config() -> SpectrumConfig:
    cfg = SpectrumConfig(**CONFIG)
    cfg.validate()
    return cfg


def near_plane_geometry(cfg: SpectrumConfig) -> dict:
    half_angle_rad = np.deg2rad(cfg.near_half_angle_deg)
    half = cfg.near_distance_mm * np.tan(half_angle_rad)
    width_mm = 2.0 * half
    z_mm = -cfg.sod_mm + cfg.near_distance_mm
    return {
        "width_mm": width_mm,
        "half_mm": half,
        "z_mm": z_mm,
        "region_edges_x_mm": np.linspace(-half, half, cfg.regions + 1),
        "region_edges_y_mm": np.linspace(-half, half, cfg.regions + 1),
    }


def build_spectrum_simulation(cfg: SpectrumConfig, raw_dir: str) -> base.gate.Simulation:
    sim = base.gate.Simulation()
    sim.verbose_level = "WARNING"
    sim.number_of_threads = int(cfg.threads)
    sim.output_dir = raw_dir

    sim.world.size = [base.WORLD_SIZE_MM * base.mm] * 3
    sim.world.material = "G4_Galactic"

    _, _, face_center, body_center = base._target_geometry(cfg)

    target = sim.add_volume("Box", "target")
    target.size = [v * base.mm for v in base.TARGET_SIZE_MM]
    target.material = base.TARGET_MATERIAL
    target.translation = (body_center * base.mm).tolist()
    target.rotation = base.Rot.from_euler(
        "y", -base.TARGET_ANGLE_DEG, degrees=True).as_matrix()
    target.mother = "world"

    beam = sim.add_source("GenericSource", "ebeam")
    beam.particle = "e-"
    beam.energy.type = "mono"
    beam.energy.mono = cfg.energy_keV * base.keV
    beam.position.type = "disc"
    beam.position.radius = base.ELECTRON_SPOT_MM / 2.0 * base.mm
    beam.position.rotation = base.Rot.from_euler(
        "y", 90, degrees=True).as_matrix()
    beam.position.translation = (
        (face_center - np.array([base.SOURCE_TO_TARGET_MM, 0.0, 0.0])) * base.mm
    ).tolist()
    beam.direction.type = "momentum"
    beam.direction.momentum = [1, 0, 0]
    beam.number_of_primaries = int(cfg.n_primaries)

    al_filter = sim.add_volume("Box", "al_filter")
    al_filter.size = [
        base.AL_FILTER_SIDE_MM * base.mm,
        base.AL_FILTER_SIDE_MM * base.mm,
        base.AL_FILTER_THICKNESS_MM * base.mm,
    ]
    al_filter.material = base.AL_FILTER_MATERIAL
    al_filter.translation = [0, 0, (base.AL_FILTER_Z_MM - cfg.sod_mm) * base.mm]
    al_filter.mother = "world"

    geo = near_plane_geometry(cfg)
    near = sim.add_volume("Box", "near_plane")
    near.size = [geo["width_mm"] * base.mm, geo["width_mm"] * base.mm,
                 0.01 * base.mm]
    near.material = "G4_Galactic"
    near.translation = [0, 0, geo["z_mm"] * base.mm]
    near.mother = "world"

    ps = sim.add_actor("PhaseSpaceActor", "near_plane_ps")
    ps.attached_to = "near_plane"
    ps.attributes = ["ParticleName", "KineticEnergy", "Position",
                     "Direction", "EventID"]
    ps.steps_to_store = "entering"
    ps.output_filename = "plane_gamma.root"
    ps.priority = 100

    if cfg.kill_after_plane:
        # priority 大于 PhaseSpaceActor：先记录穿越事件，再终止粒子。
        kill = sim.add_actor("KillActor", "kill_after_plane")
        kill.attached_to = "near_plane"
        kill.priority = 200

    pm = sim.physics_manager
    pm.physics_list_name = "G4EmLivermorePhysics"
    cut_target = base.CUT_TARGET_MM * base.mm
    cut_default = base.CUT_DEFAULT_MM * base.mm
    try:
        for particle in ("e-", "gamma", "e+"):
            pm.set_production_cut("target", particle, cut_target)
        for vol in ("world", "al_filter", "near_plane"):
            for particle in ("e-", "gamma", "e+"):
                pm.set_production_cut(vol, particle, cut_default)
    except Exception as exc:
        print(f"[warn] 设置生产阈值失败，使用默认值：{exc}", flush=True)

    return sim


def clean_raw_outputs(raw_dir: str) -> None:
    import shutil

    campaign_dir = os.path.join(raw_dir, "jobs")
    if os.path.isdir(campaign_dir):
        shutil.rmtree(campaign_dir)
    stale = (
        "plane_gamma.root",
        "plane_gamma-near_plane_ps-metadata.json",
        "run_summary.json",
        "config.json",
    )
    for name in stale:
        path = os.path.join(raw_dir, name)
        if os.path.exists(path):
            os.remove(path)


def resolve_chunk_plan(cfg: SpectrumConfig) -> tuple[int, list[int], dict]:
    platform_limit = base.platform_max_primaries_per_run()
    requested = cfg.max_primaries_per_run
    if requested <= 0:
        limit = platform_limit
    else:
        limit = min(requested, platform_limit)
        if requested > platform_limit:
            print(f"[warn] --max-per-run {requested:,} 超过平台上限 "
                  f"{platform_limit:,}，已按平台上限截断。", flush=True)
    if limit < 1:
        raise ValueError("max_per_run 必须 >= 1")
    sizes = base.plan_chunks(cfg.n_primaries, limit)
    info = {
        "platform_max_primaries_per_run": platform_limit,
        "max_primaries_per_run": limit,
        "n_chunks": len(sizes),
        "chunk_sizes": sizes,
    }
    return limit, sizes, info


def find_root_files(raw_dir: str) -> list[str]:
    merged = os.path.join(raw_dir, "plane_gamma.root")
    if os.path.exists(merged):
        return [merged]
    return sorted(glob.glob(os.path.join(
        raw_dir, "jobs", "job*", "output", "plane_gamma.root")))


def main() -> int:
    cfg = load_config()
    geo = near_plane_geometry(cfg)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.abspath(cfg.output_dir or os.path.join(script_dir, "results_spectrum"))
    raw_dir = os.path.join(out_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    clean_raw_outputs(raw_dir)
    cfg.output_dir = out_dir

    with open(os.path.join(raw_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, ensure_ascii=False, indent=2)

    limit, chunk_sizes, chunk_info = resolve_chunk_plan(cfg)
    chunked = len(chunk_sizes) > 1

    print("=" * 72, flush=True)
    print("[stage 1/2] 仿真开始：只生成 ROOT 和运行元数据", flush=True)
    print(f"源：{cfg.energy_keV:g} keV e- × {cfg.n_primaries:,}", flush=True)
    if chunked:
        print(f"分批：上限 {limit:,}，{len(chunk_sizes)} 批："
              f"{', '.join(f'{n:,}' for n in chunk_sizes)}", flush=True)
    else:
        print(f"运行：单次 BeamOn（上限 {limit:,}）", flush=True)
    print(f"近平面：焦点后 {cfg.near_distance_mm:g} mm，z = {geo['z_mm']:g} mm，"
          f"尺寸 {geo['width_mm']:.4f} × {geo['width_mm']:.4f} mm", flush=True)
    print(f"原始输出：{raw_dir}", flush=True)
    print("=" * 72, flush=True)

    sim = build_spectrum_simulation(cfg, raw_dir)

    if chunked:
        sim.max_primaries_per_run = limit
        sim.run_timing_intervals = [
            (i * base.s, (i + 1) * base.s) for i in range(len(chunk_sizes))
        ]
        sources = list(sim.source_manager.sources.values())
        if len(sources) != 1:
            raise RuntimeError(f"分批模式要求恰好 1 个源，实际 {len(sources)} 个")
        sources[0].number_of_primaries = chunk_sizes

    t0 = time.time()
    if chunked:
        sim.run(
            number_of_jobs=len(chunk_sizes),
            campaign_dir=os.path.join(raw_dir, "jobs"),
            split_policy="split_in_time_total",
            merge_after_run=True,
            cleanup_after_run=False,
        )
    else:
        sim.run(start_new_process=False)
    elapsed = time.time() - t0

    killed_particles = None
    if cfg.kill_after_plane:
        kill_actor = sim.actor_manager.actors.get("kill_after_plane")
        if kill_actor is not None:
            killed_particles = int(
                getattr(kill_actor, "number_of_killed_particles", 0) or 0)

    root_files = find_root_files(raw_dir)
    if not root_files:
        print("[note] 没有粒子到达近平面，OpenGate 未写 plane_gamma.root；"
              "第二阶段会按零计数生成分析输出。", flush=True)

    summary = {
        "stage": "simulate",
        "elapsed_s": round(elapsed, 1),
        "n_primaries": cfg.n_primaries,
        "energy_keV": cfg.energy_keV,
        "run_mode": "chunked" if chunked else "single",
        **chunk_info,
        "near_distance_mm": cfg.near_distance_mm,
        "near_half_angle_deg": cfg.near_half_angle_deg,
        "near_plane_z_mm": geo["z_mm"],
        "near_plane_size_mm": geo["width_mm"],
        "kill_after_plane": cfg.kill_after_plane,
        "killed_particles": killed_particles,
        "root_files": [os.path.relpath(p, out_dir) for p in root_files],
        "config_file": "raw/config.json",
    }
    with open(os.path.join(raw_dir, "run_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("-" * 72, flush=True)
    print(f"仿真耗时        : {summary['elapsed_s']} s", flush=True)
    print(f"ROOT 文件       : {summary['root_files']}", flush=True)
    print(f"运行元数据      : {os.path.join(raw_dir, 'run_summary.json')}", flush=True)
    print("下一步：python3 spectrum_analyze.py", flush=True)
    print("-" * 72, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
