# Gate 10 仿真环境说明（miniconda）

## Python 解释器（CodeBuddy / IDE 里选这个）

```
/home/ldx/miniconda3/envs/opengate/bin/python
```

- 环境路径：`/home/ldx/miniconda3/envs/opengate`（python 3.10.22）
- 已装：opengate 10.1.2、opengate-core 10.1.2、gatetools，Geant4 数据 2.2 GB 已就位
- 在 WSL 终端里用：`conda activate opengate`（`.bashrc` 已 conda init）
- IDE 选择方式：VSCode / CodeBuddy 连接 WSL 后，选 Python 解释器 → 输入上面这条绝对路径

## 运行方式

```bash
cd /home/ldx/gate_project
PY=/home/ldx/miniconda3/envs/opengate/bin/python

# 1) 只看几何：弹出 Geant4 原生 Qt/OpenGL 窗口（OGLIQt），鼠标旋转/缩放/平移
$PY xray_water_cylinder.py --view

# 2) 几何 + 粒子轨迹：窗口打开期间发射粒子，轨迹实时累积显示
$PY xray_water_cylinder.py --tracks --n 5
#   轨迹看完后关闭窗口，脚本继续跑完并保存 edep 结果

# 3) 正常跑仿真（无窗口，多线程，最快）
$PY xray_water_cylinder.py --n 200000
```

只有电子打靶一种源：0.7 mm 平行电子束斑，正打靶面几何中心；0.8 mm 厚、40 × 40 mm 铝滤过片位于靶面焦点前方 40 mm。
坐标原点为水圆柱中心（靶面焦点 `z = -SOD`，探测器 `z = SDD - SOD`）。
常用参数在脚本开头的 `Config` 里改，或用命令行覆盖：`--n / --threads / --out`。
其余固定配置（靶材、靶角、材料、铝滤过、阈值等）在 `Config` 上方的常量区。

## 可视化已知限制（实测结论）

- Gate 10 的 Qt 窗口是 Geant4 的 OGLIQt viewer，**没有 GATE 9 那种“点击发射粒子”按钮**；
  粒子由 `sim.run()`（或 `sim.visu_commands` 里的 `/run/beamOn`）驱动。
- `--view` 只显示几何：窗口打开期间不跑事件，关窗后脚本才继续跑完并保存结果。
- Qt 窗口默认会画出约 6 m 的 world box 和原点坐标轴；脚本已把 `sim.world.color[3]` 设为 0
  隐藏 world，并过滤掉 `visu_commands` 里的 `/vis/scene/add/axes` 和 `/vis/scene/add/text`，
  所以现在只看到靶、水模、铝片和探测器。
- `--tracks` 把 `/run/beamOn N` 追加到 `sim.visu_commands` 末尾。这些命令在
  viewer 创建后才执行，所以粒子会在窗口开着时发射、轨迹逐条累积显示；
  关窗后脚本继续正常跑完并保存 edep。用前先关掉终端里的旧进程。
- `opengate_check_visu --display` 自检结果：`qt_init` / `qt_viewer` 均 OK。
  脚本启动时强制三个环境变量：`QT_QPA_PLATFORM=xcb`（Wayland 插件不可用）、
  `LIBGL_ALWAYS_SOFTWARE=1`、`QT_XCB_GL_INTEGRATION=xcb_egl`。
  后两个是关键：WSLg 下 Qt 默认走 GLX 时窗口能开但 3D 视口全黑，
  改走软件渲染 + EGL 后才能看到几何和轨迹。如果用截图工具抓窗口发现视口是黑的，
  那是 GDI 抓不到 OpenGL 内容，不代表你屏幕上没画面。
- 可视化强制单线程；`--tracks` 未指定 `--n` 时只发 5 个事件（上限 100），
  否则会一直刷事件。
- 窗口文字原先会变成方框（本机无系统 fontconfig/字体）。项目里的 `fonts.conf`
  已指向 Windows 字体和 matplotlib 的 DejaVu 字体，脚本启动时自动设置 `FONTCONFIG_FILE`，
  现在 X/Y/Z 等标注和菜单文字可正常显示。若还看到方框，检查 `fonts.conf` 中字体目录是否存在。
