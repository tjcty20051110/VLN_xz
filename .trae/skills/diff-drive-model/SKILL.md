---
name: "diff-drive-model"
description: "Introduces the differential drive robot model, SLAM, semantic map, VLN navigation, and LLM integration. Invoke when user asks about robot kinematics, wheel control, turning mechanics, SLAM, semantic map, VLN navigation, or LLM-driven navigation."
---

# 差速轮机器人：运动模型、SLAM、语义地图与 VLN 导航

本文档介绍项目中桌面机器人（DesktopRobot）的差速驱动运动模型、单目视觉 SLAM、拓扑语义地图、VLN 导航以及 LLM 集成，包括运动学原理、物理参数、控制策略、GUI/视频录制方案，以及开发过程中遇到的所有问题与解决方案。

---

## 1. 差速驱动基本原理

差速驱动机器人由两个独立驱动的轮子组成，通过控制左右轮的不同转速实现直行、转向和原地旋转。

### 1.1 运动学模型

设：
- `v_L`：左轮线速度 (m/s)
- `v_R`：右轮线速度 (m/s)
- `r`：轮子半径 (m)
- `L`：轮距/轴距 (m)，即左右轮中心之间的距离
- `ω_L`：左轮角速度 (rad/s)
- `ω_R`：右轮角速度 (rad/s)

轮子线速度与角速度的关系：
```
v_L = r × ω_L
v_R = r × ω_R
```

机器人质心速度和角速度：
```
v = (v_R + v_L) / 2 = r × (ω_R + ω_L) / 2
ω = (v_R - v_L) / L = r × (ω_R - ω_L) / L
```

### 1.2 三种基本运动模式

| 模式 | 条件 | 行为 |
|------|------|------|
| 直行 | ω_L = ω_R | 沿当前朝向直线前进 |
| 原地旋转 | ω_L = -ω_R | 绕质心旋转，不产生平移 |
| 弧线运动 | ω_L ≠ ω_R, 同号 | 沿弧线运动，同时前进和转向 |

### 1.3 原地旋转的角速度

原地旋转时（ω_L = -ω_R = ω）：
```
ω_robot = 2 × r × ω / L
```

### 1.4 轮子方向与转向的对应关系（关键！）

本项目 URDF 中，左右轮均使用 `axis xyz="0 1 0"`（绕 Y 轴旋转）：
- 左轮位于 Y=+0.055
- 右轮位于 Y=-0.055

**校准实测数据**（3秒开环测试，lateralFriction=50）：
- `L=60, R=0` → 左转 +90°（+30°/s）
- `L=80, R=0` → 左转 +121°（+40°/s）
- `L=0, R=80` → 右转 -181°（-60°/s）
- `L=0, R=60` → 左转 +8°（R=60 几乎无法右转！）

**结论**：
- **左转**：左轮为外侧轮（高速），右轮为内侧轮（低速）
- **右转**：右轮为外侧轮（高速），左轮为内侧轮（低速）
- 右转需要右轮速度 ≥80 rad/s 才能有效转向

> ⚠️ **常见 Bug**：将"外侧=高速"的方向搞反。例如左转时错误地设置 `left_vel=inner_speed, right_vel=base_speed`，导致 L=60,R=0 变成 L=低速,R=高速，实际产生右转而非左转。

---

## 2. 项目中的机器人物理参数

### 2.1 URDF 模型参数

来源：`urdf/desktop_robot.urdf` + `robot.py`

| 参数 | 值 | 说明 |
|------|-----|------|
| 底盘尺寸 | 120mm × 100mm × 40mm | box size |
| 轮子半径 r | 0.025 m | cylinder radius |
| 轮子宽度 | 0.015 m | cylinder length |
| 轮距 L (wheel_base) | 0.11 m | 左轮Y=+0.055, 右轮Y=-0.055 |
| 轮子质量 | 0.5 kg | 增大以提高转动惯量 |
| 底盘质量 | 0.5 kg | |
| 前万向轮位置 | X=+0.06 | 底盘前方中心 |
| 后万向轮位置 | X=-0.06 | 底盘后方中心 |
| 万向轮半径 | 0.012 m | sphere |
| 关节最大力矩 | 100.0 N·m | URDF effort limit |
| 关节最大速度 | 50.0 rad/s | URDF velocity limit（被代码覆盖） |

### 2.2 PyBullet 运行时参数

来源：`robot.py` 中 `set_wheel_velocities()` 和 `_set_wheel_friction()`

| 参数 | 值 | 说明 |
|------|-----|------|
| max_wheel_velocity | 120.0 rad/s | 代码中轮速上限（大于URDF的50） |
| lateralFriction | 50.0 | 轮子横向摩擦系数（关键参数） |
| spinningFriction | 1.0 | 旋转摩擦 |
| rollingFriction | 0.01 | 滚动摩擦 |
| max_force (默认控制力) | 10.0 N·m | 直行时速度控制力矩 |
| turn_force (转弯控制力) | 20.0 N·m | 转弯时速度控制力矩 |

### 2.3 关键参数选择原因

- **lateralFriction=50.0**：LF=10 时原地转向打滑严重（yaw rate 仅 1.7°/s），LF=50 时原地转向可达 30+°/s。原地转向需要更高的静摩擦来对抗左右轮反向滑移。
- **max_force=10.0**（直行）：100.0 时速度归零的瞬间力矩冲击导致翻车，10.0 提供足够驱动力同时避免翻车。
- **turn_force=20.0**（转弯）：转弯需要更高力矩克服摩擦，但 50.0 会导致翻车，20.0 是平衡点。
- **轮子质量 0.5kg**：增大转动惯量，提高运动稳定性。
- **max_wheel_velocity=120.0**：导航控制器需要 120 rad/s 的轮速输出，URDF 中的 50 限制会被代码覆盖。

---

## 3. 控制策略

项目中存在三套控制策略，分别用于不同场景：

### 3.1 diff_drive_api.py — 统一差速控制 API（推荐）

来源：`diff_drive_api.py` 的 `diff_turn()` 函数

**核心思路**：外侧轮始终以 `base_speed` 正向旋转（提供滚动摩擦抓地），内侧轮根据角度偏差从减速到低速，实现从弧线到紧转弯的平滑过渡。

**参数**：
- `base_speed = min(max(speed × 6.0, 60.0), 80.0)` — 外侧轮基础速度
- `min_inner_ratio = 0.15`（紧转弯）/ `0.3`（弧线转弯）— 内侧轮最低速度比例
- `turn_force = 20.0` — 转弯力矩

**控制逻辑**：
```python
# 速度差比例：角度大时差大（紧转弯），角度小时差小（弧线）
if abs_rem > slow_threshold (0.3 rad):
    diff_ratio = 1.0
else:
    diff_ratio = max(0.3, abs_rem / slow_threshold)

# 内侧轮速度：从 base_speed 平滑过渡到 min_inner_ratio × base_speed
inner_speed = base_speed × (1.0 - diff_ratio × (1.0 - min_inner_ratio))

# 方向分配（关键！）
if remaining > 0:  # 左转：左轮外侧（高速），右轮内侧
    left_vel = base_speed
    right_vel = inner_speed
else:  # 右转：右轮外侧（高速），左轮内侧
    left_vel = inner_speed
    right_vel = base_speed
```

**接口函数**：
- `move_forward(robot, speed=20.0, duration=None, distance=None)` — 前进
- `diff_turn(robot, angle, speed=10.0, arc_mode=False, max_frames=3000)` — 转弯
- `stop_robot(robot)` — 停止（5帧渐减速）
- `get_robot_state(robot)` — 获取状态

### 3.2 navigation.py — TopoNavigator（拓扑导航）

来源：`navigation.py` 的 `compute_velocity()` 方法

**三种运动模式**：

1. **直行 (straight)**：`|remaining| < align_threshold (0.15 rad ≈ 8.6°)`
   - L = R = straight_speed (30.0 rad/s)

2. **原地转向 (in_place_turn)**：`0.15 < |remaining| < 1.5 rad (≈ 86°)`
   - 比例转向：`omega = clip(|remaining| × 15.0, 5.0, 20.0)`
   - 左转：L = -omega, R = +omega
   - 右转：L = +omega, R = -omega

3. **倒车直行 (reverse_straight)**：`|remaining| > 1.5 rad (≈ 86°)`
   - L = R = -straight_speed
   - 避免在窄通道中原地转向导致撞墙

**角度跟踪**：使用累计转角 `_cum_turned` 避免 ±π 边界跳变问题。

### 3.3 nav_gui.py — DiffDriveController（简化差速控制）

来源：`nav_gui.py` 的 `DiffDriveController` 类

**状态机**：IDLE → GOTO_BLUE → WAIT_3S → REVERSE_BACK → RIGHT_TURN_90 → GOTO_PURPLE → GOTO_RED → DONE

**两种运动模式**：

1. **比例转向**：`|angle_error| > align_threshold (0.12 rad ≈ 6.9°)`
   - `omega = clip(|angle_error| × 5.0, 1.0, 8.0)`
   - 左转：L = -omega, R = +omega
   - 右转：L = +omega, R = -omega

2. **边走边转**：`|angle_error| ≤ align_threshold`
   - `diff = angle_error × 8.0`
   - L = straight_speed - diff
   - R = straight_speed + diff

**特殊状态**：
- REVERSE_BACK：L = R = -18.0 rad/s（倒车 0.25m）
- RIGHT_TURN_90：累计角度跟踪，目标转过 -π/2

---

## 4. 角速度计算示例

### 4.1 原地旋转理论角速度

参数：r = 0.025m, L = 0.11m

```
ω_robot = 2 × r × ω_wheel / L = 2 × 0.025 × ω_wheel / 0.11 = 0.4545 × ω_wheel
```

| 轮速 ω_wheel (rad/s) | 理论 ω_robot (rad/s) | 理论 ω_robot (°/s) |
|----------------------|---------------------|-------------------|
| 1.0 | 0.45 | 26°/s |
| 5.0 | 2.27 | 130°/s |
| 8.0 | 3.64 | 208°/s |
| 10.0 | 4.55 | 260°/s |
| 20.0 | 9.09 | 521°/s |

### 4.2 直行理论线速度

```
v = r × ω_wheel = 0.025 × ω_wheel
```

| 轮速 ω_wheel (rad/s) | 理论线速度 (m/s) |
|----------------------|-----------------|
| 20.0 | 0.50 |
| 30.0 | 0.75 |
| 120.0 | 3.00 |

---

## 5. GUI 与视频录制方案

### 5.1 架构设计

使用 **PyBullet DIRECT 模式 + `getCameraImage`** 方案，无需实际 GUI 窗口：

```
SimGUI（管理器）
├── SimRecorder（视频录制）
│   ├── getCameraImage → RGB 数组
│   ├── ER_TINY_RENDERER（比 ER_BULLET_HARDWARE_OPENGL 快 3 倍）
│   └── OpenCV VideoWriter → MP4
├── TrajectoryPlotter（轨迹绘制）
│   └── Matplotlib Agg 后端 → PNG
└── record_frame()（每 N 帧采样一次）
```

### 5.2 关键类与参数

**SimRecorder**（`gui_utils.py`）：
- 分辨率：320×180（降低开销）
- FPS：30
- 渲染器：`ER_TINY_RENDERER`（比 `ER_BULLET_HARDWARE_OPENGL` 快 3 倍）
- 录制间隔：每 5 帧采样一次（`record_interval=5`）
- 输出格式：MP4（fourcc=`mp4v`）

**SimGUI**（`gui_utils.py`）：
- 连接模式：`p.DIRECT`（无窗口）
- 相机参数：distance=2.5, yaw=45°, pitch=-35°
- 自动追踪机器人位置

**GUI 包装函数**（`gui_utils.py`）：
- `move_forward_gui(robot, speed, duration, distance, gui)` — 前进（带录制）
- `diff_turn_gui(robot, angle, speed, arc_mode, max_frames, gui)` — 转弯（带录制）

### 5.3 Demo 脚本

| Demo 脚本 | 运动内容 | 视频输出 | 轨迹图输出 |
|-----------|---------|---------|-----------|
| `demo_forward_gui.py` | 前进 0.5m | `output/demo_forward.mp4` | `output/demo_forward_traj.png` |
| `demo_turn_gui.py` | 左90° + 右90° + 左180° | `output/demo_turn.mp4` | `output/demo_turn_traj.png` |
| `demo_s_curve_gui.py` | S形曲线（左60°+右60°交替） | `output/demo_s_curve.mp4` | `output/demo_s_curve_traj.png` |
| `demo_square_gui.py` | 正方形轨迹（4×前进+右转90°） | `output/demo_square.mp4` | `output/demo_square_traj.png` |

运行方式：
```bash
conda activate vln_xz
python demo_forward_gui.py
python demo_turn_gui.py
python demo_s_curve_gui.py
python demo_square_gui.py
```

---

## 6. 开发问题与解决方案（核心经验）

### 6.1 原地转向打滑（最关键问题）

**现象**：理论角速度 20.45 rad/s，实际仅 0.13 rad/s（差距 ~160 倍）。

**原因**：当 `|angle_error| > 0.5 rad` 进入原地转向时，左右轮纵向滑移导致动摩擦远低于静摩擦。`lateralFriction=10` 时，原地转向的左右轮反向运动产生的滑移使轮子处于动摩擦状态，抓地力极低。

**解决方案演进**：

| 阶段 | 方案 | 效果 | 问题 |
|------|------|------|------|
| 1 | lateralFriction 10→50 | 原地转向从 1.7°/s 提升到 30+°/s | 仍然依赖纯原地旋转 |
| 2 | 删除原地转向，改用统一差速 `turn_diff = 120 + (abs_err - 0.15) × 70` | 理论角速度从 0.13 提升到 27-54 rad/s | 内侧轮反转(-120) + LF=50 + force=50 导致翻车 |
| 3 | 统一差速 + 内侧轮保持正向（min_inner_ratio=0.15）+ force=20 | 稳定转弯，不翻车 | 弧线转弯有弧度偏移 |

**最终方案（当前）**：统一差速控制
- 外侧轮始终 `base_speed`（60 rad/s）正向旋转 → 提供滚动摩擦抓地
- 内侧轮最低为基础速度的 15%（9 rad/s），保持正向 → 避免翻车
- 转弯力矩 20 Nm → 平衡转向力与稳定性
- 接近目标时线性减速（`diff_ratio` 从 1.0 降到 0.3）

**核心教训**：
- 在 PyBullet 中，**纯原地旋转（L=-ω, R=+ω）几乎不可用**，因为轮子纵向滑移使动摩擦远低于静摩擦
- **外侧轮必须始终正向旋转**，利用滚动摩擦提供可靠抓地力
- **内侧轮反转 + 高 lateralFriction + 高 force = 翻车**，三者组合产生过大离心力矩

### 6.2 轮子方向与转向方向搞反

**现象**：请求右转 -90°，机器人实际左转 +90°。

**原因**：代码中左转时错误地设置 `left_vel=inner_speed, right_vel=base_speed`，即左轮低速、右轮高速。根据校准数据 `L=0,R=80 → 右转`，这意味着右轮高速产生右转，而非左转。

**解决**：修正方向分配逻辑：
```python
# 正确的分配
if remaining > 0:  # 左转：左轮外侧（高速），右轮内侧
    left_vel = base_speed       # 外侧
    right_vel = inner_speed     # 内侧
else:  # 右转：右轮外侧（高速），左轮内侧
    left_vel = inner_speed      # 内侧
    right_vel = base_speed      # 外侧
```

**验证方法**：单独测试左转和右转 90°，确认转向方向与请求一致。

### 6.3 ±π 边界跳变

**现象**：`angle_error` 在 ±π 附近反复跳变，导致左右轮方向反复反转，机器人"前后跑不拐弯"。

**原因**：PyBullet 的 `getEulerFromQuaternion()` 返回的 yaw 在 [-π, π] 范围内，当 yaw 从 +π 跳到 -π（或反之）时，直接相减会产生 ±2π 的误差。

**解决**：使用累计转角跟踪（`cum_turned`），通过增量方式避免边界跳变：
```python
d_yaw = current_yaw - prev_yaw
if d_yaw > np.pi:
    d_yaw -= 2 * np.pi
elif d_yaw < -np.pi:
    d_yaw += 2 * np.pi
cum_turned += d_yaw
prev_yaw = current_yaw
remaining = target_angle - cum_turned
```

### 6.4 翻车问题（多种场景）

**场景 1：急停翻车**
- **原因**：`max_force=100` 时，速度从 120→0 的力矩冲击导致翻车
- **解决**：`max_force` 降至 10.0 + 添加 5 帧 ramp-down 渐减速机制

**场景 2：紧转弯翻车**
- **原因**：内侧轮反转（如 L=-60, R=60）+ `lateralFriction=50` + `force=50`，三者组合产生过大离心力矩
- **解决**：内侧轮保持正向（`min_inner_ratio=0.15`），转弯力矩降至 20.0

**场景 3：高内轮速度下限翻车**
- **原因**：内轮速度下限 20 rad/s 与高 lateralFriction 组合引发车体失衡
- **解决**：降低内轮速度下限到基础速度的 15%（约 9 rad/s）

**翻车参数测试结果**（右转 90°）：

| base_speed | min_inner_ratio | force | 结果 |
|-----------|----------------|-------|------|
| 60 | -1.0 (反转) | 50 | 翻车 |
| 60 | -1.0 (反转) | 20 | 翻车 |
| 60 | -0.5 | 15 | 翻车 |
| 60 | 0.0 | 20 | 翻车 |
| 60 | 0.15 | 20 | **稳定** |
| 40 | 0.0 | 20 | **稳定** |
| 40 | -1.0 | 10 | **稳定** |
| 30 | -1.0 | 10 | **稳定** |

**结论**：`base_speed ≥ 40` 且 `min_inner_ratio < 0` 时容易翻车。安全组合为 `base_speed=60, min_inner_ratio=0.15, force=20`。

### 6.5 smooth_factor 相位滞后

**现象**：实际轮速在 6~40 rad/s 之间剧烈跳变（target=20.5）。

**原因**：`smooth_factor=0.1` 引入相位滞后，与闭环路径跟踪控制器形成不稳定闭环。实际轮速震荡：target=20.5 → actual 38.8 → 6.5 → 35.2 → ...

**解决**：禁用 smooth_factor，直接发送目标轮速。在 PyBullet 的速度控制模式下，控制器本身已有内置的 PD 控制器，额外的平滑反而引入不稳定。

### 6.6 参数顺序 Bug 陷阱

**现象**：`env.is_collision(pose, robot.robot_id)` 始终返回 True，机器人卡在起点 120 秒。

**原因**：函数签名是 `is_collision(position, radius=0.06, robot_id=None)`，`robot.robot_id`（值=1）被解释为 `radius=1`，导致每个位置都被判定为碰撞。

**解决**：必须使用关键字参数：`env.is_collision(pose, robot_id=robot.robot_id)`

### 6.7 窄通道原地转向撞墙

**现象**：cell_size=0.4m 的通道中，原地转向 180° 时车体角点撞墙。

**原因**：PyBullet 原地转向伴随 ~0.1m 平移（启动瞬态），窄通道空间不足。

**解决**：大角度偏差（>86°）时改用倒车直行，避免原地转向。

### 6.8 reverse 模式几乎不工作

**现象**：双轮后退（如 L=-5, R=-30）时 yaw rate 接近 0，机器人只能平移后退无法转向。

**原因**：后退时左右轮差速产生的转向力矩被地面摩擦抵消，差速效果极弱。

**解决**：避免使用后退+差速组合转向。如需后退后转向，先后退到目标位置，停止后再用前进差速转向。

### 6.9 GUI 模式运行极慢

**现象**：PyBullet GUI 窗口在终端环境渲染极慢，仿真 1 秒需要数分钟。

**原因**：`p.connect(p.GUI)` 在无显示器的终端环境下渲染开销极大。

**解决**：改用 `p.connect(p.DIRECT)` + `getCameraImage` 方案：
- 使用 `ER_TINY_RENDERER` 替代 `ER_BULLET_HARDWARE_OPENGL`（快 3 倍）
- 降低分辨率到 320×180
- 每 5 帧录制一次（而非每帧）
- 单次 `getCameraImage` 调用约 56ms（320×180 + TINY_RENDERER）

### 6.10 getCameraImage 录制开销

**现象**：每帧录制导致仿真慢 3 倍。

**原因**：`getCameraImage` 每次调用约 56ms，而仿真步进仅 0.3ms。

**解决**：
- 使用 `ER_TINY_RENDERER`（比 `ER_BULLET_HARDWARE_OPENGL` 快）
- 降低分辨率到 320×180
- 每 5 帧录制一次（`record_interval=5`）
- 最终录制开销从 3 倍降到约 0.3 倍

### 6.11 Matplotlib 中文字体缺失

**现象**：轨迹图中文标签显示为方块/乱码。

**解决**：
```python
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
```

### 6.12 conda run 临时文件冲突

**现象**：多个并行 `conda run` 命令冲突报错。

**解决**：顺序运行（不并行），或使用 `conda run --no-capture-output`。

### 6.13 diff_turn 在特定起始角度下右转卡死

**现象**：正方形轨迹的第二次右转（从 yaw≈+154° 开始，目标 -90° 相对转角）时，`diff_turn` 只转了 -2.1° 就达到 max_frames 3000 限制。

**根因**：原代码使用非对称转弯参数（左转 outer×0.1，右转 outer×0.05），右转内侧轮速度仅 4 rad/s，在特定角度下完全打滑无法转向。

**解决**：改用统一差速控制策略（见 6.1），左右转使用相同的控制逻辑，仅方向不同。

---

## 7. 参数速查表

### diff_drive_api 统一差速控制参数（推荐）

| 参数 | 值 | 说明 |
|------|-----|------|
| base_speed | 60.0 rad/s | 外侧轮基础速度 |
| min_inner_ratio (tight) | 0.15 | 紧转弯内侧轮最低速度比例 |
| min_inner_ratio (arc) | 0.3 | 弧线转弯内侧轮最低速度比例 |
| turn_force | 20.0 N·m | 转弯时速度控制力矩 |
| align_threshold | 0.08 rad (≈4.6°) | 对齐完成阈值 |
| slow_threshold | 0.3 rad (≈17.2°) | 开始减速阈值 |
| diff_ratio 范围 | 0.3 ~ 1.0 | 速度差比例（角度大=1.0，角度小=0.3） |
| max_frames | 3000 (≈50s) | 转弯超时保护 |

### 导航控制器参数（navigation.py / TopoNavigator）

| 参数 | 值 | 说明 |
|------|-----|------|
| straight_speed | 30.0 rad/s | 直行轮速 |
| max_turn_speed | 20.0 rad/s | 原地转向最大轮速 |
| min_turn_speed | 5.0 rad/s | 最小转向轮速 |
| align_threshold | 0.15 rad (≈8.6°) | 对齐阈值 |
| reverse_threshold | 1.5 rad (≈86°) | 倒车阈值 |
| waypoint_threshold | 0.15 m | 路径点到达距离 |

### 差速控制器参数（nav_gui.py / DiffDriveController）

| 参数 | 值 | 说明 |
|------|-----|------|
| straight_speed | 20.0 rad/s | 直行轮速 |
| reverse_speed | -18.0 rad/s | 倒车轮速 |
| turn_speed | 10.0 rad/s | 原地转向轮速 |
| align_threshold | 0.12 rad (≈6.9°) | 对齐阈值 |
| turn_align_threshold | 0.05 rad (≈2.9°) | 转向完成阈值 |
| goal_reach_dist | 0.12 m | 目标到达距离 |
| wp_reach_dist | 0.10 m | waypoint 到达距离 |
| 比例转向 Kp | 5.0 | omega = Kp × |angle_error| |
| 差速修正系数 | 8.0 | diff = angle_error × 8.0 |

### GUI/视频录制参数（gui_utils.py）

| 参数 | 值 | 说明 |
|------|-----|------|
| 视频分辨率 | 320×180 | 降低开销 |
| 视频帧率 | 30 fps | |
| 录制间隔 | 每 5 帧 | record_interval=5 |
| 渲染器 | ER_TINY_RENDERER | 比 ER_BULLET_HARDWARE_OPENGL 快 3 倍 |
| 相机距离 | 2.5 m | |
| 相机偏航角 | 45° | |
| 相机俯仰角 | -35° | |
| 视频编码 | mp4v | OpenCV VideoWriter fourcc |
| 轨迹图 DPI | 150 | Matplotlib savefig |

---

## 8. SLAM 与语义地图

### 8.1 单目视觉 SLAM（visual_slam.py / slam_api.py）

基于 ORB 特征点 + 光流跟踪 + 里程计融合的单目 SLAM 系统。

**核心参数**：
- 里程计融合权重 `alpha=0.95`（视觉里程计权重仅 5%，大幅减少偏航漂移）
- 最大特征点数 `max_features=500`
- 光流跟踪窗口 `winSize=(21, 21)`

**函数式接口**（slam_api.py）：
- `slam_init()` → MonocularSLAM 实例
- `slam_process(slam, rgb, odometry_pose)` → 带特征点的可视化图像
- `slam_get_pose(slam)` → [x, y, yaw]
- `slam_get_map(slam)` → 2D 俯视地图
- `slam_get_trajectory(slam)` → 轨迹点列表
- `slam_reset(slam)` → 重置

**验证精度**：位置误差 <0.1m，偏航误差 <1°（3m 范围内）

### 8.2 拓扑语义地图（topological_map.py / semantic_map_api.py）

节点+边的图结构，支持 A* 路径规划。

**两种构建模式**：
1. **全局构建**（`build_global_semantic_map()`）：从 URDF/物体信息直接生成，节点包含物体语义描述
2. **在线构建**（`build_online_semantic_map()`）：通过 SLAM 视觉实时构建，每 30 帧更新一次

**路径规划接口**：
```python
result = semantic_map.query_path_to_goal(start_pos, goal_pos)
# 返回: {path_nodes, path_positions, total_distance, instructions, num_turns}
```

**可视化**：`get_semantic_map_image(semantic_map, current_pos, goal_pos)` → BGR 图像

### 8.3 简单场景（simple_scene.py）

6 个彩色物体沿 +X 方向排列，用于 VLN 测试：

| 物体 | 颜色 | 位置 | 形状 |
|------|------|------|------|
| 红色方块 | red | (0.5, 0.3) | box |
| 黄色球体 | yellow | (1.0, -0.2) | sphere |
| 蓝色方块 | blue | (1.5, 0.2) | box |
| 绿色方块 | green | (2.0, -0.1) | box |
| 紫色圆柱 | purple | (2.5, 0.15) | cylinder |
| 橙色方块 | orange | (3.0, 0.0) | box |

碰撞形状缩放因子 `COLLISION_SCALE=0.2`，不阻挡机器人通行。

---

## 9. VLN 导航

### 9.1 VLN 导航控制（demo_slam_vln.py）

三阶段流程：SLAM 建图 → 语义地图构建 → VLN 导航。

**VLN 导航函数** `vln_navigate_step()`：
- 统一差速策略：外侧轮始终 18 rad/s，内侧轮最低 3 rad/s
- 角度偏差 >5.7° 时转弯（turn_strength = min(1.0, abs_err/0.8)）
- 角度偏差 ≤5.7° 时前进+比例修正（correction = angle_error × 30.0）
- 到达阈值：0.2m

**航点预过滤**（关键！）：
- 跳过需要 >45° 转弯的中间航点（差速转弯无法处理大角度偏转）
- 始终保留最后一个航点（目标点）
- 防止机器人因大角度转弯漂移而跑偏

**探索序列**：
```python
explore_sequence = [
    ('forward', {'speed': 6.0, 'distance': 1.0}),
    ('forward', {'speed': 6.0, 'distance': 0.5}),
]
```

### 9.2 LLM 驱动的 VLN（demo_llm_vln.py）

基于 Kimi K2 API，将自然语言指令转为导航任务序列。

**LLM 配置**（与 llm_planner.py 一致）：
- API: `https://api.kimi.com/coding/`
- 模型: `kimi-k2-0711-chat`
- SDK: `anthropic.Anthropic`（Kimi 兼容 OpenAI 接口）

**规划流程**：
1. `build_scene_description(object_info)` → 构建场景语义描述
2. `build_system_prompt(scene_desc)` → 嵌入场景描述的系统提示词
3. `call_kimi_api(instruction, system_prompt)` → 调用 Kimi API
4. `parse_llm_tasks(text)` → 解析 JSON 任务列表
5. `fallback_parse(instruction)` → API 失败时正则降级解析

**任务类型**：
- `{"type": "move", "target": "颜色英文名"}` — 导航到指定颜色地标
- `{"type": "wait", "duration": 秒数}` — 停留

**三级降级策略**：LLM 解析 → 正则降级 → 默认按距离排序

**示例指令**：`"先走到绿色方块，然后继续前进到橙色方块"`

### 9.3 VLN 导航已知限制

- **差速转弯无法掉头**：目标必须在机器人前进方向附近（±90° 以内）
- **大角度转弯漂移**：base_speed 越高，转弯时前向漂移越大；base_speed=18 是平衡点
- **原地转向打滑**：lateralFriction=50 下，左右轮反向旋转严重打滑，不可用
- **航点预过滤必要**：路径规划可能给出需要大角度转弯的中间航点，必须过滤

---

## 10. 代码位置索引

| 文件 | 关键内容 |
|------|---------|
| `robot.py` | 机器人 URDF 加载、轮速控制、摩擦设置 |
| `robot.py::set_wheel_velocities()` | 轮速设置（含 ramp-down 和可配置 force） |
| `robot.py::_set_wheel_friction()` | lateralFriction=50.0 设置 |
| `diff_drive_api.py` | 统一差速控制 API（move_forward / diff_turn / stop_robot） |
| `diff_drive_api.py::diff_turn()` | 统一差速转弯核心逻辑 |
| `visual_slam.py` | 单目视觉 SLAM（ORB + 光流 + 里程计融合） |
| `slam_api.py` | SLAM 函数式接口（6 个函数） |
| `topological_map.py` | 拓扑语义地图（A* 路径规划） |
| `semantic_map_api.py` | 语义地图接口（全局构建 + 在线构建） |
| `simple_scene.py` | 简单场景（6 个彩色物体） |
| `llm_planner.py` | LLM 任务规划（Kimi K2 API） |
| `demo_slam_vln.py` | SLAM+VLN 完整演示（硬编码目标） |
| `demo_llm_vln.py` | LLM 驱动的 VLN 演示（自然语言指令） |
| `gui_utils.py` | GUI 工具（SimRecorder / TrajectoryPlotter / SimGUI） |
| `demo_forward_gui.py` | 前进仿真 demo |
| `demo_turn_gui.py` | 转弯仿真 demo |
| `demo_s_curve_gui.py` | S形曲线仿真 demo |
| `demo_square_gui.py` | 正方形轨迹仿真 demo |
| `navigation.py::compute_velocity()` | TopoNavigator 差速控制逻辑 |
| `nav_gui.py::DiffDriveController` | 简化状态机差速控制器 |
| `nav_gui.py::bfs_path_planning()` | BFS 路径规划 |
| `urdf/desktop_robot.urdf` | 机器人 URDF 物理模型定义 |
| `maze_env.py` | 迷宫环境（grid_size=10, cell_size=0.4） |

---

## 11. 开发调试技巧

### 11.1 转弯参数快速验证

创建独立测试脚本，测试不同参数组合：
```python
# 测试配置：base_speed, min_inner_ratio, force
configs = [
    (60, 0.15, 20, "保守-内侧15%"),
    (60, 0.0, 20, "中等-内侧0%"),
    (40, -1.0, 10, "低速-反转"),
]
for bs, mir, tf, label in configs:
    test_config(bs, mir, tf, angle=-np.pi/2, label=label)
```

### 11.2 翻车检测

在仿真循环中监控 roll/pitch 角度：
```python
pos, ori = p.getBasePositionAndOrientation(robot.robot_id)
euler = p.getEulerFromQuaternion(ori)
roll, pitch = euler[0], euler[1]
if abs(roll) > 0.5 or abs(pitch) > 0.5:
    print(f"翻车! roll={np.degrees(roll):+.1f}° pitch={np.degrees(pitch):+.1f}°")
```

### 11.3 轮速实际值验证

每 30 帧输出实际轮速，与目标值对比：
```python
if frame % 30 == 0:
    left_actual, right_actual = robot.get_wheel_velocities()
    print(f"L: target={left_vel:+.1f} actual={left_actual:+.1f} "
          f"R: target={right_vel:+.1f} actual={right_actual:+.1f}")
```

### 11.4 累计转角调试

输出 cum_turned 和 remaining，确认角度跟踪正确：
```python
print(f"turned={np.degrees(cum_turned):+.1f}° rem={np.degrees(remaining):+.1f}°")
```

### 11.5 VLN 导航调试

VLN 导航跑偏时的排查步骤：
1. 检查路径规划输出的航点是否有大角度转弯（>45°），如有需预过滤
2. 检查 base_speed 是否过低（<15 时转弯效率不足）或过高（>25 时漂移严重）
3. 检查 min_inner_speed 是否过低（<2 时打滑）或过高（>5 时转弯不足）
4. 确认目标在机器人前方（差速转弯无法掉头）

### 11.6 SLAM 偏航漂移调试

SLAM 偏航误差过大时的排查：
1. 检查 alpha 值（里程计融合权重），0.95 以上可大幅减少漂移
2. 检查 odometry_pose 是否正确传入（每 3 帧至少更新一次）
3. 检查特征点数量（应 >50 个稳定跟踪点）
