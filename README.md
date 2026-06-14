# VLN-XZ: 基于大模型的视觉-语言导航仿真系统

> 基于 PyBullet 物理仿真引擎的桌面机器人导航系统，集成单目视觉 SLAM、拓扑语义地图、LLM 自然语言指令规划，实现从"听懂人话"到"走到目标"的完整闭环。

![系统架构](docs/architecture.png)

---

## 项目亮点

- **自然语言导航**：输入"先到绿色方块，再到橙色方块"，LLM 自动解析为导航任务序列
- **视觉 SLAM 建图**：ORB 特征点 + 光流跟踪 + 里程计融合，位置误差 <0.1m
- **拓扑语义地图**：从场景物体自动构建，支持 A* 路径规划与自然语言描述
- **差速轮物理仿真**：完整的摩擦/力矩/惯性建模，统一差速控制策略
- **自动视频录制**：DIRECT 模式离线渲染，30fps MP4 + 轨迹图

---

## 系统架构

```
┌─────────────────────────────────────────────────────────┐
│                    用户自然语言指令                        │
│          "先到绿色方块，然后到橙色方块"                     │
└────────────────────────┬────────────────────────────────┘
                         ▼
              ┌─────────────────────┐
              │    LLM Planner      │  Kimi K2 API
              │  (llm_planner.py)   │  正则降级解析
              └─────────┬───────────┘
                        │ [{"type":"move","target":"green"}, ...]
                        ▼
              ┌─────────────────────┐
              │   VLN Navigator     │
              │ (demo_slam_vln.py)  │
              │ (demo_llm_vln.py)   │
              └────┬──────────┬─────┘
                   │          │
          路径规划  │          │  差速控制
                   ▼          ▼
        ┌──────────────┐  ┌──────────────┐
        │ Semantic Map │  │    Robot     │
        │  A* Path     │  │ Diff-Drive   │
        │  Waypoints   │  │ Camera       │
        └──────────────┘  └──────┬───────┘
                                 │
                                 ▼
                        ┌──────────────┐
                        │  Visual SLAM │
                        │  ORB + 光流   │
                        │  里程计融合    │
                        └──────────────┘
```

---

## 核心模块

### 1. 差速轮机器人

![机器人模型](docs/robot_model.png)

基于 URDF 的桌面差速轮机器人，在 PyBullet 中进行物理仿真。

| 参数 | 值 | 说明 |
|------|-----|------|
| 底盘尺寸 | 120×100×40 mm | box |
| 轮子半径 | 0.025 m | cylinder |
| 轮距 | 0.11 m | 左轮 Y=+0.055, 右轮 Y=-0.055 |
| 轮子质量 | 0.5 kg | 增大转动惯量 |
| 相机 | 640×480, FOV 60° | 单目 RGB |
| lateralFriction | 50.0 | 防止转弯打滑 |

**统一差速控制策略**：外侧轮始终正向旋转提供抓地力，内侧轮根据角度偏差减速（不反转），实现稳定弧线转弯。

```python
# 转弯：外侧轮=base_speed，内侧轮=减速
if angle_error > 0:  # 左转
    left_vel, right_vel = inner_speed, base_speed
else:                # 右转
    left_vel, right_vel = base_speed, inner_speed
```

### 2. 单目视觉 SLAM

![SLAM 可视化](docs/slam_demo.png)

基于 ORB 特征点 + Lucas-Kanade 光流跟踪 + 里程计融合的轻量级 SLAM。

**核心参数**：
- 里程计融合权重 `alpha=0.95`（视觉仅占 5%，有效抑制偏航漂移）
- 最大特征点数 500，光流窗口 21×21

**函数式接口**（`slam_api.py`）：

```python
slam = slam_init()                                    # 初始化
vis_img = slam_process(slam, rgb_img, odometry_pose)  # 处理帧
pose = slam_get_pose(slam)                            # 获取位姿 [x, y, yaw]
```

**验证精度**：3m 范围内位置误差 <0.1m，偏航误差 <1°。

### 3. 拓扑语义地图

节点+边的图结构，支持 A* 路径规划与自然语言描述生成。

**两种构建模式**：

| 模式 | 函数 | 用途 |
|------|------|------|
| 全局构建 | `build_global_semantic_map(urdf_path, object_info)` | 从场景 URDF 直接生成 |
| 在线构建 | `build_online_semantic_map(slam, robot, map, object_info)` | SLAM 实时构建 |

**路径规划**：

```python
result = semantic_map.query_path_to_goal(start_pos, goal_pos)
# → {path_nodes, path_positions, total_distance, instructions, num_turns}
```

**节点类型**：`waypoint`（语义地标）、`intersection`（交叉口）、`corner`（拐角）、`dead_end`（死胡同）

### 4. LLM 自然语言导航

![VLN 导航](docs/vln_navigation.png)

接入 Kimi K2 大语言模型，将自然语言指令解析为结构化导航任务。

**规划流程**：

```
自然语言指令 → 场景描述构建 → Kimi API 调用 → JSON 解析 → 导航任务列表
                                                    ↓ (API失败)
                                              正则降级解析
                                                    ↓ (解析失败)
                                              默认按距离排序
```

**示例**：

```
输入: "先到绿色方块，然后到橙色方块"

LLM 返回:
[
  {"type": "move", "target": "green"},
  {"type": "move", "target": "orange"}
]
```

**航点预过滤**：自动跳过需要 >45° 转弯的中间航点，防止差速转弯漂移。

### 5. 简单仿真场景

6 个彩色语义地标沿路径排列，用于 SLAM+VLN 测试：

```
起点(0,0) → 红色方块(0.5,0.3) → 黄色球体(1.0,-0.2) → 蓝色方块(1.5,0.2)
          → 绿色方块(2.0,-0.1) → 紫色圆柱(2.5,0.15) → 橙色方块(3.0,0.0)
```

碰撞形状缩放 0.2x，不阻挡机器人通行。

---

## Demo 演示

### 运动控制 Demo

| Demo | 命令 | 内容 | 输出 |
|------|------|------|------|
| 前进 | `python demo_forward_gui.py` | 前进 0.5m | 视频 + 轨迹图 |
| 转弯 | `python demo_turn_gui.py` | 左90° + 右90° + 左180° | 视频 + 轨迹图 |
| S曲线 | `python demo_s_curve_gui.py` | 左60°+右60° 交替 | 视频 + 轨迹图 |
| 正方形 | `python demo_square_gui.py` | 4×前进+右转90° | 视频 + 轨迹图 |

### SLAM+VLN Demo

| Demo | 命令 | 说明 |
|------|------|------|
| 硬编码 VLN | `python demo_slam_vln.py` | SLAM建图 → 语义地图 → 导航到绿色/橙色方块 |
| LLM 驱动 VLN | `python demo_llm_vln.py` | 自然语言指令 → Kimi API → 自动导航 |

**输出文件**：
- `output/demo_slam_vln.mp4` — 左侧相机+SLAM特征点，右侧语义地图
- `output/demo_slam_vln_traj.png` — 导航轨迹图

### 迷宫导航 Demo

```bash
python nav_gui.py    # tkinter GUI 界面
python main.py       # 命令行模式
```

---

## 快速开始

### 环境配置

```bash
conda create -n vln_xz python=3.10
conda activate vln_xz
pip install pybullet opencv-python numpy anthropic pillow matplotlib
```

### 运行 SLAM+VLN 演示

```bash
# 硬编码目标
python demo_slam_vln.py

# LLM 驱动（需配置 API Key）
python demo_llm_vln.py
```

### 运动控制演示

```bash
python demo_forward_gui.py
python demo_turn_gui.py
python demo_s_curve_gui.py
python demo_square_gui.py
```

### 迷宫导航

```bash
python nav_gui.py
```

---

## 项目结构

```
vln_xz/
├── robot.py                  # 差速轮机器人（URDF 加载 + 轮速控制）
├── visual_slam.py            # 单目视觉 SLAM（ORB + 光流 + 里程计融合）
├── slam_api.py               # SLAM 函数式接口（6 个函数）
├── topological_map.py        # 拓扑语义地图（A* 路径规划 + 可视化）
├── semantic_map_api.py       # 语义地图接口（全局构建 + 在线构建）
├── simple_scene.py           # 简单场景（6 个彩色语义地标）
├── diff_drive_api.py         # 统一差速控制 API
├── llm_planner.py            # LLM 任务规划（Kimi K2 API）
├── navigation.py             # 拓扑导航器（A* + 比例控制）
├── task_executor.py          # 任务执行器
├── maze_env.py               # 迷宫仿真环境
├── nav_gui.py                # GUI 导航界面（tkinter）
├── main.py                   # 命令行导航主程序
├── gui_utils.py              # GUI 工具（视频录制 + 轨迹绘制）
│
├── demo_slam_vln.py          # SLAM+VLN 完整演示（硬编码目标）
├── demo_llm_vln.py           # LLM 驱动的 VLN 演示
├── demo_forward_gui.py       # 前进仿真 demo
├── demo_turn_gui.py          # 转弯仿真 demo
├── demo_s_curve_gui.py       # S 形曲线 demo
├── demo_square_gui.py        # 正方形轨迹 demo
│
├── generate_maze.py          # 随机迷宫生成
├── generate_maze_urdf.py     # JSON 布局生成 URDF
├── image_to_maze.py          # 图片转迷宫（视觉大模型）
├── check_maze.py             # 迷宫可达性检查
│
├── urdf/
│   ├── desktop_robot.urdf    # 机器人 URDF 模型
│   ├── maze.urdf             # 迷宫 URDF 模型
│   ├── simple_scene.urdf     # 简单场景 URDF
│   ├── maze_layout.json      # 迷宫布局 + 导航点配置
│   └── waypoints.json        # 导航点配置
│
├── output/                   # 视频和轨迹图输出
└── docs/                     # 文档配图
```

---

## 技术栈

| 模块 | 技术 |
|------|------|
| 物理仿真 | PyBullet (DIRECT 模式) |
| 机器人描述 | URDF |
| 视觉 SLAM | OpenCV (ORB + Lucas-Kanade 光流) |
| 路径规划 | A* 算法（拓扑图搜索） |
| 运动控制 | 统一差速控制（外侧轮正向 + 内侧轮减速） |
| 地图表示 | 拓扑语义地图（节点 + 边 + 自然语言描述） |
| LLM | Kimi K2 (Anthropic API 兼容) |
| GUI | tkinter + PIL |
| 视频录制 | OpenCV VideoWriter (ER_TINY_RENDERER) |
| 编程语言 | Python 3.10 |

---

## 关键设计决策

1. **拓扑语义地图从场景自动构建**，不依赖 LLM 生成，保证几何正确性
2. **LLM 仅负责指令解析**，将自然语言转为结构化任务，不参与路径规划
3. **统一差速控制**替代原地转向——高 lateralFriction 下原地转向严重打滑，外侧轮始终正向旋转提供抓地力
4. **航点预过滤**：跳过 >45° 转弯的中间航点，防止差速转弯漂移导致跑偏
5. **三级降级策略**：LLM 解析 → 正则降级 → 默认按距离排序，保证系统鲁棒性
6. **DIRECT 模式离线渲染**：无需 GUI 窗口，ER_TINY_RENDERER 比 ER_BULLET_HARDWARE_OPENGL 快 3 倍

---

## 已知限制

- **差速转弯无法掉头**：目标必须在机器人前进方向附近（±90° 以内）
- **大角度转弯漂移**：base_speed 越高漂移越大，18 rad/s 是平衡点
- **单目 SLAM 无尺度恢复**：依赖里程计提供尺度信息
- **简单场景无障碍物**：当前 VLN 场景为开放空间，未测试复杂障碍环境

---

## License

MIT
