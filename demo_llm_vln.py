"""
LLM 驱动的 VLN 演示脚本

基于 Kimi K2 API，将自然语言指令转为导航任务序列，
结合 SLAM 建图 + 语义地图路径规划 + 差速控制完成 VLN 导航。

流程：
  1. 初始化场景、SLAM、语义地图
  2. 调用 Kimi API 解析自然语言指令 → 结构化任务列表
  3. 探索建图阶段：机器人前进建图
  4. LLM-VLN 阶段：按任务列表依次导航到各语义地标
  5. 录制视频 + 保存轨迹图

与 demo_slam_vln.py 的区别：
  - VLN 目标不再硬编码，而是由 LLM 从自然语言指令中解析
  - 增加了 LLM 交互环节：构建语义地图描述 → 发送给 LLM → 解析返回的任务列表
  - 保留航点预过滤和差速控制逻辑

输出：
  - output/demo_llm_vln.mp4  : 左侧相机+SLAM特征点，右侧语义地图
  - output/demo_llm_vln_traj.png : 轨迹图
"""

import pybullet as p
import pybullet_data
import numpy as np
import cv2
import os
import time
import json

from anthropic import Anthropic

from robot import DesktopRobot
from simple_scene import create_simple_scene, generate_scene_urdf, get_scene_urdf_path, LANDMARK_OBJECTS
from slam_api import slam_init, slam_process, slam_get_pose, slam_get_map, slam_get_trajectory, slam_reset
from semantic_map_api import build_global_semantic_map, build_online_semantic_map, get_semantic_map_image
from topological_map import TopologicalSemanticMap

# ============================================================
# 1. Kimi API 配置（与 llm_planner.py 一致）
# ============================================================
KIMI_BASE_URL = os.environ.get("KIMI_BASE_URL", "https://api.kimi.com/coding/")
KIMI_API_KEY = os.environ.get("KIMI_API_KEY", "")
KIMI_MODEL = "kimi-k2-0711-chat"

# 自然语言导航指令（用户可修改）
NAVIGATION_INSTRUCTION = "先走到绿色方块，然后继续前进到橙色方块"

# ============================================================
# 2. LLM 规划模块
# ============================================================

# 中文颜色名 → 英文映射
COLOR_MAP = {
    "红": "red", "红色": "red",
    "黄": "yellow", "黄色": "yellow",
    "蓝": "blue", "蓝色": "blue",
    "绿": "green", "绿色": "green",
    "紫": "purple", "紫色": "purple",
    "橙": "orange", "橙色": "orange",
}

# 场景物体颜色 → 位置映射（初始化后填充）
COLOR_TO_POSITION = {}


def build_scene_description(object_info):
    """构建场景语义描述，供 LLM 理解环境"""
    lines = ["场景中包含以下语义地标："]
    for obj in object_info:
        color_en = obj['color']
        pos = obj['position']
        COLOR_TO_POSITION[color_en] = np.array([pos[0], pos[1]])
        lines.append(
            f"- {obj['name']}（颜色：{color_en}，形状：{obj['shape']}，"
            f"位置：({pos[0]:.1f}, {pos[1]:.1f})）"
        )
    lines.append("- 起点（位置：(0.0, 0.0)）")
    return "\n".join(lines)


def build_system_prompt(scene_desc):
    """构建 LLM 系统提示词"""
    return f"""你是一个视觉-语言导航（VLN）任务规划器。

{scene_desc}

机器人从起点 (0.0, 0.0) 出发，朝 +X 方向前进。
机器人使用差速轮控制，只能前进和微调方向，无法原地掉头。

可用的任务类型：
1. {{"type": "move", "target": "颜色英文名"}} - 导航到指定颜色的地标
2. {{"type": "wait", "duration": 秒数}} - 在当前位置停留指定秒数

注意：
- target 必须是英文颜色名：red, yellow, blue, green, purple, orange
- 目标应按从近到远的顺序排列（机器人无法掉头）
- 只返回 JSON 数组，不要返回任何其他文字

示例输入："先到绿色方块，再到橙色方块"
示例输出：[{{"type": "move", "target": "green"}}, {{"type": "move", "target": "orange"}}]"""


def call_kimi_api(instruction, system_prompt):
    """调用 Kimi K2 API 获取任务规划"""
    client = Anthropic(
        base_url=KIMI_BASE_URL,
        api_key=KIMI_API_KEY,
    )

    response = client.messages.create(
        model=KIMI_MODEL,
        max_tokens=1024,
        system=system_prompt,
        messages=[
            {"role": "user", "content": instruction},
        ],
    )

    text = response.content[0].text.strip()
    return text


def parse_llm_tasks(text):
    """解析 LLM 返回的 JSON 任务列表"""
    # 直接解析
    try:
        result = json.loads(text)
        if isinstance(result, list):
            return _normalize_tasks(result)
    except json.JSONDecodeError:
        pass

    # 从文本中提取 JSON 数组
    import re
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if match:
        try:
            result = json.loads(match.group())
            if isinstance(result, list):
                return _normalize_tasks(result)
        except json.JSONDecodeError:
            pass

    print(f"[LLM] 无法解析返回内容: {text[:200]}")
    return []


def _normalize_tasks(tasks):
    """规范化任务列表：颜色名映射 + 过滤无效任务"""
    normalized = []
    for task in tasks:
        if not isinstance(task, dict) or "type" not in task:
            continue
        t = dict(task)
        if t["type"] == "move" and "target" in t:
            target = str(t["target"]).strip()
            # 中文颜色 → 英文
            if target in COLOR_MAP:
                target = COLOR_MAP[target]
            t["target"] = target
            # 只保留场景中存在的颜色
            if target in COLOR_TO_POSITION:
                normalized.append(t)
            else:
                print(f"[LLM] 跳过未知颜色目标: {target}")
        elif t["type"] == "wait":
            normalized.append(t)
    return normalized


def fallback_parse(instruction):
    """正则降级解析：API 调用失败时使用"""
    import re
    tasks = []
    matches = []

    for m in re.finditer(r"到(.+?)(?:方块|球体|圆柱|点|地标)", instruction):
        color_cn = m.group(1).strip()
        color_en = COLOR_MAP.get(color_cn, color_cn)
        matches.append((m.start(), {"type": "move", "target": color_en}))

    for m in re.finditer(r"(?:停留|等待)(\d+)\s*(?:秒|s|S)", instruction):
        matches.append((m.start(), {"type": "wait", "duration": int(m.group(1))}))

    matches.sort(key=lambda x: x[0])
    for _, task in matches:
        if task["type"] == "move" and task["target"] in COLOR_TO_POSITION:
            tasks.append(task)
        elif task["type"] == "wait":
            tasks.append(task)

    return tasks


def plan_navigation_tasks(instruction, object_info):
    """
    完整的 LLM 规划流程：
    1. 构建场景描述
    2. 调用 Kimi API
    3. 解析任务列表
    4. 降级处理（API 失败时用正则）

    返回: 结构化任务列表
    """
    scene_desc = build_scene_description(object_info)
    system_prompt = build_system_prompt(scene_desc)

    print("=" * 60)
    print("LLM 规划阶段")
    print(f"自然语言指令: {instruction}")
    print("-" * 60)

    try:
        llm_response = call_kimi_api(instruction, system_prompt)
        print(f"LLM 原始返回: {llm_response}")
        tasks = parse_llm_tasks(llm_response)
        if tasks:
            print(f"解析成功，任务数: {len(tasks)}")
            for i, t in enumerate(tasks):
                print(f"  任务{i}: {t}")
            return tasks
    except Exception as e:
        print(f"[LLM] API 调用失败: {e}")

    # 降级解析
    print("[LLM] 使用正则降级解析...")
    tasks = fallback_parse(instruction)
    if tasks:
        print(f"降级解析成功，任务数: {len(tasks)}")
        for i, t in enumerate(tasks):
            print(f"  任务{i}: {t}")
    else:
        print("[LLM] 降级解析也失败，使用默认任务序列")
        # 默认：导航到所有地标（按距离排序）
        for color, pos in sorted(COLOR_TO_POSITION.items(), key=lambda x: np.linalg.norm(x[1])):
            tasks.append({"type": "move", "target": color})

    return tasks


# ============================================================
# 3. PyBullet 初始化
# ============================================================
p.connect(p.DIRECT)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.81)
p.setTimeStep(1 / 60)

# 加载场景
p.loadURDF("plane.urdf")
scene = create_simple_scene()
object_info = scene['object_info']

# 创建机器人
robot = DesktopRobot(start_pos=[0, 0, 0.05], start_ori=[0, 0, 0])

# 初始化 SLAM
slam = slam_init()

# 生成全局语义地图
urdf_path = get_scene_urdf_path()
global_semantic_map = build_global_semantic_map(urdf_path, object_info)

# 在线语义地图
online_semantic_map = TopologicalSemanticMap(merge_distance=0.3, min_edge_length=0.3)

# ============================================================
# 4. 调用 LLM 规划任务
# ============================================================
task_list = plan_navigation_tasks(NAVIGATION_INSTRUCTION, object_info)

# 将任务列表转为 VLN 目标序列（只保留 move 任务）
VLN_GOALS = []
for task in task_list:
    if task["type"] == "move" and task["target"] in COLOR_TO_POSITION:
        VLN_GOALS.append((COLOR_TO_POSITION[task["target"]], task["target"]))

if not VLN_GOALS:
    print("[ERROR] 没有有效的导航目标！")
    p.disconnect()
    exit(1)

print("=" * 60)
print(f"VLN 目标序列: {' -> '.join([name for _, name in VLN_GOALS])}")
for i, (pos, name) in enumerate(VLN_GOALS):
    print(f"  目标{i}: {name} at ({pos[0]:.1f}, {pos[1]:.1f})")
print("=" * 60)

# ============================================================
# 5. 视频录制器
# ============================================================
output_dir = "output"
os.makedirs(output_dir, exist_ok=True)
video_path = os.path.join(output_dir, "demo_llm_vln.mp4")
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
VIDEO_W, VIDEO_H = 960, 400
video_writer = cv2.VideoWriter(video_path, fourcc, 30, (VIDEO_W, VIDEO_H))

# ============================================================
# 6. 导航状态
# ============================================================
vln_goal_idx = 0
VLN_GOAL = VLN_GOALS[0][0]

# 探索序列（只前进，建图用）
explore_sequence = [
    ('forward', {'speed': 6.0, 'distance': 1.0}),
    ('forward', {'speed': 6.0, 'distance': 0.5}),
]

VLN_PHASE_START = -1
vln_active = False
vln_path = None
vln_waypoints = None
vln_wp_idx = 0
vln_goal_reached = False

# 主循环变量
total_frames = 1800
frame = 0
explore_idx = 0
explore_complete = False

pose = robot.get_pose()
phase_start_x, phase_start_y = pose[0], pose[1]
cum_turned = 0.0
prev_yaw = pose[2]

trajectory = []
vis_img = None

# 稳定帧
for _ in range(30):
    p.stepSimulation()

t_start = time.time()


def normalize_angle(angle):
    """将角度归一化到 [-pi, pi]"""
    return (angle + np.pi) % (2 * np.pi) - np.pi


def vln_navigate_step(robot, target_pos, goal_threshold=0.2):
    """
    VLN 单帧导航控制（统一差速策略）
    返回: (left_vel, right_vel, distance, angle_error, reached)
    """
    pose = robot.get_pose()
    x, y, yaw = pose

    dx = target_pos[0] - x
    dy = target_pos[1] - y
    distance = np.sqrt(dx ** 2 + dy ** 2)
    target_yaw = np.arctan2(dy, dx)
    angle_error = normalize_angle(target_yaw - yaw)

    if distance < goal_threshold:
        return 0, 0, distance, angle_error, True

    base_speed = 18.0
    min_inner_speed = 3.0
    abs_err = abs(angle_error)

    if abs_err > 0.1:
        turn_strength = min(1.0, abs_err / 0.8)
        inner_speed = base_speed - turn_strength * (base_speed - min_inner_speed)

        if angle_error > 0:
            left_vel, right_vel = inner_speed, base_speed
        else:
            left_vel, right_vel = base_speed, inner_speed
    else:
        forward_speed = base_speed
        correction = angle_error * 30.0
        left_vel = forward_speed - correction
        right_vel = forward_speed + correction
        left_vel = max(min_inner_speed, left_vel)
        right_vel = max(min_inner_speed, right_vel)

    return left_vel, right_vel, distance, angle_error, False


# ============================================================
# 7. 主循环
# ============================================================
while frame < total_frames:
    p.stepSimulation()

    pose = robot.get_pose()
    x, y, yaw = pose
    trajectory.append((x, y, yaw))

    rgb_img, depth_img = robot.get_camera_image()

    # SLAM 处理（每3帧）
    if frame % 3 == 0:
        odometry_pose = [x, y, yaw]
        vis_img = slam_process(slam, rgb_img, odometry_pose=odometry_pose)

    # 在线语义地图更新（每30帧）
    if frame % 30 == 0:
        online_semantic_map = build_online_semantic_map(
            slam, robot, online_semantic_map, object_info=object_info
        )

    # ---- 运动控制 ----
    should_start_vln = (VLN_PHASE_START >= 0 and frame >= VLN_PHASE_START) or \
                       (VLN_PHASE_START < 0 and explore_complete)

    if not should_start_vln:
        # ===== 探索阶段 =====
        if explore_idx < len(explore_sequence):
            current_motion = explore_sequence[explore_idx]

            if current_motion[0] == 'forward':
                speed = current_motion[1]['speed']
                target_distance = current_motion[1]['distance']
                robot.set_wheel_velocities(speed, speed)

                traveled = np.sqrt((x - phase_start_x) ** 2 + (y - phase_start_y) ** 2)
                if traveled >= target_distance:
                    robot.set_wheel_velocities(0, 0)
                    explore_idx += 1
                    pose = robot.get_pose()
                    phase_start_x, phase_start_y = pose[0], pose[1]
                    prev_yaw = pose[2]
                    cum_turned = 0.0
                    print(f"[Frame {frame}] 前进完成: pos=({pose[0]:.2f}, {pose[1]:.2f})")
        else:
            if not explore_complete:
                explore_complete = True
                print(f"[Frame {frame}] 探索完成，等待LLM-VLN阶段...")
            robot.set_wheel_velocities(0, 0)

    else:
        # ===== LLM-VLN 导航阶段 =====
        if not vln_active:
            vln_active = True
            current_pos = np.array([x, y])
            path_result = global_semantic_map.query_path_to_goal(current_pos, VLN_GOAL)

            if path_result is not None:
                vln_path = path_result['path_nodes']
                vln_waypoints = [np.array(p) for p in path_result['path_positions']]

                # 航点预过滤：跳过需要大角度转弯(>45°)的航点
                filtered_waypoints = []
                for i, wp in enumerate(vln_waypoints):
                    dx = wp[0] - x
                    dy = wp[1] - y
                    angle_to_wp = normalize_angle(np.arctan2(dy, dx) - yaw)
                    if abs(angle_to_wp) < np.pi / 4 or i == len(vln_waypoints) - 1:
                        filtered_waypoints.append(wp)
                    else:
                        print(f"  跳过航点{i}: ({wp[0]:.2f}, {wp[1]:.2f}), "
                              f"角度偏差={np.degrees(angle_to_wp):.1f}° (>45°)")

                if filtered_waypoints:
                    vln_waypoints = filtered_waypoints
                if not vln_waypoints:
                    vln_waypoints = [np.array(p) for p in path_result['path_positions']]
                    vln_waypoints = [vln_waypoints[-1]]

                vln_wp_idx = 0
                goal_name = VLN_GOALS[vln_goal_idx][1]
                print(f"[Frame {frame}] LLM-VLN路径规划成功! 目标: {goal_name}")
                print(f"  过滤后航点数: {len(vln_waypoints)}")
                for i, wp in enumerate(vln_waypoints):
                    print(f"  航点{i}: ({wp[0]:.2f}, {wp[1]:.2f})")
            else:
                goal_name = VLN_GOALS[vln_goal_idx][1]
                print(f"[Frame {frame}] LLM-VLN路径规划失败! 直接导航到: {goal_name}")
                vln_waypoints = [VLN_GOAL]
                vln_wp_idx = 0

        # 执行导航
        if not vln_goal_reached and vln_waypoints is not None and vln_wp_idx < len(vln_waypoints):
            target = vln_waypoints[vln_wp_idx]
            left_vel, right_vel, dist, angle_err, reached = vln_navigate_step(robot, target)

            if reached:
                print(f"[Frame {frame}] 到达航点{vln_wp_idx}: ({target[0]:.2f}, {target[1]:.2f})")
                vln_wp_idx += 1
                if vln_wp_idx >= len(vln_waypoints):
                    goal_name = VLN_GOALS[vln_goal_idx][1]
                    print(f"[Frame {frame}] 到达目标: {goal_name}!")
                    vln_goal_idx += 1
                    if vln_goal_idx < len(VLN_GOALS):
                        VLN_GOAL = VLN_GOALS[vln_goal_idx][0]
                        vln_active = False
                        vln_waypoints = None
                        vln_wp_idx = 0
                        print(f"[Frame {frame}] 切换到下一个目标: {VLN_GOALS[vln_goal_idx][1]}")
                    else:
                        vln_goal_reached = True
                        robot.set_wheel_velocities(0, 0)
                        print(f"[Frame {frame}] 所有LLM-VLN目标完成!")
            else:
                robot.set_wheel_velocities(left_vel, right_vel, force=20.0)
        else:
            robot.set_wheel_velocities(0, 0)

    # ---- 录制视频帧（每2帧）----
    if frame % 2 == 0:
        cam_view = vis_img if vis_img is not None else rgb_img
        cam_resized = cv2.resize(cam_view, (480, 400))
        cam_bgr = cv2.cvtColor(cam_resized, cv2.COLOR_RGB2BGR)

        sem_map_img = get_semantic_map_image(
            online_semantic_map,
            current_pos=[x, y],
            goal_pos=VLN_GOAL.tolist()
        )
        sem_resized = cv2.resize(sem_map_img, (480, 400))
        combined = np.hstack([cam_bgr, sem_resized])

        # 阶段标签
        if not should_start_vln:
            phase_text = "Phase 1: SLAM + Exploration"
        else:
            if vln_goal_reached:
                phase_text = "Phase 2: LLM-VLN - All Goals Reached!"
            else:
                goal_name = VLN_GOALS[min(vln_goal_idx, len(VLN_GOALS)-1)][1]
                phase_text = f"Phase 2: LLM-VLN -> {goal_name}"

        cv2.putText(combined, phase_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(combined, f"Frame: {frame}/{total_frames}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(combined, f"Instruction: {NAVIGATION_INSTRUCTION}", (10, 85),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        # 导航信息
        if should_start_vln and vln_waypoints is not None:
            dist_to_goal = np.sqrt((pose[0] - VLN_GOAL[0])**2 + (pose[1] - VLN_GOAL[1])**2)
            goal_name = VLN_GOALS[min(vln_goal_idx, len(VLN_GOALS)-1)][1]
            cv2.putText(combined, f"Goal: {goal_name} ({dist_to_goal:.2f}m)", (10, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        video_writer.write(combined)

    # 进度
    if frame % 300 == 0:
        elapsed = time.time() - t_start
        dist_to_goal = np.sqrt((x - VLN_GOAL[0])**2 + (y - VLN_GOAL[1])**2)
        print(f"[Progress] Frame {frame}/{total_frames} "
              f"({frame / total_frames * 100:.0f}%), "
              f"pos=({x:.2f}, {y:.2f}), dist_to_goal={dist_to_goal:.2f}m, "
              f"elapsed={elapsed:.1f}s")

    frame += 1

# ============================================================
# 8. 结束处理
# ============================================================
robot.set_wheel_velocities(0, 0)
video_writer.release()
print(f"\n视频已保存: {video_path}")

# 保存轨迹图
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

fig, ax = plt.subplots(figsize=(10, 8))
xs = [p[0] for p in trajectory]
ys = [p[1] for p in trajectory]
ax.plot(xs, ys, 'b-', linewidth=2, label='轨迹')
ax.plot(xs[0], ys[0], 'go', markersize=12, label='起点')
ax.plot(xs[-1], ys[-1], 'rs', markersize=12, label='终点')

for obj in object_info:
    ax.plot(obj['position'][0], obj['position'][1], 'k^', markersize=10)
    ax.annotate(obj['name'], (obj['position'][0], obj['position'][1]),
                textcoords="offset points", xytext=(5, 5), fontsize=8)

# 标注 LLM 规划路径
if vln_waypoints is not None and len(vln_waypoints) > 1:
    wp_xs = [wp[0] for wp in vln_waypoints]
    wp_ys = [wp[1] for wp in vln_waypoints]
    ax.plot(wp_xs, wp_ys, 'r--', linewidth=2, alpha=0.5, label='LLM-VLN规划路径')

# 标注所有 LLM 目标
for pos, name in VLN_GOALS:
    ax.plot(pos[0], pos[1], 'r*', markersize=20)
    ax.annotate(f"LLM目标:{name}", (pos[0], pos[1]),
                textcoords="offset points", xytext=(5, -15), fontsize=8, color='red')

ax.set_aspect('equal')
ax.set_xlabel('X (m)')
ax.set_ylabel('Y (m)')
ax.set_title(f'LLM-VLN 演示轨迹\n指令: {NAVIGATION_INSTRUCTION}')
ax.legend()
ax.grid(True, alpha=0.3)

traj_path = os.path.join(output_dir, "demo_llm_vln_traj.png")
plt.savefig(traj_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"轨迹图已保存: {traj_path}")

# SLAM 统计
slam_pose = slam_get_pose(slam)
robot_pose = robot.get_pose()
pos_error = np.sqrt((slam_pose[0] - robot_pose[0])**2 + (slam_pose[1] - robot_pose[1])**2)
yaw_error = abs(slam_pose[2] - robot_pose[2])
print(f"\nSLAM位姿: ({slam_pose[0]:.2f}, {slam_pose[1]:.2f}, {np.degrees(slam_pose[2]):.1f}°)")
print(f"真实位姿: ({robot_pose[0]:.2f}, {robot_pose[1]:.2f}, {np.degrees(robot_pose[2]):.1f}°)")
print(f"位姿误差: 位置={pos_error:.3f}m, 偏航={np.degrees(yaw_error):.1f}°")

dist_to_goal = np.sqrt((robot_pose[0] - VLN_GOAL[0])**2 + (robot_pose[1] - VLN_GOAL[1])**2)
print(f"距当前VLN目标: {dist_to_goal:.2f}m {'(已到达!)' if vln_goal_reached else '(未到达)'}")
print(f"VLN目标完成: {vln_goal_idx}/{len(VLN_GOALS)}")
print(f"在线语义地图: {len(online_semantic_map.nodes)} 节点, {len(online_semantic_map.edges)} 边")

elapsed_total = time.time() - t_start
print(f"\n总耗时: {elapsed_total:.1f}s")

p.disconnect()
print("LLM-VLN 演示完成！")
