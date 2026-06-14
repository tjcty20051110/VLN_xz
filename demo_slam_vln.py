"""
SLAM+VLN 完整演示脚本

使用 PyBullet DIRECT 模式 + getCameraImage 录制视频。
机器人执行三阶段任务（SLAM建图 → 语义地图构建 → VLN导航），
阶段3使用语义地图路径规划进行真正的VLN导航。

输出：
  - output/demo_slam_vln.mp4  : 左侧相机+SLAM特征点，右侧语义地图
  - output/demo_slam_vln_traj.png : 轨迹图
"""

import pybullet as p
import pybullet_data
import numpy as np
import cv2
import os
import time

from robot import DesktopRobot
from simple_scene import create_simple_scene, generate_scene_urdf, get_scene_urdf_path, LANDMARK_OBJECTS
from slam_api import slam_init, slam_process, slam_get_pose, slam_get_map, slam_get_trajectory, slam_reset
from semantic_map_api import build_global_semantic_map, build_online_semantic_map, get_semantic_map_image
from topological_map import TopologicalSemanticMap

# ============================================================
# 1. PyBullet DIRECT 模式初始化
# ============================================================
p.connect(p.DIRECT)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.81)
p.setTimeStep(1 / 60)

# 2. 加载地面和场景
p.loadURDF("plane.urdf")
scene = create_simple_scene()
object_info = scene['object_info']

# 3. 创建机器人
robot = DesktopRobot(start_pos=[0, 0, 0.05], start_ori=[0, 0, 0])

# 4. 初始化SLAM
slam = slam_init()

# 5. 生成全局语义地图（用于VLN导航）
urdf_path = get_scene_urdf_path()
global_semantic_map = build_global_semantic_map(urdf_path, object_info)

# 6. 创建在线语义地图（实时构建）
online_semantic_map = TopologicalSemanticMap(merge_distance=0.3, min_edge_length=0.3)

# 7. 视频录制器
output_dir = "output"
os.makedirs(output_dir, exist_ok=True)
video_path = os.path.join(output_dir, "demo_slam_vln.mp4")
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
VIDEO_W, VIDEO_H = 960, 400
video_writer = cv2.VideoWriter(video_path, fourcc, 30, (VIDEO_W, VIDEO_H))

# VLN目标序列：依次导航到多个语义地标
# 注意：差速转弯无法掉头，目标必须在机器人前进方向附近
VLN_GOALS = [
    (np.array([2.0, -0.1]), "绿色方块"),
    (np.array([3.0, 0.0]), "橙色方块"),
]
vln_goal_idx = 0
VLN_GOAL = VLN_GOALS[0][0]  # 当前目标

print("=" * 60)
print("SLAM+VLN 演示开始")
print(f"场景物体数: {len(object_info)}")
print(f"全局语义地图: {len(global_semantic_map.nodes)} 节点, {len(global_semantic_map.edges)} 边")
print(f"VLN目标序列: {' -> '.join([f'{name}({g[0]},{g[1]})' for g, name in VLN_GOALS])}")
print("=" * 60)

# ============================================================
# 阶段1&2: 探索运动序列（SLAM建图 + 语义地图构建）
# ============================================================
# 场景物体布局（紧凑场景，0.5m间距）:
#   红色方块 (0.5, 0.3), 黄色球体 (1.0, -0.2), 蓝色方块 (1.5, 0.2)
#   绿色方块 (2.0, -0.1), 紫色圆柱 (2.5, 0.15), 橙色方块 (3.0, 0.0)
#
# 机器人从 (0,0) 出发，朝 +X 方向
explore_sequence = [
    # ---- 阶段1: SLAM建图 (0-12s) ----
    ('forward', {'speed': 6.0, 'distance': 1.0}),
    # ---- 阶段2: 语义地图构建 (12-20s) ----
    ('forward', {'speed': 6.0, 'distance': 0.5}),
]

# ============================================================
# VLN导航状态
# ============================================================
VLN_PHASE_START = -1  # 探索完成后立即开始VLN（-1表示自动）
vln_active = False
vln_path = None          # 规划的路径节点ID列表
vln_waypoints = None     # 路径航点位置列表
vln_wp_idx = 0           # 当前跟踪的航点索引
vln_goal_reached = False

# ============================================================
# 主循环
# ============================================================
total_frames = 1800  # 30秒 × 60fps
frame = 0
explore_idx = 0
explore_complete = False

# 每个运动阶段的跟踪变量
pose = robot.get_pose()
phase_start_x, phase_start_y = pose[0], pose[1]
cum_turned = 0.0
prev_yaw = pose[2]

# 轨迹记录
trajectory = []

# SLAM可视化图像缓存
vis_img = None

# 稳定帧：让机器人初始状态稳定
for _ in range(30):
    p.stepSimulation()

t_start = time.time()


def normalize_angle(angle):
    """将角度归一化到 [-pi, pi]"""
    return (angle + np.pi) % (2 * np.pi) - np.pi


def vln_navigate_step(robot, target_pos, goal_threshold=0.2):
    """
    VLN单帧导航控制：根据当前位置和目标航点计算轮速。
    使用统一差速策略：外侧轮始终正向提供抓地力，内侧轮减速实现转向。
    注意：内侧轮不能反转（高lateralFriction下反转=原地打滑）。
    返回: (left_vel, right_vel, distance, angle_error, reached)
    """
    pose = robot.get_pose()
    x, y, yaw = pose

    dx = target_pos[0] - x
    dy = target_pos[1] - y
    distance = np.sqrt(dx ** 2 + dy ** 2)
    target_yaw = np.arctan2(dy, dx)
    angle_error = normalize_angle(target_yaw - yaw)

    # 检查是否到达航点
    if distance < goal_threshold:
        return 0, 0, distance, angle_error, True

    # 统一差速控制（外侧轮始终正向提供抓地力，内侧轮最低3rad/s）
    base_speed = 18.0
    min_inner_speed = 3.0
    abs_err = abs(angle_error)

    if abs_err > 0.1:  # >5.7度，需要转弯
        # 转弯强度：角度偏差越大，内外轮速差越大
        turn_strength = min(1.0, abs_err / 0.8)
        inner_speed = base_speed - turn_strength * (base_speed - min_inner_speed)
        # inner_speed 从 base_speed(直行) 到 min_inner_speed(急转弯)

        if angle_error > 0:  # 左转：右侧是外侧轮
            left_vel, right_vel = inner_speed, base_speed
        else:  # 右转：左侧是外侧轮
            left_vel, right_vel = base_speed, inner_speed
    else:
        # 微调：前进+比例修正
        forward_speed = base_speed
        correction = angle_error * 30.0
        left_vel = forward_speed - correction
        right_vel = forward_speed + correction
        left_vel = max(min_inner_speed, left_vel)
        right_vel = max(min_inner_speed, right_vel)

    return left_vel, right_vel, distance, angle_error, False


while frame < total_frames:
    p.stepSimulation()

    # 获取机器人位姿
    pose = robot.get_pose()
    x, y, yaw = pose
    trajectory.append((x, y, yaw))

    # 获取相机图像
    rgb_img, depth_img = robot.get_camera_image()

    # SLAM处理（每3帧处理一次）
    if frame % 3 == 0:
        odometry_pose = [x, y, yaw]
        vis_img = slam_process(slam, rgb_img, odometry_pose=odometry_pose)

    # 在线语义地图更新（每30帧更新一次）
    if frame % 30 == 0:
        online_semantic_map = build_online_semantic_map(
            slam, robot, online_semantic_map, object_info=object_info
        )

    # ---- 运动控制 ----
    should_start_vln = (VLN_PHASE_START >= 0 and frame >= VLN_PHASE_START) or \
                       (VLN_PHASE_START < 0 and explore_complete)

    if not should_start_vln:
        # ===== 阶段1&2: 探索（SLAM建图 + 语义地图构建）=====
        if explore_idx < len(explore_sequence):
            current_motion = explore_sequence[explore_idx]

            if current_motion[0] == 'forward':
                speed = current_motion[1]['speed']
                target_distance = current_motion[1]['distance']
                robot.set_wheel_velocities(speed, speed)

                traveled = np.sqrt((x - phase_start_x) ** 2 + (y - phase_start_y) ** 2)
                if traveled >= target_distance:
                    actual_traveled = traveled
                    robot.set_wheel_velocities(0, 0)
                    explore_idx += 1
                    pose = robot.get_pose()
                    phase_start_x, phase_start_y = pose[0], pose[1]
                    prev_yaw = pose[2]
                    cum_turned = 0.0
                    print(f"[Frame {frame}] 前进完成: traveled={actual_traveled:.3f}m, "
                          f"pos=({pose[0]:.2f}, {pose[1]:.2f}), "
                          f"yaw={np.degrees(pose[2]):.1f}°")

            elif current_motion[0] == 'turn':
                target_angle = current_motion[1]['angle']
                d_yaw = yaw - prev_yaw
                d_yaw = normalize_angle(d_yaw)
                cum_turned += d_yaw
                prev_yaw = yaw
                remaining = target_angle - cum_turned

                if abs(remaining) < 0.08:
                    actual_turned = cum_turned
                    robot.set_wheel_velocities(0, 0)
                    explore_idx += 1
                    pose = robot.get_pose()
                    phase_start_x, phase_start_y = pose[0], pose[1]
                    prev_yaw = pose[2]
                    cum_turned = 0.0
                    print(f"[Frame {frame}] 转弯完成: turned={np.degrees(actual_turned):+.1f}°, "
                          f"pos=({pose[0]:.2f}, {pose[1]:.2f}), "
                          f"yaw={np.degrees(pose[2]):.1f}°")
                else:
                    base_speed = 40.0
                    min_inner_ratio = 0.15
                    abs_rem = abs(remaining)
                    slow_threshold = 0.3

                    if abs_rem > slow_threshold:
                        diff_ratio = 1.0
                    else:
                        diff_ratio = max(0.3, abs_rem / slow_threshold)

                    inner_speed = base_speed * (1.0 - diff_ratio * (1.0 - min_inner_ratio))

                    if remaining > 0:
                        left_vel, right_vel = base_speed, inner_speed
                    else:
                        left_vel, right_vel = inner_speed, base_speed

                    robot.set_wheel_velocities(left_vel, right_vel, force=20.0)
        else:
            if not explore_complete:
                explore_complete = True
                print(f"[Frame {frame}] 探索完成，等待VLN阶段...")
            robot.set_wheel_velocities(0, 0)

    else:
        # ===== 阶段3: VLN导航（使用语义地图路径规划）=====
        if not vln_active:
            # 首次进入VLN阶段，规划路径
            vln_active = True
            current_pos = np.array([x, y])
            path_result = global_semantic_map.query_path_to_goal(current_pos, VLN_GOAL)

            if path_result is not None:
                vln_path = path_result['path_nodes']
                vln_waypoints = [np.array(p) for p in path_result['path_positions']]

                # 航点预过滤：跳过需要大角度转弯(>45°)的航点
                # 差速转弯无法处理大角度偏转，会导致前向漂移
                filtered_waypoints = []
                for i, wp in enumerate(vln_waypoints):
                    dx = wp[0] - x
                    dy = wp[1] - y
                    angle_to_wp = normalize_angle(np.arctan2(dy, dx) - yaw)
                    if abs(angle_to_wp) < np.pi / 4 or i == len(vln_waypoints) - 1:
                        # 角度偏差<45°或是最后一个航点(目标)，保留
                        filtered_waypoints.append(wp)
                    else:
                        print(f"  跳过航点{i}: ({wp[0]:.2f}, {wp[1]:.2f}), "
                              f"角度偏差={np.degrees(angle_to_wp):.1f}° (>45°)")

                if filtered_waypoints:
                    vln_waypoints = filtered_waypoints
                # 如果所有中间航点都被跳过，至少保留最后一个(目标)
                if not vln_waypoints:
                    vln_waypoints = [np.array(p) for p in path_result['path_positions']]
                    vln_waypoints = [vln_waypoints[-1]]

                vln_wp_idx = 0
                goal_name = VLN_GOALS[vln_goal_idx][1]
                print(f"[Frame {frame}] VLN路径规划成功! 目标: {goal_name}")
                print(f"  路径节点: {vln_path}")
                print(f"  过滤后航点数: {len(vln_waypoints)}")
                for i, wp in enumerate(vln_waypoints):
                    print(f"  航点{i}: ({wp[0]:.2f}, {wp[1]:.2f})")
            else:
                goal_name = VLN_GOALS[vln_goal_idx][1]
                print(f"[Frame {frame}] VLN路径规划失败! 目标: {goal_name}, 直接导航")
                vln_waypoints = [VLN_GOAL]
                vln_wp_idx = 0

        # 执行VLN导航
        if not vln_goal_reached and vln_waypoints is not None and vln_wp_idx < len(vln_waypoints):
            target = vln_waypoints[vln_wp_idx]
            left_vel, right_vel, dist, angle_err, reached = vln_navigate_step(robot, target)

            if reached:
                print(f"[Frame {frame}] 到达航点{vln_wp_idx}: ({target[0]:.2f}, {target[1]:.2f})")
                vln_wp_idx += 1
                if vln_wp_idx >= len(vln_waypoints):
                    # 当前目标完成，检查是否有下一个目标
                    goal_name = VLN_GOALS[vln_goal_idx][1]
                    print(f"[Frame {frame}] 到达目标: {goal_name}!")
                    vln_goal_idx += 1
                    if vln_goal_idx < len(VLN_GOALS):
                        # 切换到下一个目标
                        VLN_GOAL = VLN_GOALS[vln_goal_idx][0]
                        vln_active = False  # 重新规划路径
                        vln_waypoints = None
                        vln_wp_idx = 0
                        print(f"[Frame {frame}] 切换到下一个目标: {VLN_GOALS[vln_goal_idx][1]}")
                    else:
                        vln_goal_reached = True
                        robot.set_wheel_velocities(0, 0)
                        print(f"[Frame {frame}] 所有VLN目标完成!")
            else:
                robot.set_wheel_velocities(left_vel, right_vel, force=20.0)
        else:
            robot.set_wheel_velocities(0, 0)

    # ---- 录制视频帧（每2帧录制一次）----
    if frame % 2 == 0:
        # 左侧：相机视图 + SLAM特征点
        cam_view = vis_img if vis_img is not None else rgb_img
        cam_resized = cv2.resize(cam_view, (480, 400))
        cam_bgr = cv2.cvtColor(cam_resized, cv2.COLOR_RGB2BGR)

        # 右侧：语义地图
        sem_map_img = get_semantic_map_image(
            online_semantic_map,
            current_pos=[x, y],
            goal_pos=VLN_GOAL.tolist()
        )
        sem_resized = cv2.resize(sem_map_img, (480, 400))
        combined = np.hstack([cam_bgr, sem_resized])

        # 添加阶段标签
        if frame < VLN_PHASE_START:
            if frame < VLN_PHASE_START // 2:
                phase_text = "Phase 1: SLAM Mapping"
            else:
                phase_text = "Phase 2: Semantic Map Building"
        else:
            if vln_goal_reached:
                phase_text = "Phase 3: VLN - Goal Reached!"
            else:
                phase_text = "Phase 3: VLN Navigation"

        cv2.putText(combined, phase_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(combined, f"Frame: {frame}/{total_frames}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # VLN阶段显示导航信息
        if frame >= VLN_PHASE_START and vln_waypoints is not None:
            pose = robot.get_pose()
            dist_to_goal = np.sqrt((pose[0] - VLN_GOAL[0])**2 + (pose[1] - VLN_GOAL[1])**2)
            goal_name = VLN_GOALS[min(vln_goal_idx, len(VLN_GOALS)-1)][1]
            cv2.putText(combined, f"Goal: {goal_name} ({dist_to_goal:.2f}m)", (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            if vln_wp_idx < len(vln_waypoints):
                cv2.putText(combined, f"Waypoint: {vln_wp_idx}/{len(vln_waypoints)}", (10, 115),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        video_writer.write(combined)

    # 每300帧打印进度
    if frame % 300 == 0:
        elapsed = time.time() - t_start
        dist_to_goal = np.sqrt((x - VLN_GOAL[0])**2 + (y - VLN_GOAL[1])**2)
        print(f"[Progress] Frame {frame}/{total_frames} "
              f"({frame / total_frames * 100:.0f}%), "
              f"pos=({x:.2f}, {y:.2f}), yaw={np.degrees(yaw):.1f}°, "
              f"dist_to_goal={dist_to_goal:.2f}m, "
              f"elapsed={elapsed:.1f}s")

    frame += 1

# ============================================================
# 结束处理
# ============================================================
robot.set_wheel_velocities(0, 0)

# 释放视频
video_writer.release()
print(f"\n视频已保存: {video_path}")

# ============================================================
# 保存轨迹图
# ============================================================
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

# 标注物体位置
for obj in object_info:
    ax.plot(obj['position'][0], obj['position'][1], 'k^', markersize=10)
    ax.annotate(obj['name'], (obj['position'][0], obj['position'][1]),
                textcoords="offset points", xytext=(5, 5), fontsize=8)

# 标注VLN路径（如果有）
if vln_waypoints is not None and len(vln_waypoints) > 1:
    wp_xs = [wp[0] for wp in vln_waypoints]
    wp_ys = [wp[1] for wp in vln_waypoints]
    ax.plot(wp_xs, wp_ys, 'r--', linewidth=2, alpha=0.5, label='VLN规划路径')
    ax.plot(VLN_GOAL[0], VLN_GOAL[1], 'r*', markersize=20, label='VLN目标')

ax.set_aspect('equal')
ax.set_xlabel('X (m)')
ax.set_ylabel('Y (m)')
ax.set_title('SLAM+VLN 演示轨迹')
ax.legend()
ax.grid(True, alpha=0.3)

traj_path = os.path.join(output_dir, "demo_slam_vln_traj.png")
plt.savefig(traj_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"轨迹图已保存: {traj_path}")

# ============================================================
# 打印SLAM统计
# ============================================================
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
print(f"全局语义地图: {len(global_semantic_map.nodes)} 节点, {len(global_semantic_map.edges)} 边")

elapsed_total = time.time() - t_start
print(f"\n总耗时: {elapsed_total:.1f}s")

p.disconnect()
print("演示完成！")
