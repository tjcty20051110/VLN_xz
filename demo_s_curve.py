import os, sys
os.chdir('e:/vln_xz')
sys.path.insert(0, 'e:/vln_xz')

import pybullet as p
import pybullet_data
import numpy as np

from robot import DesktopRobot
from diff_drive_api import diff_turn, move_forward, get_robot_state, stop_robot

# ========== 初始化 PyBullet 环境 ==========
p.connect(p.DIRECT)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.81)
p.setTimeStep(1.0 / 60.0)

# 加载地面
p.loadURDF("plane.urdf")

# 创建机器人
robot = DesktopRobot(start_pos=[0, 0, 0.05], start_ori=[0, 0, 0])

# ========== 记录轨迹 ==========
trajectory = []

def record_pose(label=""):
    pose = robot.get_pose()
    x, y = pose[0], pose[1]
    trajectory.append([float(x), float(y)])
    if label:
        print(f"[轨迹] {label}: ({x:.3f}, {y:.3f})")

record_pose("起点")

# ========== S 形曲线演示 ==========
segments = []  # 记录各段行驶距离

# 1. 前进一小段
print("\n===== 第1段：前进 0.2m =====")
start_pose = robot.get_pose()
move_forward(robot, speed=20.0, distance=0.2)
end_pose = robot.get_pose()
seg_dist = np.sqrt((end_pose[0]-start_pose[0])**2 + (end_pose[1]-start_pose[1])**2)
segments.append(seg_dist)
record_pose("前进后")

# 2. 左弧转弯 90°
print("\n===== 第2段：左弧转弯 90° =====")
diff_turn(robot, angle=np.pi/2, speed=10.0, arc_mode=True)
record_pose("左弧转弯后")

# 3. 前进一段
print("\n===== 第3段：前进 0.2m =====")
start_pose = robot.get_pose()
move_forward(robot, speed=20.0, distance=0.2)
end_pose = robot.get_pose()
seg_dist = np.sqrt((end_pose[0]-start_pose[0])**2 + (end_pose[1]-start_pose[1])**2)
segments.append(seg_dist)
record_pose("前进后")

# 4. 右弧转弯 90°
print("\n===== 第4段：右弧转弯 90° =====")
diff_turn(robot, angle=-np.pi/2, speed=10.0, arc_mode=True)
record_pose("右弧转弯后")

# 5. 前进一小段
print("\n===== 第5段：前进 0.2m =====")
start_pose = robot.get_pose()
move_forward(robot, speed=20.0, distance=0.2)
end_pose = robot.get_pose()
seg_dist = np.sqrt((end_pose[0]-start_pose[0])**2 + (end_pose[1]-start_pose[1])**2)
segments.append(seg_dist)
record_pose("前进后")

# ========== 输出总结 ==========
final_pose = robot.get_pose()
total_distance = sum(segments)

print("\n" + "=" * 50)
print("S 形曲线仿真总结")
print("=" * 50)
print(f"最终位置: ({final_pose[0]:.4f}, {final_pose[1]:.4f})")
print(f"最终朝向: {np.degrees(final_pose[2]):.1f}°")
print(f"总行驶距离: {total_distance:.4f} m")
print(f"各段距离: {[f'{d:.4f}' for d in segments]}")
print(f"轨迹点数: {len(trajectory)}")
print(f"轨迹点列表:")
for i, pt in enumerate(trajectory):
    print(f"  [{i}] ({pt[0]:.4f}, {pt[1]:.4f})")
print("=" * 50)

# 断开连接
p.disconnect()
