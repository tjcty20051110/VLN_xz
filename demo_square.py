import os, sys
os.chdir('e:/vln_xz')
sys.path.insert(0, 'e:/vln_xz')

import pybullet as p
import pybullet_data
import numpy as np

from robot import DesktopRobot
from diff_drive_api import move_forward, diff_turn, get_robot_state, stop_robot

# ── 初始化 PyBullet 环境 ──
p.connect(p.DIRECT)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.81)
p.setTimeStep(1 / 60)

# ── 加载地面 ──
p.loadURDF("plane.urdf")

# ── 创建机器人 ──
robot = DesktopRobot(start_pos=[0, 0, 0.05], start_ori=[0, 0, 0])

# ── 记录起点 ──
start_state = get_robot_state(robot)
start_x, start_y, start_yaw = start_state['x'], start_state['y'], start_state['yaw']
print(f"起点位置: ({start_x:.4f}, {start_y:.4f}), 朝向: {np.degrees(start_yaw):+.1f}°")

# ── 正方形轨迹：前进 0.3m + 右转 90°，循环 4 次 ──
for i in range(4):
    print(f"\n=== Side {i+1}/4 ===")
    move_forward(robot, speed=20.0, distance=0.3)
    diff_turn(robot, angle=-np.pi/2, speed=10.0)

# ── 最终状态 ──
final_state = get_robot_state(robot)
final_x, final_y, final_yaw = final_state['x'], final_state['y'], final_state['yaw']

# 计算与起点的距离偏差
pos_error = np.sqrt((final_x - start_x) ** 2 + (final_y - start_y) ** 2)

# 计算朝向偏差（归一化到 [-π, π]）
yaw_error = final_yaw - start_yaw
yaw_error = (yaw_error + np.pi) % (2 * np.pi) - np.pi

# ── 输出总结 ──
print("\n" + "=" * 50)
print("正方形轨迹仿真总结")
print("=" * 50)
print(f"最终位置:  ({final_x:.4f}, {final_y:.4f})")
print(f"起点位置:  ({start_x:.4f}, {start_y:.4f})")
print(f"距离偏差:  {pos_error:.4f} m")
print(f"朝向偏差:  {np.degrees(yaw_error):+.1f}°")
print("=" * 50)

# ── 断开连接 ──
p.disconnect()
