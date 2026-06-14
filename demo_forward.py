import os, sys
os.chdir('e:/vln_xz')
sys.path.insert(0, 'e:/vln_xz')

import pybullet as p
import pybullet_data
import numpy as np

from robot import DesktopRobot
from diff_drive_api import move_forward, get_robot_state, stop_robot

# 初始化 PyBullet 环境
p.connect(p.DIRECT)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.81)
p.setTimeStep(1 / 60)

# 加载地面
p.loadURDF("plane.urdf")

# 创建机器人
robot = DesktopRobot(start_pos=[0, 0, 0.05], start_ori=[0, 0, 0])

print("=" * 60)
print("Demo: 前进仿真 (DIRECT 模式)")
print("=" * 60)

# 记录起始位置
start_state = get_robot_state(robot)
total_distance = 0.0

# 第 1 次：慢速前进 2 秒
print("\n--- 第 1 次前进：慢速 2 秒 ---")
move_forward(robot, speed=15.0, duration=2.0)
state1 = get_robot_state(robot)
d1 = np.sqrt((state1['x'] - start_state['x'])**2 + (state1['y'] - start_state['y'])**2)
total_distance += d1
print(f"State: x={state1['x']:.3f}, y={state1['y']:.3f}, yaw={np.degrees(state1['yaw']):.1f}°")

# 第 2 次：中速前进 1.5 秒
print("\n--- 第 2 次前进：中速 1.5 秒 ---")
move_forward(robot, speed=25.0, duration=1.5)
state2 = get_robot_state(robot)
d2 = np.sqrt((state2['x'] - state1['x'])**2 + (state2['y'] - state1['y'])**2)
total_distance += d2
print(f"State: x={state2['x']:.3f}, y={state2['y']:.3f}, yaw={np.degrees(state2['yaw']):.1f}°")

# 第 3 次：按距离前进 0.3m
print("\n--- 第 3 次前进：按距离 0.3m ---")
move_forward(robot, speed=20.0, distance=0.3)
state3 = get_robot_state(robot)
d3 = np.sqrt((state3['x'] - state2['x'])**2 + (state3['y'] - state2['y'])**2)
total_distance += d3
print(f"State: x={state3['x']:.3f}, y={state3['y']:.3f}, yaw={np.degrees(state3['yaw']):.1f}°")

# 总结
print("\n" + "=" * 60)
print(f"3 次前进总距离: {total_distance:.3f}m")
print(f"最终位置: x={state3['x']:.3f}, y={state3['y']:.3f}, yaw={np.degrees(state3['yaw']):.1f}°")
print("=" * 60)

# 断开连接
p.disconnect()
