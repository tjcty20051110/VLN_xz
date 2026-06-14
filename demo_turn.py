import os, sys
os.chdir('e:/vln_xz')
sys.path.insert(0, 'e:/vln_xz')

import pybullet as p
import pybullet_data
import numpy as np

from robot import DesktopRobot
from diff_drive_api import diff_turn, get_robot_state, stop_robot

# ── 初始化 PyBullet 环境 ──
p.connect(p.DIRECT)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.81)
p.setTimeStep(1 / 60)

# ── 加载地面 ──
p.loadURDF("plane.urdf")

# ── 创建机器人 ──
robot = DesktopRobot(start_pos=[0, 0, 0.05], start_ori=[0, 0, 0])

# ── 记录初始朝向 ──
init_state = get_robot_state(robot)
init_yaw = init_state['yaw']
print(f"Initial state: x={init_state['x']:.3f}, y={init_state['y']:.3f}, "
      f"yaw={np.degrees(init_yaw):.1f}°\n")

# ── 3 次转弯演示 ──
turns = [
    (np.pi / 2, 10.0, "左转 90°"),
    (-np.pi / 2, 10.0, "右转 90°"),
    (np.pi, 8.0, "左转 180°"),
]

cumulative_angle = 0.0

for i, (angle, speed, desc) in enumerate(turns, 1):
    print(f"=== 第 {i} 次转弯: {desc} (angle={np.degrees(angle):+.1f}°, speed={speed}) ===")
    diff_turn(robot, angle=angle, speed=speed)

    state = get_robot_state(robot)
    print(f"State: x={state['x']:.3f}, y={state['y']:.3f}, "
          f"yaw={np.degrees(state['yaw']):.1f}°\n")

    cumulative_angle += angle

# ── 总结 ──
final_state = get_robot_state(robot)
print("=" * 50)
print(f"累计指令转角: {np.degrees(cumulative_angle):+.1f}°")
print(f"最终朝向: {np.degrees(final_state['yaw']):.1f}°")
print(f"最终位置: x={final_state['x']:.3f}, y={final_state['y']:.3f}")

# ── 断开连接 ──
p.disconnect()
