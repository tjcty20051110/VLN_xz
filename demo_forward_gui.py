import os, sys
os.chdir('e:/vln_xz')
sys.path.insert(0, 'e:/vln_xz')

import pybullet as p
import pybullet_data
import numpy as np

from robot import DesktopRobot
from gui_utils import SimGUI, move_forward_gui

# ========== 配置 ==========
OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ========== 初始化 GUI 仿真 ==========
gui = SimGUI(
    video_path="demo_forward.mp4",
    traj_path=os.path.join(OUTPUT_DIR, "demo_forward_traj.png"),
    fps=30,
    record_interval=10
)

gui.connect()
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.81)
p.setTimeStep(1 / 60)

# 加载地面
p.loadURDF("plane.urdf")

# 创建机器人
robot = DesktopRobot(start_pos=[0, 0, 0.05], start_ori=[0, 0, 0])

# 添加起点轨迹点
gui.add_trajectory_point(0, 0, 0, "起点")

print("=" * 60)
print("Demo GUI: 前进仿真")
print("=" * 60)

# 开始录制
gui.setup_recorder(OUTPUT_DIR)

# 第 1 次：慢速前进 2 秒
print("\n--- 第 1 次前进：慢速 2 秒 ---")
move_forward_gui(robot, speed=15.0, duration=2.0, gui=gui)

# 第 2 次：中速前进 1.5 秒
print("\n--- 第 2 次前进：中速 1.5 秒 ---")
move_forward_gui(robot, speed=25.0, duration=1.5, gui=gui)

# 第 3 次：按距离前进 0.3m
print("\n--- 第 3 次前进：按距离 0.3m ---")
move_forward_gui(robot, speed=20.0, distance=0.3, gui=gui)

# 添加终点轨迹点
final_pose = robot.get_pose()
gui.add_trajectory_point(final_pose[0], final_pose[1], final_pose[2], "终点")

# 保存输出
gui.save_outputs(title="前进仿真轨迹")

# 断开连接
gui.disconnect()

print("\n" + "=" * 60)
print("仿真完成！")
print(f"视频: {os.path.join(OUTPUT_DIR, 'demo_forward.mp4')}")
print(f"轨迹图: {os.path.join(OUTPUT_DIR, 'demo_forward_traj.png')}")
print("=" * 60)
