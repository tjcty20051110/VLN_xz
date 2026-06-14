import os, sys
os.chdir('e:/vln_xz')
sys.path.insert(0, 'e:/vln_xz')

import pybullet as p
import pybullet_data
import numpy as np

from robot import DesktopRobot
from gui_utils import SimGUI, move_forward_gui, diff_turn_gui

# ========== 配置 ==========
OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ========== 初始化 GUI 仿真 ==========
gui = SimGUI(
    video_path="demo_square.mp4",
    traj_path=os.path.join(OUTPUT_DIR, "demo_square_traj.png"),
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

# 记录起点
gui.add_trajectory_point(0, 0, 0, "起点")

print("=" * 60)
print("Demo GUI: 正方形轨迹仿真")
print("=" * 60)

# 开始录制
gui.setup_recorder(OUTPUT_DIR)

# 正方形轨迹：前进 0.3m + 右转 90°，循环 4 次
for i in range(4):
    print(f"\n=== Side {i+1}/4 ===")
    move_forward_gui(robot, speed=20.0, distance=0.3, gui=gui)
    
    pose = robot.get_pose()
    gui.add_trajectory_point(pose[0], pose[1], pose[2], f"F{i+1}")
    
    diff_turn_gui(robot, angle=-np.pi/2, speed=10.0, gui=gui)
    
    pose = robot.get_pose()
    gui.add_trajectory_point(pose[0], pose[1], pose[2], f"T{i+1}")

# 最终状态
final_pose = robot.get_pose()
gui.add_trajectory_point(final_pose[0], final_pose[1], final_pose[2], "终点")

# 保存输出
gui.save_outputs(title="正方形轨迹仿真")

# 断开连接
gui.disconnect()

# 计算偏差
pos_error = np.sqrt(final_pose[0] ** 2 + final_pose[1] ** 2)
yaw_error = final_pose[2]
yaw_error = (yaw_error + np.pi) % (2 * np.pi) - np.pi

print("\n" + "=" * 60)
print("正方形轨迹仿真总结")
print("=" * 60)
print(f"最终位置:  ({final_pose[0]:.4f}, {final_pose[1]:.4f})")
print(f"距离偏差:  {pos_error:.4f} m")
print(f"朝向偏差:  {np.degrees(yaw_error):+.1f}°")
print(f"视频: {os.path.join(OUTPUT_DIR, 'demo_square.mp4')}")
print(f"轨迹图: {os.path.join(OUTPUT_DIR, 'demo_square_traj.png')}")
print("=" * 60)
