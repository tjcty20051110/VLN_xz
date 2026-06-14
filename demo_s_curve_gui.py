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
    video_path="demo_s_curve.mp4",
    traj_path=os.path.join(OUTPUT_DIR, "demo_s_curve_traj.png"),
    fps=30,
    record_interval=10
)

gui.connect()
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.81)
p.setTimeStep(1.0 / 60.0)

# 加载地面
p.loadURDF("plane.urdf")

# 创建机器人
robot = DesktopRobot(start_pos=[0, 0, 0.05], start_ori=[0, 0, 0])

# 记录起点
gui.add_trajectory_point(0, 0, 0, "起点")

print("=" * 60)
print("Demo GUI: S 形曲线仿真")
print("=" * 60)

# 开始录制
gui.setup_recorder(OUTPUT_DIR)

segments = []

# 1. 前进一小段
print("\n===== 第1段：前进 0.2m =====")
move_forward_gui(robot, speed=20.0, distance=0.2, gui=gui)
pose = robot.get_pose()
gui.add_trajectory_point(pose[0], pose[1], pose[2], "前进1")

# 2. 左弧转弯 90°
print("\n===== 第2段：左弧转弯 90° =====")
diff_turn_gui(robot, angle=np.pi/2, speed=10.0, arc_mode=True, gui=gui)
pose = robot.get_pose()
gui.add_trajectory_point(pose[0], pose[1], pose[2], "左弧")

# 3. 前进一段
print("\n===== 第3段：前进 0.2m =====")
move_forward_gui(robot, speed=20.0, distance=0.2, gui=gui)
pose = robot.get_pose()
gui.add_trajectory_point(pose[0], pose[1], pose[2], "前进2")

# 4. 右弧转弯 90°
print("\n===== 第4段：右弧转弯 90° =====")
diff_turn_gui(robot, angle=-np.pi/2, speed=10.0, arc_mode=True, gui=gui)
pose = robot.get_pose()
gui.add_trajectory_point(pose[0], pose[1], pose[2], "右弧")

# 5. 前进一小段
print("\n===== 第5段：前进 0.2m =====")
move_forward_gui(robot, speed=20.0, distance=0.2, gui=gui)
pose = robot.get_pose()
gui.add_trajectory_point(pose[0], pose[1], pose[2], "终点")

# 保存输出
gui.save_outputs(title="S 形曲线仿真轨迹")

# 断开连接
gui.disconnect()

print("\n" + "=" * 60)
print("S 形曲线仿真总结")
print("=" * 60)
print(f"最终位置: ({pose[0]:.4f}, {pose[1]:.4f})")
print(f"最终朝向: {np.degrees(pose[2]):.1f}°")
print(f"视频: {os.path.join(OUTPUT_DIR, 'demo_s_curve.mp4')}")
print(f"轨迹图: {os.path.join(OUTPUT_DIR, 'demo_s_curve_traj.png')}")
print("=" * 60)
