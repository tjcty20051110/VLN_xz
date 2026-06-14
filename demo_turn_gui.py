import os, sys
os.chdir('e:/vln_xz')
sys.path.insert(0, 'e:/vln_xz')

import pybullet as p
import pybullet_data
import numpy as np

from robot import DesktopRobot
from gui_utils import SimGUI, diff_turn_gui

# ========== 配置 ==========
OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ========== 初始化 GUI 仿真 ==========
gui = SimGUI(
    video_path="demo_turn.mp4",
    traj_path=os.path.join(OUTPUT_DIR, "demo_turn_traj.png"),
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
print("Demo GUI: 转弯仿真")
print("=" * 60)

# 开始录制
gui.setup_recorder(OUTPUT_DIR)

# 3 次转弯演示
turns = [
    (np.pi / 2, 10.0, "左转 90°"),
    (-np.pi / 2, 10.0, "右转 90°"),
    (np.pi, 8.0, "左转 180°"),
]

cumulative_angle = 0.0

for i, (angle, speed, desc) in enumerate(turns, 1):
    print(f"\n=== 第 {i} 次转弯: {desc} ===")
    diff_turn_gui(robot, angle=angle, speed=speed, gui=gui)
    
    pose = robot.get_pose()
    gui.add_trajectory_point(pose[0], pose[1], pose[2], f"T{i}")
    
    cumulative_angle += angle

# 添加终点轨迹点
final_pose = robot.get_pose()
gui.add_trajectory_point(final_pose[0], final_pose[1], final_pose[2], "终点")

# 保存输出
gui.save_outputs(title="转弯仿真轨迹")

# 断开连接
gui.disconnect()

print("\n" + "=" * 60)
print(f"累计指令转角: {np.degrees(cumulative_angle):+.1f}°")
print(f"最终朝向: {np.degrees(final_pose[2]):.1f}°")
print(f"最终位置: ({final_pose[0]:.3f}, {final_pose[1]:.3f})")
print(f"视频: {os.path.join(OUTPUT_DIR, 'demo_turn.mp4')}")
print(f"轨迹图: {os.path.join(OUTPUT_DIR, 'demo_turn_traj.png')}")
print("=" * 60)
