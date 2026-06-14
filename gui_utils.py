"""
差速驱动机器人仿真 GUI 工具模块
提供 PyBullet 可视化 + 视频录制 + 轨迹绘制功能
使用 DIRECT 模式 + getCameraImage 获取画面，无需实际 GUI 窗口
"""
import os
import cv2
import numpy as np
import pybullet as p
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class SimRecorder:
    """仿真录制器：使用 PyBullet getCameraImage 捕获画面录制视频"""

    def __init__(self, output_path, fps=30, width=320, height=180):
        self.output_path = output_path
        self.fps = fps
        self.width = width
        self.height = height
        self.frames = []
        self.is_recording = False
        self.camera_distance = 2.5
        self.camera_yaw = 45
        self.camera_pitch = -35

    def start(self):
        self.frames = []
        self.is_recording = True
        print(f"[Recorder] 开始录制: {self.output_path}")

    def capture_frame(self, target_pos=None):
        """捕获一帧画面，可选追踪目标位置"""
        if not self.is_recording:
            return

        cam_target = target_pos if target_pos is not None else [0, 0, 0]

        view_matrix = p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=cam_target,
            distance=self.camera_distance,
            yaw=self.camera_yaw,
            pitch=self.camera_pitch,
            roll=0,
            upAxisIndex=2
        )
        proj_matrix = p.computeProjectionMatrixFOV(
            fov=60,
            aspect=self.width / self.height,
            nearVal=0.1,
            farVal=100.0
        )
        _, _, rgba, _, _ = p.getCameraImage(
            self.width, self.height,
            viewMatrix=view_matrix,
            projectionMatrix=proj_matrix,
            renderer=p.ER_TINY_RENDERER
        )
        rgb = np.array(rgba, dtype=np.uint8).reshape(self.height, self.width, 4)[:, :, :3]
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        self.frames.append(bgr)

    def stop(self):
        if not self.is_recording or len(self.frames) == 0:
            print("[Recorder] 没有录制到帧")
            return

        self.is_recording = False
        os.makedirs(os.path.dirname(self.output_path) if os.path.dirname(self.output_path) else '.', exist_ok=True)

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(self.output_path, fourcc, self.fps, (self.width, self.height))

        for frame in self.frames:
            writer.write(frame)

        writer.release()
        print(f"[Recorder] 视频已保存: {self.output_path} ({len(self.frames)}帧, {len(self.frames)/self.fps:.1f}秒)")


class TrajectoryPlotter:
    """轨迹绘制器"""

    def __init__(self, figsize=(10, 10)):
        self.figsize = figsize
        self.trajectory = []

    def add_point(self, x, y, yaw=0.0, label=""):
        self.trajectory.append((float(x), float(y), float(yaw), str(label)))

    def save(self, output_path, title="Robot Trajectory", show_arrows=True):
        if len(self.trajectory) < 2:
            print("[Plotter] 轨迹点不足")
            return

        fig, ax = plt.subplots(figsize=self.figsize)

        xs = [p[0] for p in self.trajectory]
        ys = [p[1] for p in self.trajectory]

        ax.plot(xs, ys, 'b-', linewidth=2, alpha=0.7, label='Trajectory')
        ax.plot(xs[0], ys[0], 'go', markersize=12, label='Start')
        ax.plot(xs[-1], ys[-1], 'rs', markersize=12, label='End')

        for i, (x, y, yaw, label) in enumerate(self.trajectory):
            if label and i > 0 and i < len(self.trajectory) - 1:
                ax.plot(x, y, 'ko', markersize=6)
                ax.annotate(label, (x, y), textcoords="offset points", xytext=(5, 5), fontsize=8)

        if show_arrows:
            arrow_step = max(1, len(self.trajectory) // 20)
            for i in range(0, len(self.trajectory), arrow_step):
                x, y, yaw, _ = self.trajectory[i]
                dx = 0.08 * np.cos(yaw)
                dy = 0.08 * np.sin(yaw)
                ax.arrow(x, y, dx, dy, head_width=0.03, head_length=0.02, fc='green', ec='green', alpha=0.6)

        margin = max(max(xs) - min(xs), max(ys) - min(ys)) * 0.2 + 0.3
        ax.set_xlim(min(xs) - margin, max(xs) + margin)
        ax.set_ylim(min(ys) - margin, max(ys) + margin)
        ax.set_aspect('equal')
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_title(title)
        ax.legend(loc='upper left')
        ax.grid(True, alpha=0.3)

        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"[Plotter] 轨迹图已保存: {output_path}")


class SimGUI:
    """仿真 GUI 管理器：DIRECT 模式 + 自动相机追踪 + 视频录制"""

    def __init__(self, video_path=None, traj_path=None, fps=30, record_interval=5):
        self.video_path = video_path
        self.traj_path = traj_path
        self.fps = fps
        self.record_interval = record_interval
        self.recorder = None
        self.plotter = TrajectoryPlotter()
        self.frame_counter = 0
        self.is_connected = False

    def connect(self):
        """连接 PyBullet DIRECT 模式（无实际窗口，通过 getCameraImage 获取画面）"""
        p.connect(p.DIRECT)
        self.is_connected = True
        print("[SimGUI] PyBullet 已连接: DIRECT 模式（视频录制）")

    def setup_recorder(self, output_dir="output"):
        if self.video_path:
            full_path = os.path.join(output_dir, self.video_path)
            self.recorder = SimRecorder(full_path, fps=self.fps)
            self.recorder.start()

    def record_frame(self, robot_pos=None):
        if self.recorder and self.recorder.is_recording:
            if self.frame_counter % self.record_interval == 0:
                target = [robot_pos[0], robot_pos[1], 0] if robot_pos is not None else None
                self.recorder.capture_frame(target_pos=target)
        self.frame_counter += 1

    def add_trajectory_point(self, x, y, yaw=0.0, label=""):
        self.plotter.add_point(x, y, yaw, label)

    def save_outputs(self, title="Robot Trajectory"):
        if self.recorder:
            self.recorder.stop()
        if self.traj_path:
            self.plotter.save(self.traj_path, title=title)

    def disconnect(self):
        if self.is_connected:
            p.disconnect()
            self.is_connected = False
            print("[SimGUI] PyBullet 已断开")


# ── GUI wrapper functions: 直接调用 diff_drive_api 并在循环中插入录制 ──

from diff_drive_api import move_forward as _move_forward_orig
from diff_drive_api import diff_turn as _diff_turn_orig


def move_forward_gui(robot, speed=20.0, duration=None, distance=None, gui=None):
    """包装 move_forward，在仿真循环中录制帧。直接复用 diff_drive_api 的核心逻辑。"""
    dt = 1.0 / 60.0

    if distance is not None:
        mode = "distance"
        target_dist = distance
    elif duration is not None:
        mode = "duration"
        target_time = duration
    else:
        mode = "duration"
        target_time = 1.0

    start_pose = robot.get_pose()
    start_x, start_y = start_pose[0], start_pose[1]

    if mode == "distance":
        print(f"[DiffDrive] move_forward: speed={speed:.1f} rad/s, target={target_dist:.3f}m")
    else:
        print(f"[DiffDrive] move_forward: speed={speed:.1f} rad/s, target={target_time:.2f}s")

    robot.set_wheel_velocities(speed, speed)

    frame = 0
    t_start = time.time()

    while True:
        p.stepSimulation()

        pose = robot.get_pose()
        current_x, current_y = pose[0], pose[1]
        traveled = np.sqrt((current_x - start_x) ** 2 + (current_y - start_y) ** 2)

        left_vel, right_vel = robot.get_wheel_velocities()

        if frame % 30 == 0:
            print(f"f={frame:04d} pos=({current_x:+.3f},{current_y:+.3f}) "
                  f"yaw={np.degrees(pose[2]):+.1f}° "
                  f"L={left_vel:+.1f} R={right_vel:+.1f}")

        if gui is not None:
            gui.record_frame([current_x, current_y])

        if mode == "distance":
            if traveled >= target_dist:
                break
        else:
            elapsed = (frame + 1) * dt
            if elapsed >= target_time:
                break

        frame += 1

    # 渐减速停止
    left_vel, right_vel = robot.get_wheel_velocities()
    for i in range(5):
        factor = (5 - i) / 5.0
        robot.set_wheel_velocities(left_vel * factor, right_vel * factor)
        p.stepSimulation()
        if gui is not None:
            pose = robot.get_pose()
            gui.record_frame([pose[0], pose[1]])
    robot.set_wheel_velocities(0.0, 0.0)

    final_pose = robot.get_pose()
    final_traveled = np.sqrt((final_pose[0] - start_x) ** 2 + (final_pose[1] - start_y) ** 2)
    elapsed_time = time.time() - t_start

    if mode == "distance":
        error = abs(target_dist - final_traveled)
        print(f"[DiffDrive] move_forward done: traveled={final_traveled:.3f}m, "
              f"error={error:.3f}m, time={elapsed_time:.2f}s")
    else:
        print(f"[DiffDrive] move_forward done: traveled={final_traveled:.3f}m, "
              f"time={elapsed_time:.2f}s")


def diff_turn_gui(robot, angle, speed=10.0, arc_mode=False, max_frames=3000, gui=None):
    """控制机器人转弯（GUI版），使用统一差速控制策略。

    核心思路：外侧轮始终以基础速度正向旋转（提供滚动摩擦抓地），
    内侧轮根据角度偏差从减速到反转，实现从弧线到紧转弯的平滑过渡。
    """
    dt = 1.0 / 60.0
    align_threshold = 0.08
    slow_threshold = 0.3

    target_angle = angle
    mode_str = "arc" if arc_mode else "tight"

    # 统一差速控制参数
    base_speed = min(max(speed * 6.0, 60.0), 80.0)
    min_inner_ratio = 0.3 if arc_mode else 0.15
    turn_force = 20.0

    print(f"[DiffDrive] diff_turn: angle={np.degrees(angle):+.1f}\u00b0, "
          f"speed={speed:.1f}, mode={mode_str}, base_speed={base_speed:.1f}")

    # 稳定帧
    for _ in range(15):
        robot.set_wheel_velocities(0.0, 0.0)
        p.stepSimulation()
        if gui is not None:
            pose = robot.get_pose()
            gui.record_frame([pose[0], pose[1]])

    pose = robot.get_pose()
    prev_yaw = pose[2]
    start_x, start_y = pose[0], pose[1]
    cum_turned = 0.0

    frame = 0
    t_start = time.time()
    remaining = target_angle

    while True:
        if frame >= max_frames:
            print(f"[DiffDrive] diff_turn WARNING: reached max frames {max_frames}, "
                  f"turned={np.degrees(cum_turned):+.1f}\u00b0, "
                  f"remaining={np.degrees(remaining):+.1f}\u00b0")
            break

        p.stepSimulation()

        if gui is not None:
            pose = robot.get_pose()
            gui.record_frame([pose[0], pose[1]])

        pose = robot.get_pose()
        current_yaw = pose[2]

        d_yaw = current_yaw - prev_yaw
        if d_yaw > np.pi:
            d_yaw -= 2 * np.pi
        elif d_yaw < -np.pi:
            d_yaw += 2 * np.pi
        cum_turned += d_yaw
        prev_yaw = current_yaw

        remaining = target_angle - cum_turned

        if abs(remaining) < align_threshold:
            break

        # ── 统一差速控制 ──
        abs_rem = abs(remaining)

        if abs_rem > slow_threshold:
            diff_ratio = 1.0
        else:
            diff_ratio = max(0.3, abs_rem / slow_threshold)

        inner_speed = base_speed * (1.0 - diff_ratio * (1.0 - min_inner_ratio))

        if remaining > 0:  # 左转：左轮外侧（高速），右轮内侧（低速/反转）
            left_vel = base_speed
            right_vel = inner_speed
        else:  # 右转：右轮外侧（高速），左轮内侧（低速/反转）
            left_vel = inner_speed
            right_vel = base_speed

        robot.set_wheel_velocities(left_vel, right_vel, force=turn_force)

        if frame % 30 == 0:
            left_actual, right_actual = robot.get_wheel_velocities()
            print(f"f={frame:04d} pos=({pose[0]:+.3f},{pose[1]:+.3f}) "
                  f"yaw={np.degrees(current_yaw):+.1f}\u00b0 "
                  f"L={left_actual:+.1f} R={right_actual:+.1f} "
                  f"turned={np.degrees(cum_turned):+.1f}\u00b0 "
                  f"rem={np.degrees(remaining):+.1f}\u00b0")

        frame += 1

    # 渐减速停止
    left_vel, right_vel = robot.get_wheel_velocities()
    for i in range(5):
        factor = (5 - i) / 5.0
        robot.set_wheel_velocities(left_vel * factor, right_vel * factor)
        p.stepSimulation()
        if gui is not None:
            pose = robot.get_pose()
            gui.record_frame([pose[0], pose[1]])
    robot.set_wheel_velocities(0.0, 0.0)

    elapsed_time = time.time() - t_start
    final_pose = robot.get_pose()
    arc_dist = np.sqrt((final_pose[0] - start_x) ** 2 + (final_pose[1] - start_y) ** 2)
    print(f"[DiffDrive] diff_turn done: turned={np.degrees(cum_turned):+.1f}\u00b0, "
          f"error={np.degrees(remaining):+.1f}\u00b0, "
          f"arc_dist={arc_dist:.3f}m, time={elapsed_time:.2f}s")
