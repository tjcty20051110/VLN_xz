"""
差速驱动机器人运动接口模块
基于 PyBullet 仿真环境，提供 move_forward / diff_turn / stop_robot / get_robot_state 接口
"""
import pybullet as p
import numpy as np
import time


def move_forward(robot, speed=20.0, duration=None, distance=None):
    """
    控制机器人前进，支持按时长模式和按距离模式。

    参数:
        robot: DesktopRobot 实例
        speed: 左右轮速度 (rad/s)，默认 20.0
        duration: 前进时长（秒），指定后按时间前进
        distance: 前进距离（米），指定后按距离前进
                  当 duration 和 distance 都为 None 时，默认 duration=1.0
    """
    dt = 1.0 / 60.0

    # 确定模式
    if distance is not None:
        mode = "distance"
        target_dist = distance
    elif duration is not None:
        mode = "duration"
        target_time = duration
    else:
        mode = "duration"
        target_time = 1.0

    # 记录起始位姿
    start_pose = robot.get_pose()
    start_x, start_y = start_pose[0], start_pose[1]

    # 打印开始信息
    if mode == "distance":
        print(f"[DiffDrive] move_forward: speed={speed:.1f} rad/s, target={target_dist:.3f}m")
    else:
        print(f"[DiffDrive] move_forward: speed={speed:.1f} rad/s, target={target_time:.2f}s")

    # 设置轮速
    robot.set_wheel_velocities(speed, speed)

    frame = 0
    t_start = time.time()

    while True:
        p.stepSimulation()

        pose = robot.get_pose()
        current_x, current_y = pose[0], pose[1]
        traveled = np.sqrt((current_x - start_x) ** 2 + (current_y - start_y) ** 2)

        left_vel, right_vel = robot.get_wheel_velocities()

        # 每 30 帧输出过程信息
        if frame % 30 == 0:
            print(f"f={frame:04d} pos=({current_x:+.3f},{current_y:+.3f}) "
                  f"yaw={np.degrees(pose[2]):+.1f}\u00b0 "
                  f"L={left_vel:+.1f} R={right_vel:+.1f}")

        # 判断是否到达目标
        if mode == "distance":
            if traveled >= target_dist:
                break
        else:
            elapsed = (frame + 1) * dt
            if elapsed >= target_time:
                break

        frame += 1

    # 停止机器人
    stop_robot(robot)

    # 最终位姿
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


def diff_turn(robot, angle, speed=10.0, arc_mode=False, max_frames=3000):
    """
    控制机器人转弯。使用统一差速控制策略。

    核心思路：外侧轮始终以基础速度正向旋转（提供滚动摩擦抓地），
    内侧轮根据角度偏差从减速到反转，实现从弧线到紧转弯的平滑过渡。
    这避免了内侧轮低速打滑的问题（原策略右转内侧仅 4 rad/s 导致卡死）。

    参数:
        robot: DesktopRobot 实例
        angle: 转弯角度（弧度），>0 左转，<0 右转
        speed: 转弯速度参数 (rad/s)，控制基础轮速，默认 10.0
        arc_mode: False=紧转弯（内侧轮可反转），True=弧线转弯（内侧轮保持正向）
        max_frames: 最大仿真帧数，默认 3000（约 50 秒），防止无限循环
    """
    dt = 1.0 / 60.0
    align_threshold = 0.08  # ≈4.6°，对齐阈值
    slow_threshold = 0.3    # ≈17.2°，减速阈值

    target_angle = angle
    mode_str = "arc" if arc_mode else "tight"

    # 统一差速控制参数
    # 外侧轮始终以 base_speed 正向旋转，确保滚动摩擦抓地
    base_speed = min(max(speed * 6.0, 60.0), 80.0)

    # 内侧轮最低速度比例：
    # 紧转弯：最低为基础速度的 15%（保持正向，避免翻车）
    # 弧线转弯：最低为基础速度的 30%（更温和的弧线）
    min_inner_ratio = 0.3 if arc_mode else 0.15

    # 转弯力矩：20 Nm（平衡转向力与稳定性）
    turn_force = 20.0

    print(f"[DiffDrive] diff_turn: angle={np.degrees(angle):+.1f}\u00b0, "
          f"speed={speed:.1f}, mode={mode_str}, base_speed={base_speed:.1f}")

    # ── 稳定帧：确保机器人从静止状态开始 ──
    for _ in range(15):
        robot.set_wheel_velocities(0.0, 0.0)
        p.stepSimulation()

    # 记录初始 yaw 和位置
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

        pose = robot.get_pose()
        current_yaw = pose[2]

        # 累计转角跟踪（避免 ±π 边界跳变）
        d_yaw = current_yaw - prev_yaw
        if d_yaw > np.pi:
            d_yaw -= 2 * np.pi
        elif d_yaw < -np.pi:
            d_yaw += 2 * np.pi
        cum_turned += d_yaw
        prev_yaw = current_yaw

        remaining = target_angle - cum_turned

        # 判断是否对齐
        if abs(remaining) < align_threshold:
            break

        # ── 统一差速控制 ──
        abs_rem = abs(remaining)

        # 速度差比例：角度大时差大（紧转弯），角度小时差小（弧线）
        if abs_rem > slow_threshold:
            diff_ratio = 1.0
        else:
            diff_ratio = max(0.3, abs_rem / slow_threshold)

        # 内侧轮速度：从 base_speed（直行）平滑过渡到 min_inner_ratio * base_speed（最大差速）
        inner_speed = base_speed * (1.0 - diff_ratio * (1.0 - min_inner_ratio))

        if remaining > 0:  # 左转：左轮外侧（高速），右轮内侧（低速/反转）
            left_vel = base_speed
            right_vel = inner_speed
        else:  # 右转：右轮外侧（高速），左轮内侧（低速/反转）
            left_vel = inner_speed
            right_vel = base_speed

        robot.set_wheel_velocities(left_vel, right_vel, force=turn_force)

        # 每 30 帧输出过程信息
        if frame % 30 == 0:
            left_actual, right_actual = robot.get_wheel_velocities()
            print(f"f={frame:04d} pos=({pose[0]:+.3f},{pose[1]:+.3f}) "
                  f"yaw={np.degrees(current_yaw):+.1f}\u00b0 "
                  f"L={left_actual:+.1f} R={right_actual:+.1f} "
                  f"turned={np.degrees(cum_turned):+.1f}\u00b0 "
                  f"rem={np.degrees(remaining):+.1f}\u00b0")

        frame += 1

    # 停止机器人
    stop_robot(robot)

    # 稳定帧：让机器人完全停止
    for _ in range(10):
        robot.set_wheel_velocities(0.0, 0.0)
        p.stepSimulation()

    elapsed_time = time.time() - t_start
    final_pose = robot.get_pose()
    arc_dist = np.sqrt((final_pose[0] - start_x) ** 2 + (final_pose[1] - start_y) ** 2)
    print(f"[DiffDrive] diff_turn done: turned={np.degrees(cum_turned):+.1f}\u00b0, "
          f"error={np.degrees(remaining):+.1f}\u00b0, "
          f"arc_dist={arc_dist:.3f}m, time={elapsed_time:.2f}s")


def stop_robot(robot):
    """
    停止机器人，使用 5 帧 ramp-down 渐减速避免急停翻车。
    """
    left_vel, right_vel = robot.get_wheel_velocities()
    n_ramp = 5

    for i in range(n_ramp):
        factor = (n_ramp - i) / float(n_ramp)
        step_l = left_vel * factor
        step_r = right_vel * factor
        robot.set_wheel_velocities(step_l, step_r)
        p.stepSimulation()

    robot.set_wheel_velocities(0.0, 0.0)


def get_robot_state(robot):
    """
    获取机器人当前状态。

    返回:
        dict: {'x': float, 'y': float, 'yaw': float, 'left_vel': float, 'right_vel': float}
    """
    pose = robot.get_pose()
    left_vel, right_vel = robot.get_wheel_velocities()
    return {
        'x': float(pose[0]),
        'y': float(pose[1]),
        'yaw': float(pose[2]),
        'left_vel': float(left_vel),
        'right_vel': float(right_vel),
    }
