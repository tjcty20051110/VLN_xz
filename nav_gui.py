"""
基于 tkinter 的简化差速轮导航 GUI 界面
策略（v17 - 简化差速轮直行 + 状态机）：
  1. 前进到 blue 点（差速控制 + 路径跟踪）
  2. 停止 3 秒
  3. 倒退一定距离（沿当前朝向后退）
  4. 倒退完成后原地右转 90°
  5. 前进到 purple 点
  6. 前进到 red 点
完全跳过 LLM 规划与拓扑路径搜索，只用差速轮直接控制
"""

import tkinter as tk
from tkinter import ttk
import time
import pybullet as p
import pybullet_data
import numpy as np
import cv2
from PIL import Image, ImageTk

from robot import DesktopRobot
from maze_env import MazeEnvironment
# LLM 规划已禁用 —— 不再导入/使用 TopoNavigator / LLMPlanner / TaskExecutor
# from navigation import TopoNavigator
# from llm_planner import LLMPlanner
# from task_executor import TaskExecutor
from visual_slam import MonocularSLAM


# ============================================================================
# 轻量级 BFS 路径规划器（不依赖 LLM，只用 maze_layout）
# ============================================================================
def bfs_path_planning(maze_layout, start_grid, goal_grid):
    """
    简单的 BFS 路径规划器
    输入:
        maze_layout: 2D 列表 (0=通道, 1=墙)
        start_grid:  (i, j) 起点网格
        goal_grid:   (i, j) 终点网格
    返回:
        path: [(i0,j0), (i1,j1), ...] 从 start 到 goal 的网格路径
        失败返回 None
    """
    from collections import deque
    rows = len(maze_layout)
    cols = len(maze_layout[0])
    if not (0 <= start_grid[0] < rows and 0 <= start_grid[1] < cols):
        return None
    if not (0 <= goal_grid[0] < rows and 0 <= goal_grid[1] < cols):
        return None
    if maze_layout[start_grid[0]][start_grid[1]] == 1:
        return None
    if maze_layout[goal_grid[0]][goal_grid[1]] == 1:
        return None

    visited = {start_grid: None}
    queue = deque([start_grid])
    while queue:
        cur = queue.popleft()
        if cur == goal_grid:
            # 重建路径
            path = []
            while cur is not None:
                path.append(cur)
                cur = visited[cur]
            return list(reversed(path))
        i, j = cur
        for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            ni, nj = i + di, j + dj
            if 0 <= ni < rows and 0 <= nj < cols:
                if maze_layout[ni][nj] == 0 and (ni, nj) not in visited:
                    visited[(ni, nj)] = cur
                    queue.append((ni, nj))
    return None


def grid_to_world(grid, grid_size, cell_size):
    """网格坐标 → 世界坐标 (x, y)"""
    offset = (grid_size * cell_size) / 2 - cell_size / 2
    i, j = grid
    x = j * cell_size - offset
    y = offset - i * cell_size
    return np.array([x, y])


def world_to_grid(pos, grid_size, cell_size):
    """世界坐标 → 网格坐标 (i, j)"""
    offset = (grid_size * cell_size) / 2 - cell_size / 2
    j = int((pos[0] + offset) / cell_size)
    i = int((offset - pos[1]) / cell_size)
    return (i, j)


def simplify_path_to_waypoints(path):
    """
    将网格路径简化为转向点序列
    策略：保留方向变化的格子作为 waypoint
    """
    if not path or len(path) < 2:
        return path or []
    waypoints = [path[0]]
    for k in range(1, len(path) - 1):
        prev_dir = (path[k][0] - path[k-1][0], path[k][1] - path[k-1][1])
        next_dir = (path[k+1][0] - path[k][0], path[k+1][1] - path[k][1])
        if prev_dir != next_dir:
            waypoints.append(path[k])
    waypoints.append(path[-1])
    return waypoints


# ============================================================================
# 简化的差速轮控制器（状态机）
# ============================================================================
class DiffDriveController:
    """
    简化的差速轮控制器 —— 不依赖 LLM，但使用 BFS 路径规划绕开墙体

    状态机：
      0. IDLE              - 等待
      1. GOTO_BLUE         - 直行到 blue（差速控制）
      2. WAIT_3S           - 停止 3 秒
      3. REVERSE_BACK      - 倒退一定距离
      4. RIGHT_TURN_90     - 原地右转 90°
      5. GOTO_PURPLE       - 沿 BFS 路径跟踪到 purple
      6. GOTO_RED          - 沿 BFS 路径跟踪到 red
      7. DONE              - 全部完成
    """
    def __init__(self, env, robot):
        self.env = env
        self.robot = robot

        # 状态
        self.state = 0
        self.state_names = [
            "IDLE", "GOTO_BLUE", "WAIT_3S", "REVERSE_BACK",
            "RIGHT_TURN_90", "GOTO_PURPLE", "GOTO_RED", "DONE"
        ]

        # 目标 waypoint 位置（解析后填入）
        self.blue_pos = None
        self.purple_pos = None
        self.red_pos = None

        # BFS 路径（grid 坐标列表 + 简化的 waypoint 世界坐标列表）
        self.purple_path_grid = None
        self.purple_waypoints = None  # list of np.array([x, y])
        self.purple_wp_idx = 0
        self.purple_planned = False  # 防止每帧重规划

        self.red_path_grid = None
        self.red_waypoints = None
        self.red_wp_idx = 0
        self.red_planned = False

        # 倒车参数
        self.reverse_target_dist = 0.25   # 倒车总距离（米）
        self.reverse_start_pos = None
        self.reverse_distance = 0.0

        # 右转参数（累计角度，避免 ±π 跳变）
        self.turn_prev_yaw = None
        self.turn_total = 0.0

        # 帧计数（替代 time.time()，避免环境异常）
        self.frame_in_state = 0
        self.startup_grace_frames = 5
        self.dbg_counter = 0

        # 速度参数（差速轮专用，轮子无原地打滑）
        self.straight_speed = 20.0   # 直行轮速 (rad/s)
        self.reverse_speed = -18.0   # 倒车轮速 (rad/s)
        self.turn_speed = 10.0       # 原地转向轮速 (rad/s)
        self.align_threshold = 0.12  # 直行对齐阈值 (rad)
        self.turn_align_threshold = 0.05  # 转向完成阈值 (rad)
        self.goal_reach_dist = 0.12  # 目标点到达距离 (m)
        self.wp_reach_dist = 0.10    # waypoint 到达距离 (m)

    def reset(self):
        self.state = 0
        self.reverse_start_pos = None
        self.reverse_distance = 0.0
        self.turn_prev_yaw = None
        self.turn_total = 0.0
        self.frame_in_state = 0
        self.dbg_counter = 0

    def start(self):
        """启动整个任务序列：直接进入 GOTO_BLUE，并预计算到 purple / red 的 BFS 路径"""
        all_wp = self.env.get_all_waypoints()
        self.blue_pos = np.array(all_wp['blue']['world_pos'][:2])
        self.purple_pos = np.array(all_wp['purple']['world_pos'][:2])
        self.red_pos = np.array(all_wp['red']['world_pos'][:2])

        # 预计算 BFS 路径（让 robot 直接知道怎么绕开墙）
        self._compute_bfs_paths()

        self.state = 1
        self.frame_in_state = 0
        self.dbg_counter = 0
        print(f"[DiffDrive] Started.")
        print(f"  blue   = {self.blue_pos}")
        print(f"  purple = {self.purple_pos}  path_wps={len(self.purple_waypoints) if self.purple_waypoints else 0}")
        print(f"  red    = {self.red_pos}  path_wps={len(self.red_waypoints) if self.red_waypoints else 0}")

    def _compute_bfs_paths(self):
        """计算到 purple 和 red 的 BFS 路径"""
        maze = self.env.get_maze_layout()
        grid_size = self.env.grid_size
        cell_size = self.env.get_cell_size()
        blue_grid = (all_wp_for_grid := self.env.get_all_waypoints()['blue']['grid_pos'])
        purple_grid = tuple(self.env.get_all_waypoints()['purple']['grid_pos'])
        red_grid = tuple(self.env.get_all_waypoints()['red']['grid_pos'])

        # BFS to purple from blue（先用蓝图，后面右转后从当前位置重新规划）
        path1 = bfs_path_planning(maze, blue_grid, purple_grid)
        if path1:
            wp1 = simplify_path_to_waypoints(path1)
            self.purple_path_grid = path1
            self.purple_waypoints = [grid_to_world(g, grid_size, cell_size) for g in wp1]
            print(f"[DiffDrive] BFS blue→purple: {len(path1)} grids → {len(self.purple_waypoints)} waypoints")
        else:
            print(f"[DiffDrive] BFS blue→purple: NO PATH")

        # BFS to red from purple
        path2 = bfs_path_planning(maze, purple_grid, red_grid)
        if path2:
            wp2 = simplify_path_to_waypoints(path2)
            self.red_path_grid = path2
            self.red_waypoints = [grid_to_world(g, grid_size, cell_size) for g in wp2]
            print(f"[DiffDrive] BFS purple→red: {len(path2)} grids → {len(self.red_waypoints)} waypoints")
        else:
            print(f"[DiffDrive] BFS purple→red: NO PATH")

    def _replan_path_from_current(self, target_color):
        """根据当前位置重新规划路径（用于在 reverse/turn 之后从实际位置出发）"""
        maze = self.env.get_maze_layout()
        grid_size = self.env.grid_size
        cell_size = self.env.get_cell_size()
        cur_grid = world_to_grid(self.robot.get_pose()[:2], grid_size, cell_size)

        # 确保起点是开放的（如果当前位置刚好在墙边，用相邻开放格子）
        if maze[cur_grid[0]][cur_grid[1]] == 1:
            for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                ni, nj = cur_grid[0] + di, cur_grid[1] + dj
                if 0 <= ni < grid_size and 0 <= nj < grid_size and maze[ni][nj] == 0:
                    cur_grid = (ni, nj)
                    break

        target_grid = tuple(self.env.get_all_waypoints()[target_color]['grid_pos'])
        path = bfs_path_planning(maze, cur_grid, target_grid)
        if path:
            wp = simplify_path_to_waypoints(path)
            waypoints = [grid_to_world(g, grid_size, cell_size) for g in wp]
            return waypoints
        return None

    def get_status(self):
        if 0 <= self.state < len(self.state_names):
            return f"State {self.state}/{len(self.state_names)-1}: {self.state_names[self.state]}"
        return "Unknown"

    def is_done(self):
        return self.state == 7  # DONE

    @staticmethod
    def _unwrap_delta(current, prev):
        """处理 ±π 跳变，返回 unwrap 后的 delta"""
        d = current - prev
        if d > np.pi:
            d -= 2 * np.pi
        elif d < -np.pi:
            d += 2 * np.pi
        return d

    def _goto_target(self, target_pos, current_pose):
        """
        差速直行到目标点（带小角度转向修正）
        返回 (L, R, distance, angle_error)

        关键：使用比例转向控制 omega = Kp * |angle_error|，
        避免恒定 omega=10 在小角度误差时过冲（260°/s yaw rate 导致震荡）。
        比例控制下：
          - |err|=0.78 rad: omega=3.9 rad/s → yaw_rate=1.76 rad/s（可控）
          - |err|=0.20 rad: omega=1.0 rad/s → yaw_rate=0.45 rad/s（精细调整）
        """
        dx = target_pos[0] - current_pose[0]
        dy = target_pos[1] - current_pose[1]
        distance = np.sqrt(dx*dx + dy*dy)
        target_angle = np.arctan2(dy, dx)
        current_yaw = current_pose[2]
        angle_error = target_angle - current_yaw
        angle_error = np.arctan2(np.sin(angle_error), np.cos(angle_error))

        if abs(angle_error) > self.align_threshold:
            # 比例转向：Kp=5.0，最小 1.0 rad/s 防止卡死，最大 8.0 rad/s
            omega = min(8.0, max(1.0, abs(angle_error) * 5.0))
            if angle_error > 0:
                L, R = -omega, +omega   # 左转
            else:
                L, R = +omega, -omega   # 右转
        else:
            # 已对齐：边走边修正（小角度差速）
            diff = angle_error * 8.0
            L = self.straight_speed - diff
            R = self.straight_speed + diff
        return L, R, distance, angle_error

    def update(self, current_pose, dt):
        """
        主更新函数 —— 状态机
        返回 (left_vel, right_vel) 轮速指令
        """
        self.frame_in_state += 1
        L, R = 0.0, 0.0
        in_grace = self.frame_in_state <= self.startup_grace_frames

        # 调试输出
        self.dbg_counter += 1
        debug_print = (self.dbg_counter % 30 == 0)

        # ====================================================================
        # 状态 0: IDLE
        # ====================================================================
        if self.state == 0:
            L, R = 0.0, 0.0

        # ====================================================================
        # 状态 1: GOTO_BLUE —— 差速直行到 blue
        # ====================================================================
        elif self.state == 1:
            if in_grace:
                # 启动保护帧，避免初始速度脉冲
                L, R = 0.0, 0.0
            else:
                L, R, dist, ang_err = self._goto_target(self.blue_pos, current_pose)
                if dist < self.goal_reach_dist:
                    if debug_print:
                        print(f"[DiffDrive] GOTO_BLUE reached (dist={dist:.3f}m)")
                    self.state = 2  # WAIT_3S
                    self.frame_in_state = 0
                    L, R = 0.0, 0.0
            if debug_print and not in_grace:
                print(f"[DiffDrive] GOTO_BLUE: pos=({current_pose[0]:+.2f},{current_pose[1]:+.2f}) "
                      f"target={self.blue_pos} dist={np.linalg.norm(self.blue_pos - current_pose[:2]):.3f}m "
                      f"ang_err={np.degrees(ang_err):+.1f}° L={L:+.1f} R={R:+.1f}")

        # ====================================================================
        # 状态 2: WAIT_3S —— 停止 3 秒
        # ====================================================================
        elif self.state == 2:
            L, R = 0.0, 0.0
            wait_frames = 3 * 60  # 3 秒 = 180 帧
            if self.frame_in_state >= wait_frames:
                if debug_print:
                    print(f"[DiffDrive] WAIT_3S done (frames={self.frame_in_state})")
                # 进入倒车状态
                self.reverse_start_pos = np.array(current_pose[:2])
                self.reverse_distance = 0.0
                self.state = 3
                self.frame_in_state = 0

        # ====================================================================
        # 状态 3: REVERSE_BACK —— 倒退 0.25m
        # ====================================================================
        elif self.state == 3:
            # 沿车体后方方向倒车（两轮同速反转）
            L = self.reverse_speed
            R = self.reverse_speed
            if self.reverse_start_pos is not None:
                current_pos = np.array(current_pose[:2])
                self.reverse_distance = np.linalg.norm(current_pos - self.reverse_start_pos)
                if self.reverse_distance >= self.reverse_target_dist:
                    if debug_print:
                        print(f"[DiffDrive] REVERSE_BACK done (dist={self.reverse_distance:.3f}m)")
                    L, R = 0.0, 0.0
                    # 准备右转 90°（右转 = yaw 减小 = -π/2）
                    self.turn_prev_yaw = current_pose[2]
                    self.turn_total = 0.0
                    self.state = 4
                    self.frame_in_state = 0
            if debug_print:
                print(f"[DiffDrive] REVERSE: dist={self.reverse_distance:.3f}/{self.reverse_target_dist:.3f}m")

        # ====================================================================
        # 状态 4: RIGHT_TURN_90 —— 原地右转 90°
        # ====================================================================
        elif self.state == 4:
            current_yaw = current_pose[2]
            d_yaw = self._unwrap_delta(current_yaw, self.turn_prev_yaw)
            self.turn_total += d_yaw
            self.turn_prev_yaw = current_yaw
            # 目标：转过 -π/2（右转 = 顺时针 = yaw 减小）
            remaining = (-np.pi / 2) - self.turn_total
            if abs(remaining) < self.turn_align_threshold:
                if debug_print:
                    print(f"[DiffDrive] RIGHT_TURN done (turned={np.degrees(self.turn_total):.1f}°)")
                L, R = 0.0, 0.0
                self.state = 5
                self.frame_in_state = 0
            else:
                # 比例转向：误差大时转得快，小时转得慢（避免过冲）
                omega = min(8.0, max(1.0, abs(remaining) * 5.0))
                L, R = +omega, -omega
            if debug_print:
                print(f"[DiffDrive] TURN: total={np.degrees(self.turn_total):+.1f}° "
                      f"remaining={np.degrees(remaining):+.1f}° L={L:+.1f} R={R:+.1f}")

        # ====================================================================
        # 状态 5: GOTO_PURPLE —— 沿 BFS 路径 waypoint 列表跟踪到 purple
        # ====================================================================
        elif self.state == 5:
            # 在第一次进入此状态时，从当前位置重新规划（机器人在 reverse+turn 后位置变了）
            if not self.purple_planned:
                new_wps = self._replan_path_from_current('purple')
                if new_wps:
                    self.purple_waypoints = new_wps
                    self.purple_wp_idx = 0
                    self.purple_planned = True
                    if debug_print:
                        print(f"[DiffDrive] Replan to purple: {len(new_wps)} waypoints = {new_wps}")
                else:
                    # 规划失败 → 跳过此状态
                    print(f"[DiffDrive] No path to purple, skip")
                    self.state = 6
                    self.frame_in_state = 0

            if self.purple_waypoints and self.purple_wp_idx < len(self.purple_waypoints):
                target = self.purple_waypoints[self.purple_wp_idx]
                L, R, dist, ang_err = self._goto_target(target, current_pose)
                if dist < self.wp_reach_dist:
                    if debug_print:
                        print(f"[DiffDrive] Waypoint {self.purple_wp_idx+1}/{len(self.purple_waypoints)} reached")
                    self.purple_wp_idx += 1
                    L, R = 0.0, 0.0
                # 全部 waypoint 到达 → 状态切换
                if self.purple_wp_idx >= len(self.purple_waypoints):
                    if debug_print:
                        print(f"[DiffDrive] GOTO_PURPLE completed (all wps reached)")
                    self.state = 6
                    self.frame_in_state = 0
                    L, R = 0.0, 0.0
            if debug_print:
                wp_str = f"wp {self.purple_wp_idx+1}/{len(self.purple_waypoints) if self.purple_waypoints else 0}"
                print(f"[DiffDrive] GOTO_PURPLE [{wp_str}]: pos=({current_pose[0]:+.2f},{current_pose[1]:+.2f}) "
                      f"dist={dist:.3f}m ang_err={np.degrees(ang_err):+.1f}°")

        # ====================================================================
        # 状态 6: GOTO_RED —— 沿 BFS 路径 waypoint 列表跟踪到 red
        # ====================================================================
        elif self.state == 6:
            if not self.red_planned:
                new_wps = self._replan_path_from_current('red')
                if new_wps:
                    self.red_waypoints = new_wps
                    self.red_wp_idx = 0
                    self.red_planned = True
                    if debug_print:
                        print(f"[DiffDrive] Replan to red: {len(new_wps)} waypoints = {new_wps}")
                else:
                    print(f"[DiffDrive] No path to red, skip")
                    self.state = 7  # DONE
                    self.frame_in_state = 0

            if self.red_waypoints and self.red_wp_idx < len(self.red_waypoints):
                target = self.red_waypoints[self.red_wp_idx]
                L, R, dist, ang_err = self._goto_target(target, current_pose)
                if dist < self.wp_reach_dist:
                    if debug_print:
                        print(f"[DiffDrive] Waypoint {self.red_wp_idx+1}/{len(self.red_waypoints)} reached")
                    self.red_wp_idx += 1
                    L, R = 0.0, 0.0
                if self.red_wp_idx >= len(self.red_waypoints):
                    if debug_print:
                        print(f"[DiffDrive] GOTO_RED completed (all wps reached)")
                    self.state = 7  # DONE
                    self.frame_in_state = 0
                    L, R = 0.0, 0.0
            if debug_print:
                wp_str = f"wp {self.red_wp_idx+1}/{len(self.red_waypoints) if self.red_waypoints else 0}"
                print(f"[DiffDrive] GOTO_RED [{wp_str}]: pos=({current_pose[0]:+.2f},{current_pose[1]:+.2f}) "
                      f"dist={dist:.3f}m ang_err={np.degrees(ang_err):+.1f}°")

        # ====================================================================
        # 状态 7: DONE
        # ====================================================================
        elif self.state == 7:
            L, R = 0.0, 0.0

        return L, R


# ============================================================================
# 简化的导航 GUI
# ============================================================================
class NavigationGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Simplified Diff-Drive Navigation GUI (v17)")
        self.root.geometry("1400x850")

        # 仿真状态
        self.running = False
        self.dt = 1.0 / 60.0

        # 初始化仿真
        self._init_simulation()

        # 构建GUI
        self._build_gui()

        # 开始更新循环
        self._update()

    def _init_simulation(self):
        """初始化 PyBullet 仿真（DIRECT 模式，无渲染开销）"""
        self.physics_client = p.connect(p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())

        self.env = MazeEnvironment(maze_size=4.0, wall_height=0.3)
        start_pos = self.env.get_start_position()

        self.robot = DesktopRobot(start_pos=start_pos, start_ori=[0, 0, 0])
        self.slam = MonocularSLAM()

        # 差速轮控制器（替代 LLMPlanner / TaskExecutor）
        self.controller = DiffDriveController(self.env, self.robot)

        p.setTimeStep(self.dt)

    def _build_gui(self):
        """构建GUI界面"""
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # ===== 左侧：3D 仿真鸟瞰图 =====
        left_frame = ttk.Frame(main_frame)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        sim_label_frame = ttk.LabelFrame(left_frame, text="3D Simulation View")
        sim_label_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        self.sim_canvas = tk.Canvas(sim_label_frame, bg='black')
        self.sim_canvas.pack(fill=tk.BOTH, expand=True, padx=2, pady=2)

        # ===== 控制面板 =====
        control_frame = ttk.LabelFrame(left_frame, text="Navigation Control (Simplified)")
        control_frame.pack(fill=tk.X, padx=5, pady=5)

        # 策略说明
        info_label = ttk.Label(
            control_frame,
            text="策略 (v17): 1)Goto blue  2)Wait 3s  3)Reverse 0.25m  "
                 "4)Turn right 90°  5)Goto purple  6)Goto red  [LLM 已禁用]",
            font=('Arial', 9)
        )
        info_label.pack(fill=tk.X, padx=5, pady=2)

        # 按钮行
        btn_frame = ttk.Frame(control_frame)
        btn_frame.pack(fill=tk.X, padx=5, pady=5)

        self.start_btn = ttk.Button(
            btn_frame, text="Start", command=self._on_start
        )
        self.start_btn.pack(side=tk.LEFT, padx=5)

        self.stop_btn = ttk.Button(btn_frame, text="Stop", command=self._on_stop)
        self.stop_btn.pack(side=tk.LEFT, padx=5)

        self.reset_btn = ttk.Button(btn_frame, text="Reset", command=self._on_reset)
        self.reset_btn.pack(side=tk.LEFT, padx=5)

        # 状态
        self.status_var = tk.StringVar(value="Ready - Click Start")
        ttk.Label(
            control_frame, textvariable=self.status_var, font=('Arial', 10, 'bold')
        ).pack(side=tk.LEFT, padx=5)

        # ===== 右侧面板：相机 + SLAM =====
        right_frame = ttk.Frame(main_frame, width=380)
        right_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=5, pady=5)
        right_frame.pack_propagate(False)

        cam_frame = ttk.LabelFrame(right_frame, text="Robot Camera")
        cam_frame.pack(fill=tk.X, padx=2, pady=3)
        self.cam_label = ttk.Label(cam_frame)
        self.cam_label.pack(padx=2, pady=2)

        slam_frame = ttk.LabelFrame(right_frame, text="SLAM Visualization")
        slam_frame.pack(fill=tk.X, padx=2, pady=3)
        self.slam_label = ttk.Label(slam_frame)
        self.slam_label.pack(padx=2, pady=2)

    def _on_start(self):
        """开始导航"""
        self.controller.start()
        self.running = True
        self.status_var.set("Running...")

    def _on_stop(self):
        """停止导航"""
        self.running = False
        self.robot.set_wheel_velocities(0, 0)
        self.status_var.set("Stopped")

    def _on_reset(self):
        """重置仿真"""
        self.running = False
        start_pos = self.env.get_start_position()
        self.robot.reset(start_pos, [0, 0, 0])
        self.slam.reset()
        self.controller.reset()
        self.status_var.set("Reset - Ready")

    def _update(self):
        """主更新循环"""
        if self.running and not self.controller.is_done():
            current_pose = self.robot.get_pose()

            # 简化的差速轮控制（无 LLM 规划）
            left_vel, right_vel = self.controller.update(current_pose, self.dt)
            self.robot.set_wheel_velocities(left_vel, right_vel)

            # 步进仿真
            p.stepSimulation()

            # 更新状态
            self.status_var.set(self.controller.get_status())

            # 更新相机 + SLAM
            try:
                rgb_image, _ = self.robot.get_camera_image()
                slam_image = self.slam.process_frame(rgb_image, current_pose)
                self._update_camera(rgb_image)
                self._update_slam(slam_image)
            except Exception:
                pass  # 相机渲染失败不影响仿真

            # 更新 3D 视图
            self._update_sim_view(current_pose)

        elif self.running and self.controller.is_done():
            self.running = False
            self.robot.set_wheel_velocities(0, 0)
            self.status_var.set("All tasks completed!")

        # 30fps更新
        self.root.after(33, self._update)

    def _render_sim_image(self, robot_pose):
        """渲染3D仿真鸟瞰图"""
        canvas_w = self.sim_canvas.winfo_width()
        canvas_h = self.sim_canvas.winfo_height()
        if canvas_w < 10 or canvas_h < 10:
            canvas_w, canvas_h = 700, 550

        cam_height = 4.5
        view_matrix = p.computeViewMatrix(
            cameraEyePosition=[0, 0, cam_height],
            cameraTargetPosition=[0, 0, 0],
            cameraUpVector=[-1, 0, 0]
        )

        aspect = canvas_w / canvas_h
        projection_matrix = p.computeProjectionMatrixFOV(
            fov=50, aspect=aspect, nearVal=0.1, farVal=20.0
        )

        _, _, rgba, _, _ = p.getCameraImage(
            canvas_w, canvas_h,
            viewMatrix=view_matrix,
            projectionMatrix=projection_matrix,
            renderer=p.ER_BULLET_HARDWARE_OPENGL
        )

        rgb = np.array(rgba, dtype=np.uint8).reshape(canvas_h, canvas_w, 4)[:, :, :3]
        return rgb

    def _update_sim_view(self, robot_pose):
        rgb = self._render_sim_image(robot_pose)
        img = Image.fromarray(rgb)
        imgtk = ImageTk.PhotoImage(image=img)
        self.sim_canvas.imgtk = imgtk
        self.sim_canvas.delete("all")
        self.sim_canvas.create_image(0, 0, anchor=tk.NW, image=imgtk)

    def _update_camera(self, rgb_image):
        bgr = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
        bgr = cv2.resize(bgr, (360, 270))
        img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        imgtk = ImageTk.PhotoImage(image=img)
        self.cam_label.imgtk = imgtk
        self.cam_label.configure(image=imgtk)

    def _update_slam(self, slam_image):
        rgb = cv2.cvtColor(slam_image, cv2.COLOR_RGB2BGR)
        rgb = cv2.resize(rgb, (360, 270))
        img = Image.fromarray(cv2.cvtColor(rgb, cv2.BGR2RGB))
        imgtk = ImageTk.PhotoImage(image=img)
        self.slam_label.imgtk = imgtk
        self.slam_label.configure(image=imgtk)


if __name__ == "__main__":
    root = tk.Tk()
    app = NavigationGUI(root)
    root.mainloop()
    p.disconnect()
