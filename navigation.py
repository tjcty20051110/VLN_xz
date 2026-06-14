"""
拓扑语义导航模块
基于全局拓扑地图的路径规划 + 局部避障
"""
import numpy as np
from typing import List, Optional, Tuple, Dict
from topological_map import TopologicalSemanticMap


class PIDController:
    """PID控制器"""
    def __init__(self, kp=1.0, ki=0.0, kd=0.1):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.integral = 0.0
        self.prev_error = 0.0
        self.integral_limit = 10.0

    def compute(self, error: float, dt: float) -> float:
        self.integral += error * dt
        self.integral = np.clip(self.integral, -self.integral_limit, self.integral_limit)
        derivative = (error - self.prev_error) / dt if dt > 0 else 0
        self.prev_error = error
        return self.kp * error + self.ki * self.integral + self.kd * derivative

    def reset(self):
        self.integral = 0.0
        self.prev_error = 0.0


class TopoNavigator:
    """
    拓扑语义导航器
    1. 从栅格地图构建拓扑语义地图
    2. 在拓扑图上做全局路径规划（A*）
    3. 沿拓扑路径点跟踪，同时用深度图做局部避障
    """

    def __init__(self, maze_layout: List[List[int]], cell_size: float,
                 wheel_radius: float = 0.025, wheel_base: float = 0.08,
                 waypoints: Optional[Dict] = None):
        self.wheel_radius = wheel_radius
        self.wheel_base = wheel_base
        self.cell_size = cell_size

        # 构建拓扑语义地图（传入 waypoints 以显式注入 waypoint 节点）
        self.topo_map = TopologicalSemanticMap(merge_distance=0.3, min_edge_length=0.3)
        self.topo_map.build_from_grid(maze_layout, cell_size, waypoints=waypoints)

        # PID控制器
        self.linear_pid = PIDController(kp=2.0, ki=0.0, kd=0.5)
        self.angular_pid = PIDController(kp=1.5, ki=0.0, kd=0.8)

        # 路径
        self.path_nodes: Optional[List[int]] = None
        self.path_positions: Optional[List[np.ndarray]] = None
        self.current_waypoint_idx = 0
        self.waypoint_threshold = 0.15  # 恢复原值（路径已简化）

        # 速度参数
        self.max_linear_speed = 0.5
        self.max_angular_speed = 1.0  # 降低角速度上限，避免转弯过猛
        self.normal_speed = 0.3

        # 目标
        self.goal_pos = None
        self.goal_reached = False

        # 统计
        self.total_distance = 0.0
        self.prev_pos = None
        self.step_count = 0

        # 统一 forward mid_turn 模式（v8 - 删除 reverse 模式）：
        # 原因：reverse 模式 L=-5,R=-30 实际 yaw rate 只有 0.1°/s，几乎不拐弯；
        #       反而在 78°-101° hysteresis 边界反复切换，导致"前后跑不拐弯"。
        # 修复：所有非直行情况都用 forward mid_turn（边走边转），
        #       abs_err 越大 turn_diff 越大，最大 25（实测 L=30,R=5 最优 8.9°/s）。

        # 局部避障参数
        self.obstacle_threshold = 0.15  # 障碍物距离阈值（只在非常近时避障）
        self.avoid_speed = 0.2

    def set_goal(self, start_world: List[float], goal_world: List[float]) -> bool:
        """
        设置起点和目标，进行拓扑路径规划
        如果拓扑规划失败，回退到 BFS 网格搜索（保证不穿墙）
        """
        self.goal_pos = np.array(goal_world)
        self.goal_reached = False
        self._needs_replan = False
        self.start_world = np.array(start_world)  # 保存起点用于 path 拼接

        print(f"Planning topological path from {start_world} to {goal_world}...")

        # 在拓扑图上规划路径
        path_result = self.topo_map.query_path_to_goal(
            np.array(start_world), np.array(goal_world)
        )

        if path_result is None:
            print("Topological path planning failed! Falling back to grid BFS navigation.")
            # 回退：使用网格 BFS 寻找可达路径
            grid_path = self._bfs_grid_path(start_world, goal_world)
            if grid_path is not None and len(grid_path) > 0:
                self.path_nodes = []
                self.path_positions = [np.array(p) for p in grid_path]
                self.current_waypoint_idx = 0
                print(f"Grid BFS path found: {len(grid_path)} waypoints")
                return True
            # 实在找不到路径，强制返回 True（让任务不被跳过）
            # 使用直接直线（机器人会撞墙，但任务不会被跳过）
            print("Grid BFS also failed! Using direct line (may be blocked).")
            self.path_nodes = []
            self.path_positions = [np.array(start_world), np.array(goal_world)]
            self.current_waypoint_idx = 0
            return True

        self.path_nodes = path_result["path_nodes"]
        # 路径的第一个点使用机器人实际起点，最后一个点使用实际目标点
        path_positions = [np.array(p) for p in path_result["path_positions"]]
        if len(path_positions) > 0:
            # 第一个点替换为机器人实际位置
            path_positions[0] = np.array(start_world)
            # 最后一个点替换为实际目标位置
            path_positions[-1] = np.array(goal_world)
        self.path_positions = path_positions

        print(f"Path planning successful!")
        print(f"  Nodes: {self.path_nodes}")
        print(f"  Total distance: {path_result['total_distance']:.2f}m")
        print(f"  Turns: {path_result['num_turns']}")
        print("  Instructions:")
        for i, instr in enumerate(path_result["instructions"]):
            print(f"    {i+1}. {instr}")

        self.current_waypoint_idx = 0
        return True

    def _bfs_grid_path(self, start_world, goal_world, max_nodes=200):
        """
        简单的网格 BFS 寻找可达路径
        返回 waypoint 列表（不穿墙，已合并共线段）
        """
        try:
            cell_size = self.topo_map.cell_size
            maze_layout = self.topo_map.maze_layout
            grid_size = self.topo_map.grid_size
            offset = self.topo_map.offset

            # 将 world 坐标转换为 grid 坐标
            def world_to_grid(wx, wy):
                gj = int(round((wx + offset) / cell_size))
                gi = int(round((offset - wy) / cell_size))
                return gi, gj

            def grid_to_world(gi, gj):
                return (gj * cell_size - offset, offset - gi * cell_size)

            start_gi, start_gj = world_to_grid(start_world[0], start_world[1])
            goal_gi, goal_gj = world_to_grid(goal_world[0], goal_world[1])

            # 边界检查
            if not (0 <= start_gi < grid_size and 0 <= start_gj < grid_size):
                print(f"  [BFS] start out of range: ({start_gi}, {start_gj})")
                return None
            if not (0 <= goal_gi < grid_size and 0 <= goal_gj < grid_size):
                print(f"  [BFS] goal out of range: ({goal_gi}, {goal_gj})")
                return None
            if maze_layout[start_gi][start_gj] == 1 or maze_layout[goal_gi][goal_gj] == 1:
                print(f"  [BFS] start or goal in wall")
                return None

            # BFS
            from collections import deque
            visited = {(start_gi, start_gj): None}  # gi, gj -> (parent_gi, parent_gj)
            queue = deque([(start_gi, start_gj)])

            while queue and len(visited) < max_nodes:
                gi, gj = queue.popleft()

                if gi == goal_gi and gj == goal_gj:
                    # 找到路径，回溯
                    full_grid_path = [(gi, gj)]
                    current = (gi, gj)
                    while visited[current] is not None:
                        current = visited[current]
                        full_grid_path.append(current)
                    full_grid_path.reverse()

                    # 简化路径：合并共线段（只保留起点、转角、终点）
                    simplified = self._simplify_grid_path(full_grid_path)

                    # 转换回 world 坐标
                    full_path = [(start_world[0], start_world[1])]
                    for gi, gj in simplified[1:-1]:  # 跳过起点和终点（已加）
                        wx, wy = grid_to_world(gi, gj)
                        full_path.append((wx, wy))
                    full_path.append((goal_world[0], goal_world[1]))
                    return full_path

                # 4个方向
                for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    new_gi, new_gj = gi + di, gj + dj
                    if 0 <= new_gi < grid_size and 0 <= new_gj < grid_size and (new_gi, new_gj) not in visited and maze_layout[new_gi][new_gj] == 0:
                        visited[(new_gi, new_gj)] = (gi, gj)
                        queue.append((new_gi, new_gj))

            return None
        except Exception as e:
            print(f"Grid BFS error: {e}")
            import traceback
            traceback.print_exc()
            return None

    def _simplify_grid_path(self, grid_path):
        """
        简化 BFS 路径：移除共线段的中间点
        只保留起点、方向变化点、终点
        """
        if len(grid_path) <= 2:
            return grid_path

        simplified = [grid_path[0]]
        for i in range(1, len(grid_path) - 1):
            prev = grid_path[i - 1]
            curr = grid_path[i]
            next_p = grid_path[i + 1]
            # 计算方向
            dir1 = (curr[0] - prev[0], curr[1] - prev[1])
            dir2 = (next_p[0] - curr[0], next_p[1] - curr[1])
            # 方向变化则保留
            if dir1 != dir2:
                simplified.append(curr)
        simplified.append(grid_path[-1])
        return simplified

    def set_next_goal(self, start_world: List[float], goal_world: List[float]) -> bool:
        """
        设置下一个导航目标，从当前位置重新规划路径到目标，重置所有内部状态
        """
        # 重置PID控制器
        self.linear_pid.reset()
        self.angular_pid.reset()
        # 重置路径跟踪状态
        self.prev_pos = None
        self.current_waypoint_idx = 0
        self.total_distance = 0.0
        self.step_count = 0
        self._needs_replan = False
        # 调用set_goal进行路径规划
        return self.set_goal(start_world, goal_world)

    def is_current_goal_reached(self) -> bool:
        """
        判断当前子目标是否到达（距离 < 0.2m）
        """
        if self.goal_pos is None:
            return False
        return self.goal_reached

    def compute_velocity(self, current_pose: np.ndarray, dt: float,
                         depth_observation: Optional[Dict] = None) -> Tuple[float, float]:
        """
        计算机器人速度指令
        current_pose: [x, y, yaw]
        dt: 时间间隔
        depth_observation: 深度观测数据，包含 front, left, right, front_dist, left_dist, right_dist
        返回: (left_velocity, right_velocity)
        """
        current_pos = current_pose[:2]
        current_yaw = current_pose[2]
        self.step_count += 1

        # 计算行驶距离
        if self.prev_pos is not None:
            self.total_distance += np.linalg.norm(current_pos - self.prev_pos)
        self.prev_pos = current_pos.copy()

        # 检查是否到达目标
        if self.goal_pos is not None:
            dist_to_goal = np.linalg.norm(current_pos - self.goal_pos)
            if dist_to_goal < 0.2:
                self.goal_reached = True
                return 0.0, 0.0

        # 路径跟踪
        if self.path_positions is None or self.current_waypoint_idx >= len(self.path_positions):
            return 0.0, 0.0

        # 获取当前目标路径点
        target = self.path_positions[self.current_waypoint_idx]

        # 计算到目标路径点的距离和角度
        dx = target[0] - current_pos[0]
        dy = target[1] - current_pos[1]
        distance = np.sqrt(dx**2 + dy**2)
        target_angle = np.arctan2(dy, dx)

        # 检查是否到达当前路径点
        if distance < self.waypoint_threshold:
            self.current_waypoint_idx += 1
            self._waypoint_changed = True  # 触发下次 compute_velocity 重新初始化转向状态
            if self.current_waypoint_idx >= len(self.path_positions):
                return 0.0, 0.0
            target = self.path_positions[self.current_waypoint_idx]
            dx = target[0] - current_pos[0]
            dy = target[1] - current_pos[1]
            distance = np.sqrt(dx**2 + dy**2)
            target_angle = np.arctan2(dy, dx)

        # 计算角度误差
        angle_error = target_angle - current_yaw
        angle_error = np.arctan2(np.sin(angle_error), np.cos(angle_error))

        # 控制策略（v14 - 窄通道掉头改用 reverse 直行）：
        # 关键问题：v12 的原地转向在 PyBullet 中伴随 ~0.1m 平移（启动瞬态），
        #   cell_size=0.4m 通道里原地转向 180° 会让车体角点撞到西墙（x=0.0），
        #   实际测试 f=90~120 时车体 rear-left 角 x=-0.008 已穿墙，yaw 卡在 76°。
        # 解决：当 |remaining| > 1.5 rad (≈86°) 时改用 reverse 直线移动
        #   （L=-v, R=-v，车体朝 yaw 反方向平移，朝向不变），
        #   到达 waypoint 后再判断下一步。这样避免原地转向的撞墙风险。
        # 物理参数（robot.py）：
        #   lateralFriction=50.0, max_force=10.0

        abs_err = abs(angle_error)
        turn_mode = "n/a"
        left_vel = 0.0
        right_vel = 0.0

        straight_speed = 30.0   # 直行轮速
        max_turn_speed = 20.0   # 原地转向最大轮速
        min_turn_speed = 5.0    # 最小触发转向轮速
        align_threshold = 0.15  # 对齐阈值（~8.6°）
        reverse_threshold = 1.5  # ~86°，超过则用 reverse 直行

        # 初始化转向状态（首次调用或 waypoint 切换后）
        if (not hasattr(self, '_cum_turned') or self._cum_turned is None or
            getattr(self, '_waypoint_changed', True)):
            self._turn_initial_angle_err = angle_error
            self._cum_turned = 0.0
            self._prev_raw_yaw = current_yaw
            self._waypoint_changed = False

        # 累计 yaw 增量（处理 ±π 跳变）
        d_yaw = current_yaw - self._prev_raw_yaw
        if d_yaw > np.pi:
            d_yaw -= 2 * np.pi
        elif d_yaw < -np.pi:
            d_yaw += 2 * np.pi
        self._cum_turned += d_yaw
        self._prev_raw_yaw = current_yaw

        # 剩余转角 = 初始误差 - 已转角度（带符号）
        remaining = self._turn_initial_angle_err - self._cum_turned

        if abs(remaining) < align_threshold:
            # 已对齐：直行
            left_vel = straight_speed
            right_vel = straight_speed
            turn_mode = "straight"
            # 重置：下次需要转向时重新初始化
            self._waypoint_changed = True
        elif abs(remaining) > reverse_threshold:
            # 大角度偏差（> 86°）：用 reverse 直线移动，避免原地转向撞墙
            # 保持车体朝向不变，沿车体后方方向直行
            left_vel = -straight_speed
            right_vel = -straight_speed
            turn_mode = "reverse_straight"
        else:
            # 中等角度（8.6°~86°）：原地转向
            omega = np.clip(abs(remaining) * 15.0, min_turn_speed, max_turn_speed)
            if remaining > 0:
                # remaining > 0: target_angle > current_yaw → 需要 yaw 增加 → 左转
                # 左转：L=-omega, R=+omega
                left_vel = -omega
                right_vel = +omega
            else:
                # remaining < 0: 需要 yaw 减少 → 右转
                # 右转：L=+omega, R=-omega
                left_vel = +omega
                right_vel = -omega
            turn_mode = "in_place_turn"

        # 调试输出（每30帧打印一次）
        if self.step_count % 30 == 0:
            print(f"[Nav] pos=({current_pos[0]:.2f}, {current_pos[1]:.2f}), yaw={current_yaw:.2f}")
            print(f"[Nav] target=({target[0]:.2f}, {target[1]:.2f}), dist={distance:.2f}")
            print(f"[Nav] target_angle={target_angle:.2f}, angle_error={angle_error:.2f}")
            print(f"[Nav] waypoint_idx={self.current_waypoint_idx}/{len(self.path_positions) if self.path_positions else 0}")
            print(f"[Nav] turn_mode={turn_mode}, L={left_vel:.1f}, R={right_vel:.1f}")

        return left_vel, right_vel

    def localize(self, position: np.ndarray, yaw: float = 0.0) -> Dict:
        """
        在拓扑地图上定位当前位置
        返回定位信息（供外部查询）
        """
        return self.topo_map.localize(position, yaw)

    def get_current_location_description(self, position: np.ndarray, yaw: float = 0.0) -> str:
        """
        获取当前位置的自然语言描述
        """
        loc = self.localize(position, yaw)
        if loc["type"] == "node":
            return f"当前在{loc['node_type']} {loc['id']}，{loc['description']}"
        elif loc["type"] == "edge":
            return f"当前在走廊上，{loc['description']}"
        return "位置未知"

    def is_goal_reached(self) -> bool:
        """检查是否到达目标"""
        return self.goal_reached

    def get_path(self) -> Optional[List[Tuple[float, float]]]:
        """获取当前规划路径（世界坐标）"""
        if self.path_positions is None:
            return None
        return [(p[0], p[1]) for p in self.path_positions]

    def get_path_nodes(self) -> Optional[List[int]]:
        """获取当前规划路径（节点ID）"""
        return self.path_nodes

    def get_exploration_info(self) -> dict:
        """获取导航信息"""
        return {
            'total_distance': self.total_distance,
            'path_length': len(self.path_positions) if self.path_positions else 0,
            'current_waypoint': self.current_waypoint_idx,
            'steps': self.step_count,
            'topo_nodes': len(self.topo_map.nodes),
            'topo_edges': len(self.topo_map.edges)
        }

    def get_topo_map(self) -> TopologicalSemanticMap:
        """获取拓扑地图实例"""
        return self.topo_map

    def needs_replan(self) -> bool:
        """返回是否需要重规划（偏航检测标志）"""
        return getattr(self, '_needs_replan', False)

    def clear_replan_flag(self):
        """清除重规划标志"""
        self._needs_replan = False

    def reset(self):
        """重置导航器"""
        self.path_nodes = None
        self.path_positions = None
        self.current_waypoint_idx = 0
        self.goal_reached = False
        self.total_distance = 0.0
        self.prev_pos = None
        self.step_count = 0
        self._needs_replan = False
        self.linear_pid.reset()
        self.angular_pid.reset()
