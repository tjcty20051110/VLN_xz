"""
任务执行器 - 按 LLM 规划的任务序列依次执行
"""
import time
import numpy as np


class TaskExecutor:
    def __init__(self, navigator, robot, env):
        """
        navigator: TopoNavigator 实例（来自 navigation.py）
        robot: DesktopRobot 实例（来自 robot.py）
        env: MazeEnvironment 实例（来自 maze_env.py）
        """
        self.navigator = navigator
        self.robot = robot
        self.env = env

        self.tasks = []
        self.current_index = 0

        # move 任务状态
        self._path_planned = False

        # wait 任务状态
        self._wait_start_time = None

        # rotate 任务状态
        self._rotate_start_yaw = None
        self._rotate_prev_yaw = None
        self._rotate_total = 0.0
        self._angular_vel = 6.0  # rad/s（3倍提升：2.0 → 6.0）

        # 碰撞恢复状态
        self._collision_recovery = False
        self._recovery_replan_needed = False

        # 帧计数器（用于 wait 任务的双重检查）
        self._frame_count = 0
        self._wait_start_frame = 0

        # 任务启动帧（用于启动延迟保护，避免"第一帧误判"）
        self._task_start_frame = None
        # 启动保护帧数：任务开始后的前 N 帧内不进行 dist_to_goal 提前结束判断
        self._startup_grace_frames = 5

    def set_tasks(self, tasks: list):
        """设置任务列表，初始化当前任务索引为 0"""
        self.tasks = tasks
        self.current_index = 0
        self._path_planned = False
        self._wait_start_time = None
        self._rotate_start_yaw = None
        self._rotate_prev_yaw = None
        self._rotate_total = 0.0
        self._task_start_frame = None

    def update(self, current_pose, dt, depth_observation=None, collision_detected=False) -> tuple:
        """
        每帧调用，返回 (left_vel, right_vel) 轮速
        current_pose: [x, y, yaw]
        """
        self._frame_count += 1

        if self.is_all_done():
            return 0.0, 0.0

        # 碰撞恢复处理
        if collision_detected:
            self._collision_recovery = True
            self._recovery_replan_needed = True
            return 0.0, 0.0  # 由上层（nav_gui）控制后退

        # 恢复完成后需要重规划
        if self._recovery_replan_needed and not self._collision_recovery:
            self._recovery_replan_needed = False
            # 重新规划当前任务的路径
            task = self.tasks[self.current_index]
            if task["type"] == "move":
                target_color = task.get("target", "")
                target_pos = self.env.get_waypoint_position(target_color)
                if target_pos is not None:
                    print(f"[TaskExecutor] Replanning path to {target_color} after recovery")
                    self.navigator.set_next_goal(current_pose[:2], target_pos)
                    self._path_planned = True
                    self._task_start_frame = self._frame_count  # 重新启动保护

        task = self.tasks[self.current_index]
        task_type = task["type"]

        # 调试输出：每 30 帧打印一次任务状态
        if self._frame_count % 30 == 0:
            task_color = task.get("target", "") if task_type == "move" else ""
            print(f"[TaskExecutor] frame={self._frame_count} task={self.current_index}/{len(self.tasks)} type={task_type}"
                  + (f" target={task_color}" if task_type == "move" else ""))

        if task_type == "move":
            return self._update_move(current_pose, dt, depth_observation, task)
        elif task_type == "wait":
            return self._update_wait(task)
        elif task_type == "rotate":
            return self._update_rotate(current_pose, dt, task)
        else:
            print(f"[TaskExecutor] 未知任务类型: {task_type}，跳过")
            self._advance_task()
            return 0.0, 0.0

    def _update_move(self, current_pose, dt, depth_observation, task):
        """执行 move 任务"""
        target_color = task.get("target", "")
        target_pos = self.env.get_waypoint_position(target_color)

        if target_pos is None:
            print(f"[TaskExecutor] 找不到导航点: {target_color}，跳过任务")
            self._advance_task()
            return 0.0, 0.0

        # 首次进入时规划路径
        if not self._path_planned:
            # 强制重置 navigator 的 goal_reached 状态（确保不会被旧状态污染）
            self.navigator.goal_reached = False
            self.navigator.goal_pos = np.array(target_pos)
            self.navigator.prev_pos = None
            self.navigator.current_waypoint_idx = 0

            success = self.navigator.set_next_goal(current_pose[:2], target_pos)
            if not success:
                print(f"[TaskExecutor] 路径规划失败: 到 {target_color}，跳过任务")
                self._advance_task()
                return 0.0, 0.0
            self._path_planned = True
            self._task_start_frame = self._frame_count
            # 关键修复：新任务刚开始时不要立即检查 goal_reached，
            # 等下一帧 compute_velocity 重新评估距离
            print(f"[TaskExecutor] set_next_goal(target=({target_pos[0]:.2f}, {target_pos[1]:.2f}), color={target_color}) frame={self._frame_count}")
            return 0.0, 0.0

        # 计算任务已运行的帧数（启动延迟保护）
        frames_in_task = self._frame_count - (self._task_start_frame or self._frame_count)
        in_grace_period = frames_in_task < self._startup_grace_frames

        # 紫点任务启动保护特殊日志
        if target_color == "purple" and in_grace_period:
            print(f"[TaskExecutor] 紫点任务启动保护中，frame={frames_in_task}/{self._startup_grace_frames}")

        # 检查目标距离（在 compute_velocity 之前），避免在 set_next_goal 后
        # 立即被旧 goal_reached 状态误判
        # 启动保护期内不进行此检查，避免第一帧/第二帧误判
        dist_to_goal = np.linalg.norm(np.array(current_pose[:2]) - np.array(target_pos))
        if not in_grace_period and dist_to_goal < 0.2:
            # 真正到达目标（实际距离 < 阈值），且不在启动保护期
            self.navigator.goal_reached = True
            if self.navigator.is_current_goal_reached():
                print(f"[TaskExecutor] 到达目标: {target_color} (距离 {dist_to_goal:.2f}m, 帧 {frames_in_task})")
                self._advance_task()
            return 0.0, 0.0

        left_vel, right_vel = self.navigator.compute_velocity(
            current_pose, dt, depth_observation
        )

        # 再次检查 navigator 状态
        if self.navigator.is_current_goal_reached():
            print(f"[TaskExecutor] 到达目标: {target_color} (compute_velocity内检测, 帧 {frames_in_task})")
            self._advance_task()

        return left_vel, right_vel

    def _update_wait(self, task):
        """执行 wait 任务"""
        if self._wait_start_time is None:
            self._wait_start_time = time.time()
            self._wait_start_frame = self._frame_count
            print(f"[TaskExecutor] Wait started: {task.get('duration', 1.0)}s")

        duration = task.get("duration", 1.0)

        # 同时使用 wall clock 和 frame count 检查，任一条件满足就完成
        elapsed_time = time.time() - self._wait_start_time
        elapsed_frames = self._frame_count - self._wait_start_frame

        if elapsed_time >= duration:
            print(f"[TaskExecutor] 等待完成: {duration}s (wall clock {elapsed_time:.2f}s)")
            self._advance_task()
        elif elapsed_frames >= duration * 60:
            # 后备方案：如果 wall clock 异常，使用 frame count
            print(f"[TaskExecutor] 等待完成: {duration}s (frame count {elapsed_frames})")
            self._advance_task()

        return 0.0, 0.0

    def _update_rotate(self, current_pose, dt, task):
        """
        执行 rotate 任务
        修复（fix-chassis-flip-on-stop）：不再使用原地反向旋转（会翻车），
        改为绕小圆弧的"边走边转"策略：外侧轮前进、内侧轮减速。
        """
        current_yaw = current_pose[2]

        if self._rotate_start_yaw is None:
            self._rotate_start_yaw = current_yaw
            self._rotate_prev_yaw = current_yaw
            self._rotate_total = 0.0

        # 计算本帧 yaw 变化量，处理角度回绕
        delta_yaw = current_yaw - self._rotate_prev_yaw
        if delta_yaw > np.pi:
            delta_yaw -= 2 * np.pi
        elif delta_yaw < -np.pi:
            delta_yaw += 2 * np.pi
        self._rotate_total += delta_yaw
        self._rotate_prev_yaw = current_yaw

        turns = task.get("turns", 1)
        target_angle = turns * 2 * np.pi

        if abs(self._rotate_total) >= target_angle:
            print(f"[TaskExecutor] 旋转完成: {turns} 圈")
            self._advance_task()
            return 0.0, 0.0

        # 边走边转策略：外侧轮 15, 内侧轮 10 (差速 5 rad/s, ω ≈ 1.14 rad/s)
        # 2 圈约需 11 秒 (稳定不翻车)
        # 旋转方向：从 self._rotate_total 符号判断累积方向
        if self._rotate_total >= 0:
            # 累积为正（左转/逆时针）
            left_vel = 10.0
            right_vel = 15.0
        else:
            # 累积为负（右转/顺时针）
            left_vel = 15.0
            right_vel = 10.0

        return left_vel, right_vel

    def _advance_task(self):
        """切换到下一个任务，重置任务内部状态"""
        prev_index = self.current_index
        prev_task = self.tasks[prev_index] if prev_index < len(self.tasks) else {}
        prev_color = prev_task.get("target", "") if prev_task.get("type") == "move" else prev_task.get("type", "")

        self.current_index += 1
        self._path_planned = False
        self._wait_start_time = None
        self._rotate_start_yaw = None
        self._rotate_prev_yaw = None
        self._rotate_total = 0.0
        self._collision_recovery = False
        self._recovery_replan_needed = False
        self._task_start_frame = None  # 重置启动保护帧

        # 任务切换调试
        if self.current_index < len(self.tasks):
            next_task = self.tasks[self.current_index]
            next_color = next_task.get("target", "") if next_task.get("type") == "move" else next_task.get("type", "")
            print(f"[TaskExecutor] TASK SWITCH: {prev_index} ({prev_color}) -> {self.current_index} ({next_color})")
        else:
            print(f"[TaskExecutor] TASK SWITCH: {prev_index} ({prev_color}) -> END")

    def is_all_done(self) -> bool:
        """所有任务是否完成"""
        return self.current_index >= len(self.tasks)

    def reset(self):
        """重置执行器状态"""
        self.current_index = 0
        self._path_planned = False
        self._wait_start_time = None
        self._wait_start_frame = 0
        self._rotate_start_yaw = None
        self._rotate_prev_yaw = None
        self._rotate_total = 0.0
        self._collision_recovery = False
        self._recovery_replan_needed = False
        self._frame_count = 0
        self._task_start_frame = None

    def get_current_goal(self):
        """获取当前 move 任务的目标位置，用于可视化"""
        if self.is_all_done():
            return None
        task = self.tasks[self.current_index]
        if task["type"] == "move":
            return self.env.get_waypoint_position(task.get("target", ""))
        return None

    def get_current_task_info(self) -> dict:
        """获取当前任务信息"""
        if self.is_all_done():
            return {
                "index": len(self.tasks),
                "total": len(self.tasks),
                "type": "done",
                "description": "所有任务已完成",
            }

        task = self.tasks[self.current_index]
        task_type = task["type"]
        description = self._describe_task(task)

        return {
            "index": self.current_index,
            "total": len(self.tasks),
            "type": task_type,
            "description": description,
        }

    def get_status_text(self) -> str:
        """获取状态文本，如 'Task 2/6: Moving to blue point...'"""
        if self.is_all_done():
            return "All tasks completed"

        info = self.get_current_task_info()
        idx = info["index"] + 1
        total = info["total"]
        desc = info["description"]
        return f"Task {idx}/{total}: {desc}"

    def _describe_task(self, task) -> str:
        """生成任务描述文本"""
        task_type = task["type"]
        if task_type == "move":
            target = task.get("target", "?")
            return f"Moving to {target} point..."
        elif task_type == "wait":
            duration = task.get("duration", 0)
            return f"Waiting for {duration}s..."
        elif task_type == "rotate":
            turns = task.get("turns", 1)
            return f"Rotating {turns} turn(s)..."
        return f"Unknown task: {task_type}"
