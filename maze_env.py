"""
迷宫仿真环境
使用PyBullet加载URDF迷宫场地
"""
import pybullet as p
import pybullet_data
import numpy as np
import json
import os

class MazeEnvironment:
    """
    迷宫环境
    使用URDF文件加载迷宫
    """
    def __init__(self, maze_size=4.0, wall_height=0.3, wall_thickness=0.05):
        self.maze_size = maze_size
        self.wall_height = wall_height
        self.wall_thickness = wall_thickness
        
        # URDF 和 JSON 文件路径
        script_dir = os.path.dirname(os.path.abspath(__file__))
        self.urdf_path = os.path.join(script_dir, "urdf", "maze.urdf")
        self.layout_path = os.path.join(script_dir, "urdf", "maze_layout.json")
        self.waypoints_path = os.path.join(script_dir, "urdf", "waypoints.json")
        
        # 加载迷宫布局
        with open(self.layout_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        self.maze_layout = data['layout']
        self.grid_size = data['grid_size']
        self.cell_size = data['cell_size']
        self.start_grid = data['start']
        self.goal_grid = data['goal']
        
        # 加载导航点配置（优先从 maze_layout.json，回退到 waypoints.json）
        self.waypoints = {}
        offset = (self.grid_size * self.cell_size) / 2 - self.cell_size / 2
        
        wp_data = None
        if 'waypoints' in data:
            wp_data = data['waypoints']
        elif os.path.exists(self.waypoints_path):
            with open(self.waypoints_path, 'r', encoding='utf-8') as f:
                wp_file = json.load(f)
                wp_data = wp_file.get('waypoints', {})
        
        if wp_data:
            color_map = {
                'green': [0, 1, 0], 'red': [1, 0, 0],
                'blue': [0, 0, 1], 'orange': [1, 0.5, 0], 'purple': [0.5, 0, 1]
            }
            for color, wp in wp_data.items():
                gi, gj = wp['grid_pos']
                wx = gj * self.cell_size - offset
                wy = offset - gi * self.cell_size
                self.waypoints[color] = {
                    'name': wp.get('name', color),
                    'grid_pos': (gi, gj),
                    'world_pos': [wx, wy],
                    'color': wp.get('color', color_map.get(color, [1, 1, 1]))
                }
        
        # 创建环境
        self._create_environment()
        
    def _create_environment(self):
        """创建仿真环境"""
        # 设置重力
        p.setGravity(0, 0, -9.81)
        
        # 加载迷宫URDF
        self.maze_id = p.loadURDF(self.urdf_path, useFixedBase=True)
        
        # 计算起点和终点位置
        offset = (self.grid_size * self.cell_size) / 2 - self.cell_size / 2
        
        start_x = self.start_grid[1] * self.cell_size - offset
        start_y = offset - self.start_grid[0] * self.cell_size
        self.start_pos = [start_x, start_y, 0.01]
        
        goal_x = self.goal_grid[1] * self.cell_size - offset
        goal_y = offset - self.goal_grid[0] * self.cell_size
        self.goal_pos = [goal_x, goal_y, 0.01]
        
    def get_start_position(self):
        """获取起点位置"""
        return self.start_pos[:2] + [0.05]  # 稍微抬高
        
    def get_goal_position(self):
        """获取终点位置"""
        return self.goal_pos[:2]
    
    def get_waypoint_position(self, color):
        """
        获取指定颜色导航点的世界坐标
        color: 'green', 'red', 'blue', 'orange', 'purple'
        返回: [x, y] 或 None
        """
        if color in self.waypoints:
            return self.waypoints[color]['world_pos']
        return None
    
    def get_all_waypoints(self):
        """获取所有导航点信息"""
        return self.waypoints
        
    def is_collision(self, position, radius=0.06):
        """
        检查位置是否与墙体碰撞
        position: [x, y]
        radius: 碰撞半径
        """
        # 转换为网格坐标
        offset = (self.grid_size * self.cell_size) / 2 - self.cell_size / 2
        grid_j = int((position[0] + offset) / self.cell_size)
        grid_i = int((offset - position[1]) / self.cell_size)

        # 检查周围格子
        for di in range(-1, 2):
            for dj in range(-1, 2):
                ni = grid_i + di
                nj = grid_j + dj
                if 0 <= ni < self.grid_size and 0 <= nj < self.grid_size:
                    if self.maze_layout[ni][nj] == 1:
                        # 计算到墙体的距离（使用圆形-矩形碰撞检测）
                        wall_x = nj * self.cell_size - offset
                        wall_y = offset - ni * self.cell_size
                        wall_half = self.cell_size / 2

                        # 找到矩形上离圆心最近的点
                        closest_x = max(wall_x - wall_half, min(position[0], wall_x + wall_half))
                        closest_y = max(wall_y - wall_half, min(position[1], wall_y + wall_half))

                        # 计算圆心到最近点的距离
                        dx = position[0] - closest_x
                        dy = position[1] - closest_y
                        dist_sq = dx * dx + dy * dy

                        if dist_sq < radius * radius:
                            return True
        return False

    def is_narrow_corridor(self, position, direction, corridor_threshold=0.4, lookahead=1.5):
        """
        检测在指定方向上是否为"窄通道"（前/后/左/右 4 个方向之一）。
        用于决定是否使用"后退绕行"策略（fix-chassis-flip-on-stop）。

        判定逻辑：在 direction 方向 ±30° 内，lookahead 距离内的墙距 < corridor_threshold，
        且左右两侧（垂直于 direction）墙体都 < corridor_threshold 时，
        认为是窄通道（机器人无法完成调头，必须用后退绕行）。

        direction: 角度（弧度），0 表示 +x 方向
        corridor_threshold: 通道宽度阈值（米），小于此值认为是窄通道
        lookahead: 探测距离（米）

        返回: True (窄通道) / False (宽通道)
        """
        import math
        # 在 direction 方向 + 两侧 90° 各采样几个点
        for sign in [+1, -1]:
            for dist in [0.3, 0.6, lookahead]:
                px = position[0] + sign * dist * math.sin(direction)
                py = position[1] + sign * dist * math.cos(direction)
                # 检查这点是否是墙
                offset = (self.grid_size * self.cell_size) / 2 - self.cell_size / 2
                grid_j = int((px + offset) / self.cell_size)
                grid_i = int((offset - py) / self.cell_size)
                if 0 <= grid_i < self.grid_size and 0 <= grid_j < self.grid_size:
                    if self.maze_layout[grid_i][grid_j] == 1:
                        # 找到了墙：说明这个 sign 方向近距离内就有墙
                        return True
        return False
        
    def is_at_goal(self, position, threshold=0.2):
        """检查是否到达终点"""
        dist = np.sqrt((position[0] - self.goal_pos[0])**2 + 
                       (position[1] - self.goal_pos[1])**2)
        return dist < threshold
        
    def get_maze_layout(self):
        """获取迷宫布局"""
        return self.maze_layout
        
    def get_cell_size(self):
        """获取格子大小"""
        return self.cell_size
