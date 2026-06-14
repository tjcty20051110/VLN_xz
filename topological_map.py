"""
拓扑语义地图 (Topological Semantic Map)
支持两种构建方式:
1. 从全局栅格地图自动提取拓扑结构
2. 在线按需构建

用于LLM导航的轻量级语义表示
"""
import numpy as np
from collections import defaultdict
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional, Set
import json
import heapq


@dataclass
class TopoNode:
    """拓扑节点"""
    id: int
    position: np.ndarray  # [x, y] 世界坐标
    node_type: str  # 'intersection'(交叉口), 'corner'(转角), 'dead_end'(死胡同), 'straight'(直道点)
    neighbors: Dict[int, float] = field(default_factory=dict)  # {node_id: distance}
    # 语义信息（用于LLM）
    description: str = ""  # 如 "T型交叉口，左转到走廊A，右转到走廊B"
    landmarks: List[str] = field(default_factory=list)  # 附近可见的地标
    # 局部几何信息
    local_directions: List[float] = field(default_factory=list)  # 可通行的方向角度
    # 对应的栅格坐标
    grid_pos: Tuple[int, int] = (0, 0)


@dataclass
class TopoEdge:
    """拓扑边（走廊）"""
    id: int
    node_a: int
    node_b: int
    length: float
    path_points: List[np.ndarray] = field(default_factory=list)  # 中间路径点
    # 语义信息
    description: str = ""  # 如 "长3米的直走廊，两侧有墙壁"
    is_traversable: bool = True


class TopologicalSemanticMap:
    """
    拓扑语义地图
    支持从栅格地图自动构建和在线按需构建
    """

    def __init__(self, merge_distance=0.3, min_edge_length=0.3):
        self.nodes: Dict[int, TopoNode] = {}
        self.edges: Dict[int, TopoEdge] = {}
        self.next_node_id = 0
        self.next_edge_id = 0

        # 参数
        self.merge_distance = merge_distance
        self.min_edge_length = min_edge_length

        # 当前跟踪状态
        self.current_node_id: Optional[int] = None
        self.current_edge_id: Optional[int] = None

        # 栅格地图参考（用于定位）
        self.maze_layout: Optional[List[List[int]]] = None
        self.cell_size: float = 0.4
        self.grid_size: int = 0
        self.offset: float = 0.0

    # ========== 从栅格地图自动构建 ==========

    def build_from_grid(self, maze_layout: List[List[int]], cell_size: float,
                        waypoints: Optional[Dict] = None):
        """
        从全局栅格地图自动构建拓扑语义地图
        maze_layout: 二维列表，0=空闲，1=墙
        cell_size: 栅格大小（米）
        waypoints: 可选 waypoint 字典 {color: {grid_pos, world_pos, name, ...}}
                   如果提供，会在拓扑图中显式注入 waypoint 节点
        """
        self.maze_layout = maze_layout
        self.cell_size = cell_size
        self.grid_size = len(maze_layout)
        self.offset = (self.grid_size * cell_size) / 2 - cell_size / 2
        # 保存 waypoint 信息（用于语义描述）
        self.waypoint_info: Dict[Tuple[int, int], Dict] = {}

        # 步骤1: 找到所有关键节点（交叉口、转角、死胡同）
        node_positions = {}  # (grid_i, grid_j) -> node_type

        for i in range(self.grid_size):
            for j in range(self.grid_size):
                if maze_layout[i][j] == 1:
                    continue  # 跳过墙

                # 计算该空闲栅格的邻居数量
                neighbors = self._count_free_neighbors(i, j)

                if neighbors == 1:
                    # 死胡同或起点/终点
                    node_positions[(i, j)] = 'dead_end'
                elif neighbors == 2:
                    # 可能是转角或直道
                    # 检查是否是转角（两个邻居不在一条直线上）
                    if self._is_corner(i, j):
                        node_positions[(i, j)] = 'corner'
                elif neighbors >= 3:
                    # 交叉口
                    node_positions[(i, j)] = 'intersection'

        # 步骤2: 合并相邻的节点（取中心点）
        merged_nodes = self._merge_adjacent_nodes(node_positions)

        # 步骤3: 创建节点
        grid_to_node_id = {}
        for (gi, gj), node_type in merged_nodes.items():
            wx, wy = self.grid_to_world(gi, gj)
            node_id = self._create_node(np.array([wx, wy]), node_type, 0.0)
            self.nodes[node_id].grid_pos = (gi, gj)
            grid_to_node_id[(gi, gj)] = node_id

        # 步骤4: 连接节点（沿走廊找连通性）
        self._connect_nodes(grid_to_node_id)

        # 步骤4.5: 显式注入 waypoint 节点（确保所有 waypoint 都在拓扑图中）
        if waypoints:
            self._inject_waypoint_nodes(waypoints, grid_to_node_id)

        # 步骤5: 生成语义描述
        self._generate_all_descriptions()

        print(f"Topological map built: {len(self.nodes)} nodes, {len(self.edges)} edges")
        if waypoints:
            wp_count = len(waypoints)
            print(f"  - {wp_count} waypoint nodes injected")

    def _count_free_neighbors(self, i: int, j: int) -> int:
        """计算空闲邻居数量"""
        count = 0
        for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            ni, nj = i + di, j + dj
            if 0 <= ni < self.grid_size and 0 <= nj < self.grid_size:
                if self.maze_layout[ni][nj] == 0:
                    count += 1
        return count

    def _is_corner(self, i: int, j: int) -> bool:
        """检查是否是转角（两个邻居呈90度）"""
        free_dirs = []
        for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            ni, nj = i + di, j + dj
            if 0 <= ni < self.grid_size and 0 <= nj < self.grid_size:
                if self.maze_layout[ni][nj] == 0:
                    free_dirs.append((di, dj))

        if len(free_dirs) != 2:
            return False

        # 检查两个方向是否垂直
        d1 = free_dirs[0]
        d2 = free_dirs[1]
        # 点积为0表示垂直
        return d1[0] * d2[0] + d1[1] * d2[1] == 0

    def _merge_adjacent_nodes(self, node_positions: Dict) -> Dict:
        """合并相邻的节点，取中心点"""
        if not node_positions:
            return {}

        # 按连通区域分组
        visited = set()
        groups = []

        for pos in node_positions:
            if pos in visited:
                continue
            # BFS找连通区域
            group = []
            queue = [pos]
            visited.add(pos)
            while queue:
                curr = queue.pop(0)
                group.append(curr)
                # 检查邻居
                for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    ni, nj = curr[0] + di, curr[1] + dj
                    if (ni, nj) in node_positions and (ni, nj) not in visited:
                        visited.add((ni, nj))
                        queue.append((ni, nj))
            groups.append(group)

        # 对每个组取中心点
        merged = {}
        for group in groups:
            # 取组的中心（平均值）
            avg_i = sum(p[0] for p in group) / len(group)
            avg_j = sum(p[1] for p in group) / len(group)
            # 四舍五入到整数栅格
            center_i, center_j = int(round(avg_i)), int(round(avg_j))
            # 确保中心是空闲的
            if self.maze_layout[center_i][center_j] == 1:
                # 找组内最近的空闲栅格
                center_i, center_j = group[0]

            # 确定节点类型（优先级：intersection > corner > dead_end）
            node_type = 'straight'
            types_in_group = [node_positions[p] for p in group]
            if 'intersection' in types_in_group:
                node_type = 'intersection'
            elif 'corner' in types_in_group:
                node_type = 'corner'
            elif 'dead_end' in types_in_group:
                node_type = 'dead_end'

            merged[(center_i, center_j)] = node_type

        return merged

    def _connect_nodes(self, grid_to_node_id: Dict):
        """沿走廊连接节点"""
        visited_edges = set()

        for (gi, gj), node_id in grid_to_node_id.items():
            # 从每个节点出发，沿4个方向找其他节点
            for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                # 沿这个方向走，直到找到另一个节点或撞墙
                ni, nj = gi + di, gj + dj
                path_length = 1

                while 0 <= ni < self.grid_size and 0 <= nj < self.grid_size:
                    if self.maze_layout[ni][nj] == 1:
                        break  # 撞墙

                    if (ni, nj) in grid_to_node_id:
                        # 找到另一个节点
                        other_id = grid_to_node_id[(ni, nj)]
                        if other_id != node_id:
                            # 检查边是否已存在
                            edge_key = tuple(sorted([node_id, other_id]))
                            if edge_key not in visited_edges:
                                visited_edges.add(edge_key)
                                # 计算世界坐标距离
                                wx1, wy1 = self.grid_to_world(gi, gj)
                                wx2, wy2 = self.grid_to_world(ni, nj)
                                dist = np.sqrt((wx2 - wx1)**2 + (wy2 - wy1)**2)
                                self._create_edge(node_id, other_id, [], length=dist)
                        break

                    ni += di
                    nj += dj

    def _inject_waypoint_nodes(self, waypoints: Dict, grid_to_node_id: Dict):
        """
        显式注入 waypoint 节点到拓扑图中
        对每个 waypoint 位置：
        1. 如果该位置已是拓扑节点，关联 waypoint 信息
        2. 如果不是，创建新的 type='waypoint' 节点
        3. 确保 waypoint 节点与最近可达节点有边
        """
        for color, wp in waypoints.items():
            # 支持 (gi, gj) tuple 或 [gi, gj] list
            grid_pos = wp.get('grid_pos')
            if grid_pos is None:
                continue
            gi, gj = int(grid_pos[0]), int(grid_pos[1])

            # 越界检查
            if not (0 <= gi < self.grid_size and 0 <= gj < self.grid_size):
                print(f"  [Waypoint] {color} grid_pos ({gi},{gj}) out of range, skipping")
                continue

            # 墙体检查
            if self.maze_layout[gi][gj] == 1:
                print(f"  [Waypoint] {color} at ({gi},{gj}) is in wall, skipping")
                continue

            # 保存 waypoint 信息（用于语义描述）
            self.waypoint_info[(gi, gj)] = {
                'color': color,
                'name': wp.get('name', color),
                'world_pos': wp.get('world_pos')
            }

            # 检查该位置是否已有节点
            if (gi, gj) in grid_to_node_id:
                # 复用现有节点，附加 waypoint 标签
                existing_id = grid_to_node_id[(gi, gj)]
                existing_node = self.nodes[existing_id]
                if not hasattr(existing_node, 'waypoint_colors'):
                    existing_node.waypoint_colors = []
                existing_node.waypoint_colors.append(color)
                print(f"  [Waypoint] {color} ({wp.get('name', color)}) at ({gi},{gj}) attached to existing node {existing_id} ({existing_node.node_type})")
                continue

            # 创建新的 waypoint 节点
            wx, wy = self.grid_to_world(gi, gj)
            wp_node_id = self._create_node(
                np.array([wx, wy]), 'waypoint', 0.0
            )
            self.nodes[wp_node_id].grid_pos = (gi, gj)
            self.nodes[wp_node_id].waypoint_colors = [color]
            self.nodes[wp_node_id].description = f"Waypoint: {wp.get('name', color)} ({color})"
            grid_to_node_id[(gi, gj)] = wp_node_id
            print(f"  [Waypoint] {color} ({wp.get('name', color)}) at ({gi},{gj}) created as new node {wp_node_id}")

            # 连接到最近的可达节点（用 BFS 在栅格上找最近的现有节点）
            nearest_id = self._find_nearest_reachable_node(gi, gj, grid_to_node_id)
            if nearest_id is not None and nearest_id != wp_node_id:
                nearest_node = self.nodes[nearest_id]
                # 计算世界距离
                dist = np.linalg.norm(
                    self.nodes[wp_node_id].position - nearest_node.position
                )
                if dist >= self.min_edge_length:
                    self._create_edge(wp_node_id, nearest_id, [], length=dist)
                    print(f"    -> connected to nearest node {nearest_id} at distance {dist:.2f}m")

    def _find_nearest_reachable_node(self, gi: int, gj: int,
                                     grid_to_node_id: Dict) -> Optional[int]:
        """
        用 BFS 找到与 (gi, gj) 最近的拓扑节点
        返回节点 ID 或 None
        """
        from collections import deque
        visited = {(gi, gj)}
        queue = deque([(gi, gj, 0)])

        while queue:
            ci, cj, dist = queue.popleft()
            if (ci, cj) in grid_to_node_id and (ci, cj) != (gi, gj):
                return grid_to_node_id[(ci, cj)]
            if dist > 20:  # 防止无限搜索
                continue
            for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                ni, nj = ci + di, cj + dj
                if (0 <= ni < self.grid_size and 0 <= nj < self.grid_size
                        and (ni, nj) not in visited
                        and self.maze_layout[ni][nj] == 0):
                    visited.add((ni, nj))
                    queue.append((ni, nj, dist + 1))
        return None

    def _generate_all_descriptions(self):
        """为所有节点和边生成语义描述"""
        for node in self.nodes.values():
            # 计算可通行方向
            dirs = []
            for neighbor_id in node.neighbors:
                neighbor = self.nodes[neighbor_id]
                dx = neighbor.position[0] - node.position[0]
                dy = neighbor.position[1] - node.position[1]
                angle = np.arctan2(dy, dx)
                dirs.append(angle)
            node.local_directions = dirs
            node.description = self._generate_node_description(node.node_type, dirs)

        for edge in self.edges.values():
            node_a = self.nodes[edge.node_a]
            node_b = self.nodes[edge.node_b]
            edge.description = f"走廊，长度{edge.length:.1f}米，连接{node_a.node_type}和{node_b.node_type}"

    # ========== 坐标转换 ==========

    def grid_to_world(self, grid_i: int, grid_j: int) -> Tuple[float, float]:
        """栅格坐标转世界坐标"""
        wx = grid_j * self.cell_size - self.offset
        wy = self.offset - grid_i * self.cell_size
        return wx, wy

    def world_to_grid(self, wx: float, wy: float) -> Tuple[int, int]:
        """世界坐标转栅格坐标"""
        grid_j = int((wx + self.offset) / self.cell_size)
        grid_i = int((self.offset - wy) / self.cell_size)
        return grid_i, grid_j

    # ========== 定位接口 ==========

    def localize(self, position: np.ndarray, yaw: float = 0.0) -> Dict:
        """
        根据位姿定位到拓扑图中的节点或边
        position: [x, y] 世界坐标
        yaw: 朝向角度
        返回: {type: 'node'/'edge', id, distance, description}
        """
        # 找最近的节点
        min_dist = float('inf')
        nearest_node = None
        for node_id, node in self.nodes.items():
            dist = np.linalg.norm(node.position - position)
            if dist < min_dist:
                min_dist = dist
                nearest_node = node_id

        # 如果离节点很近，认为在节点上
        if min_dist < self.merge_distance:
            node = self.nodes[nearest_node]
            return {
                "type": "node",
                "id": nearest_node,
                "distance": min_dist,
                "node_type": node.node_type,
                "description": node.description,
                "available_directions": [
                    {"angle": d, "description": self._direction_to_text(d)}
                    for d in node.local_directions
                ]
            }

        # 否则找最近的边
        min_edge_dist = float('inf')
        nearest_edge = None
        edge_proj = None

        for edge_id, edge in self.edges.items():
            node_a = self.nodes[edge.node_a]
            node_b = self.nodes[edge.node_b]
            # 计算点到线段的距离
            dist, proj = self._point_to_segment_distance(position, node_a.position, node_b.position)
            if dist < min_edge_dist:
                min_edge_dist = dist
                nearest_edge = edge_id
                edge_proj = proj

        if nearest_edge is not None:
            edge = self.edges[nearest_edge]
            # 计算在边上的进度
            node_a = self.nodes[edge.node_a]
            node_b = self.nodes[edge.node_b]
            total_len = edge.length
            progress_len = np.linalg.norm(edge_proj - node_a.position)
            progress = progress_len / total_len if total_len > 0 else 0

            return {
                "type": "edge",
                "id": nearest_edge,
                "distance": min_edge_dist,
                "progress": progress,
                "from_node": edge.node_a,
                "to_node": edge.node_b,
                "description": f"在走廊上，距离{edge.node_a}约{progress_len:.1f}米，距离{edge.node_b}约{total_len - progress_len:.1f}米"
            }

        return {"type": "unknown", "distance": float('inf')}

    def _point_to_segment_distance(self, p: np.ndarray, a: np.ndarray, b: np.ndarray) -> Tuple[float, np.ndarray]:
        """计算点到线段的距离和投影点"""
        ab = b - a
        ap = p - a
        t = np.dot(ap, ab) / np.dot(ab, ab)
        t = np.clip(t, 0, 1)
        proj = a + t * ab
        dist = np.linalg.norm(p - proj)
        return dist, proj

    # ========== 路径规划 ==========

    def plan_path(self, start_pos: np.ndarray, goal_pos: np.ndarray) -> Optional[List[int]]:
        """
        在拓扑图上规划路径
        返回: 节点ID列表
        """
        # 找到起点和终点最近的节点
        start_local = self.localize(start_pos)
        goal_local = self.localize(goal_pos)

        if start_local["type"] == "unknown" or goal_local["type"] == "unknown":
            return None

        start_node = start_local["id"] if start_local["type"] == "node" else start_local["from_node"]
        goal_node = goal_local["id"] if goal_local["type"] == "node" else goal_local["to_node"]

        # A*搜索
        return self._astar_search(start_node, goal_node)

    def _astar_search(self, start_id: int, goal_id: int) -> Optional[List[int]]:
        """A*图搜索"""
        if start_id == goal_id:
            return [start_id]

        open_set = [(0, start_id)]
        came_from = {}
        g_score = {node_id: float('inf') for node_id in self.nodes}
        g_score[start_id] = 0
        f_score = {node_id: float('inf') for node_id in self.nodes}
        f_score[start_id] = np.linalg.norm(
            self.nodes[start_id].position - self.nodes[goal_id].position
        )

        closed_set = set()

        while open_set:
            _, current = heapq.heappop(open_set)

            if current in closed_set:
                continue
            closed_set.add(current)

            if current == goal_id:
                path = []
                node = goal_id
                while node in came_from:
                    path.append(node)
                    node = came_from[node]
                path.append(start_id)
                path.reverse()
                return path

            for neighbor_id, edge_dist in self.nodes[current].neighbors.items():
                if neighbor_id in closed_set:
                    continue

                tentative_g = g_score[current] + edge_dist
                if tentative_g < g_score[neighbor_id]:
                    came_from[neighbor_id] = current
                    g_score[neighbor_id] = tentative_g
                    h = np.linalg.norm(
                        self.nodes[neighbor_id].position - self.nodes[goal_id].position
                    )
                    f_score[neighbor_id] = tentative_g + h
                    heapq.heappush(open_set, (f_score[neighbor_id], neighbor_id))

        return None

    # ========== On-demand 查询接口（供LLM使用）==========

    def query_current_location(self, position: np.ndarray, yaw: float = 0.0) -> Dict:
        """查询当前位置信息"""
        return self.localize(position, yaw)

    def query_path_to_goal(self, start_pos: np.ndarray, goal_pos: np.ndarray) -> Optional[Dict]:
        """查询到目标的路径"""
        path = self.plan_path(start_pos, goal_pos)
        if path is None:
            return None

        # 路径简化：移除中间共线点
        simplified_path = self._simplify_path(path)

        instructions = self._generate_navigation_instructions(simplified_path)

        return {
            "path_nodes": simplified_path,
            "path_positions": [self.nodes[n].position.tolist() for n in simplified_path],
            "total_distance": sum(
                np.linalg.norm(self.nodes[simplified_path[i]].position - self.nodes[simplified_path[i+1]].position)
                for i in range(len(simplified_path) - 1)
            ),
            "instructions": instructions,
            "num_turns": len([n for n in simplified_path if self.nodes[n].node_type in ['intersection', 'corner']])
        }

    def _simplify_path(self, path: List[int]) -> List[int]:
        """
        简化路径：移除中间共线点
        保留起点、终点和方向变化的拐点
        """
        if len(path) <= 2:
            return path

        simplified = [path[0]]  # 保留起点

        for i in range(1, len(path) - 1):
            prev_node = self.nodes[path[i-1]]
            curr_node = self.nodes[path[i]]
            next_node = self.nodes[path[i+1]]

            # 计算两个向量的方向
            v1 = curr_node.position - prev_node.position
            v2 = next_node.position - curr_node.position

            # 如果 v1 和 v2 平行（共线），则 curr_node 是冗余的
            v1_norm = np.linalg.norm(v1)
            v2_norm = np.linalg.norm(v2)
            if v1_norm > 1e-6 and v2_norm > 1e-6:
                cos_angle = np.dot(v1, v2) / (v1_norm * v2_norm)
                cos_angle = np.clip(cos_angle, -1.0, 1.0)
                angle = np.arccos(cos_angle)
                # 角度差大于 0.3 rad (约17度) 才保留为拐点
                if angle > 0.3:
                    simplified.append(path[i])
            else:
                simplified.append(path[i])

        simplified.append(path[-1])  # 保留终点
        return simplified

    def query_map_summary(self) -> Dict:
        """获取地图摘要"""
        return {
            "num_nodes": len(self.nodes),
            "num_edges": len(self.edges),
            "total_explored_distance": sum(e.length for e in self.edges.values()),
            "node_types": {
                "intersections": len([n for n in self.nodes.values() if n.node_type == 'intersection']),
                "corners": len([n for n in self.nodes.values() if n.node_type == 'corner']),
                "dead_ends": len([n for n in self.nodes.values() if n.node_type == 'dead_end']),
                "straights": len([n for n in self.nodes.values() if n.node_type == 'straight']),
            },
            "nodes": [
                {
                    "id": n.id,
                    "type": n.node_type,
                    "position": n.position.tolist(),
                    "description": n.description,
                    "connections": list(n.neighbors.keys())
                }
                for n in self.nodes.values()
            ]
        }

    # ========== 内部辅助方法 ==========

    def _create_node(self, position: np.ndarray, node_type: str, yaw: float) -> int:
        """创建新节点"""
        node_id = self.next_node_id
        self.next_node_id += 1

        local_dirs = self._compute_passable_directions(node_id, yaw)
        desc = self._generate_node_description(node_type, local_dirs)

        node = TopoNode(
            id=node_id,
            position=position.copy(),
            node_type=node_type,
            description=desc,
            local_directions=local_dirs
        )
        self.nodes[node_id] = node
        return node_id

    def _compute_passable_directions(self, node_id: int, yaw: float) -> List[float]:
        """计算节点的可通行方向"""
        if node_id not in self.nodes:
            return []

        node = self.nodes[node_id]
        directions = []
        for neighbor_id in node.neighbors:
            neighbor = self.nodes[neighbor_id]
            dx = neighbor.position[0] - node.position[0]
            dy = neighbor.position[1] - node.position[1]
            angle = np.arctan2(dy, dx)
            directions.append(angle)

        directions = [(d + np.pi) % (2 * np.pi) - np.pi for d in directions]
        return directions

    def _create_edge(self, node_a: int, node_b: int, path_points: List[np.ndarray], length: float = None):
        """创建边"""
        for edge in self.edges.values():
            if (edge.node_a == node_a and edge.node_b == node_b) or \
               (edge.node_a == node_b and edge.node_b == node_a):
                return

        pos_a = self.nodes[node_a].position
        pos_b = self.nodes[node_b].position
        if length is None:
            length = np.linalg.norm(pos_b - pos_a)

        if length < self.min_edge_length:
            return

        edge_id = self.next_edge_id
        self.next_edge_id += 1

        desc = f"走廊，长度{length:.1f}米，连接{self.nodes[node_a].node_type}和{self.nodes[node_b].node_type}"

        edge = TopoEdge(
            id=edge_id,
            node_a=node_a,
            node_b=node_b,
            length=length,
            path_points=[p.copy() for p in path_points],
            description=desc
        )
        self.edges[edge_id] = edge

        self.nodes[node_a].neighbors[node_b] = length
        self.nodes[node_b].neighbors[node_a] = length

    def _generate_node_description(self, node_type: str, directions: List[float]) -> str:
        """生成节点语义描述"""
        if node_type == 'intersection':
            dir_text = ", ".join([self._direction_to_text(d) for d in directions])
            return f"Intersection, directions: {dir_text}"
        elif node_type == 'corner':
            dir_text = ", ".join([self._direction_to_text(d) for d in directions])
            return f"Corner, directions: {dir_text}"
        elif node_type == 'dead_end':
            return "Dead end, need to turn back"
        elif node_type == 'straight':
            return "Straight passage"
        elif node_type == 'waypoint':
            return "Waypoint landmark"
        return "Unknown"

    def _direction_to_text(self, angle: float) -> str:
        """将角度转换为文本描述"""
        angle = (angle + np.pi) % (2 * np.pi) - np.pi
        if -0.3 <= angle <= 0.3:
            return "front"
        elif 0.3 < angle < 1.0:
            return "front-left"
        elif 1.0 <= angle <= 2.0:
            return "left"
        elif -1.0 < angle < -0.3:
            return "front-right"
        elif -2.0 <= angle <= -1.0:
            return "right"
        elif angle > 2.0 or angle < -2.0:
            return "back"
        return "unknown"

    def _generate_navigation_instructions(self, path: List[int]) -> List[str]:
        """生成自然语言导航指令"""
        instructions = []
        for i in range(len(path) - 1):
            current = self.nodes[path[i]]
            next_node = self.nodes[path[i + 1]]

            direction = next_node.position - current.position
            angle = np.arctan2(direction[1], direction[0])

            if current.node_type == 'intersection':
                instructions.append(
                    f"At intersection {current.id}, go {self._direction_to_text(angle)} "
                    f"to {next_node.node_type} {next_node.id}"
                )
            elif current.node_type == 'corner':
                instructions.append(
                    f"At corner {current.id}, turn {self._direction_to_text(angle)}"
                )
            else:
                instructions.append(
                    f"From {current.node_type} {current.id} "
                    f"go straight to {next_node.node_type} {next_node.id}"
                )

        instructions.append("Arrived near target")
        return instructions

    # ========== 序列化接口 ==========

    def to_json(self) -> str:
        """导出为JSON"""
        data = {
            "nodes": [
                {
                    "id": n.id,
                    "position": n.position.tolist(),
                    "type": n.node_type,
                    "description": n.description,
                    "neighbors": {str(k): v for k, v in n.neighbors.items()},
                    "grid_pos": n.grid_pos
                }
                for n in self.nodes.values()
            ],
            "edges": [
                {
                    "id": e.id,
                    "node_a": e.node_a,
                    "node_b": e.node_b,
                    "length": e.length,
                    "description": e.description
                }
                for e in self.edges.values()
            ]
        }
        return json.dumps(data, indent=2, ensure_ascii=False)

    def to_text_description(self) -> str:
        """生成自然语言描述"""
        lines = ["环境拓扑地图描述：", ""]
        lines.append(f"地图包含 {len(self.nodes)} 个关键位置和 {len(self.edges)} 条走廊。")
        lines.append("")

        for node in self.nodes.values():
            lines.append(f"位置 {node.id} ({node.node_type}):")
            lines.append(f"  - 坐标: ({node.position[0]:.2f}, {node.position[1]:.2f})")
            lines.append(f"  - 栅格: {node.grid_pos}")
            lines.append(f"  - 描述: {node.description}")
            if node.neighbors:
                lines.append(f"  - 连接: {', '.join([str(k) for k in node.neighbors.keys()])}")
            lines.append("")

        for edge in self.edges.values():
            lines.append(
                f"走廊 {edge.id}: 连接位置 {edge.node_a} 和 {edge.node_b}, "
                f"长度 {edge.length:.2f}米"
            )

        return "\n".join(lines)

    # ========== 可视化 ==========

    def get_visualization(self, current_pos: Optional[np.ndarray] = None,
                          goal_pos: Optional[np.ndarray] = None,
                          path: Optional[List[int]] = None,
                          waypoints: Optional[Dict] = None) -> np.ndarray:
        """生成拓扑地图可视化图像"""
        import cv2

        size = 800
        canvas = np.ones((size, size, 3), dtype=np.uint8) * 255

        if len(self.nodes) == 0:
            cv2.putText(canvas, "No nodes", (size//2-50, size//2),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
            return canvas

        positions = np.array([n.position for n in self.nodes.values()])
        min_pos = positions.min(axis=0) - 0.5
        max_pos = positions.max(axis=0) + 0.5
        range_pos = max_pos - min_pos
        scale = (size - 100) / max(range_pos[0], range_pos[1])

        def world_to_canvas(pos):
            # 与仿真鸟瞰视角一致：+Y→右, +X→下
            x = int((pos[1] - min_pos[1]) * scale + 50)
            y = int((pos[0] - min_pos[0]) * scale + 50)
            return (x, y)

        # 绘制边
        for edge in self.edges.values():
            p1 = world_to_canvas(self.nodes[edge.node_a].position)
            p2 = world_to_canvas(self.nodes[edge.node_b].position)
            cv2.line(canvas, p1, p2, (200, 200, 200), 2)
            mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
            cv2.putText(canvas, f"{edge.length:.1f}m", mid,
                       cv2.FONT_HERSHEY_SIMPLEX, 0.3, (150, 150, 150), 1)

        # 绘制路径
        if path is not None and len(path) > 1:
            for i in range(len(path) - 1):
                if path[i] in self.nodes and path[i+1] in self.nodes:
                    p1 = world_to_canvas(self.nodes[path[i]].position)
                    p2 = world_to_canvas(self.nodes[path[i+1]].position)
                    cv2.line(canvas, p1, p2, (0, 255, 0), 3)

        # 绘制节点
        type_colors = {
            'intersection': (0, 165, 255),
            'corner': (255, 0, 255),
            'dead_end': (0, 0, 255),
            'straight': (128, 128, 128),
            'waypoint': (128, 0, 128),  # 深紫色：显式注入的 waypoint 节点
        }

        # waypoint 颜色映射（按 color 键）
        wp_color_map = {
            'green': (0, 200, 0), 'red': (0, 0, 255),
            'blue': (255, 100, 0), 'orange': (0, 130, 255),
            'purple': (180, 0, 180)
        }

        for node in self.nodes.values():
            pos = world_to_canvas(node.position)
            # 如果是 waypoint 节点，使用 waypoint 颜色
            if node.node_type == 'waypoint':
                wp_colors_attr = getattr(node, 'waypoint_colors', [])
                if wp_colors_attr:
                    first_color = wp_colors_attr[0]
                    color = wp_color_map.get(first_color, (128, 0, 128))
                else:
                    color = type_colors['waypoint']
            else:
                color = type_colors.get(node.node_type, (128, 128, 128))
            radius = 18 if node.node_type == 'waypoint' else (15 if node.node_type == 'intersection' else 10)
            cv2.circle(canvas, pos, radius, color, -1)
            cv2.circle(canvas, pos, radius, (0, 0, 0), 2)
            cv2.putText(canvas, str(node.id), (pos[0]-5, pos[1]+5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            # waypoint 节点显示其颜色标签
            if node.node_type == 'waypoint':
                wp_colors_attr = getattr(node, 'waypoint_colors', [])
                if wp_colors_attr:
                    label = '/'.join(wp_colors_attr)
                    cv2.putText(canvas, label, (pos[0]-15, pos[1] - radius - 5),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 2)
            else:
                label_y = pos[1] + radius + 15
                cv2.putText(canvas, node.node_type, (pos[0]-25, label_y),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)

        # 绘制当前位置
        if current_pos is not None:
            pos = world_to_canvas(current_pos)
            cv2.circle(canvas, pos, 8, (0, 255, 255), -1)
            cv2.circle(canvas, pos, 8, (0, 0, 0), 2)
            cv2.putText(canvas, "R", (pos[0]-4, pos[1]+4),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)

        # 绘制目标
        if goal_pos is not None:
            pos = world_to_canvas(goal_pos)
            cv2.circle(canvas, pos, 10, (0, 0, 255), -1)
            cv2.putText(canvas, "G", (pos[0]-5, pos[1]+5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        # 绘制导航点标记
        if waypoints is not None:
            wp_colors = {
                'green': (0, 200, 0), 'red': (0, 0, 255),
                'blue': (255, 0, 0), 'orange': (0, 130, 255), 'purple': (255, 0, 180)
            }
            for color, wp in waypoints.items():
                wp_pos = wp.get('world_pos')
                if wp_pos is not None:
                    pos = world_to_canvas(wp_pos)
                    bgr = wp_colors.get(color, (128, 128, 128))
                    cv2.circle(canvas, pos, 12, bgr, -1)
                    cv2.circle(canvas, pos, 12, (0, 0, 0), 2)
                    label = wp.get('name', color)
                    cv2.putText(canvas, label, (pos[0]-10, pos[1]-15),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, bgr, 1)

        # 图例
        legend_y = 30
        for node_type, color in type_colors.items():
            cv2.circle(canvas, (30, legend_y), 8, color, -1)
            cv2.putText(canvas, node_type, (45, legend_y+5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
            legend_y += 20

        return canvas
