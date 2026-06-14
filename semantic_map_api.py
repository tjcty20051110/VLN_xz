"""语义地图生成接口模块
支持两种构建方式：
1. 从URDF/物体信息直接生成全局语义拓扑地图
2. 通过SLAM视觉实时构建语义拓扑地图
"""
import numpy as np
from topological_map import TopologicalSemanticMap


def build_global_semantic_map(urdf_path, object_info):
    """从URDF和物体信息生成全局语义拓扑地图。

    参数：
        urdf_path: 场景URDF文件路径（目前仅作记录，实际从object_info构建）
        object_info: 物体语义信息列表，每个元素为
            {'name': str, 'color': str, 'shape': str,
             'position': [x,y,z], 'size': [l,w,h] 或 'radius': float}

    返回：
        TopologicalSemanticMap 实例
    """
    # 创建拓扑语义地图实例
    semantic_map = TopologicalSemanticMap(merge_distance=0.3, min_edge_length=0.3)

    # 记录URDF路径（预留扩展）
    semantic_map.urdf_path = urdf_path

    # 为每个物体创建拓扑节点
    obj_node_ids = []  # 保存物体对应的节点ID列表
    for obj in object_info:
        position = np.array([obj['position'][0], obj['position'][1]])  # 只取x,y
        node_type = 'waypoint'
        description = (
            f"{obj['name']} ({obj['color']} {obj['shape']}) "
            f"at ({obj['position'][0]:.1f}, {obj['position'][1]:.1f})"
        )
        landmarks = [obj['name']]

        # 创建节点
        node_id = semantic_map._create_node(position, node_type, 0.0)
        # 手动设置语义描述和地标
        semantic_map.nodes[node_id].description = description
        semantic_map.nodes[node_id].landmarks = landmarks

        obj_node_ids.append(node_id)

    # 为相邻物体（距离<2.0m的）创建边连接
    for i in range(len(obj_node_ids)):
        for j in range(i + 1, len(obj_node_ids)):
            pos_i = semantic_map.nodes[obj_node_ids[i]].position
            pos_j = semantic_map.nodes[obj_node_ids[j]].position
            dist = np.linalg.norm(pos_i - pos_j)
            if dist < 2.0:
                semantic_map._create_edge(obj_node_ids[i], obj_node_ids[j], [], length=dist)

    # 添加起始节点在原点
    start_id = semantic_map._create_node(np.array([0.0, 0.0]), 'waypoint', 0.0)
    semantic_map.nodes[start_id].description = "start (起点) at (0.0, 0.0)"
    semantic_map.nodes[start_id].landmarks = ['start']

    # 将start节点连接到最近的物体节点
    if obj_node_ids:
        min_dist = float('inf')
        nearest_node_id = None
        start_pos = semantic_map.nodes[start_id].position
        for nid in obj_node_ids:
            dist = np.linalg.norm(semantic_map.nodes[nid].position - start_pos)
            if dist < min_dist:
                min_dist = dist
                nearest_node_id = nid
        if nearest_node_id is not None and min_dist >= semantic_map.min_edge_length:
            semantic_map._create_edge(start_id, nearest_node_id, [], length=min_dist)

    return semantic_map


def build_online_semantic_map(slam, robot, semantic_map, object_info=None):
    """通过SLAM视觉实时构建语义拓扑地图。

    参数：
        slam: MonocularSLAM 实例（从 visual_slam.py）
        robot: DesktopRobot 实例（从 robot.py）
        semantic_map: TopologicalSemanticMap 实例（初始可为空）
        object_info: 可选的物体信息列表（用于语义标注）

    返回：
        更新后的 TopologicalSemanticMap 实例
    """
    # 获取当前机器人位姿（里程计）
    robot_pose = robot.get_pose()  # [x, y, yaw]
    # 获取SLAM位姿
    slam_pose = slam.get_pose()    # [x, y, yaw]

    # 融合位姿：优先使用里程计，SLAM作为辅助
    current_pos = np.array([robot_pose[0], robot_pose[1]])
    current_yaw = robot_pose[2]

    # 检查当前位置是否接近已知节点
    merge_distance = semantic_map.merge_distance  # 默认0.3m
    near_node_id = None
    for node_id, node in semantic_map.nodes.items():
        dist = np.linalg.norm(node.position - current_pos)
        if dist < merge_distance:
            near_node_id = node_id
            break

    # 如果不接近任何已知节点，且距离上一个节点 > 0.5m，则创建新节点
    min_new_node_dist = 0.5
    if near_node_id is None:
        # 检查与上一个节点的距离
        should_create = True
        if semantic_map.current_node_id is not None:
            last_node = semantic_map.nodes.get(semantic_map.current_node_id)
            if last_node is not None:
                dist_to_last = np.linalg.norm(last_node.position - current_pos)
                if dist_to_last <= min_new_node_dist:
                    should_create = False

        if should_create:
            # 创建新的拓扑节点
            new_node_id = semantic_map._create_node(current_pos, 'waypoint', current_yaw)

            # 语义描述
            description = f"waypoint at ({current_pos[0]:.1f}, {current_pos[1]:.1f})"
            landmarks = []

            # 如果提供了object_info，检查是否接近某个物体，添加语义描述
            if object_info is not None:
                for obj in object_info:
                    obj_pos = np.array([obj['position'][0], obj['position'][1]])
                    dist_to_obj = np.linalg.norm(obj_pos - current_pos)
                    if dist_to_obj < merge_distance * 2:  # 稍大的范围匹配物体
                        description = (
                            f"{obj['name']} ({obj['color']} {obj['shape']}) "
                            f"at ({obj['position'][0]:.1f}, {obj['position'][1]:.1f})"
                        )
                        landmarks.append(obj['name'])
                        break

            semantic_map.nodes[new_node_id].description = description
            semantic_map.nodes[new_node_id].landmarks = landmarks

            # 与上一个节点创建边
            if semantic_map.current_node_id is not None:
                last_node = semantic_map.nodes.get(semantic_map.current_node_id)
                if last_node is not None:
                    edge_length = np.linalg.norm(last_node.position - current_pos)
                    if edge_length >= semantic_map.min_edge_length:
                        semantic_map._create_edge(
                            semantic_map.current_node_id, new_node_id, [], length=edge_length
                        )

            # 更新当前跟踪节点
            semantic_map.current_node_id = new_node_id
    else:
        # 接近已知节点，更新当前跟踪节点
        semantic_map.current_node_id = near_node_id

    return semantic_map


def get_semantic_map_image(semantic_map, current_pos=None, goal_pos=None):
    """生成语义地图可视化图像。

    参数：
        semantic_map: TopologicalSemanticMap 实例
        current_pos: 可选的当前位置 [x, y]
        goal_pos: 可选的目标位置 [x, y]

    返回：
        BGR格式的numpy数组图像
    """
    # 转换参数为numpy数组
    curr = np.array(current_pos) if current_pos is not None else None
    goal = np.array(goal_pos) if goal_pos is not None else None

    # 调用可视化接口
    image = semantic_map.get_visualization(current_pos=curr, goal_pos=goal)
    return image
